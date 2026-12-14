// Whether a Gemma 4 26B-A4B MTP drafter's token step could run on the Neural Engine beside the GPU: one ANE program
// per case of the step's shape on random weights, its latency alone and under a bandwidth-bound GPU load, and that
// load's throughput with and without the ANE:
//   ane-drafter-benchmark <metallib> [evaluations] [case-filter[,case-filter...]]
// The step: pre_projection 5632->1024; 4 blocks of RMSNorm, q_proj 1024->4096, o_proj 4096->1024 (the attention over
// the target's K/V between them is skipped: o_proj reads q), RMSNorm, gate/up 1024->8192 (GELU-tanh gate), down
// 8192->1024, each with its residual; a final RMSNorm; the head (none, the keep-list's 75,030 rows or the full
// 262,144) and post_projection 1024->2816, together one projection of the normed hidden cut into chunks of at most
// 16,384 rows (the most some ANE compilers take, AneFfn::kMostAneChannels), each a multiple of 64. Norm gains are left
// out. The tiny cases quarter the body (hidden 512, q 2048, MLP 2048, input 2816, post 1408, 2 blocks) with a head of
// none or 16,384 rows. Weight modes:
//   surf-int8, surf-fp16  IOSurface inputs as AneFfn's: int8 dequantized by 1/128, per-row fp16 scales after the
//                         matmul; or fp16
//   const-fp16            BLOBFILE fp16 constants
//   const-int8            int8 constants, per-row scale, constexpr_blockwise_shift_scale
//   int4-b32, uint4-b32   int4 (uint4 with an offset of 8) constants, an fp16 scale per 32 inputs,
//                         constexpr_blockwise_shift_scale
//   lut4-t, lut4-g64,     uint4/uint6/uint8 indices into an fp16 LUT of 16/64/256 entries, per tensor (t) or per 64
//   lut6-g64, lut8-g64    output rows (g64), constexpr_lut_to_dense
// Rows are the drafted tokens' lanes (1 or 4). Each case's program is checked against a CPU fp32 reference over the
// same (dequantized) weights before it is timed (the control: a NaN-poisoned output, then relative RMS error at most
// 3%); a failed control makes the case INVALID and it is not timed; a program the compiler refuses is reported with
// its error (verdict=refused). Program names are fixed per case and tool_rev, so the service's compilation cache
// holds one copy of each. logfmt lines go to stdout and are appended to ~/.omlx/logs/ec_ane_drafter_bench.log. A
// case filter is a substring of the case name (e.g. "int4-b32-narrow"); cases matching any filter run.
#include "AneBench.hpp"

namespace {

constexpr uint32_t kToolRev = 2;

struct Dims final {
  uint32_t input, hidden, q, ffn, post, blocks;
};
constexpr Dims kDrafter{5632, 1024, 4096, 8192, 2816, 4}, kTiny{2816, 512, 2048, 2048, 1408, 2};

enum class Head { None, Narrow, Full, Tiny };
const char *headName(Head head) {
  return head == Head::None ? "none" : head == Head::Narrow ? "narrow" : head == Head::Full ? "full" : "h16k";
}
uint32_t vocabulary(Head head) {
  return head == Head::None ? 0 : head == Head::Narrow ? 75030 : head == Head::Full ? 262144 : 16384;
}

struct Case final {
  Mode mode;
  bool tiny;
  Head head;
  uint32_t rows;
  uint64_t seed;
  uint32_t repeat = 0; // a later run of the same case in one sweep (the A/A of rows=1+1): its own program
  const Dims &dims() const { return tiny ? kTiny : kDrafter; }
  std::string name() const {
    return std::string(tiny ? "tiny-" : "") + mode.name() + "-" + headName(head) + "-r" + std::to_string(rows) +
           (repeat ? "-aa" + std::to_string(repeat + 1) : "");
  }
};

struct Drafter final {
  Case shape;
  uint32_t chunks = 0, chunkRows = 0, outputRows = 0;
  ane::Surface input, output;
  std::vector<Matrix> matrices; // pre, then per block q o g u d, then the head's chunks
  std::vector<uint8_t> blob;
  std::string mil, function;

  uint64_t weightBytes() const {
    uint64_t bytes = 0;
    for (const Matrix &m : matrices) bytes += m.bytes;
    return bytes;
  }
};

Drafter build(metal::MetalBackend &backend, const Case &shape, uint64_t seed) {
  Drafter d;
  d.shape = shape;
  const Dims &D = shape.dims();
  const uint32_t R = shape.rows;
  const uint32_t total = vocabulary(shape.head) + D.post;
  d.chunks = (total + kMostRows - 1) / kMostRows;
  for (;; ++d.chunks) {
    d.chunkRows = ((total + d.chunks - 1) / d.chunks + kRowUnit - 1) / kRowUnit * kRowUnit;
    if (d.chunkRows <= kMostRows) break;
  }
  d.outputRows = d.chunks * d.chunkRows;
  d.input = ane::Surface::create(backend, D.input, R, Element::Float16);
  d.output = ane::Surface::create(backend, d.chunkRows, d.chunks * R, Element::Float16);
  Blob blob;
  const Mode &mode = shape.mode;
  d.matrices.push_back(makeMatrix(backend, "wpre", D.hidden, D.input, mode, seed, blob));
  for (uint32_t b = 0; b < D.blocks; ++b) {
    const std::string i = std::to_string(b);
    d.matrices.push_back(makeMatrix(backend, "wq" + i, D.q, D.hidden, mode, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wo" + i, D.hidden, D.q, mode, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wg" + i, D.ffn, D.hidden, mode, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wu" + i, D.ffn, D.hidden, mode, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wd" + i, D.hidden, D.ffn, mode, seed, blob));
  }
  for (uint32_t c = 0; c < d.chunks; ++c)
    d.matrices.push_back(makeMatrix(backend, "wh" + std::to_string(c), d.chunkRows, D.hidden, mode, seed, blob));
  auto *in = static_cast<uint8_t *>(d.input.buffer.contents());
  for (uint32_t row = 0; row < D.input; ++row)
    for (uint32_t r = 0; r < R; ++r)
      reinterpret_cast<_Float16 *>(in + uint64_t{row} * d.input.strideBytes)[r] = _Float16(uniform(seed));
  d.blob = blob.finish();

  // MIL: activations are [channels, rows] as AneFfn's.
  std::string params = d.input.bufferType(D.input, R) + " x", body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  line(f16t(D.input, R) + " x_t = tensor_buffer_to_tensor<ios17>(input = x)");
  std::map<std::string, const Matrix *> byName;
  const std::string unit = fp16(1.0 / 128.0);
  for (const Matrix &m : d.matrices) {
    byName[m.name] = &m;
    for (const std::string &text : m.definition) line(text);
    if (!m.weights) continue;
    params += ", " + m.weights->bufferType(m.n, m.k) + " " + m.name;
    line(std::string("tensor<") + ane::Surface::milType(m.weights->element) + ", " + dims(m.n, m.k) + "> " + m.name +
         "_t = tensor_buffer_to_tensor<ios17>(input = " + m.name + ")");
    if (mode.kind == Mode::Surf && mode.bits == 8) {
      line(f16t(m.n, m.k) + " " + m.name + "_w = dequantize(input = " + m.name + "_t, scale = " + unit + ")");
      line(blobConst("fp16", dims(m.n, 1), m.name + "_s", m.scaleOffset));
    }
  }
  const auto project = [&](const std::string &out, const std::string &weights, const std::string &x) {
    const Matrix &m = *byName.at(weights);
    const bool scaled = mode.kind == Mode::Surf && mode.bits == 8;
    const std::string product = scaled ? out + "_m" : out;
    line(f16t(m.n, R) + " " + product + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " +
         weights + (mode.kind == Mode::Surf && mode.bits == 16 ? "_t" : "_w") + ", y = " + x + ")");
    if (scaled) line(f16t(m.n, R) + " " + out + " = mul(x = " + product + ", y = " + weights + "_s)");
  };
  const auto norm = [&](const std::string &out, const std::string &x) {
    line(f16t(D.hidden, R) + " " + out + "_sq = mul(x = " + x + ", y = " + x + ")");
    line(f16t(1, R) + " " + out + "_ms = reduce_mean(x = " + out +
         "_sq, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
    line(f16t(1, R) + " " + out + "_r = rsqrt(x = " + out + "_ms, epsilon = " + fp16(0x1p-14) + ")");
    line(f16t(D.hidden, R) + " " + out + " = mul(x = " + x + ", y = " + out + "_r)");
  };
  project("h0", "wpre", "x_t");
  std::string h = "h0";
  for (uint32_t b = 0; b < D.blocks; ++b) {
    const std::string i = std::to_string(b), p = "b" + i + "_";
    norm(p + "n1", h);
    project(p + "q", "wq" + i, p + "n1");
    project(p + "o", "wo" + i, p + "q");
    line(f16t(D.hidden, R) + " " + p + "h1 = add(x = " + h + ", y = " + p + "o)");
    norm(p + "n2", p + "h1");
    project(p + "g", "wg" + i, p + "n2");
    project(p + "u", "wu" + i, p + "n2");
    // gelu_tanh(g) = g/2 (1 + tanh(sqrt(2/pi) (g + 0.044715 g^3)))
    const std::string F = f16t(D.ffn, R) + " " + p;
    line(F + "g2 = mul(x = " + p + "g, y = " + p + "g)");
    line(F + "g3 = mul(x = " + p + "g2, y = " + fp16(0.044715) + ")");
    line(F + "g4 = add(x = " + p + "g3, y = " + fp16(1.0) + ")");
    line(F + "g5 = mul(x = " + p + "g, y = " + p + "g4)");
    line(F + "g6 = mul(x = " + p + "g5, y = " + fp16(0.7978845608028654) + ")");
    line(F + "g7 = tanh(x = " + p + "g6)");
    line(F + "g8 = add(x = " + p + "g7, y = " + fp16(1.0) + ")");
    line(F + "g9 = mul(x = " + p + "g, y = " + fp16(0.5) + ")");
    line(F + "ge = mul(x = " + p + "g9, y = " + p + "g8)");
    line(F + "a = mul(x = " + p + "ge, y = " + p + "u)");
    project(p + "d", "wd" + i, p + "a");
    line(f16t(D.hidden, R) + " " + p + "h2 = add(x = " + p + "h1, y = " + p + "d)");
    h = p + "h2";
  }
  norm("nf", h);
  std::string logits;
  for (uint32_t c = 0; c < d.chunks; ++c) {
    const std::string name = "l" + std::to_string(c);
    project(name, "wh" + std::to_string(c), "nf");
    logits += (logits.empty() ? "" : ", ") + name;
  }
  if (d.chunks > 1)
    line(f16t(d.chunkRows, d.chunks * R) + " yt = concat(axis = int32(3), interleave = bool(false), values = (" +
         logits + "))");
  else
    line(f16t(d.chunkRows, R) + " yt = identity(x = l0)");
  line(d.output.bufferType(d.chunkRows, d.chunks * R) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + d.output.strides(d.chunkRows) + "))");
  // Fixed per case and revision: the service compiles each once and keeps one copy.
  std::string id = shape.name();
  std::replace(id.begin(), id.end(), '-', '_');
  d.function = "drafter_" + id + "_rev" + std::to_string(kToolRev);
  d.mil = "program(1.3)\n{\n    func " + d.function + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n}\n";
  return d;
}

// The CPU fp32 reference of the program over the same weights: output[c * chunkRows + row][r].
std::vector<float> reference(const Drafter &d) {
  const Dims &D = d.shape.dims();
  const uint32_t R = d.shape.rows;
  const auto project = [&](const Matrix &m, const std::vector<float> &x) { // x: [k][R]
    std::vector<float> y(uint64_t{m.n} * R, 0.0f);
    std::vector<float> row(m.k);
    for (uint32_t n = 0; n < m.n; ++n) {
      for (uint32_t k = 0; k < m.k; ++k) row[k] = m.at(n, k);
      for (uint32_t r = 0; r < R; ++r) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < m.k; ++k) sum += row[k] * x[uint64_t{k} * R + r];
        y[uint64_t{n} * R + r] = sum;
      }
    }
    return y;
  };
  const auto norm = [&](const std::vector<float> &x) {
    std::vector<float> y(x.size());
    for (uint32_t r = 0; r < R; ++r) {
      double sq = 0;
      for (uint32_t k = 0; k < D.hidden; ++k) sq += double(x[k * R + r]) * x[k * R + r];
      const float inv = float(1.0 / std::sqrt(sq / D.hidden + 0x1p-14));
      for (uint32_t k = 0; k < D.hidden; ++k) y[k * R + r] = x[k * R + r] * inv;
    }
    return y;
  };
  std::vector<float> x(uint64_t{D.input} * R);
  const auto *in = static_cast<const uint8_t *>(d.input.buffer.contents());
  for (uint32_t row = 0; row < D.input; ++row)
    for (uint32_t r = 0; r < R; ++r)
      x[uint64_t{row} * R + r] = float(reinterpret_cast<const _Float16 *>(in + uint64_t{row} * d.input.strideBytes)[r]);
  size_t index = 0;
  std::vector<float> h = project(d.matrices[index++], x);
  for (uint32_t b = 0; b < D.blocks; ++b) {
    const Matrix &q = d.matrices[index++], &o = d.matrices[index++], &g = d.matrices[index++],
                 &u = d.matrices[index++], &dn = d.matrices[index++];
    std::vector<float> a = project(o, project(q, norm(h)));
    for (size_t i = 0; i < h.size(); ++i) h[i] += a[i];
    const std::vector<float> n2 = norm(h);
    std::vector<float> gv = project(g, n2), uv = project(u, n2);
    for (size_t i = 0; i < gv.size(); ++i) {
      const float v = gv[i];
      gv[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))) * uv[i];
    }
    a = project(dn, gv);
    for (size_t i = 0; i < h.size(); ++i) h[i] += a[i];
  }
  const std::vector<float> nf = norm(h);
  std::vector<float> out;
  for (uint32_t c = 0; c < d.chunks; ++c) {
    const std::vector<float> l = project(d.matrices[index++], nf);
    out.insert(out.end(), l.begin(), l.end());
  }
  return out;
}

float outputAt(const Drafter &d, uint32_t chunk, uint32_t row, uint32_t r) {
  const auto *base = static_cast<const uint8_t *>(d.output.buffer.contents()) + uint64_t{row} * d.output.strideBytes;
  return float(reinterpret_cast<const _Float16 *>(base)[chunk * d.shape.rows + r]);
}

} // namespace



int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2 || argc > 5) {
      std::fprintf(stderr, "usage: ane-drafter-benchmark <metallib> [evaluations] [case-filter[,case-filter...]] "
                           "[max-cases]\n  evaluations 0: purge only, each case's kept compilation deleted, nothing "
                           "timed\n");
      return 2;
    }
    const uint32_t evaluations = argc >= 3 ? uint32_t(std::stoul(argv[2])) : 60;
    const bool purgeOnly = evaluations == 0;
    const size_t maxCases = argc == 5 ? size_t(std::stoul(argv[4])) : SIZE_MAX;
    std::vector<std::string> filters;
    if (argc >= 4) {
      std::stringstream list(argv[3]);
      for (std::string item; std::getline(list, item, ',');)
        if (!item.empty()) filters.push_back(item);
    }
    // rows=A+B+... in the filter list: the rows of every case (1 and 4 otherwise); a value repeated runs again.
    std::vector<uint32_t> rowList{1, 4};
    if (const auto at = std::ranges::find_if(filters, [](const std::string &f) { return f.rfind("rows=", 0) == 0; });
        at != filters.end()) {
      rowList.clear();
      std::stringstream list(at->substr(5));
      for (std::string item; std::getline(list, item, '+');) rowList.push_back(uint32_t(std::stoul(item)));
      filters.erase(at);
    }
    if (const char *home = std::getenv("HOME")) {
      const std::filesystem::path dir = std::filesystem::path(home) / ".omlx" / "logs";
      std::filesystem::create_directories(dir);
      logFile = std::fopen((dir / "ec_ane_drafter_bench.log").c_str(), "a");
    }
    const std::string run = std::to_string(::time(nullptr)) + "_" + std::to_string(::getpid());
    const std::string tag = "tool_rev=" + std::to_string(kToolRev) + " run=" + run;
    try {
      if (const auto why = ane::unavailable()) {
        emit("event=start " + tag + " verdict=INVALID(ane_unavailable) reason=\"" + *why + "\"");
        return 1;
      }
      metal::MetalBackend backend(argv[1]);
      GpuStream gpu;
      std::vector<Case> cases;
      for (const bool tiny : {false, true})
        for (const Mode &mode : allModes())
          for (const Head head : tiny ? std::vector<Head>{Head::None, Head::Tiny}
                                      : std::vector<Head>{Head::None, Head::Narrow, Head::Full})
            for (size_t r = 0; r < rowList.size(); ++r) {
              const uint32_t rows = rowList[r];
              // A case's weights follow from its place in the filtered list, as in the runs before the reorder below,
              // so that a run with the same filter compiles (and purges) the same programs.
              Case c{mode, tiny, head, rows, 0x5eed0000ull + cases.size()};
              c.repeat = uint32_t(std::count(rowList.begin(), rowList.begin() + long(r), rows));
              const std::string name = c.name();
              // A filter starting with '!' excludes the cases it matches; the others select.
              const auto matches = [&](const std::string &f) { return name.find(f) != std::string::npos; };
              bool selected = true, anySelector = false, excluded = false;
              for (const std::string &f : filters) {
                if (f[0] == '!') {
                  excluded |= matches(f.substr(1));
                } else {
                  anySelector = true;
                  selected = false;
                }
              }
              for (const std::string &f : filters)
                if (f[0] != '!' && matches(f)) selected = true;
              if ((selected || !anySelector) && !excluded) cases.push_back(c);
            }
      if (cases.size() > maxCases) cases.resize(maxCases);
      // The largest programs, the full head's fp16 constants, last: the resource guard skips them first.
      if (!purgeOnly)
        std::ranges::stable_partition(cases, [](const Case &c) {
          return !(c.mode.kind == Mode::ConstFp16 && c.head == Head::Full);
        });
      emit("event=start " + tag + " cases=" + std::to_string(cases.size()) + " evaluations=" +
           std::to_string(evaluations) + " warmup=" + std::to_string(kWarmup) + " chain_depth=" +
           std::to_string(kChainDepth) + " attention=skipped norm_gains=skipped gpu_shared_with_live_engine=1 " +
           resources());
      uint32_t done = 0, invalid = 0, refused = 0;
      bool stopped = false;
      for (const Case &c : cases) {
        if (!purgeOnly && !resourcesOk()) {
          emit("event=guard " + tag + " next_case=" + c.name() + " " + resources() +
               " " + kResourceFloors + " verdict=INVALID(resources)");
          stopped = true;
          break;
        }
        const std::string head = "case=" + c.name() + " mode=" + c.mode.name() + " size=" +
                                 (c.tiny ? "tiny" : "drafter") + " head=" + headName(c.head) + " rows=" +
                                 std::to_string(c.rows);
        emit("event=progress " + tag + " " + head + " phase=build done=" + std::to_string(done) + " total=" +
             std::to_string(cases.size()) + " " + resources());
        Drafter d = build(backend, c, c.seed);
        const uint64_t footprint0 = ownFootprint(), wired0 = wiredBytes(), aned0 = anedResident();
        emit("event=progress " + tag + " " + head + " phase=compile chunks=" + std::to_string(d.chunks) +
             " chunk_rows=" + std::to_string(d.chunkRows) + " weight_mib=" + mib(d.weightBytes()) +
             " blob_mib=" + mib(d.blob.size()));
        const std::filesystem::path cache = std::filesystem::temp_directory_path() / ("ane-drafter-" + run);
        std::filesystem::create_directories(cache);
        std::unique_ptr<ane::Program> program;
        const auto compileStart = AwakeClock::now();
        try {
          program = std::make_unique<ane::Program>(
              d.mil, d.blob, ane::Program::Limits{std::chrono::seconds(600), [] { return false; }}, cache);
        } catch (const std::exception &error) {
          std::string what = error.what();
          std::replace(what.begin(), what.end(), '"', '\'');
          std::replace(what.begin(), what.end(), '\n', ' ');
          emit("event=compile " + tag + " " + head + " compile_ms=" + fmt(millisecondsSince(compileStart), 0) +
               " accepted=0 verdict=refused error=\"" + what.substr(0, 1500) + "\"");
          std::filesystem::remove_all(cache);
          ++refused;
          ++done;
          continue;
        }
        std::filesystem::remove_all(cache);
        const double compileMs = millisecondsSince(compileStart);
        if (purgeOnly) {
          const std::string before = resources();
          purge(*program);
          program.reset();
          emit("event=purge " + tag + " " + head + " load_ms=" + fmt(compileMs, 0) + " blob_mib=" +
               mib(d.blob.size()) + " before_" + before + " after_" + resources());
          ++done;
          continue;
        }
        emit("event=compile " + tag + " " + head + " compile_load_ms=" + fmt(compileMs, 0) + " accepted=1");
        const uint64_t footprint1 = ownFootprint(), wired1 = wiredBytes(), aned1 = anedResident();
        const uint32_t procedure = program->procedure(d.function);
        std::vector<ane::Surface> inputs;
        for (const std::string &name : program->inputs(procedure)) {
          if (name == "x") {
            inputs.push_back(d.input);
            continue;
          }
          const auto m = std::ranges::find(d.matrices, name, &Matrix::name);
          if (m == d.matrices.end() || !m->weights) throw std::runtime_error("unknown input " + name);
          inputs.push_back(*m->weights);
        }
        Runner runner(backend, *program, program->bind(procedure, inputs, d.output));

        // Control: poison, one evaluation, compare with the CPU reference.
        std::memset(d.output.buffer.contents(), 0x7e, d.output.buffer.sizeBytes()); // fp16 NaN pattern
        runner.run(1);
        const uint64_t wired2 = wiredBytes(), aned2 = anedResident();
        const std::vector<float> expected = reference(d);
        double errSq = 0, refSq = 0;
        uint64_t nans = 0, argmaxMatch = 0;
        const uint32_t vocab = vocabulary(c.head);
        for (uint32_t r = 0; r < c.rows; ++r) {
          float bestAne = -INFINITY, bestRef = -INFINITY;
          uint32_t argAne = 0, argRef = 0;
          for (uint32_t chunk = 0; chunk < d.chunks; ++chunk)
            for (uint32_t row = 0; row < d.chunkRows; ++row) {
              const float got = outputAt(d, chunk, row, r);
              const float want = expected[(uint64_t{chunk} * d.chunkRows + row) * c.rows + r];
              if (!std::isfinite(got)) ++nans;
              errSq += double(got - want) * (got - want);
              refSq += double(want) * want;
              const uint32_t token = chunk * d.chunkRows + row;
              if (token < vocab) {
                if (got > bestAne) bestAne = got, argAne = token;
                if (want > bestRef) bestRef = want, argRef = token;
              }
            }
          argmaxMatch += argAne == argRef;
        }
        const double relRms = std::sqrt(errSq / std::max(refSq, 1e-30));
        const bool controlOk = nans == 0 && relRms <= kControlTolerance;
        emit("event=control " + tag + " " + head + " outputs=" + std::to_string(uint64_t{d.outputRows} * c.rows) +
             " nan=" + std::to_string(nans) + " rel_rms=" + fmt(relRms, 5) + " tolerance=" + fmt(kControlTolerance, 2) +
             (vocab ? " argmax_match=" + std::to_string(argmaxMatch) + "/" + std::to_string(c.rows) : "") +
             " verdict=" + (controlOk ? "ok" : "INVALID(control)"));
        emit("event=memory " + tag + " " + head + " compile_load_ms=" + fmt(compileMs, 0) + " weight_mib=" +
             mib(d.weightBytes()) + " own_footprint_mib=" + mib(footprint1) + " own_footprint_delta_load_mib=" +
             mibDelta(footprint1, footprint0) + " wired_delta_load_mib=" + mibDelta(wired1, wired0) +
             " wired_delta_first_eval_mib=" + mibDelta(wired2, wired0) + " aned_rss_mib=" + mib(aned2) +
             " aned_rss_delta_mib=" + mibDelta(aned2, aned0) + " aned_rss_delta_load_mib=" + mibDelta(aned1, aned0) +
             " note=wired_is_system_wide_noisy");
        if (!controlOk) {
          purge(*program);
          ++invalid;
          ++done;
          continue;
        }

        // ANE alone.
        emit("event=progress " + tag + " " + head + " phase=ane_alone");
        for (uint32_t i = 0; i < kWarmup; ++i) runner.run(1);
        std::vector<double> single, chain;
        for (uint32_t i = 0; i < evaluations; ++i) single.push_back(runner.run(1));
        for (uint32_t i = 0; i < evaluations; ++i) chain.push_back(runner.run(kChainDepth) / kChainDepth);
        const Stats aloneSingle = stats(single), aloneChain = stats(chain);
        emit("event=ane_alone " + tag + " " + head + " " + statFields("step", aloneSingle) + " " +
             statFields("chained_step", aloneChain) + " weight_mib=" + mib(d.weightBytes()) +
             " weight_gbps_at_median=" + fmt(double(d.weightBytes()) / 1e6 / aloneChain.median, 1) + " verdict=ok");

        // GPU alone, then GPU with the ANE, then alone again: one GPU run under 30 s.
        emit("event=progress " + tag + " " + head + " phase=gpu_load");
        gpu.start();
        sleepSeconds(2.0); // the GPU's clocks ramp up
        const auto a0 = gpu.mark();
        sleepSeconds(3.0);
        const auto a1 = gpu.mark();
        const auto loadStart = AwakeClock::now();
        for (uint32_t i = 0; i < kWarmup; ++i) runner.run(1);
        const auto b0 = gpu.mark();
        std::vector<double> busySingle, busyChain;
        for (uint32_t i = 0; i < evaluations && millisecondsSince(loadStart) < 18000; ++i)
          busySingle.push_back(runner.run(1));
        for (uint32_t i = 0; i < evaluations && millisecondsSince(loadStart) < 21000; ++i)
          busyChain.push_back(runner.run(kChainDepth) / kChainDepth);
        const auto b1 = gpu.mark();
        sleepSeconds(0.2);
        const auto c0 = gpu.mark();
        sleepSeconds(2.0);
        const auto c1 = gpu.mark();
        gpu.stop();
        const double gpuAlone = GpuStream::rate(a0, a1), gpuBusy = GpuStream::rate(b0, b1),
                     gpuAfter = GpuStream::rate(c0, c1);
        const Stats busyS = stats(busySingle), busyC = stats(busyChain);
        const bool enough = busySingle.size() >= 50 && busyChain.size() >= 50;
        emit("event=ane_with_gpu_load " + tag + " " + head + " " + statFields("step", busyS) + " " +
             statFields("chained_step", busyC) + " step_inflation=" + fmt(busyS.median / aloneSingle.median, 3) +
             " chained_inflation=" + fmt(busyC.median / aloneChain.median, 3) + " gpu_alone_gbps=" + fmt(gpuAlone, 1) +
             " gpu_with_ane_gbps=" + fmt(gpuBusy, 1) + " gpu_after_gbps=" + fmt(gpuAfter, 1) + " gpu_drop=" +
             fmt(1.0 - gpuBusy / ((gpuAlone + gpuAfter) / 2), 3) + " window_s=" +
             fmt(std::chrono::duration<double>(b1.time - b0.time).count(), 2) +
             " verdict=" + (enough ? "ok" : "INVALID(fewer_than_50)"));
        purge(*program);
        program.reset();
        ++done;
      }
      emit("event=done " + tag + " cases=" + std::to_string(cases.size()) + " ran=" + std::to_string(done) +
           " refused=" + std::to_string(refused) + " invalid=" + std::to_string(invalid) + " " + resources() +
           " verdict=" +
           (stopped  ? std::string("INVALID(resources)")
            : invalid ? "INVALID(" + std::to_string(invalid) + "_cases)"
                      : std::string("ok")));
      return invalid || stopped ? 1 : 0;
    } catch (const std::exception &error) {
      emit("event=error " + tag + " verdict=INVALID(exception) error=\"" + std::string(error.what()) + "\"");
      return 1;
    }
  }
}
