// Attention on the Neural Engine, with and without Apple's ANE transformer guidance (one softmax per head on its
// own tensors instead of one batched over all heads): one ANE program per case on random queries and a random K/V
// context held as constants, checked against a CPU fp32 reference, then timed:
//   ane-attention-benchmark <metallib> [evaluations] [case-filter[,...]] [rows, e.g. 1+1+4+16+512]
// Shapes (Gemma 4 26B-A4B's attention cores, the q/k/v/o projections left out): sliding, 16 query heads of 256 over
// a 1,024-token window; full, 16 query heads of 512 over a 4,096-token context (an assumed length). The K/V heads
// are given per query head (GQA expanded). Layouts:
//   batched   q [1, 1, H d, R] reshaped to [1, H, d, R]; scores = q^T K [1, H, R, ctx], softmax over ctx, V p^T
//   per-head  each head sliced, its own matmul, softmax and matmul, the heads concatenated
// The control: NaN-poisoned output, relative RMS error at most 3 % against the reference on up to 4 of the rows.
// Timed: single calls, the
// median of `evaluations` (60) after 10 warm-up, min and max. logfmt lines go to stdout and
// ~/.omlx/logs/ec_ane_drafter_bench.log (tool=ane-attention).
#include "AneBench.hpp"

namespace {

// Rev 2 (P83 A5): ANE_BINARY_POINT=B asks for B fractional bits in the accumulator (MIL's private ANEBinaryPoint);
// ANE_KV_INPUTS=1 gives K and V as IOSurface inputs, as an engine would, not as constants; and Gemma 4's own grouping:
// `gqa` shapes hold the K/V heads once, the queries of a group side by side along the rows (a row count of 8 R for the
// full layers' eight heads a K/V head, 2 R for the sliding ones').
constexpr uint32_t kAttentionToolRev = 2;
const char *binaryPoint() { return std::getenv("ANE_BINARY_POINT"); }
bool kvInputs() { return std::getenv("ANE_KV_INPUTS") != nullptr; }

struct Shape final {
  const char *name;
  uint32_t heads, dim, context;
};
constexpr Shape kShapes[] = {{"sliding", 16, 256, 1024}, {"full", 16, 512, 4096},      {"gqa4k", 2, 512, 4096},
                             {"gqa8k", 2, 512, 8192},    {"gqa16k", 2, 512, 16384},    {"gqa32k", 2, 512, 32768},
                             {"gqaslide", 8, 256, 1024}, {"gqaslide3k", 8, 256, 3072}};

struct Case final {
  Shape shape;
  bool perHead;
  uint32_t rows, repeat;
  std::string name() const {
    return std::string(shape.name) + (perHead ? "-perhead" : "-batched") + "-r" + std::to_string(rows) +
           (repeat ? "-aa" + std::to_string(repeat + 1) : "");
  }
};

struct Attention final {
  ane::Surface input, output, keys, values;
  std::vector<_Float16> q, k, v; // q [H d][R], k and v [H][d][ctx]
  std::vector<uint8_t> blob;
  std::string mil, function;
};

Attention build(metal::MetalBackend &backend, const Case &c, uint64_t seed) {
  const Shape &s = c.shape;
  const uint32_t H = s.heads, d = s.dim, T = s.context, R = c.rows, C = H * d;
  Attention a;
  a.q.resize(uint64_t{C} * R);
  a.k.resize(uint64_t{H} * d * T);
  a.v.resize(a.k.size());
  for (_Float16 &x : a.q) x = _Float16(uniform(seed));
  for (_Float16 &x : a.k) x = _Float16(uniform(seed));
  for (_Float16 &x : a.v) x = _Float16(uniform(seed));
  a.input = ane::Surface::create(backend, C, R, Element::Float16);
  a.output = ane::Surface::create(backend, C, R, Element::Float16);
  auto *in = static_cast<uint8_t *>(a.input.buffer.contents());
  for (uint32_t ch = 0; ch < C; ++ch)
    for (uint32_t r = 0; r < R; ++r)
      reinterpret_cast<_Float16 *>(in + uint64_t{ch} * a.input.strideBytes)[r] = a.q[uint64_t{ch} * R + r];
  Blob blob;
  uint64_t kOffset = 0, vOffset = 0;
  if (kvInputs()) {
    const auto fill = [&](ane::Surface &surface, const std::vector<_Float16> &from) {
      surface = ane::Surface::create(backend, C, T, Element::Float16);
      auto *to = static_cast<uint8_t *>(surface.buffer.contents());
      for (uint32_t ch = 0; ch < C; ++ch)
        std::memcpy(to + uint64_t{ch} * surface.strideBytes, from.data() + uint64_t{ch} * T, uint64_t{T} * 2);
    };
    fill(a.keys, a.k);
    fill(a.values, a.v);
    blob.add(std::vector<_Float16>(64));
  } else {
    kOffset = blob.add(a.k), vOffset = blob.add(a.v);
  }
  a.blob = blob.finish();

  std::string body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto t = [](uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    return "tensor<fp16, [" + std::to_string(a0) + ", " + std::to_string(a1) + ", " + std::to_string(a2) + ", " +
           std::to_string(a3) + "]>";
  };
  const std::string scale = fp16(1.0 / std::sqrt(double(d)));
  line(f16t(C, R) + " x_t = tensor_buffer_to_tensor<ios17>(input = x)");
  const std::string kvShape = "[1, " + std::to_string(H) + ", " + std::to_string(d) + ", " + std::to_string(T) + "]";
  if (kvInputs()) {
    for (const std::string name : {"k", "v"}) {
      line(f16t(C, T) + " " + name + "_t = tensor_buffer_to_tensor<ios17>(input = " + name + "_in)");
      line(t(1, H, d, T) + " " + name + " = reshape(x = " + name + "_t, shape = tensor<int32, [4]>(" + kvShape + "))");
    }
  } else {
    line(blobConst("fp16", kvShape, "k", kOffset));
    line(blobConst("fp16", kvShape, "v", vOffset));
  }
  const std::string mm = "matmul(transpose_x = bool(";
  if (!c.perHead) {
    line(t(1, H, d, R) + " q = reshape(x = x_t, shape = tensor<int32, [4]>([1, " + std::to_string(H) + ", " +
         std::to_string(d) + ", " + std::to_string(R) + "]))");
    line(t(1, H, R, T) + " s = " + mm + "true), transpose_y = bool(false), x = q, y = k)");
    line(t(1, H, R, T) + " ss = mul(x = s, y = " + scale + ")");
    line(t(1, H, R, T) + " p = softmax(x = ss, axis = int32(3))");
    line(t(1, H, d, R) + " o = " + mm + "false), transpose_y = bool(true), x = v, y = p)");
    line(f16t(C, R) + " yt = reshape(x = o, shape = tensor<int32, [4]>([1, 1, " + std::to_string(C) + ", " +
         std::to_string(R) + "]))");
  } else {
    std::string heads;
    for (uint32_t h = 0; h < H; ++h) {
      const std::string i = std::to_string(h), D = std::to_string(d), Tc = std::to_string(T);
      line(f16t(d, R) + " q" + i + " = slice_by_size(x = x_t, begin = tensor<int32, [4]>([0, 0, " +
           std::to_string(uint64_t{h} * d) + ", 0]), size = tensor<int32, [4]>([1, 1, " + D + ", " +
           std::to_string(R) + "]))");
      line(f16t(d, T) + " k" + i + " = slice_by_size(x = k, begin = tensor<int32, [4]>([0, " + i +
           ", 0, 0]), size = tensor<int32, [4]>([1, 1, " + D + ", " + Tc + "]))");
      line(f16t(d, T) + " v" + i + " = slice_by_size(x = v, begin = tensor<int32, [4]>([0, " + i +
           ", 0, 0]), size = tensor<int32, [4]>([1, 1, " + D + ", " + Tc + "]))");
      line(f16t(R, T) + " s" + i + " = " + mm + "true), transpose_y = bool(false), x = q" + i + ", y = k" + i + ")");
      line(f16t(R, T) + " ss" + i + " = mul(x = s" + i + ", y = " + scale + ")");
      line(f16t(R, T) + " p" + i + " = softmax(x = ss" + i + ", axis = int32(3))");
      line(f16t(d, R) + " o" + i + " = " + mm + "false), transpose_y = bool(true), x = v" + i + ", y = p" + i + ")");
      heads += (heads.empty() ? "" : ", ") + std::string("o") + i;
    }
    line(f16t(C, R) + " yt = concat(axis = int32(2), interleave = bool(false), values = (" + heads + "))");
  }
  line(a.output.bufferType(C, R) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + a.output.strides(C) + "))");
  std::string id = c.name();
  std::replace(id.begin(), id.end(), '-', '_');
  a.function = "attention_" + id + "_rev" + std::to_string(kAttentionToolRev);
  const std::string point = binaryPoint() ? std::string(" [ANEBinaryPoint = int32(") + binaryPoint() + ")]" : "";
  const std::string kv = kvInputs() ? ", " + a.keys.bufferType(C, T) + " k_in, " + a.values.bufferType(C, T) + " v_in" : "";
  a.mil = "program(1.3)" + point + "\n{\n    func " + a.function + "<ios18>(" + a.input.bufferType(C, R) + " x" + kv + ") {\n" + body +
          "    } -> (y);\n}\n";
  return a;
}

// Relative RMS error and NaN count of the output against the CPU fp32 reference.
std::pair<double, uint64_t> control(const Attention &a, const Case &c) {
  const Shape &s = c.shape;
  const uint32_t H = s.heads, d = s.dim, T = s.context, R = c.rows;
  double err = 0, ref = 0;
  uint64_t nans = 0;
  std::vector<double> p(T);
  std::vector<uint32_t> sampled{0}; // up to 4 of the rows
  for (const uint32_t r : {R - 1, R / 2, 1u})
    if (r < R && std::ranges::find(sampled, r) == sampled.end()) sampled.push_back(r);
  for (uint32_t h = 0; h < H; ++h)
    for (const uint32_t r : sampled) {
      double peak = -INFINITY;
      for (uint32_t j = 0; j < T; ++j) {
        double dot = 0;
        for (uint32_t e = 0; e < d; ++e)
          dot += double(a.q[(uint64_t{h} * d + e) * R + r]) * double(a.k[(uint64_t{h} * d + e) * T + j]);
        p[j] = dot / std::sqrt(double(d));
        peak = std::max(peak, p[j]);
      }
      double sum = 0;
      for (double &x : p) sum += (x = std::exp(x - peak));
      for (uint32_t e = 0; e < d; ++e) {
        double want = 0;
        for (uint32_t j = 0; j < T; ++j) want += p[j] / sum * double(a.v[(uint64_t{h} * d + e) * T + j]);
        const auto *row = static_cast<const uint8_t *>(a.output.buffer.contents()) +
                          (uint64_t{h} * d + e) * a.output.strideBytes;
        const double got = double(reinterpret_cast<const _Float16 *>(row)[r]);
        if (!std::isfinite(got)) {
          ++nans;
          continue;
        }
        err += (got - want) * (got - want);
        ref += want * want;
      }
    }
  return {std::sqrt(err / std::max(ref, 1e-30)), nans};
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2 || argc > 5) {
      std::fprintf(stderr, "usage: ane-attention-benchmark <metallib> [evaluations] [case-filter[,...]] [rows]\n");
      return 2;
    }
    const uint32_t evaluations = argc >= 3 ? uint32_t(std::stoul(argv[2])) : 60;
    std::vector<std::string> filters;
    if (argc >= 4) {
      std::stringstream list(argv[3]);
      for (std::string item; std::getline(list, item, ',');)
        if (!item.empty()) filters.push_back(item);
    }
    std::vector<uint32_t> rowList{1, 1, 4, 16, 512};
    if (argc == 5) {
      rowList.clear();
      std::stringstream list(argv[4]);
      for (std::string item; std::getline(list, item, '+');) rowList.push_back(uint32_t(std::stoul(item)));
    }
    if (const char *home = std::getenv("HOME")) {
      const std::filesystem::path dir = std::filesystem::path(home) / ".omlx" / "logs";
      std::filesystem::create_directories(dir);
      logFile = std::fopen((dir / "ec_ane_drafter_bench.log").c_str(), "a");
    }
    const std::string run = std::to_string(::time(nullptr)) + "_" + std::to_string(::getpid());
    const std::string tag = "tool=ane-attention tool_rev=" + std::to_string(kAttentionToolRev) + " run=" + run;
    try {
      if (const auto why = ane::unavailable()) {
        emit("event=start " + tag + " verdict=INVALID(ane_unavailable) reason=\"" + *why + "\"");
        return 1;
      }
      metal::MetalBackend backend(argv[1]);
      std::vector<Case> cases;
      for (const Shape &shape : kShapes)
        for (const bool perHead : {false, true})
          for (size_t i = 0; i < rowList.size(); ++i) {
            const Case c{shape, perHead, rowList[i],
                         uint32_t(std::count(rowList.begin(), rowList.begin() + long(i), rowList[i]))};
            if (filters.empty() || std::ranges::any_of(filters, [&](const std::string &f) {
                  return c.name().find(f) != std::string::npos;
                }))
              cases.push_back(c);
          }
      emit("event=start " + tag + " cases=" + std::to_string(cases.size()) + " evaluations=" +
           std::to_string(evaluations) + " " + resources());
      uint32_t refused = 0, invalid = 0, done = 0;
      bool stopped = false;
      for (size_t i = 0; i < cases.size(); ++i) {
        const Case &c = cases[i];
        const std::string head = "case=" + c.name() + " heads=" + std::to_string(c.shape.heads) + " dim=" +
                                 std::to_string(c.shape.dim) + " context=" + std::to_string(c.shape.context) +
                                 " rows=" + std::to_string(c.rows) + " point=" + (binaryPoint() ? binaryPoint() : "own") +
                                 " kv=" + (kvInputs() ? "inputs" : "constants");
        if (!resourcesOk()) {
          emit("event=guard " + tag + " next=\"" + c.name() + "\" " + resources() + " " + kResourceFloors +
               " verdict=INVALID(resources)");
          stopped = true;
          break;
        }
        emit("event=progress " + tag + " " + head + " step=" + std::to_string(i + 1) + "/" +
             std::to_string(cases.size()) + " " + resources());
        Attention a = build(backend, c, 0x5eed6000ull + i);
        const std::filesystem::path cache =
            std::filesystem::temp_directory_path() / ("ane-attention-" + std::to_string(::getpid()));
        std::filesystem::create_directories(cache);
        const auto start = AwakeClock::now();
        std::unique_ptr<ane::Program> program;
        try {
          program = std::make_unique<ane::Program>(
              a.mil, a.blob, ane::Program::Limits{std::chrono::seconds(900), [] { return false; }}, cache);
        } catch (const std::exception &error) {
          std::filesystem::remove_all(cache);
          std::string what = error.what();
          std::replace(what.begin(), what.end(), '"', '\'');
          std::replace(what.begin(), what.end(), '\n', ' ');
          emit("event=compile " + tag + " " + head + " compile_ms=" + fmt(millisecondsSince(start), 0) +
               " accepted=0 verdict=refused error=\"" + what.substr(0, 1500) + "\"");
          ++refused;
          continue;
        }
        std::filesystem::remove_all(cache);
        const double compileMs = millisecondsSince(start);
        std::vector<ane::Surface> inputs;
        for (const std::string &name : program->inputs(program->procedure(a.function)))
          inputs.push_back(name == "k_in" ? a.keys : name == "v_in" ? a.values : a.input);
        Runner runner(backend, *program, program->bind(program->procedure(a.function), inputs, a.output));
        std::memset(a.output.buffer.contents(), 0x7e, a.output.buffer.sizeBytes()); // fp16 NaN pattern
        runner.run(1);
        const auto [relRms, nans] = control(a, c);
        const bool ok = nans == 0 && relRms <= kControlTolerance;
        emit("event=control " + tag + " " + head + " compile_load_ms=" + fmt(compileMs, 0) + " nan=" +
             std::to_string(nans) + " rel_rms=" + fmt(relRms, 5) + " tolerance=" + fmt(kControlTolerance, 2) +
             " verdict=" + (ok ? "ok" : "INVALID(control)"));
        if (!ok) {
          ++invalid;
          purge(*program);
          continue;
        }
        for (uint32_t w = 0; w < kWarmup; ++w) runner.run(1);
        std::vector<double> times;
        for (uint32_t e = 0; e < evaluations; ++e) times.push_back(runner.run(1));
        const Stats s = stats(times);
        emit("event=ane_alone " + tag + " " + head + " " + statFields("step", s) + " verdict=ok");
        purge(*program);
        program.reset();
        ++done;
      }
      emit("event=done " + tag + " cases=" + std::to_string(cases.size()) + " ran=" + std::to_string(done) +
           " refused=" + std::to_string(refused) + " invalid=" + std::to_string(invalid) + " " + resources() +
           " verdict=" + (stopped ? std::string("INVALID(resources)") : invalid ? "INVALID(some_cases)" : "ok"));
      return stopped ? 1 : 0;
    } catch (const std::exception &error) {
      emit("event=error " + tag + " verdict=INVALID(exception) error=\"" + std::string(error.what()) + "\"");
      return 1;
    }
  }
}
