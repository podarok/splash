// Whether the Neural Engine can take a share of Gemma 4 26B-A4B's target layers beside the GPU: each candidate's
// projections as one ANE program on random weights, timed alone at decode, verify and prefill rows, then split with
// the GPU at decode and verify rows:
//   ane-split-benchmark <metallib> <alone-modes> <split-mode> [evaluations] [candidate-filter[,...]]
// Modes are AneBench.hpp's (surf-fp16, surf-int8, const-fp16, shift-int4, lut4-g64, ...). Candidates (hidden 2816):
//   ffn        gate/up 2816->2112 (GELU-tanh gate), down 2112->2816
//   attn-swa   q 2816->4096, k and v 2816->2048, o 4096->2816 (o reads q: attention skipped); out o, k, v
//   attn-full  q 2816->8192, k and v 2816->1024, o 8192->2816; out o, k, v
//   experts-N  N experts of gate/up 2816->704 and down 704->2816, their outputs summed (N = 1, 4, 8, 16)
//   head-keep, head-full  181,557 or 262,144 rows over 2816, in chunks of at most 16,384
//   expert-part-W  one expert's part: gate/up 2816->W, down W->2816 (W = 704, 352, 176, 88); only when a filter
//                  names it (the alone phase's step is one unchained call: the per-call cost)
//   ffn-stack-N    N dense FFN layers (2816<->2112), each with its residual, in one program; only when named
// split-mode "rounds" (instead of the alone and split phases): per candidate and alone-row count, every alone-mode
// compiled at once and timed in 6 interleaved rounds (order forward, then reversed), each round opened by an A/A pair
// of the first mode (the reference); per mode the median, min and max of the round medians and of its ratio to the
// reference (result=gain only when the largest ratio is below 1 by more than the largest A/A spread); then the
// reference and the first -a8 mode at that mode's best row count, alternated A, C, C, A under the GPU load.
// split-mode "chain<N>": the alone phase also times N calls chained by the shared event (per-call cost in a chain).
// proj-<W> filters name projections of any width (past 16,384 outputs in equal chunks). Mode const-fp16-conv runs
// the program channels-first with 1x1 convs (one-output candidates).
// split-mode "recheck": the filter argument lists cells candidate:rows:share+share (e.g. attn-swa:1:5+7.5+10), each
// split in the first alone-mode and timed against the GPU alone in 6 interleaved rounds with an A/A pair per round.
// Alone: every alone-mode at rows 1, 4, 16 and 512, the median of `evaluations` (60) after 10 warm-up, min and max.
// Split, at rows 1, 4 and 16 in the split-mode: the GPU's part is the stream kernel of AneBench.hpp reading the
// GPU's share of the candidate's weights as MLX 4-bit bytes (4.5 bits a weight), the ANE's part the candidate with
// every intermediate/output dimension it splits cut to the share (multiples of 64); one step commits the GPU read,
// runs the ANE evaluation, and waits for both. Two GPU-alone windows of the whole candidate (share 0) come first, A/A:
// their difference is the noise, and a share beats the GPU alone when its median step is shorter than the faster
// window by more than that difference. Every program's output is checked against a CPU fp32 reference over the same
// (dequantized) weights on up to 4 of its rows (the control); a failed control makes the case INVALID. logfmt lines
// go to stdout and ~/.omlx/logs/ec_ane_drafter_bench.log (tool=ane-split).
#include "AneBench.hpp"

namespace {

constexpr uint32_t kSplitToolRev = 5;
constexpr uint32_t kHidden = 2816;
constexpr double kGpuBytesPerWeight = 4.5 / 8.0;
constexpr uint32_t kAloneRows[] = {1, 4, 16, 512}, kSplitRows[] = {1, 4, 16};
constexpr uint32_t kSharesPercent[] = {10, 20, 30, 40, 50};
constexpr uint32_t kRounds = 6;

uint32_t r64(double value) { return std::max<uint32_t>(kRowUnit, uint32_t(std::lround(value / kRowUnit)) * kRowUnit); }

struct Op final {
  enum Kind { Project, GeluMul, Add } kind;
  std::string out, a, b;
  size_t matrix = 0;
};
struct Spec final {
  std::vector<std::array<uint32_t, 2>> shapes; // n, k
  std::vector<std::string> names;
  std::vector<Op> ops;
  std::vector<std::string> outputs;
  uint64_t params() const {
    uint64_t total = 0;
    for (const auto &[n, k] : shapes) total += uint64_t{n} * k;
    return total;
  }
};

// The candidate `name` with its split dimensions at `fraction`.
Spec candidate(const std::string &name, double fraction) {
  Spec s;
  const auto matrix = [&](const std::string &w, uint32_t n, uint32_t k) {
    s.shapes.push_back({n, k});
    s.names.push_back(w);
    return s.shapes.size() - 1;
  };
  const auto project = [&](const std::string &out, const std::string &w, uint32_t n, uint32_t k,
                           const std::string &in) { s.ops.push_back({Op::Project, out, in, "", matrix(w, n, k)}); };
  const auto ffn = [&](const std::string &p, uint32_t inter, const std::string &in = "x") {
    project(p + "g", "w" + p + "g", inter, kHidden, in);
    project(p + "u", "w" + p + "u", inter, kHidden, in);
    s.ops.push_back({Op::GeluMul, p + "a", p + "g", p + "u"});
    project(p + "d", "w" + p + "d", kHidden, inter, p + "a");
  };
  if (name == "ffn") {
    ffn("f", r64(2112 * fraction));
    s.outputs = {"fd"};
  } else if (name.rfind("proj-", 0) == 0) {
    // One projection 2816 -> W (the per-call cost fit's and the size sweep's): past kMostRows outputs, in chunks of
    // equal width (W rounded up to a multiple of the chunk count) as the head's ("y" is the program's output, so
    // the parts are pj<c>).
    const uint32_t width = std::max(1u, uint32_t(std::stoul(name.substr(5)) * fraction)),
                   chunks = (width + kMostRows - 1) / kMostRows, chunk = (width + chunks - 1) / chunks;
    for (uint32_t c = 0; c < chunks; ++c) {
      const std::string part = "pj" + std::to_string(c);
      project(part, "wp" + std::to_string(c), chunk, kHidden, "x");
      s.outputs.push_back(part);
    }
  } else if (name.rfind("ffn-stack-", 0) == 0) {
    // N dense FFN layers in one program, each with its residual: h' = h + ffn(h).
    const uint32_t layers = uint32_t(std::stoul(name.substr(10)));
    std::string h = "x";
    for (uint32_t l = 0; l < layers; ++l) {
      const std::string p = "f" + std::to_string(l) + "_";
      ffn(p, r64(2112 * fraction), h);
      const std::string next = "h" + std::to_string(l);
      s.ops.push_back({Op::Add, next, h, p + "d"});
      h = next;
    }
    s.outputs = {h};
  } else if (name == "attn-swa" || name == "attn-full") {
    const bool full = name == "attn-full";
    const uint32_t q = r64((full ? 8192 : 4096) * fraction), kv = r64((full ? 1024 : 2048) * fraction);
    project("q", "wq", q, kHidden, "x");
    project("k", "wk", kv, kHidden, "x");
    project("v", "wv", kv, kHidden, "x");
    project("o", "wo", kHidden, q, "q");
    s.outputs = {"o", "k", "v"};
  } else if (name.rfind("expert-part-", 0) == 0) {
    // One expert's part: gate/up 2816->inter, down inter->2816, the given intermediate width exactly (P54).
    ffn("p", uint32_t(std::max(1.0, std::stoul(name.substr(12)) * fraction)));
    s.outputs = {"pd"};
  } else if (name.rfind("experts-", 0) == 0) {
    const uint32_t count = uint32_t(std::stoul(name.substr(8))), inter = r64(704 * fraction);
    std::string sum;
    for (uint32_t e = 0; e < count; ++e) {
      const std::string p = "e" + std::to_string(e);
      ffn(p, inter);
      if (e) {
        const std::string next = "s" + std::to_string(e);
        s.ops.push_back({Op::Add, next, sum, p + "d"});
        sum = next;
      } else {
        sum = p + "d";
      }
    }
    s.outputs = {sum};
  } else if (name == "head-keep" || name == "head-full") {
    const uint32_t rows = r64((name == "head-keep" ? 181557 : 262144) * fraction);
    uint32_t chunks = (rows + kMostRows - 1) / kMostRows, chunk = 0;
    for (;; ++chunks) {
      chunk = ((rows + chunks - 1) / chunks + kRowUnit - 1) / kRowUnit * kRowUnit;
      if (chunk <= kMostRows) break;
    }
    for (uint32_t c = 0; c < chunks; ++c) {
      const std::string l = "l" + std::to_string(c);
      project(l, "wh" + std::to_string(c), chunk, kHidden, "x");
      s.outputs.push_back(l);
    }
  } else {
    throw std::invalid_argument("unknown candidate " + name);
  }
  return s;
}

struct Layer final {
  Spec spec;
  Mode mode;
  uint32_t rows = 0;
  bool widthConcat = false;
  uint32_t outputRows = 0;              // the output surface's rows
  std::map<std::string, uint32_t> size; // an activation's channels
  ane::Surface input, output;
  std::vector<Matrix> matrices;
  std::vector<uint8_t> blob;
  std::string mil, function;
  uint64_t weightBytes() const {
    uint64_t bytes = 0;
    for (const Matrix &m : matrices) bytes += m.bytes;
    return bytes;
  }
};

Layer build(metal::MetalBackend &backend, Spec spec, const Mode &mode, uint32_t rows, uint64_t seed,
            const std::string &function) {
  Layer L;
  L.spec = std::move(spec);
  L.mode = mode;
  L.rows = rows;
  const uint32_t R = rows;
  Blob blob;
  for (size_t i = 0; i < L.spec.shapes.size(); ++i)
    L.matrices.push_back(makeMatrix(backend, L.spec.names[i], L.spec.shapes[i][0], L.spec.shapes[i][1], mode, seed,
                                    blob));
  L.blob = blob.finish();
  L.size["x"] = kHidden;
  for (const Op &op : L.spec.ops)
    L.size[op.out] = op.kind == Op::Project ? L.matrices[op.matrix].n : L.size.at(op.a);
  uint32_t total = 0;
  for (const std::string &o : L.spec.outputs) total += L.size.at(o);
  L.widthConcat = L.spec.outputs.size() > 1 && total > kMostRows;
  L.outputRows = L.widthConcat ? L.size.at(L.spec.outputs[0]) : total;
  const uint32_t outputWidth = L.widthConcat ? uint32_t(L.spec.outputs.size()) * R : R;
  L.input = ane::Surface::create(backend, kHidden, R, Element::Float16);
  L.output = ane::Surface::create(backend, L.outputRows, outputWidth, Element::Float16);
  auto *in = static_cast<uint8_t *>(L.input.buffer.contents());
  for (uint32_t row = 0; row < kHidden; ++row)
    for (uint32_t r = 0; r < R; ++r)
      reinterpret_cast<_Float16 *>(in + uint64_t{row} * L.input.strideBytes)[r] = _Float16(uniform(seed));

  std::string params = L.input.bufferType(kHidden, R) + " x", body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  line(f16t(kHidden, R) + " x_t = tensor_buffer_to_tensor<ios17>(input = x)");
  const bool surfInt8 = mode.kind == Mode::Surf && mode.bits == 8, surfFp16 = mode.kind == Mode::Surf && mode.bits == 16;
  const bool conv = mode.conv;
  if (conv && (mode.kind != Mode::ConstFp16 || L.spec.outputs.size() != 1))
    throw std::invalid_argument("conv takes fp16 constants and one output");
  if (conv)
    line(actType(true, kHidden, R) + " x_c = reshape(x = x_t, shape = tensor<int32, [4]>([1, " +
         std::to_string(kHidden) + ", 1, " + std::to_string(R) + "]))");
  for (const Matrix &m : L.matrices) {
    for (const std::string &text : m.definition) line(text);
    if (conv) line(convWeight(m.name, m.n, m.k));
    if (!m.weights) continue;
    params += ", " + m.weights->bufferType(m.n, m.k) + " " + m.name;
    line(std::string("tensor<") + ane::Surface::milType(m.weights->element) + ", " + dims(m.n, m.k) + "> " + m.name +
         "_t = tensor_buffer_to_tensor<ios17>(input = " + m.name + ")");
    if (surfInt8) {
      line(f16t(m.n, m.k) + " " + m.name + "_w = dequantize(input = " + m.name + "_t, scale = " + fp16(1.0 / 128.0) +
           ")");
      line(blobConst("fp16", dims(m.n, 1), m.name + "_s", m.scaleOffset));
    }
  }
  const auto ref = [&](const std::string &name) { return name == "x" ? std::string(conv ? "x_c" : "x_t") : name; };
  std::map<std::string, bool> quantized; // a8: the inputs already quantized
  for (const Op &op : L.spec.ops) {
    const std::string T = actType(conv, L.size.at(op.out), R) + " ";
    if (op.kind == Op::Project) {
      const Matrix &m = L.matrices[op.matrix];
      if (conv) {
        line(T + op.out + " = " + conv1x1(m.name + "_c", ref(op.a)));
        continue;
      }
      if (mode.a8 && !quantized[op.a]) {
        quantizeActivationsMil(line, ref(op.a), m.k, R);
        quantized[op.a] = true;
      }
      const int steps = int(mode.rowScaled()) + int(mode.a8);
      const auto name = [&](int step) { return step == steps ? op.out : op.out + "_m" + std::to_string(step); };
      line(f16t(m.n, R) + " " + name(0) + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " +
           m.name + (surfFp16 ? "_t" : "_w") + ", y = " + ref(op.a) + (mode.a8 ? "_a" : "") + ")");
      int step = 0;
      if (mode.rowScaled()) line(T + name(step + 1) + " = mul(x = " + name(step) + ", y = " + m.name + "_s)"), ++step;
      if (mode.a8) line(T + name(step + 1) + " = mul(x = " + name(step) + ", y = " + ref(op.a) + "_as)"), ++step;
    } else if (op.kind == Op::Add) {
      line(T + op.out + " = add(x = " + ref(op.a) + ", y = " + ref(op.b) + ")");
    } else {
      const std::string g = op.a, p = op.out + "_";
      line(T + p + "2 = mul(x = " + g + ", y = " + g + ")");
      line(T + p + "3 = mul(x = " + p + "2, y = " + fp16(0.044715) + ")");
      line(T + p + "4 = add(x = " + p + "3, y = " + fp16(1.0) + ")");
      line(T + p + "5 = mul(x = " + g + ", y = " + p + "4)");
      line(T + p + "6 = mul(x = " + p + "5, y = " + fp16(0.7978845608028654) + ")");
      line(T + p + "7 = tanh(x = " + p + "6)");
      line(T + p + "8 = add(x = " + p + "7, y = " + fp16(1.0) + ")");
      line(T + p + "9 = mul(x = " + g + ", y = " + fp16(0.5) + ")");
      line(T + p + "e = mul(x = " + p + "9, y = " + p + "8)");
      line(T + op.out + " = mul(x = " + p + "e, y = " + op.b + ")");
    }
  }
  std::string list;
  for (const std::string &o : L.spec.outputs) list += (list.empty() ? "" : ", ") + o;
  if (conv)
    line(f16t(L.outputRows, outputWidth) + " yt = reshape(x = " + list + ", shape = tensor<int32, [4]>([1, 1, " +
         std::to_string(L.outputRows) + ", " + std::to_string(outputWidth) + "]))");
  else if (L.spec.outputs.size() == 1)
    line(f16t(L.outputRows, outputWidth) + " yt = identity(x = " + list + ")");
  else
    line(f16t(L.outputRows, outputWidth) + " yt = concat(axis = int32(" + (L.widthConcat ? "3" : "2") +
         "), interleave = bool(false), values = (" + list + "))");
  line(L.output.bufferType(L.outputRows, outputWidth) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + L.output.strides(L.outputRows) + "))");
  L.function = function;
  L.mil = "program(1.3)\n{\n    func " + function + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n}\n";
  return L;
}

// Relative RMS error and NaN count of the output against the CPU fp32 reference on up to 4 of the rows; a8: each
// projection's input rounded to its int8 grid as the program does.
std::pair<double, uint64_t> control(const Layer &L, bool a8) {
  std::vector<uint32_t> rows{0};
  for (const uint32_t r : {L.rows - 1, L.rows / 2, 1u})
    if (r < L.rows && std::ranges::find(rows, r) == rows.end()) rows.push_back(r);
  const size_t S = rows.size();
  std::map<std::string, std::vector<float>> value;
  std::vector<float> &x = value["x"];
  x.resize(uint64_t{kHidden} * S);
  const auto *in = static_cast<const uint8_t *>(L.input.buffer.contents());
  for (uint32_t c = 0; c < kHidden; ++c)
    for (size_t s = 0; s < S; ++s)
      x[c * S + s] = float(reinterpret_cast<const _Float16 *>(in + uint64_t{c} * L.input.strideBytes)[rows[s]]);
  std::vector<float> row;
  for (const Op &op : L.spec.ops) {
    std::vector<float> a = value.at(op.a);
    std::vector<float> out;
    if (op.kind == Op::Project) {
      const Matrix &m = L.matrices[op.matrix];
      if (a8) quantizeActivations(a, m.k, S);
      out.assign(uint64_t{m.n} * S, 0.0f);
      row.resize(m.k);
      for (uint32_t n = 0; n < m.n; ++n) {
        for (uint32_t k = 0; k < m.k; ++k) row[k] = m.at(n, k);
        for (size_t s = 0; s < S; ++s) {
          float sum = 0;
          for (uint32_t k = 0; k < m.k; ++k) sum += row[k] * a[k * S + s];
          out[n * S + s] = sum;
        }
      }
    } else {
      const std::vector<float> &b = value.at(op.b);
      out.resize(a.size());
      for (size_t i = 0; i < a.size(); ++i) {
        const float v = a[i];
        out[i] = op.kind == Op::Add ? v + b[i]
                                    : 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))) * b[i];
      }
    }
    value[op.out] = std::move(out);
  }
  double err = 0, ref = 0;
  uint64_t nans = 0;
  uint32_t base = 0;
  for (size_t o = 0; o < L.spec.outputs.size(); ++o) {
    const std::vector<float> &want = value.at(L.spec.outputs[o]);
    const uint32_t channels = L.size.at(L.spec.outputs[o]);
    for (uint32_t c = 0; c < channels; ++c)
      for (size_t s = 0; s < S; ++s) {
        const uint32_t surfaceRow = L.widthConcat ? c : base + c,
                       column = L.widthConcat ? uint32_t(o) * L.rows + rows[s] : rows[s];
        const auto *line = static_cast<const uint8_t *>(L.output.buffer.contents()) +
                           uint64_t{surfaceRow} * L.output.strideBytes;
        const float got = float(reinterpret_cast<const _Float16 *>(line)[column]), w = want[c * S + s];
        if (!std::isfinite(got)) ++nans;
        err += double(got - w) * (got - w);
        ref += double(w) * w;
      }
    if (!L.widthConcat) base += channels;
  }
  return {std::sqrt(err / std::max(ref, 1e-30)), nans};
}

std::optional<Mode> modeNamed(const std::string &name) {
  for (const Mode &mode : allModes())
    if (mode.name() == name) return mode;
  return std::nullopt;
}

std::vector<std::string> split(const std::string &text) {
  std::vector<std::string> items;
  std::stringstream list(text);
  for (std::string item; std::getline(list, item, ',');)
    if (!item.empty()) items.push_back(item);
  return items;
}

// A compiled, bound, controlled program; none if the compiler refused it or the control failed (logged).
struct Ready final {
  std::unique_ptr<ane::Program> program;
  std::unique_ptr<Runner> runner;
  double compileMs = 0;
};
std::optional<Ready> prepare(metal::MetalBackend &backend, Layer &L, const std::string &tag, const std::string &head,
                             uint32_t &invalid) {
  const std::filesystem::path cache =
      std::filesystem::temp_directory_path() / ("ane-split-" + std::to_string(::getpid()));
  std::filesystem::create_directories(cache);
  Ready ready;
  const auto start = AwakeClock::now();
  try {
    ready.program = std::make_unique<ane::Program>(
        L.mil, L.blob, ane::Program::Limits{std::chrono::seconds(900), [] { return false; }}, cache);
  } catch (const std::exception &error) {
    std::filesystem::remove_all(cache);
    std::string what = error.what();
    std::replace(what.begin(), what.end(), '"', '\'');
    std::replace(what.begin(), what.end(), '\n', ' ');
    emit("event=compile " + tag + " " + head + " compile_ms=" + fmt(millisecondsSince(start), 0) +
         " accepted=0 verdict=refused error=\"" + what.substr(0, 1500) + "\"");
    return std::nullopt;
  }
  std::filesystem::remove_all(cache);
  ready.compileMs = millisecondsSince(start);
  const uint32_t procedure = ready.program->procedure(L.function);
  std::vector<ane::Surface> inputs;
  for (const std::string &name : ready.program->inputs(procedure)) {
    if (name == "x") {
      inputs.push_back(L.input);
      continue;
    }
    const auto m = std::ranges::find(L.matrices, name, &Matrix::name);
    if (m == L.matrices.end() || !m->weights) throw std::runtime_error("unknown input " + name);
    inputs.push_back(*m->weights);
  }
  ready.runner = std::make_unique<Runner>(backend, *ready.program,
                                          ready.program->bind(procedure, inputs, L.output));
  std::memset(L.output.buffer.contents(), 0x7e, L.output.buffer.sizeBytes()); // fp16 NaN pattern
  ready.runner->run(1);
  const auto [relRms, nans] = control(L, L.mode.a8);
  const bool ok = nans == 0 && relRms <= kControlTolerance;
  // a8: the program against the fp32 reference, the int8 activations' extra error included.
  const std::string a8Error = L.mode.a8 ? " ane_rel_rms_vs_fp=" + fmt(control(L, false).first, 5) : "";
  emit("event=control " + tag + " " + head + " compile_load_ms=" + fmt(ready.compileMs, 0) + " nan=" +
       std::to_string(nans) + " rel_rms=" + fmt(relRms, 5) + " tolerance=" + fmt(kControlTolerance, 2) + a8Error +
       " verdict=" + (ok ? "ok" : "INVALID(control)"));
  if (!ok) {
    purge(*ready.program);
    ++invalid;
    return std::nullopt;
  }
  return ready;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 4 || argc > 7) {
      std::fprintf(stderr, "usage: ane-split-benchmark <metallib> <alone-modes> <split-mode|none> [evaluations] "
                           "[candidate-filter[,...]] [alone-rows, e.g. 1+4+16+512]\n");
      return 2;
    }
    std::vector<uint32_t> aloneRows(std::begin(kAloneRows), std::end(kAloneRows));
    if (argc == 7) {
      aloneRows.clear();
      std::stringstream list(argv[6]);
      for (std::string item; std::getline(list, item, '+');) aloneRows.push_back(uint32_t(std::stoul(item)));
    }
    const bool rounds = std::string(argv[3]) == "rounds", recheck = std::string(argv[3]) == "recheck";
    // chain<N>: the alone phase also times N calls chained by the shared event (no split).
    const uint32_t chainDepth =
        std::string(argv[3]).rfind("chain", 0) == 0 ? uint32_t(std::stoul(std::string(argv[3]).substr(5))) : 0;
    const bool splitting = std::string(argv[3]) != "none" && !rounds && !recheck && !chainDepth;
    std::vector<Mode> aloneModes;
    for (const std::string &name : split(argv[2])) {
      const auto mode = modeNamed(name);
      if (!mode) {
        std::fprintf(stderr, "unknown mode %s\n", name.c_str());
        return 2;
      }
      aloneModes.push_back(*mode);
    }
    // recheck: the split runs in the first alone-mode.
    const auto splitMode = recheck ? std::optional<Mode>(aloneModes.at(0)) : modeNamed(splitting ? argv[3] : "const-fp16");
    if (!splitMode) {
      std::fprintf(stderr, "unknown mode %s\n", argv[3]);
      return 2;
    }
    const uint32_t evaluations = argc >= 5 ? uint32_t(std::stoul(argv[4])) : 60;
    const std::vector<std::string> filters = argc >= 6 ? split(argv[5]) : std::vector<std::string>{};
    if (const char *home = std::getenv("HOME")) {
      const std::filesystem::path dir = std::filesystem::path(home) / ".omlx" / "logs";
      std::filesystem::create_directories(dir);
      logFile = std::fopen((dir / "ec_ane_drafter_bench.log").c_str(), "a");
    }
    const std::string run = std::to_string(::time(nullptr)) + "_" + std::to_string(::getpid());
    const std::string tag = "tool=ane-split tool_rev=" + std::to_string(kSplitToolRev) + " run=" + run;
    try {
      if (const auto why = ane::unavailable()) {
        emit("event=start " + tag + " verdict=INVALID(ane_unavailable) reason=\"" + *why + "\"");
        return 1;
      }
      metal::MetalBackend backend(argv[1]);
      GpuStream gpu;
      std::vector<std::string> candidates;
      for (const char *name : {"ffn", "attn-swa", "attn-full", "experts-1", "experts-4", "experts-8", "experts-16",
                               "head-keep", "head-full", "expert-part-704", "expert-part-352", "expert-part-176",
                               "expert-part-88", "ffn-stack-30", "proj-36", "proj-178", "proj-355", "proj-710",
                               "proj-1776", "proj-3551", "proj-7102"})
      {
        // The expert parts, the FFN stack and the projections run only when a filter starting with their group's
        // prefix names them ("ffn" does not select ffn-stack-30).
        const std::string n = name;
        std::string group;
        for (const char *prefix : {"expert-part-", "ffn-stack-", "proj-"})
          if (n.rfind(prefix, 0) == 0) group = prefix;
        const bool selected =
            group.empty() ? filters.empty() || std::ranges::any_of(filters, [&](const std::string &f) {
              return n.find(f) != std::string::npos;
            })
                          : std::ranges::any_of(filters, [&](const std::string &f) {
                              return n.find(f) != std::string::npos && f.rfind(group, 0) == 0;
                            });
        if (selected) candidates.push_back(name);
      }
      // A filter proj-<W> names a projection of any width.
      for (const std::string &f : filters)
        if (f.rfind("proj-", 0) == 0 && f.size() > 5 && std::isdigit(static_cast<unsigned char>(f[5])) &&
            std::ranges::find(candidates, f) == candidates.end())
          candidates.push_back(f);
      std::string modeList;
      for (const Mode &mode : aloneModes) modeList += (modeList.empty() ? "" : ",") + mode.name();
      emit("event=start " + tag + " candidates=" + std::to_string(candidates.size()) + " alone_modes=" + modeList +
           " split_mode=" + splitMode->name() + " evaluations=" + std::to_string(evaluations) +
           " gpu_part=stream_kernel_4.5bit_bytes gpu_shared_with_live_engine=1 " + resources());
      uint32_t invalid = 0, step = 0;
      // Before each program: every earlier one is purged, so stopping here leaves nothing behind.
      const auto guard = [&](const std::string &next) {
        if (resourcesOk()) return;
        emit("event=guard " + tag + " next=\"" + next + "\" " + resources() +
             " " + kResourceFloors + " verdict=INVALID(resources)");
        throw std::runtime_error("resources below the guard's floors");
      };
      const auto ident = [](std::string text) {
        std::replace(text.begin(), text.end(), '-', '_');
        return text;
      };
      // One timing window of an arm: 3 warm-up calls, then single calls until `evaluations` are done or 4 s have
      // passed with at least 10.
      const auto window = [&](Ready &arm) {
        for (uint32_t i = 0; i < 3; ++i) arm.runner->run(1);
        std::vector<double> times;
        const auto start = AwakeClock::now();
        while (times.size() < evaluations && (times.size() < 10 || millisecondsSince(start) < 4000))
          times.push_back(arm.runner->run(1));
        return times;
      };
      const auto prepareArms = [&](const std::string &name, uint32_t rows, const std::string &base,
                                   std::vector<Layer> &layers, std::vector<std::optional<Ready>> &arms) {
        layers.reserve(aloneModes.size()); // the runners bind the layers' surfaces: no reallocation
        for (const Mode &mode : aloneModes) {
          const std::string head = base + " mode=" + mode.name();
          guard(head);
          emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
          layers.push_back(build(backend, candidate(name, 1.0), mode, rows, 0x5eed4000ull + step,
                                 "rounds_" + ident(name) + "_" + ident(mode.name()) + "_r" + std::to_string(rows) +
                                     "_rev" + std::to_string(kSplitToolRev)));
          arms.push_back(prepare(backend, layers.back(), tag, head, invalid));
        }
      };
      const auto purgeArms = [&](std::vector<std::optional<Ready>> &arms) {
        for (auto &arm : arms)
          if (arm) purge(*arm->program);
      };
      // The first alone-mode's single-call medians at the first alone-row count, per weight count: the fit
      // step = intercept + slope x weights over every case (the per-call fixed cost is the intercept).
      std::vector<std::pair<double, double>> fitPoints;
      if (recheck) {
        // Cells "candidate:rows:share+share+..." (the filter argument): per cell, the GPU alone and the split at
        // every share in kRounds interleaved rounds (order forward, then reversed), each opened by an A/A pair of
        // the GPU alone; per share the median, min and max of the round medians and of its ratio to the round's GPU
        // alone (result=gain only when every round's ratio is below 1 by more than the largest A/A spread).
        for (const std::string &cell : filters) {
          const auto first = cell.find(':'), second = cell.find(':', first + 1);
          const std::string name = cell.substr(0, first);
          const uint32_t rows = uint32_t(std::stoul(cell.substr(first + 1, second - first - 1)));
          std::vector<double> shares;
          std::stringstream list(cell.substr(second + 1));
          for (std::string item; std::getline(list, item, '+');) shares.push_back(std::stod(item));
          const uint64_t params = candidate(name, 1.0).params(),
                         gpuBytes = uint64_t(double(params) * kGpuBytesPerWeight);
          const std::string base = "phase=recheck candidate=" + name + " mode=" + splitMode->name() + " rows=" +
                                   std::to_string(rows);
          std::vector<Layer> layers;
          layers.reserve(shares.size()); // the runners bind the layers' surfaces: no reallocation
          std::vector<std::optional<Ready>> arms;
          std::vector<uint64_t> gpuShares;
          for (const double share : shares) {
            const std::string head = base + " share_pct=" + fmt(share, 1);
            guard(head);
            emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
            std::string percent = fmt(share, 1);
            std::replace(percent.begin(), percent.end(), '.', 'p');
            layers.push_back(build(backend, candidate(name, share / 100.0), *splitMode, rows, 0x5eed5000ull + step,
                                   "recheck_" + ident(name) + "_r" + std::to_string(rows) + "_p" + percent + "_rev" +
                                       std::to_string(kSplitToolRev)));
            arms.push_back(prepare(backend, layers.back(), tag, head, invalid));
            const double aneFraction = double(layers.back().spec.params()) / double(params);
            gpuShares.push_back(uint64_t(double(gpuBytes) * std::max(0.0, 1.0 - aneFraction)));
            emit("event=recheck_arm " + tag + " " + head + " ane_fraction=" + fmt(aneFraction, 4) + " gpu_share_mib=" +
                 mib(gpuShares.back()) + " verdict=" + (arms.back() ? "ok" : "INVALID(prepare)"));
          }
          // One window: warm-up, then steps until `evaluations` are done or 4 s have passed with at least 10. Arm
          // -1 is the GPU alone reading every byte.
          const auto stepWindow = [&](int arm) {
            const auto once = [&] {
              const auto start = AwakeClock::now();
              id<MTLCommandBuffer> command = gpu.read(arm < 0 ? gpuBytes : gpuShares[size_t(arm)]);
              if (arm >= 0) arms[size_t(arm)]->runner->run(1);
              [command waitUntilCompleted];
              return millisecondsSince(start);
            };
            for (uint32_t i = 0; i < 3; ++i) once();
            std::vector<double> walls;
            const auto start = AwakeClock::now();
            while (walls.size() < evaluations && (walls.size() < 10 || millisecondsSince(start) < 4000))
              walls.push_back(once());
            return stats(walls);
          };
          const size_t m = shares.size();
          std::vector<double> gpuMedians;
          std::vector<std::vector<double>> ratios(m), medians(m);
          double aaMax = 0;
          for (uint32_t r = 0; r < kRounds; ++r) {
            const Stats a1 = stepWindow(-1), a2 = stepWindow(-1);
            const double aa = std::fabs(a1.median - a2.median) / ((a1.median + a2.median) / 2);
            aaMax = std::max(aaMax, aa);
            emit("event=recheck_aa " + tag + " " + base + " round=" + std::to_string(r + 1) + " " +
                 statFields("a1", a1) + " " + statFields("a2", a2) + " aa_spread=" + fmt(aa, 4) + " verdict=ok");
            // The GPU alone, then the shares, forward in odd rounds; the shares reversed, then the GPU alone, in even.
            std::vector<int> order{-1};
            for (size_t i = 0; i < m; ++i) order.push_back(int(i));
            if (r % 2) std::reverse(order.begin(), order.end());
            double gpuAlone = 0;
            std::vector<double> got(m, 0);
            for (const int arm : order) {
              if (arm >= 0 && !arms[size_t(arm)]) continue;
              const Stats s = stepWindow(arm);
              (arm < 0 ? gpuAlone : got[size_t(arm)]) = s.median;
              emit("event=recheck_window " + tag + " " + base + " round=" + std::to_string(r + 1) + " arm=" +
                   (arm < 0 ? std::string("gpu_alone") : "share_" + fmt(shares[size_t(arm)], 1)) + " " +
                   statFields("wall", s) + " verdict=ok");
            }
            gpuMedians.push_back(gpuAlone);
            for (size_t i = 0; i < m; ++i)
              if (got[i] > 0) medians[i].push_back(got[i]), ratios[i].push_back(got[i] / gpuAlone);
          }
          const Stats gpuStats = stats(gpuMedians);
          for (size_t i = 0; i < m; ++i) {
            if (ratios[i].size() != kRounds) continue;
            const Stats per = stats(medians[i]), ratio = stats(ratios[i]);
            const std::string result = ratio.max < 1.0 && 1.0 - ratio.max > aaMax   ? "gain"
                                       : ratio.min > 1.0 && ratio.min - 1.0 > aaMax ? "slower"
                                                                                    : "within_noise";
            emit("event=recheck_summary " + tag + " " + base + " share_pct=" + fmt(shares[i], 1) + " rounds=" +
                 std::to_string(kRounds) + " " + statFields("gpu_alone_round_median", gpuStats) + " " +
                 statFields("split_round_median", per) + " " + statFields("ratio", ratio) + " aa_spread_max=" +
                 fmt(aaMax, 4) + " result=" + result + " verdict=ok");
          }
          for (auto &arm : arms)
            if (arm) purge(*arm->program);
        }
        candidates.clear();
      }
      for (const std::string &name : candidates) {
        const uint64_t params = candidate(name, 1.0).params();
        if (rounds) {
          // Interleaved rounds: arm order forward, then reversed; each round starts with an A/A pair of the first
          // arm (the reference). An arm gains when its ratio to the reference stays below 1 in every round by more
          // than the largest A/A spread.
          const size_t a8Arm = size_t(std::ranges::find_if(aloneModes, [](const Mode &m) { return m.a8; }) -
                                      aloneModes.begin());
          double bestRatio = INFINITY;
          uint32_t bestRows = 0;
          for (const uint32_t rows : aloneRows) {
            const std::string base = "phase=rounds candidate=" + name + " rows=" + std::to_string(rows);
            std::vector<Layer> layers;
            std::vector<std::optional<Ready>> arms;
            prepareArms(name, rows, base, layers, arms);
            if (!arms[0]) {
              emit("event=rounds_summary " + tag + " " + base + " verdict=INVALID(reference_arm_failed)");
              purgeArms(arms);
              continue;
            }
            const size_t m = aloneModes.size();
            std::vector<std::vector<double>> medians(m);
            double aaMax = 0;
            for (uint32_t r = 0; r < kRounds; ++r) {
              const Stats a1 = stats(window(*arms[0])), a2 = stats(window(*arms[0]));
              const double aa = std::fabs(a1.median - a2.median) / ((a1.median + a2.median) / 2);
              aaMax = std::max(aaMax, aa);
              emit("event=round_aa " + tag + " " + base + " round=" + std::to_string(r + 1) + " " +
                   statFields("a1", a1) + " " + statFields("a2", a2) + " aa_spread=" + fmt(aa, 4) + " verdict=ok");
              for (size_t j = 0; j < m; ++j) {
                const size_t i = r % 2 ? m - 1 - j : j;
                if (!arms[i]) continue;
                const std::vector<double> times = window(*arms[i]);
                const Stats s = stats(times);
                medians[i].push_back(s.median);
                emit("event=round_window " + tag + " " + base + " mode=" + aloneModes[i].name() + " round=" +
                     std::to_string(r + 1) + " position=" + std::to_string(j + 1) + " n=" +
                     std::to_string(times.size()) + " " + statFields("step", s) + " weights_g_per_s_at_median=" +
                     fmt(double(params) * 1e-6 / s.median, 1) + " tops_at_median=" +
                     fmt(2.0 * double(params) * rows * 1e-9 / s.median, 2) + " verdict=ok");
              }
            }
            for (size_t i = 0; i < m; ++i) {
              if (medians[i].size() != kRounds) continue;
              std::vector<double> ratios;
              for (uint32_t r = 0; r < kRounds; ++r) ratios.push_back(medians[i][r] / medians[0][r]);
              const Stats per = stats(medians[i]), ratio = stats(ratios);
              const std::string verdict = i == 0                                         ? "reference"
                                          : ratio.max < 1.0 && 1.0 - ratio.max > aaMax   ? "gain"
                                          : ratio.min > 1.0 && ratio.min - 1.0 > aaMax   ? "slower"
                                                                                         : "within_noise";
              emit("event=rounds_summary " + tag + " " + base + " mode=" + aloneModes[i].name() + " rounds=" +
                   std::to_string(kRounds) + " " + statFields("round_median", per) + " " +
                   statFields("ratio_to_" + aloneModes[0].name(), ratio) + " aa_spread_max=" + fmt(aaMax, 4) +
                   " result=" + verdict + " verdict=ok");
              if (i == a8Arm && ratio.median < bestRatio) bestRatio = ratio.median, bestRows = rows;
            }
            purgeArms(arms);
          }
          // Under the live GPU load: the reference and the first -a8 arm at their best row count, alternated.
          if (a8Arm < aloneModes.size() && bestRows) {
            const std::string base = "phase=rounds_gpu_load candidate=" + name + " rows=" + std::to_string(bestRows);
            std::vector<Layer> layers;
            std::vector<std::optional<Ready>> arms;
            prepareArms(name, bestRows, base, layers, arms);
            if (arms[0] && arms[a8Arm]) {
              gpu.start();
              sleepSeconds(2.0); // the GPU's clocks ramp up
              const auto g0 = gpu.mark();
              sleepSeconds(2.0);
              const double gpuAlone = GpuStream::rate(g0, gpu.mark());
              std::vector<double> got; // medians in the order A, C, C, A
              for (const size_t i : {size_t{0}, a8Arm, a8Arm, size_t{0}}) {
                const auto b0 = gpu.mark();
                const Stats s = stats(window(*arms[i]));
                const double busy = GpuStream::rate(b0, gpu.mark());
                emit("event=rounds_gpu_window " + tag + " " + base + " mode=" + aloneModes[i].name() + " " +
                     statFields("step", s) + " gpu_alone_gbps=" + fmt(gpuAlone, 1) + " gpu_with_ane_gbps=" +
                     fmt(busy, 1) + " gpu_drop=" + fmt(1.0 - busy / gpuAlone, 3) + " verdict=ok");
                got.push_back(s.median);
              }
              gpu.stop();
              emit("event=rounds_gpu_summary " + tag + " " + base + " mode=" + aloneModes[a8Arm].name() +
                   " ratio_to_" + aloneModes[0].name() + "_pair1=" + fmt(got[1] / got[0], 3) + " ratio_to_" +
                   aloneModes[0].name() + "_pair2=" + fmt(got[2] / got[3], 3) + " verdict=ok");
            }
            purgeArms(arms);
          }
          continue;
        }
        // Alone.
        for (const Mode &mode : aloneModes)
          for (const uint32_t rows : aloneRows) {
            const std::string head = "phase=alone candidate=" + name + " mode=" + mode.name() + " rows=" +
                                     std::to_string(rows);
            guard(head);
            emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
            Layer L = build(backend, candidate(name, 1.0), mode, rows, 0x5eed1000ull + step,
                            "alone_" + ident(name) + "_" + ident(mode.name()) + "_r" + std::to_string(rows) + "_rev" +
                                std::to_string(kSplitToolRev));
            auto ready = prepare(backend, L, tag, head, invalid);
            if (!ready) continue;
            for (uint32_t i = 0; i < kWarmup; ++i) ready->runner->run(1);
            std::vector<double> times;
            for (uint32_t i = 0; i < evaluations; ++i) times.push_back(ready->runner->run(1));
            const Stats s = stats(times);
            if (&mode == &aloneModes[0] && rows == aloneRows[0]) fitPoints.push_back({double(params), s.median});
            if (chainDepth) {
              std::vector<double> chained;
              const auto start = AwakeClock::now();
              while (chained.size() < evaluations && (chained.size() < 10 || millisecondsSince(start) < 8000))
                chained.push_back(ready->runner->run(chainDepth));
              const Stats c = stats(chained);
              emit("event=chain " + tag + " " + head + " depth=" + std::to_string(chainDepth) + " params=" +
                   std::to_string(params) + " " + statFields("chain_total", c) + " per_call_ms=" +
                   fmt(c.median / chainDepth, 4) + " single_call_ms=" + fmt(s.median, 4) + " verdict=ok");
            }
            emit("event=alone " + tag + " " + head + " params=" + std::to_string(params) + " weight_mib=" +
                 mib(L.weightBytes()) + " compile_load_ms=" + fmt(ready->compileMs, 0) + " " + statFields("step", s) +
                 " weight_gbps_at_median=" + fmt(double(L.weightBytes()) / 1e6 / s.median, 1) + " verdict=ok");
            purge(*ready->program);
          }
        // Split.
        const uint64_t gpuBytes = uint64_t(double(params) * kGpuBytesPerWeight);
        for (const uint32_t rows : kSplitRows) {
          if (!splitting) break;
          const std::string base = "phase=split candidate=" + name + " mode=" + splitMode->name() + " rows=" +
                                   std::to_string(rows);
          const auto gpuAlone = [&] {
            std::vector<double> walls;
            for (uint32_t i = 0; i < kWarmup; ++i) [gpu.read(gpuBytes) waitUntilCompleted];
            for (uint32_t i = 0; i < evaluations; ++i) {
              const auto start = AwakeClock::now();
              [gpu.read(gpuBytes) waitUntilCompleted];
              walls.push_back(millisecondsSince(start));
            }
            return stats(walls);
          };
          const Stats a1 = gpuAlone(), a2 = gpuAlone();
          const double best = std::min(a1.median, a2.median), noise = std::fabs(a1.median - a2.median);
          emit("event=split_aa " + tag + " " + base + " gpu_bytes_mib=" + mib(gpuBytes) + " " +
               statFields("a1", a1) + " " + statFields("a2", a2) + " aa_noise_ms=" + fmt(noise) +
               " gpu_alone_gbps=" + fmt(double(gpuBytes) / 1e6 / best, 1) + " verdict=ok");
          for (const uint32_t percent : kSharesPercent) {
            const std::string head = base + " share_pct=" + std::to_string(percent);
            guard(head);
            emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
            Layer L = build(backend, candidate(name, percent / 100.0), *splitMode, rows, 0x5eed2000ull + step,
                            "split_" + ident(name) + "_" + ident(splitMode->name()) + "_r" + std::to_string(rows) + "_p" +
                                std::to_string(percent) + "_rev" + std::to_string(kSplitToolRev));
            auto ready = prepare(backend, L, tag, head, invalid);
            if (!ready) continue;
            const double aneFraction = double(L.spec.params()) / double(params);
            const uint64_t gpuShare = uint64_t(double(gpuBytes) * std::max(0.0, 1.0 - aneFraction));
            for (uint32_t i = 0; i < kWarmup; ++i) {
              id<MTLCommandBuffer> command = gpu.read(gpuShare);
              ready->runner->run(1);
              [command waitUntilCompleted];
            }
            std::vector<double> walls, gpuMs, aneMs;
            const auto window = AwakeClock::now();
            for (uint32_t i = 0; i < evaluations && millisecondsSince(window) < 25000; ++i) {
              const auto start = AwakeClock::now();
              id<MTLCommandBuffer> command = gpu.read(gpuShare);
              aneMs.push_back(ready->runner->run(1));
              [command waitUntilCompleted];
              walls.push_back(millisecondsSince(start));
              gpuMs.push_back((command.GPUEndTime - command.GPUStartTime) * 1000.0);
            }
            const Stats w = stats(walls), g = stats(gpuMs), a = stats(aneMs);
            const bool beats = best - w.median > noise;
            emit("event=split " + tag + " " + head + " ane_fraction=" + fmt(aneFraction, 3) + " ane_weight_mib=" +
                 mib(L.weightBytes()) + " gpu_share_mib=" + mib(gpuShare) + " " + statFields("wall", w) + " " +
                 statFields("gpu", g) + " " + statFields("ane", a) + " gpu_alone_ms=" + fmt(best) +
                 " aa_noise_ms=" + fmt(noise) + " speedup=" + fmt(best / w.median) + " equiv_gbps=" +
                 fmt(double(gpuBytes) / 1e6 / w.median, 1) + " total_gbps=" +
                 fmt(double(gpuShare + L.weightBytes()) / 1e6 / w.median, 1) + " gpu_gbps=" +
                 fmt(double(gpuShare) / 1e6 / g.median, 1) + " beats_gpu_alone=" + (beats ? "1" : "0") +
                 " verdict=" + (walls.size() >= 50 ? "ok" : "INVALID(fewer_than_50)"));
            purge(*ready->program);
          }
        }
      }
      if (fitPoints.size() >= 3) {
        // Least squares of the single-call median (ms) on the weight count.
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const auto &[x, y] : fitPoints) sx += x, sy += y, sxx += x * x, sxy += x * y;
        const double count = double(fitPoints.size()), slope = (count * sxy - sx * sy) / (count * sxx - sx * sx),
                     intercept = (sy - slope * sx) / count;
        std::string residuals;
        double worst = 0;
        for (const auto &[x, y] : fitPoints) {
          const double r = y - (intercept + slope * x);
          worst = std::max(worst, std::fabs(r));
          residuals += (residuals.empty() ? "" : ",") + fmt(x * 1e-6, 2) + "M:" + fmt(r * 1000.0, 1);
        }
        emit("event=fit " + tag + " mode=" + aloneModes[0].name() + " rows=" + std::to_string(aloneRows[0]) +
             " points=" + std::to_string(fitPoints.size()) + " intercept_ms=" + fmt(intercept, 4) +
             " slope_ms_per_mweight=" + fmt(slope * 1e6, 4) + " weights_g_per_s_marginal=" +
             fmt(1e-6 / slope, 1) + " max_abs_residual_us=" + fmt(worst * 1000.0, 1) + " residuals_us=" + residuals +
             " verdict=ok");
      }
      emit("event=done " + tag + " invalid=" + std::to_string(invalid) +
           " verdict=" + (invalid ? "INVALID(" + std::to_string(invalid) + "_cases)" : std::string("ok")));
      return invalid ? 1 : 0;
    } catch (const std::exception &error) {
      emit("event=error " + tag + " verdict=INVALID(exception) error=\"" + std::string(error.what()) + "\"");
      return 1;
    }
  }
}
