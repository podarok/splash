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
// split-mode "prefill": the filter argument lists cells ffn:rows:share+share; the dense FFN of `rows` prompt rows on
// the GPU's own prefill kernels (ops::Linear::addSwiGlu, af4g64, controlled against CPU fp32) alone, on the ANE alone,
// and split by rows (the ANE share % of them), 5 interleaved rounds with an A/A pair of the GPU alone each.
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
#include "../tests/engine/AttentionFixture.hpp"
#include "../tests/engine/GgufFormatReference.hpp"
#include "../tests/engine/MoeFixture.hpp"
#include "../tests/engine/MoeStep.hpp"
#include "metal/CommandGraph.hpp"
#include "model/ExpertStore.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Gemma4Ffn.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <numeric>
#include <tuple>

namespace {

constexpr uint32_t kSplitToolRev = 9;
constexpr uint32_t kHidden = 2816;
constexpr double kGpuBytesPerWeight = 4.5 / 8.0;
constexpr uint32_t kAloneRows[] = {1, 4, 16, 512}, kSplitRows[] = {1, 4, 16};
constexpr uint32_t kSharesPercent[] = {10, 20, 30, 40, 50};
constexpr uint32_t kRounds = 6;

uint32_t r64(double value) { return std::max<uint32_t>(kRowUnit, uint32_t(std::lround(value / kRowUnit)) * kRowUnit); }

struct Op final {
  enum Kind { Project, GeluMul, SiluMul, Add, Tile4 } kind;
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
    // N dense FFN layers in one program, summed: h' = h + ffn_l(x). Each reads x, not h: without the model's norms,
    // random layers' outputs grow past fp16 through a chain of h' = h + ffn(h) (NaN by 30 layers, run
    // 1797264027_35312).
    const uint32_t layers = uint32_t(std::stoul(name.substr(10)));
    std::string h = "x";
    for (uint32_t l = 0; l < layers; ++l) {
      const std::string p = "f" + std::to_string(l) + "_";
      ffn(p, r64(2112 * fraction), "x");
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
  } else if (name.rfind("d2stack-", 0) == 0 || name.rfind("d2naive-", 0) == 0) {
    // d2naive: tool_rev 8's chain (o reads q, gate and up read o, no norms), which overflowed fp16 (run
    // 1797287330_96578); kept for the CPU ranges that show where.
    // H-ANE-D2: the dense parts of N of the DFlash2 draft's sliding layers (hidden 2816, 32 query heads and 8 KV heads
    // of 128, SwiGLU 5632, two conv kernel projections of 704), named wl<i><q|k|v|o|a|m|g|u|d> for real weights. Each
    // projection reads what it reads in DFlashDraft::addLayers (DFlashDraft.cpp:310-391) at RMS 1: x stands for the
    // normalized rows (the norms' multipliers are folded into the weights' columns by d2draft), o reads the attention
    // output as its value rows (v tiled over the 4 query heads of each KV head: one key's attention), down reads
    // silu(gate) * up. The draft's depthwise conv between norm and projection is left out. Outputs: o + down summed
    // over the layers, and per layer k + v and the two kernel projections' sum, so none is pruned.
    const uint32_t count = uint32_t(std::stoul(name.substr(8)));
    std::string sum;
    for (uint32_t l = 0; l < count; ++l) {
      const std::string p = "l" + std::to_string(l);
      project(p + "q", "w" + p + "q", 4096, kHidden, "x");
      project(p + "k", "w" + p + "k", 1024, kHidden, "x");
      project(p + "v", "w" + p + "v", 1024, kHidden, "x");
      project(p + "a", "w" + p + "a", 704, kHidden, "x");
      project(p + "m", "w" + p + "m", 704, kHidden, "x");
      s.ops.push_back({Op::Tile4, p + "t", p + "v", ""});
      const bool naive = name[2] == 'n';
      project(p + "o", "w" + p + "o", kHidden, 4096, naive ? p + "q" : p + "t");
      project(p + "g", "w" + p + "g", 5632, kHidden, naive ? p + "o" : "x");
      project(p + "u", "w" + p + "u", 5632, kHidden, naive ? p + "o" : "x");
      s.ops.push_back({Op::SiluMul, p + "s", p + "g", p + "u"});
      project(p + "d", "w" + p + "d", kHidden, 5632, p + "s");
      s.ops.push_back({Op::Add, p + "kv", p + "k", p + "v"});
      s.ops.push_back({Op::Add, p + "c", p + "a", p + "m"});
      s.ops.push_back({Op::Add, p + "od", p + "o", p + "d"});
      if (l) {
        s.ops.push_back({Op::Add, "sum" + std::to_string(l), sum, p + "od"});
        sum = "sum" + std::to_string(l);
      } else {
        sum = p + "od";
      }
    }
    s.outputs = {sum};
    for (uint32_t l = 0; l < count; ++l)
      s.outputs.push_back("l" + std::to_string(l) + "kv"), s.outputs.push_back("l" + std::to_string(l) + "c");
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
    L.size[op.out] = op.kind == Op::Project ? L.matrices[op.matrix].n
                     : op.kind == Op::Tile4 ? 4 * L.size.at(op.a)
                                            : L.size.at(op.a);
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
    } else if (op.kind == Op::Tile4) {
      line(T + op.out + " = concat(axis = int32(2), interleave = bool(false), values = (" + op.a + ", " + op.a + ", " +
           op.a + ", " + op.a + "))");
    } else if (op.kind == Op::Add) {
      line(T + op.out + " = add(x = " + ref(op.a) + ", y = " + ref(op.b) + ")");
    } else if (op.kind == Op::SiluMul) {
      const std::string g = op.a, p = op.out + "_";
      line(T + p + "s = sigmoid(x = " + g + ")");
      line(T + p + "e = mul(x = " + g + ", y = " + p + "s)");
      line(T + op.out + " = mul(x = " + p + "e, y = " + op.b + ")");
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
// `ranges`: each op's largest |value| in the reference (op_max) and the first op past fp16's 65504 (first_over_fp16).
std::pair<double, uint64_t> control(const Layer &L, bool a8, std::string *ranges = nullptr, bool everyRow = false) {
  std::string opMax, firstOver = "none";
  std::vector<uint32_t> rows{0};
  for (const uint32_t r : {L.rows - 1, L.rows / 2, 1u})
    if (r < L.rows && std::ranges::find(rows, r) == rows.end()) rows.push_back(r);
  if (everyRow) {
    rows.clear();
    for (uint32_t r = 0; r < L.rows; ++r) rows.push_back(r);
  }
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
    } else if (op.kind == Op::Tile4) {
      for (int t = 0; t < 4; ++t) out.insert(out.end(), a.begin(), a.end());
    } else {
      const std::vector<float> &b = value.at(op.b);
      out.resize(a.size());
      for (size_t i = 0; i < a.size(); ++i) {
        const float v = a[i];
        out[i] = op.kind == Op::Add       ? v + b[i]
                 : op.kind == Op::SiluMul ? v / (1.0f + std::exp(-v)) * b[i]
                                          : 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))) * b[i];
      }
    }
    if (ranges) {
      float peak = 0;
      for (const float v : out) peak = std::max(peak, std::fabs(v));
      opMax += (opMax.empty() ? "" : ",") + op.out + ":" + fmt(peak, 1);
      if (firstOver == "none" && !(peak <= 65504.0f)) firstOver = op.out;
    }
    value[op.out] = std::move(out);
  }
  if (ranges) *ranges = " op_max=" + opMax + " first_over_fp16=" + firstOver;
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
  std::string ranges;
  const auto [relRms, nans] = control(L, L.mode.a8, &ranges);
  const bool ok = nans == 0 && relRms <= kControlTolerance;
  // a8: the program against the fp32 reference, the int8 activations' extra error included.
  const std::string a8Error = L.mode.a8 ? " ane_rel_rms_vs_fp=" + fmt(control(L, false).first, 5) : "";
  emit("event=control " + tag + " " + head + " compile_load_ms=" + fmt(ready.compileMs, 0) + " nan=" +
       std::to_string(nans) + " rel_rms=" + fmt(relRms, 5) + " tolerance=" + fmt(kControlTolerance, 2) + a8Error + ranges +
       " verdict=" + (ok ? "ok" : "INVALID(control)"));
  if (!ok) {
    purge(*ready.program);
    ++invalid;
    return std::nullopt;
  }
  return ready;
}

// One Gemma 4 26B-A4B layer's FFN half at prefill on Splash's own kernels and plans: the dense FFN through
// ops::Gemma4Ffn::addDense (gate | up side by side where they fuse, GEGLU, down) in the live checkpoint's formats
// (oQ3e: gate/up af6g64 or af8g64, down af8g64; SPLIT_GPU_DENSE=<gate/up>,<down>), and the MoE block's routing and
// routed experts (splash::test::addMoeStep, as gguf-moe-benchmark times them; 128 experts of 704, top
// SPLIT_GPU_TOPK (8, the checkpoint's), af3g64, no shared slice, the fixture's F32 router routing at random), one
// copy of the weights, bf16 rows up to `maxRows`.
struct GpuLayer final {
  static constexpr uint32_t kFfn = 2112, kExpert = 704, kExperts = 128;
  metal::MetalBackend &backend;
  ops::Linear linear;
  ops::ExecutionPlans plans;
  std::string denseFormats;
  std::vector<std::vector<float>> values; // the dequantized gate, up, down weights (the control's)
  std::vector<ops::Projection> projections;
  std::optional<ops::Projection> gateUp;
  metal::MetalBuffer input, gate, up, intermediate, output;
  ops::LinearScratch scratch;
  ops::MoeShape shape;
  ops::BlockMoeWeights moe;
  uint32_t routerFormat = 0;
  struct MoeRun final {
    ops::MoePlan plan;
    ops::MoeBuffers buffers;
  };
  std::map<uint32_t, MoeRun> moeRuns;

  static std::string env(const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    return value && *value ? value : fallback;
  }

  // Real weights (P56 RW4): a layer's gate, up and down in their formats, as native rows (mlxNative); no MoE block.
  struct RealDense final {
    std::array<gguf_reference::Fmt, 3> formats;
    std::array<std::vector<uint8_t>, 3> natives;
    std::string label; // "<gate>|<up>,<down>"
  };

  GpuLayer(metal::MetalBackend &b, uint32_t maxRows, const RealDense *real = nullptr)
      : backend(b), linear(b.capabilities(), ops::Int8Activations::On, ops::StepKind::Prefill),
        plans(b.capabilities(), ops::Int8Activations::On), denseFormats(env("SPLIT_GPU_DENSE", "af8g64,af8g64")) {
    std::mt19937 rng(11);
    const auto comma = denseFormats.find(',');
    gguf_reference::Fmt gateUpFormat = gguf_reference::fmtNamed(denseFormats.substr(0, comma)),
                        downFormat = gguf_reference::fmtNamed(denseFormats.substr(comma + 1));
    if (comma == std::string::npos || gateUpFormat == gguf_reference::FMT_COUNT ||
        downFormat == gguf_reference::FMT_COUNT)
      throw std::invalid_argument("SPLIT_GPU_DENSE takes <gate/up format>,<down format>");
    if (real) {
      gateUpFormat = real->formats[0], downFormat = real->formats[2];
      denseFormats = real->label;
    }
    uint32_t which = 0;
    for (const auto &[n, k, f0] : {std::tuple{kFfn, kHidden, gateUpFormat}, {kFfn, kHidden, gateUpFormat},
                                   {kHidden, kFfn, downFormat}}) {
      const gguf_reference::Fmt f = real ? real->formats[which] : f0;
      values.emplace_back();
      const gguf_reference::Packed p = gguf_reference::repack(
          f, real ? real->natives[which] : gguf_reference::makeNative(f, n, k, rng), n, k, &values.back());
      ++which;
      ops::BlockWeights weights;
      weights.segments.push_back(moe_fixture::planeSegment(backend, f, p, n, k));
      projections.emplace_back(n, k, std::move(weights));
    }
    const std::array<const ops::Projection *, 2> both{&projections[0], &projections[1]};
    gateUp = ops::Projection::sideBySide(both);
    const uint32_t storage = ops::Gemma4Ffn::denseStorageRows(linear, dense(), maxRows);
    ops::LinearScratchSize size;
    for (const ops::Projection &p : projections) size.include(linear.scratchSize(p.shape(), storage));
    if (gateUp) size.include(linear.scratchSize(gateUp->shape(), storage));
    const auto zeros = [&](uint64_t bytes) { return moe_fixture::zeros(backend, std::max<uint64_t>(bytes, 16), "layer"); };
    input = zeros(uint64_t{storage} * kHidden * 2);
    gate = zeros(uint64_t{storage} * kFfn * 2 * 2);
    up = zeros(uint64_t{storage} * kFfn * 2);
    intermediate = zeros(uint64_t{storage} * kHidden * 2);
    output = zeros(uint64_t{storage} * kHidden * 2);
    scratch = {zeros(size.input), zeros(size.sums), zeros(size.partials), zeros(size.counters), {}};
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    auto *x = static_cast<__bf16 *>(input.contents());
    for (uint64_t i = 0; i < uint64_t{maxRows} * kHidden; ++i) x[i] = __bf16(unit(rng));

    if (real) return; // the dense FFN alone
    shape = {kHidden, kExperts, uint32_t(std::stoul(env("SPLIT_GPU_TOPK", "8"))), kExpert};
    shape.sharedSlices = 0; // Gemma 4's routing (kCompiledMoeRoutings): no shared expert, GELU-tanh experts
    shape.sharedGate = false;
    shape.activation = ops::MoeActivation::GeluTanh;
    const gguf_reference::Fmt expertFormat = gguf_reference::fmtNamed(env("SPLIT_GPU_EXPERTS", "af3g64"));
    if (expertFormat == gguf_reference::FMT_COUNT) throw std::invalid_argument("SPLIT_GPU_EXPERTS");
    const auto planes = [&](uint32_t rows, uint32_t k) {
      return moe_fixture::planeSegment(
          backend, expertFormat,
          gguf_reference::repack(expertFormat, gguf_reference::makeNative(expertFormat, rows, k, rng), rows, k,
                                 nullptr),
          rows, k);
    };
    std::vector<float> router(uint64_t{kExperts} * kHidden, 0.0f);
    for (uint32_t e = 0; e < kExperts; ++e) router[uint64_t{e} * kHidden + e] = 4.0f;
    const std::vector<float> scales(3 * kExperts, 1.0f);
    moe = {moe_fixture::floatSegment(backend, router, kExperts, kHidden),
           {},
           {planes(kExperts * kExpert, kHidden), {}},
           {planes(kExperts * kExpert, kHidden), {}},
           {planes(kExperts * kHidden, kExpert), {}},
           moe_fixture::upload(backend, scales.data(), scales.size() * sizeof(float), "moe-expert-scales"),
           model::residentExpertSlots(backend, kExperts),
           kExperts};
    moe.chunks = ops::residentExpertChunks(moe);
    const std::array<const ops::BlockMoeWeights *, 1> blocks{&moe};
    routerFormat = ops::moeRouterFormat(blocks);
  }

  ops::Gemma4DenseProjections dense() const {
    return {.gate = &projections[0], .up = &projections[1], .down = &projections[2],
            .gateUp = gateUp ? &*gateUp : nullptr};
  }

  // The MoE block's plan and buffers of `rows` rows: inputs whose routes the fixture's router picks at random.
  MoeRun &moeRun(uint32_t rows) {
    if (const auto found = moeRuns.find(rows); found != moeRuns.end()) return found->second;
    ops::MoePlan plan = plans.moe(shape, routerFormat, rows, ops::StepKind::Prefill);
    ops::MoeBuffers buffers;
    std::mt19937 local(rows);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(uint64_t{plan.inputRows()} * kHidden);
    std::vector<uint32_t> experts(kExperts);
    std::iota(experts.begin(), experts.end(), 0u);
    for (uint32_t r = 0; r < plan.inputRows(); ++r) {
      std::shuffle(experts.begin(), experts.end(), local);
      for (uint32_t k = 0; k < kHidden; ++k)
        x[uint64_t{r} * kHidden + k] = moe_fixture::bf16(k < kExperts ? 0.05f * unit(local) : unit(local));
      for (uint32_t rank = 0; rank < shape.expertsPerToken; ++rank)
        x[uint64_t{r} * kHidden + experts[rank]] = moe_fixture::bf16(1.0f - 0.05f * rank);
    }
    buffers.input = moe_fixture::bfloatBuffer(backend, x, "moe input");
    buffers.residual = moe_fixture::zeros(backend, uint64_t{rows} * kHidden * 2, "moe residual");
    buffers.output = moe_fixture::zeros(backend, uint64_t{rows} * kHidden * 2, "moe output");
    const auto &w = plan.workspace();
    for (const ops::MoeScratchField &field : ops::kMoeScratchFields)
      buffers.scratch.*field.buffer = moe_fixture::zeros(backend, w.*field.bytes, "moe-scratch");
    return moeRuns.emplace(rows, MoeRun{std::move(plan), std::move(buffers)}).first->second;
  }

  // Commits the dense FFN over the first `denseRows` rows and the MoE block over `moeRows` (either 0: left out);
  // wait() on the ticket.
  metal::CommandTicket submit(uint32_t denseRows, uint32_t moeRows) {
    metal::CommandGraph graph;
    addDense(graph, denseRows);
    addMoe(graph, moeRows);
    return backend.submitCommandAsync(graph.dispatches());
  }
  void addDense(metal::CommandGraph &graph, uint32_t rows) {
    if (rows)
      ops::Gemma4Ffn::addDense(graph, linear, dense(),
                               {.input = input, .gate = gate, .up = gateUp ? metal::MetalBuffer{} : up,
                                .intermediate = intermediate, .output = output, .scratch = scratch},
                               rows);
  }
  // The pipe mode's mixer: SPLIT_GPU_MIXER=dense (the dense FFN's kernels as a compute stand-in), sliding (Gemma's
  // sliding layers: 16 query heads over 8 KV heads of 256, a window of 1,024) or full (16 over 2 of 512), Splash's
  // paged attention over int8 KV after SPLIT_GPU_HISTORY tokens (0), through the attention tests' fixture (the
  // family's default kernels: Gemma's shared K/V and value norm left out).
  std::string mixer = env("SPLIT_GPU_MIXER", "dense");
  uint32_t history = uint32_t(std::stoul(env("SPLIT_GPU_HISTORY", "0")));
  std::map<uint32_t, std::unique_ptr<test::AttentionFixture>> fixtures;
  void addMixer(metal::CommandGraph &graph, uint32_t rows) {
    if (mixer == "dense") return addDense(graph, rows);
    auto &fixture = fixtures[rows];
    if (!fixture) {
      if (mixer != "sliding" && mixer != "full") throw std::invalid_argument("SPLIT_GPU_MIXER: dense, sliding or full");
      const bool sliding = mixer == "sliding";
      // Splash's compiled Gemma geometries (ops::PagedAttention kCompiledAttention): sliding 16 over 8 x 256, the
      // 1,023 keys before each row; full 16 over a view of 2 x 512 in pages of 8 x 256, the whole history.
      const test::AttentionShape shape{16,     sliding ? 8u : 2u, sliding ? 256u : 512u, kv::Format::Int8, false,
                                       {.rotated = true, .windowTokens = sliding ? 1023u : 0u},
                                       sliding ? 0u : 8u, sliding ? 0u : 256u};
      const kv::Layout layout = test::attentionLayout(shape);
      test::AttentionFixturePlan::Histories histories{};
      histories[0] = history;
      fixture = std::make_unique<test::AttentionFixture>(
          backend,
          test::AttentionFixturePlan::make(shape, 1, rows, histories,
                                           plans.sequenceAttentionWorkspace(shape.queryHeads, layout),
                                           {2, 1, kv::Layout{30, 8, 256, kv::Format::Int8}.maximumExtentPages()}),
          "pipe-attention");
      fixture->fill();
    }
    fixture->addGraph(graph, fixture->attentionPlan(plans));
  }
  void addMoe(metal::CommandGraph &graph, uint32_t rows) {
    if (!rows) return;
    MoeRun &run = moeRun(rows);
    test::addMoeStep(graph, run.buffers, moe, run.plan);
  }

  // Whether the MoE block's output rows are finite (its control: Splash's tests check its values).
  bool moeFinite(uint32_t rows) {
    const auto *y = static_cast<const __bf16 *>(moeRun(rows).buffers.output.contents());
    for (uint64_t i = 0; i < uint64_t{rows} * kHidden; ++i)
      if (!std::isfinite(float(y[i]))) return false;
    return true;
  }

  // Relative RMS error of rows 0 and rows - 1 of the dense FFN's output against a CPU fp32 reference over the
  // dequantized weights (down(gelu_tanh(gate x) * up x)), and its NaN count.
  std::pair<double, uint64_t> control(uint32_t rows) const {
    double err = 0, ref = 0;
    uint64_t nans = 0;
    const auto *x = static_cast<const __bf16 *>(input.contents());
    const auto *y = static_cast<const __bf16 *>(output.contents());
    for (const uint32_t r : {0u, rows - 1}) {
      std::vector<double> h(kFfn);
      for (uint32_t j = 0; j < kFfn; ++j) {
        double g = 0, u = 0;
        for (uint32_t k = 0; k < kHidden; ++k) {
          const double v = double(x[uint64_t{r} * kHidden + k]);
          g += double(values[0][uint64_t{j} * kHidden + k]) * v;
          u += double(values[1][uint64_t{j} * kHidden + k]) * v;
        }
        h[j] = 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
      }
      for (uint32_t i = 0; i < kHidden; ++i) {
        double want = 0;
        for (uint32_t j = 0; j < kFfn; ++j) want += double(values[2][uint64_t{i} * kFfn + j]) * h[j];
        const double got = double(y[uint64_t{r} * kHidden + i]);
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
};

// H-ANE-D2's GPU arm: the dense parts of `layers` DFlash2 draft layers (d2stack's projections, the same data flow)
// on Splash's decode kernels in the draft's format (af4g64, DraftCheckpoint.cpp), random codes (a kernel's time is
// its shape's and format's), SiLU between gate|up and down left out (a one-dispatch elementwise op).
struct DraftGpu final {
  metal::MetalBackend &backend;
  ops::Linear linear;
  std::vector<ops::Projection> projections; // per layer: qkv, a, m, o, gate|up, d (fused as DFlashDraftLayerWeights)
  metal::MetalBuffer x, qkv, q, a, m, o, gu, g, d;
  ops::LinearScratch scratch;
  uint32_t layers;
  DraftGpu(metal::MetalBackend &b, uint32_t layerCount, uint32_t maxRows)
      : backend(b), linear(b.capabilities(), ops::Int8Activations::On, ops::StepKind::Decode), layers(layerCount) {
    std::mt19937 rng(23);
    const gguf_reference::Fmt f = gguf_reference::fmtNamed("af4g64");
    ops::LinearScratchSize size;
    for (uint32_t l = 0; l < layers; ++l)
      for (const auto &[n, kk] : {std::pair{6144u, kHidden}, {704u, kHidden}, {704u, kHidden}, {kHidden, 4096u},
                                  {11264u, kHidden}, {kHidden, 5632u}}) {
        ops::BlockWeights weights;
        weights.segments.push_back(moe_fixture::planeSegment(
            backend, f, gguf_reference::repack(f, gguf_reference::makeNative(f, n, kk, rng), n, kk, nullptr), n, kk));
        projections.emplace_back(n, kk, std::move(weights));
        size.include(linear.scratchSize(projections.back().shape(), maxRows));
      }
    const auto zeros = [&](uint32_t width) {
      return moe_fixture::zeros(backend, uint64_t{std::max(maxRows, 64u)} * width * 2, "draft");
    };
    x = zeros(kHidden), qkv = zeros(6144), q = zeros(4096), a = zeros(704), m = zeros(704), o = zeros(kHidden),
    gu = zeros(11264), g = zeros(5632), d = zeros(kHidden);
    const auto bytes = [&](uint64_t n) { return moe_fixture::zeros(backend, std::max<uint64_t>(n, 16), "draft"); };
    scratch = {bytes(size.input), bytes(size.sums), bytes(size.partials), bytes(size.counters), {}};
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    auto *in = static_cast<__bf16 *>(x.contents());
    for (uint64_t i = 0; i < uint64_t{maxRows} * kHidden; ++i) in[i] = __bf16(unit(rng));
  }
  double run(uint32_t rows) {
    metal::CommandGraph graph;
    for (uint32_t l = 0; l < layers; ++l) {
      const ops::Projection *p = &projections[size_t{l} * 6];
      // o and d read q and g, buffers of their input width (a kernel's time is its shape's).
      linear.addProjection(graph, x, p[0], qkv, rows, scratch);
      linear.addProjection(graph, x, p[1], a, rows, scratch);
      linear.addProjection(graph, x, p[2], m, rows, scratch);
      linear.addProjection(graph, q, p[3], o, rows, scratch);
      linear.addProjection(graph, o, p[4], gu, rows, scratch);
      linear.addProjection(graph, g, p[5], d, rows, scratch);
    }
    return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1000;
  }
  bool finite(uint32_t rows) const {
    const auto *y = static_cast<const __bf16 *>(d.contents());
    for (uint64_t i = 0; i < uint64_t{rows} * kHidden; ++i)
      if (!std::isfinite(float(y[i]))) return false;
    return true;
  }
};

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
    const bool rounds = std::string(argv[3]) == "rounds", recheck = std::string(argv[3]) == "recheck",
               prefillSplit = std::string(argv[3]) == "prefill", pipe = std::string(argv[3]) == "pipe",
               realFfn = std::string(argv[3]) == "realffn", fp16Stats = std::string(argv[3]) == "fp16stats",
               d2Draft = std::string(argv[3]) == "d2draft";
    // resident<N>: N programs of the first candidate compiled and kept loaded (PF-R4 / S4).
    const uint32_t residentCount = std::string(argv[3]).rfind("resident", 0) == 0
                                       ? uint32_t(std::stoul(std::string(argv[3]).substr(8)))
                                       : 0;
    // chain<N>: the alone phase also times N calls chained by the shared event (no split).
    const uint32_t chainDepth =
        std::string(argv[3]).rfind("chain", 0) == 0 ? uint32_t(std::stoul(std::string(argv[3]).substr(5))) : 0;
    const bool splitting = std::string(argv[3]) != "none" && !rounds && !recheck && !prefillSplit && !pipe && !realFfn && !fp16Stats && !d2Draft && !residentCount && !chainDepth;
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
           " gpu_part=stream_kernel_4.5bit_bytes gpu_shared_with_live_engine=1 queues=" + GpuLayer::env("SPLIT_QUEUES", "running") + " " + kResourceFloors + " " + resources());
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
            // At most 0.45 s a window past its first 10 steps, so a round's GPU load stays a few seconds.
            while (walls.size() < evaluations && (walls.size() < 10 || millisecondsSince(start) < 450))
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
            std::this_thread::sleep_for(std::chrono::seconds(3)); // the live engine's GPU between rounds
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
      if (prefillSplit) {
        // Cells "layer:rows:share+share+..." (the filter argument), H-PF: one Gemma layer's FFN half of `rows` prompt
        // rows (GpuLayer: the dense FFN and the MoE experts on Splash's prefill kernels). Arms, in kPrefillRounds
        // interleaved rounds (order forward, then reversed), each opened by an A/A pair of gpu_layer:
        //   gpu_layer   the GPU runs the dense FFN and the experts (the reference)
        //   share_<s>   the ANE (the first alone-mode) runs the dense FFN of s % of the rows (multiples of 16; 100:
        //               all of it) while the GPU runs the rest and the experts
        //   gpu_dense   the GPU's dense FFN alone; ane_alone the ANE's dense FFN alone (ANE vs GPU, same rows)
        //   gpu_moe     the GPU's experts alone: its GPU ms against share_100's (the experts beside the ANE) is the
        //               GPU's loss to the ANE's memory traffic (PF-R1)
        // Each window: at least 10 steps, until `evaluations` or 0.45 s, so a cell's GPU load stays near 30 s; the
        // wall and the GPU ms (the command's) per step.
        constexpr uint32_t kPrefillRounds = 5;
        uint32_t maxRows = 0;
        for (const std::string &cell : filters)
          maxRows = std::max(maxRows, uint32_t(std::stoul(cell.substr(cell.find(':') + 1))));
        if (maxRows > SPLASH_PREFILL_TOKEN_BUDGET) throw std::invalid_argument("rows past the prefill token budget");
        GpuLayer gpuLayer(backend, maxRows);
        for (const std::string &cell : filters) {
          const auto first = cell.find(':'), second = cell.find(':', first + 1);
          if (cell.substr(0, first) != "layer") throw std::invalid_argument("prefill cells are layer:rows:shares");
          const uint32_t rows = uint32_t(std::stoul(cell.substr(first + 1, second - first - 1)));
          std::vector<double> shares;
          std::stringstream list(cell.substr(second + 1));
          for (std::string item; std::getline(list, item, '+');) shares.push_back(std::stod(item));
          const std::string base = "phase=prefill_layer mode=" + aloneModes[0].name() + " rows=" +
                                   std::to_string(rows) + " gpu_dense=" + gpuLayer.denseFormats +
                                   " gpu_experts=" + GpuLayer::env("SPLIT_GPU_EXPERTS", "af3g64") + "x" +
                                   std::to_string(GpuLayer::kExperts) + "_top" +
                                   std::to_string(gpuLayer.shape.expertsPerToken);
          guard(base);
          {
            static_cast<void>(gpuLayer.submit(rows, rows).wait());
            const auto [relRms, nans] = gpuLayer.control(rows);
            const bool finite = gpuLayer.moeFinite(rows);
            const bool ok = nans == 0 && relRms <= kControlTolerance && finite;
            emit("event=gpu_control " + tag + " " + base + " dense_nan=" + std::to_string(nans) +
                 " dense_rel_rms=" + fmt(relRms, 5) + " tolerance=" + fmt(kControlTolerance, 2) + " moe_finite=" +
                 (finite ? "1" : "0") + " verdict=" + (ok ? "ok" : "INVALID(control)"));
            if (!ok) {
              ++invalid;
              continue;
            }
          }
          // The ANE's programs, one per row count.
          std::vector<uint32_t> aneRowCounts;
          const auto aneRowsOf = [&](double share) {
            if (share >= 100) return rows;
            return std::min(rows - 48, std::max<uint32_t>(16, uint32_t(std::lround(share / 100.0 * rows / 16.0)) * 16));
          };
          for (const double share : shares) aneRowCounts.push_back(aneRowsOf(share));
          aneRowCounts.push_back(rows);
          std::ranges::sort(aneRowCounts);
          aneRowCounts.erase(std::unique(aneRowCounts.begin(), aneRowCounts.end()), aneRowCounts.end());
          std::vector<Layer> layers;
          layers.reserve(aneRowCounts.size()); // the runners bind the layers' surfaces: no reallocation
          std::map<uint32_t, std::optional<Ready>> programs;
          for (const uint32_t a : aneRowCounts) {
            const std::string head = base + " ane_rows=" + std::to_string(a);
            guard(head);
            emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
            layers.push_back(build(backend, candidate("ffn", 1.0), aloneModes[0], a, 0x5eed7000ull + step,
                                   "prefill_ffn_" + ident(aloneModes[0].name()) + "_r" + std::to_string(a) + "_rev" +
                                       std::to_string(kSplitToolRev)));
            programs[a] = prepare(backend, layers.back(), tag, head, invalid);
          }
          struct Arm final {
            std::string label;
            uint32_t denseRows, moeRows, aneRows;
          };
          std::vector<Arm> armList{{"gpu_layer", rows, rows, 0}};
          for (const double share : shares) {
            const uint32_t a = aneRowsOf(share);
            armList.push_back({"share_" + fmt(share, 1), rows - std::min(a, rows), rows, a});
          }
          armList.push_back({"gpu_dense", rows, 0, 0});
          armList.push_back({"gpu_moe", 0, rows, 0});
          armList.push_back({"ane_alone", 0, 0, rows});
          std::erase_if(armList, [&](const Arm &arm) { return arm.aneRows && !programs[arm.aneRows]; });
          struct Window final {
            Stats wall, gpu;
          };
          const auto stepWindow = [&](const Arm &arm) {
            std::vector<double> walls, gpus;
            const auto once = [&] {
              const auto start = AwakeClock::now();
              std::optional<metal::CommandTicket> ticket;
              if (arm.denseRows || arm.moeRows) ticket.emplace(gpuLayer.submit(arm.denseRows, arm.moeRows));
              if (arm.aneRows) programs[arm.aneRows]->runner->run(1);
              const double gpu = ticket ? ticket->wait().gpuSeconds * 1e3 : 0.0;
              return std::pair{millisecondsSince(start), gpu};
            };
            for (uint32_t i = 0; i < 3; ++i) once();
            const auto start = AwakeClock::now();
            while (walls.size() < evaluations && (walls.size() < 10 || millisecondsSince(start) < 450)) {
              const auto [wall, gpu] = once();
              walls.push_back(wall);
              gpus.push_back(gpu);
            }
            return Window{stats(walls), stats(gpus)};
          };
          const size_t m = armList.size();
          std::vector<std::vector<double>> ratios(m), medians(m), gpuMs(m);
          double aaMax = 0;
          for (uint32_t r = 0; r < kPrefillRounds; ++r) {
            const Window a1 = stepWindow(armList[0]), a2 = stepWindow(armList[0]);
            const double aa = std::fabs(a1.wall.median - a2.wall.median) / ((a1.wall.median + a2.wall.median) / 2);
            aaMax = std::max(aaMax, aa);
            emit("event=prefill_aa " + tag + " " + base + " round=" + std::to_string(r + 1) + " " +
                 statFields("a1", a1.wall) + " " + statFields("a2", a2.wall) + " aa_spread=" + fmt(aa, 4) +
                 " verdict=ok");
            std::vector<size_t> order(m);
            std::iota(order.begin(), order.end(), size_t{0});
            if (r % 2) std::reverse(order.begin(), order.end());
            std::vector<double> got(m, 0);
            for (const size_t i : order) {
              const Window w = stepWindow(armList[i]);
              got[i] = w.wall.median;
              gpuMs[i].push_back(w.gpu.median);
              emit("event=prefill_window " + tag + " " + base + " round=" + std::to_string(r + 1) + " arm=" +
                   armList[i].label + " " + statFields("wall", w.wall) + " " + statFields("gpu", w.gpu) +
                   " verdict=ok");
            }
            for (size_t i = 0; i < m; ++i) medians[i].push_back(got[i]), ratios[i].push_back(got[i] / got[0]);
          }
          for (size_t i = 0; i < m; ++i) {
            const Stats per = stats(medians[i]), ratio = stats(ratios[i]), gpu = stats(gpuMs[i]);
            const std::string result = i == 0                                      ? "reference"
                                       : ratio.max < 1.0 && 1.0 - ratio.max > aaMax   ? "gain"
                                       : ratio.min > 1.0 && ratio.min - 1.0 > aaMax ? "slower"
                                                                                    : "within_noise";
            emit("event=prefill_summary " + tag + " " + base + " arm=" + armList[i].label + " dense_gpu_rows=" +
                 std::to_string(armList[i].denseRows) + " moe_rows=" + std::to_string(armList[i].moeRows) +
                 " ane_rows=" + std::to_string(armList[i].aneRows) + " rounds=" + std::to_string(kPrefillRounds) +
                 " " + statFields("wall_round_median", per) + " " + statFields("gpu_round_median", gpu) + " " +
                 statFields("ratio_to_gpu_layer", ratio) + " aa_spread_max=" + fmt(aaMax, 4) + " result=" + result +
                 " verdict=ok");
          }
          for (auto &[a, program] : programs)
            if (program) purge(*program->program);
          std::this_thread::sleep_for(std::chrono::seconds(3)); // the live engine's GPU between cells
        }
        candidates.clear();
      }
      if (residentCount) {
        // resident<N>, PF-R4 / S4: per alone-mode, N programs of the first candidate at the first alone-row count
        // compiled and kept loaded (a surf- mode: one program, its weights N sets of surfaces bound to it), each
        // logged with its compile time, the data volume's free space (the service keeps each compilation there),
        // wired memory, this process's footprint, aned's resident size, free memory and swap; it stops at the
        // guard's floors. Then one pass through all N (single calls in turn, the median of 5 passes), and the
        // memory once every program is purged.
        const std::string name = candidates.at(0);
        const uint32_t rows = aloneRows.at(0);
        for (const Mode &mode : aloneModes) {
          const bool shared = mode.kind == Mode::Surf;
          const std::string base = "phase=resident candidate=" + name + " mode=" + mode.name() + " rows=" +
                                   std::to_string(rows) + " programs_wanted=" + std::to_string(residentCount) +
                                   " shared_program=" + (shared ? "1" : "0");
          const double diskBefore = diskFreeGib(), wiredBefore = wiredMib();
          emit("event=resident_start " + tag + " " + base + " " + resources() + " " + memoryFields());
          std::vector<Layer> layers;
          layers.reserve(residentCount);
          std::vector<std::optional<Ready>> programs;
          std::vector<std::unique_ptr<Runner>> runners;
          bool stopped = false;
          double compileTotal = 0;
          for (uint32_t i = 0; i < residentCount; ++i) {
            if (!resourcesOk()) {
              emit("event=guard " + tag + " " + base + " loaded=" + std::to_string(i) + " " + resources() + " " +
                   kResourceFloors + " verdict=stopped_at_guard");
              stopped = true;
              break;
            }
            const std::string head = base + " index=" + std::to_string(i);
            // A shared program's layers keep its function's name; each other program its own.
            layers.push_back(build(backend, candidate(name, 1.0), mode, rows, 0x5eed9000ull + i,
                                   "resident_" + ident(name) + "_" + ident(mode.name()) + "_r" + std::to_string(rows) +
                                       (shared ? std::string() : "_i" + std::to_string(i)) + "_rev" +
                                       std::to_string(kSplitToolRev)));
            const auto start = AwakeClock::now();
            if (!shared || i == 0) {
              programs.push_back(prepare(backend, layers.back(), tag, head, invalid));
              if (!programs.back()) break;
              compileTotal += programs.back()->compileMs;
            } else {
              ane::Program &program = *programs[0]->program;
              const uint32_t procedure = program.procedure(layers.back().function);
              std::vector<ane::Surface> inputs;
              for (const std::string &input : program.inputs(procedure)) {
                if (input == "x") {
                  inputs.push_back(layers.back().input);
                  continue;
                }
                const auto mat = std::ranges::find(layers.back().matrices, input, &Matrix::name);
                inputs.push_back(*mat->weights);
              }
              runners.push_back(
                  std::make_unique<Runner>(backend, program, program.bind(procedure, inputs, layers.back().output)));
            }
            emit("event=resident_loaded " + tag + " " + head + " load_ms=" + fmt(millisecondsSince(start), 0) +
                 " disk_used_gib=" + fmt(diskBefore - diskFreeGib(), 3) + " wired_delta_mib=" +
                 fmt(wiredMib() - wiredBefore, 0) + " " + resources() + " " + memoryFields());
          }
          std::vector<Runner *> all;
          for (auto &p : programs)
            if (p) all.push_back(p->runner.get());
          for (auto &r : runners) all.push_back(r.get());
          if (!all.empty()) {
            std::vector<double> passes;
            for (uint32_t pass = 0; pass < 6; ++pass) {
              const auto start = AwakeClock::now();
              for (Runner *r : all) r->run(1);
              if (pass) passes.push_back(millisecondsSince(start)); // the first pass wakes them
            }
            const Stats s = stats(passes);
            emit("event=resident_summary " + tag + " " + base + " loaded=" + std::to_string(all.size()) +
                 " compile_total_ms=" + fmt(compileTotal, 0) + " disk_used_gib=" + fmt(diskBefore - diskFreeGib(), 3) +
                 " wired_delta_mib=" + fmt(wiredMib() - wiredBefore, 0) + " " + statFields("pass", s) +
                 " per_program_ms=" + fmt(s.median / double(all.size()), 4) + " " + resources() + " " +
                 memoryFields() + " verdict=" + (stopped ? "stopped_at_guard" : "ok"));
          }
          runners.clear();
          for (auto &p : programs)
            if (p) purge(*p->program);
          programs.clear();
          emit("event=resident_purged " + tag + " " + base + " disk_used_gib=" + fmt(diskBefore - diskFreeGib(), 3) +
               " wired_delta_mib=" + fmt(wiredMib() - wiredBefore, 0) + " " + resources() + " " + memoryFields());
          if (stopped) break;
        }
        candidates.clear();
      }
      if (pipe) {
        // Cells "layer:rows:layers" (the filter argument), PF-R2 / S2: a synthetic prefill chunk of `layers` layers
        // in one GPU command, each layer a mixer (stand-in: the GPU's dense FFN kernels over the same rows, compute
        // like attention's), the dense FFN and the MoE experts (GpuLayer). Arms:
        //   gpu_only        the GPU runs all three
        //   gpu_parts       the GPU runs the mixer and the experts, no dense FFN (the floor)
        //   ane_chain       the ANE's dense FFN alone, `layers` evaluations chained
        //   handoff_serial  per layer: mixer, signal, the ANE's dense FFN, the GPU waits, experts (no overlap): the
        //                   hand-off's cost is its wall less gpu_parts' and ane_chain's
        //   overlap_layer   per layer: mixer, signal, the experts beside the ANE's dense FFN; the next mixer waits
        //   pipelined2      the rows' halves A and B (an event each): the ANE runs one half's dense FFN while the
        //                   GPU runs the other's mixer and experts (AneFfn's two steps)
        // kPrefillRounds interleaved rounds, each opened by an A/A pair of gpu_only; each window at least 3 steps,
        // until 0.45 s; 3 s between rounds for the live engine.
        constexpr uint32_t kPrefillRounds = 5;
        uint32_t maxRows = 0;
        for (const std::string &cell : filters)
          maxRows = std::max(maxRows, uint32_t(std::stoul(cell.substr(cell.find(':') + 1))));
        if (maxRows > SPLASH_PREFILL_TOKEN_BUDGET) throw std::invalid_argument("rows past the prefill token budget");
        GpuLayer gpuLayer(backend, maxRows);
        const metal::SharedEvent eventA = backend.newSharedEvent(), eventB = backend.newSharedEvent();
        uint64_t valueA = 0, valueB = 0;
        for (const std::string &cell : filters) {
          const auto first = cell.find(':'), second = cell.find(':', first + 1);
          if (cell.substr(0, first) != "layer" || second == std::string::npos)
            throw std::invalid_argument("pipe cells are layer:rows:layers");
          const uint32_t rows = uint32_t(std::stoul(cell.substr(first + 1, second - first - 1))),
                         depth = uint32_t(std::stoul(cell.substr(second + 1))), half = rows / 2;
          if (depth > 60 || half % 16) throw std::invalid_argument("pipe: at most 60 layers, rows a multiple of 32");
          const std::string base = "phase=pipe mode=" + aloneModes[0].name() + " rows=" + std::to_string(rows) +
                                   " layers=" + std::to_string(depth) + " gpu_dense=" + gpuLayer.denseFormats +
                                   " gpu_experts_top=" + std::to_string(gpuLayer.shape.expertsPerToken) +
                                   " mixer=" + gpuLayer.mixer + " history=" + std::to_string(gpuLayer.history);
          guard(base);
          std::vector<Layer> layers;
          layers.reserve(3);
          std::vector<std::optional<Ready>> programs; // the whole rows, half A, half B
          for (const uint32_t a : {rows, half, half}) {
            const std::string head = base + " ane_rows=" + std::to_string(a);
            guard(head);
            emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
            layers.push_back(build(backend, candidate("ffn", 1.0), aloneModes[0], a, 0x5eed8000ull + step,
                                   "pipe_ffn_" + ident(aloneModes[0].name()) + "_r" + std::to_string(a) + "_p" +
                                       std::to_string(programs.size()) + "_rev" + std::to_string(kSplitToolRev)));
            programs.push_back(prepare(backend, layers.back(), tag, head, invalid));
          }
          if (!programs[0] || !programs[1] || !programs[2]) {
            emit("event=pipe_summary " + tag + " " + base + " verdict=INVALID(prepare)");
            for (auto &p : programs)
              if (p) purge(*p->program);
            continue;
          }
          // SPLIT_PIPE_ARMS picks the arms (the first is the reference and the A/A pair's). Two more, PF-R1 at long
          // histories (M-R2), time the GPU's command (gpuSeconds), not the wall:
          //   attn_alone      `layers` mixers alone
          //   attn_ane        the same command while the ANE runs the dense FFN back to back on its own
          std::vector<std::string> arms{"gpu_only",      "gpu_parts",     "ane_chain",
                                        "handoff_serial", "overlap_layer", "pipelined2"};
          if (const std::string pick = GpuLayer::env("SPLIT_PIPE_ARMS", ""); !pick.empty()) {
            arms.clear();
            for (size_t at = 0; at <= pick.size();) {
              const size_t comma = std::min(pick.find(',', at), pick.size());
              arms.push_back(pick.substr(at, comma - at)), at = comma + 1;
            }
          }
          // One step of an arm: its ANE jobs queued, then its command; the wall until both have finished.
          const auto once = [&](const std::string &arm) {
            const auto start = AwakeClock::now();
            if (arm == "attn_alone" || arm == "attn_ane") {
              metal::CommandGraph graph;
              for (uint32_t l = 0; l < depth; ++l) gpuLayer.addMixer(graph, rows);
              std::atomic<bool> stop = false;
              std::thread load;
              if (arm == "attn_ane")
                load = std::thread([&] {
                  while (!stop) programs[0]->runner->run(1);
                });
              const double gpu = backend.submitCommandAsync(metal::Command{.dispatches = graph.dispatches()})
                                     .wait()
                                     .gpuSeconds;
              stop = true;
              if (load.joinable()) load.join();
              return gpu * 1000;
            }
            if (arm == "ane_chain") {
              programs[0]->runner->run(depth);
              return millisecondsSince(start);
            }
            struct Reports final {
              std::mutex mutex;
              std::condition_variable changed;
              uint32_t done = 0;
              bool failed = false;
            };
            auto reports = std::make_shared<Reports>();
            const auto report = [reports](bool ok) {
              std::lock_guard lock(reports->mutex);
              ++reports->done;
              reports->failed |= !ok;
              reports->changed.notify_all();
            };
            uint32_t jobs = 0;
            metal::CommandGraph graph;
            std::vector<metal::EventStep> events;
            const auto mark = [&](const metal::SharedEvent &event, uint64_t value, metal::EventStep::Kind kind) {
              events.push_back({.before = graph.dispatches().size(), .event = event, .value = value, .kind = kind});
            };
            using K = metal::EventStep::Kind;
            for (uint32_t l = 0; l < depth; ++l) {
              if (arm == "gpu_only" || arm == "gpu_parts") {
                gpuLayer.addMixer(graph, rows); // the mixer
                if (arm == "gpu_only") gpuLayer.addDense(graph, rows);
                gpuLayer.addMoe(graph, rows);
              } else if (arm == "handoff_serial" || arm == "overlap_layer") {
                const bool overlap = arm == "overlap_layer";
                if (overlap && l) mark(eventA, valueA, K::Wait); // the previous layer's dense FFN
                gpuLayer.addMixer(graph, rows);                    // the mixer
                const uint64_t ready = ++valueA, done = ++valueA;
                mark(eventA, ready, K::Signal);
                programs[0]->runner->enqueue(eventA, ready, done, report), ++jobs;
                if (!overlap) mark(eventA, done, K::Wait);
                gpuLayer.addMoe(graph, rows);
              } else { // pipelined2
                for (const bool second : {false, true}) {
                  const metal::SharedEvent &event = second ? eventB : eventA;
                  uint64_t &value = second ? valueB : valueA;
                  if (l) mark(event, value, K::Wait); // this half's previous dense FFN
                  gpuLayer.addMixer(graph, half);     // the mixer
                  const uint64_t ready = ++value, done = ++value;
                  mark(event, ready, K::Signal);
                  programs[second ? 2 : 1]->runner->enqueue(event, ready, done, report), ++jobs;
                  gpuLayer.addMoe(graph, half);
                }
              }
            }
            if (arm == "overlap_layer") mark(eventA, valueA, K::Wait);
            if (arm == "pipelined2") mark(eventA, valueA, K::Wait), mark(eventB, valueB, K::Wait);
            metal::CommandTicket ticket =
                backend.submitCommandAsync(metal::Command{.dispatches = graph.dispatches(), .events = events});
            {
              std::unique_lock lock(reports->mutex);
              if (!reports->changed.wait_for(lock, std::chrono::seconds(20), [&] { return reports->done == jobs; })) {
                eventA.signal(valueA), eventB.signal(valueB); // release the command's waits
                lock.unlock();
                static_cast<void>(ticket.wait());
                throw std::runtime_error("pipe: ANE jobs did not report within 20 s");
              }
              if (reports->failed) {
                eventA.signal(valueA), eventB.signal(valueB);
                lock.unlock();
                static_cast<void>(ticket.wait());
                throw std::runtime_error("pipe: an ANE job failed");
              }
            }
            static_cast<void>(ticket.wait());
            return millisecondsSince(start);
          };
          const auto stepWindow = [&](const std::string &arm) {
            once(arm); // warm-up
            std::vector<double> walls;
            const auto start = AwakeClock::now();
            while (walls.size() < 3 || (walls.size() < evaluations && millisecondsSince(start) < 450))
              walls.push_back(once(arm));
            return stats(walls);
          };
          const size_t m = arms.size();
          std::vector<std::vector<double>> medians(m), ratios(m);
          double aaMax = 0;
          for (uint32_t r = 0; r < kPrefillRounds; ++r) {
            const Stats a1 = stepWindow(arms[0]), a2 = stepWindow(arms[0]);
            const double aa = std::fabs(a1.median - a2.median) / ((a1.median + a2.median) / 2);
            aaMax = std::max(aaMax, aa);
            emit("event=pipe_aa " + tag + " " + base + " round=" + std::to_string(r + 1) + " " +
                 statFields("a1", a1) + " " + statFields("a2", a2) + " aa_spread=" + fmt(aa, 4) + " verdict=ok");
            std::vector<size_t> order(m);
            std::iota(order.begin(), order.end(), size_t{0});
            if (r % 2) std::reverse(order.begin(), order.end());
            std::vector<double> got(m, 0);
            for (const size_t i : order) {
              const Stats s = stepWindow(arms[i]);
              got[i] = s.median;
              emit("event=pipe_window " + tag + " " + base + " round=" + std::to_string(r + 1) + " arm=" + arms[i] +
                   " " + statFields("wall", s) + " verdict=ok");
            }
            for (size_t i = 0; i < m; ++i) medians[i].push_back(got[i]), ratios[i].push_back(got[i] / got[0]);
            std::this_thread::sleep_for(std::chrono::seconds(3));
          }
          std::vector<double> medianOf(m);
          for (size_t i = 0; i < m; ++i) {
            const Stats per = stats(medians[i]), ratio = stats(ratios[i]);
            medianOf[i] = per.median;
            const std::string result = i == 0                                      ? "reference"
                                       : ratio.max < 1.0 && 1.0 - ratio.max > aaMax   ? "gain"
                                       : ratio.min > 1.0 && ratio.min - 1.0 > aaMax ? "slower"
                                                                                    : "within_noise";
            emit("event=pipe_summary " + tag + " " + base + " arm=" + arms[i] + " rounds=" +
                 std::to_string(kPrefillRounds) + " " + statFields("wall_round_median", per) + " per_layer_ms=" +
                 fmt(per.median / depth, 4) + " reference=" + arms[0] + " " + statFields("ratio_to_gpu_only", ratio) + " aa_spread_max=" +
                 fmt(aaMax, 4) + " result=" + result + " verdict=ok");
          }
          // handoff_serial less gpu_parts and ane_chain, per layer: one hand-off's round trip.
          const auto at = [&](const char *arm) { return size_t(std::ranges::find(arms, arm) - arms.begin()); };
          if (at("handoff_serial") < m && at("gpu_parts") < m && at("ane_chain") < m)
            emit("event=handoff_cost " + tag + " " + base + " handoff_ms_per_layer=" +
                 fmt((medianOf[at("handoff_serial")] - medianOf[at("gpu_parts")] - medianOf[at("ane_chain")]) / depth,
                     4) +
                 " verdict=ok");
          for (auto &p : programs) purge(*p->program);
        }
        candidates.clear();
      }
      if (d2Draft) {
        // H-ANE-D2 (P61): one DFlash2 draft step's dense parts of its 4 sliding layers (d2stack-4) at a block's rows
        // (16 a lane), the draft's real BF16 weights (SPLIT_D2_BUNDLE, read-only) as fp16 constants, against the
        // same projections on the GPU (DraftGpu, af4g64 as Splash loads the draft). Arms: gpu4 (the reference and its
        // A/A pair), ane_stack4 (one program, one evaluation a step), ane_layer_x4 (one layer's program evaluated 4
        // times chained: the per-call cost of a program a layer). Each round, after the 3 s pause, the first
        // ane_stack4 call is timed on its own (cold_ms, C7); after the rounds one more after 10 s idle.
        const char *home = std::getenv("HOME");
        const std::filesystem::path dir =
            GpuLayer::env("SPLIT_D2_BUNDLE", (std::string(home ? home : "") +
                                              "/.omlx/drafters/oneiron-dflash2-gemma4-26b/bundle").c_str());
        model::SafetensorsCheckpoint checkpoint(dir);
        constexpr uint32_t kSliding = 4, kD2Rounds = 5;
        const std::array<std::pair<char, const char *>, 9> parts{{{'q', "self_attn.q_proj"},
                                                                  {'k', "self_attn.k_proj"},
                                                                  {'v', "self_attn.v_proj"},
                                                                  {'a', "attention_conv.kernel_projection"},
                                                                  {'m', "mlp_conv.kernel_projection"},
                                                                  {'o', "self_attn.o_proj"},
                                                                  {'g', "mlp.gate_proj"},
                                                                  {'u', "mlp.up_proj"},
                                                                  {'d', "mlp.down_proj"}}};
        const auto readStart = AwakeClock::now();
        uint64_t readBytes = 0;
        for (uint32_t l = 0; l < kSliding; ++l)
          for (const auto &[key, tensor] : parts) {
            const model::SourceTensor &t =
                checkpoint.require("layers." + std::to_string(l) + "." + tensor + ".weight");
            if (t.dtype != "BF16") throw std::runtime_error(std::string(tensor) + " is not BF16");
            std::vector<uint8_t> bytes(t.bytes);
            t.read(0, bytes);
            readBytes += bytes.size();
            std::vector<float> &values = realWeightValues["wl" + std::to_string(l) + key];
            values.resize(bytes.size() / 2);
            for (size_t i = 0; i < values.size(); ++i) {
              const uint32_t bits = uint32_t(bytes[2 * i] | bytes[2 * i + 1] << 8) << 16;
              std::memcpy(&values[i], &bits, 4);
            }
          }
        emit("event=d2_read " + tag + " bundle=" + dir.string() + " layers=" + std::to_string(kSliding) +
             " read_mib=" + fmt(double(readBytes) / 1048576.0, 1) + " read_ms=" + fmt(millisecondsSince(readStart), 0) +
             " " + memoryFields() + " " + resources() + " verdict=ok");
        const Mode &mode = aloneModes[0];
        // CPU ranges (no GPU, no ANE run): each op's largest |value| in the fp32 reference at 16 rows, tool_rev 8's
        // chain on its uniform input (d2naive, which gave NaN), then the data flow of addLayers (d2stack) on rows of
        // RMS 1 with the norms' multipliers folded into the columns they scale. Control: d2naive must pass 65504
        // where the ANE gave NaN.
        const auto normalInput = [&](Layer &L) {
          std::mt19937 rng(29);
          std::normal_distribution<float> unit;
          auto *in = static_cast<uint8_t *>(L.input.buffer.contents());
          for (uint32_t c = 0; c < kHidden; ++c)
            for (uint32_t r = 0; r < L.rows; ++r)
              reinterpret_cast<_Float16 *>(in + uint64_t{c} * L.input.strideBytes)[r] = _Float16(unit(rng));
        };
        const auto ranges = [&](const char *name, bool gaussian) {
          Layer L = build(backend, candidate(name, 1.0), mode, 16, 0x5eedD200ull + 16, "d2_ranges");
          if (gaussian) normalInput(L);
          std::string text;
          static_cast<void>(control(L, false, &text));
          emit("event=d2_ranges " + tag + " program=" + name + " input=" + (gaussian ? "normal" : "uniform") + text +
               " fp16_max=65504 verdict=ok");
          return L;
        };
        static_cast<void>(ranges("d2naive-4", false));
        for (uint32_t l = 0; l < kSliding; ++l) {
          const auto norm = [&](const char *which) {
            const model::SourceTensor &t =
                checkpoint.require("layers." + std::to_string(l) + "." + which + ".weight");
            std::vector<uint8_t> bytes(t.bytes);
            t.read(0, bytes);
            std::vector<float> w(bytes.size() / 2);
            for (size_t i = 0; i < w.size(); ++i) {
              const uint32_t bits = uint32_t(bytes[2 * i] | bytes[2 * i + 1] << 8) << 16;
              std::memcpy(&w[i], &bits, 4);
            }
            return w;
          };
          const std::vector<float> input = norm("input_layernorm"), post = norm("post_attention_layernorm");
          for (const char key : {'q', 'k', 'v', 'a', 'm', 'g', 'u'}) {
            const std::vector<float> &w = key == 'm' || key == 'g' || key == 'u' ? post : input;
            std::vector<float> &values = realWeightValues["wl" + std::to_string(l) + key];
            for (size_t i = 0; i < values.size(); ++i) values[i] *= w[i % kHidden];
          }
        }
        static_cast<void>(ranges("d2stack-4", true));
        if (GpuLayer::env("SPLIT_D2_CPU_ONLY", "0") == std::string("1")) {
          realWeightValues.clear();
          candidates.clear();
          aloneRows.clear();
        }
        const uint32_t maxRows = aloneRows.empty() ? 16 : *std::ranges::max_element(aloneRows);
        std::optional<DraftGpu> gpuArm;
        if (!aloneRows.empty()) gpuArm.emplace(backend, kSliding, maxRows);
        DraftGpu *gpuPtr = gpuArm ? &*gpuArm : nullptr;
        for (const uint32_t rows : aloneRows) {
          const std::string base = "phase=d2draft mode=" + mode.name() + " rows=" + std::to_string(rows) +
                                   " lanes=" + fmt(rows / 16.0, 1) + " gpu_format=af4g64";
          guard(base);
          emit("event=progress " + tag + " " + base + " step=" + std::to_string(++step) + " " + resources());
          std::vector<Layer> layers;
          layers.reserve(2);
          std::vector<std::optional<Ready>> programs;
          for (const char *name : {"d2stack-4", "d2stack-1"}) {
            const std::string head = base + " program=" + name;
            guard(head);
            layers.push_back(build(backend, candidate(name, 1.0), mode, rows, 0x5eedD200ull + rows,
                                   "d2_" + ident(name) + "_" + ident(mode.name()) + "_r" + std::to_string(rows) +
                                       "_rev" + std::to_string(kSplitToolRev)));
            normalInput(layers.back());
            programs.push_back(prepare(backend, layers.back(), tag, head, invalid));
            emit("event=d2_program " + tag + " " + head + " weight_mib=" +
                 fmt(double(layers.back().weightBytes()) / 1048576.0, 1) + " " + memoryFields() + " verdict=" +
                 (programs.back() ? "ok" : "INVALID"));
          }
          static_cast<void>(gpuPtr->run(rows));
          const bool gpuOk = gpuPtr->finite(rows);
          emit("event=gpu_control " + tag + " " + base + " finite=" + (gpuOk ? "1" : "0") +
               " verdict=" + (gpuOk ? "ok" : "INVALID(gpu_control)"));
          if (!programs[0] || !programs[1] || !gpuOk) {
            if (!gpuOk) ++invalid;
            for (auto &p : programs)
              if (p) purge(*p->program);
            continue;
          }
          const auto timed = [&](const std::function<double()> &one) {
            static_cast<void>(one());
            std::vector<double> times;
            const auto start = AwakeClock::now();
            while (times.size() < evaluations && (times.size() < 10 || millisecondsSince(start) < 2000))
              times.push_back(one());
            return stats(times);
          };
          const std::vector<std::string> arms{"gpu4", "ane_stack4", "ane_layer_x4"};
          const auto arm = [&](size_t i) -> std::function<double()> {
            if (i == 0) return [&] { return gpuPtr->run(rows); };
            if (i == 1) return [&] { return programs[0]->runner->run(1); };
            return [&] { return programs[1]->runner->run(kSliding); };
          };
          std::vector<std::vector<double>> medians(arms.size()), ratios(arms.size());
          std::vector<double> colds;
          double aaMax = 0;
          for (uint32_t r = 0; r < kD2Rounds; ++r) {
            std::this_thread::sleep_for(std::chrono::seconds(3));
            colds.push_back(programs[0]->runner->run(1));
            const Stats a1 = timed(arm(0)), a2 = timed(arm(0));
            const double aa = std::fabs(a1.median - a2.median) / ((a1.median + a2.median) / 2);
            aaMax = std::max(aaMax, aa);
            std::vector<double> got(arms.size());
            got[0] = (a1.median + a2.median) / 2;
            for (size_t i = r % 2 ? arms.size() - 1 : 1; i >= 1 && i < arms.size(); r % 2 ? --i : ++i) {
              const Stats s = timed(arm(i));
              got[i] = s.median;
              emit("event=d2_window " + tag + " " + base + " round=" + std::to_string(r + 1) + " arm=" + arms[i] +
                   " " + statFields("ms", s) + " verdict=ok");
            }
            emit("event=d2_aa " + tag + " " + base + " round=" + std::to_string(r + 1) + " " + statFields("a1", a1) +
                 " " + statFields("a2", a2) + " aa_spread=" + fmt(aa, 4) + " cold_ms=" + fmt(colds.back(), 3) +
                 " verdict=ok");
            for (size_t i = 0; i < arms.size(); ++i) medians[i].push_back(got[i]), ratios[i].push_back(got[i] / got[0]);
          }
          std::this_thread::sleep_for(std::chrono::seconds(10));
          const double cold10 = programs[0]->runner->run(1);
          for (size_t i = 0; i < arms.size(); ++i) {
            const Stats per = stats(medians[i]), ratio = stats(ratios[i]);
            const std::string result = i == 0                                         ? "reference"
                                       : ratio.max < 1.0 && 1.0 - ratio.max > aaMax   ? "gain"
                                       : ratio.min > 1.0 && ratio.min - 1.0 > aaMax   ? "slower"
                                                                                      : "within_noise";
            emit("event=d2_summary " + tag + " " + base + " arm=" + arms[i] + " rounds=" +
                 std::to_string(kD2Rounds) + " " + statFields("step_ms", per) + " " +
                 statFields("ratio_to_gpu4", ratio) + " aa_spread_max=" + fmt(aaMax, 4) + " result=" + result +
                 " verdict=ok");
          }
          emit("event=d2_cold " + tag + " " + base + " " + statFields("cold_after_3s_ms", stats(colds)) +
               " cold_after_10s_ms=" + fmt(cold10, 3) + " verdict=ok");
          for (auto &p : programs) purge(*p->program);
        }
        realWeightValues.clear();
        candidates.clear();
      }
      if (fp16Stats) {
        // P56 RW2 (level 1, read-only): what BF16 -> FP16 does to each BF16 tensor whose name starts with a filter
        // (default the drafter's, language_model.mtp.) of SPLIT_REAL_TARGET: values past fp16's 65,504 (overflow),
        // nonzero values that round to 0 (below 2^-25) or to subnormals (below 2^-14), the largest magnitude, and the
        // round trip's relative RMS error over the tensor. Control first: known values with a known answer.
        struct Count final {
          uint64_t values = 0, overflow = 0, zeroed = 0, subnormal = 0;
          double peak = 0, err = 0, ref = 0;
          void add(float v) {
            ++values;
            const float a = std::fabs(v);
            peak = std::max(peak, double(a));
            if (a > 65504.0f) ++overflow;
            else if (a != 0 && a < 0x1p-25f) ++zeroed;
            else if (a != 0 && a < 0x1p-14f) ++subnormal;
            const double back = a > 65504.0f ? double(v) : double(float(_Float16(v)));
            err += (back - v) * (back - v), ref += double(v) * v;
          }
        };
        Count control;
        for (const float v : {70000.0f, 1e-9f, 1e-6f, 1.0f, -0.5f}) control.add(v);
        const bool controlOk = control.overflow == 1 && control.zeroed == 1 && control.subnormal == 1;
        emit("event=fp16_control " + tag + " overflow=" + std::to_string(control.overflow) + " zeroed=" +
             std::to_string(control.zeroed) + " subnormal=" + std::to_string(control.subnormal) +
             " want=1,1,1 verdict=" + (controlOk ? "ok" : "INVALID(control)"));
        if (!controlOk) throw std::runtime_error("fp16 control failed");
        model::SafetensorsCheckpoint checkpoint(GpuLayer::env(
            "SPLIT_REAL_TARGET", "/var/www/splash-gemma4-next7-snap/install/models/.resolved/"
                                 "eddc38e398f4dea052361b45ef54c024cce043bc1cd97b3a8b6cf3cbc131e857/target"));
        Count all;
        uint32_t tensors = 0;
        for (const std::string &prefix : filters.empty() ? std::vector<std::string>{"language_model.mtp."} : filters)
          for (const std::string &name : checkpoint.names(prefix)) {
            const model::SourceTensor &t = checkpoint.require(name);
            if (t.dtype != "BF16") continue;
            std::vector<uint8_t> bytes(t.bytes);
            t.read(0, bytes);
            Count c;
            for (uint64_t i = 0; i + 1 < bytes.size(); i += 2) {
              const uint32_t bits = uint32_t(bytes[i] | bytes[i + 1] << 8) << 16;
              float v;
              std::memcpy(&v, &bits, 4);
              c.add(v), all.add(v);
            }
            ++tensors;
            emit("event=fp16_tensor " + tag + " name=" + name + " values=" + std::to_string(c.values) +
                 " overflow=" + std::to_string(c.overflow) + " zeroed=" + std::to_string(c.zeroed) + " subnormal=" +
                 std::to_string(c.subnormal) + " abs_max=" + fmt(c.peak, 4) + " round_trip_rel_rms=" +
                 fmt(std::sqrt(c.err / std::max(c.ref, 1e-30)), 8) + " verdict=ok");
          }
        emit("event=fp16_summary " + tag + " tensors=" + std::to_string(tensors) + " values=" +
             std::to_string(all.values) + " overflow=" + std::to_string(all.overflow) + " zeroed=" +
             std::to_string(all.zeroed) + " subnormal=" + std::to_string(all.subnormal) + " abs_max=" +
             fmt(all.peak, 4) + " round_trip_rel_rms=" + fmt(std::sqrt(all.err / std::max(all.ref, 1e-30)), 8) +
             " verdict=ok");
        candidates.clear();
      }
      if (realFfn) {
        // P56 RW4 (level 1, owner 2026-12-14: read-only weight files, no engine, no inference): the live checkpoint's
        // dense FFN layer by layer (filters: layers "0-29" or "5"), read from its safetensors (SPLIT_REAL_TARGET).
        // Each projection's MLX affine codes go to Splash's GPU kernels as the engine stages them (mlxNative) and,
        // dequantized, to the ANE as fp16 or row-scaled int8 constants of the same values. Inputs: N(0, 1) times the
        // layer's pre-FFN norm multipliers (real activations are level 2), bf16 values that fp16 holds exactly, the
        // same rows for both. Per layer, mode and rows: the GPU's control (vs CPU fp32), the ANE's (prepare's, vs CPU
        // fp32) and the ANE against the GPU on every row; then SPLIT_REAL_ROUNDS rounds (1), each an A/A pair of the
        // ANE's FFN on random weights, then ane_real and gpu_real windows (the ANE's wall, the GPU's gpuSeconds).
        const std::filesystem::path dir = GpuLayer::env(
            "SPLIT_REAL_TARGET", "/var/www/splash-gemma4-next7-snap/install/models/.resolved/"
                                 "eddc38e398f4dea052361b45ef54c024cce043bc1cd97b3a8b6cf3cbc131e857/target");
        const uint32_t realRounds = uint32_t(std::stoul(GpuLayer::env("SPLIT_REAL_ROUNDS", "1")));
        // Variant B (SPLIT_REAL_UP_SCALE s): the ANE's up weights at 1/s, so gelu(gate) * up and the output are the
        // FFN's at 1/s (up enters linearly; folding into down would leave gelu(gate) * up, which passes 65504 first in
        // 13 layers, run 1797287725_2024). The dense output's own RMS norm (denseOutputNorm, Gemma4Ffn.cpp:141-142)
        // cancels the scale; the ANE is compared with the GPU's output at 1/s. SPLIT_REAL_CPU_ONLY=1: no GPU or ANE run, each layer's fp32 reference on every row of the
        // largest rows (op_max per op: fg, fu, fa = gelu(gate) * up, fd = the ANE's output; fa and fd after 1/s).
        const double upScale = std::stod(GpuLayer::env("SPLIT_REAL_UP_SCALE", "1"));
        const bool realCpuOnly = GpuLayer::env("SPLIT_REAL_CPU_ONLY", "0") == std::string("1");
        model::SafetensorsCheckpoint checkpoint(dir);
        const auto bytesOf = [&](const std::string &name) {
          const model::SourceTensor &t = checkpoint.require(name);
          std::vector<uint8_t> bytes(t.bytes);
          t.read(0, bytes);
          return bytes;
        };
        std::vector<uint32_t> layerList;
        for (const std::string &f : filters) {
          const auto dash = f.find('-');
          const uint32_t first = uint32_t(std::stoul(f.substr(0, dash))),
                         last = dash == std::string::npos ? first : uint32_t(std::stoul(f.substr(dash + 1)));
          for (uint32_t l = first; l <= last; ++l) layerList.push_back(l);
        }
        const uint32_t maxRows = *std::ranges::max_element(aloneRows);
        // The ANE's FFN on random weights per mode and rows: the speed reference.
        std::map<std::string, std::pair<Layer, std::optional<Ready>>> randomArms;
        for (const Mode &mode : aloneModes)
          for (const uint32_t rows : aloneRows) {
            const std::string key = mode.name() + ":" + std::to_string(rows),
                              head = "phase=realffn arm=ane_random mode=" + mode.name() + " rows=" + std::to_string(rows);
            if (realCpuOnly) continue;
            guard(head);
            auto &[layer, ready] = randomArms[key];
            layer = build(backend, candidate("ffn", 1.0), mode, rows, 0x5eed9000ull + rows,
                          "rw4_random_" + ident(mode.name()) + "_r" + std::to_string(rows) + "_rev" +
                              std::to_string(kSplitToolRev));
            ready = prepare(backend, layer, tag, head, invalid);
          }
        for (const uint32_t l : layerList) {
          const std::string prefix = "language_model.model.layers." + std::to_string(l) + ".";
          const std::string base = "phase=realffn layer=" + std::to_string(l);
          guard(base);
          const auto readStart = AwakeClock::now();
          GpuLayer::RealDense real;
          const std::array<std::tuple<const char *, uint32_t, uint32_t>, 3> projections{
              {{"gate", GpuLayer::kFfn, kHidden}, {"up", GpuLayer::kFfn, kHidden}, {"down", kHidden, GpuLayer::kFfn}}};
          uint64_t fileBytes = 0;
          for (size_t i = 0; i < 3; ++i) {
            const auto &[proj, n, k] = projections[i];
            const std::string p = prefix + "mlp." + proj + "_proj.";
            const std::vector<uint8_t> w = bytesOf(p + "weight"), s = bytesOf(p + "scales"), z = bytesOf(p + "biases");
            fileBytes += w.size() + s.size() + z.size();
            const uint32_t bits = uint32_t(w.size() * 8 / (uint64_t{n} * k));
            const std::string format = "af" + std::to_string(bits) + "g64";
            real.formats[i] = gguf_reference::fmtNamed(format);
            if (real.formats[i] == gguf_reference::FMT_COUNT || s.size() != uint64_t{n} * (k / 64) * 2)
              throw std::runtime_error("unexpected format of " + p + "weight: " + format);
            real.natives[i] = gguf_reference::mlxNative(real.formats[i], n, k, w, s, z);
            real.label += std::string(i == 1 ? "|" : i == 2 ? "," : "") + format;
          }
          const std::vector<uint8_t> normBytes = bytesOf(prefix + "pre_feedforward_layernorm.weight");
          std::vector<float> norm(kHidden);
          for (uint32_t c = 0; c < kHidden; ++c) {
            const uint32_t bits = uint32_t(normBytes[2 * c] | normBytes[2 * c + 1] << 8) << 16;
            std::memcpy(&norm[c], &bits, 4);
          }
          // Gemma's norms may be stored as the multipliers or 1 below them: the median tells.
          std::vector<float> sorted = norm;
          std::ranges::nth_element(sorted, sorted.begin() + kHidden / 2);
          const bool below = sorted[kHidden / 2] < 0.5f;
          if (below)
            for (float &v : norm) v += 1.0f;
          GpuLayer gpuLayer(backend, maxRows, &real);
          real.natives = {};
          double peak = 0, sum = 0;
          for (const std::vector<float> &v : gpuLayer.values)
            for (const float w : v) peak = std::max(peak, double(std::fabs(w))), sum += std::fabs(w);
          std::mt19937 rng(0x5eedu + l);
          std::normal_distribution<float> normal;
          auto *x = static_cast<__bf16 *>(gpuLayer.input.contents());
          for (uint32_t r = 0; r < maxRows; ++r)
            for (uint32_t c = 0; c < kHidden; ++c) x[uint64_t{r} * kHidden + c] = __bf16(normal(rng) * norm[c]);
          emit("event=realffn_read " + tag + " " + base + " formats=" + gpuLayer.denseFormats + " file_mib=" +
               fmt(double(fileBytes) / 1048576.0, 1) + " read_ms=" + fmt(millisecondsSince(readStart), 0) +
               " norm_median=" + fmt(sorted[kHidden / 2], 4) + " norm_stored_below=" + (below ? "1" : "0") +
               " weight_abs_max=" + fmt(peak, 5) + " weight_abs_mean=" +
               fmt(sum / double(3ull * GpuLayer::kFfn * kHidden), 6) + " " + memoryFields() + " verdict=ok");
          realWeightValues = {{"wfg", gpuLayer.values[0]}, {"wfu", gpuLayer.values[1]}, {"wfd", gpuLayer.values[2]}};
          for (float &v : realWeightValues["wfu"]) v = float(v / upScale);
          if (realCpuOnly) {
            Layer layer = build(backend, candidate("ffn", 1.0), aloneModes[0], maxRows, 0x5eedA000ull + l, "rw4_ranges");
            auto *in = static_cast<uint8_t *>(layer.input.buffer.contents());
            for (uint32_t c = 0; c < kHidden; ++c)
              for (uint32_t r = 0; r < maxRows; ++r)
                reinterpret_cast<_Float16 *>(in + uint64_t{c} * layer.input.strideBytes)[r] =
                    _Float16(float(x[uint64_t{r} * kHidden + c]));
            std::string text;
            static_cast<void>(control(layer, false, &text, true));
            emit("event=realffn_ranges " + tag + " " + base + " rows=" + std::to_string(maxRows) + " up_scale=" +
                 fmt(upScale, 1) + text + " fp16_max=65504 verdict=ok");
            realWeightValues.clear();
            continue;
          }
          for (const uint32_t rows : aloneRows) {
            static_cast<void>(gpuLayer.submit(rows, 0).wait());
            const auto [gpuErr, gpuNans] = gpuLayer.control(rows);
            const auto *y = static_cast<const __bf16 *>(gpuLayer.output.contents());
            for (const Mode &mode : aloneModes) {
              const std::string head = base + " mode=" + mode.name() + " rows=" + std::to_string(rows) +
                                       " formats=" + gpuLayer.denseFormats + " up_scale=" + fmt(upScale, 1);
              guard(head);
              emit("event=progress " + tag + " " + head + " step=" + std::to_string(++step) + " " + resources());
              Layer layer = build(backend, candidate("ffn", 1.0), mode, rows, 0x5eedA000ull + l,
                                  "rw4_l" + std::to_string(l) + "_" + ident(mode.name()) + "_r" +
                                      std::to_string(rows) + "_rev" + std::to_string(kSplitToolRev));
              auto *in = static_cast<uint8_t *>(layer.input.buffer.contents());
              for (uint32_t c = 0; c < kHidden; ++c)
                for (uint32_t r = 0; r < rows; ++r)
                  reinterpret_cast<_Float16 *>(in + uint64_t{c} * layer.input.strideBytes)[r] =
                      _Float16(float(x[uint64_t{r} * kHidden + c]));
              std::optional<Ready> ready = prepare(backend, layer, tag, head, invalid);
              if (!ready) continue;
              // The ANE against the GPU on every row.
              double err = 0, ref = 0, outPeak = 0;
              const auto *out = static_cast<const uint8_t *>(layer.output.buffer.contents());
              for (uint32_t c = 0; c < kHidden; ++c)
                for (uint32_t r = 0; r < rows; ++r) {
                  const double a = double(
                                   reinterpret_cast<const _Float16 *>(out + uint64_t{c} * layer.output.strideBytes)[r]),
                               g = double(y[uint64_t{r} * kHidden + c]) / upScale;
                  err += (a - g) * (a - g), ref += g * g, outPeak = std::max(outPeak, std::fabs(g));
                }
              const double vsGpu = std::sqrt(err / std::max(ref, 1e-30));
              const bool ok = gpuNans == 0 && gpuErr <= kControlTolerance && std::isfinite(vsGpu);
              emit("event=realffn_control " + tag + " " + head + " gpu_rel_rms_vs_cpu=" + fmt(gpuErr, 5) +
                   " gpu_nan=" + std::to_string(gpuNans) + " ane_rel_rms_vs_gpu=" + fmt(vsGpu, 5) +
                   " output_abs_max=" + fmt(outPeak, 3) + " compile_load_ms=" + fmt(ready->compileMs, 0) +
                   " weight_mib=" + fmt(double(layer.weightBytes()) / 1048576.0, 1) + " " + memoryFields() +
                   " verdict=" + (ok ? "ok" : "INVALID(gpu_control)"));
              if (!ok) {
                ++invalid;
                purge(*ready->program);
                continue;
              }
              auto &randomArm = randomArms.at(mode.name() + ":" + std::to_string(rows)).second;
              const auto gpuWindow = [&] {
                static_cast<void>(gpuLayer.submit(rows, 0).wait());
                std::vector<double> times;
                const auto start = AwakeClock::now();
                while (times.size() < evaluations && (times.size() < 10 || millisecondsSince(start) < 4000))
                  times.push_back(gpuLayer.submit(rows, 0).wait().gpuSeconds * 1000);
                return times;
              };
              std::vector<double> realMedians, randomMedians, gpuMedians, realToRandom, realToGpu;
              double aaMax = 0;
              for (uint32_t round = 0; round < realRounds && randomArm; ++round) {
                const Stats a1 = stats(window(*randomArm)), a2 = stats(window(*randomArm));
                const double aa = std::fabs(a1.median - a2.median) / ((a1.median + a2.median) / 2);
                aaMax = std::max(aaMax, aa);
                Stats realStats, gpuStats;
                if (round % 2) gpuStats = stats(gpuWindow()), realStats = stats(window(*ready));
                else realStats = stats(window(*ready)), gpuStats = stats(gpuWindow());
                const double random = (a1.median + a2.median) / 2;
                realMedians.push_back(realStats.median), randomMedians.push_back(random);
                gpuMedians.push_back(gpuStats.median);
                realToRandom.push_back(realStats.median / random), realToGpu.push_back(realStats.median / gpuStats.median);
                emit("event=realffn_window " + tag + " " + head + " round=" + std::to_string(round + 1) + " " +
                     statFields("ane_random", a1) + " aa_spread=" + fmt(aa, 4) + " " + statFields("ane_real", realStats) +
                     " " + statFields("gpu_real_gpu", gpuStats) + " verdict=ok");
                if (realRounds > 1) std::this_thread::sleep_for(std::chrono::seconds(3));
              }
              if (!realMedians.empty()) {
                const Stats r = stats(realToRandom), g = stats(realToGpu);
                const std::string speed = realRounds < 5                                   ? "too_few_rounds"
                                          : r.max < 1.0 && 1.0 - r.max > aaMax             ? "real_faster"
                                          : r.min > 1.0 && r.min - 1.0 > aaMax             ? "real_slower"
                                                                                           : "within_noise";
                emit("event=realffn_summary " + tag + " " + head + " rounds=" + std::to_string(realRounds) + " " +
                     statFields("ane_real_ms", stats(realMedians)) + " " +
                     statFields("ane_random_ms", stats(randomMedians)) + " " +
                     statFields("gpu_real_gpu_ms", stats(gpuMedians)) + " " +
                     statFields("ratio_real_to_random", r) + " " + statFields("ratio_ane_to_gpu", g) +
                     " aa_spread_max=" + fmt(aaMax, 4) + " real_vs_random=" + speed + " verdict=ok");
              }
              purge(*ready->program);
            }
          }
          realWeightValues.clear();
        }
        for (auto &[key, arm] : randomArms)
          if (arm.second) purge(*arm.second->program);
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
