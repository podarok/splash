// Whether a Gemma 4 26B-A4B MTP drafter's token step could run on the Neural Engine beside the GPU: one ANE program
// per case of the step's shape on random weights, its latency alone and under a bandwidth-bound GPU load, and that
// load's throughput with and without the ANE:
//   ane-drafter-benchmark <metallib> [evaluations] [case-filter]
// The step: pre_projection 5632->1024; 4 blocks of RMSNorm, q_proj 1024->4096, o_proj 4096->1024 (the attention over
// the target's K/V between them is skipped: o_proj reads q), RMSNorm, gate/up 1024->8192 (GELU-tanh gate), down
// 8192->1024, each with its residual; a final RMSNorm; the head (none, the keep-list's 75,030 rows or the full
// 262,144) and post_projection 1024->2816, together one projection of the normed hidden cut into chunks of at most
// 16,384 rows (the most some ANE compilers take, AneFfn::kMostAneChannels). Norm gains are left out. Weights are
// IOSurface inputs as AneFfn's are: int8 dequantized by 1/128 with per-row fp16 scales after the matmul, or fp16.
// Rows are the drafted tokens' lanes (1 or 4). Each case's program is checked against a CPU fp32 reference of the
// same weights before it is timed (the control: a NaN-poisoned output, then relative RMS error at most 3%); a failed
// control makes the case INVALID and it is not timed. logfmt lines go to stdout and are appended to
// ~/.omlx/logs/ec_ane_drafter_bench.log. A case filter is a substring of the case name (e.g. "int8-narrow").
#include "AwakeClock.hpp"
#include "ane/Program.hpp"
#include "metal/MetalBackend.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace splash;
using Element = ane::Surface::Element;

constexpr uint32_t kToolRev = 1;
constexpr uint32_t kHidden = 1024, kInput = 5632, kQ = 4096, kFfn = 8192, kPost = 2816, kBlocks = 4;
constexpr uint32_t kMostRows = 16384;
constexpr uint32_t kWarmup = 10, kChainDepth = 4;
constexpr double kControlTolerance = 0.03;
constexpr uint64_t kStreamBytes = 512ull << 20;

FILE *logFile = nullptr;
void emit(const std::string &line) {
  std::printf("%s\n", line.c_str());
  std::fflush(stdout);
  if (logFile) {
    std::fprintf(logFile, "%s\n", line.c_str());
    std::fflush(logFile);
  }
}
std::string fmt(double value, int digits = 3) {
  char text[64];
  std::snprintf(text, sizeof text, "%.*f", digits, value);
  return text;
}

uint64_t splitmix(uint64_t &state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
float uniform(uint64_t &state) { return float(splitmix(state) >> 40) / float(1 << 24) * 2.0f - 1.0f; }

// One fp16 record per constant, as ane::constantBlob writes a single one.
struct Blob final {
  std::vector<uint8_t> bytes = std::vector<uint8_t>(64);
  uint32_t count = 0;
  uint64_t add(std::span<const _Float16> values) {
    const uint64_t meta = bytes.size(), data = meta + 64;
    bytes.resize(data + (values.size_bytes() + 63) / 64 * 64);
    const auto put = [&](uint64_t offset, auto value) { std::memcpy(bytes.data() + offset, &value, sizeof value); };
    put(meta, uint32_t{0xdeadbeef});
    put(meta + 4, uint32_t{1});
    put(meta + 8, uint64_t{values.size_bytes()});
    put(meta + 16, data);
    std::memcpy(bytes.data() + data, values.data(), values.size_bytes());
    ++count;
    return meta;
  }
  std::vector<uint8_t> finish() {
    if (!count) {
      const _Float16 one = 1;
      add({&one, 1});
    }
    std::memcpy(bytes.data(), &count, 4);
    const uint32_t version = 2;
    std::memcpy(bytes.data() + 4, &version, 4);
    return bytes;
  }
};

enum class Head { None, Narrow, Full };
const char *headName(Head head) { return head == Head::None ? "none" : head == Head::Narrow ? "narrow" : "full"; }
uint32_t vocabulary(Head head) { return head == Head::None ? 0 : head == Head::Narrow ? 75030 : 262144; }

struct Case final {
  bool int8;
  Head head;
  uint32_t rows;
  std::string name() const {
    return std::string(int8 ? "int8" : "fp16") + "-" + headName(head) + "-r" + std::to_string(rows);
  }
};

// A projection's weights: an [n, k] surface and, for int8, per-row scales in the blob.
struct Matrix final {
  std::string name;
  uint32_t n, k;
  ane::Surface weights;
  std::vector<float> scales;
  uint64_t scaleOffset = 0;
  float at(uint32_t row, uint32_t column) const {
    const auto *base = static_cast<const uint8_t *>(weights.buffer.contents()) + uint64_t{row} * weights.strideBytes;
    if (weights.element == Element::Int8)
      return float(reinterpret_cast<const int8_t *>(base)[column]) / 128.0f * scales[row];
    return float(reinterpret_cast<const _Float16 *>(base)[column]);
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
    for (const Matrix &m : matrices) bytes += uint64_t{m.n} * m.k * (shape.int8 ? 1 : 2);
    return bytes;
  }
};

Matrix makeMatrix(metal::MetalBackend &backend, std::string name, uint32_t n, uint32_t k, bool int8, uint64_t &seed,
                  Blob &blob) {
  Matrix m{std::move(name), n, k, ane::Surface::create(backend, n, k, int8 ? Element::Int8 : Element::Float16), {}, 0};
  const float base = 1.0f / std::sqrt(float(k));
  auto *bytes = static_cast<uint8_t *>(m.weights.buffer.contents());
  if (int8) {
    m.scales.resize(n);
    std::vector<_Float16> halves(n);
    for (uint32_t row = 0; row < n; ++row) {
      halves[row] = _Float16(base * (0.75f + 0.5f * (uniform(seed) * 0.5f + 0.5f)) * 1.7f);
      m.scales[row] = float(halves[row]);
      auto *values = reinterpret_cast<int8_t *>(bytes + uint64_t{row} * m.weights.strideBytes);
      for (uint32_t column = 0; column < k; column += 8) {
        const uint64_t word = splitmix(seed);
        for (uint32_t byte = 0; byte < 8 && column + byte < k; ++byte) {
          const int value = int((word >> (8 * byte)) & 0xff) - 128;
          values[column + byte] = int8_t(std::max(value, -127));
        }
      }
    }
    m.scaleOffset = blob.add(halves);
  } else {
    for (uint32_t row = 0; row < n; ++row) {
      auto *values = reinterpret_cast<_Float16 *>(bytes + uint64_t{row} * m.weights.strideBytes);
      for (uint32_t column = 0; column < k; ++column) values[column] = _Float16(uniform(seed) * base * 1.7f);
    }
  }
  return m;
}

std::string dims(uint64_t rows, uint64_t width) {
  return "[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]";
}
std::string f16t(uint64_t rows, uint64_t width) { return "tensor<fp16, " + dims(rows, width) + ">"; }
std::string fp16(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "fp16(%a)", value);
  return text;
}

Drafter build(metal::MetalBackend &backend, const Case &shape, uint64_t seed, const std::string &nonce) {
  Drafter d;
  d.shape = shape;
  const uint32_t R = shape.rows;
  const uint32_t total = vocabulary(shape.head) + kPost;
  d.chunks = (total + kMostRows - 1) / kMostRows;
  d.chunkRows = (total + d.chunks - 1) / d.chunks;
  d.outputRows = d.chunks * d.chunkRows;
  d.input = ane::Surface::create(backend, kInput, R, Element::Float16);
  d.output = ane::Surface::create(backend, d.chunkRows, d.chunks * R, Element::Float16);
  Blob blob;
  d.matrices.push_back(makeMatrix(backend, "wpre", kHidden, kInput, shape.int8, seed, blob));
  for (uint32_t b = 0; b < kBlocks; ++b) {
    const std::string i = std::to_string(b);
    d.matrices.push_back(makeMatrix(backend, "wq" + i, kQ, kHidden, shape.int8, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wo" + i, kHidden, kQ, shape.int8, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wg" + i, kFfn, kHidden, shape.int8, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wu" + i, kFfn, kHidden, shape.int8, seed, blob));
    d.matrices.push_back(makeMatrix(backend, "wd" + i, kHidden, kFfn, shape.int8, seed, blob));
  }
  for (uint32_t c = 0; c < d.chunks; ++c)
    d.matrices.push_back(makeMatrix(backend, "wh" + std::to_string(c), d.chunkRows, kHidden, shape.int8, seed, blob));
  auto *in = static_cast<uint8_t *>(d.input.buffer.contents());
  for (uint32_t row = 0; row < kInput; ++row)
    for (uint32_t r = 0; r < R; ++r)
      reinterpret_cast<_Float16 *>(in + uint64_t{row} * d.input.strideBytes)[r] = _Float16(uniform(seed));
  d.blob = blob.finish();

  // MIL: activations are [channels, rows] as AneFfn's.
  std::string params = d.input.bufferType(kInput, R) + " x", body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  line(f16t(kInput, R) + " x_t = tensor_buffer_to_tensor<ios17>(input = x)");
  std::map<std::string, const Matrix *> byName;
  for (const Matrix &m : d.matrices) {
    byName[m.name] = &m;
    params += ", " + m.weights.bufferType(m.n, m.k) + " " + m.name;
    line(std::string("tensor<") + ane::Surface::milType(m.weights.element) + ", " + dims(m.n, m.k) + "> " + m.name +
         "_t = tensor_buffer_to_tensor<ios17>(input = " + m.name + ")");
  }
  const std::string unit = fp16(1.0 / 128.0);
  const auto project = [&](const std::string &out, const std::string &weights, const std::string &x) {
    const Matrix &m = *byName.at(weights);
    std::string w = weights + "_t";
    if (shape.int8) {
      line(f16t(m.n, m.k) + " " + weights + "_d = dequantize(input = " + w + ", scale = " + unit + ")");
      w = weights + "_d";
    }
    const std::string product = shape.int8 ? out + "_m" : out;
    line(f16t(m.n, R) + " " + product + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + w +
         ", y = " + x + ")");
    if (shape.int8) {
      line(f16t(m.n, 1) + " " + weights + "_s = const()[name = string(\"" + weights + "_s\"), val = " +
           f16t(m.n, 1) + "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" +
           std::to_string(m.scaleOffset) + ")))]");
      line(f16t(m.n, R) + " " + out + " = mul(x = " + product + ", y = " + weights + "_s)");
    }
  };
  const auto norm = [&](const std::string &out, const std::string &x) {
    line(f16t(kHidden, R) + " " + out + "_sq = mul(x = " + x + ", y = " + x + ")");
    line(f16t(1, R) + " " + out + "_ms = reduce_mean(x = " + out +
         "_sq, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
    line(f16t(1, R) + " " + out + "_r = rsqrt(x = " + out + "_ms, epsilon = " + fp16(0x1p-14) + ")");
    line(f16t(kHidden, R) + " " + out + " = mul(x = " + x + ", y = " + out + "_r)");
  };
  project("h0", "wpre", "x_t");
  std::string h = "h0";
  for (uint32_t b = 0; b < kBlocks; ++b) {
    const std::string i = std::to_string(b), p = "b" + i + "_";
    norm(p + "n1", h);
    project(p + "q", "wq" + i, p + "n1");
    project(p + "o", "wo" + i, p + "q");
    line(f16t(kHidden, R) + " " + p + "h1 = add(x = " + h + ", y = " + p + "o)");
    norm(p + "n2", p + "h1");
    project(p + "g", "wg" + i, p + "n2");
    project(p + "u", "wu" + i, p + "n2");
    // gelu_tanh(g) = g/2 (1 + tanh(sqrt(2/pi) (g + 0.044715 g^3)))
    const std::string F = f16t(kFfn, R) + " " + p;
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
    line(f16t(kHidden, R) + " " + p + "h2 = add(x = " + p + "h1, y = " + p + "d)");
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
  d.function = "drafter_" + nonce;
  d.mil = "program(1.3)\n{\n    func " + d.function + "<ios18>(" + params + ") {\n" + body + "    } -> (y);\n}\n";
  return d;
}

// The CPU fp32 reference of the program over the same surfaces: output[c * chunkRows + row][r].
std::vector<float> reference(const Drafter &d) {
  const uint32_t R = d.shape.rows;
  const auto project = [&](const Matrix &m, const std::vector<float> &x) { // x: [k][R]
    std::vector<float> y(uint64_t{m.n} * R, 0.0f);
    for (uint32_t row = 0; row < m.n; ++row)
      for (uint32_t r = 0; r < R; ++r) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < m.k; ++k) sum += m.at(row, k) * x[uint64_t{k} * R + r];
        y[uint64_t{row} * R + r] = sum;
      }
    return y;
  };
  const auto norm = [&](const std::vector<float> &x) {
    std::vector<float> y(x.size());
    for (uint32_t r = 0; r < R; ++r) {
      double sq = 0;
      for (uint32_t k = 0; k < kHidden; ++k) sq += double(x[k * R + r]) * x[k * R + r];
      const float inv = float(1.0 / std::sqrt(sq / kHidden + 0x1p-14));
      for (uint32_t k = 0; k < kHidden; ++k) y[k * R + r] = x[k * R + r] * inv;
    }
    return y;
  };
  std::vector<float> x(uint64_t{kInput} * R);
  const auto *in = static_cast<const uint8_t *>(d.input.buffer.contents());
  for (uint32_t row = 0; row < kInput; ++row)
    for (uint32_t r = 0; r < R; ++r)
      x[uint64_t{row} * R + r] = float(reinterpret_cast<const _Float16 *>(in + uint64_t{row} * d.input.strideBytes)[r]);
  size_t index = 0;
  std::vector<float> h = project(d.matrices[index++], x);
  for (uint32_t b = 0; b < kBlocks; ++b) {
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

uint64_t ownFootprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
  return info.phys_footprint;
}
uint64_t wiredBytes() {
  vm_statistics64_data_t stats{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) !=
      KERN_SUCCESS)
    return 0;
  return uint64_t{stats.wire_count} * vm_page_size;
}
// aned's resident set, from ps (the service runs as root).
uint64_t anedResident() {
  FILE *pipe = popen("ps -axo rss=,comm= | awk '$2 == \"/usr/libexec/aned\" {print $1}'", "r");
  if (!pipe) return 0;
  unsigned long long kib = 0;
  if (std::fscanf(pipe, "%llu", &kib) != 1) kib = 0;
  pclose(pipe);
  return kib * 1024;
}
std::string mib(uint64_t bytes) { return fmt(double(bytes) / (1 << 20), 1); }
std::string mibDelta(uint64_t after, uint64_t before) {
  return fmt((double(after) - double(before)) / (1 << 20), 1);
}

struct Stats final {
  double median, min, max;
  size_t n;
};
Stats stats(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  const double median = n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
  return {median, values.front(), values.back(), n};
}
std::string statFields(const std::string &prefix, const Stats &s) {
  return prefix + "_median_ms=" + fmt(s.median) + " " + prefix + "_min_ms=" + fmt(s.min) + " " + prefix +
         "_max_ms=" + fmt(s.max) + " " + prefix + "_n=" + std::to_string(s.n);
}

// ANE evaluations timed from the CPU: each run enqueues `depth` evaluations chained by the event and waits for the
// last one's report.
class Runner final {
public:
  Runner(metal::MetalBackend &backend, ane::Program &program, ane::Program::Binding binding)
      : program_(program), binding_(std::move(binding)), event_(backend.newSharedEvent()) {}

  double run(uint32_t depth) {
    struct Report final {
      std::mutex mutex;
      std::condition_variable changed;
      uint32_t done = 0;
      bool failed = false;
    };
    auto report = std::make_shared<Report>();
    const auto start = AwakeClock::now();
    const uint64_t first = ++value_;
    for (uint32_t i = 0; i < depth; ++i) {
      const uint64_t wait = value_, signal = ++value_;
      program_.enqueue(binding_, event_, wait, signal, [report](bool ok) {
        std::lock_guard lock(report->mutex);
        ++report->done;
        report->failed |= !ok;
        report->changed.notify_all();
      });
      if (i == 0) event_.signal(first);
    }
    std::unique_lock lock(report->mutex);
    if (!report->changed.wait_for(lock, std::chrono::seconds(20), [&] { return report->done == depth; }))
      throw std::runtime_error("ANE evaluation reported nothing within 20 s");
    if (report->failed) throw std::runtime_error("ANE evaluation failed");
    return millisecondsSince(start);
  }

private:
  ane::Program &program_;
  ane::Program::Binding binding_;
  metal::SharedEvent event_;
  uint64_t value_ = 0;
};

// A bandwidth-bound GPU load: a kernel that sums a 512 MiB buffer, two command buffers in flight.
class GpuStream final {
public:
  GpuStream() {
    device_ = MTLCreateSystemDefaultDevice();
    NSError *error = nil;
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
                        "kernel void stream_sum(device const float4 *a [[buffer(0)]], device float *out "
                        "[[buffer(1)]], constant uint &n [[buffer(2)]], uint gid [[thread_position_in_grid]], uint "
                        "grid [[threads_per_grid]]) { float4 s = 0; for (uint i = gid; i < n; i += grid) s += a[i]; "
                        "out[gid] = s.x + s.y + s.z + s.w; }\n";
    id<MTLLibrary> library = [device_ newLibraryWithSource:source options:nil error:&error];
    if (!library) throw std::runtime_error("stream kernel does not compile");
    pipeline_ = [device_ newComputePipelineStateWithFunction:[library newFunctionWithName:@"stream_sum"] error:&error];
    if (!pipeline_) throw std::runtime_error("stream pipeline failed");
    queue_ = [device_ newCommandQueue];
    data_ = [device_ newBufferWithLength:kStreamBytes options:MTLResourceStorageModePrivate];
    out_ = [device_ newBufferWithLength:kThreads * sizeof(float) options:MTLResourceStorageModePrivate];
  }
  ~GpuStream() { stop(); }

  void start() {
    stop_ = false;
    bytes_ = 0;
    thread_ = std::thread([this] {
      @autoreleasepool {
        id<MTLCommandBuffer> previous = nil;
        while (!stop_) {
          @autoreleasepool {
            id<MTLCommandBuffer> buffer = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
            [encoder setComputePipelineState:pipeline_];
            [encoder setBuffer:data_ offset:0 atIndex:0];
            [encoder setBuffer:out_ offset:0 atIndex:1];
            const uint32_t n = uint32_t(kStreamBytes / 16);
            [encoder setBytes:&n length:sizeof n atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder endEncoding];
            [buffer addCompletedHandler:^(id<MTLCommandBuffer>) { bytes_ += kStreamBytes; }];
            [buffer commit];
            if (previous) [previous waitUntilCompleted];
            previous = buffer;
          }
        }
        if (previous) [previous waitUntilCompleted];
      }
    });
  }
  void stop() {
    stop_ = true;
    if (thread_.joinable()) thread_.join();
  }
  // GB/s streamed over [begin, now): the bytes completed meanwhile.
  struct Mark final {
    AwakeClock::time_point time;
    uint64_t bytes;
  };
  Mark mark() const { return {AwakeClock::now(), bytes_.load()}; }
  static double rate(const Mark &a, const Mark &b) {
    return double(b.bytes - a.bytes) / 1e9 / (std::chrono::duration<double>(b.time - a.time).count());
  }

private:
  static constexpr uint32_t kThreads = 65536;
  id<MTLDevice> device_;
  id<MTLComputePipelineState> pipeline_;
  id<MTLCommandQueue> queue_;
  id<MTLBuffer> data_, out_;
  std::thread thread_;
  std::atomic<bool> stop_{true};
  std::atomic<uint64_t> bytes_{0};
};

void sleepSeconds(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2 || argc > 4) {
      std::fprintf(stderr, "usage: ane-drafter-benchmark <metallib> [evaluations] [case-filter]\n");
      return 2;
    }
    const uint32_t evaluations = argc >= 3 ? uint32_t(std::stoul(argv[2])) : 60;
    const std::string filter = argc == 4 ? argv[3] : "";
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
      for (const bool int8 : {true, false})
        for (const Head head : {Head::None, Head::Narrow, Head::Full})
          for (const uint32_t rows : {1u, 4u}) {
            const Case c{int8, head, rows};
            if (filter.empty() || c.name().find(filter) != std::string::npos) cases.push_back(c);
          }
      emit("event=start " + tag + " cases=" + std::to_string(cases.size()) + " evaluations=" +
           std::to_string(evaluations) + " warmup=" + std::to_string(kWarmup) + " chain_depth=" +
           std::to_string(kChainDepth) + " attention=skipped norm_gains=skipped gpu_shared_with_live_engine=1");
      const std::filesystem::path cache = std::filesystem::temp_directory_path() / ("ane-drafter-" + run);
      std::filesystem::create_directories(cache);
      uint32_t done = 0, invalid = 0;
      for (const Case &c : cases) {
        const std::string head = "case=" + c.name() + " weights=" + (c.int8 ? "int8" : "fp16") + " head=" +
                                 headName(c.head) + " rows=" + std::to_string(c.rows);
        emit("event=progress " + tag + " " + head + " phase=build done=" + std::to_string(done) + " total=" +
             std::to_string(cases.size()));
        Drafter d = build(backend, c, 0x5eed0000ull + done, run + "_" + std::to_string(done));
        const uint64_t footprint0 = ownFootprint(), wired0 = wiredBytes(), aned0 = anedResident();
        emit("event=progress " + tag + " " + head + " phase=compile chunks=" + std::to_string(d.chunks) +
             " chunk_rows=" + std::to_string(d.chunkRows) + " weight_mib=" + mib(d.weightBytes()) +
             " inputs=" + std::to_string(d.matrices.size() + 1));
        std::unique_ptr<ane::Program> program;
        const auto compileStart = AwakeClock::now();
        try {
          program = std::make_unique<ane::Program>(
              d.mil, d.blob, ane::Program::Limits{std::chrono::seconds(600), [] { return false; }}, cache);
        } catch (const std::exception &error) {
          emit("event=compile " + tag + " " + head + " compile_ms=" + fmt(millisecondsSince(compileStart), 0) +
               " verdict=INVALID(refused) error=\"" + std::string(error.what()).substr(0, 300) + "\"");
          ++invalid;
          ++done;
          continue;
        }
        const double compileMs = millisecondsSince(compileStart);
        const uint64_t footprint1 = ownFootprint(), wired1 = wiredBytes(), aned1 = anedResident();
        const uint32_t procedure = program->procedure(d.function);
        std::vector<ane::Surface> inputs;
        for (const std::string &name : program->inputs(procedure)) {
          if (name == "x") {
            inputs.push_back(d.input);
            continue;
          }
          const auto m = std::ranges::find(d.matrices, name, &Matrix::name);
          if (m == d.matrices.end()) throw std::runtime_error("unknown input " + name);
          inputs.push_back(m->weights);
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
        emit("event=memory " + tag + " " + head + " compile_load_ms=" + fmt(compileMs, 0) + " weight_surfaces_mib=" +
             mib(d.weightBytes()) + " own_footprint_mib=" + mib(footprint1) + " own_footprint_delta_load_mib=" +
             mibDelta(footprint1, footprint0) + " wired_delta_load_mib=" + mibDelta(wired1, wired0) +
             " wired_delta_first_eval_mib=" + mibDelta(wired2, wired0) + " aned_rss_mib=" + mib(aned2) +
             " aned_rss_delta_mib=" + mibDelta(aned2, aned0) + " aned_rss_delta_load_mib=" + mibDelta(aned1, aned0) +
             " note=wired_is_system_wide_noisy");
        if (!controlOk) {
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
             statFields("chained_step", aloneChain) + " weight_gbps_at_median=" +
             fmt(double(d.weightBytes()) / 1e6 / aloneChain.median, 1) + " verdict=ok");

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
        program.reset();
        ++done;
      }
      std::filesystem::remove_all(cache);
      emit("event=done " + tag + " cases=" + std::to_string(cases.size()) + " invalid=" + std::to_string(invalid) +
           " verdict=" + (invalid ? "INVALID(" + std::to_string(invalid) + "_cases)" : std::string("ok")));
      return invalid ? 1 : 0;
    } catch (const std::exception &error) {
      emit("event=error " + tag + " verdict=INVALID(exception) error=\"" + std::string(error.what()) + "\"");
      return 1;
    }
  }
}
