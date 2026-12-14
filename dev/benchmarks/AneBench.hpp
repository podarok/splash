#pragma once

// Shared pieces of the Neural Engine benchmarks (ane_drafter_benchmark.mm, ane_split_benchmark.mm): logfmt output,
// MIL weight blobs and weight modes (IOSurface inputs, BLOBFILE constants, constexpr_blockwise_shift_scale and
// constexpr_lut_to_dense at every width), CPU-side dequantized weights for the controls, ANE evaluation timing and a
// bandwidth-bound GPU stream kernel.
#include "AwakeClock.hpp"
#include "ane/Program.hpp"
#include "metal/MetalBackend.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <sys/mount.h>
#include <sys/sysctl.h>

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
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace splash;
using Element = ane::Surface::Element;

constexpr uint32_t kMostRows = 16384, kRowUnit = 64, kBlock = 32, kLutGroup = 64;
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

// Free space on the data volume (where the service keeps compiled programs and the engine its SSD cache) in GiB,
// and the system-wide free memory percentage memory_pressure reports (swap stays used until its pages are touched,
// so free swap does not gauge pressure); a sweep stops before a case once either falls below its floor. The engine's
// KV cache on disk is logged beside them, so that a movement of free space can be told from the engine's.
inline double diskFreeGib() {
  struct statfs stats{};
  if (statfs("/var/www", &stats) != 0) return 0;
  return double(stats.f_bavail) * double(stats.f_bsize) / double(1ull << 30);
}
// The first integer of a command's output after `marker`, or -1.
inline double commandNumber(const char *command, const char *marker) {
  FILE *pipe = popen(command, "r");
  if (!pipe) return -1;
  std::string output;
  char buffer[512];
  while (std::fgets(buffer, sizeof buffer, pipe)) output += buffer;
  pclose(pipe);
  const size_t at = output.find(marker);
  if (at == std::string::npos) return -1;
  return std::strtod(output.c_str() + at + std::strlen(marker), nullptr);
}
inline double memoryFreePercent() {
  return commandNumber("/usr/bin/memory_pressure -Q 2>/dev/null", "memory free percentage:");
}
inline double engineCacheGib() {
  const char *home = std::getenv("HOME");
  if (!home) return -1;
  const std::string command = "/usr/bin/du -sk \"" + std::string(home) + "/.omlx/cache/splash\" 2>/dev/null";
  FILE *pipe = popen(command.c_str(), "r");
  if (!pipe) return -1;
  unsigned long long kib = 0;
  const bool read = std::fscanf(pipe, "%llu", &kib) == 1;
  pclose(pipe);
  return read ? double(kib) / double(1ull << 20) : -1;
}
inline double swapFreeGib() {
  xsw_usage usage{};
  size_t size = sizeof usage;
  if (sysctlbyname("vm.swapusage", &usage, &size, nullptr, 0) != 0) return 0;
  return double(usage.xsu_avail) / double(1ull << 30);
}
inline std::string resources() {
  return "disk_free_gib=" + fmt(diskFreeGib(), 2) + " memory_free_pct=" + fmt(memoryFreePercent(), 0) +
         " swap_free_gib=" + fmt(swapFreeGib(), 2) + " engine_kv_cache_gib=" + fmt(engineCacheGib(), 2);
}
// Wired memory system-wide (the ANE service's buffers among it), this process's footprint, and the resident size
// of the processes named `name` (aned, ANECompilerService), in MiB.
inline double wiredMib() {
  vm_statistics64_data_t stats{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) !=
      KERN_SUCCESS)
    return -1;
  return double(stats.wire_count) * double(vm_page_size) / double(1 << 20);
}
inline double footprintMib() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return -1;
  return double(info.phys_footprint) / double(1 << 20);
}
inline double processRssMib(const std::string &name) {
  FILE *pipe = popen("/bin/ps -Ac -o rss=,comm=", "r");
  if (!pipe) return -1;
  double kib = 0;
  char buffer[512];
  while (std::fgets(buffer, sizeof buffer, pipe)) {
    char comm[400] = {};
    double rss = 0;
    if (std::sscanf(buffer, "%lf %399s", &rss, comm) == 2 && name == comm) kib += rss;
  }
  pclose(pipe);
  return kib / 1024.0;
}
inline std::string memoryFields() {
  return "wired_mib=" + fmt(wiredMib(), 0) + " footprint_mib=" + fmt(footprintMib(), 0) + " aned_rss_mib=" +
         fmt(processRssMib("aned"), 0) + " compiler_rss_mib=" + fmt(processRssMib("ANECompilerService"), 0);
}
// The disk floor: ANE_MIN_DISK_GIB (12; 8 while the live engine rewrites its SSD KV cache, coordinator 2026-12-14).
inline const double kMinDiskGib = [] {
  const char *value = std::getenv("ANE_MIN_DISK_GIB");
  return value && *value ? std::stod(value) : 12.0;
}();
inline const std::string kResourceFloors = "min_disk_free_gib=" + std::to_string(int(kMinDiskGib)) +
                                           " min_memory_free_pct=12 min_swap_free_gib=0.3";
inline bool resourcesOk() { return diskFreeGib() >= kMinDiskGib && memoryFreePercent() >= 12.0 && swapFreeGib() >= 0.3; }

// Has the service delete `program`'s kept compilation, which holds its constants on disk: a sweep of programs with
// hundreds of MiB of constants each otherwise fills the disk (round 2 took 15 GB in 26 programs).
void purge(ane::Program &program) {
  try {
    program.purge({std::chrono::seconds(60), [] { return false; }});
  } catch (const std::exception &error) {
    emit(std::string("event=purge_failed error=\"") + error.what() + "\"");
  }
}

uint64_t splitmix(uint64_t &state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
float uniform(uint64_t &state) { return float(splitmix(state) >> 40) / float(1 << 24) * 2.0f - 1.0f; }

// MIL blob storage v2 data types (coremltools MILBlob BlobDataType).
enum BlobType : uint32_t {
  kFp16 = 1, kUInt8 = 3, kInt8 = 4, kInt4 = 8, kUInt1 = 9, kUInt2 = 10, kUInt4 = 11, kUInt3 = 12, kUInt6 = 13
};

// One record per constant, as ane::constantBlob writes a single one; sub-byte values packed low bits first.
struct Blob final {
  std::vector<uint8_t> bytes = std::vector<uint8_t>(64);
  uint32_t count = 0;
  uint64_t add(const void *data, uint64_t size, uint32_t type) {
    const uint64_t meta = bytes.size(), at = meta + 64;
    bytes.resize(at + (size + 63) / 64 * 64);
    const auto put = [&](uint64_t offset, auto value) { std::memcpy(bytes.data() + offset, &value, sizeof value); };
    put(meta, uint32_t{0xdeadbeef});
    put(meta + 4, type);
    put(meta + 8, size);
    put(meta + 16, at);
    std::memcpy(bytes.data() + at, data, size);
    ++count;
    return meta;
  }
  uint64_t add(std::span<const _Float16> values) { return add(values.data(), values.size_bytes(), kFp16); }
  // `codes`, each `bits` wide (two's complement for a signed type), packed.
  uint64_t addPacked(std::span<const uint8_t> codes, uint32_t bits, uint32_t type) {
    std::vector<uint8_t> packed((codes.size() * bits + 7) / 8);
    uint64_t bit = 0;
    for (const uint8_t code : codes)
      for (uint32_t b = 0; b < bits; ++b, ++bit)
        if ((code >> b) & 1) packed[bit / 8] |= uint8_t(1u << (bit % 8));
    return add(packed.data(), packed.size(), type);
  }
  std::vector<uint8_t> finish() {
    if (!count) {
      const _Float16 one = 1;
      add({&one, 1});
    }
    std::memcpy(bytes.data(), &count, 4);
    const uint32_t version = 2;
    std::memcpy(bytes.data() + 4, &version, 4);
    return std::move(bytes);
  }
};

struct Mode final {
  // ConstInt8: int8 constants dequantized by 1/128 and per-row scales after the matmul, AneFfn's weights as
  // constants.
  // LowRank: each matrix as two fp16 constant factors of rank in / `rank`. Lookup: `bits`-bit weights in groups of 4
  // inputs, each token's partial sums of a group tabled by one small matmul and gathered by the weights' codes
  // (grouped: gather_along_axis, else gather).
  enum Kind { Surf, ConstFp16, Shift, Lut, Sparse, ConstInt8, LowRank, Lookup } kind;
  uint32_t bits = 16;
  bool isSigned = false, grouped = false; // Sparse: grouped = 2:4 structured mask
  double zeroPercent = 0;                 // Sparse: the share of zero weights
  // int8 activations: each projection's input rows quantized per token to int8 and dequantized before the matmul,
  // AneFfn's W8A8 pattern (quantize, dequantize by 1/128, the token's scale after the matmul).
  bool a8 = false;
  uint32_t rank = 0; // LowRank: the divisor of the input width
  // Lookup: inputs per group, and oneHot: the gather replaced by a matmul with a constant one-hot matrix (one 1 per
  // output and group) stored as constexpr_sparse_to_dense.
  uint32_t group = 4;
  bool oneHot = false;
  // conv: activations channels-first [1, C, 1, rows] and each projection a 1x1 conv (Apple's ANE transformer
  // layout) instead of a matmul over [1, 1, C, rows]; fp16 constants only.
  bool conv = false;
  std::string base() const {
    switch (kind) {
    case LowRank: return "lowrank" + std::to_string(rank);
    case Lookup:
      return "lookup" + std::to_string(bits) + (oneHot ? "-oh" : grouped ? "-ga" : "-g") +
             (group != 4 ? "-grp" + std::to_string(group) : "");
    case Surf: return bits == 8 ? "surf-int8" : "surf-fp16";
    case ConstFp16: return "const-fp16";
    case ConstInt8: return "const-int8";
    case Shift: return std::string("shift-") + (isSigned ? "int" : "uint") + std::to_string(bits);
    case Lut: return "lut" + std::to_string(bits) + (grouped ? "-g64" : "-t");
    case Sparse: {
      // 87.5 -> "87p5": the name goes into MIL function names.
      std::string percent = fmt(zeroPercent, 3);
      while (percent.back() == '0') percent.pop_back();
      if (percent.back() == '.') percent.pop_back();
      std::replace(percent.begin(), percent.end(), '.', 'p');
      return "sparse" + percent + (grouped ? "-s24" : "");
    }
    }
    return "";
  }
  std::string name() const { return base() + (a8 ? "-a8" : "") + (conv ? "-conv" : ""); }
  // Whether the matmul's rows take per-row scales after it.
  bool rowScaled() const { return (kind == Surf && bits == 8) || kind == ConstInt8; }
};
inline std::vector<Mode> allModes() {
  std::vector<Mode> modes{{Mode::Surf, 8}, {Mode::Surf, 16}, {Mode::ConstFp16, 16}};
  for (const uint32_t bits : {8u, 4u, 2u, 1u})
    for (const bool isSigned : {true, false}) modes.push_back({Mode::Shift, bits, isSigned});
  for (const uint32_t bits : {8u, 6u, 4u, 3u, 2u, 1u})
    for (const bool grouped : {false, true}) modes.push_back({Mode::Lut, bits, false, grouped});
  for (const double zeros : {0.0, 50.0, 75.0, 87.5, 93.75, 96.875})
    modes.push_back({Mode::Sparse, 16, false, false, zeros});
  modes.push_back({Mode::Sparse, 16, false, true, 50});
  modes.push_back({Mode::ConstInt8, 8, true});
  modes.push_back({Mode::ConstInt8, 8, true, false, 0, true});
  modes.push_back({Mode::Surf, 8, true, false, 0, true});
  modes.push_back({Mode::ConstFp16, 16, false, false, 0, true});
  {
    Mode conv{Mode::ConstFp16};
    conv.conv = true;
    modes.push_back(conv);
  }
  for (const uint32_t rank : {2u, 4u, 8u}) modes.push_back({Mode::LowRank, 16, false, false, 0, false, rank});
  for (const uint32_t bits : {1u, 2u})
    for (const uint32_t group : {4u, 3u, 2u})
      for (const int variant : {0, 1, 2}) // gather, gather_along_axis, one-hot
        modes.push_back({Mode::Lookup, bits, false, variant == 1, 0, false, 0, group, variant == 2});
  return modes;
}
// The blob type of `bits`-wide data; int2 and int1 have none in MILBlob, so they take the unsigned one of their width
// and the MIL type names the signed one, for the compiler to refuse or take.
uint32_t blobType(uint32_t bits, bool isSigned) {
  switch (bits) {
  case 8: return isSigned ? kInt8 : kUInt8;
  case 6: return kUInt6;
  case 4: return isSigned ? kInt4 : kUInt4;
  case 3: return kUInt3;
  case 2: return kUInt2;
  default: return kUInt1;
  }
}

std::string dims(uint64_t rows, uint64_t width) {
  return "[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]";
}
std::string f16t(uint64_t rows, uint64_t width) { return "tensor<fp16, " + dims(rows, width) + ">"; }
std::string fp16(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "%a", value);
  return std::string("fp16(") + text + ")";
}
std::string blobConst(const std::string &type, const std::string &shape, const std::string &name, uint64_t offset) {
  const std::string t = "tensor<" + type + ", " + shape + ">";
  return t + " " + name + " = const()[name = string(\"" + name + "\"), val = " + t +
         "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + std::to_string(offset) + ")))]";
}

// A projection's weights: an [n, k] surface input, or constants the program dequantizes into `<name>_w`; `dense`
// holds the dequantized values the CPU reference uses for the latter.
// AneFfn's per-token int8 activations (runtime/ops/AneFfn.cpp, the intermediate's quantization): `x` [channels, R]
// quantized by its column's peak to int8 and dequantized by 1/128 as `<x>_a`; the matmul's product takes the token
// scale `<x>_as` [1, R] after it.
template <class Line> void quantizeActivationsMil(Line &&line, const std::string &x, uint64_t channels, uint64_t R) {
  const std::string p = x + "_a";
  line(f16t(channels, R) + " " + p + "abs = abs(x = " + x + ")");
  line(f16t(1, R) + " " + p + "peak = reduce_max(x = " + p +
       "abs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
  line(f16t(1, R) + " " + p + "floor = maximum(x = " + p + "peak, y = " + fp16(0x1p-9) + ")");
  line(f16t(1, R) + " " + p + "inv = real_div(x = " + fp16(127.0) + ", y = " + p + "floor)");
  line(f16t(channels, R) + " " + p + "sc = mul(x = " + x + ", y = " + p + "inv)");
  line("tensor<int8, " + dims(channels, R) + "> " + p + "q = quantize(input = " + p +
       "sc, scale = fp16(1), output_dtype = string(\"int8\"))");
  line(f16t(channels, R) + " " + p + " = dequantize(input = " + p + "q, scale = " + fp16(1.0 / 128.0) + ")");
  line(f16t(1, R) + " " + p + "s = mul(x = " + p + "floor, y = " + fp16(128.0 / 127.0) + ")");
}

// The CPU twin of quantizeActivationsMil on x [channels][R], in place: each column rounded to its int8 grid.
inline void quantizeActivations(std::vector<float> &x, uint64_t channels, uint64_t R) {
  for (uint64_t r = 0; r < R; ++r) {
    float peak = 0;
    for (uint64_t c = 0; c < channels; ++c) peak = std::max(peak, std::fabs(x[c * R + r]));
    const float floor = std::max(peak, 0x1p-9f);
    for (uint64_t c = 0; c < channels; ++c)
      x[c * R + r] = std::clamp(std::nearbyint(x[c * R + r] * 127.0f / floor), -128.0f, 127.0f) * floor / 127.0f;
  }
}

// An activation's type: [1, 1, channels, rows], or channels-first [1, channels, 1, rows] (conv).
inline std::string actType(bool conv, uint64_t channels, uint64_t rows) {
  return conv ? "tensor<fp16, [1, " + std::to_string(channels) + ", 1, " + std::to_string(rows) + "]>"
              : f16t(channels, rows);
}
// A 1x1 conv of channels-first `x` by `weight` [out, in, 1, 1].
inline std::string conv1x1(const std::string &weight, const std::string &x) {
  return "conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(1), pad = tensor<int32, [4]>([0, 0, 0, 0]), "
         "pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = " + weight + ", x = " + x + ")";
}
// `name`_c: the [1, 1, n, k] weight `name`_w as a 1x1 conv's [n, k, 1, 1].
inline std::string convWeight(const std::string &name, uint64_t n, uint64_t k) {
  const std::string N = std::to_string(n), K = std::to_string(k);
  return "tensor<fp16, [" + N + ", " + K + ", 1, 1]> " + name + "_c = reshape(x = " + name +
         "_w, shape = tensor<int32, [4]>([" + N + ", " + K + ", 1, 1]))";
}

struct Matrix final {
  std::string name;
  uint32_t n, k;
  std::optional<ane::Surface> weights;
  std::vector<float> scales; // surf-int8's per-row scales
  uint64_t scaleOffset = 0;
  std::vector<_Float16> dense;
  std::vector<std::string> definition; // MIL lines of a constant mode
  uint64_t bytes = 0;                  // what the program reads of the weights: data, scales, LUTs
  float at(uint32_t row, uint32_t column) const {
    if (!weights) return float(dense[uint64_t{row} * k + column]);
    const auto *base = static_cast<const uint8_t *>(weights->buffer.contents()) + uint64_t{row} * weights->strideBytes;
    if (weights->element == Element::Int8)
      return float(reinterpret_cast<const int8_t *>(base)[column]) / 128.0f * scales[row];
    return float(reinterpret_cast<const _Float16 *>(base)[column]);
  }
};

// Real weights (P56): a matrix named here takes these n x k values instead of random ones (const-fp16 and
// const-int8 modes, row-scaled int8 from each row's largest magnitude).
inline std::map<std::string, std::vector<float>> realWeightValues;

inline Matrix makeMatrix(metal::MetalBackend &backend, std::string name, uint32_t n, uint32_t k, const Mode &mode,
                         uint64_t &seed,
                  Blob &blob) {
  Matrix m;
  m.name = std::move(name), m.n = n, m.k = k;
  if (const auto real = realWeightValues.find(m.name); real != realWeightValues.end()) {
    const std::vector<float> &values = real->second;
    if (values.size() != uint64_t{n} * k) throw std::invalid_argument("real weights of another shape: " + m.name);
    const std::string shape = dims(n, k), w = m.name + "_w";
    m.dense.resize(values.size());
    if (mode.kind == Mode::ConstFp16) {
      for (uint64_t i = 0; i < values.size(); ++i) m.dense[i] = _Float16(values[i]);
      m.definition.push_back(blobConst("fp16", shape, w, blob.add(m.dense)));
      m.bytes = 2 * values.size();
      return m;
    }
    if (mode.kind != Mode::ConstInt8) throw std::invalid_argument("real weights take const-fp16 or const-int8");
    std::vector<_Float16> halves(n);
    std::vector<int8_t> codes(values.size());
    for (uint32_t row = 0; row < n; ++row) {
      float peak = 0;
      for (uint32_t column = 0; column < k; ++column) peak = std::max(peak, std::fabs(values[uint64_t{row} * k + column]));
      halves[row] = _Float16(std::max(peak, 1e-8f) * 128.0f / 127.0f);
      const float step = float(halves[row]) / 128.0f;
      for (uint32_t column = 0; column < k; ++column) {
        const uint64_t i = uint64_t{row} * k + column;
        codes[i] = int8_t(std::clamp(int(std::lround(values[i] / step)), -127, 127));
        m.dense[i] = _Float16(float(codes[i]) * step);
      }
    }
    m.definition.push_back(blobConst("int8", shape, w + "q", blob.add(codes.data(), codes.size(), kInt8)));
    m.definition.push_back(f16t(n, k) + " " + w + " = dequantize(input = " + w + "q, scale = " + fp16(1.0 / 128.0) +
                           ")");
    m.definition.push_back(blobConst("fp16", dims(n, 1), m.name + "_s", blob.add(halves)));
    m.bytes = values.size() + 2ull * n;
    return m;
  }
  const float base = 1.7f / std::sqrt(float(k));
  const uint64_t count = uint64_t{n} * k;
  const std::string shape = dims(n, k), w = m.name + "_w";
  const auto scaleOf = [&](float peak) { return _Float16(base / peak * (0.75f + 0.25f * (uniform(seed) + 1.0f))); };
  switch (mode.kind) {
  case Mode::Surf:
    if (mode.bits == 8) {
      m.weights = ane::Surface::create(backend, n, k, Element::Int8);
      auto *bytes = static_cast<uint8_t *>(m.weights->buffer.contents());
      m.scales.resize(n);
      std::vector<_Float16> halves(n);
      for (uint32_t row = 0; row < n; ++row) {
        halves[row] = _Float16(base * (0.75f + 0.5f * (uniform(seed) * 0.5f + 0.5f)));
        m.scales[row] = float(halves[row]);
        auto *values = reinterpret_cast<int8_t *>(bytes + uint64_t{row} * m.weights->strideBytes);
        for (uint32_t column = 0; column < k; column += 8) {
          const uint64_t word = splitmix(seed);
          for (uint32_t byte = 0; byte < 8 && column + byte < k; ++byte)
            values[column + byte] = int8_t(std::max(int((word >> (8 * byte)) & 0xff) - 128, -127));
        }
      }
      m.scaleOffset = blob.add(halves);
      m.bytes = count + 2ull * n;
    } else {
      m.weights = ane::Surface::create(backend, n, k, Element::Float16);
      auto *bytes = static_cast<uint8_t *>(m.weights->buffer.contents());
      for (uint32_t row = 0; row < n; ++row) {
        auto *values = reinterpret_cast<_Float16 *>(bytes + uint64_t{row} * m.weights->strideBytes);
        for (uint32_t column = 0; column < k; ++column) values[column] = _Float16(uniform(seed) * base);
      }
      m.bytes = 2 * count;
    }
    break;
  case Mode::ConstFp16:
    m.dense.resize(count);
    for (_Float16 &value : m.dense) value = _Float16(uniform(seed) * base);
    m.definition.push_back(blobConst("fp16", shape, w, blob.add(m.dense)));
    m.bytes = 2 * count;
    break;
  case Mode::Shift: {
    // Signed codes span [-2^(b-1), 2^(b-1) - 1] (int8 from -127); an unsigned type stores code + 2^(b-1) and takes
    // that as its offset. int8 and uint8 take a scale per row, narrower types one per kBlock inputs.
    const uint32_t bits = mode.bits, block = bits == 8 ? k : kBlock, blocks = k / block;
    const int half = 1 << (bits - 1), low = bits == 8 ? -127 : -half, high = half - 1;
    std::vector<_Float16> scales(uint64_t{n} * blocks);
    for (_Float16 &scale : scales) scale = scaleOf(float(std::max(high, -low)));
    std::vector<uint8_t> codes(count);
    m.dense.resize(count);
    const uint32_t mask = (1u << bits) - 1;
    for (uint64_t i = 0; i < count; ++i) {
      const int code = low + int(splitmix(seed) % uint64_t(high - low + 1));
      codes[i] = uint8_t(uint32_t(mode.isSigned ? code : code + half) & mask);
      m.dense[i] = _Float16(float(code) * float(scales[(i / k) * blocks + (i % k) / block]));
    }
    const std::string type = std::string(mode.isSigned ? "int" : "uint") + std::to_string(bits);
    const uint32_t blobKind = blobType(bits, mode.isSigned);
    const uint64_t data =
        bits == 8 ? blob.add(codes.data(), codes.size(), blobKind) : blob.addPacked(codes, bits, blobKind);
    m.definition.push_back(blobConst(type, shape, w + "q", data));
    m.definition.push_back(blobConst("fp16", dims(n, blocks), w + "s", blob.add(scales)));
    std::string args = "data = " + w + "q, scale = " + w + "s";
    uint64_t offsetBytes = 0;
    if (!mode.isSigned) {
      const std::vector<uint8_t> offsets(uint64_t{n} * blocks, uint8_t(half));
      const uint64_t at =
          bits == 8 ? blob.add(offsets.data(), offsets.size(), blobKind) : blob.addPacked(offsets, bits, blobKind);
      m.definition.push_back(blobConst(type, dims(n, blocks), w + "o", at));
      args += ", offset = " + w + "o";
      offsetBytes = (offsets.size() * bits + 7) / 8;
    }
    m.definition.push_back(f16t(n, k) + " " + w + " = constexpr_blockwise_shift_scale(" + args + ")");
    m.bytes = (count * bits + 7) / 8 + 2ull * n * blocks + offsetBytes;
    break;
  }
  case Mode::Lut: {
    // Grouped: the most groups of at least kLutGroup output rows that divide n (n / kLutGroup when n is a multiple).
    const uint32_t bits = mode.bits, entries = 1u << bits;
    uint32_t groups = mode.grouped ? std::max(1u, n / kLutGroup) : 1;
    while (n % groups) --groups;
    const uint32_t groupRows = n / groups;
    std::vector<_Float16> lut(uint64_t{groups} * entries);
    for (_Float16 &value : lut) value = _Float16(uniform(seed) * base);
    std::vector<uint8_t> codes(count);
    m.dense.resize(count);
    for (uint64_t i = 0; i < count; ++i) {
      codes[i] = uint8_t(splitmix(seed) & (entries - 1));
      m.dense[i] = lut[(i / k) / groupRows * entries + codes[i]];
    }
    const std::string type = "uint" + std::to_string(bits);
    const uint32_t blobKind = blobType(bits, false);
    const uint64_t data =
        bits == 8 ? blob.add(codes.data(), codes.size(), blobKind) : blob.addPacked(codes, bits, blobKind);
    m.definition.push_back(blobConst(type, shape, w + "i", data));
    m.definition.push_back(blobConst(
        "fp16", "[1, 1, " + std::to_string(groups) + ", 1, " + std::to_string(entries) + ", 1]", w + "l",
        blob.add(lut)));
    m.definition.push_back(f16t(n, k) + " " + w + " = constexpr_lut_to_dense(indices = " + w + "i, lut = " + w +
                           "l)");
    m.bytes = (count * bits + 7) / 8 + 2ull * lut.size();
    break;
  }
  case Mode::Sparse: {
    // A uint1 mask over the weights and the fp16 values of its ones in row-major order; zeros drawn per weight
    // (random) or two of each four inputs (2:4 structured). The values are scaled up by 1/sqrt(kept) so that the
    // outputs keep their magnitude.
    const double kept = 1.0 - mode.zeroPercent / 100.0;
    const float scale = base / float(std::sqrt(kept));
    std::vector<uint8_t> mask(count);
    std::vector<_Float16> values;
    values.reserve(uint64_t(double(count) * kept) + 64);
    m.dense.assign(count, _Float16(0));
    for (uint64_t i = 0; i < count; i += 4) {
      uint8_t pattern = 0;
      if (mode.grouped) {
        const uint32_t a = uint32_t(splitmix(seed) % 4), b = (a + 1 + uint32_t(splitmix(seed) % 3)) % 4;
        pattern = uint8_t((1u << a) | (1u << b));
      } else {
        for (uint32_t j = 0; j < 4; ++j)
          if (double(splitmix(seed) >> 11) / double(1ull << 53) < kept) pattern |= uint8_t(1u << j);
      }
      for (uint32_t j = 0; j < 4 && i + j < count; ++j)
        if ((pattern >> j) & 1) {
          mask[i + j] = 1;
          values.push_back(_Float16(uniform(seed) * scale));
          m.dense[i + j] = values.back();
        }
    }
    if (values.empty()) values.push_back(_Float16(0)); // never at these shares; MIL takes no empty tensor
    m.definition.push_back(blobConst("uint1", shape, w + "m", blob.addPacked(mask, 1, kUInt1)));
    m.definition.push_back(blobConst("fp16", "[" + std::to_string(values.size()) + "]", w + "v", blob.add(values)));
    m.definition.push_back(f16t(n, k) + " " + w + " = constexpr_sparse_to_dense(nonzero_data = " + w + "v, mask = " +
                           w + "m)");
    m.bytes = (count + 7) / 8 + 2ull * values.size();
    break;
  }
  case Mode::LowRank:
  case Mode::Lookup:
    throw std::logic_error(mode.name() + ": built by the drafter benchmark");
  case Mode::ConstInt8: {
    std::vector<_Float16> halves(n);
    std::vector<int8_t> codes(count);
    m.dense.resize(count);
    for (uint32_t row = 0; row < n; ++row) {
      halves[row] = _Float16(base * (0.75f + 0.5f * (uniform(seed) * 0.5f + 0.5f)));
      for (uint32_t column = 0; column < k; ++column) {
        const uint64_t i = uint64_t{row} * k + column;
        codes[i] = int8_t(std::max(int(splitmix(seed) & 0xff) - 128, -127));
        m.dense[i] = _Float16(float(codes[i]) / 128.0f * float(halves[row]));
      }
    }
    m.definition.push_back(blobConst("int8", shape, w + "q", blob.add(codes.data(), codes.size(), kInt8)));
    m.definition.push_back(f16t(n, k) + " " + w + " = dequantize(input = " + w + "q, scale = " + fp16(1.0 / 128.0) +
                           ")");
    m.definition.push_back(blobConst("fp16", dims(n, 1), m.name + "_s", blob.add(halves)));
    m.bytes = count + 2ull * n;
    break;
  }
  }
  return m;
}

inline uint64_t ownFootprint() {
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
  return info.phys_footprint;
}
inline uint64_t wiredBytes() {
  vm_statistics64_data_t stats{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count) !=
      KERN_SUCCESS)
    return 0;
  return uint64_t{stats.wire_count} * vm_page_size;
}
// aned's resident set, from ps (the service runs as root).
inline uint64_t anedResident() {
  FILE *pipe = popen("ps -axo rss=,comm= | awk '$2 == \"/usr/libexec/aned\" {print $1}'", "r");
  if (!pipe) return 0;
  unsigned long long kib = 0;
  if (std::fscanf(pipe, "%llu", &kib) != 1) kib = 0;
  pclose(pipe);
  return kib * 1024;
}
inline std::string mib(uint64_t bytes) { return fmt(double(bytes) / (1 << 20), 1); }
inline std::string mibDelta(uint64_t after, uint64_t before) {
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

  // One evaluation that starts once `event` reaches `wait` and raises it to `signal` (a GPU command's hand-off).
  void enqueue(const metal::SharedEvent &event, uint64_t wait, uint64_t signal, std::function<void(bool)> report) {
    program_.enqueue(binding_, event, wait, signal, std::move(report));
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

  // One command reading `bytes` (rounded up to 16 KiB, at most kStreamBytes) from the next offset of the buffer,
  // committed and returned; wait on it with waitUntilCompleted. Not while start()'s stream runs.
  id<MTLCommandBuffer> read(uint64_t bytes) {
    bytes = std::min<uint64_t>((bytes + 16383) / 16384 * 16384, kStreamBytes);
    if (offset_ + bytes > kStreamBytes) offset_ = 0;
    id<MTLCommandBuffer> buffer = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
    [encoder setComputePipelineState:pipeline_];
    [encoder setBuffer:data_ offset:offset_ atIndex:0];
    [encoder setBuffer:out_ offset:0 atIndex:1];
    const uint32_t n = uint32_t(bytes / 16);
    [encoder setBytes:&n length:sizeof n atIndex:2];
    [encoder dispatchThreads:MTLSizeMake(kThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder endEncoding];
    [buffer commit];
    offset_ += bytes;
    return buffer;
  }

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
  uint64_t offset_ = 0;
};

inline void sleepSeconds(double seconds) { std::this_thread::sleep_for(std::chrono::duration<double>(seconds)); }

} // namespace
