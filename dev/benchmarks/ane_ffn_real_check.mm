// P56 RW4-C: Splash's own whole ANE dense FFN split (ops::AneFfn, Shares::whole, as --ane-dense-ffn runs it live,
// w8a8 and fp16) on the live checkpoint's real dense FFN weights, layer by layer: does any value pass fp16 on the
// Neural Engine?
//
//   ane-ffn-real-check METALLIB LAYERS [ROWS]     LAYERS e.g. 0,3-6,20-28 (the first is the control), ROWS 2048
//
// Per layer and precision, two checks of a split built over the layer (twice, as verify() reads two layers):
//   verify  AneFfn::verify on its own inputs (uniform +-2): the startup check the engine runs, here per layer; a
//           value that is not finite or an error past its bound throws ane::Refused (its NaN check);
//   real    one command of ROWS rows of N(0, 1) times the layer's pre-FFN norm multipliers (RW4's inputs) through
//           begin/add/join/commit/finish, against Gemma4Ffn::addDense on the GPU on the same rows: finish()'s
//           usable flag (the join's status word: a partial value or scale that is not finite), non-finite outputs,
//           relative RMS against the GPU, and the GPU output's largest |value|.
// Control: the first layer (0 by default, finite in RW4 at 0.27 %) must pass both in both precisions, else the run
// is INVALID. Weights are read from the files (read-only); no engine, no model load. GPU and ANE run: paused windows
// only (W2-D24). Log: logfmt to stdout and ~/.omlx/logs/ec_ane_drafter_bench.log.

#include "../tests/engine/GgufFormatReference.hpp"
#include "../tests/engine/MoeFixture.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Gemma4Ffn.hpp"
#include "ops/Linear.hpp"

#include <mach/mach.h>
#include <sys/mount.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace splash;

namespace {

constexpr int kToolRev = 1;
constexpr uint32_t kHidden = 2816, kFfn = 2112;

std::string tag;

std::string fmt(double value, int digits) {
  char text[64];
  std::snprintf(text, sizeof text, "%.*f", digits, value);
  return text;
}

void emit(const std::string &line) {
  std::printf("%s\n", line.c_str());
  std::fflush(stdout);
  const char *home = std::getenv("HOME");
  std::ofstream(std::string(home ? home : ".") + "/.omlx/logs/ec_ane_drafter_bench.log", std::ios::app) << line << "\n";
}

double memoryFreePercent() {
  vm_statistics64_data_t stats{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
  const double pages = double(stats.free_count + stats.inactive_count + stats.purgeable_count);
  const double total = double(stats.free_count + stats.active_count + stats.inactive_count + stats.wire_count +
                              stats.compressor_page_count + stats.speculative_count);
  return 100.0 * pages / total;
}

double diskFreeGib() {
  struct statfs fs{};
  statfs("/", &fs);
  return double(fs.f_bavail) * fs.f_bsize / 1073741824.0;
}

std::string resources() {
  return "memory_free_pct=" + fmt(memoryFreePercent(), 0) + " disk_free_gib=" + fmt(diskFreeGib(), 1);
}

bool resourcesOk() { return memoryFreePercent() >= 12.0 && diskFreeGib() >= 8.0; }

uint16_t toBf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
float fromBf16(uint16_t bits) {
  const uint32_t wide = uint32_t(bits) << 16;
  float value;
  std::memcpy(&value, &wide, 4);
  return value;
}

struct RealLayer {
  std::vector<ops::Projection> projections; // gate, up, down
  std::vector<float> norm;
  std::string formats;
};

RealLayer readLayer(metal::MetalBackend &backend, model::SafetensorsCheckpoint &checkpoint, uint32_t layer) {
  const auto bytesOf = [&](const std::string &name) {
    const model::SourceTensor &t = checkpoint.require(name);
    std::vector<uint8_t> bytes(t.bytes);
    t.read(0, bytes);
    return bytes;
  };
  const std::string prefix = "language_model.model.layers." + std::to_string(layer) + ".";
  RealLayer real;
  const std::array<std::tuple<const char *, uint32_t, uint32_t>, 3> shapes{
      {{"gate", kFfn, kHidden}, {"up", kFfn, kHidden}, {"down", kHidden, kFfn}}};
  for (const auto &[name, n, k] : shapes) {
    const std::string p = prefix + "mlp." + name + "_proj.";
    const std::vector<uint8_t> w = bytesOf(p + "weight"), s = bytesOf(p + "scales"), z = bytesOf(p + "biases");
    const uint32_t bits = uint32_t(w.size() * 8 / (uint64_t{n} * k));
    const std::string format = "af" + std::to_string(bits) + "g64";
    const gguf_reference::Fmt f = gguf_reference::fmtNamed(format);
    if (f == gguf_reference::FMT_COUNT) throw std::runtime_error("unexpected format of " + p + "weight: " + format);
    const std::vector<uint8_t> native = gguf_reference::mlxNative(f, n, k, w, s, z);
    ops::BlockWeights weights;
    weights.segments.push_back(
        moe_fixture::planeSegment(backend, f, gguf_reference::repack(f, native, n, k, nullptr), n, k));
    real.projections.emplace_back(n, k, std::move(weights));
    real.formats += (real.formats.empty() ? "" : ",") + format;
  }
  const std::vector<uint8_t> normBytes = bytesOf(prefix + "pre_feedforward_layernorm.weight");
  real.norm.resize(kHidden);
  for (uint32_t c = 0; c < kHidden; ++c) real.norm[c] = fromBf16(uint16_t(normBytes[2 * c] | normBytes[2 * c + 1] << 8));
  // Gemma's norms may be stored as the multipliers or 1 below them: the median tells (as realffn).
  std::vector<float> sorted = real.norm;
  std::ranges::nth_element(sorted, sorted.begin() + kHidden / 2);
  if (sorted[kHidden / 2] < 0.5f)
    for (float &v : real.norm) v += 1.0f;
  return real;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 3 || argc > 4) {
      std::fprintf(stderr, "usage: ane-ffn-real-check <metallib> <layers, e.g. 0,3-6,20-28> [rows]\n");
      return 2;
    }
    std::vector<uint32_t> layers;
    {
      std::stringstream list(argv[2]);
      for (std::string item; std::getline(list, item, ',');) {
        const auto dash = item.find('-');
        const uint32_t first = uint32_t(std::stoul(item.substr(0, dash))),
                       last = dash == std::string::npos ? first : uint32_t(std::stoul(item.substr(dash + 1)));
        for (uint32_t l = first; l <= last; ++l) layers.push_back(l);
      }
    }
    const uint32_t rows = argc == 4 ? uint32_t(std::stoul(argv[3])) : ops::AneFfn::kMaximumRows;
    const char *target = std::getenv("SPLIT_REAL_TARGET");
    const std::filesystem::path dir =
        target && *target ? target
                          : "/var/www/splash-gemma4-next7-snap/install/models/.resolved/"
                            "eddc38e398f4dea052361b45ef54c024cce043bc1cd97b3a8b6cf3cbc131e857/target";
    const char *queues = std::getenv("SPLIT_QUEUES");
    tag = "tool=ane-ffn-real-check tool_rev=" + std::to_string(kToolRev) + " run=" +
          std::to_string(std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count()) +
          "_" + std::to_string(::getpid());
    emit("event=start " + tag + " layers=" + argv[2] + " rows=" + std::to_string(rows) + " control_layer=" +
         std::to_string(layers.front()) + " queues=" + (queues && *queues ? queues : "running") +
         " min_memory_free_pct=12 min_disk_free_gib=8 " + resources());
    metal::MetalBackend backend(argv[1]);
    const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Prefill);
    model::SafetensorsCheckpoint checkpoint(dir);

    // The chunk's buffers (ane_ffn_test.mm's Chunk) and the GPU's dense FFN buffers of `rows` rows.
    const auto shared = [&](uint64_t bytes, const char *label) {
      return backend.allocateBuffer(std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared, label);
    };
    ops::LinearScratchSize size = linear.scratchSize({kFfn, kHidden}, ops::AneFfn::kMaximumRows);
    size.include(linear.scratchSize({kHidden, kFfn}, ops::AneFfn::kMaximumRows));
    const ops::PrefillFfnBuffers ffn{shared(uint64_t{rows} * kHidden * 2, "normalized"),
                                     shared(uint64_t{rows} * kFfn * 2, "gate scratch"),
                                     shared(uint64_t{rows} * kFfn * 2, "intermediate"),
                                     {.input = shared(size.input, "scratch input"), .sums = shared(size.sums, "sums")}};
    const std::array<metal::MetalBuffer, 2> hidden{shared(uint64_t{rows} * kHidden * 2, "hidden 0"),
                                                   shared(uint64_t{rows} * kHidden * 2, "hidden 1")};

    uint32_t invalid = 0, overflowing = 0;
    bool controlOk = true;
    for (const uint32_t layer : layers) {
      const std::string base = "layer=" + std::to_string(layer);
      if (!resourcesOk()) {
        emit("event=guard " + tag + " " + base + " " + resources() + " verdict=INVALID(resources)");
        return 3;
      }
      RealLayer real = readLayer(backend, checkpoint, layer);
      const std::vector<ops::SwiGluProjections> pair(
          2, ops::SwiGluProjections{&real.projections[0], &real.projections[1], &real.projections[2]});
      const ops::Gemma4DenseProjections dense{&real.projections[0], &real.projections[1], &real.projections[2]};
      // The GPU's dense FFN of the real rows: the reference.
      std::mt19937 rng(0x5eedu + layer);
      std::normal_distribution<float> normal;
      std::vector<uint16_t> input(uint64_t{rows} * kHidden);
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < kHidden; ++c) input[uint64_t{r} * kHidden + c] = toBf16(normal(rng) * real.norm[c]);
      const uint32_t storage = ops::Gemma4Ffn::denseStorageRows(linear, dense, rows);
      const ops::Gemma4DenseBuffers gpuBuffers{.input = ffn.normalized,
                                               .gate = shared(uint64_t{storage} * kFfn * 2 * 2, "gpu gate"),
                                               .up = shared(uint64_t{storage} * kFfn * 2, "gpu up"),
                                               .intermediate = shared(uint64_t{storage} * kFfn * 2, "gpu inter"),
                                               .output = shared(uint64_t{rows} * kHidden * 2, "gpu output"),
                                               .scratch = ffn.scratch};
      const auto loadInput = [&] { std::memcpy(ffn.normalized.contents(), input.data(), input.size() * 2); };
      loadInput();
      {
        metal::CommandGraph graph;
        ops::Gemma4Ffn::addDense(graph, linear, dense, gpuBuffers, rows);
        static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
      }
      std::vector<float> gpu(uint64_t{rows} * kHidden);
      double gpuPeak = 0;
      uint64_t gpuNonFinite = 0;
      for (size_t i = 0; i < gpu.size(); ++i) {
        gpu[i] = fromBf16(static_cast<const uint16_t *>(gpuBuffers.output.contents())[i]);
        if (!std::isfinite(gpu[i])) ++gpuNonFinite;
        else gpuPeak = std::max(gpuPeak, double(std::fabs(gpu[i])));
      }
      emit("event=gpu_reference " + tag + " " + base + " formats=" + real.formats + " rows=" + std::to_string(rows) +
           " gpu_output_abs_max=" + fmt(gpuPeak, 1) + " gpu_non_finite=" + std::to_string(gpuNonFinite) +
           " verdict=" + (gpuNonFinite ? "INVALID(gpu)" : "ok"));
      if (gpuNonFinite) {
        ++invalid;
        continue;
      }
      if (const char *reason = ops::AneFfn::unsupported(pair, true)) {
        emit("event=unsupported " + tag + " " + base + " reason=\"" + reason + "\" verdict=INVALID");
        ++invalid;
        continue;
      }
      for (const bool fp16 : {false, true}) {
        const std::string head = base + " precision=" + (fp16 ? "fp16" : "w8a8") + " rows=" + std::to_string(rows);
        const ops::AneFfn::Shares shares{ops::AneFfn::wholeUnits(pair), 0, true, fp16};
        const auto build = [&] {
          const auto start = std::chrono::steady_clock::now();
          auto split = std::make_unique<ops::AneFfn>(backend, linear, pair, shares, ops::AneFfn::Rows{rows, 0},
                                                     nullptr);
          return std::pair{std::move(split), std::chrono::duration<double, std::milli>(
                                                 std::chrono::steady_clock::now() - start)
                                                 .count()};
        };
        // verify: Splash's own startup check, on its own inputs.
        std::string verifyResult;
        double compileMs = 0;
        try {
          auto [split, ms] = build();
          compileMs = ms;
          const double error = split->verify(pair, ffn, hidden);
          verifyResult = "verify=pass verify_error=" + fmt(error, 5);
        } catch (const ane::Refused &refused) {
          std::string what = refused.what();
          std::replace(what.begin(), what.end(), '"', '\'');
          verifyResult = "verify=refused verify_reason=\"" + what.substr(0, 300) + "\"";
        }
        // real: one command of the real rows, through the split as the target's prefill encodes it.
        std::string realResult;
        bool realOk = false;
        try {
          auto [split, ms] = build();
          loadInput();
          std::memset(hidden[1].contents(), 0xff, hidden[1].sizeBytes()); // bf16 NaN: rows left unwritten show
          if (!split->begin(ops::AneFfn::Steps::One)) throw ane::Refused("split stopped before the command");
          metal::CommandGraph graph;
          split->add(graph, 0, ffn, hidden[0], hidden[1], rows);
          split->join(graph);
          const metal::CommandTiming timing = split->commit(graph, {}).wait();
          const bool usable = split->finish(timing);
          double err = 0, ref = 0;
          uint64_t nonFinite = 0;
          for (size_t i = 0; i < gpu.size(); ++i) {
            const float a = fromBf16(static_cast<const uint16_t *>(hidden[1].contents())[i]);
            if (!std::isfinite(a)) {
              ++nonFinite;
              continue;
            }
            err += double(a - gpu[i]) * (a - gpu[i]), ref += double(gpu[i]) * gpu[i];
          }
          realOk = usable && !nonFinite;
          realResult = std::string("real_usable=") + (usable ? "1" : "0") + " real_non_finite=" +
                       std::to_string(nonFinite) + " real_rel_rms_vs_gpu=" + fmt(std::sqrt(err / std::max(ref, 1e-30)), 5) +
                       (split->retired() ? " real_stop_reason=\"" + split->reason().substr(0, 200) + "\"" : "");
        } catch (const ane::Refused &refused) {
          std::string what = refused.what();
          std::replace(what.begin(), what.end(), '"', '\'');
          realResult = "real_usable=0 real_reason=\"" + what.substr(0, 300) + "\"";
        }
        const bool verifyOk = verifyResult.rfind("verify=pass", 0) == 0;
        if (layer == layers.front() && !(verifyOk && realOk)) controlOk = false;
        if (!realOk) ++overflowing;
        emit("event=aneffn_layer " + tag + " " + head + " compile_load_ms=" + fmt(compileMs, 0) + " " + verifyResult +
             " " + realResult + " gpu_output_abs_max=" + fmt(gpuPeak, 1) + " " + resources() +
             " control=" + (layer == layers.front() ? "1" : "0") + " verdict=ok");
      }
    }
    emit("event=done " + tag + " control=" + (controlOk ? "pass" : "fail") + " real_failing_cases=" +
         std::to_string(overflowing) + " invalid=" + std::to_string(invalid) +
         " verdict=" + (controlOk && !invalid ? "ok" : "INVALID"));
    return controlOk && !invalid ? 0 : 1;
  }
}
