// How large a fixed dense module the Neural Engine runs beside a GPU that streams weights, as a decode cycle's does:
//   ane-module-benchmark METALLIB [--rows N] [--repeat N]
//
// A module is one fp16 matmul of baked weights, [outputs][3072] by [3072][rows]; its size in MB is what counts, not its
// shape. For each size: its time alone and beside the GPU's load, and the load's time alone and beside the module run
// without a pause. The load reads 512 MB and sums it. The control: each module's product against the CPU's.
// Weight-free; run it only while nothing else serves or measures on the GPU or the Neural Engine.
#include "ane/Program.hpp"
#include "metal/MetalBackend.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace splash;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kInputs = 3072;
constexpr uint64_t kLoadBytes = 512ULL << 20;

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

double millisecondsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

class Load final {
public:
  Load() : device_(MTLCreateSystemDefaultDevice()), queue_([device_ newCommandQueue]) {
    NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
                        "kernel void load(device const uint4 *x [[buffer(0)]], device uint4 *y [[buffer(1)]],\n"
                        "                 uint g [[thread_position_in_grid]]) {\n"
                        "  uint4 s = 0;\n  for (uint i = 0; i < 256; ++i) s += x[g * 256 + i];\n  y[g & 1023] = s;\n}\n";
    NSError *error = nil;
    id<MTLLibrary> library = [device_ newLibraryWithSource:source options:nil error:&error];
    if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
    pipeline_ = [device_ newComputePipelineStateWithFunction:[library newFunctionWithName:@"load"] error:&error];
    if (!pipeline_) throw std::runtime_error(error.localizedDescription.UTF8String);
    from_ = [device_ newBufferWithLength:kLoadBytes options:MTLResourceStorageModeShared];
    to_ = [device_ newBufferWithLength:1024 * 16 options:MTLResourceStorageModeShared];
    std::memset(from_.contents, 1, kLoadBytes);
  }
  // GPU milliseconds of one pass.
  double pass() const {
    @autoreleasepool {
      id<MTLCommandBuffer> command = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
      [encoder setComputePipelineState:pipeline_];
      [encoder setBuffer:from_ offset:0 atIndex:0];
      [encoder setBuffer:to_ offset:0 atIndex:1];
      [encoder dispatchThreads:MTLSizeMake(kLoadBytes / (256 * 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [encoder endEncoding];
      [command commit];
      [command waitUntilCompleted];
      if (command.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("the load failed");
      return (command.GPUEndTime - command.GPUStartTime) * 1e3;
    }
  }

private:
  id<MTLDevice> device_;
  id<MTLCommandQueue> queue_;
  id<MTLComputePipelineState> pipeline_;
  id<MTLBuffer> from_, to_;
};

std::string tensor(uint32_t height, uint32_t width) {
  return "tensor<fp16, [1, 1, " + std::to_string(height) + ", " + std::to_string(width) + "]>";
}

class Module final {
public:
  Module(metal::MetalBackend &backend, uint32_t outputs, uint32_t rows)
      : outputs_(outputs), rows_(rows),
        x_(ane::Surface::create(backend, kInputs, rows, ane::Surface::Element::Float16)),
        y_(ane::Surface::create(backend, outputs, rows, ane::Surface::Element::Float16)), event_(backend.newSharedEvent()) {
    std::mt19937 rng(outputs);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    weights_.resize(uint64_t{outputs} * kInputs);
    for (_Float16 &w : weights_) w = _Float16(uniform(rng) / 64);
    for (uint32_t k = 0; k < kInputs; ++k)
      for (uint32_t r = 0; r < rows; ++r) at(x_, k)[r] = _Float16(uniform(rng));
    const std::string mil =
        "program(1.3)\n{\n    func module<ios18>(" + x_.bufferType(kInputs, rows) + " x) {\n        " +
        tensor(outputs, kInputs) + " w = const()[name = string(\"w\"), val = " + tensor(outputs, kInputs) +
        "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" + std::to_string(ane::kConstantOffset) +
        ")))];\n        " + tensor(kInputs, rows) + " x_t = tensor_buffer_to_tensor<ios17>(input = x);\n        " +
        tensor(outputs, rows) + " p = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w, y = x_t);\n        " +
        y_.bufferType(outputs, rows) +
        " y = tensor_to_tensor_buffer<ios17>(input = p, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = "
        "tensor<int64, [4]>(" + y_.strides(outputs) + "));\n    } -> (y);\n}\n";
    program_ = std::make_unique<ane::Program>(mil, ane::constantBlob(weights_),
                                              ane::Program::Limits{std::chrono::seconds(120), [] { return false; }});
    const std::vector<ane::Surface> inputs{x_};
    binding_ = std::make_unique<ane::Program::Binding>(program_->bind(program_->procedure("module"), inputs, y_));
  }
  // Milliseconds from the signal to the report.
  double pass() {
    const dispatch_semaphore_t done = dispatch_semaphore_create(0);
    const auto ran = std::make_shared<std::atomic<bool>>(false);
    program_->enqueue(*binding_, event_, value_ + 1, value_ + 2, [done, ran](bool succeeded) {
      ran->store(succeeded);
      dispatch_semaphore_signal(done);
    });
    const auto start = Clock::now();
    event_.signal(value_ + 1);
    value_ += 2;
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) || !*ran)
      throw std::runtime_error("the Neural Engine failed or did not answer in 10 s");
    return millisecondsSince(start);
  }
  // Relative RMS from the CPU's product, over 64 outputs; `shift` compares other outputs, which must not agree.
  double error(uint32_t shift) const {
    double off = 0, size = 0;
    for (uint32_t i = 0; i < 64; ++i) {
      const uint32_t o = uint32_t(uint64_t{i} * outputs_ / 64);
      for (uint32_t r = 0; r < rows_; ++r) {
        double sum = 0;
        for (uint32_t k = 0; k < kInputs; ++k) sum += double(weights_[uint64_t{o} * kInputs + k]) * double(at(x_, k)[r]);
        const double got = double(at(y_, (o + shift) % outputs_)[r]);
        off += (got - sum) * (got - sum);
        size += sum * sum;
      }
    }
    return std::sqrt(off / size);
  }

private:
  static _Float16 *at(const ane::Surface &surface, uint32_t row) {
    return reinterpret_cast<_Float16 *>(static_cast<uint8_t *>(surface.buffer.contents()) + uint64_t{row} * surface.strideBytes);
  }
  uint32_t outputs_, rows_;
  ane::Surface x_, y_;
  std::vector<_Float16> weights_;
  std::unique_ptr<ane::Program> program_;
  std::unique_ptr<ane::Program::Binding> binding_;
  metal::SharedEvent event_;
  uint64_t value_ = 0;
};

// The median of `repeat` passes of `measured` while `other` runs without a pause.
template <class Measured, class Other> double beside(uint32_t repeat, Measured &&measured, Other &&other) {
  std::atomic<bool> stop = false;
  std::atomic<uint32_t> others = 0;
  std::exception_ptr failure;
  std::thread thread([&] {
    try {
      while (!stop) {
        other();
        ++others;
      }
    } catch (...) {
      failure = std::current_exception();
      others = 3;
    }
  });
  while (others < 3) std::this_thread::yield();
  std::vector<double> times;
  std::exception_ptr mine;
  try {
    for (uint32_t i = 0; i < repeat; ++i) times.push_back(measured());
  } catch (...) {
    mine = std::current_exception();
  }
  stop = true;
  thread.join();
  if (mine) std::rethrow_exception(mine);
  if (failure) std::rethrow_exception(failure);
  return median(times);
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2 || argc % 2) throw std::invalid_argument("usage: ane-module-benchmark METALLIB [--rows N] [--repeat N]");
    uint32_t rows = 8, repeat = 60;
    for (int i = 2; i < argc; i += 2) {
      const std::string option = argv[i];
      const int value = std::atoi(argv[i + 1]);
      if (value < 1 || (option != "--rows" && option != "--repeat")) throw std::invalid_argument("bad option " + option);
      (option == "--rows" ? rows : repeat) = uint32_t(value);
    }
    @autoreleasepool {
      metal::MetalBackend backend(argv[1]);
      const Load load;
      const auto alone = [repeat](auto &&pass) {
        std::vector<double> times;
        for (uint32_t i = 0; i < repeat; ++i) times.push_back(pass());
        return median(times);
      };
      const auto gpu = [&load] { return load.pass(); };
      for (const uint32_t outputs : {896U, 4352U, 8704U, 16384U}) {
        Module module(backend, outputs, rows);
        const auto engine = [&module] { return module.pass(); };
        for (uint32_t i = 0; i < 10; ++i) (void)module.pass(), (void)load.pass();
        const double off = module.error(0), control = module.error(1);
        if (!(off <= 0.02) || !(control > 0.5)) throw std::runtime_error("control_failed: off=" + std::to_string(off));
        // The load alone before and after shows the noise.
        const double first = alone(gpu), ane = alone(engine);
        const double aneBeside = beside(repeat, engine, gpu), gpuBeside = beside(repeat, gpu, engine), last = alone(gpu);
        const double megabytes = double(outputs) * kInputs * 2 / 1e6;
        std::printf("event=result tool=ane-module-benchmark tool_rev=1 verdict=ok mb=%.1f rows=%u ane_ms=%.2f ane_gb_s=%.1f ane_beside_ms=%.2f "
                    "gpu_ms=%.2f gpu_again_ms=%.2f gpu_beside_ms=%.2f gpu_slower_pct=%.1f rel_rms=%.4f control=%.2f\n",
                    megabytes, rows, ane, megabytes / ane, aneBeside, first, last, gpuBeside,
                    100 * (gpuBeside / ((first + last) / 2) - 1), off, control);
        std::fflush(stdout);
      }
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "event=result tool=ane-module-benchmark tool_rev=1 verdict=failed reason=\"%s\"\n", error.what());
    return 1;
  }
}
