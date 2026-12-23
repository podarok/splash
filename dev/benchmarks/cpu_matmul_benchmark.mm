// What the CPU's performance cores add to a prompt chunk's projections: rows
// [R x K] by weights [N x K] in FP16 (BNNSMatMul) and FP32 (cblas_sgemm), the
// rows cut among 1 to all of the performance cores (hw.perflevel0.logicalcpu),
// each worker a contiguous share. Random values, no model. Every
// configuration's output is checked against the FP32 product on one thread.
//
// usage: cpu-matmul-benchmark [rows N K]... [rounds=R] [seconds=S [workers=W]]
//   seconds=S repeats the first shape's FP16 product on W workers (1) for S
//   seconds and prints its rate each second, to be run beside other work on
//   the GPU or the ANE.
//
// Prints one line a configuration: the median time and the rate in 1e12
// multiply-adds a second.

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Shape final {
  size_t rows, outputs, inputs;
};

uint32_t performanceCores() {
  uint32_t cores = 0;
  size_t size = sizeof(cores);
  if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &size, nullptr, 0) != 0 || !cores)
    throw std::runtime_error("this Mac names no performance cores");
  return cores;
}

BNNSNDArrayDescriptor matrix(void *data, size_t rows, size_t columns) {
  BNNSNDArrayDescriptor d{};
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.size[0] = columns;
  d.size[1] = rows;
  d.data = data;
  d.data_type = BNNSDataTypeFloat16;
  d.data_scale = 1.0F;
  return d;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
bool multiplyHalf(_Float16 *x, _Float16 *w, _Float16 *y, Shape s) {
  const BNNSNDArrayDescriptor a = matrix(x, s.rows, s.inputs), b = matrix(w, s.outputs, s.inputs),
                              c = matrix(y, s.rows, s.outputs);
  BNNSFilterParameters parameters{};
  parameters.n_threads = 1;
  const ssize_t bytes = BNNSMatMulWorkspaceSize(false, true, 1.0F, &a, &b, &c, &parameters);
  if (bytes < 0) return false;
  std::vector<uint8_t> workspace(static_cast<size_t>(bytes));
  return BNNSMatMul(false, true, 1.0F, &a, &b, &c, bytes ? workspace.data() : nullptr, &parameters) == 0;
}
#pragma clang diagnostic pop

void multiplyFloat(const float *x, const float *w, float *y, Shape s) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(s.rows), int(s.outputs), int(s.inputs), 1.0F, x,
              int(s.inputs), w, int(s.inputs), 0.0F, y, int(s.outputs));
}

// Runs `work` on shares of the rows, a worker each, at the QoS the scheduler gives the performance cores first.
template <class Work> void shared(size_t rows, uint32_t workers, Work &&work) {
  dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t at) {
    const size_t begin = rows * at / workers, end = rows * (at + 1) / workers;
    if (end > begin) work(begin, end - begin);
  });
}

template <class Run> double medianSeconds(uint32_t rounds, Run &&run) {
  std::vector<double> times;
  for (uint32_t round = 0; round <= rounds; ++round) {
    const auto start = std::chrono::steady_clock::now();
    run();
    if (round) times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  std::ranges::sort(times);
  return times[times.size() / 2];
}

// The largest difference from `expected` over its largest value.
template <class T> double error(const std::vector<T> &got, const std::vector<float> &expected) {
  double worst = 0.0, most = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    worst = std::max(worst, std::fabs(double(got[i]) - expected[i]));
    most = std::max(most, std::fabs(double(expected[i])));
  }
  return worst / most;
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::vector<Shape> shapes;
    std::vector<size_t> numbers;
    uint32_t rounds = 7, beside = 1;
    double seconds = 0.0;
    for (int at = 1; at < argc; ++at) {
      const std::string word = argv[at];
      if (word.starts_with("rounds=")) rounds = uint32_t(std::stoul(word.substr(7)));
      else if (word.starts_with("seconds=")) seconds = std::stod(word.substr(8));
      else if (word.starts_with("workers=")) beside = uint32_t(std::stoul(word.substr(8)));
      else numbers.push_back(std::stoul(word));
    }
    if (numbers.size() % 3 || !rounds) throw std::invalid_argument("usage: cpu-matmul-benchmark [rows N K]... [rounds=R] [seconds=S]");
    for (size_t at = 0; at < numbers.size(); at += 3) shapes.push_back({numbers[at], numbers[at + 1], numbers[at + 2]});
    if (shapes.empty()) shapes = {{2048, 2112, 2816}, {2048, 2816, 2112}, {2048, 4096, 2816}, {512, 2112, 2816}};
    // BNNS and the BLAS each keep to the calling thread: the workers are this program's.
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    const uint32_t cores = performanceCores();
    std::printf("%u performance cores\n", cores);
    bool right = true;
    for (const Shape &s : shapes) {
      std::mt19937 random(1);
      std::normal_distribution<float> normal(0.0F, 1.0F);
      std::vector<_Float16> x(s.rows * s.inputs), w(s.outputs * s.inputs), y(s.rows * s.outputs);
      for (_Float16 &v : x) v = _Float16(normal(random));
      for (_Float16 &v : w) v = _Float16(normal(random) * 0.02F);
      const std::vector<float> xf(x.begin(), x.end()), wf(w.begin(), w.end());
      std::vector<float> expected(y.size()), yf(y.size());
      multiplyFloat(xf.data(), wf.data(), expected.data(), s);
      const double products = double(s.rows) * double(s.outputs) * double(s.inputs) / 1e12;
      for (uint32_t workers = 1; workers <= cores; ++workers) {
        std::atomic<bool> ran = true;
        std::atomic<bool> *const flag = &ran;
        _Float16 *const xs = x.data(), *const ws = w.data(), *const ys = y.data();
        const auto half = [&] {
          shared(s.rows, workers, [=](size_t begin, size_t rows) {
            if (!multiplyHalf(xs + begin * s.inputs, ws, ys + begin * s.outputs, {rows, s.outputs, s.inputs})) *flag = false;
          });
        };
        std::ranges::fill(y, _Float16(0));
        const double halfSeconds = medianSeconds(rounds, half);
        const double halfError = error(y, expected);
        const float *const xfs = xf.data(), *const wfs = wf.data();
        float *const yfs = yf.data();
        std::ranges::fill(yf, 0.0F);
        const double floatSeconds = medianSeconds(rounds, [&] {
          shared(s.rows, workers, [=](size_t begin, size_t rows) {
            multiplyFloat(xfs + begin * s.inputs, wfs, yfs + begin * s.outputs, {rows, s.outputs, s.inputs});
          });
        });
        const double floatError = error(yf, expected);
        const bool ok = ran && halfError < 0.01 && floatError < 1e-4;
        right = right && ok;
        std::printf("rows %zu N %zu K %zu workers %u  fp16 %.3f ms %.3f TMAC/s error %.1e  fp32 %.3f ms %.3f TMAC/s error %.1e %s\n",
                    s.rows, s.outputs, s.inputs, workers, halfSeconds * 1e3, products / halfSeconds, halfError,
                    floatSeconds * 1e3, products / floatSeconds, floatError, ok ? "ok" : "WRONG");
        std::fflush(stdout);
        if (workers == std::min(beside, cores) && seconds > 0.0 && &s == &shapes.front()) {
          const auto start = std::chrono::steady_clock::now();
          const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
          for (double second = 0.0; second < seconds;) {
            uint32_t times = 0;
            const double from = since();
            while (since() < second + 1.0) half(), ++times;
            const double to = since();
            std::printf("beside: %.0f s %.3f TMAC/s\n", to, products * times / (to - from));
            std::fflush(stdout);
            second = to;
          }
        }
      }
    }
    return right ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "cpu-matmul-benchmark: %s\n", e.what());
    return 2;
  }
}
