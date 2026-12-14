// Whether two low-bit weights packed into one fp16 constant survive the Neural Engine's matmul: one ANE program per
// case on random integer weights and activations, checked against the exact CPU result, then timed:
//   ane-pack-benchmark <metallib> [evaluations] [case-filter[,...]]
// The matrix: 4096 outputs over 4096 inputs at 4 rows. plain-int<b>: the integer weights as fp16 constants, one
// matmul (the baseline; run twice, the A/A). pack-int<b>-c<chunk>: output rows n and n + 2048 packed as
// p = w_hi * S + w_lo in one fp16 constant [2048, 4096]; the inputs (integers of the same width) cut into chunks of
// `chunk`; per chunk acc = P x, hi = floor(acc / S + 1/2), lo = acc - hi S; hi and lo summed over the chunks. S is
// the least power of two above twice the largest |sum of w_lo x| a chunk can reach (int4: 64 per input, int3: 16),
// so large chunks are expected to lose the low half to fp16 rounding: the control's verdict is the result. A case's
// time is logged even when its control fails (verdict=INVALID(control) on the time line too). logfmt lines go to
// stdout and ~/.omlx/logs/ec_ane_drafter_bench.log (tool=ane-pack).
#include "AneBench.hpp"

namespace {

constexpr uint32_t kPackToolRev = 1, kOut = 4096, kIn = 4096, kRows = 4;

struct Case final {
  uint32_t bits = 4;  // 4 or 3: weights and activations in [-2^(b-1), 2^(b-1) - 1]
  uint32_t chunk = 0; // 0: plain
  uint32_t repeat = 0;
  std::string name() const {
    return std::string(chunk ? "pack" : "plain") + "-int" + std::to_string(bits) +
           (chunk ? "-c" + std::to_string(chunk) : "") + (repeat ? "-aa" + std::to_string(repeat + 1) : "");
  }
  double packScale() const {
    const double peak = double(1u << (bits - 1)), bound = double(chunk) * peak * peak;
    return std::exp2(std::ceil(std::log2(2.0 * bound + 1.0)));
  }
};

struct Packed final {
  ane::Surface input, output;
  std::vector<int8_t> w, x; // w [kOut][kIn], x [kIn][kRows]
  std::vector<uint8_t> blob;
  std::string mil, function;
  uint64_t weightBytes = 0;
};

Packed build(metal::MetalBackend &backend, const Case &c, uint64_t seed) {
  Packed p;
  const int low = -(1 << (c.bits - 1)), span = 1 << c.bits;
  const auto draw = [&] { return int8_t(low + int(splitmix(seed) % uint64_t(span))); };
  p.w.resize(uint64_t{kOut} * kIn);
  for (int8_t &v : p.w) v = draw();
  p.x.resize(uint64_t{kIn} * kRows);
  for (int8_t &v : p.x) v = draw();
  p.input = ane::Surface::create(backend, kIn, kRows, Element::Float16);
  p.output = ane::Surface::create(backend, kOut, kRows, Element::Float16);
  auto *in = static_cast<uint8_t *>(p.input.buffer.contents());
  for (uint32_t k = 0; k < kIn; ++k)
    for (uint32_t r = 0; r < kRows; ++r)
      reinterpret_cast<_Float16 *>(in + uint64_t{k} * p.input.strideBytes)[r] = _Float16(p.x[k * kRows + r]);

  Blob blob;
  std::string body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  line(f16t(kIn, kRows) + " x_t = tensor_buffer_to_tensor<ios17>(input = x)");
  const std::string R = std::to_string(kRows);
  if (!c.chunk) {
    std::vector<_Float16> w(p.w.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = _Float16(p.w[i]);
    line(blobConst("fp16", dims(kOut, kIn), "w", blob.add(w)));
    line(f16t(kOut, kRows) + " yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w, y = x_t)");
    p.weightBytes = 2ull * w.size();
  } else {
    const uint32_t half = kOut / 2, chunks = kIn / c.chunk;
    const double S = c.packScale();
    // [1, chunks, half, chunk]: chunk q's columns of the packed rows.
    std::vector<_Float16> packed(uint64_t{half} * kIn);
    for (uint32_t q = 0; q < chunks; ++q)
      for (uint32_t n = 0; n < half; ++n)
        for (uint32_t j = 0; j < c.chunk; ++j) {
          const uint64_t column = uint64_t{q} * c.chunk + j;
          packed[(uint64_t{q} * half + n) * c.chunk + j] =
              _Float16(double(p.w[n * uint64_t{kIn} + column]) * S + double(p.w[(n + half) * uint64_t{kIn} + column]));
        }
    const std::string Q = std::to_string(chunks), H = std::to_string(half), C = std::to_string(c.chunk);
    const auto t = [&](const std::string &a, const std::string &b) {
      return "tensor<fp16, [1, " + Q + ", " + a + ", " + b + "]> ";
    };
    line(blobConst("fp16", "[1, " + Q + ", " + H + ", " + C + "]", "w", blob.add(packed)));
    line(t(C, R) + "xr = reshape(x = x_t, shape = tensor<int32, [4]>([1, " + Q + ", " + C + ", " + R + "]))");
    line(t(H, R) + "acc = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w, y = xr)");
    line(t(H, R) + "hs = mul(x = acc, y = " + fp16(1.0 / S) + ")");
    line(t(H, R) + "hh = add(x = hs, y = " + fp16(0.5) + ")");
    line(t(H, R) + "hi = floor(x = hh)");
    line(t(H, R) + "his = mul(x = hi, y = " + fp16(S) + ")");
    line(t(H, R) + "lo = sub(x = acc, y = his)");
    line(f16t(half, kRows) + " hsum = reduce_sum(x = hi, axes = tensor<int32, [1]>([1]), keep_dims = bool(true))");
    line(f16t(half, kRows) + " lsum = reduce_sum(x = lo, axes = tensor<int32, [1]>([1]), keep_dims = bool(true))");
    line(f16t(kOut, kRows) + " yt = concat(axis = int32(2), interleave = bool(false), values = (hsum, lsum))");
    p.weightBytes = 2ull * packed.size();
  }
  line(p.output.bufferType(kOut, kRows) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + p.output.strides(kOut) + "))");
  std::string id = c.name();
  std::replace(id.begin(), id.end(), '-', '_');
  p.function = "pack_" + id + "_rev" + std::to_string(kPackToolRev);
  p.mil = "program(1.3)\n{\n    func " + p.function + "<ios18>(" + p.input.bufferType(kIn, kRows) + " x) {\n" + body +
          "    } -> (y);\n}\n";
  p.blob = blob.finish();
  return p;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2 || argc > 4) {
      std::fprintf(stderr, "usage: ane-pack-benchmark <metallib> [evaluations] [case-filter[,...]]\n");
      return 2;
    }
    const uint32_t evaluations = argc >= 3 ? uint32_t(std::stoul(argv[2])) : 60;
    std::vector<std::string> filters;
    if (argc == 4) {
      std::stringstream list(argv[3]);
      for (std::string item; std::getline(list, item, ',');)
        if (!item.empty()) filters.push_back(item);
    }
    if (const char *home = std::getenv("HOME")) {
      const std::filesystem::path dir = std::filesystem::path(home) / ".omlx" / "logs";
      std::filesystem::create_directories(dir);
      logFile = std::fopen((dir / "ec_ane_drafter_bench.log").c_str(), "a");
    }
    const std::string run = std::to_string(::time(nullptr)) + "_" + std::to_string(::getpid());
    const std::string tag = "tool=ane-pack tool_rev=" + std::to_string(kPackToolRev) + " run=" + run;
    try {
      if (const auto why = ane::unavailable()) {
        emit("event=start " + tag + " verdict=INVALID(ane_unavailable) reason=\"" + *why + "\"");
        return 1;
      }
      metal::MetalBackend backend(argv[1]);
      std::vector<Case> cases;
      for (const uint32_t bits : {4u, 3u})
        for (const Case c : {Case{bits, 0, 0}, Case{bits, 0, 1}, Case{bits, 8}, Case{bits, 32}, Case{bits, 1024}})
          if (filters.empty() || std::ranges::any_of(filters, [&](const std::string &f) {
                return c.name().find(f) != std::string::npos;
              }))
            cases.push_back(c);
      emit("event=start " + tag + " cases=" + std::to_string(cases.size()) + " out=" + std::to_string(kOut) +
           " in=" + std::to_string(kIn) + " rows=" + std::to_string(kRows) + " evaluations=" +
           std::to_string(evaluations) + " " + resources());
      uint32_t refused = 0, invalid = 0, done = 0;
      bool stopped = false;
      for (size_t i = 0; i < cases.size(); ++i) {
        const Case &c = cases[i];
        const std::string head = "case=" + c.name() + (c.chunk ? " pack_scale=" + fmt(c.packScale(), 0) : "");
        if (!resourcesOk()) {
          emit("event=guard " + tag + " next=\"" + c.name() + "\" " + resources() + " " + kResourceFloors +
               " verdict=INVALID(resources)");
          stopped = true;
          break;
        }
        emit("event=progress " + tag + " " + head + " step=" + std::to_string(i + 1) + "/" +
             std::to_string(cases.size()) + " " + resources());
        Packed p = build(backend, c, 0x5eed3000ull + i);
        const std::filesystem::path cache =
            std::filesystem::temp_directory_path() / ("ane-pack-" + std::to_string(::getpid()));
        std::filesystem::create_directories(cache);
        const auto start = AwakeClock::now();
        std::unique_ptr<ane::Program> program;
        try {
          program = std::make_unique<ane::Program>(
              p.mil, p.blob, ane::Program::Limits{std::chrono::seconds(900), [] { return false; }}, cache);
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
        const uint32_t procedure = program->procedure(p.function);
        const std::vector<ane::Surface> inputs{p.input};
        Runner runner(backend, *program, program->bind(procedure, inputs, p.output));

        // Control: poison, one evaluation, compare with the exact integer products.
        std::memset(p.output.buffer.contents(), 0x7e, p.output.buffer.sizeBytes()); // fp16 NaN pattern
        runner.run(1);
        double errSq = 0, refSq = 0, maxAbs = 0;
        uint64_t nans = 0, exact = 0;
        for (uint32_t n = 0; n < kOut; ++n)
          for (uint32_t r = 0; r < kRows; ++r) {
            int64_t want = 0;
            for (uint32_t k = 0; k < kIn; ++k) want += int64_t(p.w[uint64_t{n} * kIn + k]) * p.x[k * kRows + r];
            const auto *row = static_cast<const uint8_t *>(p.output.buffer.contents()) + uint64_t{n} * p.output.strideBytes;
            const double got = double(reinterpret_cast<const _Float16 *>(row)[r]), e = got - double(want);
            if (!std::isfinite(got)) {
              ++nans;
              continue;
            }
            errSq += e * e;
            refSq += double(want) * double(want);
            maxAbs = std::max(maxAbs, std::fabs(e));
            exact += std::fabs(e) < 0.5;
          }
        const double relRms = std::sqrt(errSq / std::max(refSq, 1e-30));
        const bool ok = nans == 0 && relRms <= kControlTolerance;
        const std::string verdict = ok ? "ok" : "INVALID(control)";
        emit("event=control " + tag + " " + head + " compile_load_ms=" + fmt(compileMs, 0) + " outputs=" +
             std::to_string(uint64_t{kOut} * kRows) + " nan=" + std::to_string(nans) + " rel_rms=" + fmt(relRms, 5) +
             " max_abs_err=" + fmt(maxAbs, 1) + " exact_share=" + fmt(double(exact) / (double(kOut) * kRows), 4) +
             " tolerance=" + fmt(kControlTolerance, 2) + " verdict=" + verdict);
        invalid += !ok;

        emit("event=progress " + tag + " " + head + " phase=ane_alone");
        for (uint32_t w = 0; w < kWarmup; ++w) runner.run(1);
        std::vector<double> single, chain;
        for (uint32_t e = 0; e < evaluations; ++e) single.push_back(runner.run(1));
        for (uint32_t e = 0; e < evaluations; ++e) chain.push_back(runner.run(kChainDepth) / kChainDepth);
        const Stats s = stats(single), sc = stats(chain);
        emit("event=ane_alone " + tag + " " + head + " " + statFields("step", s) + " " + statFields("chained_step", sc) +
             " weight_mib=" + mib(p.weightBytes) + " weights=" + std::to_string(uint64_t{kOut} * kIn) +
             " weights_g_per_s_at_median=" + fmt(double(kOut) * kIn / 1e6 / sc.median, 1) + " verdict=" + verdict);
        purge(*program);
        program.reset();
        ++done;
      }
      emit("event=done " + tag + " cases=" + std::to_string(cases.size()) + " ran=" + std::to_string(done) +
           " refused=" + std::to_string(refused) + " invalid=" + std::to_string(invalid) + " " + resources() +
           " verdict=" + (stopped ? std::string("INVALID(resources)") : "ok_see_per_case"));
      return stopped ? 1 : 0;
    } catch (const std::exception &error) {
      emit("event=error " + tag + " verdict=INVALID(exception) error=\"" + std::string(error.what()) + "\"");
      return 1;
    }
  }
}
