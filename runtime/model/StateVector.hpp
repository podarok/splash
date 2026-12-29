#pragma once

// Experiment (I309): a vector for each block, added to the residual streams of the rows written while a thought is open.
// Both files hold F32 [blocks][streams * hidden].
//   EC_STATE_VECTOR=FILE   the vectors, scaled already; a block of zeros is left as it is
//   EC_STATE_SUMS=PREFIX   writes PREFIX.N after the Nth prompt: a float of rows read, then each block's sum over them
//   EC_STATE_CODE=FILE     the tokens that open or close code, each holding an odd number of backticks
//   EC_STATE_TOKENS=FILE   F32 [tokens]: what the vector is multiplied by on a row that reads the token

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/RowCopy.h"
#include "ops/StreamMix.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace splash::model {

class StateVector final {
  // ponytail: a step's lanes past the fourth are not moved; a buffer of lanes when more than four are served.
  static constexpr uint32_t kLanes = 4;

public:
  // The loaded model's, which has at most one target.
  [[nodiscard]] static StateVector &shared() {
    // Never destroyed: its buffers must not outlive the backend's teardown.
    static StateVector *const vector = new StateVector;
    return *vector;
  }

  void load(metal::MetalBackend &backend, uint32_t blocks, uint32_t width) {
    const char *path = std::getenv("EC_STATE_VECTOR"), *prefix = std::getenv("EC_STATE_SUMS");
    width_ = width;
    const uint64_t blockBytes = uint64_t{width} * sizeof(float);
    if (path && *path) {
      vectors_.resize(uint64_t{blocks} * width);
      std::ifstream file(path, std::ios::binary);
      if (!file.read(reinterpret_cast<char *>(vectors_.data()), std::streamsize(blocks * blockBytes)) ||
          file.peek() != EOF)
        throw std::invalid_argument("EC_STATE_VECTOR is not a float for each value of each block's streams");
      if (const char *list = std::getenv("EC_STATE_CODE"); list && *list) {
        std::ifstream ticks(list);
        for (uint32_t token = 0; ticks >> token;) ticks_.insert(token);
        if (!ticks.eof() || ticks_.empty()) throw std::invalid_argument("EC_STATE_CODE is not a list of tokens");
      }
      if (const char *table = std::getenv("EC_STATE_TOKENS"); table && *table) {
        std::ifstream weights(table, std::ios::binary | std::ios::ate);
        const std::streamoff bytes = weights.tellg();
        if (bytes <= 0 || bytes % std::streamoff{sizeof(float)})
          throw std::invalid_argument("EC_STATE_TOKENS is not a float for each token");
        weights_ = backend.allocateBuffer(static_cast<uint64_t>(bytes), metal::BufferStorage::Shared, "state-tokens");
        if (!weights.seekg(0).read(static_cast<char *>(weights_.contents()), bytes))
          throw std::invalid_argument("EC_STATE_TOKENS cannot be read");
        weightCount_ = static_cast<uint32_t>(bytes / std::streamoff{sizeof(float)});
      } else {
        weights_ = backend.allocateBuffer(sizeof(float), metal::BufferStorage::Shared, "state-tokens"); // not read
      }
      gates_ = backend.allocateBuffer(SPLASH_MAXIMUM_BATCH_WIDTH * sizeof(uint32_t), metal::BufferStorage::Shared,
                                      "state-gates");
      std::memset(gates_.contents(), 0, gates_.sizeBytes());
      added_ = views(backend, blocks, blockBytes, "state-vector", addedBase_);
      std::memcpy(addedBase_.contents(), vectors_.data(), vectors_.size() * sizeof(float));
      for (uint32_t block = 0; block < blocks; ++block)
        if (std::all_of(at(block), at(block) + width, [](float value) { return value == 0.0F; })) added_[block] = {};
    }
    if (prefix && *prefix) {
      prefix_ = prefix;
      sums_ = views(backend, blocks, blockBytes, "state-sums", sumsBase_);
    }
  }

  // After the block's mix. A prompt's rows are summed, a decode step's moved. `laneRows`: SplashLaneRows of `lanes`.
  void add(metal::CommandGraph &graph, const metal::MetalBuffer &streams, uint32_t block, uint32_t rows, bool decode,
           ops::FloatOutput element, const metal::MetalBuffer &laneRows, uint32_t lanes) {
    const std::vector<metal::MetalBuffer> &buffers = decode ? added_ : sums_;
    if (block >= buffers.size() || !buffers[block]) return;
    const std::string suffix = element == ops::FloatOutput::Float32 ? "_f32" : "_bf16";
    const metal::DispatchSize groups{(width_ + 255) / 256, 1, 1}, threads{256, 1, 1};
    if (!decode) {
      if (!block) rows_ += rows;
      graph.add("sum_rows" + suffix, {streams, buffers[block]}, RowCopyParams{.rows = rows, .width = width_}, groups,
                threads);
      return;
    }
    if (!tokens_ || tokens_.sizeBytes() < uint64_t{rows} * sizeof(uint32_t))
      throw std::logic_error("the state vector does not know the step's tokens");
    StateVectorParams params{.rows = rows, .width = width_, .weights = weightCount_, .lanes = std::min(lanes, kLanes)};
    std::ranges::copy(stateLanes_, params.state_lanes);
    graph.add("add_vector" + suffix, {streams, buffers[block], tokens_, weights_, laneRows, gates_}, params, groups,
              threads);
  }

  // The tokens the rows of the next decode step read. A draft's own come before its verify's.
  void read(const metal::MetalBuffer &tokens) {
    if (!added_.empty()) tokens_ = tokens;
  }

  // The state lane of a lane of the next decode step.
  void seat(uint32_t lane, uint32_t stateLane) {
    if (lane < kLanes) stateLanes_[lane] = stateLane;
  }

  // The tokens a pass wrote, `first` for the first after a prompt. The vector rests between backticks: moved there, a
  // name's letters turn Cyrillic.
  // ponytail: one unpaired backtick rests it until the next; a parser of Markdown if that shows.
  // The gate holds from the lane's next pass on; none of the lane's may be in flight.
  void follow(uint32_t stateLane, std::span<const uint32_t> tokens, bool thoughtOpen, bool first) {
    if (added_.empty()) return;
    bool &code = code_.at(stateLane);
    if (first) code = false;
    for (const uint32_t token : tokens) {
      if (token == 34 || token == 35) code = false; // [THINK], [/THINK]
      else if (ticks_.contains(token)) code = !code;
    }
    static_cast<uint32_t *>(gates_.contents())[stateLane] = thoughtOpen && !code;
  }

  // One request at a time.
  void promptRead() {
    if (sums_.empty()) return;
    const float rows = static_cast<float>(rows_);
    std::ofstream file(prefix_ + "." + std::to_string(prompts_++), std::ios::binary);
    file.write(reinterpret_cast<const char *>(&rows), sizeof rows);
    file.write(static_cast<const char *>(sumsBase_.contents()), std::streamsize(sumsBase_.sizeBytes()));
    if (!file.flush()) throw std::runtime_error("EC_STATE_SUMS cannot be written");
    std::memset(sumsBase_.contents(), 0, sumsBase_.sizeBytes());
    rows_ = 0;
  }

private:
  [[nodiscard]] const float *at(uint32_t block) const { return vectors_.data() + uint64_t{block} * width_; }

  static std::vector<metal::MetalBuffer> views(metal::MetalBackend &backend, uint32_t blocks, uint64_t blockBytes,
                                               const char *label, metal::MetalBuffer &base) {
    base = backend.allocateBuffer(blocks * blockBytes, metal::BufferStorage::Shared, label);
    std::memset(base.contents(), 0, base.sizeBytes());
    std::vector<metal::MetalBuffer> result;
    for (uint32_t block = 0; block < blocks; ++block)
      result.push_back(backend.view(base, block * blockBytes, blockBytes));
    return result;
  }

  uint32_t width_ = 0;
  std::vector<float> vectors_;
  metal::MetalBuffer addedBase_, sumsBase_, weights_, tokens_, gates_;
  uint32_t weightCount_ = 0;
  std::array<uint32_t, kLanes> stateLanes_{};
  std::array<bool, SPLASH_MAXIMUM_BATCH_WIDTH> code_{};
  std::vector<metal::MetalBuffer> added_, sums_;
  std::string prefix_;
  uint64_t rows_ = 0, prompts_ = 0;
  std::unordered_set<uint32_t> ticks_;
};

} // namespace splash::model
