#pragma once

// Experiment (I309): a vector for each block, added to the residual streams of the rows written while a thought is open.
// Both files hold F32 [blocks][streams * hidden].
//   EC_STATE_VECTOR=FILE   the vectors, scaled already; a block of zeros is left as it is
//   EC_STATE_SUMS=PREFIX   writes PREFIX.N after the Nth prompt: a float of rows read, then each block's sum over them
//   EC_STATE_CODE=FILE     the tokens that open or close code, each holding an odd number of backticks
//   EC_STATE_TOKENS=FILE   F32 [tokens]: what the vector is multiplied by on a row that reads the token
// One request at a time.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/RowCopy.h"
#include "ops/StreamMix.hpp"

#include <algorithm>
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
      }
      added_ = views(backend, blocks, blockBytes, "state-vector", addedBase_);
      for (uint32_t block = 0; block < blocks; ++block)
        if (std::all_of(at(block), at(block) + width, [](float value) { return value == 0.0F; })) added_[block] = {};
    }
    if (prefix && *prefix) {
      prefix_ = prefix;
      sums_ = views(backend, blocks, blockBytes, "state-sums", sumsBase_);
    }
  }

  // After the block's mix. A prompt's rows are summed, a decode step's moved.
  void add(metal::CommandGraph &graph, const metal::MetalBuffer &streams, uint32_t block, uint32_t rows, bool decode,
           ops::FloatOutput element) {
    const std::vector<metal::MetalBuffer> &buffers = decode ? added_ : sums_;
    if (block >= buffers.size() || !buffers[block]) return;
    if (!decode && !block) rows_ += rows;
    const char *const suffix = element == ops::FloatOutput::Float32 ? "_f32" : "_bf16";
    if (decode && weights_) {
      if (!tokens_ || tokens_.sizeBytes() < uint64_t{rows} * sizeof(uint32_t))
        throw std::logic_error("EC_STATE_TOKENS: the pass's tokens are not known");
      graph.add(std::string("add_weighted_vector") + suffix, {streams, buffers[block], tokens_, weights_},
                RowCopyParams{.rows = rows,
                              .width = width_,
                              .source_row = static_cast<uint32_t>(weights_.sizeBytes() / sizeof(float))},
                {(width_ + 255) / 256, 1, 1}, {256, 1, 1});
      return;
    }
    const std::string kernel = std::string(decode ? "add_vector" : "sum_rows") + suffix;
    graph.add(kernel, {streams, buffers[block]}, RowCopyParams{.rows = rows, .width = width_},
              {(width_ + 255) / 256, 1, 1}, {256, 1, 1});
  }

  // The tokens the rows of the next decode step read. A draft's own come before its verify's.
  void read(const metal::MetalBuffer &tokens) {
    if (weights_) tokens_ = tokens;
  }

  // The tokens a pass wrote, `first` for the first after a prompt. The vector rests between backticks: moved there, a
  // name's letters turn Cyrillic.
  // ponytail: one unpaired backtick rests it until the next; a parser of Markdown if that shows.
  void follow(std::span<const uint32_t> tokens, bool thoughtOpen, bool first) {
    if (first) code_ = false;
    for (const uint32_t token : tokens) {
      if (token == 34 || token == 35) code_ = false; // [THINK], [/THINK]
      else if (ticks_.contains(token)) code_ = !code_;
    }
    open(thoughtOpen && !code_);
  }

private:
  // From the next pass on. No pass may be in flight.
  void open(bool on) {
    if (added_.empty() || on == open_) return;
    if (on) std::memcpy(addedBase_.contents(), vectors_.data(), vectors_.size() * sizeof(float));
    else std::memset(addedBase_.contents(), 0, vectors_.size() * sizeof(float));
    open_ = on;
  }

public:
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
  metal::MetalBuffer addedBase_, sumsBase_, weights_, tokens_;
  std::vector<metal::MetalBuffer> added_, sums_;
  std::string prefix_;
  uint64_t rows_ = 0, prompts_ = 0;
  std::unordered_set<uint32_t> ticks_;
  bool open_ = false, code_ = false;
};

} // namespace splash::model
