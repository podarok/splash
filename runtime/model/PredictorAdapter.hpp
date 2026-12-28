#pragma once

// A small trained correction of what a target's own predictor drafts behind some tokens, such as those of one language.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace splash::model {

// A predictor's output x behind a token of `behind` reaches the head as x + |x| up^T tanh(down x / |x|), |x| its root
// mean square; `down` and `up` are [rank][hidden].
struct PredictorAdapter final {
  uint32_t rank = 0;
  std::vector<uint32_t> behind;
  std::vector<float> down, up;
};

// The line "# splash-mtp-adapter v1 vocab=V width=H rank=R behind=N", then little-endian N token ids (uint32) and the
// floats of `down` and of `up`. Throws WeightStoreError for a file of another model or size, a token off the vocabulary
// and a value that is not finite.
[[nodiscard]] PredictorAdapter readPredictorAdapter(const std::filesystem::path &path, uint32_t vocabulary,
                                                    uint32_t hidden);

// What the target made of the drafts, those the adapter corrected apart from the others.
struct DraftAdapterStats final {
  // Its name, without the directory.
  std::string file;
  uint32_t rank = 0;
  // How many tokens it acts behind.
  uint32_t tokens = 0;
  // When the counts began.
  uint64_t sinceUnixMs = 0;
  // A cycle's accepted drafts and its first refused one. Those after a refused draft follow a token that is not in the
  // reply and count nowhere.
  struct Drafts final {
    uint64_t judged = 0;
    uint64_t accepted = 0;
    bool operator==(const Drafts &) const = default;
  };
  Drafts corrected, plain;

  // `read` are the tokens a cycle's passes read, the anchor first, and then the last pass's own; `selected` the
  // target's own after each of them. `behind` holds a byte a token, set for the adapter's.
  void note(std::span<const uint32_t> read, std::span<const uint32_t> selected,
            std::span<const uint8_t> behind) noexcept {
    const size_t places = std::min(read.empty() ? 0 : read.size() - 1, selected.size());
    for (size_t place = 0; place < places; ++place) {
      Drafts &drafts = behind[read[place]] ? corrected : plain;
      ++drafts.judged;
      if (read[place + 1] != selected[place]) return;
      ++drafts.accepted;
    }
  }
};

} // namespace splash::model
