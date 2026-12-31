#pragma once

// A small trained correction of what a target's own predictor, or a DFlash2 draft, drafts behind some tokens, such as
// those of one language.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

// What an adapter was trained on, as its file names it.
inline constexpr std::string_view kPredictorAdapter = "mtp", kDFlashAdapter = "dflash";

// A drafter's output x behind a token of `behind` reaches the head as x + |x| up^T tanh(down x / |x|), |x| its root
// mean square; `down` and `up` are [rank][hidden]. A DFlash2 draft's block is behind its anchor. An adapter may have
// several modules, each with tokens of its own: `down` and `up` then hold one after another, [module][rank][hidden].
struct PredictorAdapter final {
  uint32_t rank = 0;
  std::vector<uint32_t> behind;
  std::vector<float> down, up;
  // The module of each of `behind`, from 1; empty: all are the first's.
  std::vector<uint8_t> modules{};
};

// The line "# splash-DRAFTER-adapter v1 vocab=V width=H rank=R behind=N", then little-endian N token ids (uint32) and the
// floats of `down` and of `up`. Files of one rank in a row, as cat joins them, are the modules of one adapter. Throws
// WeightStoreError for a file of another drafter, model or size, a token off the vocabulary or of two modules and a value
// that is not finite.
[[nodiscard]] PredictorAdapter readPredictorAdapter(const std::filesystem::path &path, uint32_t vocabulary,
                                                    uint32_t hidden, std::string_view drafter = kPredictorAdapter);

// PredictorAdapter's: a byte a token, the module that acts behind it or 0, and two float32 [module][rank][hidden].
struct PredictorAdapterWeights final {
  metal::MetalBuffer behind, down, up;
  uint32_t rank = 0;
};
[[nodiscard]] uint64_t adapterBytes(const PredictorAdapter &adapter, uint32_t vocabulary);
[[nodiscard]] PredictorAdapterWeights loadAdapter(metal::MetalBackend &backend, const PredictorAdapter &adapter,
                                                  uint32_t vocabulary);

// Writes a drafter's outputs, bf16 [rows][hidden], as the head reads them; each of `tokens` is the one that
// `rowsAToken` rows in turn are behind.
void addPredictorAdapter(metal::CommandGraph &graph, const PredictorAdapterWeights &adapter,
                         const metal::MetalBuffer &input, const metal::MetalBuffer &tokens,
                         const metal::MetalBuffer &output, uint32_t hidden, uint32_t rows, uint32_t rowsAToken = 1);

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

  // A DFlash2 draft's block, whole behind its anchor: `candidates` holds a row of them a place, the likeliest first.
  void noteBlock(bool corrects, std::span<const uint32_t> candidates, size_t row,
                 std::span<const uint32_t> selected) noexcept {
    Drafts &drafts = corrects ? corrected : plain;
    const size_t places = std::min(candidates.size() / row, selected.size());
    for (size_t place = 0; place < places; ++place) {
      ++drafts.judged;
      if (candidates[place * row] != selected[place]) return;
      ++drafts.accepted;
    }
  }
};

} // namespace splash::model
