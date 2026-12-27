#pragma once

// What --mtp-adapter's correction of the drafts reports (NemoChonk::draftAdapterStats, /status), without Metal.

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>

namespace splash::model {

struct DraftAdapterStats final {
  std::string file; // its name, without the directory
  uint32_t rank = 0;
  uint32_t tokens = 0;      // that it acts behind
  uint64_t sinceUnixMs = 0; // when the counts began
  // The predictor's drafts the target judged: a step's accepted ones and its first refused one. Those after a refused
  // draft follow a token that is not in the reply and count nowhere.
  struct Drafts final {
    uint64_t judged = 0;
    uint64_t accepted = 0;
  };
  Drafts corrected, plain; // behind the adapter's tokens, and behind the others

  // One step: the token each of its drafts follows, how many were accepted, and a byte a token, set for the adapter's.
  void note(std::span<const uint32_t> follows, uint32_t accepted, std::span<const uint8_t> behind) noexcept {
    const size_t judged = std::min<size_t>(follows.size(), size_t{accepted} + 1u);
    for (size_t i = 0; i < judged; ++i) {
      Drafts &drafts = behind[follows[i]] ? corrected : plain;
      ++drafts.judged;
      drafts.accepted += i < accepted;
    }
  }
};

} // namespace splash::model
