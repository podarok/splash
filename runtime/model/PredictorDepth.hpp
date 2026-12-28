#pragma once

// How many tokens a request drafts with its target's own predictor, by the share of them that the target accepted.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

namespace splash::model {

class PredictorDepth final {
public:
  static constexpr uint32_t kMost = 3;
  // The share from which one lane drafts a third token with streamed experts.
  static constexpr double kThirdAt = 0.78;

  struct Cycle final {
    uint32_t lanes = 1;
    // Each distinct expert of a row may be read from the SSD.
    bool streamedExperts = false;
    // Every step pays for the selection of the tokens it attends.
    bool longContext = false;
    // The tokens the lane can still draft.
    uint32_t most = kMost;
    // The share from which one lane drafts a second token, under kThirdAt; none for the measured one.
    std::optional<double> secondAt{};
  };

  // Call once a cycle: a lane that rejects nearly all pauses for some of them.
  [[nodiscard]] uint32_t next(const Cycle &cycle) noexcept {
    if (pause_ && !cycle.longContext && cycle.lanes == 1) {
      --pause_;
      return 0;
    }
    return std::min(depth(cycle), cycle.most);
  }

  // `drafted` are the tokens drafted in turn, `selected` the target's own at the same places.
  void learn(std::span<const uint32_t> drafted, std::span<const uint32_t> selected, bool longContext) noexcept {
    const auto places = static_cast<uint32_t>(std::min(drafted.size(), selected.size()));
    if (!places) return;
    uint32_t accepted = 0;
    while (accepted < places && drafted[accepted] == selected[accepted]) ++accepted;
    share_ = 0.85 * share_ + 0.15 * accepted / std::min(places, accepted + 1);
    if (longContext || share_ >= 0.10) return;
    pause_ = 4;
    share_ = 0.22;
  }

  [[nodiscard]] double share() const noexcept { return share_; }

private:
  // The bounds are where a further token paid on an M3 Pro: a cycle of one lane took 32.4, 42.4, 46.5 and 55.6 ms with
  // 0 to 3 tokens and streamed experts, one of two lanes 45.7, 57.8, 80.5 and 91.1 ms.
  [[nodiscard]] uint32_t depth(const Cycle &cycle) const noexcept {
    const bool streamed = cycle.streamedExperts;
    switch (cycle.lanes) {
    case 1:
      if (share_ < cycle.secondAt.value_or(streamed ? 0.36 : 0.34)) return 1;
      return share_ >= (streamed ? kThirdAt : 0.55) ? 3 : 2;
    case 2:
      return share_ >= (streamed ? 0.76 : 0.70) ? 3 : streamed ? 1 : 2;
    case 3:
      return 1;
    default:
      return 0;
    }
  }

  double share_ = 0.70;
  uint32_t pause_ = 0;
};

} // namespace splash::model
