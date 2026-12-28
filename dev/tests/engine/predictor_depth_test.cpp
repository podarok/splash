// How deep a target's own predictor drafts (model::PredictorDepth).
#include "TestChecks.hpp"
#include "model/PredictorDepth.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using splash::model::PredictorDepth;
using splash::test::require;

namespace {

constexpr std::array<uint32_t, 3> kDrafted{7, 8, 9};

void learn(PredictorDepth &depth, const std::vector<uint32_t> &selected, uint32_t cycles, bool longContext = false) {
  for (uint32_t cycle = 0; cycle < cycles; ++cycle) depth.learn(kDrafted, selected, longContext);
}

void depthsFollowTheShare() {
  struct Case final {
    uint32_t lanes, streamed, resident;
  };
  // A new request's share is 0.70, all accepted near 1, none near 0 (past 2,048 tokens, where no lane pauses).
  const auto check = [](const PredictorDepth &depth, std::initializer_list<Case> cases, const std::string &share) {
    for (const Case &expected : cases)
      for (const bool streamed : {true, false}) {
        PredictorDepth copy = depth;
        const uint32_t got = copy.next({.lanes = expected.lanes, .streamedExperts = streamed, .longContext = true});
        require(got == (streamed ? expected.streamed : expected.resident),
                share + ", " + std::to_string(expected.lanes) + " lanes: " + std::to_string(got) + " tokens");
      }
  };
  PredictorDepth fresh, sure, hopeless;
  check(fresh, {{1, 2, 3}, {2, 1, 3}, {3, 1, 1}, {4, 0, 0}, {8, 0, 0}}, "a new request");
  learn(sure, {7, 8, 9, 10}, 40);
  check(sure, {{1, 3, 3}, {2, 3, 3}, {3, 1, 1}, {4, 0, 0}}, "every token accepted");
  learn(hopeless, {1}, 40, true);
  check(hopeless, {{1, 1, 1}, {2, 1, 2}, {3, 1, 1}, {4, 0, 0}}, "none accepted");
  require(sure.next({.longContext = true, .most = 1}) == 1 && sure.next({.longContext = true, .most = 0}) == 0,
          "a lane drafts more than it can take");
}

// --mtp-second-draft-at moves the second token's share of one lane alone, and never the third's.
void theSecondDraftHasItsBound() {
  PredictorDepth fresh, sure; // shares 0.70 and near 1
  learn(sure, {7, 8, 9, 10}, 40);
  const auto next = [](PredictorDepth depth, uint32_t lanes, double secondAt) {
    return depth.next({.lanes = lanes, .streamedExperts = true, .longContext = true, .secondAt = secondAt});
  };
  require(next(fresh, 1, 0.70) == 2 && next(fresh, 1, 0.71) == 1 && next(sure, 1, 0.77) == 3,
          "one lane's second token does not follow the share given");
  require(next(fresh, 2, 0.01) == 1 && next(sure, 2, 0.77) == 3, "the bound of one lane moved two lanes'");
}

// The first token that is not the target's ends what is judged, and a token no row reached is not.
void sharesCountWhatWasJudged() {
  const auto after = [](const std::vector<uint32_t> &selected) {
    PredictorDepth depth;
    learn(depth, selected, 1);
    return depth.share();
  };
  const auto expected = [](double accepted) { return 0.85 * 0.70 + 0.15 * accepted; };
  for (const auto &[selected, accepted] : {std::pair{std::vector<uint32_t>{7, 8, 9, 10}, 1.0},
                                           {std::vector<uint32_t>{7, 8, 1}, 2.0 / 3.0},
                                           {std::vector<uint32_t>{7, 1}, 0.5},
                                           {std::vector<uint32_t>{7}, 1.0},
                                           {std::vector<uint32_t>{1, 8, 9}, 0.0}})
    require(std::abs(after(selected) - expected(accepted)) < 1e-12, "a cycle's share is not of its judged tokens");
  require(after({}) == 0.70, "a cycle that selected nothing taught");
}

void rejectionsPause() {
  PredictorDepth depth;
  while (depth.share() >= 0.10 && depth.share() != 0.22) learn(depth, {1}, 1);
  require(depth.share() == 0.22, "a lane that rejects every token does not pause");
  for (uint32_t cycle = 0; cycle < 4; ++cycle)
    require(!depth.next({.streamedExperts = true}), "a pausing lane drafts");
  require(depth.next({.streamedExperts = true}) == 1, "a lane does not draft again after its pause");
}

} // namespace

int main() {
  try {
    depthsFollowTheShare();
    theSecondDraftHasItsBound();
    sharesCountWhatWasJudged();
    rejectionsPause();
    std::cout << "predictor depth: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "predictor depth: FAIL: " << error.what() << '\n';
    return 1;
  }
}
