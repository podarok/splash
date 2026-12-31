// The file of a predictor's adapter, and what is counted of the drafts it corrects (model/PredictorAdapter.hpp).
#include "PredictorAdapterFile.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using splash::model::DraftAdapterStats;
using splash::model::PredictorAdapter;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kVocabulary = 512, kHidden = 768, kRank = 5;

void files() {
  const splash::test::TemporaryDirectory directory("splash-predictor-adapter");
  const auto path = directory.path() / "uk.adapter";
  const PredictorAdapter adapter = splash::test::randomAdapter({7, 300}, kRank, kHidden);
  const auto read = [&](const PredictorAdapter &from, uint32_t rank = kRank, size_t cut = 0,
                        const std::string &tail = "") {
    std::string bytes = splash::test::adapterFile(from, rank, kVocabulary, kHidden);
    bytes.resize(bytes.size() - cut);
    splash::test::writeFile(path, bytes + tail);
    return splash::model::readPredictorAdapter(path, kVocabulary, kHidden);
  };
  const PredictorAdapter got = read(adapter);
  require(got.rank == kRank && got.behind == adapter.behind && got.down == adapter.down && got.up == adapter.up,
          "an adapter reads otherwise than written");
  rejects([&] { read(adapter, kRank, 4); }, "shorter", "a short adapter was accepted");
  rejects([&] { read(adapter, kRank, 0, "x"); }, "longer", "a long adapter was accepted");
  rejects([&] { read(adapter, 0); }, "the rank is not", "an adapter of no rank was accepted");
  rejects([&] { read(adapter, 257); }, "the rank is not", "an adapter past the largest rank was accepted");
  rejects([&] { static_cast<void>(splash::model::readPredictorAdapter(path, kVocabulary, 2 * kHidden)); },
          "does not start with", "an adapter of another width was accepted");
  rejects([&] { static_cast<void>(splash::model::readPredictorAdapter(path, kVocabulary, kHidden,
                                                                      splash::model::kDFlashAdapter)); },
          "does not start with", "an adapter of another drafter was accepted");
  PredictorAdapter bad = adapter;
  bad.behind[1] = kVocabulary;
  rejects([&] { read(bad); }, "off the vocabulary", "an adapter's token off the vocabulary was accepted");
  bad = adapter;
  bad.up[9] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { read(bad); }, "not finite", "an adapter with a NaN was accepted");

  PredictorAdapter second = adapter;
  second.behind = {8, 9, 10};
  std::ranges::reverse(second.down);
  const auto file = [](const PredictorAdapter &from, uint32_t rank) {
    return splash::test::adapterFile(from, rank, kVocabulary, kHidden);
  };
  const PredictorAdapter both = read(adapter, kRank, 0, file(second, kRank));
  require(both.behind == std::vector<uint32_t>{7, 300, 8, 9, 10} && both.modules == std::vector<uint8_t>{1, 1, 2, 2, 2} &&
              both.down.size() == 2 * adapter.down.size() && std::ranges::equal(second.down, std::span(both.down).last(second.down.size())),
          "two modules read otherwise than written");
  rejects([&] { read(adapter, kRank, 0, file(adapter, kRank)); }, "twice", "a token of two modules was accepted");
  rejects([&] { read(adapter, kRank, 0, file(second, 4)); }, "different ranks", "modules of two ranks were accepted");

  const auto named = [&](const std::string &name) {
    std::string bytes = file(second, kRank);
    bytes.insert(bytes.find('\n'), " name=" + name);
    return read(adapter, kRank, 0, bytes).names;
  };
  require(both.names == std::vector<std::string>{"", ""} && named("other-2") == std::vector<std::string>{"", "other-2"},
          "a module's name reads otherwise than written");
  for (const std::string &name : {std::string(), std::string("Uk"), std::string("a b"), std::string(33, 'a')})
    rejects([&] { named(name); }, "the name is not", "a bad name of a module was accepted: " + name);
}

void counts() {
  const std::array<uint8_t, 6> behind{0, 0, 1, 0, 0, 0};
  const std::array<uint32_t, 4> read{2, 1, 2, 5}; // the anchor, then three drafts, the first and last after token 2
  DraftAdapterStats stats;
  stats.note(read, std::array<uint32_t, 4>{1, 2, 5, 3}, behind); // all accepted
  stats.note(read, std::array<uint32_t, 2>{1, 0}, behind);       // the second refused, the third not judged
  stats.note(read, std::array<uint32_t, 3>{0, 2, 5}, behind);    // the first refused
  stats.note(read, std::array<uint32_t, 1>{1}, behind);          // no selection past the first
  stats.note(read, {}, behind);
  stats.note({}, std::array<uint32_t, 1>{1}, behind);
  require(stats.corrected == DraftAdapterStats::Drafts{5, 4} && stats.plain == DraftAdapterStats::Drafts{2, 1},
          "the judged drafts are counted otherwise");
  const std::array<uint32_t, 6> candidates{1, 9, 2, 9, 5, 9}; // three places of two
  DraftAdapterStats blocks;
  blocks.modules = {{"uk", 1}, {"other", 5}};
  blocks.noteBlock(1, candidates, 2, std::array<uint32_t, 4>{1, 2, 5, 3});  // all three right
  blocks.noteBlock(2, candidates, 2, std::array<uint32_t, 3>{1, 9, 5});     // the second is a second choice
  blocks.noteBlock(0, candidates, 2, std::array<uint32_t, 1>{1});
  blocks.noteBlock(0, {}, 2, std::array<uint32_t, 1>{1});
  require(blocks.corrected == DraftAdapterStats::Drafts{5, 4, 2} && blocks.plain == DraftAdapterStats::Drafts{1, 1, 1} &&
              blocks.modules[0].drafts == DraftAdapterStats::Drafts{3, 3, 1} &&
              blocks.modules[1].drafts == DraftAdapterStats::Drafts{2, 1, 1},
          "the judged blocks are counted otherwise");
}

} // namespace

int main() {
  try {
    files();
    counts();
    std::cout << "predictor adapter: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "predictor adapter: FAIL: " << error.what() << '\n';
    return 1;
  }
}
