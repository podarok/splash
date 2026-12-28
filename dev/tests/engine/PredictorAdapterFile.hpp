#pragma once

// A predictor's adapter of seeded values, as its trainer writes it.

#include "model/PredictorAdapter.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::test {

inline model::PredictorAdapter randomAdapter(std::vector<uint32_t> behind, uint32_t rank, uint32_t hidden) {
  std::mt19937 rng(0x61646170);
  std::uniform_real_distribution<float> down(-0.05F, 0.05F), up(-0.5F, 0.5F);
  model::PredictorAdapter adapter{rank, std::move(behind), std::vector<float>(uint64_t{rank} * hidden),
                                  std::vector<float>(uint64_t{rank} * hidden)};
  for (float &value : adapter.down) value = down(rng);
  for (float &value : adapter.up) value = up(rng);
  return adapter;
}

// `rank` is the header's.
inline std::string adapterFile(const model::PredictorAdapter &adapter, uint32_t rank, uint32_t vocabulary,
                               uint32_t hidden, std::string_view drafter = model::kPredictorAdapter) {
  std::string bytes = "# splash-" + std::string(drafter) + "-adapter v1 vocab=" + std::to_string(vocabulary) +
                      " width=" + std::to_string(hidden) + " rank=" + std::to_string(rank) +
                      " behind=" + std::to_string(adapter.behind.size()) + "\n";
  const auto put = [&](const auto &values) {
    bytes.append(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(values[0]));
  };
  put(adapter.behind);
  put(adapter.down);
  put(adapter.up);
  return bytes;
}

} // namespace splash::test
