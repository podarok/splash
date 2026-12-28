#include "model/PredictorAdapter.hpp"

#include "metal/abi/Predictor.h"
#include "model/WeightStore.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <string_view>

namespace splash::model {

PredictorAdapter readPredictorAdapter(const std::filesystem::path &path, uint32_t vocabulary, uint32_t hidden) {
  const auto refuse = [&](const std::string &cause) {
    throw WeightStoreError("the mtp-adapter " + path.string() + ": " + cause);
  };
  std::ifstream file(path, std::ios::binary);
  if (!file) refuse("cannot be opened");
  std::string header;
  std::getline(file, header);
  const std::string start = "# splash-mtp-adapter v1 vocab=" + std::to_string(vocabulary) +
                            " width=" + std::to_string(hidden) + " rank=";
  if (!header.starts_with(start)) refuse("the header does not start with \"" + start + "\"");
  uint32_t rank = 0, behind = 0;
  const char *const end = header.data() + header.size();
  const auto ranked = std::from_chars(header.data() + start.size(), end, rank);
  constexpr std::string_view mark = " behind=";
  if (ranked.ec != std::errc{} || !std::string_view(ranked.ptr, end).starts_with(mark))
    refuse("the header has no rank and count of tokens");
  const auto counted = std::from_chars(ranked.ptr + mark.size(), end, behind);
  if (counted.ec != std::errc{} || counted.ptr != end) refuse("the header has no count of tokens");
  if (!rank || rank > SPLASH_PREDICTOR_ADAPTER_MOST_RANK)
    refuse("the rank is not from 1 to " + std::to_string(SPLASH_PREDICTOR_ADAPTER_MOST_RANK));
  if (!behind || behind > vocabulary) refuse("the count of tokens is not one of the vocabulary");
  PredictorAdapter result{rank, std::vector<uint32_t>(behind), std::vector<float>(uint64_t{rank} * hidden),
                          std::vector<float>(uint64_t{rank} * hidden)};
  const auto read = [&](auto &values) {
    const auto bytes = static_cast<std::streamsize>(values.size() * sizeof(values[0]));
    if (!file.read(reinterpret_cast<char *>(values.data()), bytes)) refuse("is shorter than its header says");
  };
  read(result.behind);
  read(result.down);
  read(result.up);
  if (file.peek() != std::ifstream::traits_type::eof()) refuse("is longer than its header says");
  if (std::ranges::any_of(result.behind, [&](uint32_t id) { return id >= vocabulary; }))
    refuse("holds a token id off the vocabulary");
  const auto finite = [](float value) { return std::isfinite(value); };
  if (!std::ranges::all_of(result.down, finite) || !std::ranges::all_of(result.up, finite))
    refuse("holds a value that is not finite");
  return result;
}

} // namespace splash::model
