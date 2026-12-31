#include "model/PredictorAdapter.hpp"

#include "metal/abi/Predictor.h"
#include "model/WeightStore.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace splash::model {

PredictorAdapter readPredictorAdapter(const std::filesystem::path &path, uint32_t vocabulary, uint32_t hidden,
                                      std::string_view drafter) {
  const std::string kind = std::string(drafter) + "-adapter";
  const auto refuse = [&](const std::string &cause) {
    throw WeightStoreError("the " + kind + " " + path.string() + ": " + cause);
  };
  std::ifstream file(path, std::ios::binary);
  if (!file) refuse("cannot be opened");
  const std::string start = "# splash-" + kind + " v1 vocab=" + std::to_string(vocabulary) +
                            " width=" + std::to_string(hidden) + " rank=";
  PredictorAdapter result;
  std::vector<bool> taken(vocabulary);
  uint32_t module = 0;
  do {
    if (++module > std::numeric_limits<uint8_t>::max()) refuse("has too many modules");
    std::string header;
    std::getline(file, header);
    if (!header.starts_with(start)) refuse("the header does not start with \"" + start + "\"");
    uint32_t rank = 0, behind = 0;
    const char *const end = header.data() + header.size();
    const auto ranked = std::from_chars(header.data() + start.size(), end, rank);
    constexpr std::string_view mark = " behind=";
    if (ranked.ec != std::errc{} || !std::string_view(ranked.ptr, end).starts_with(mark))
      refuse("the header has no rank and count of tokens");
    const auto counted = std::from_chars(ranked.ptr + mark.size(), end, behind);
    std::string_view name(counted.ptr, end);
    constexpr std::string_view named = " name=";
    if (counted.ec != std::errc{} || (!name.empty() && !name.starts_with(named)))
      refuse("the header has no count of tokens");
    if (!name.empty()) {
      name.remove_prefix(named.size());
      if (name.empty() || name.size() > 32 ||
          name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") != std::string_view::npos)
        refuse("the name is not 1 to 32 small letters, digits and dashes");
    }
    result.names.emplace_back(name);
    if (!rank || rank > SPLASH_PREDICTOR_ADAPTER_MOST_RANK)
      refuse("the rank is not from 1 to " + std::to_string(SPLASH_PREDICTOR_ADAPTER_MOST_RANK));
    if (module > 1 && rank != result.rank) refuse("its modules are of different ranks");
    if (!behind || behind > vocabulary) refuse("the count of tokens is not one of the vocabulary");
    result.rank = rank;
    const auto read = [&](auto &values, uint64_t count) {
      const size_t held = values.size();
      values.resize(held + count);
      const auto bytes = static_cast<std::streamsize>(count * sizeof(values[0]));
      if (!file.read(reinterpret_cast<char *>(values.data() + held), bytes)) refuse("is shorter than its header says");
    };
    read(result.behind, behind);
    read(result.down, uint64_t{rank} * hidden);
    read(result.up, uint64_t{rank} * hidden);
    result.modules.resize(result.behind.size(), static_cast<uint8_t>(module));
    for (const uint32_t id : std::span(result.behind).last(behind)) {
      if (id >= vocabulary) refuse("holds a token id off the vocabulary");
      if (taken[id]) refuse("names a token twice");
      taken[id] = true;
    }
    if (const auto next = file.peek(); next != std::ifstream::traits_type::eof() && next != '#')
      refuse("is longer than its header says");
  } while (!file.eof());
  const auto finite = [](float value) { return std::isfinite(value); };
  if (!std::ranges::all_of(result.down, finite) || !std::ranges::all_of(result.up, finite))
    refuse("holds a value that is not finite");
  return result;
}

uint64_t adapterBytes(const PredictorAdapter &adapter, uint32_t vocabulary) {
  return vocabulary + (adapter.down.size() + adapter.up.size()) * sizeof(float);
}

PredictorAdapterWeights loadAdapter(metal::MetalBackend &backend, const PredictorAdapter &adapter,
                                    uint32_t vocabulary) {
  const uint64_t matrix = adapter.down.size() * sizeof(float);
  // The matrices first, whose floats need their alignment.
  const metal::MetalBuffer buffer =
      backend.allocateBuffer(adapterBytes(adapter, vocabulary), metal::BufferStorage::Shared, "draft adapter");
  PredictorAdapterWeights loaded{backend.view(buffer, 2 * matrix, vocabulary), backend.view(buffer, 0, matrix),
                                 backend.view(buffer, matrix, matrix), adapter.rank, adapter.names};
  if (loaded.names.empty()) loaded.names.emplace_back();
  std::ranges::copy(adapter.down, static_cast<float *>(loaded.down.contents()));
  std::ranges::copy(adapter.up, static_cast<float *>(loaded.up.contents()));
  auto *const behind = static_cast<uint8_t *>(loaded.behind.contents());
  std::fill_n(behind, vocabulary, uint8_t{0});
  for (size_t place = 0; place < adapter.behind.size(); ++place)
    behind[adapter.behind[place]] = adapter.modules.empty() ? 1 : adapter.modules[place];
  return loaded;
}

void addPredictorAdapter(metal::CommandGraph &graph, const PredictorAdapterWeights &adapter,
                         const metal::MetalBuffer &input, const metal::MetalBuffer &tokens,
                         const metal::MetalBuffer &output, uint32_t hidden, uint32_t rows, uint32_t rowsAToken) {
  if (hidden % 256 || hidden > 4096 || !rowsAToken)
    throw std::invalid_argument("no adapter kernel for a drafter's width");
  graph.add("predictor_adapt", {input, tokens, adapter.behind, adapter.down, adapter.up, output},
            PredictorAdaptParams{hidden, adapter.rank, rowsAToken}, {rows, 1, 1}, {256, 1, 1});
}

} // namespace splash::model
