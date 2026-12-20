#include "ops/QuestPages.hpp"

#include <utility>

namespace splash::ops {

bool QuestPages::serves(const kv::Layout &view, uint32_t queryHeads) noexcept {
  return view.kvHeads == 2 && view.headDimension == 512 && view.storedKvHeads() == 8 &&
         view.storedHeadDimension() == 256 && queryHeads == 16 &&
         (view.format == kv::Format::Int8 || view.format == kv::Format::BFloat16);
}

void QuestPages::addBounds(metal::CommandGraph &graph, kv::Format format, metal::MetalBuffer table,
                           metal::MetalBuffer entries, metal::MetalBuffer summaries, const QuestPagesParams &params) {
  graph.add(format == kv::Format::Int8 ? "quest_bounds_q8_kv2_d512_view" : "quest_bounds_bf16_kv2_d512_view",
            {std::move(table), std::move(entries), std::move(summaries)}, params, {params.summarized, 1, 1},
            {256, 1, 1});
}

void QuestPages::addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer summaries,
                           metal::MetalBuffer keys, metal::MetalBuffer table, metal::MetalBuffer selected,
                           const QuestPagesParams &params) {
  graph.add("quest_score_kv2_g8_d512", {std::move(queries), std::move(summaries), keys}, params,
            {params.pages, 1, 1}, {256, 1, 1});
  graph.add("quest_select", {std::move(keys), std::move(table), std::move(selected)}, params, {1, 1, 1},
            {SPLASH_QUEST_SELECT_THREADS, 1, 1});
}

} // namespace splash::ops
