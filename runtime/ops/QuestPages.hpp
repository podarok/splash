#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/QuestPages.h"
#include "ops/PagedKv.hpp"

namespace splash::ops {

// Quest page selection (kernels/shared/quest_pages.metal) for one query row's
// read of a view of 2 KV heads of 512 dimensions, 8 query heads each, in
// pages of 8 heads of 256 (INT8 or BF16): each page's key minimum and
// maximum bound any query's score on it, and the row reads its sinks, its
// recent pages and the pages of the highest bounds alone.
class QuestPages final {
public:
  // Whether the kernels serve `view` read by `queryHeads` query heads.
  [[nodiscard]] static bool serves(const kv::Layout &view, uint32_t queryHeads) noexcept;
  // A page's summary bytes.
  static constexpr uint64_t kSummaryBytes = 2 * 2 * 512 * 2;

  // The summaries of the whole pages of `table` (params.summarized) whose
  // entry in `entries` differs from the table's, and their entries.
  static void addBounds(metal::CommandGraph &graph, kv::Format format, metal::MetalBuffer table,
                        metal::MetalBuffer entries, metal::MetalBuffer summaries, const QuestPagesParams &params);
  // The row's staged `queries` scored against the summaries into `keys`, and
  // the selected pages' entries of `table` into `selected`, in page order.
  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer summaries,
                        metal::MetalBuffer keys, metal::MetalBuffer table, metal::MetalBuffer selected,
                        const QuestPagesParams &params);
};

} // namespace splash::ops
