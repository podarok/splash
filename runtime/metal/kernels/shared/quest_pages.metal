#include "metal/abi/KernelABI.h"
#include "metal/abi/QuestPages.h"
#include "metal/kernels/common/kv_extent.h"

// Quest page selection (ops::QuestPages) for a view of 2 KV heads of 512
// dimensions, 8 query heads each, in pages of 8 heads of 256: a page's
// summary is each KV head's key minimum and maximum a dimension (half,
// [page][KV head][minimum | maximum][dimension]), which bounds any query's
// score on the page from above.
constant uint QuestHeads = 2;
constant uint QuestGroup = 8;
constant uint QuestDim = 512;
constant uint QuestThreads = 256;

// A score's key that orders as the floats do, unsigned; a page kept whatever
// its score takes the largest.
inline uint quest_order(float score) {
  const uint bits = as_type<uint>(score);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}
constant uint QuestKept = 0xFFFFFFFFu;

// Summaries of the whole pages (page < summarized) whose entry differs from
// the one their summary was taken of: a threadgroup a page.
template <typename CacheElement>
inline void quest_bounds(device const SplashKvPage *table, device SplashKvPage *entries, device half *summaries,
                         constant QuestPagesParams &p, uint page, uint t) {
  if (page >= p.summarized) return;
  const SplashKvPage entry = table[page];
  if (entries[page] == entry) return;
  for (uint i = t; i < QuestHeads * QuestDim; i += QuestThreads) {
    const uint head = i / QuestDim, d = i % QuestDim;
    const SplashKvAddressing<QuestHeads, QuestDim, CacheElement, 8, 256> addressing(p.kv, head);
    const SplashKvPageTensors<CacheElement> slab = addressing.page(entry);
    float lo = INFINITY, hi = -INFINITY;
    for (uint token = 0; token < SplashKvPageTokens; ++token) {
      float key = float(slab.keys[token * QuestDim + d]);
      if constexpr (SplashKvFormat<CacheElement>::TokenScales) key *= slab.key_scales[token];
      lo = min(lo, key);
      hi = max(hi, key);
    }
    device half *summary = summaries + (ulong(page) * QuestHeads + head) * 2 * QuestDim;
    summary[d] = half(lo);
    summary[QuestDim + d] = half(hi);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (t == 0) entries[page] = entry;
}

#define QUEST_BOUNDS(Name, CacheElement)                                                                      \
  kernel void Name(device const SplashKvPage *table [[buffer(0)]], device SplashKvPage *entries [[buffer(1)]], \
                   device half *summaries [[buffer(2)]], constant QuestPagesParams &p [[buffer(3)]],          \
                   uint page [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {      \
    quest_bounds<CacheElement>(table, entries, summaries, p, page, t);                                       \
  }
QUEST_BOUNDS(quest_bounds_q8_kv2_d512_view, int8_t)
QUEST_BOUNDS(quest_bounds_bf16_kv2_d512_view, bfloat)
#undef QUEST_BOUNDS

// Each page's key (quest_order) of its bound: the largest over the query
// heads of sum_d max(q_d min_d, q_d max_d); a sink or a recent page kept.
kernel void quest_score_kv2_g8_d512(device const bfloat *queries [[buffer(0)]],
                                    device const half *summaries [[buffer(1)]], device uint *keys [[buffer(2)]],
                                    constant QuestPagesParams &p [[buffer(3)]],
                                    uint page [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  if (page >= p.pages) return;
  if (page < p.sinks || page + p.recent >= p.pages) {
    if (t == 0) keys[page] = QuestKept;
    return;
  }
  threadgroup float sums[QuestThreads / 32][QuestHeads * QuestGroup];
  float partial[QuestHeads * QuestGroup] = {};
  for (uint d = t; d < QuestDim; d += QuestThreads)
    for (uint head = 0; head < QuestHeads; ++head) {
      device const half *summary = summaries + (ulong(page) * QuestHeads + head) * 2 * QuestDim;
      const float lo = summary[d], hi = summary[QuestDim + d];
      for (uint g = 0; g < QuestGroup; ++g) {
        const float q = queries[ulong(head) * p.query_stride + g * QuestDim + d];
        partial[head * QuestGroup + g] += max(q * lo, q * hi);
      }
    }
  for (uint h = 0; h < QuestHeads * QuestGroup; ++h) {
    const float v = simd_sum(partial[h]);
    if (lane == 0) sums[sg][h] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  float best = -INFINITY;
  for (uint h = 0; h < QuestHeads * QuestGroup; ++h) {
    float total = 0.0f;
    for (uint s = 0; s < QuestThreads / 32; ++s) total += sums[s][h];
    best = max(best, total);
  }
  keys[page] = quest_order(best);
}

constant uint QuestSelectThreads = SPLASH_QUEST_SELECT_THREADS;

// The threadgroup's sum of `value`, every thread's.
inline uint quest_total(uint value, threadgroup uint *partials, uint sg, uint lane) {
  const uint v = simd_sum(value);
  if (lane == 0) partials[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total = 0;
  for (uint s = 0; s < QuestSelectThreads / 32; ++s) total += partials[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

// The sum of `value` over the threads before this one.
inline uint quest_before(uint value, threadgroup uint *partials, uint sg, uint lane) {
  const uint inside = simd_prefix_exclusive_sum(value);
  if (lane == 31) partials[sg] = inside + value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = inside;
  for (uint s = 0; s < sg; ++s) before += partials[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return before;
}

// The `selected` pages of the highest keys, of equal keys the earliest, in
// page order: their entries of `table` into `selected`. One threadgroup: a
// binary search for the threshold key, then a compaction of each thread's
// run of pages.
kernel void quest_select(device const uint *keys [[buffer(0)]], device const SplashKvPage *table [[buffer(1)]],
                         device SplashKvPage *selected [[buffer(2)]], constant QuestPagesParams &p [[buffer(3)]],
                         uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint partials[QuestSelectThreads / 32];
  const uint n = p.pages, want = p.selected;
  const auto atLeast = [&](uint v) {
    uint count = 0;
    for (uint i = t; i < n; i += QuestSelectThreads) count += keys[i] >= v;
    return quest_total(count, partials, sg, lane);
  };
  // The largest key of at least `want` pages at or above it.
  uint lo = 0, hi = 0xFFFFFFFFu;
  while (lo < hi) {
    const uint mid = lo + (hi - lo) / 2 + (hi - lo) % 2;
    if (atLeast(mid) >= want) lo = mid;
    else hi = mid - 1;
  }
  const uint threshold = lo;
  const uint above = threshold == 0xFFFFFFFFu ? 0 : atLeast(threshold + 1);
  const uint equalWanted = want - above;
  const uint run = (n + QuestSelectThreads - 1) / QuestSelectThreads;
  const uint first = min(n, t * run), last = min(n, first + run);
  uint equal = 0;
  for (uint i = first; i < last; ++i) equal += keys[i] == threshold;
  uint equalBefore = quest_before(equal, partials, sg, lane);
  uint taken = 0;
  for (uint i = first, e = equalBefore; i < last; ++i) {
    const uint key = keys[i];
    if (key > threshold || (key == threshold && e++ < equalWanted)) ++taken;
  }
  uint place = quest_before(taken, partials, sg, lane);
  for (uint i = first, e = equalBefore; i < last; ++i) {
    const uint key = keys[i];
    if (key > threshold || (key == threshold && e++ < equalWanted)) selected[place++] = table[i];
  }
}
