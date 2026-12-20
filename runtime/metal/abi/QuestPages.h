#pragma once

// Parameter layout shared by host dispatch code and Metal kernels
// (ops::QuestPages, kernels/shared/quest_pages.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/KvExtent.h"

// A query row's page selection over one layer's pages (Quest): `pages`
// pages of the row's history, the first `summarized` of them whole and
// summarized (each KV head's key minimum and maximum a dimension), of which
// it keeps `selected`: the first `sinks` and the last `recent` always, the
// rest by the highest upper bound of any query head's score. A KV head's
// queries sit query_stride elements apart.
struct QuestPagesParams {
  SplashKvLayer kv;
  uint32_t pages;
  uint32_t summarized;
  uint32_t selected;
  uint32_t sinks;
  uint32_t recent;
  uint32_t query_stride;
};

static_assert(sizeof(QuestPagesParams) == 32, "Quest page parameters are 32 bytes on both sides");

// The threads of the selection's one threadgroup.
#define SPLASH_QUEST_SELECT_THREADS 1024u
