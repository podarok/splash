#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// A row of `width` bf16 values whose products the upper triangle of an fp32
// [width][width] sum takes, a uint32 count of rows past it
// (model::Gemma4MtpActStats).
struct ActStatsParams {
  uint32_t width;
  uint32_t padding[3];
};

static_assert(sizeof(ActStatsParams) == 16,
              "Activation statistics parameters are 16 bytes on both sides");
