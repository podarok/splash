#pragma once

// Parameter layouts shared by the host and the Metal kernels of a target's own predictor.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

struct PredictorReadoutParams {
  uint32_t hidden;
  uint32_t lanes;
};
static_assert(sizeof(PredictorReadoutParams) == 8, "Predictor readout parameters are 8 bytes on both sides");

// The readout of the retained path's row `rows` - 1, or of its last one where `rows` is 0.
struct PredictorCommitParams {
  uint32_t hidden;
  uint32_t rows;
};
static_assert(sizeof(PredictorCommitParams) == 8, "Predictor commit parameters are 8 bytes on both sides");
