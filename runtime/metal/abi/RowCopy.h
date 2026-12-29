#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Widths, strides and columns are in bf16 values (ops::RowCopy).
struct RowCopyParams {
  uint32_t rows;
  uint32_t width;
  uint32_t source_row;
  uint32_t source_stride;
  uint32_t source_column;
  uint32_t destination_row;
  uint32_t destination_stride;
  uint32_t destination_column;
};

static_assert(sizeof(RowCopyParams) == 32,
              "Row copy parameters are 32 bytes on both sides");

// `weights` counts the table's tokens, 0 without one; `state_lanes` holds the gate of each lane of the step.
struct StateVectorParams {
  uint32_t rows;
  uint32_t width;
  uint32_t weights;
  uint32_t lanes;
  uint32_t state_lanes[4];
};

static_assert(sizeof(StateVectorParams) == 32,
              "State vector parameters are 32 bytes on both sides");
