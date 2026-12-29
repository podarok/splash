#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"

// One thread per copied value, rounded once.
template <class S, class D>
inline void copy_rows(device const S *source, device D *destination, constant RowCopyParams &p, uint index) {
  if (index >= p.rows * p.width)
    return;
  const uint row = index / p.width, column = index % p.width;
  destination[ulong(p.destination_row + row) * p.destination_stride + p.destination_column + column] =
      D(source[ulong(p.source_row + row) * p.source_stride + p.source_column + column]);
}
#define COPY_ROWS(Name, S, D) \
  kernel void Name(device const S *source [[buffer(0)]], device D *destination [[buffer(1)]], \
                   constant RowCopyParams &p [[buffer(2)]], uint index [[thread_position_in_grid]]) { \
    copy_rows(source, destination, p, index); \
  }
COPY_ROWS(copy_rows_bf16, bfloat, bfloat)
COPY_ROWS(copy_rows_f32, float, float)
COPY_ROWS(copy_rows_bf16_f32, bfloat, float)
COPY_ROWS(copy_rows_f32_bf16, float, bfloat)
#undef COPY_ROWS

// Experiment (I309): one thread per column of rows of `width` values. The vector goes to the rows of the lanes whose
// gate is open, by the weight of the token a row reads.
#define VECTOR_ROWS(Element, Suffix) \
  kernel void add_vector_##Suffix( \
      device Element *values [[buffer(0)]], device const float *vector [[buffer(1)]], \
      device const uint *tokens [[buffer(2)]], device const float *weights [[buffer(3)]], \
      device const SplashLaneRows *lane_rows [[buffer(4)]], device const uint *gates [[buffer(5)]], \
      constant StateVectorParams &p [[buffer(6)]], uint column [[thread_position_in_grid]]) { \
    if (column >= p.width) return; \
    for (uint lane = 0; lane < p.lanes; ++lane) { \
      if (!gates[p.state_lanes[lane]]) continue; \
      const uint end = min(lane_rows[lane].first + lane_rows[lane].rows, p.rows); \
      for (uint row = lane_rows[lane].first; row < end; ++row) { \
        const float weight = !p.weights ? 1 : tokens[row] < p.weights ? weights[tokens[row]] : 0; \
        device Element &value = values[ulong(row) * p.width + column]; \
        if (weight != 0) value = Element(float(value) + weight * vector[column]); \
      } \
    } \
  } \
  kernel void sum_rows_##Suffix(device const Element *values [[buffer(0)]], device float *sums [[buffer(1)]], \
                                constant RowCopyParams &p [[buffer(2)]], uint column [[thread_position_in_grid]]) { \
    if (column >= p.width) return; \
    float sum = 0; \
    for (uint row = 0; row < p.rows; ++row) sum += float(values[ulong(row) * p.width + column]); \
    sums[column] += sum; \
  }
VECTOR_ROWS(bfloat, bf16)
VECTOR_ROWS(float, f32)
#undef VECTOR_ROWS
