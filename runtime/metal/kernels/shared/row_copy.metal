#include "metal/abi/KernelABI.h"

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

// Experiment (I309): one thread per column of rows of `width` values.
#define VECTOR_ROWS(Element, Suffix) \
  kernel void add_vector_##Suffix(device Element *values [[buffer(0)]], device const float *vector [[buffer(1)]], \
                                  constant RowCopyParams &p [[buffer(2)]], uint column [[thread_position_in_grid]]) { \
    if (column >= p.width) return; \
    for (uint row = 0; row < p.rows; ++row) \
      values[ulong(row) * p.width + column] = Element(float(values[ulong(row) * p.width + column]) + vector[column]); \
  } \
  /* As add_vector, each row by the weight of the token it reads; `source_row` holds the number of weights. */ \
  kernel void add_weighted_vector_##Suffix( \
      device Element *values [[buffer(0)]], device const float *vector [[buffer(1)]], \
      device const uint *tokens [[buffer(2)]], device const float *weights [[buffer(3)]], \
      constant RowCopyParams &p [[buffer(4)]], uint column [[thread_position_in_grid]]) { \
    if (column >= p.width) return; \
    for (uint row = 0; row < p.rows; ++row) { \
      const float weight = tokens[row] < p.source_row ? weights[tokens[row]] : 0; \
      device Element &value = values[ulong(row) * p.width + column]; \
      if (weight != 0) value = Element(float(value) + weight * vector[column]); \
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
