#include "metal/abi/KernelABI.h"

// One thread per value of the upper triangle of x^T x (model::Gemma4MtpActStats):
// sums[i][j] += x[i] x[j] for j >= i, and the first thread counts the row.
// One row a dispatch; a serial encoder orders a command's dispatches.
kernel void act_stats_bf16(device const bfloat *x [[buffer(0)]],
                           device float *sums [[buffer(1)]],
                           constant ActStatsParams &p [[buffer(2)]],
                           uint2 at [[thread_position_in_grid]]) {
  const uint i = at.y, j = at.x;
  if (i >= p.width || j >= p.width || j < i)
    return;
  sums[ulong(i) * p.width + j] += float(x[i]) * float(x[j]);
  if (i == 0 && j == 0)
    reinterpret_cast<device uint *>(sums + ulong(p.width) * p.width)[0] += 1;
}
