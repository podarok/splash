#include "metal/abi/KernelABI.h"
#include "metal/abi/Predictor.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/verify_tree.h"

// What a target's own predictor reads beside a row's token: the target's readout of the row before.

// Row r's is its parent row's, and that of a lane's first row the lane's auxiliary state; a row of no lane takes zeros.
// One thread per value.
kernel void predictor_parent_readouts(device const bfloat *readouts [[buffer(0)]],
                                      device const SplashTreeRow *tree [[buffer(1)]],
                                      device const SplashLaneRows *lane_rows [[buffer(2)]],
                                      device bfloat *output [[buffer(3)]],
                                      constant PredictorReadoutParams &p [[buffer(4)]],
                                      constant ulong *states [[buffer(5)]],
                                      uint2 at [[thread_position_in_grid]]) {
  const uint column = at.x, row = at.y;
  if (column >= p.hidden)
    return;
  const uint lane = splash_lane_of_row(lane_rows, p.lanes, row);
  bfloat value = 0.0bf;
  if (lane != ~0u) {
    const uint parent = tree[row].parent;
    value = parent == SPLASH_TREE_ROOT
                ? splash_lane_buffer<const bfloat>(states, lane)[column]
                : readouts[ulong(lane_rows[lane].first + parent) * p.hidden + column];
  }
  output[ulong(row) * p.hidden + column] = value;
}

// Writes each lane's auxiliary state after its retained rows. A lane that retained fewer rows than asked keeps its own.
kernel void predictor_commit_readouts(device const bfloat *readouts [[buffer(0)]],
                                      device const uint *paths [[buffer(1)]],
                                      device const SplashLaneRows *lane_rows [[buffer(2)]],
                                      constant PredictorCommitParams &p [[buffer(3)]],
                                      constant ulong *states [[buffer(4)]],
                                      uint2 at [[thread_position_in_grid]]) {
  const uint column = at.x, lane = at.y;
  const uint path = paths[lane], retained = popcount(path);
  if (column >= p.hidden || !retained || p.rows > retained)
    return;
  const uint row = lane_rows[lane].first + splash_path_row(path, (p.rows ? p.rows : retained) - 1);
  splash_lane_buffer<bfloat>(states, lane)[column] = readouts[ulong(row) * p.hidden + column];
}

// PredictorAdapter's correction of the rows behind a token of `behind` (a byte a token: the module, from 1, of `down`
// and `up` that acts, or 0); it copies the others. A group a row, of 256 threads.
kernel void predictor_adapt(device const bfloat *input [[buffer(0)]],
                            device const uint *tokens [[buffer(1)]],
                            device const uchar *behind [[buffer(2)]],
                            device const float *down [[buffer(3)]],
                            device const float *up [[buffer(4)]],
                            device bfloat *output [[buffer(5)]],
                            constant PredictorAdaptParams &p [[buffer(6)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint group [[simdgroup_index_in_threadgroup]],
                            uint groups [[simdgroups_per_threadgroup]]) {
  constexpr uint Threads = 256, MostSpan = 4096 / Threads, MostGroups = 16;
  constexpr uint MostRank = SPLASH_PREDICTOR_ADAPTER_MOST_RANK;
  // The last part of each simdgroup is its sum of squares.
  threadgroup float parts[MostGroups][MostRank + 1];
  threadgroup float shares[MostRank];
  threadgroup float size;
  const uint span = p.hidden / Threads, first = thread_index * span;
  device const bfloat *in = input + ulong(row) * p.hidden + first;
  device bfloat *out = output + ulong(row) * p.hidden + first;
  const uint module = behind[tokens[row / p.rowsAToken]];
  if (!module) {
    for (uint i = 0; i < span; ++i)
      out[i] = in[i];
    return;
  }
  down += ulong(module - 1) * p.rank * p.hidden;
  up += ulong(module - 1) * p.rank * p.hidden;
  float x[MostSpan], square = 0.0f;
  for (uint i = 0; i < span; ++i) {
    x[i] = float(in[i]);
    square += x[i] * x[i];
  }
  square = simd_sum(square);
  if (lane == 0)
    parts[group][MostRank] = square;
  for (uint k = 0; k < p.rank; ++k) {
    device const float *weights = down + ulong(k) * p.hidden + first;
    float sum = 0.0f;
    for (uint i = 0; i < span; ++i)
      sum += x[i] * weights[i];
    sum = simd_sum(sum);
    if (lane == 0)
      parts[group][k] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    float sum = 0.0f;
    for (uint g = 0; g < groups; ++g)
      sum += parts[g][MostRank];
    size = sqrt(sum / float(p.hidden)) + 1e-6f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < p.rank) {
    float sum = 0.0f;
    for (uint g = 0; g < groups; ++g)
      sum += parts[g][thread_index];
    shares[thread_index] = tanh(sum / size);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float move[MostSpan] = {};
  for (uint k = 0; k < p.rank; ++k) {
    device const float *weights = up + ulong(k) * p.hidden + first;
    const float share = shares[k];
    for (uint i = 0; i < span; ++i)
      move[i] += share * weights[i];
  }
  for (uint i = 0; i < span; ++i)
    out[i] = bfloat(x[i] + size * move[i]);
}
