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
