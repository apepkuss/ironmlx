// Gate, up and their SwiGLU for one expert tile and 32 columns a SIMD group.
const uint lane = thread_index_in_simdgroup;
const int out = int(thread_position_in_grid.x / 32) * 32;
const device uint *tile = tiles + 3 * threadgroup_position_in_grid.y;
const int rows = tile[2];
if (rows == 0)
  return;
const uint first = tile[1];
const int64_t e = tile[0];
threadgroup half stages[4][IRON_STAGE];
threadgroup half *stage = stages[simdgroup_index_in_threadgroup];
float gates[64];
auto keep = [&](int i, int row, int column, float sum) { gates[i] = sum; };
auto store = [&](int i, int row, int column, float sum) {
  if (row < rows)
    act[(first + row) * 512 + out + column] =
        bfloat(silu[as_type<ushort>(bfloat(gates[i]))] * bfloat(sum));
};
#define IRON_GATE_UP(BM)                                                                           \
  iron_staged<BM>(x + first * 2048, 2048, rows, gw + e * 131072, gs + e * 16384, gb + e * 16384,   \
                  out, lane, stage, keep);                                                         \
  iron_staged<BM>(x + first * 2048, 2048, rows, uw + e * 131072, us + e * 16384, ub + e * 16384,   \
                  out, lane, stage, store)
if (rows <= 8) {
  IRON_GATE_UP(8);
} else if (rows <= 16) {
  IRON_GATE_UP(16);
} else {
  IRON_GATE_UP(32);
}
