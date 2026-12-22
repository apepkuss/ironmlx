// Down projection of one expert tile and 32 columns a SIMD group, weighted
// by the routing score and stored at the route's token and slot.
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
auto store = [&](int i, int row, int column, float sum) {
  if (row < rows) {
    const uint route = routes[first + row];
    y[(int64_t)route * 2048 + out + column] = bfloat(bfloat(sum) * scores[route]);
  }
};
#define IRON_DOWN(BM)                                                                              \
  iron_staged<BM>(act + first * 512, 512, rows, w + e * 131072, s + e * 16384, bias + e * 16384,   \
                  out, lane, stage, store)
if (rows <= 8) {
  IRON_DOWN(8);
} else if (rows <= 16) {
  IRON_DOWN(16);
} else {
  IRON_DOWN(32);
}
