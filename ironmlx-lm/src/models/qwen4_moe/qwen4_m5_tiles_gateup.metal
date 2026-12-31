// Gate, up and their SwiGLU of one tile's rows for 32 columns. A prefill's
// threadgroup is two SIMD groups: the first projects the gate, the second the
// up rows that follow it. A window's is eight: each projection's 2048 inputs
// go to four SIMD groups, a quarter each, whose sums the first adds in order.
// The window's tiles are few and its kernel ends when the last SIMD group
// does, so shorter runs of products end it sooner.
#ifdef IRON_WINDOW_TILES
// A window's kernel finds its tile itself: one thread a threadgroup.
threadgroup IronTile found;
if (thread_index_in_threadgroup == 0)
  found = iron_window_tile(tiles, x_shape[0], threadgroup_position_in_grid.y);
threadgroup_barrier(mem_flags::mem_threadgroup);
const IronTile tile = found;
#else
const device IronTile &tile =
    reinterpret_cast<const device IronTile *>(tiles)[threadgroup_position_in_grid.y];
#endif
const uint rows = tile.rows;
if (rows == 0)
  return;
const uint lane = thread_index_in_simdgroup;
#ifdef IRON_WINDOW_TILES
const uint up = simdgroup_index_in_threadgroup & 1, quarter = simdgroup_index_in_threadgroup >> 1;
constexpr int GROUPS = 8;
#else
const uint up = simdgroup_index_in_threadgroup, quarter = 0;
constexpr int GROUPS = 32;
#endif
const uint tx = threadgroup_position_in_grid.x, routed = x_shape[0] * 8;
const ushort y = iron_lane_row(lane), column = iron_lane_col(lane);
const bool shared = tile.expert == 256;
const uint r0 = tile.route[y], r1 = tile.route[y + 8];
const int64_t at = shared ? 0 : tile.expert;
const device bfloat *x0 = x + (r0 >= routed ? r0 - routed : r0 / 8) * 2048;
const device bfloat *x1 = x + (r1 >= routed ? r1 - routed : r1 / 8) * 2048;
const int g0 = quarter * GROUPS, g1 = g0 + GROUPS;
IronRows sum;
if (SHARED_BITS == 8 && shared)
  sum = iron_expert<2048, 64, 8>(x0, x1, sw + (tx * 2048 + up * 32) * 16,
                                 sp + (tx * 64 + up * 32) * 2, 1024, lane, g0, g1);
else
  sum = iron_expert<2048, 64>(x0, x1, (shared ? sw : w) + at * 262144 + (tx * 2048 + up * 32) * 8,
                              (shared ? sp : p) + (at * 32768 + tx * 64 + up * 32) * 2, 1024, lane,
                              g0, g1);
#ifdef IRON_WINDOW_TILES
// The quarters of the gate's sums and of the up's, by lane.
threadgroup float4 parts[4][2][32][4];
for (ushort i = 0; i < 4; ++i)
  parts[quarter][up][lane][i] = sum.v[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simdgroup_index_in_threadgroup == 0)
  for (ushort i = 0; i < 4; ++i) {
    if (y + (i % 2) * 8u >= rows)
      continue;
    float4 both[2];
    for (ushort side = 0; side < 2; ++side)
      both[side] = ((parts[0][side][lane][i] + parts[1][side][lane][i]) + parts[2][side][lane][i]) +
                   parts[3][side][lane][i];
    const bfloat4 g = bfloat4(both[0]), u = bfloat4(both[1]);
    bfloat4 v;
    for (ushort j = 0; j < 4; ++j)
      v[j] = silu[as_type<ushort>(bfloat(g[j]))] * u[j];
    *reinterpret_cast<device bfloat4 *>(
        act + (i % 2 ? r1 : r0) * 512 + tx * 32 + (i / 2) * 16 + column) = v;
  }
#else
threadgroup bfloat4 gate[32][4];
if (!up)
  for (ushort i = 0; i < 4; ++i)
    gate[lane][i] = bfloat4(sum.v[i]);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (up)
  for (ushort i = 0; i < 4; ++i) {
    if (y + (i % 2) * 8u >= rows)
      continue;
    const bfloat4 g = gate[lane][i], u = bfloat4(sum.v[i]);
    bfloat4 v;
    for (ushort j = 0; j < 4; ++j)
      v[j] = silu[as_type<ushort>(bfloat(g[j]))] * u[j];
    *reinterpret_cast<device bfloat4 *>(
        act + (i % 2 ? r1 : r0) * 512 + tx * 32 + (i / 2) * 16 + column) = v;
  }
#endif
