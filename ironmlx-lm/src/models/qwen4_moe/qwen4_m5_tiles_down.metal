// Down projection of one tile's rows, 32 columns a SIMD group.
#ifdef IRON_WINDOW_TILES
// A window's kernel finds its tile itself: one thread a threadgroup.
threadgroup IronTile found;
if (thread_index_in_threadgroup == 0)
  found = iron_window_tile(tiles, act_shape[0] / 9, threadgroup_position_in_grid.y);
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
const uint tx = threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup;
const ushort y = iron_lane_row(lane), column = iron_lane_col(lane);
const bool shared = tile.expert == 256;
const uint r0 = tile.route[y], r1 = tile.route[y + 8];
const int64_t at = shared ? 0 : tile.expert;
IronRows sum;
if (SHARED_BITS == 8 && shared)
  sum = iron_expert<512, 32, 8>(act + r0 * 512, act + r1 * 512, sw + tx * 4096, sp + tx * 64, 2048,
                                lane);
else
  sum = iron_expert<512, 32>(act + r0 * 512, act + r1 * 512,
                             (shared ? sw : w) + at * 131072 + tx * 2048,
                             (shared ? sp : p) + (at * 16384 + tx * 32) * 2, 2048, lane);
for (ushort i = 0; i < 4; ++i)
  if (y + (i % 2) * 8u < rows)
    *reinterpret_cast<device bfloat4 *>(
        part + (i % 2 ? r1 : r0) * 2048 + tx * 32 + (i / 2) * 16 + column) = bfloat4(sum.v[i]);
