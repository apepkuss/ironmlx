// Hyper-connection up projection, [M, 256] by [8192, 256] affine4, with its
// sigmoid gates and the mean over the four streams. SK SIMD groups project one
// stream's gates for 32 columns; the streams then add in order, BF16.
const uint lane = thread_index_in_simdgroup;
const int h = simdgroup_index_in_threadgroup / SK, slice = simdgroup_index_in_threadgroup % SK;
const int tile = threadgroup_position_in_grid.x;
const int top = M > 8 ? int(threadgroup_position_in_grid.y) * 8 : 0;
const int row = top + iron_tile_row(lane), col = iron_tile_col(lane);
constexpr int STEP = 4 / SK;
IronTile acc = iron_tile(
    x + top * 256, 256, M - top, w, sb, 8192, h * 64 + tile, slice * STEP, (slice + 1) * STEP, lane);
threadgroup float4 sums[4 * SK * 64];
const int mine = simdgroup_index_in_threadgroup * 64 + lane;
for (int f = 0; f < 2; ++f)
  sums[mine + f * 32] = acc.v[f];
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup bfloat4 part[4 * 64];
if (slice == 0 && row < M)
  for (int f = 0; f < 2; ++f) {
    for (int s = 1; s < SK; ++s)
      acc.v[f] += sums[mine + s * 64 + f * 32];
    bfloat4 raw = bfloat4(acc.v[f]), g;
    for (int i = 0; i < 4; ++i)
      g[i] = sig[as_type<ushort>(raw[i])];
    part[(h * 2 + f) * 32 + lane] = bfloat4(
        g * *reinterpret_cast<const device bfloat4 *>(
                norm + row * 8192 + h * 2048 + tile * 32 + f * 16 + col));
  }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (h == 0 && slice == 0 && row < M)
  for (int f = 0; f < 2; ++f) {
    bfloat4 z = bfloat4(0);
    for (int j = 0; j < 4; ++j)
      z = bfloat4(z + part[(j * 2 + f) * 32 + lane]);
    *reinterpret_cast<device bfloat4 *>(y + row * 2048 + tile * 32 + f * 16 + col) =
        bfloat4(z * bfloat4(bfloat(.25f)));
  }
