// Hyper-connection up projection, [M, 256] by [8192, 256] affine, with its
// sigmoid gates and the mean over the four streams. SK SIMD groups project one
// stream's gates for 32 columns; the streams then add in order, BF16.
const uint lane = thread_index_in_simdgroup;
const int h = simdgroup_index_in_threadgroup / SK, slice = simdgroup_index_in_threadgroup % SK;
const int tile = threadgroup_position_in_grid.x;
constexpr int STEP = 4 / SK;
const int M = x_ndim > 2 ? x_shape[0] * x_shape[1] : x_shape[0];
const int top = int(threadgroup_position_in_grid.y) * R, col = iron_tile_col(lane);
IronTile<R> acc = iron_tile<R, BITS>(
    x + top * 256, 256, M - top, w, sb, 8192, h * 64 + tile, slice * STEP, (slice + 1) * STEP, lane);
threadgroup float4 sums[4 * SK * 64];
threadgroup bfloat4 part[4 * 64];
const int mine = simdgroup_index_in_threadgroup * 64 + lane;
for (int e = 0; e < R / 8; ++e) {
  const int row = top + 8 * e + iron_tile_row(lane);
  for (int f = 0; f < 2; ++f)
    sums[mine + f * 32] = acc.v[e][f];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice == 0 && row < M)
    for (int f = 0; f < 2; ++f) {
      for (int s = 1; s < SK; ++s)
        acc.v[e][f] += sums[mine + s * 64 + f * 32];
      bfloat4 raw = bfloat4(acc.v[e][f]), g;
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
}
