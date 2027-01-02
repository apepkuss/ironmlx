// y = x W, [M, K] by [N, K] affine, K split over SK SIMD groups whose
// partials are added in slice order.
const uint lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
const int tile = threadgroup_position_in_grid.x;
constexpr int KG = K / 64;
const int M = x_ndim > 2 ? x_shape[0] * x_shape[1] : x_shape[0];
const int top = int(threadgroup_position_in_grid.y) * R;
const int g0 = sg * KG / SK, g1 = (sg + 1) * KG / SK;
IronTile<R> acc =
    LANES ? iron_tile<R, BITS>(x + top * K, K, M - top, w, sb, N, tile, g0, g1, lane, SHIFT)
          : iron_tile_units<R>(x + top * K, K, M - top, w, sb, N, tile, g0, g1, lane, SHIFT);
threadgroup float4 part[SK * 64];
const int col = iron_tile_col(lane);
for (int e = 0; e < R / 8; ++e) {
  if (SK > 1) {
    if (e > 0)
      threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int f = 0; f < 2; ++f)
      part[(sg * 2 + f) * 32 + lane] = acc.v[e][f];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0)
      for (int s = 1; s < SK; ++s)
        for (int f = 0; f < 2; ++f)
          acc.v[e][f] += part[(s * 2 + f) * 32 + lane];
  }
  const int row = top + 8 * e + iron_tile_row(lane);
  if (sg == 0 && row < M)
    for (int f = 0; f < 2; ++f) {
      const int n = tile * 32 + f * 16 + col;
      if (n < NOUT)
        *reinterpret_cast<device bfloat4 *>(y + row * NOUT + n) = bfloat4(acc.v[e][f]);
    }
}
