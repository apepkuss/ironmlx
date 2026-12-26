// y = x W, [M, K] by [N, K] affine4, K split over SK SIMD groups whose
// partials are added in slice order.
const uint lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
const int tile = threadgroup_position_in_grid.x;
constexpr int KG = K / 64;
const int top = M > 8 ? int(threadgroup_position_in_grid.y) * 8 : 0;
IronTile acc = iron_tile(x + top * K, K, M - top, w, sb, N, tile, sg * KG / SK, (sg + 1) * KG / SK, lane);
threadgroup float4 part[SK * 64];
if (SK > 1) {
  for (int f = 0; f < 2; ++f)
    part[(sg * 2 + f) * 32 + lane] = acc.v[f];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0)
    for (int s = 1; s < SK; ++s)
      for (int f = 0; f < 2; ++f)
        acc.v[f] += part[(s * 2 + f) * 32 + lane];
}
const int row = top + iron_tile_row(lane), col = iron_tile_col(lane);
if (sg == 0 && row < M)
  for (int f = 0; f < 2; ++f) {
    const int n = tile * 32 + f * 16 + col;
    if (n < NOUT)
      *reinterpret_cast<device bfloat4 *>(y + row * NOUT + n) = bfloat4(acc.v[f]);
  }
