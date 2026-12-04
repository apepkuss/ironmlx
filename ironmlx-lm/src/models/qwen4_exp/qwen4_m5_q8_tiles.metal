uint lane = thread_index_in_simdgroup,
     first = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * NR;
float totals[M][NR] = {};
for (uint tile = 0; tile < K / 256; ++tile) {
  uint k = tile * 256 + lane * 8;
  vec<float, 8> acts[M];
  float sums[M] = {};
  for (uint m = 0; m < M; ++m) {
    acts[m] = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + m * K + k));
    for (uint j = 0; j < 8; ++j)
      sums[m] += acts[m][j];
  }
  for (uint r = 0; r < NR; ++r) {
    uint row = first + r;
    uint list = ((row / 8) * (K / 256) + tile) * 8 + row % 8;
    auto q = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
        reinterpret_cast<const device uchar *>(w) + list * 256 + lane * 8));
    auto sb = *reinterpret_cast<const device bfloat2 *>(params + (list * 4 + lane / 8) * 2);
    for (uint m = 0; m < M; ++m) {
      float z = 0;
      for (uint j = 0; j < 8; ++j)
        z += acts[m][j] * q[j];
      totals[m][r] += float(sb.x) * z + sums[m] * float(sb.y);
    }
  }
}
for (uint m = 0; m < M; ++m)
  for (uint r = 0; r < NR; ++r) {
    float z = simd_sum(totals[m][r]);
    if (lane == 0)
      y[m * N + first + r] = bfloat(z);
  }
