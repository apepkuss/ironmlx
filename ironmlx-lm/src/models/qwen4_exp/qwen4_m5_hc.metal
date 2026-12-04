const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint first = threadgroup_position_in_grid.x * NR;
threadgroup float dots[NR][M][32][32];
for (uint stripe = sg; stripe < 32; stripe += SG) {
  uint k = stripe * 256 + lane * 8;
  vec<float, 8> a[M];
  float sx[M] = {};
  for (uint m = 0; m < M; ++m) {
    a[m] = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + m * 8192 + k));
    for (int j = 0; j < 8; ++j)
      sx[m] += a[m][j];
  }
  for (uint r = 0; r < NR; ++r) {
    uint n = first + r;
    if (n >= N)
      continue;
    auto q = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
        reinterpret_cast<const device uchar *>(w) + n * 8192 + k));
    float s = sc[n * 128 + k / 64], b = bias[n * 128 + k / 64];
    for (uint m = 0; m < M; ++m) {
      float z = 0;
      for (int j = 0; j < 8; ++j)
        z += a[m][j] * q[j];
      dots[r][m][stripe][lane] = s * z + b * sx[m];
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = sg; i < M * NR; i += SG) {
  uint r = i / M, m = i % M, n = first + r;
  if (n >= N)
    continue;
  float p = 0;
  for (uint k = 0; k < 32; ++k)
    p += dots[r][m][k][lane];
  p = simd_sum(p);
  if (lane == 0) {
    bfloat scaled = bfloat(p) * bfloat(.25f);
    auto t = 1 / (1 + metal::precise::exp(metal::abs(scaled)));
    bfloat gate = scaled < 0 ? t : 1 - t;
    if constexpr (N == 256) {
      if (n < 4)
        injection[m * 4 + n] = 0;
    }
    if (n < 256)
      activated[m * 256 + n] = bfloat(scaled * gate);
    else
      injection[m * 4 + n - 256] = bfloat(gate * bfloat(2.0f));
  }
}
