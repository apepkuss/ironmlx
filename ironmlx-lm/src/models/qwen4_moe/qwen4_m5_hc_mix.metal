uint lane = thread_index_in_simdgroup;
uint first = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * NR;
vec<float, 8> a[M];
float sum[M] = {};
for (uint m = 0; m < M; ++m) {
  a[m] = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + m * 256 + lane * 8));
  for (uint i = 0; i < 8; ++i)
    sum[m] += a[m][i];
}
for (uint r = 0; r < NR; ++r) {
  uint n = first + r;
  bfloat locked = 0;
  for (uint h = 0; h < 4; ++h) {
    uint row = h * 2048 + n;
    auto code = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
        reinterpret_cast<const device uchar *>(w) + row * 256 + lane * 8));
    float s = sc[row * 4 + lane / 8], b = bias[row * 4 + lane / 8];
    for (uint m = 0; m < M; ++m) {
      float dotprod = 0;
      for (uint j = 0; j < 8; ++j)
        dotprod += a[m][j] * code[j];
      bfloat raw = bfloat(simd_sum(s * dotprod + sum[m] * b));
      if (lane == h * M + m)
        locked = raw;
    }
  }
  bfloat contribution = 0;
  if (lane < 4 * M) {
    uint h = lane / M, m = lane % M;
    bfloat g = sig[as_type<ushort>(locked)];
    contribution = g * norm[m * 8192 + h * 2048 + n];
  }
  bfloat z = 0;
  for (uint j = 0; j < 4; ++j) {
    bfloat v =
        as_type<bfloat>(simd_shuffle(as_type<ushort>(contribution), ushort(j * M + lane % M)));
    z = bfloat(z + v);
  }
  if (lane < M)
    y[lane * 2048 + n] = z * bfloat(.25f);
}
