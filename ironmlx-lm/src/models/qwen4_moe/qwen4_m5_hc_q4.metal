// Q1 affine4 assigns 16 adjacent values to a lane. Distribute the
// 16 stripes across SIMD groups, then restore their original sum order.
uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
uint first = threadgroup_position_in_grid.x * NR;
threadgroup float dots[NR][M][16][32];
for (uint stripe = sg; stripe < 16; stripe += SG) {
  uint k = stripe * 512 + lane * 16;
  for (uint m = 0; m < M; ++m) {
    float4 a[4];
    float sx = 0;
    for (uint j = 0; j < 4; ++j) {
      float4 v = float4(*reinterpret_cast<const device bfloat4 *>(x + m * K + k + 4 * j));
      sx += v.x + v.y + v.z + v.w;
      a[j] = v * float4(1, 1.f / 16, 1.f / 256, 1.f / 4096);
    }
    for (uint r = 0; r < NR; ++r) {
      uint off = (first + r) * K + k;
      ushort4 codes = *reinterpret_cast<const device ushort4 *>(w + off / 8);
      float z = 0;
      for (uint j = 0; j < 4; ++j) {
        uint c = codes[j];
        z += a[j].x * (c & 15) + a[j].y * (c & 240) + a[j].z * (c & 3840) + a[j].w * (c & 61440);
      }
      dots[r][m][stripe][lane] = float(sc[off/G]) * z + float(bias[off/G]) * sx;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = sg; i < M * NR; i += SG) {
  uint r = i / M, m = i % M, n = first + r;
  float p = 0;
  for (uint k = 0; k < 16; ++k)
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
