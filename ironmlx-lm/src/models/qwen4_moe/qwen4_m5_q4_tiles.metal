// Share a packed weight tile among the window's positions. Keep the
// affine4 Q1 reduction tree: 16 values per lane, 512 per SIMD stripe.
uint lane = thread_index_in_simdgroup;
uint first = thread_position_in_grid.x / 32 * NR;
float acc[M][NR] = {};
for (uint k = lane * 16; k < K; k += 512) {
  ushort4 codes[NR];
  float scale[NR], offset[NR];
  for (uint r = 0; r < NR; ++r) {
    uint pos = (first + r) * K + k;
    codes[r] = *reinterpret_cast<const device ushort4 *>(w + pos / 8);
    scale[r] = sc[pos / 64];
    offset[r] = bias[pos / 64];
  }
  for (uint m = 0; m < M; ++m) {
    float sum = 0, dot[NR] = {};
    for (uint i = 0; i < 4; ++i) {
      float4 v = float4(*reinterpret_cast<const device bfloat4 *>(x + m * K + k + i * 4));
      sum += v.x + v.y + v.z + v.w;
      v *= float4(1, 1.f / 16, 1.f / 256, 1.f / 4096);
      for (uint r = 0; r < NR; ++r) {
        uint c = codes[r][i];
        dot[r] += v.x * (c & 15) + v.y * (c & 240) + v.z * (c & 3840) + v.w * (c & 61440);
      }
    }
    for (uint r = 0; r < NR; ++r)
      acc[m][r] += scale[r] * dot[r] + offset[r] * sum;
  }
}
for (uint m = 0; m < M; ++m)
  for (uint r = 0; r < NR; ++r) {
    float y = simd_sum(acc[m][r]);
    if (lane == 0)
      out[m * N + first + r] = bfloat(y);
  }
