// Fold the shared affine projection, its scalar gate and the BF16 routed
// residual into the same output. Both projections accumulate in Q1 order.
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup * 4;
float partial[M][4] = {};
for (uint k = lane * 8; k < 512; k += 256) {
  for (uint m = 0; m < M; ++m) {
    const auto v = *reinterpret_cast<const device vec<bfloat, 8> *>(act + m * 512 + k);
    float sum = 0;
    for (uint j = 0; j < 8; ++j)
      sum += float(v[j]);
    for (uint r = 0; r < 4; ++r) {
      const uint offset = (row + r) * 512 + k;
      const auto codes = *reinterpret_cast<const device vec<uchar, 8> *>(
          reinterpret_cast<const device uchar *>(w) + offset);
      float dot = 0;
      for (uint j = 0; j < 8; ++j)
        dot += float(v[j]) * float(codes[j]);
      partial[m][r] += float(sc[offset / 128]) * dot + float(bias[offset / 128]) * sum;
    }
  }
}
for (uint m = 0; m < M; ++m)
  for (uint r = 0; r < 4; ++r) {
    const bfloat shared = bfloat(simd_sum(partial[m][r]));
    if (lane == 0) {
      uint i = m * 2048 + row + r;
      const bfloat weighted = bfloat(float(shared) * float(prob[m]));
      out[i] = bfloat(float(routed[i]) + float(weighted));
    }
  }
