const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup * 4;
float results[M][4] = {};
for (uint base = 0; base < K; base += 256) {
  uint k = base + lane * 8;
  float v[M][8], sum[M] = {};
  for (uint m = 0; m < M; ++m) {
    for (uint i = 0; i < 8; ++i)
      v[m][i] = x[m * K + k + i];
    if constexpr (BITS == 6) {
      for (uint i = 0; i < 8; i += 4) {
        sum[m] += v[m][i] + v[m][i + 1] + v[m][i + 2] + v[m][i + 3];
        v[m][i + 1] /= 64.0f;
        v[m][i + 2] /= 16.0f;
        v[m][i + 3] /= 4.0f;
      }
    } else {
      for (uint i = 0; i < 8; ++i)
        sum[m] += v[m][i];
    }
  }
  for (uint r = 0; r < 4; ++r) {
    uint n = row + r;
    const device uchar *codes = reinterpret_cast<const device uchar *>(w) + (n * K + k) / 8 * BITS;
    uint group = n * (K / G) + k / G;
    float a = sc[group], b = bias[group];
    uchar weights[BITS];
    for (uint i = 0; i < BITS; ++i)
      weights[i] = codes[i];
    for (uint m = 0; m < M; ++m) {
      float tmp = 0;
      if constexpr (BITS == 8) {
        for (uint i = 0; i < 8; ++i)
          tmp += v[m][i] * weights[i];
      } else {
        for (uint i = 0; i < 2; ++i) {
          uint j = i * 4, t = i * 3;
          tmp += (weights[t] & 63) * v[m][j];
          tmp += (weights[t] & 192) * v[m][j + 1];
          tmp += (weights[t + 1] & 15) * (v[m][j + 1] * 256.0f);
          tmp += (weights[t + 1] & 240) * v[m][j + 2];
          tmp += (weights[t + 2] & 3) * (v[m][j + 2] * 256.0f);
          tmp += (weights[t + 2] & 252) * v[m][j + 3];
        }
      }
      results[m][r] += a * tmp + sum[m] * b;
    }
  }
}
for (uint m = 0; m < M; ++m)
  for (uint r = 0; r < 4; ++r) {
    float val = simd_sum(results[m][r]);
    if (lane == 0)
      y[m * N + row + r] = bfloat(val);
  }
