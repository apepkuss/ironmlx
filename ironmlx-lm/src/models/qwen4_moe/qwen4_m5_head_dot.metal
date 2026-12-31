inline float head_row_dot(const device bfloat *x, const device uint *w, const device bfloat *sc,
                          const device bfloat *bias, uint row, uint lane) {
  float total = 0;
  for (uint tile = 0; tile < 8; ++tile) {
    uint k = tile * 256 + lane * 8, group = row * 32 + k / 64;
    auto vals = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + k));
    auto ptr = reinterpret_cast<const device uchar *>(w) + (row * 2048 + k) * 3 / 4;
    float dot = 0, sum = 0;
    for (uint i = 0; i < 2; ++i) {
      uint j = i * 4, b = i * 3;
      sum += vals[j] + vals[j + 1] + vals[j + 2] + vals[j + 3];
      dot += (ptr[b] & 63) * vals[j];
      dot += (ptr[b] & 192) * (vals[j + 1] / 64.f);
      dot += (ptr[b + 1] & 15) * (vals[j + 1] * 4.f);
      dot += (ptr[b + 1] & 240) * (vals[j + 2] / 16.f);
      dot += (ptr[b + 2] & 3) * (vals[j + 2] * 16.f);
      dot += (ptr[b + 2] & 252) * (vals[j + 3] / 4.f);
    }
    total += float(sc[group]) * dot + sum * float(bias[group]);
  }
  return simd_sum(total);
}
// The same row in the order of qwen4_m5_head_rows.metal, a group of 64 inputs
// to a lane: its products add up one after another, a slice of four groups on
// top of each other, and the eight slices in turn.
inline float head_window_dot(const device bfloat *x, const device uint *w, const device bfloat *sc,
                             const device bfloat *bias, uint row, uint lane) {
  const device bfloat *v = x + lane * 64;
  const device uchar *z =
      reinterpret_cast<const device uchar *>(w) + (row * 2048 + lane * 64) * 3 / 4;
  float dot = 0;
  float4 sums[4] = {float4(0), float4(0), float4(0), float4(0)};
  for (uint t = 0; t < 2; ++t) {
    for (uint i = 0; i < 8; ++i) {
      const float4 four = float4(*reinterpret_cast<const device bfloat4 *>(v + t * 32 + i * 4));
      const uint3 b = uint3(uchar3(*(const device packed_uchar3 *)(z + (t * 8 + i) * 3)));
      const float4 code = float4(uint4(b.x & 63, (b.x >> 6) | ((b.y & 15) << 2),
                                       (b.y >> 4) | ((b.z & 3) << 4), b.z >> 2));
      dot = fma(four.x, code.x, dot);
      dot = fma(four.y, code.y, dot);
      dot = fma(four.z, code.z, dot);
      dot = fma(four.w, code.w, dot);
    }
    for (uint i = 0; i < 4; ++i)
      sums[i] += float4(*reinterpret_cast<const device bfloat4 *>(v + t * 32 + i * 4)) +
                 float4(*reinterpret_cast<const device bfloat4 *>(v + t * 32 + i * 4 + 16));
  }
  float quarter[4];
  for (uint i = 0; i < 4; ++i)
    quarter[i] = sums[i].x + sums[i].y + sums[i].z + sums[i].w;
  const float sum = (quarter[0] + quarter[1]) + (quarter[2] + quarter[3]);
  const float scale = sc[row * 32 + lane], shift = bias[row * 32 + lane];
  float acc = 0;
  for (uint i = 0; i < 4; ++i) {
    const ushort g = ushort((lane & 7) * 4 + i);
    acc = fma(simd_shuffle(scale, g), simd_shuffle(dot, g),
              fma(simd_shuffle(shift, g), simd_shuffle(sum, g), acc));
  }
  float total = simd_broadcast(acc, 0);
  for (ushort s = 1; s < 8; ++s)
    total += simd_shuffle(acc, s);
  return total;
}
template <int WINDOW>
inline float head_dot(const device bfloat *x, const device uint *w, const device bfloat *sc,
                      const device bfloat *bias, uint row, uint lane) {
  return WINDOW ? head_window_dot(x, w, sc, bias, row, lane)
                : head_row_dot(x, w, sc, bias, row, lane);
}
