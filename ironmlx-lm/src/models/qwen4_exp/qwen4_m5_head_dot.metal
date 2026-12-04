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
