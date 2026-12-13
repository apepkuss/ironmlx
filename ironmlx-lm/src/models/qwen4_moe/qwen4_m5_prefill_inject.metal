// One SIMD group reads a token's four normalized streams once and carries
// the four injection rows; every row keeps its lane's running sum over the
// 64 stripes, then a SIMD sum.
uint lane = thread_index_in_simdgroup, token = threadgroup_position_in_grid.y;
float val[4] = {0, 0, 0, 0};
for (uint i = 0; i < 64; ++i) {
  uint k = i * 128 + lane * 4;
  auto act = float4(*reinterpret_cast<const device bfloat4 *>(x + token * 8192 + k));
  for (uint row = 0; row < 4; ++row) {
    auto code = float4(*reinterpret_cast<const device uchar4 *>(
        reinterpret_cast<const device uchar *>(w) + row * 8192 + k));
    float z = 0, sx = 0;
    for (uint j = 0; j < 4; ++j) {
      z += act[j] * code[j];
      sx += act[j];
    }
    volatile float part =
        float(sc[row * 128 + k / 64]) * z + sx * float(bias[row * 128 + k / 64]);
    val[row] += part;
  }
}
for (uint row = 0; row < 4; ++row) {
  float total = simd_sum(val[row]);
  if (lane == 0) {
    bfloat v = bfloat(total) * bfloat(.25f);
    auto t = 1 / (1 + metal::precise::exp(metal::abs(v)));
    bfloat g = v < 0 ? t : 1 - t;
    y[token * 4 + row] = g * bfloat(2.0f);
  }
}
