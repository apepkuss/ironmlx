// One SIMD group reads a token's four normalized streams and their gates
// once, for both the mixed branch input and the four injection rows. A lane
// owns four adjacent columns of each of 16 column blocks: stripe i holds
// stream i / 16, block i % 16. Each mixed element is the op chain's BF16
// sigmoid, product and running sum over the streams; each injection row
// keeps its lane's running sum over the 64 stripes, then a SIMD sum.
uint lane = thread_index_in_simdgroup, token = threadgroup_position_in_grid.y;
float val[4] = {0, 0, 0, 0};
bfloat z[16][4];
for (uint j = 0; j < 16; ++j)
  for (uint c = 0; c < 4; ++c)
    z[j][c] = 0;
for (uint i = 0; i < 64; ++i) {
  uint k = i * 128 + lane * 4;
  const bfloat4 normed = *reinterpret_cast<const device bfloat4 *>(norm + token * 8192 + k);
  const bfloat4 gate = *reinterpret_cast<const device bfloat4 *>(gates + token * 8192 + k);
  auto act = float4(normed);
  for (uint row = 0; row < 4; ++row) {
    auto code = float4(*reinterpret_cast<const device uchar4 *>(
        reinterpret_cast<const device uchar *>(w) + row * 8192 + k));
    float dot = 0, sx = 0;
    for (uint j = 0; j < 4; ++j) {
      dot += act[j] * code[j];
      sx += act[j];
    }
    volatile float part =
        float(sc[row * 128 + k / 64]) * dot + sx * float(bias[row * 128 + k / 64]);
    val[row] += part;
  }
  for (uint c = 0; c < 4; ++c) {
    bfloat v = gate[c];
    auto e = 1 / (1 + metal::precise::exp(metal::abs(v)));
    bfloat sig = v < 0 ? e : 1 - e;
    volatile bfloat p = sig * normed[c];
    z[i % 16][c] = bfloat(z[i % 16][c] + p);
  }
}
for (uint j = 0; j < 16; ++j)
  *reinterpret_cast<device bfloat4 *>(mixed + token * 2048 + j * 128 + lane * 4) =
      bfloat4(z[j][0], z[j][1], z[j][2], z[j][3]) * bfloat(0.25f);
for (uint row = 0; row < 4; ++row) {
  float total = simd_sum(val[row]);
  if (lane == 0) {
    bfloat v = bfloat(total) * bfloat(.25f);
    auto t = 1 / (1 + metal::precise::exp(metal::abs(v)));
    bfloat g = v < 0 ? t : 1 - t;
    injection[token * 4 + row] = g * bfloat(2.0f);
  }
}
