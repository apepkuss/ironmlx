// Four adjacent outputs of one row per thread; each element's arithmetic is
// that of the op chain (BF16 sigmoid, product and running sum).
uint d = thread_position_in_grid.x * 4, m = thread_position_in_grid.y;
bfloat z[4] = {0, 0, 0, 0};
for (uint h = 0; h < 4; ++h) {
  uint k = (m * 4 + h) * 2048 + d;
  const bfloat4 gate = *reinterpret_cast<const device bfloat4 *>(gates + k);
  const bfloat4 normed = *reinterpret_cast<const device bfloat4 *>(norm + k);
  for (uint c = 0; c < 4; ++c) {
    bfloat v = gate[c];
    auto e = 1 / (1 + metal::precise::exp(metal::abs(v)));
    bfloat sig = v < 0 ? e : 1 - e;
    volatile bfloat p = sig * normed[c];
    z[c] = bfloat(z[c] + p);
  }
}
*reinterpret_cast<device bfloat4 *>(y + m * 2048 + d) =
    bfloat4(z[0], z[1], z[2], z[3]) * bfloat(0.25f);
