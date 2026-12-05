uint i = thread_position_in_grid.x, m = i / 2048, d = i % 2048;
bfloat z = 0;
for (uint h = 0; h < 4; ++h) {
  uint k = (m * 4 + h) * 2048 + d;
  bfloat v = gates[k];
  auto e = 1 / (1 + metal::precise::exp(metal::abs(v)));
  bfloat sig = v < 0 ? e : 1 - e;
  volatile bfloat p = sig * norm[k];
  z = bfloat(z + p);
}
y[i] = z * bfloat(0.25f);
