uint h = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
bfloat4 v;
for (uint j = 0; j < 4; ++j) {
  uint channel = h * 128 + lane * 4 + j;
  float dot = 0.f;
  for (uint i = 0; i < 3; ++i) {
    bfloat x = history[i * 8192 + channel];
    dot = metal::fma(float(x), float(w[channel * 4 + i]), dot);
    if (i > 0)
      next_history[(i - 1) * 8192 + channel] = x;
  }
  next_history[2 * 8192 + channel] = proj[channel];
  dot = metal::fma(float(proj[channel]), float(w[channel * 4 + 3]), dot);
  bfloat z = bfloat(dot);
  v[j] = silu[as_type<ushort>(z)];
}
if (h < 32) {
  bfloat sum = 0;
  for (uint j = 0; j < 4; ++j) {
    volatile bfloat square = v[j] * v[j];
    sum = bfloat(sum + square);
  }
  bfloat inv = bfloat(metal::precise::rsqrt(float(bfloat(simd_sum(sum) + bfloat(1e-6f)))));
  for (uint j = 0; j < 4; ++j) {
    bfloat a = v[j] * inv;
    if (h < 16)
      q[h * 128 + lane * 4 + j] = a * bfloat(0.08838834764831845f);
    else
      k[(h - 16) * 128 + lane * 4 + j] = a;
  }
} else {
  for (uint j = 0; j < 4; ++j)
    value[(h - 32) * 128 + lane * 4 + j] = v[j];
  if (lane == 0) {
    uint hv = h - 32;
    bfloat a = proj[12320 + hv] + dt[hv];
    bfloat sp = a > bfloat(20.f) ? a : shim_logaddexp_bf16(bfloat(0), a);
    decay[hv] = metal::precise::exp(-metal::precise::exp(float(alog[hv])) * float(sp));
    beta[hv] = shim_sigmoid_bf16(proj[12288 + hv]);
  }
}
