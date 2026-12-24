// Each subgroup reduces four independent checkpoint rows, one packed word
// per lane. Accumulate the four stream contributions with the activation
// dtype of the reference graph.
uint n = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
auto a = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(act + lane * 8));
float sum = 0;
for (uint i = 0; i < 8; i += 4) {
  sum += a[i] + a[i + 1] + a[i + 2] + a[i + 3];
  a[i + 1] /= 16.f;
  a[i + 2] /= 256.f;
  a[i + 3] /= 4096.f;
}
bfloat combined = 0;
for (uint h = 0; h < 4; ++h) {
  uint r = h * H + n, g = r * 4 + lane / 8;
  ushort2 q = *reinterpret_cast<const device ushort2 *>(w + r * 32 + lane);
  float dot = 0;
  for (uint j = 0; j < 8; j += 4) {
    uint c = q[j / 4];
    dot += a[j] * (c & 15) + a[j + 1] * (c & 240) + a[j + 2] * (c & 3840) +
        a[j + 3] * (c & 61440);
  }
  bfloat z = bfloat(simd_sum(float(sc[g]) * dot + sum * float(bias[g])));
  bfloat gate = sig[as_type<ushort>(z)];
  volatile bfloat contribution = norm[r] * gate;
  combined = bfloat(combined + contribution);
}
if (lane == 0)
  out[n] = combined * bfloat(.25f);
