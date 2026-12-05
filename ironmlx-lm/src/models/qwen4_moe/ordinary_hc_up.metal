// Each subgroup reduces four independent checkpoint rows. Accumulate the
// four stream contributions with the activation dtype of the reference graph.
uint n = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
auto a = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(act + lane * 8));
float sum = 0;
for (uint i = 0; i < 8; ++i)
  sum += a[i];
bfloat combined = 0;
for (uint h = 0; h < 4; ++h) {
  uint r = h * H + n, g = r * 4 + lane / 8;
  auto q = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
      reinterpret_cast<const device uchar *>(w) + r * 256 + lane * 8));
  float dot = 0;
  for (uint j = 0; j < 8; ++j)
    dot += a[j] * q[j];
  bfloat z = bfloat(simd_sum(float(sc[g]) * dot + sum * float(bias[g])));
  bfloat gate = sig[as_type<ushort>(z)];
  volatile bfloat contribution = norm[r] * gate;
  combined = bfloat(combined + contribution);
}
if (lane == 0)
  out[n] = combined * bfloat(.25f);
