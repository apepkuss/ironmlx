// One row is four 2048-wide hyper-connection streams.
const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup,
           sg = simdgroup_index_in_threadgroup;
threadgroup float partial[32], inv;
float v[8];
float sum = 0;
for (uint tile = 0; tile < 2; ++tile) {
  uint k = tile * 4096 + tid * 4;
  for (uint j = 0; j < 4; ++j) {
    float a = float(x[k + j]);
#if ALIGN_FINAL
    a += correction[k + j];
#endif
    v[tile * 4 + j] = a;
    sum += a * a;
  }
}
float subtotal = simd_sum(sum);
if (lane == 0)
  partial[sg] = subtotal;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float total = simd_sum(partial[lane]);
  if (lane == 0)
    inv = metal::precise::rsqrt(max(total / 8192.f, 1.e-12f));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float scale = inv, centered[8];
sum = 0;
for (uint tile = 0; tile < 2; ++tile) {
  uint k = tile * 4096 + tid * 4;
  for (uint j = 0; j < 4; ++j) {
    float a = v[tile * 4 + j] * scale;
#if ALIGN_FINAL
    y[k + j] = bfloat(.4f * original[k + j] + .6f * a);
#else
    normalized[k + j] = a;
    float dx = a - draft_mean[k + j];
    centered[tile * 4 + j] = dx;
    prior[k + j] = main_mean[k + j] + dx * slope[k + j];
    sum += dx * dx;
#endif
  }
}
#if !ALIGN_FINAL
{
  float sub = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0)
    partial[sg] = sub;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float total = simd_sum(partial[lane]);
    if (lane == 0)
      inv = metal::precise::rsqrt(max(total, 1.e-12f));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint tile = 0; tile < 2; ++tile)
    for (uint j = 0; j < 4; ++j)
      key[tile * 4096 + tid * 4 + j] = centered[tile * 4 + j] * inv;
}

#endif
