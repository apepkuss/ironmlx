// An affine4 dot has 16 consecutive sixteen-value pieces per SIMD lane.
// Distribute the pieces across subgroups, then accumulate them in their
// original order before the lane reduction.
uint row = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
bool inj = row >= R;
uint r = inj ? row - R : row;
auto codes = reinterpret_cast<const device uchar *>(inj ? wi : wd) + r * (K / 2);
auto scale = (inj ? si : sd) + r * (K / 64);
auto zero = (inj ? bi : bd) + r * (K / 64);
threadgroup float partial[(K / 512) * 32];
for (uint strip = sg; strip < K / 512; strip += SG) {
  uint k = strip * 512 + lane * 16;
  ushort4 q = *reinterpret_cast<const device ushort4 *>(codes + k / 2);
  float sum = 0, dot = 0;
  for (uint j = 0; j < 4; ++j) {
    float4 v = float4(*reinterpret_cast<const device bfloat4 *>(x + k + 4 * j));
    sum += v.x + v.y + v.z + v.w;
    float4 a = v * float4(1, 1.f / 16, 1.f / 256, 1.f / 4096);
    uint c = q[j];
    dot += a.x * (c & 15) + a.y * (c & 240) + a.z * (c & 3840) + a.w * (c & 61440);
  }
  partial[strip * 32 + lane] = float(scale[k / 64]) * dot + float(zero[k / 64]) * sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float sum = 0;
  for (uint strip = 0; strip < K / 512; ++strip)
    sum += partial[strip * 32 + lane];
  sum = simd_sum(sum);
  if (lane == 0) {
    bfloat v = bfloat(sum) * bfloat(.25f);
    bfloat gate = sig[as_type<ushort>(v)];
    if (inj)
      injection[r] = bfloat(2.f) * gate;
    else
      activated[r] = v * gate;
  }
}
