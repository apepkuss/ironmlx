// An affine8 dot has 32 consecutive eight-value pieces per SIMD lane.
// Distribute the pieces across subgroups, then accumulate them in their
// original order before the lane reduction.
uint row = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
bool inj = row >= R;
uint r = inj ? row - R : row;
auto codes = reinterpret_cast<const device uchar *>(inj ? wi : wd) + r * K;
auto scale = (inj ? si : sd) + r * (K / 64);
auto zero = (inj ? bi : bd) + r * (K / 64);
threadgroup float partial[(K / 256) * 32];
for (uint strip = sg; strip < K / 256; strip += SG) {
  uint k = strip * 256 + lane * 8;
  auto a = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + k));
  auto b = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(codes + k));
  float sum = 0, dot = 0;
  for (uint j = 0; j < 8; ++j) {
    sum += a[j];
    dot += a[j] * b[j];
  }
  partial[strip * 32 + lane] = scale[k / 64] * dot + zero[k / 64] * sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float sum = 0;
  for (uint strip = 0; strip < K / 256; ++strip)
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
