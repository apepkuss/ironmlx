// x += w_post * rms(y), then n = w_next * rms(x): a sublayer's post norm, the
// residual sum and the norm the next sublayer reads, a threadgroup a row. The
// sums take the order of MLX's looped RMS norm (four elements a thread, a
// SIMD group's threads together, then the groups), so the bits are those of
// its norm, sum and norm.
constexpr uint READS = 4;
const uint lid = thread_position_in_threadgroup.x, lsize = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
const uint H = params[0];
const size_t at = size_t(threadgroup_position_in_grid.x) * H + lid * READS;
threadgroup float sums[32];
threadgroup float inverse[2];
float acc = 0;
for (uint r = 0; r < H; r += lsize * READS)
  for (uint i = 0; i < READS; ++i)
    if (r + lid * READS + i < H) {
      const float v = float(y[at + r + i]);
      acc += v * v;
    }
acc = simd_sum(acc);
if (group == 0)
  sums[lane] = 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0)
  sums[group] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group == 0) {
  acc = simd_sum(sums[lane]);
  if (lane == 0)
    inverse[0] = metal::precise::rsqrt(acc / H + as_type<float>(params[1]));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float post = inverse[0];
acc = 0;
for (uint r = 0; r < H; r += lsize * READS)
  for (uint i = 0; i < READS; ++i)
    if (r + lid * READS + i < H) {
      const float normed = w_post[lid * READS + r + i] * (float(y[at + r + i]) * post);
      const float v = x[at + r + i] + normed;
      stream[at + r + i] = v;
      acc += v * v;
    }
acc = simd_sum(acc);
if (group == 0)
  sums[lane] = 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0)
  sums[group] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (group == 0) {
  acc = simd_sum(sums[lane]);
  if (lane == 0)
    inverse[1] = metal::precise::rsqrt(acc / H + as_type<float>(params[2]));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float next = inverse[1];
for (uint r = 0; r < H; r += lsize * READS)
  for (uint i = 0; i < READS; ++i)
    if (r + lid * READS + i < H) {
      const float normed = w_post[lid * READS + r + i] * (float(y[at + r + i]) * post);
      const float v = x[at + r + i] + normed;
      normalized[at + r + i] = bfloat(w_next[lid * READS + r + i] * (v * next));
    }
