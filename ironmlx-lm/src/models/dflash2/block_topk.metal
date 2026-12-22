// The K largest BF16 values of each row, largest first, the lower index of
// equal values first. A value among them lies in one of the K blocks with the
// largest maxima, so only those blocks are read again.
const uint N = x_shape[2], BLOCKS = (N + B - 1) / B;
const uint tid = thread_index_in_threadgroup, threads = threads_per_threadgroup.x;
const uint row = threadgroup_position_in_grid.x;
const device bfloat *values = x + row * N;
const device bfloat *top = maxima + row * BLOCKS;
threadgroup float best[32];
threadgroup uint where[32], chosen[K];
// Picks the next largest of `count` values after (last, at), in order.
float last = INFINITY;
uint at = 0;
for (uint k = 0; k < K; ++k) {
  float mine = -INFINITY;
  uint index = 0xFFFFFFFFu;
  for (uint i = tid; i < BLOCKS; i += threads) {
    float v = top[i];
    if ((v < last || (v == last && i > at)) && v > mine) {
      mine = v;
      index = i;
    }
  }
  float high = simd_max(mine);
  uint low = simd_min(mine == high ? index : 0xFFFFFFFFu);
  if (thread_index_in_simdgroup == 0) {
    best[simdgroup_index_in_threadgroup] = high;
    where[simdgroup_index_in_threadgroup] = low;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  last = -INFINITY;
  at = 0xFFFFFFFFu;
  for (uint s = 0; s < simdgroups_per_threadgroup; ++s)
    if (best[s] > last || (best[s] == last && where[s] < at)) {
      last = best[s];
      at = where[s];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0)
    chosen[k] = at;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
last = INFINITY;
at = 0;
for (uint k = 0; k < K; ++k) {
  float mine = -INFINITY;
  uint index = 0xFFFFFFFFu;
  for (uint i = tid; i < K * B; i += threads) {
    uint n = chosen[i / B] * B + i % B;
    if (n >= N)
      continue;
    float v = values[n];
    if ((v < last || (v == last && n > at)) && (v > mine || (v == mine && n < index))) {
      mine = v;
      index = n;
    }
  }
  float high = simd_max(mine);
  uint low = simd_min(mine == high ? index : 0xFFFFFFFFu);
  if (thread_index_in_simdgroup == 0) {
    best[simdgroup_index_in_threadgroup] = high;
    where[simdgroup_index_in_threadgroup] = low;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  last = -INFINITY;
  at = 0xFFFFFFFFu;
  for (uint s = 0; s < simdgroups_per_threadgroup; ++s)
    if (best[s] > last || (best[s] == last && where[s] < at)) {
      last = best[s];
      at = where[s];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0)
    ids[row * K + k] = at;
}
