// The pages a window's rows attend, as bitmaps by class (page % 32): the 512
// best complete blocks before the row, the later of equal scores first, and
// its open block. `remap` gives a row its own column for each block past the
// common ones.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane, threads = threads_per_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint end = uint(ends[row]), valid = end / 4, words = extent[1], common = extent[0];
const uint extra = extent[2], width = scores_shape[2];
auto key_at = [&](uint p) -> uint {
  const uint column = p < common ? p : common + uint(max(remap[row * extra + p - common], 0));
  const float v = scores[row * width + column];
  // Index scores are nonnegative. Sort NaNs after finite values, like MLX.
  return isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v));
};
threadgroup atomic_uint histogram[256];
threadgroup uint prefix, remaining, skip, done, digits[8];
const uint keep = min(valid, 512u);
if (tid == 0) {
  prefix = 0;
  remaining = keep;
  skip = 0;
  done = valid <= 512u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint mask = 0;
for (int shift = 24; shift >= 0 && !done; shift -= 8) {
  if (tid < 256)
    atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint want = prefix;
  for (uint p = tid; p < valid; p += threads) {
    const uint key = key_at(p);
    if ((key & mask) == want)
      atomic_fetch_add_explicit(&histogram[(key >> shift) & 255u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Scan bins from the highest score down.
  const bool bin = tid < 256;
  const uint count =
      bin ? atomic_load_explicit(&histogram[255 - min(tid, 255u)], memory_order_relaxed) : 0;
  uint prior = simd_prefix_exclusive_sum(count);
  if (bin && lane == 31)
    digits[sg] = prior + count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = 0; g < min(sg, 8u); ++g)
    prior += digits[g];
  const uint rank = remaining;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (bin && prior < rank && prior + count >= rank) {
    prefix |= (255 - tid) << shift;
    remaining = rank - prior;
    if (shift == 0 || remaining == count) {
      skip = count - remaining;
      done = 1;
    }
  }
  mask |= 255u << shift;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
// Ties at the cutoff: the first `skip` of them are out.
uint tied = 0;
if (skip != 0 && tid == 0)
  for (uint seen = 0; seen < skip; ++tied)
    seen += key_at(tied) == prefix;
threadgroup uint from;
if (tid == 0)
  from = tied;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < words * 32; i += threads) {
  uint bits = 0;
  for (uint b = 0; b < 32; ++b) {
    const uint p = ((i / 32) * 32 + b) * 32 + i % 32;
    if (p < valid) {
      const uint key = valid <= 512u ? 1u : key_at(p);
      bits |= uint(valid <= 512u || key > prefix || (key == prefix && p >= from)) << b;
    } else if (p == valid && end % 4 != 0) {
      bits |= 1u << b;
    }
  }
  flags[row * words * 32 + i] = bits;
}
