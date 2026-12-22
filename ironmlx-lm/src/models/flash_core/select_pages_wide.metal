// Prefill page selection past the radix kernel's register window. The same
// cutoff search as select_pages.metal (MLX's stable top-k keeps the higher
// page indices at a tied cutoff), with keys read from device memory on each
// pass instead of held per lane, and winners compacted in logical page order
// one 256-page round at a time.
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
// The row's own position, or consecutive ones from the only one given.
const uint end = uint(start_shape[0] > 1 ? start[row] : start[0] + int(row)) + 1;
const uint valid = min(uint(scores_shape[2]), end / RATIO);
const uint keep = min(valid, 512u);
if (valid == 0) {
  selected[row * 512 + lane] = -1;
  selected[row * 512 + lane + 256] = -1;
  return;
}
const device float* values = scores + row * scores_strides[1];
const uint stride = scores_strides[2];
threadgroup atomic_uint histogram[256];
threadgroup uint digits[8], prefix, remaining, offsets[8], equal_skip, done;
if (lane == 0) {
  prefix = 0;
  remaining = keep;
  done = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint mask = 0;
for (int shift = 24; shift >= 0; shift -= 8) {
  atomic_store_explicit(&histogram[lane], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint want = prefix;
  for (uint p = lane; p < valid; p += 256) {
    const float v = values[p * stride];
    // Index scores are nonnegative. Sort NaNs after finite values, like MLX.
    const uint key = isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v));
    if ((key & mask) == want)
      atomic_fetch_add_explicit(&histogram[(key >> shift) & 255u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Scan bins from highest score down.
  const uint count = atomic_load_explicit(&histogram[255 - lane], memory_order_relaxed);
  const uint cumulative = simd_prefix_exclusive_sum(count);
  if ((lane & 31u) == 31)
    digits[sg] = cumulative + count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint prior = cumulative;
  for (uint g = 0; g < sg; ++g)
    prior += digits[g];
  const uint rank = remaining;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (prior < rank && prior + count >= rank) {
    prefix |= (255 - lane) << shift;
    remaining = rank - prior;
    if (shift == 0 || remaining == count) {
      equal_skip = count - remaining;
      done = 1;
    }
  }
  mask |= 255u << shift;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (done)
    break;
}
const uint cutoff = prefix, skip = equal_skip;
for (uint i = lane; i < 512u - keep; i += 256)
  selected[row * 512 + i] = -1;
uint ties = 0, dest = 512u - keep;
for (uint base = 0; base < valid; base += 256) {
  const uint p = base + lane;
  uint key = 0;
  if (p < valid) {
    const float v = values[p * stride];
    key = isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v));
  }
  const uint equal = (p < valid && key == cutoff) ? 1u : 0u;
  const uint equal_prefix = simd_prefix_exclusive_sum(equal);
  if ((lane & 31u) == 31)
    digits[sg] = equal_prefix + equal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tie_rank = ties + equal_prefix, round_ties = 0;
  for (uint g = 0; g < 8; ++g) {
    tie_rank += g < sg ? digits[g] : 0u;
    round_ties += digits[g];
  }
  const uint include = (p < valid && (key > cutoff || (equal && tie_rank >= skip))) ? 1u : 0u;
  const uint include_prefix = simd_prefix_exclusive_sum(include);
  if ((lane & 31u) == 31)
    offsets[sg] = include_prefix + include;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint slot = dest + include_prefix, round_winners = 0;
  for (uint g = 0; g < 8; ++g) {
    slot += g < sg ? offsets[g] : 0u;
    round_winners += offsets[g];
  }
  if (include)
    selected[row * 512 + slot] = int(p);
  ties += round_ties;
  dest += round_winners;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
