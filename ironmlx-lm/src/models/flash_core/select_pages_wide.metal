// Prefill page selection past the radix kernel's register window. The same
// cutoff search as select_pages.metal (MLX's stable top-k keeps the higher
// page indices at a tied cutoff), with keys read from device memory on each
// pass instead of held per lane, and winners compacted in logical page order
// one 256-page round at a time.
//
// `peaks` holds the best score of every 32 of a row's first `extent[0]`
// blocks. The 512th best peak is no more than the 512th best score, so only
// tiles whose peak reaches it can hold a selected page: the search reads
// those and the pages past the row's whole tiles, a small part of a long
// history.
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
constexpr uint TILE = 32, TILES = 8192;
auto key_at = [&](uint p) -> uint {
  const float v = values[p * stride];
  // Index scores are nonnegative. Sort NaNs after finite values, like MLX.
  return isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v));
};
threadgroup atomic_uint histogram[256];
threadgroup uint digits[8], prefix, remaining, offsets[8], equal_skip, done;
threadgroup uint open[TILES / 32];
threadgroup ushort list[TILES];
// The `rank` best of `count` keys: those above `prefix`, and the keys equal
// to it but the first `equal_skip` of them.
auto select = [&](uint count, uint rank, auto key) {
  if (lane == 0) {
    prefix = 0;
    remaining = rank;
    equal_skip = 0;
    done = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    atomic_store_explicit(&histogram[lane], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint want = prefix;
    for (uint i = lane; i < count; i += 256) {
      const uint k = key(i);
      if ((k & mask) == want)
        atomic_fetch_add_explicit(&histogram[(k >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scan bins from highest score down.
    const uint n = atomic_load_explicit(&histogram[255 - lane], memory_order_relaxed);
    const uint cumulative = simd_prefix_exclusive_sum(n);
    if ((lane & 31u) == 31)
      digits[sg] = cumulative + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prior = cumulative;
    for (uint g = 0; g < sg; ++g)
      prior += digits[g];
    const uint left = remaining;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (prior < left && prior + n >= left) {
      prefix |= (255 - lane) << shift;
      remaining = left - prior;
      if (shift == 0 || remaining == n) {
        equal_skip = n - remaining;
        done = 1;
      }
    }
    mask |= 255u << shift;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (done)
      break;
  }
};
// Whole tiles of the row's pages with a peak.
const uint tiles = min(min(valid, uint(extent[0])) / TILE, TILES);
auto peak_at = [&](uint t) -> uint { return peaks[row * extent[1] + t]; };
const bool bounded = tiles >= 512u;
if (bounded)
  select(tiles, 512u, peak_at);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint floor_key = bounded ? prefix : 0u;
// The tiles to read, in order.
uint mine = 0;
for (uint b = 0; b < 32; ++b) {
  const uint t = lane * 32 + b;
  mine |= uint(t < tiles && (!bounded || peak_at(t) >= floor_key)) << b;
}
open[lane] = mine;
uint before = simd_prefix_exclusive_sum(popcount(mine));
if ((lane & 31u) == 31)
  digits[sg] = before + popcount(mine);
threadgroup_barrier(mem_flags::mem_threadgroup);
uint kept = 0;
for (uint g = 0; g < 8; ++g) {
  before += g < sg ? digits[g] : 0u;
  kept += digits[g];
}
for (uint bits = mine; bits != 0; bits &= bits - 1)
  list[before++] = ushort(lane * 32 + ctz(bits));
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint listed = kept * TILE, loose = tiles * TILE, count = listed + valid - loose;
auto page_at = [&](uint i) -> uint {
  return i < listed ? uint(list[i / TILE]) * TILE + i % TILE : loose + (i - listed);
};
select(count, keep, [&](uint i) -> uint { return key_at(page_at(i)); });
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint cutoff = prefix, skip = equal_skip;
for (uint i = lane; i < 512u - keep; i += 256)
  selected[row * 512 + i] = -1;
uint ties = 0, dest = 512u - keep;
for (uint base = 0; base < count; base += 256) {
  const uint i = base + lane, p = i < count ? page_at(i) : 0u;
  const uint key = i < count ? key_at(p) : 0u;
  const uint equal = (i < count && key == cutoff) ? 1u : 0u;
  const uint equal_prefix = simd_prefix_exclusive_sum(equal);
  if ((lane & 31u) == 31)
    digits[sg] = equal_prefix + equal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint tie_rank = ties + equal_prefix, round_ties = 0;
  for (uint g = 0; g < 8; ++g) {
    tie_rank += g < sg ? digits[g] : 0u;
    round_ties += digits[g];
  }
  const uint include = (i < count && (key > cutoff || (equal && tie_rank >= skip))) ? 1u : 0u;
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
