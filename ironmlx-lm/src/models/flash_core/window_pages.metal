// The pages a window's rows attend, as bitmaps by class (page % 32): the 512
// best complete blocks before the row, the later of equal scores first, and
// its open block. `remap` gives a row its own column for each block past the
// common ones.
//
// `peaks` holds the best score of every 32 of the first common blocks. The 512th best
// peak is no more than the 512th best score, so only tiles whose peak reaches
// it can hold a selected block: the selection reads those and the blocks past
// the whole common tiles, a small part of a long history.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane, threads = threads_per_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint end = uint(ends[row]), valid = end / 4, words = extent[1], common = extent[0];
const uint extra = extent[2], width = scores_shape[2];
constexpr uint TILE = 32, TILES = 8192;
auto key_at = [&](uint p) -> uint {
  const uint column = p < common ? p : common + uint(max(remap[row * extra + p - common], 0));
  const float v = scores[row * width + column];
  // Index scores are nonnegative. Sort NaNs after finite values, like MLX.
  return isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v));
};
threadgroup atomic_uint histogram[256];
threadgroup uint prefix, remaining, skip, done, digits[32], from;
threadgroup uint open[TILES / 32];
threadgroup ushort list[TILES];
// The `rank` best of `count` keys: those above `prefix`, and the keys equal
// to it but the first `skip` of them.
auto select = [&](uint count, uint rank, auto key) {
  if (tid == 0) {
    prefix = 0;
    remaining = rank;
    skip = 0;
    done = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint mask = 0;
  for (int shift = 24; shift >= 0 && !done; shift -= 8) {
    if (tid < 256)
      atomic_store_explicit(&histogram[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint want = prefix;
    for (uint i = tid; i < count; i += threads) {
      const uint k = key(i);
      if ((k & mask) == want)
        atomic_fetch_add_explicit(&histogram[(k >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Scan bins from the highest score down.
    const bool bin = tid < 256;
    const uint n =
        bin ? atomic_load_explicit(&histogram[255 - min(tid, 255u)], memory_order_relaxed) : 0;
    uint prior = simd_prefix_exclusive_sum(n);
    if (bin && lane == 31)
      digits[sg] = prior + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < min(sg, 8u); ++g)
      prior += digits[g];
    const uint left = remaining;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bin && prior < left && prior + n >= left) {
      prefix |= (255 - tid) << shift;
      remaining = left - prior;
      if (shift == 0 || remaining == n) {
        skip = n - remaining;
        done = 1;
      }
    }
    mask |= 255u << shift;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};
const bool all = valid <= 512u;
// Whole tiles of common blocks before the row.
const uint tiles = min(min(min(common, valid), uint(extent[3])) / TILE, TILES);
auto peak_at = [&](uint t) -> uint { return peaks[row * extent[4] + t]; };
if (!all && tiles >= 512u)
  select(tiles, 512u, peak_at);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint floor_key = !all && tiles >= 512u ? prefix : 0u;
// The tiles to read, in order.
uint mine = 0;
if (tid < TILES / 32) {
  for (uint b = 0; b < 32; ++b) {
    const uint t = tid * 32 + b;
    mine |= uint(t < tiles && peak_at(t) >= floor_key) << b;
  }
  open[tid] = mine;
}
uint before = simd_prefix_exclusive_sum(popcount(mine));
if (lane == 31)
  digits[sg] = before + popcount(mine);
threadgroup_barrier(mem_flags::mem_threadgroup);
uint kept = 0;
for (uint g = 0; g < TILES / 1024; ++g) {
  before += g < sg ? digits[g] : 0u;
  kept += digits[g];
}
for (uint bits = mine; bits != 0; bits &= bits - 1)
  list[before++] = ushort(tid * 32 + ctz(bits));
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint listed = kept * TILE, loose = tiles * TILE;
auto page_at = [&](uint i) -> uint {
  return i < listed ? uint(list[i / TILE]) * TILE + i % TILE : loose + (i - listed);
};
if (!all)
  select(listed + valid - loose, 512u, [&](uint i) -> uint { return key_at(page_at(i)); });
threadgroup_barrier(mem_flags::mem_threadgroup);
// Ties at the cutoff: the first `skip` of them are out.
if (tid == 0) {
  uint tied = 0;
  if (!all)
    for (uint seen = 0; seen < skip; ++tied)
      seen += key_at(page_at(tied)) == prefix;
  from = all || skip == 0 ? 0u : page_at(tied);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < words * 32; i += threads) {
  uint bits = 0;
  // Bit b is a block of tile (i / 32) * 32 + b.
  const uint first = (i / 32) * 32;
  const uint read = first / 32 < TILES / 32 ? open[first / 32] : 0u;
  for (uint b = 0; b < 32; ++b) {
    const uint p = (first + b) * 32 + i % 32;
    if (p < valid) {
      if (all) {
        bits |= 1u << b;
      } else if (first + b >= tiles || ((read >> b) & 1u) != 0) {
        const uint key = key_at(p);
        bits |= uint(key > prefix || (key == prefix && p >= from)) << b;
      }
    } else if (p == valid && end % 4 != 0) {
      bits |= 1u << b;
    }
  }
  flags[row * words * 32 + i] = bits;
}
