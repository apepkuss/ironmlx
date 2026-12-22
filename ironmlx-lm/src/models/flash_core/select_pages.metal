// MLX's stable top-k keeps the higher page indices at a tied cutoff.
// Select the cutoff by radix, then compact its winners in logical page order.
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
// The row's own position, or consecutive ones from the only one given.
const uint end = uint(start_shape[0] > 1 ? start[row] : start[0] + int(row)) + 1;
const uint valid = min(uint(scores_shape[2]), end / RATIO);
const uint keep = min(valid, 512u);
if constexpr (CLASSES == 0) {
  if (lane == 0)
    flags[row] = 0;
}
if (valid == 0) {
  if (lane < 512)
    selected[row * 512 + lane] = -1;
  return;
}
const uint first = lane * ITEMS;
uint keys[ITEMS];
for (uint i = 0; i < ITEMS; ++i) {
  float v =
      (first + i < valid) ? scores[row * scores_strides[1] + (first + i) * scores_strides[2]] : 0.f;
  // Index scores are nonnegative. Sort NaNs after finite values, like MLX.
  keys[i] = isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v));
}
threadgroup atomic_uint histogram[256];
threadgroup uint digits[32], prefix, remaining, offsets[32], equal_skip, done;
if (lane == 0) {
  prefix = 0;
  remaining = keep;
  done = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint mask = 0;
for (int shift = 24; shift >= 0; shift -= 8) {
  if (lane < 256)
    atomic_store_explicit(&histogram[lane], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < ITEMS; ++i) {
    if (first + i < valid && (keys[i] & mask) == prefix)
      atomic_fetch_add_explicit(&histogram[(keys[i] >> shift) & 255u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Scan bins from highest score down.
  const uint count =
      lane < 256 ? atomic_load_explicit(&histogram[255 - lane], memory_order_relaxed) : 0u;
  const uint cumulative = simd_prefix_exclusive_sum(count);
  if ((lane & 31u) == 31 && lane < 256)
    digits[sg] = cumulative + count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint prior = cumulative;
  for (uint g = 0; g < sg && g < 8; ++g)
    prior += digits[g];
  const uint rank = remaining;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < 256 && prior < rank && prior + count >= rank) {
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
uint equal = 0, greater = 0;
for (uint i = 0; i < ITEMS && first + i < valid; ++i) {
  equal += keys[i] == prefix;
  greater += keys[i] > prefix;
}
const uint equal_prefix = simd_prefix_exclusive_sum(equal);
const uint greater_prefix = simd_prefix_exclusive_sum(greater);
if ((lane & 31u) == 31) {
  digits[sg] = equal_prefix + equal;
  offsets[sg] = greater_prefix + greater;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint ties = equal_prefix, winners = greater_prefix;
for (uint g = 0; g < sg; ++g) {
  ties += digits[g];
  winners += offsets[g];
}
uint dest = 512u - keep + winners + (ties > equal_skip ? ties - equal_skip : 0u);
if (lane < 512u - keep)
  selected[row * 512 + lane] = -1;
constexpr uint CAPACITY = CLASSES ? ((1024 * ITEMS + 31) / 32 + CLASSES) : 1;
threadgroup atomic_uint bits[CAPACITY];
uint span = 0;
if constexpr (CLASSES > 0) {
  span = (uint(start[0]) + scores_shape[1] + RATIO * CLASSES * 32 - 1) / (RATIO * CLASSES * 32) *
         CLASSES;
  for (uint i = lane; i < span; i += 1024)
    atomic_store_explicit(&bits[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint i = 0; i < ITEMS && first + i < valid; ++i) {
  bool include = keys[i] > prefix;
  if (keys[i] == prefix)
    include = ties++ >= equal_skip;
  if (include) {
    uint p = first + i;
    selected[row * 512 + dest++] = int(p);
    if constexpr (CLASSES > 0)
      atomic_fetch_or_explicit(&bits[(p / (32 * CLASSES)) * CLASSES + p % CLASSES],
                               1u << ((p / CLASSES) % 32), memory_order_relaxed);
  }
}

if constexpr (CLASSES > 0) {
  if (lane == 0 && end % RATIO) {
    uint p = valid;
    atomic_fetch_or_explicit(&bits[(p / (32 * CLASSES)) * CLASSES + p % CLASSES],
                             1u << ((p / CLASSES) % 32), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < span; i += 1024)
    flags[row * span + i] = atomic_load_explicit(&bits[i], memory_order_relaxed);
}
