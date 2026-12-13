// One draft token sampled from a sampling row's candidate scores with the
// uniform its verification will draw: temperature, top-k with the ties at the
// cutoff kept, top-p and min-p, then the cumulative pick in token order, as
// the host samples the target's token. A draft only proposes, so
// single-precision weights are enough.
// params: 1 / temperature, top-p, min-p, the position of the row's uniform in
// `uniforms`, top-k.
const uint lane = thread_position_in_threadgroup.x;
const uint count = uint(logits_shape[2]);
const uint keep = clamp(uint(params[4]), 1u, min(count, uint(CAP)));
threadgroup atomic_uint histogram[256];
threadgroup atomic_uint kept;
threadgroup uint high, above, cutoff;
threadgroup uint slots[CAP];

// BF16 is the upper half of the same value in FP32, so the upper 16 bits of
// an order-preserving FP32 key order BF16 scores exactly (FP32 scores fall
// into 16-bit buckets). NaN sorts last.
#define SCORE_KEY(i, key)                                                      \
  {                                                                            \
    const float v = float(logits[i]);                                          \
    const uint b = as_type<uint>(v);                                           \
    key = isnan(v) ? 0u : (((b >> 31) != 0u ? ~b : (b | 0x80000000u)) >> 16);  \
  }

atomic_store_explicit(&histogram[lane], 0u, memory_order_relaxed);
if (lane == 0)
  atomic_store_explicit(&kept, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = lane; i < count; i += 256) {
  uint key;
  SCORE_KEY(i, key);
  atomic_fetch_add_explicit(&histogram[key >> 8], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) {
  uint seen = 0, bin = 255;
  for (;; --bin) {
    const uint here = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
    if (seen + here >= keep || bin == 0)
      break;
    seen += here;
  }
  high = bin;
  above = seen;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
atomic_store_explicit(&histogram[lane], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = lane; i < count; i += 256) {
  uint key;
  SCORE_KEY(i, key);
  if ((key >> 8) == high)
    atomic_fetch_add_explicit(&histogram[key & 255u], 1u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) {
  uint seen = above, bin = 255;
  for (;; --bin) {
    const uint here = atomic_load_explicit(&histogram[bin], memory_order_relaxed);
    if (seen + here >= keep || bin == 0)
      break;
    seen += here;
  }
  cutoff = (high << 8) | bin;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = lane; i < count; i += 256) {
  uint key;
  SCORE_KEY(i, key);
  if (key >= cutoff) {
    const uint slot = atomic_fetch_add_explicit(&kept, 1u, memory_order_relaxed);
    if (slot < uint(CAP))
      slots[slot] = i;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#undef SCORE_KEY
if (lane != 0)
  return;

// The kept candidates in token order.
const uint n = min(atomic_load_explicit(&kept, memory_order_relaxed), uint(CAP));
uint tokens[CAP];
float weights[CAP];
bool chosen[CAP];
float top = -INFINITY;
for (uint i = 0; i < n; ++i) {
  const uint id = ids[slots[i]];
  const float score = float(logits[slots[i]]);
  top = max(top, score);
  uint j = i;
  for (; j > 0 && tokens[j - 1] > id; --j) {
    tokens[j] = tokens[j - 1];
    weights[j] = weights[j - 1];
  }
  tokens[j] = id;
  weights[j] = score;
}
if (n == 0 || !(top > -INFINITY) || isinf(top)) {
  token[0] = n == 0 ? ids[0] : tokens[0];
  return;
}
float total = 0;
for (uint i = 0; i < n; ++i) {
  weights[i] = exp((weights[i] - top) * params[0]);
  total += weights[i];
}
// The nucleus takes candidates from the most likely down (the lower token
// first among equals) while the mass before each is below top-p; min-p is
// relative to the best candidate, whose weight is one.
const float nucleus = params[1] * total;
float mass = 0;
uint best = 0;
for (uint i = 0; i < n; ++i) {
  float before = 0;
  for (uint j = 0; j < n; ++j)
    if (weights[j] > weights[i] || (weights[j] == weights[i] && j < i))
      before += weights[j];
  chosen[i] = before < nucleus && weights[i] > 0 && weights[i] >= params[2];
  if (chosen[i])
    mass += weights[i];
  if (weights[i] > weights[best])
    best = i;
}
uint pick = best;
if (mass > 0) {
  const float threshold = float(uniforms[uint(params[3])]) * mass;
  float running = 0;
  for (uint i = 0; i < n; ++i) {
    if (!chosen[i])
      continue;
    running += weights[i];
    pick = i;
    if (running > threshold)
      break;
  }
}
token[0] = tokens[pick];
