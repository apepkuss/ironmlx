// The n-gram branch of one token and stream: RMS-normed keys and queries, the
// signed square root of their scaled dot product as a sigmoid gate on the
// values, and the gated values normed for the convolution. Norms sum squares
// as grouped_rms.metal does; every other step rounds to BF16.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint col = thread_index_in_threadgroup * 4;
const uint token = threadgroup_position_in_grid.y / 4, stream = threadgroup_position_in_grid.y % 4;
const uint at = (token * 4 + stream) * 2048 + col, weight = stream * 2048 + col;
const float4 k = float4(*reinterpret_cast<const device bfloat4 *>(keys + at));
const float4 q = float4(*reinterpret_cast<const device bfloat4 *>(hidden + at));
threadgroup float partial[2][16], total[2];
#define IRON_SUM(SLOT, VALUE)                                                                      \
  {                                                                                                \
    const float z = simd_sum(VALUE);                                                               \
    if (lane == 0)                                                                                 \
      partial[SLOT][sg] = z;                                                                       \
  }
#define IRON_TOTAL(SLOTS)                                                                          \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                                 \
  if (sg == 0)                                                                                     \
    for (uint i = 0; i < SLOTS; ++i) {                                                             \
      const float z = simd_sum(lane < 16 ? partial[i][lane] : 0.f);                                \
      if (lane == 0)                                                                               \
        total[i] = z;                                                                              \
    }                                                                                              \
  threadgroup_barrier(mem_flags::mem_threadgroup);
auto squares = [](float4 v) {
  float z = 0;
  for (uint i = 0; i < 4; ++i)
    z += v[i] * v[i];
  return z;
};
IRON_SUM(0, squares(k))
IRON_SUM(1, squares(q))
IRON_TOTAL(2)
const float4 gk = *reinterpret_cast<const device float4 *>(key_norm + weight);
const float4 gq = *reinterpret_cast<const device float4 *>(query_norm + weight);
const bfloat4 kn = bfloat4((k * metal::precise::rsqrt(total[0] / 2048.f + eps[0])) * gk);
const bfloat4 qn = bfloat4((q * metal::precise::rsqrt(total[1] / 2048.f + eps[0])) * gq);
const float4 dots = float4(bfloat4(kn * qn));
threadgroup_barrier(mem_flags::mem_threadgroup);
IRON_SUM(0, dots.x + dots.y + dots.z + dots.w)
IRON_TOTAL(1)
const bfloat scaled = bfloat(bfloat(total[0]) / bfloat(45.254833995939045f));
const bfloat root = metal::sqrt(metal::max(metal::abs(scaled), bfloat(1e-6f)));
const bfloat logit = scaled < 0 ? -root : scaled > 0 ? root : bfloat(0);
const auto e = 1 / (1 + metal::precise::exp(metal::abs(logit)));
const bfloat gate = logit < 0 ? e : 1 - e;
const bfloat4 value =
    bfloat4(gate * *reinterpret_cast<const device bfloat4 *>(values + token * 2048 + col));
threadgroup_barrier(mem_flags::mem_threadgroup);
IRON_SUM(0, squares(float4(value)))
IRON_TOTAL(1)
const float4 gc = *reinterpret_cast<const device float4 *>(conv_norm + weight);
*reinterpret_cast<device bfloat4 *>(gated + at) = value;
*reinterpret_cast<device bfloat4 *>(normed + at) =
    bfloat4((float4(value) * metal::precise::rsqrt(total[0] / 2048.f + eps[0])) * gc);
