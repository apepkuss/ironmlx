// One SIMD group represents both 32-lane halves of MLX's 64-thread
// softmax. Preserve its ordered four-value local sums and both SIMD sums.
uint lane = thread_index_in_simdgroup, token = thread_position_in_grid.x / 32;
float values[8], peak = -INFINITY;
for (uint halfrow = 0; halfrow < 2; ++halfrow)
  for (uint j = 0; j < 4; ++j) {
    uint p = halfrow * 4 + j;
    values[p] = float(logits[token * 256 + (halfrow * 32 + lane) * 4 + j]);
    peak = max(peak, values[p]);
  }
peak = simd_max(peak);
float sums[2] = {};
for (uint h = 0; h < 2; ++h)
  for (uint j = 0; j < 4; ++j) {
    uint p = h * 4 + j;
    values[p] = fast::exp(values[p] - peak);
    sums[h] += values[p];
  }
float inv = 1.f / (simd_sum(sums[0]) + simd_sum(sums[1]));
uint keys[8];
for (uint h = 0; h < 2; ++h)
  for (uint j = 0; j < 4; ++j) {
    uint p = h * 4 + j, id = (h * 32 + lane) * 4 + j;
    keys[p] = (uint(as_type<ushort>(bfloat(values[p] * inv))) << 8) | id;
  }
uint keep[8];
for (uint j = 0; j < 8; ++j) {
  uint best = 0;
  for (uint i = 0; i < 8; ++i)
    best = max(best, keys[i]);
  best = simd_max(best);
  keep[7 - j] = best;
  for (uint i = 0; i < 8; ++i)
    if (keys[i] == best)
      keys[i] = 0;
}
if (lane < 8) {
  bfloat total = 0;
  if constexpr (NORM)
    for (uint j = 0; j < 8; ++j)
      total = bfloat(total + as_type<bfloat>(ushort(keep[j] >> 8)));
  bfloat raw = as_type<bfloat>(ushort(keep[lane] >> 8));
  scores[token * 8 + lane] = NORM ? bfloat(raw / total) : raw;
  ids[token * 8 + lane] = keep[lane] & 255u;
}
