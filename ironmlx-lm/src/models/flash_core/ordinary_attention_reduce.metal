// Reproduce the native 32-lane second pass. Store each lane's eight
// channels together so the transposition needs no threadgroup barriers.
uint h = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
uint stripe = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
uint base = h * B;
float highest = -3.4028234663852886e38f;
for (uint b = lane; b < B; b += 32)
  highest = max(highest, maxs[base + b]);
highest = simd_max(highest);
float den = 0, values[8] = {};
for (uint b = lane; b < B; b += 32) {
  float factor = fast::exp(maxs[base + b] - highest);
  den += factor * sums[base + b];
  uint idx = (((h * (B / 32) + b / 32) * 32 + stripe) * 32 + lane) * 8;
  auto v = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(partials + idx));
  for (uint j = 0; j < 8; j++)
    values[j] += factor * v[j];
}
den = simd_sum(den);
for (uint j = 0; j < 8; j++) {
  bfloat value = bfloat(simd_sum(values[j]) / den);
  if (lane == 0) {
    uint d = stripe * 8 + j;
    bfloat z = gate[h * gate_strides[2] + d * gate_strides[3]];
    out[h * 256 + d] = value * sig[as_type<ushort>(z)];
  }
}
