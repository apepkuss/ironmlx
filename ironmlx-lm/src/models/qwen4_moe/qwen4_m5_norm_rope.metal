// One SIMD group owns one head at one position. Keep the BF16 rounding
// between RMS normalization and rotation, as in the checkpoint graph.
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.y;
const uint token = threadgroup_position_in_grid.z;
const size_t base = token * RATIO * x_strides[1] + head * x_strides[2];
const size_t out_base = (head * (x_shape[1] / RATIO) + token) * H;
float4 v[H / 128];
float sum = 0.f;
for (uint stripe = 0; stripe < H / 128; ++stripe) {
  for (uint i = 0; i < 4; ++i) {
    const uint d = stripe * 128 + lane * 4 + i;
    float component = float(x[base + d * x_strides[3]]);
    if constexpr (RATIO > 1) {
      for (uint j = 1; j < RATIO; ++j)
        component += float(x[base + j * x_strides[1] + d * x_strides[3]]);
      component = float(bfloat(component / float(RATIO)));
    }
    v[stripe][i] = component;
    sum += v[stripe][i] * v[stripe][i];
  }
}
const float inv = metal::precise::rsqrt(simd_sum(sum) / float(H) + eps[0]);
for (uint stripe = 0; stripe < H / 128; ++stripe) {
  const uint col = stripe * 128 + lane * 4;
  const float4 weight = *reinterpret_cast<const device float4 *>(gamma + col);
  const float4 value = float4(bfloat4((v[stripe] * inv) * weight));
  float4 result = value;
  if (stripe == 0) {
    const float4 pair = simd_shuffle_xor(value, 8);
    if (lane < 16) {
      for (uint i = 0; i < 4; ++i) {
        const uint d = (col + i) % 32;
        const uint axis = d % 3 == 1 && d / 3 < HEIGHT ? 1 : (d % 3 == 2 && d / 3 < WIDTH ? 2 : 0);
        const float angle = float(pos[axis * pos_strides[0] + token * pos_strides[2]]) * freq[d];
        const float c = metal::precise::cos(angle), s = metal::precise::sin(angle);
        result[i] = lane < 8 ? value[i] * c - pair[i] * s : value[i] * c + pair[i] * s;
      }
    }
  }
  *reinterpret_cast<device bfloat4 *>(y + out_base + col) = bfloat4(result);
}
