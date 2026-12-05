uint lane = thread_index_in_simdgroup, group = threadgroup_position_in_grid.y,
     t = threadgroup_position_in_grid.z;
bool query = group < 16, index = group >= 18;
uint head = query ? group : (index ? group - 18 : group - 16), width = index ? 128 : 256;
size_t base = query ? t * q_strides[1] + head * q_strides[2]
                    : (index ? t * ix_strides[1] + head * 128 * ix_strides[2]
                             : t * k_strides[1] + head * k_strides[2]);
auto src = query ? q : (index ? ix : k);
auto gamma = query ? gq : (index ? gi : gk);
auto dest = query ? oq : (index ? oi : okey);
auto freq = index ? fi : fq;
size_t stride = query ? q_strides[3] : (index ? ix_strides[2] : k_strides[3]);
float4 value[2];
float sum = 0.f;
for (uint b = 0; b < width / 128; ++b) {
  uint col = b * 128 + lane * 4;
  for (uint j = 0; j < 4; ++j) {
    float a = float(src[base + (col + j) * stride]);
    value[b][j] = a;
    sum += a * a;
  }
}
float inv = metal::precise::rsqrt(simd_sum(sum) / float(width) + eps[0]);
for (uint b = 0; b < width / 128; ++b) {
  uint col = b * 128 + lane * 4;
  float4 weights = *reinterpret_cast<const device float4 *>(gamma + col);
  float4 v = float4(bfloat4((value[b] * inv) * weights)), r = v;
  if (b == 0) {
    float4 pair = simd_shuffle_xor(v, 8);
    if (lane < 16)
      for (uint j = 0; j < 4; ++j) {
        uint d = (col + j) % 32, a = d % 3 == 1 ? 1 : (d % 3 == 2 && d / 3 < 10 ? 2 : 0);
        float angle = float(pos[a * pos_strides[0] + t * pos_strides[2]]) * freq[d];
        float c = metal::precise::cos(angle), s = metal::precise::sin(angle);
        r[j] = lane < 8 ? v[j] * c - pair[j] * s : v[j] * c + pair[j] * s;
      }
  }
  *reinterpret_cast<device bfloat4 *>(dest + (head * q_shape[1] + t) * width + col) = bfloat4(r);
}
