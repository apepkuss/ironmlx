// The shared expert's gate: a one-output affine4 projection and its sigmoid.
const uint lane = thread_index_in_simdgroup, token = threadgroup_position_in_grid.x;
float r = 0;
for (uint k = lane * 16; k < 2048; k += 512) {
  auto code = *reinterpret_cast<const device ushort4 *>(w + k / 8);
  float dot = 0, sum = 0;
  for (uint j = 0; j < 4; ++j) {
    float4 v = float4(*reinterpret_cast<const device bfloat4 *>(x + token * 2048 + k + 4 * j));
    sum += v.x + v.y + v.z + v.w;
    v *= float4(1, 1.f / 16, 1.f / 256, 1.f / 4096);
    dot += v.x * (code[j] & 15) + v.y * (code[j] & 240) + v.z * (code[j] & 3840) +
           v.w * (code[j] & 61440);
  }
  r += float(s[k / 64]) * dot + float(b[k / 64]) * sum;
}
const bfloat z = bfloat(simd_sum(r));
const auto e = 1 / (1 + metal::precise::exp(metal::abs(z)));
if (lane == 0)
  prob[token] = z < 0 ? e : 1 - e;
