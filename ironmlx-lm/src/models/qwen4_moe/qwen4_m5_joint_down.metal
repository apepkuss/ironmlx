// One SIMD group per route. After its Q1 dot, combine the eight experts in
// original slot order with BF16 rounding on each multiply and addition.
uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
uint token = threadgroup_position_in_grid.y, route = token * 8 + slot;
uint row = threadgroup_position_in_grid.x * 4;
threadgroup bfloat partial[9][4];
if (slot < 8) {
  uint expert = ids[route], k = lane * 16;
  float x[16], sum = 0;
  for (uint j = 0; j < 16; j += 4) {
    float4 v = float4(*reinterpret_cast<const device bfloat4 *>(act + route * 512 + k + j));
    sum += v.x + v.y + v.z + v.w;
    x[j] = v.x;
    x[j + 1] = v.y / 16.0f;
    x[j + 2] = v.z / 256.0f;
    x[j + 3] = v.w / 4096.0f;
  }

  for (uint r = 0; r < 4; ++r) {
    uint n = expert * 2048 + row + r;
    ushort4 code = *reinterpret_cast<const device ushort4 *>(w + n * 64 + k / 8);
    float tmp = 0;
    for (uint j = 0; j < 4; ++j) {
      uint c = code[j], i = 4 * j;
      tmp +=
          x[i] * (c & 15) + x[i + 1] * (c & 240) + x[i + 2] * (c & 3840) + x[i + 3] * (c & 61440);
    }
    uint group = n * 8 + k / 64;
    float z = simd_sum(float(s[group]) * tmp + sum * float(bias[group]));
    if (lane == 0)
      partial[slot][r] = bfloat(z) * scores[route];
  }
}
if (slot < 4) {
  float value = 0;
