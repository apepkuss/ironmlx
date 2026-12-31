// The gated norm of a chunk's recurrence outputs, in the arithmetic of
// ironmlx_qwen4_gated_rms: one SIMD group for a block's rows of a value
// head, four of the head's 128 elements per lane. The scan leaves the
// outputs a block at a time, [value head][block][element][row of the block],
// so a lane reads four rows of an element at once.
constexpr int B = 16, D = 128, HV = 32;
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.y;
const uint block = threadgroup_position_in_grid.z;
const uint blocks = uint(y_shape[1]), T = uint(z_shape[1]);
const uint col = 4 * lane;
const device bfloat *from = y + ((size_t(head) * blocks + block) * D + col) * B;
const bfloat4 scale = *reinterpret_cast<const device bfloat4 *>(weight + col);
for (uint first = 0; first < B; first += 4) {
  float4 rows[4];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < 4; ++i)
    rows[i] = float4(*reinterpret_cast<const device bfloat4 *>(from + i * B + first));
  #pragma clang loop unroll(full)
  for (uint p = 0; p < 4; ++p) {
    const uint pos = block * B + first + p;
    if (pos >= T)
      break;
    float v[4], sum = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      v[i] = rows[i][p];
      sum += v[i] * v[i];
    }
    const float inverse = metal::precise::rsqrt(simd_sum(sum) / 128.0f + epsilon[0]);
    const size_t at = (size_t(pos) * HV + head) * D + col;
    const bfloat4 gate = *reinterpret_cast<const device bfloat4 *>(z + at);
    bfloat4 gated;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      const bfloat normalized = scale[i] * bfloat(v[i] * inverse);
      gated[i] = bfloat(float(normalized) * sig[as_type<ushort>(gate[i])]);
    }
    *reinterpret_cast<device bfloat4 *>(out + at) = gated;
  }
}
