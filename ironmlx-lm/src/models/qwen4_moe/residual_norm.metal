// Stage the rounded residual in registers so the stream RMS observes the
// same BF16 multiply and add as a separately materialized branch update.
uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup,
     sg = simdgroup_index_in_threadgroup;
uint row = threadgroup_position_in_grid.y, token = row / 4, stream = row % 4;
uint col = tid * 4;
auto x = *reinterpret_cast<const device bfloat4 *>(residual + row * 2048 + col);
auto delta = *reinterpret_cast<const device bfloat4 *>(branch + token * 2048 + col);
auto value = bfloat4(x + bfloat4(delta * gate[row]));
float4 v = float4(value);
float ss = 0;
for (uint i = 0; i < 4; ++i)
  ss += v[i] * v[i];
ss = simd_sum(ss);
threadgroup float partial[16], inverse;
if (lane == 0)
  partial[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float total = simd_sum(lane < 16 ? partial[lane] : 0.f);
  if (lane == 0)
    inverse = metal::precise::rsqrt(total / 2048.f + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float4 g = *reinterpret_cast<const device float4 *>(gamma + stream * 2048 + col);
*reinterpret_cast<device bfloat4 *>(normalized + row * 2048 + col) = bfloat4((v * inverse) * g);
*reinterpret_cast<device bfloat4 *>(written + row * 2048 + col) = value;
