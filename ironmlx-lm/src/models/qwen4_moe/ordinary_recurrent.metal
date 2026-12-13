// A subgroup owns one value row of the recurrent matrix. Four consecutive
// keys per lane preserve the reference dot-product reduction.
uint h = threadgroup_position_in_grid.z, r = thread_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint idx = (h * 128 + r) * 128 + lane * 4, ki = (h / 2) * 128 + lane * 4;
auto state = *reinterpret_cast<const device float4 *>(previous + idx);
auto key = float4(*reinterpret_cast<const device bfloat4 *>(k + ki));
auto query = float4(*reinterpret_cast<const device bfloat4 *>(q + ki));
state *= decay[h];
float dot = 0;
for (uint j = 0; j < 4; ++j)
  dot += state[j] * key[j];
float d = (float(value[h * 128 + r]) - simd_sum(dot)) * float(beta[h]);
dot = 0;
for (uint j = 0; j < 4; ++j) {
  state[j] += key[j] * d;
  dot += state[j] * query[j];
}
*reinterpret_cast<device float4 *>(next + idx) = state;
dot = simd_sum(dot);
if (lane == 0)
  y[h * 128 + r] = bfloat(dot);
