// MLX reduces four adjacent float32 squares per lane. Rows up to 512
// elements use one SIMD group, including both stripes of a 256-wide head.
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.y;
uint outer = row / G;
size_t base = (row % G) * H * x_strides[x_ndim - 1];
for (int axis = x_ndim - 2; axis >= 0; --axis) {
  base += (outer % x_shape[axis]) * x_strides[axis];
  outer /= x_shape[axis];
}
constexpr int stripes = H / (THREADS * 4);
float4 values[stripes];
float sum = 0;
for (int stripe = 0; stripe < stripes; ++stripe) {
  const uint col = (stripe * THREADS + tid) * 4;
  for (uint i = 0; i < 4; ++i) {
    const float v = float(x[base + (col + i) * x_strides[x_ndim - 1]]);
    values[stripe][i] = v;
    sum += v * v;
  }
}
sum = simd_sum(sum);
threadgroup float partial[32], inverse;
if constexpr (THREADS > 32) {
  if (lane == 0)
    partial[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float total = simd_sum(lane < THREADS / 32 ? partial[lane] : 0.f);
    if (lane == 0)
      inverse = metal::precise::rsqrt(total / float(H) + eps[0]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
float scale;
if constexpr (THREADS > 32)
  scale = inverse;
else
  scale = metal::precise::rsqrt(sum / float(H) + eps[0]);
for (int stripe = 0; stripe < stripes; ++stripe) {
  const uint col = (stripe * THREADS + tid) * 4;
  float4 weight = *reinterpret_cast<const device float4 *>(gamma + (row % G) * H + col);
  *reinterpret_cast<device bfloat4 *>(y + row * H + col) =
      bfloat4((values[stripe] * scale) * weight);
}
