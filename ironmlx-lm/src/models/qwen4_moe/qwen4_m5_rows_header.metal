#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// Affine4 products of BM (8, 16 or 32) activation rows by 32 outputs per SIMD
// group on the M5 tensor units. Each step a lane rebuilds 32 inputs of its
// output's weights, code * scale + bias rounded to half, in threadgroup
// memory, and the unit multiplies the rows by that stage and adds into its
// own fp32 sums; the next step's codes load while it runs. A row's bits do
// not depend on BM or on the rows beside it.
//
// `x` holds `rows` rows of K; weight rows start at output `out`, scales and
// biases are [outputs][K / 64]; `stage` is the SIMD group's 32 * 32 halves.
// `done(i, row, column, sum)` runs for the lane's i-th element.
#define IRON_STAGE 1024
template <int BM, typename F>
inline void iron_staged(
    const device bfloat *x, int K, int rows, const device uint *w, const device bfloat *scales,
    const device bfloat *biases, int out, uint lane, threadgroup half *stage, F done) {
  constexpr auto desc = matmul2d_descriptor(
      BM, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  const int KG = K / 64, steps = K / 32;
  auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      (device bfloat *)x, dextents<int32_t, 2>(K, rows));
  auto b = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      stage, dextents<int32_t, 2>(32, 32));
  auto first = tA.slice(0, 0);
  auto P = op.template get_destination_cooperative_tensor<decltype(first), decltype(b), float>();
  for (ushort i = 0; i < P.get_capacity(); ++i)
    P[i] = 0;
  const device uint4 *codes =
      reinterpret_cast<const device uint4 *>(w + (int64_t)(out + int(lane)) * (K / 8));
  const int meta = (out + int(lane)) * KG;
  uint4 packed = codes[0];
  float scale = 0, bias = 0;
  threadgroup half4 *slot = reinterpret_cast<threadgroup half4 *>(stage + int(lane) * 32);
  for (int s = 0; s < steps; ++s) {
    if (!(s & 1)) {
      scale = float(scales[meta + s / 2]);
      bias = float(biases[meta + s / 2]);
    }
    for (int j = 0; j < 4; ++j) {
      const uint c = packed[j];
      slot[2 * j] = half4(fma(float4(uint4(c, c >> 4, c >> 8, c >> 12) & 15u), scale, bias));
      slot[2 * j + 1] =
          half4(fma(float4(uint4(c >> 16, c >> 20, c >> 24, c >> 28) & 15u), scale, bias));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1 < steps)
      packed = codes[s + 1];
    auto a = tA.slice(s * 32, 0);
    op.run(a, b, P);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (ushort i = 0; i < P.get_capacity(); ++i)
    if (P.is_valid_element(i)) {
      const auto at = P.get_multidimensional_index(i);
      done(int(i), int(at[1]), int(at[0]), float(P[i]));
    }
}
