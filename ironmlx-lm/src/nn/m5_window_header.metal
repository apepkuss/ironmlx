#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// Affine4 products of a verification window on the M5 tensor units: eight
// activation rows by 32 outputs per SIMD group, one op per 64-wide
// quantization group. Weights are tiled [N / 32][K / 64][32][32 bytes] and
// scale/bias pairs are [K / 64][N]. The op always spans eight rows, so a
// row's bits do not depend on how many rows the window holds.
//
// Of the 8x32 product a lane owns one row and two runs of four columns,
// elements 0-3 and 8-11 of its cooperative tensor.
struct IronTile {
  float4 v[2];
};
inline int iron_tile_row(uint lane) {
  return int(((lane >> 2) & 4) | ((lane >> 1) & 3));
}
inline int iron_tile_col(uint lane) {
  return int((((lane >> 2) & 2) | (lane & 1)) * 4);
}
// Sum over groups [g0, g1) of one 32-output tile. `x` holds `rows` rows of K.
template <typename X>
inline IronTile iron_tile(
    X x, int K, int rows, const device uint *w, const device bfloat *sb, int N, int tile, int g0,
    int g1, uint lane) {
  constexpr auto desc = matmul2d_descriptor(
      8, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  const int KG = K / 64, row = iron_tile_row(lane), col = iron_tile_col(lane);
  auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      (device bfloat *)x, dextents<int32_t, 2>(K, rows));
  IronTile acc = {{float4(0), float4(0)}};
  for (int g = g0; g < g1; ++g) {
    auto a = tA.slice(g * 64, 0);
    auto b = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)w + (int64_t)(tile * KG + g) * 1024, dextents<int32_t, 2>(64, 32));
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    // The four lanes of a row each sum a quarter of its group.
    float sum = 0;
    if (row < rows) {
      auto q = reinterpret_cast<const device bfloat4 *>(x + row * K + g * 64 + col * 4);
      float4 s = float4(q[0]) + float4(q[1]) + float4(q[2]) + float4(q[3]);
      sum = s.x + s.y + s.z + s.w;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    for (int f = 0; f < 2; ++f) {
      auto q = *reinterpret_cast<const device vec<bfloat, 8> *>(
          sb + 2 * (g * N + tile * 32 + f * 16 + col));
      float4 p = float4(P[f * 8], P[f * 8 + 1], P[f * 8 + 2], P[f * 8 + 3]);
      float4 scale = float4(q[0], q[2], q[4], q[6]), bias = float4(q[1], q[3], q[5], q[7]);
      acc.v[f] = fma(scale, p, fma(bias, float4(sum), acc.v[f]));
    }
  }
  return acc;
}
