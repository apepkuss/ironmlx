#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// Affine products of a verification window on the M5 tensor units: R
// activation rows by 32 outputs per SIMD group, a 64-wide quantization group
// at a time. Weights of B bits, 4 or 8, are tiled [N / 32][K / 64][32][8 B bytes]
// and scale/bias pairs are [K / 64][N], or [K / 128][N] where two groups share
// a pair (`shift` 1); the pairs are BF16 or FP32. A pass spans 8, 16 or 32 rows and sums a row's
// products in the same order in each, so a row's bits do not depend on how
// many rows the pass holds.
//
// Of every 8x32 part of the product a lane owns one row and two runs of four
// columns: elements 0-3 and 8-11 of its cooperative tensor for the first
// eight rows, 4-7 and 12-15 for the next, and so on from element 16.
template <int R>
struct IronTile {
  float4 v[R / 8][2];
};
inline int iron_tile_row(uint lane) {
  return int(((lane >> 2) & 4) | ((lane >> 1) & 3));
}
inline int iron_tile_col(uint lane) {
  return int((((lane >> 2) & 2) | (lane & 1)) * 4);
}
template <int B>
struct IronFour {
  using type = ushort;
};
template <>
struct IronFour<8> {
  using type = uint;
};
#define IRON_UNROLL _Pragma("clang loop unroll(full)")
// The sums of group `g`'s activations for the lane's rows: the four lanes
// of a row each sum a quarter of the group.
template <int R>
inline float4 iron_tile_sums(const device bfloat *x, int K, int rows, int g, int row, int col) {
  float4 sum = float4(0);
  IRON_UNROLL for (int e = 0; e < R / 8; ++e)
    if (row + 8 * e < rows) {
      auto q = reinterpret_cast<const device bfloat4 *>(x + (row + 8 * e) * K + g * 64 + col * 4);
      float4 s = float4(q[0]) + float4(q[1]) + float4(q[2]) + float4(q[3]);
      sum[e] = s.x + s.y + s.z + s.w;
    }
  sum += simd_shuffle_xor(sum, 1);
  sum += simd_shuffle_xor(sum, 8);
  return sum;
}
// Adds a group's products `p` with codes, by its scales, and its rows' sums,
// by its biases. `pairs` are the group's from the lane's first column.
template <int R, typename P, typename C>
inline void iron_tile_add(
    thread IronTile<R> &acc, thread P &p, float4 sum, const device C *pairs) {
  IRON_UNROLL for (int f = 0; f < 2; ++f) {
    auto q = *reinterpret_cast<const device vec<C, 8> *>(pairs + 32 * f);
    float4 scale = float4(q[0], q[2], q[4], q[6]), bias = float4(q[1], q[3], q[5], q[7]);
    IRON_UNROLL for (int e = 0; e < R / 8; ++e) {
      const int i = (e / 2) * 16 + f * 8 + (e % 2) * 4;
      acc.v[e][f] = fma(
          scale, float4(p[i], p[i + 1], p[i + 2], p[i + 3]),
          fma(bias, float4(sum[e]), acc.v[e][f]));
    }
  }
}
// Sum over groups [g0, g1) of one 32-output tile; `x` holds `rows` rows of
// K. The units read the group's codes themselves: one op a group, about a
// microsecond each.
template <int R, typename X, typename C>
inline IronTile<R> iron_tile_units(
    X x, int K, int rows, const device uint *w, const device C *sb, int N, int tile, int g0,
    int g1, uint lane, int shift = 0) {
  constexpr auto desc = matmul2d_descriptor(
      R, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  const int KG = K / 64, row = iron_tile_row(lane), col = iron_tile_col(lane);
  auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      (device bfloat *)x, dextents<int32_t, 2>(K, rows));
  IronTile<R> acc;
  for (int e = 0; e < R / 8; ++e)
    acc.v[e][0] = acc.v[e][1] = float4(0);
  for (int g = g0; g < g1; ++g) {
    auto a = tA.slice(g * 64, 0);
    auto b = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar *)w + (int64_t)(tile * KG + g) * 1024, dextents<int32_t, 2>(64, 32));
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, P);
    iron_tile_add(
        acc, P, iron_tile_sums<R>((const device bfloat *)x, K, rows, g, row, col),
        sb + 2 * ((g >> shift) * N + tile * 32 + col));
  }
  return acc;
}
// The same sums, bit for bit, for at most 16 rows, with the operands in the
// lanes' registers: each lane reads its own codes and activations, and a
// group is two ops of 32 inputs that cost a few tenths of a microsecond
// together. Of a 16x32 op a lane fills rows y and y + 8 of the activations
// and, for the codes, outputs y + 8 a (a < 4); of both, inputs x to x + 3 and
// 16 on from them.
template <int R, int B, typename X, typename C>
inline IronTile<R> iron_tile_lanes(
    X x, int K, int rows, const device uint *w, const device C *sb, int N, int tile, int g0,
    int g1, uint lane, int shift = 0) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
  const int KG = K / 64, row = iron_tile_row(lane), col = iron_tile_col(lane);
  using Four = typename IronFour<B>::type;
  const device Four *code =
      (const device Four *)w + ((int64_t)tile * KG * 32 + row) * 16 + col / 4;
  const device bfloat *base = (const device bfloat *)x;
  // A row past the last is the last again: its products are dropped.
  const device bfloat *upper = base + (int64_t)min(row, rows - 1) * K;
  const device bfloat *lower = base + (int64_t)min(row + 8, rows - 1) * K;
  IronTile<R> acc;
  for (int e = 0; e < R / 8; ++e)
    acc.v[e][0] = acc.v[e][1] = float4(0);
  for (int g = g0; g < g1; ++g) {
    const device Four *z = code + (int64_t)g * 512;
    Four codes[16];
    IRON_UNROLL for (ushort a = 0; a < 4; ++a)
      IRON_UNROLL for (ushort i = 0; i < 4; ++i)
        codes[4 * a + i] = z[a * 128 + 4 * i];
    IRON_UNROLL for (ushort i = 0; i < 16; ++i)
      P[i] = 0;
    IRON_UNROLL for (ushort t = 0; t < 2; ++t) {
      IRON_UNROLL for (ushort a = 0; a < 4; ++a)
        IRON_UNROLL for (ushort h = 0; h < 2; ++h) {
          const Four four = codes[4 * a + 2 * t + h];
          const half4 value = half4(
              ushort4(four, four >> B, four >> (2 * B), four >> (3 * B)) & ushort4((1 << B) - 1));
          IRON_UNROLL for (ushort i = 0; i < 4; ++i)
            right[16 * h + 4 * a + i] = value[i];
        }
      const int k = g * 64 + t * 32 + col;
      const bfloat4 v0 = *reinterpret_cast<const device bfloat4 *>(upper + k);
      const bfloat4 v2 = *reinterpret_cast<const device bfloat4 *>(upper + k + 16);
      bfloat4 v1 = bfloat4(0), v3 = bfloat4(0);
      if (R > 8) {
        v1 = *reinterpret_cast<const device bfloat4 *>(lower + k);
        v3 = *reinterpret_cast<const device bfloat4 *>(lower + k + 16);
      }
      IRON_UNROLL for (ushort i = 0; i < 4; ++i) {
        left[i] = v0[i];
        left[4 + i] = v1[i];
        left[8 + i] = v2[i];
        left[12 + i] = v3[i];
      }
      op.run(left, right, P);
    }
    iron_tile_add(
        acc, P, iron_tile_sums<R>(base, K, rows, g, row, col),
        sb + 2 * ((g >> shift) * N + tile * 32 + col));
  }
  return acc;
}
// Through the lanes where a pass is narrow enough for them. The units take
// 4-bit codes alone: no pass of 8-bit ones is wider than 16 rows.
template <int R, int B, typename X, typename C>
inline IronTile<R> iron_tile(
    X x, int K, int rows, const device uint *w, const device C *sb, int N, int tile, int g0,
    int g1, uint lane, int shift = 0) {
  if (R <= 16 || B == 8)
    return iron_tile_lanes<R, B>(x, K, rows, w, sb, N, tile, g0, g1, lane, shift);
  return iron_tile_units<R>(x, K, rows, w, sb, N, tile, g0, g1, lane, shift);
}
