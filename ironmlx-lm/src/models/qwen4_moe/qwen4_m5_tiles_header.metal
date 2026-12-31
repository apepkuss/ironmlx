#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
// One expert's product with up to 16 rows on the M5 tensor units: a SIMD
// group sums 32 outputs over all K inputs. The operands are cooperative
// tensors the lanes fill themselves, so the rows need not be adjacent.
// Codes are [K / 64][STEP][32 bytes] and (scale, bias) pairs [K / 64][PAIRS].
// The sums run over the 64-input groups [g0, g1): a row's sum over a range
// does not depend on the rows that share the product.
// Eight-bit codes are [K / 64][STEP][64 bytes], with a pair for 128 inputs.
//
// Of the 16x32 product a lane owns two runs of four columns, 16 apart, in
// two rows, 8 apart: elements 4 * (2 * run + row).
inline ushort iron_lane_row(uint lane) {
  return ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
}
inline ushort iron_lane_col(uint lane) {
  return ((lane >> 3) & 1) * 8 + (lane & 1) * 4;
}
template <int BITS>
struct IronCodes {
  using type = ushort;
};
template <>
struct IronCodes<8> {
  using type = uint;
};
struct IronRows {
  float4 v[4];
};
template <int K, int STEP, int BITS = 4>
inline IronRows iron_expert(
    const device bfloat *row0, const device bfloat *row1, const device uint *codes,
    const device bfloat *pairs, int PAIRS, uint lane, int g0 = 0, int g1 = K / 64) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto sums =
      op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
  for (ushort i = 0; i < 16; ++i)
    sums[i] = 0;
  const ushort y = iron_lane_row(lane), x = iron_lane_col(lane);
  // Four codes.
  using Codes = typename IronCodes<BITS>::type;
  const device Codes *code = (const device Codes *)codes + y * 16 + x / 4;
  const device bfloat2 *pair = (const device bfloat2 *)pairs + y;
  row0 += x;
  row1 += x;
  struct Group {
    Codes codes[16];
    bfloat2 pairs[4];
  };
  auto read = [&](int g) {
    Group of;
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      of.pairs[j] = pair[g / (BITS / 4) * PAIRS + 8 * j];
      const device Codes *z = code + g * STEP * 16 + 8 * j * 16;
#pragma unroll
      for (ushort i = 0; i < 4; ++i)
        of.codes[4 * j + i] = z[4 * i];
    }
    return of;
  };
  // Memory bounds this loop: read a group ahead of the one it multiplies.
  Group next = read(g0);
  for (int g = g0; g < g1; ++g) {
    const Group now = next;
    if (g + 1 < g1)
      next = read(g + 1);
    // A code's bits are a half of code * 2^-24.
    const float4 scale =
        float4(now.pairs[0].x, now.pairs[1].x, now.pairs[2].x, now.pairs[3].x) * 0x1p24f;
    const float4 bias = float4(now.pairs[0].y, now.pairs[1].y, now.pairs[2].y, now.pairs[3].y);
#pragma unroll
    for (ushort t = 0; t < 2; ++t) {
#pragma unroll
      for (ushort j = 0; j < 4; ++j)
#pragma unroll
        for (ushort h = 0; h < 2; ++h) {
          const Codes c = now.codes[4 * j + 2 * t + h];
          const ushort4 bits =
              ushort4(c, c >> BITS, c >> (2 * BITS), c >> (3 * BITS)) & ushort4((1 << BITS) - 1);
          const half4 value =
              half4(fma(float4(as_type<half4>(bits)), float4(scale[j]), float4(bias[j])));
#pragma unroll
          for (ushort i = 0; i < 4; ++i)
            right[16 * h + 4 * j + i] = value[i];
        }
      const int k = g * 64 + t * 32;
      const bfloat4 v0 = *reinterpret_cast<const device bfloat4 *>(row0 + k);
      const bfloat4 v1 = *reinterpret_cast<const device bfloat4 *>(row1 + k);
      const bfloat4 v2 = *reinterpret_cast<const device bfloat4 *>(row0 + k + 16);
      const bfloat4 v3 = *reinterpret_cast<const device bfloat4 *>(row1 + k + 16);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        left[i] = v0[i];
        left[4 + i] = v1[i];
        left[8 + i] = v2[i];
        left[12 + i] = v3[i];
      }
      op.run(left, right, sums);
    }
  }
  IronRows out;
#pragma unroll
  for (ushort i = 0; i < 4; ++i)
    out.v[i] = float4(sums[4 * i], sums[4 * i + 1], sums[4 * i + 2], sums[4 * i + 3]);
  return out;
}
// A tile: its expert, its rows and up to 16 routes. A route is the token's
// eight slots in order; after all of them comes each token's shared expert.
struct IronTile {
  uint expert, rows;
  ushort route[16];
};
// The tile at slot `at` of a window of `rows` rows. A slot is a route, and
// holds the tile of up to 16 rows that share its expert when its row is the
// first of them, so the slots need no compaction: the others have no rows.
// The two slots after the routes hold the shared expert's rows.
inline IronTile iron_window_tile(const device uint *ids, uint rows, uint at) {
  const uint R = rows * 8;
  IronTile tile;
  tile.expert = 256;
  tile.rows = 0;
  if (at >= R) {
    const uint first = (at - R) * 16, count = rows > first ? min(rows - first, 16u) : 0;
    tile.rows = count;
    for (uint i = 0; i < 16; ++i)
      tile.route[i] = ushort(R + first + min(i, max(count, 1u) - 1));
    return tile;
  }
  const uint expert = ids[at];
  auto slot = [&](uint r) {
    const bool4 a = *reinterpret_cast<const device uint4 *>(ids + r * 8) == uint4(expert);
    const bool4 b = *reinterpret_cast<const device uint4 *>(ids + r * 8 + 4) == uint4(expert);
    return a.x ? 0 : a.y ? 1 : a.z ? 2 : a.w ? 3 : b.x ? 4 : b.y ? 5 : b.z ? 6 : b.w ? 7 : 8;
  };
  uint before = 0;
  for (uint r = 0; r < at / 8; ++r)
    before += slot(r) < 8;
  if (before % 16 != 0)
    return tile;
  uint count = 0;
  ushort list[16];
  for (uint r = at / 8; r < rows && count < 16; ++r) {
    const int s = slot(r);
    if (s < 8)
      list[count++] = ushort(r * 8 + s);
  }
  tile.expert = expert;
  tile.rows = count;
  for (uint i = 0; i < 16; ++i)
    tile.route[i] = list[min(i, count - 1)];
  return tile;
}
