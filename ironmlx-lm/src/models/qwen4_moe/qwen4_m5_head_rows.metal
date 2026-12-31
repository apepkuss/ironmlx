// y = x W for up to 16 rows on the M5 tensor units, W a checkpoint's own
// [N, K] affine codes of BITS bits, 4 or 6, in groups of 64. A threadgroup
// sums 32 outputs, its SK SIMD groups a slice of the inputs each; the slices
// add up in order, so a row's bits do not depend on the others.
//
// Of a 16x32 op a lane fills rows `row` and `row` + 8 of the activations and
// outputs `row` + 8 a (a < 4) of the codes; of both, inputs `col` to `col` + 3
// and 16 on from them. Of the product it owns the same two rows, at outputs
// `col` to `col` + 3 and 16 on.
constexpr int KG = K / 64, BYTES = BITS / 2, STRIDE = K / 8 * BITS;
const uint lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup, tile = threadgroup_position_in_grid.x;
const int M = x_shape[0];
const int row = int(((lane >> 2) & 4) | ((lane >> 1) & 3));
const int col = int((((lane >> 2) & 2) | (lane & 1)) * 4);
constexpr auto desc = matmul2d_descriptor(
    16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
auto P = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
const device uchar *codes =
    (const device uchar *)w + (tile * 32 + row) * STRIDE + col / 4 * BYTES;
// A row past the last is the last again: its products are dropped.
const device bfloat *upper = x + min(row, M - 1) * K, *lower = x + min(row + 8, M - 1) * K;
const int first = tile * 32 + col;
float4 acc[2][2] = {{float4(0), float4(0)}, {float4(0), float4(0)}};
for (int g = sg * KG / SK; g < (sg + 1) * KG / SK; ++g) {
  const device uchar *z = codes + g * 16 * BYTES;
  uchar3 packed[16];
#pragma unroll
  for (ushort a = 0; a < 4; ++a)
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      const device uchar *four = z + a * 8 * STRIDE + 4 * i * BYTES;
      packed[4 * a + i] = BITS == 6 ? uchar3(*(const device packed_uchar3 *)four)
                                    : uchar3(*(const device uchar2 *)four, 0);
    }
#pragma unroll
  for (ushort i = 0; i < 16; ++i)
    P[i] = 0;
  float4 s0 = 0, s1 = 0;
#pragma unroll
  for (ushort t = 0; t < 2; ++t) {
#pragma unroll
    for (ushort a = 0; a < 4; ++a)
#pragma unroll
      for (ushort h = 0; h < 2; ++h) {
        const ushort3 b = ushort3(packed[4 * a + 2 * t + h]);
        const half4 v = BITS == 6 ? half4(ushort4(b.x & 63, (b.x >> 6) | ((b.y & 15) << 2),
                                                  (b.y >> 4) | ((b.z & 3) << 4), b.z >> 2))
                                  : half4(ushort4(b.x & 15, b.x >> 4, b.y & 15, b.y >> 4));
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
          right[16 * h + 4 * a + i] = v[i];
      }
    const int k = g * 64 + t * 32 + col;
    const bfloat4 v0 = *(const device bfloat4 *)(upper + k);
    const bfloat4 v1 = *(const device bfloat4 *)(lower + k);
    const bfloat4 v2 = *(const device bfloat4 *)(upper + k + 16);
    const bfloat4 v3 = *(const device bfloat4 *)(lower + k + 16);
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      left[i] = v0[i];
      left[4 + i] = v1[i];
      left[8 + i] = v2[i];
      left[12 + i] = v3[i];
    }
    s0 += float4(v0) + float4(v2);
    s1 += float4(v1) + float4(v3);
    op.run(left, right, P);
  }
  // The four lanes of a row each summed a quarter of its group.
  float2 sum = float2(s0.x + s0.y + s0.z + s0.w, s1.x + s1.y + s1.z + s1.w);
  sum += simd_shuffle_xor(sum, 1);
  sum += simd_shuffle_xor(sum, 8);
#pragma unroll
  for (ushort f = 0; f < 2; ++f) {
    float4 scale, shift;
#pragma unroll
    for (ushort i = 0; i < 4; ++i) {
      const int at = (first + 16 * f + i) * KG + g;
      scale[i] = sc[at];
      shift[i] = bias[at];
    }
#pragma unroll
    for (ushort e = 0; e < 2; ++e) {
      const ushort i = f * 8 + e * 4;
      acc[e][f] = fma(scale, float4(P[i], P[i + 1], P[i + 2], P[i + 3]),
                      fma(shift, float4(sum[e]), acc[e][f]));
    }
  }
}
threadgroup float4 part[SK * 128];
for (int e = 0; e < 2; ++e)
  for (int f = 0; f < 2; ++f)
    part[(sg * 4 + e * 2 + f) * 32 + lane] = acc[e][f];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0)
  for (int e = 0; e < 2; ++e)
    if (row + 8 * e < M)
      for (int f = 0; f < 2; ++f) {
        float4 total = acc[e][f];
        for (int s = 1; s < SK; ++s)
          total += part[(s * 4 + e * 2 + f) * 32 + lane];
        *(device bfloat4 *)(y + (row + 8 * e) * N + first + 16 * f) = bfloat4(total);
      }
