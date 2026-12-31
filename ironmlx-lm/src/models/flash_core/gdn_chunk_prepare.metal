// What a block of 16 rows of the gated-delta recurrence needs besides the
// state (see gdn_chunk_scan.metal), from the layer's input projection: one
// threadgroup for a key head's block. Its first SIMD group convolves and
// normalizes the block's keys and solves the head's first value head, its
// second the queries and the second value head; the values stay in the
// projection for the scan to convolve.
//
// With c_tj = g_(j+1) .. g_t, G_t = g_0 .. g_t and the unit lower triangle
// I + L, L_tj = beta_t c_tj (k_j . k_t), a row's update is
// d = (I + L)^-1 (beta r), r_t = v_t - G_t S_0 k_t. The scan takes
//   decay    [t]      G_t
//   updates  [j][t]   c_(B-1)t ((I + L)^-1)_tj beta_j: r times it is what
//                     row t adds to the state by the block's end
//   outputs  [j][t]   beta_j sum_i c_ti (k_i . q_t) ((I + L)^-1)_ij: r times
//                     it is what the block's updates add to output t
// as the high and low halves of 16-bit floats, each column scaled by a power
// of two (`units` holds the inverse), the block's keys and queries as 32
// rows, and the largest key element. Rows past the chunk's end decay nothing
// and update nothing: gate one, beta zero, keys and queries zero.
//
// The convolution, SiLU, norms and gates are those of the chunk preparation
// (qwen4_m5_gdn_prefill.metal), operation for operation.
constexpr int B = 16, D = 128, HV = 32, HK = 16, WIDTH = 8192, KEEP = 3;
const ushort lane = thread_index_in_simdgroup;
const ushort side = simdgroup_index_in_threadgroup;
const int hk = int(threadgroup_position_in_grid.z), hv = 2 * hk + int(side);
const int block = int(threadgroup_position_in_grid.y), t0 = block * B;
const int T = int(qkv_shape[1]), blocks = (T + B - 1) / B, padded = blocks * B;
const size_t at = size_t(hv) * blocks + block;
const ushort x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4, y = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
threadgroup float C[2][B * B], L[2][B * B], W[2][B * B], INV[2][B * B], BETA[2][B];
{
  // Row `lane`'s gates, then the decay from each earlier row's update to it.
  float gate = 1.0f, strength = 0.0f;
  if (lane < B && t0 + int(lane) < T) {
    const int s = t0 + int(lane);
    const bfloat sum = a[s * HV + hv] + ((const device bfloat *)dt_bias)[hv];
    const bfloat safe = shim_logaddexp_bf16(bfloat(0), sum);
    const bfloat sp = static_cast<float>(sum) > 20.0f ? sum : safe;
    const float neg = -metal::precise::exp(static_cast<float>(((const device bfloat *)a_log)[hv]));
    gate = metal::precise::exp(neg * static_cast<float>(sp));
    strength = float(static_cast<bfloat>(shim_sigmoid_bf16(b[s * HV + hv])));
  }
  float c = 1;
  for (int j = B - 1; j >= 0; --j) {
    const float before = simd_broadcast(gate, ushort(j));
    if (j <= int(lane) && lane < B) {
      C[side][lane * B + j] = c;
      c *= before;
    }
  }
  if (lane < B) {
    decay[size_t(hv) * padded + t0 + lane] = c;
    BETA[side][lane] = strength;
  }
}
device bfloat *block_rows = kq + (size_t(hk) * blocks + block) * 2 * B * D;
{
  // The lane's four channels of the head's keys or queries, a row at a time
  // with the convolution's window in registers.
  const uint c0 = uint(side == 0 ? HK + hk : hk) * D + lane * 4;
  bfloat4 taps[4];
  for (int i = 0; i < 4; ++i)
    taps[i] = *reinterpret_cast<const device bfloat4 *>(w + (c0 + i) * 4);
  // Convolution input row r: the state below KEEP, then the chunk's rows.
  bfloat4 history[3];
  for (int j = 0; j < 3; ++j) {
    const int r = t0 + j;
    history[j] = r < KEEP ? *reinterpret_cast<const device bfloat4 *>(conv + r * WIDTH + c0)
                          : *reinterpret_cast<const device bfloat4 *>(qkv + size_t(r - KEEP) * WIDTH + c0);
  }
  float most = 0;
  for (int t = 0; t < B; ++t) {
    const int s = t0 + t;
    bfloat4 row = bfloat4(bfloat(0.0f));
    if (s < T) {
      const bfloat4 x4 = *reinterpret_cast<const device bfloat4 *>(qkv + size_t(s) * WIDTH + c0);
      float vals[4];
      for (int i = 0; i < 4; ++i) {
        float acc = 0;
        for (int j = 0; j < 3; ++j)
          acc = metal::fma(float(history[j][i]), float(taps[i][j]), acc);
        acc = metal::fma(float(x4[i]), float(taps[i][3]), acc);
        vals[i] = float(silu[as_type<ushort>(bfloat(acc))]);
      }
      history[0] = history[1];
      history[1] = history[2];
      history[2] = x4;
      // MLX row_reduce_simple on 128 BF16 elements: four products and
      // additions per lane, then a BF16 SIMD sum.
      bfloat partial = 0;
      for (int i = 0; i < 4; ++i) {
        const bfloat value = bfloat(vals[i]);
        const bfloat square = value * value;
        partial = bfloat(partial + square);
      }
      const bfloat total = simd_sum(partial);
      const bfloat inverse = bfloat(metal::precise::rsqrt(float(bfloat(total + bfloat(1e-6f)))));
      for (int i = 0; i < 4; ++i) {
        const bfloat normalized = bfloat(vals[i]) * inverse;
        row[i] = side == 0 ? normalized : bfloat(normalized * bfloat(0.08838834764831845f));
      }
    }
    *reinterpret_cast<device bfloat4 *>(block_rows + (size_t(side) * B + t) * D + lane * 4) = row;
    const float4 size = abs(float4(row));
    most = max(most, max(max(size.x, size.y), max(size.z, size.w)));
  }
  most = simd_max(most);
  if (side == 0 && lane < 2)
    key_most[size_t(2 * hk + lane) * blocks + block] = most;
  // The chunk's last block leaves the convolution its last rows, the
  // values' channels too.
  if (block == blocks - 1) {
    const uint cv = uint(2 * HK + hv) * D + lane * 4;
    for (int r = 0; r < KEEP; ++r) {
      const int src = T + r;
      const device bfloat *from = src < KEEP ? conv + src * WIDTH : qkv + size_t(src - KEEP) * WIDTH;
      *reinterpret_cast<device bfloat4 *>(tail + r * WIDTH + c0) =
          *reinterpret_cast<const device bfloat4 *>(from + c0);
      *reinterpret_cast<device bfloat4 *>(tail + r * WIDTH + cv) =
          *reinterpret_cast<const device bfloat4 *>(from + cv);
    }
  }
}
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
constexpr auto cross = matmul2d_descriptor(
    16, B, D, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<cross, execution_simdgroup> op;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> rows;
rows keys(block_rows, dextents<int32_t, 2>(D, B));
rows queries(block_rows + B * D, dextents<int32_t, 2>(D, B));
auto kk = op.template get_destination_cooperative_tensor<rows, rows, float>();
auto kq_sums = op.template get_destination_cooperative_tensor<rows, rows, float>();
op.run(keys, keys, kk);
op.run(keys, queries, kq_sums);
// Element 4 r + i of a lane is k_j . k_t or k_j . q_t, j = y + 8 r, t = x + i.
for (int e = 0; e < 8; ++e) {
  const int j = y + 8 * (e >> 2), t = x + (e & 3);
  L[side][t * B + j] = j < t ? BETA[side][t] * C[side][t * B + j] * kk[e] : 0.0f;
  W[side][t * B + j] = j <= t ? C[side][t * B + j] * kq_sums[e] : 0.0f;
}
simdgroup_barrier(mem_flags::mem_threadgroup);
if (lane < B) {
  // Column `lane` of the inverse of I + L.
  float column[B];
  for (int t = 0; t < B; ++t) {
    float value = t == int(lane) ? 1.0f : 0.0f;
    for (int i = int(lane); i < t; ++i)
      value -= L[side][t * B + i] * column[i];
    column[t] = t < int(lane) ? 0.0f : value;
    INV[side][t * B + lane] = column[t];
  }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
{
  // Column t of both matrices, its even rows in lane t and its odd rows in
  // lane t + 16.
  const int t = int(lane & 15), odd = int(lane >> 4);
  const float last = C[side][(B - 1) * B + t];
  float update[B / 2], output[B / 2];
  float2 most = 0.0f;
  for (int n = 0; n < B / 2; ++n) {
    const int j = 2 * n + odd;
    const float strength = BETA[side][j];
    update[n] = last * INV[side][t * B + j] * strength;
    float sum = 0;
    for (int i = j; i <= t; ++i)
      sum += W[side][t * B + i] * INV[side][i * B + j];
    output[n] = strength * sum;
    most = max(most, abs(float2(update[n], output[n])));
  }
  most = max(most, simd_shuffle_xor(most, 16));
  float2 inverse;
  const float2 scale = iron_half_scale(most, inverse);
  if (odd == 0) {
    units[at * 2 * B + t] = inverse.x;
    units[at * 2 * B + B + t] = inverse.y;
  }
  for (int n = 0; n < B / 2; ++n) {
    const float2 value = float2(update[n], output[n]) * scale;
    const half2 high = half2(value), low = half2(value - float2(high));
    const size_t row = (at * B + 2 * n + odd) * 2 * B;
    high_parts[row + t] = high.x;
    high_parts[row + B + t] = high.y;
    low_parts[row + t] = low.x;
    low_parts[row + B + t] = low.y;
  }
}
