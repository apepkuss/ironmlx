// A prefill chunk's GDN preparation with the decode kernel's arithmetic:
// one SIMD group carries one head's 128 channels (four per lane, the
// convolution window in registers) down RB rows. Only the convolution
// state's tail, the last three input rows, is written back.
constexpr int C = 8192, KEEP = 3, HK = 16, HV = 32;
const uint lane = thread_index_in_simdgroup;
const int hd = int(threadgroup_position_in_grid.x);
const int S = int(qkv_shape[1]);
const int s0 = int(threadgroup_position_in_grid.y) * RB;
const int s1 = min(S, s0 + RB);
const uint c0 = hd * 128 + lane * 4;
bfloat4 taps[4];
for (int i = 0; i < 4; ++i)
  taps[i] = *reinterpret_cast<const device bfloat4 *>(w + (c0 + i) * 4);
// Convolution input row r: the state below KEEP, then this chunk's rows.
bfloat4 history[3];
for (int j = 0; j < 3; ++j) {
  const int r = s0 + j;
  history[j] = r < KEEP ? *reinterpret_cast<const device bfloat4 *>(state + r * C + c0)
                        : *reinterpret_cast<const device bfloat4 *>(qkv + (int64_t)(r - KEEP) * C + c0);
}
for (int s = s0; s < s1; ++s) {
  bfloat4 x4 = *reinterpret_cast<const device bfloat4 *>(qkv + (int64_t)s * C + c0);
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
  if (hd < 2 * HK) {
    const bool is_q = hd < HK;
    device bfloat *out =
        (is_q ? q : k) + (((int64_t)s * HK + (is_q ? hd : hd - HK)) * 128 + lane * 4);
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
      out[i] = is_q ? bfloat(normalized * bfloat(0.08838834764831845f)) : normalized;
    }
  } else {
    const int hv = hd - 2 * HK;
    device bfloat *out = (device bfloat *)v + ((int64_t)s * HV + hv) * 128 + lane * 4;
    for (int i = 0; i < 4; i++)
      out[i] = bfloat(vals[i]);
    if (lane == 0) {
      const bfloat x = a[s * HV + hv] + ((const device bfloat *)dt_bias)[hv];
      const bfloat safe = shim_logaddexp_bf16(bfloat(0), x);
      const bfloat sp = static_cast<float>(x) > 20.0f ? x : safe;
      const float neg =
          -metal::precise::exp(static_cast<float>(((const device bfloat *)a_log)[hv]));
      ((device float *)g)[s * HV + hv] = metal::precise::exp(neg * static_cast<float>(sp));
      ((device bfloat *)beta)[s * HV + hv] = static_cast<bfloat>(shim_sigmoid_bf16(b[s * HV + hv]));
    }
  }
}
if (s1 == S)
  for (int r = 0; r < KEEP; ++r) {
    const int src = S + r;
    *reinterpret_cast<device bfloat4 *>(tail + r * C + c0) =
        src < KEEP ? *reinterpret_cast<const device bfloat4 *>(state + src * C + c0)
                   : *reinterpret_cast<const device bfloat4 *>(qkv + (int64_t)(src - KEEP) * C + c0);
  }
