// Prepare causal depthwise convolution and gates. The model applies its BF16 L2 norm to q/k.
constexpr int D = 128;
constexpr int KEEP = KS - 1;
const uint lane = thread_index_in_simdgroup;
const int hd = int(threadgroup_position_in_grid.y) * HEADS + simdgroup_index_in_threadgroup;
// One threadgroup row per request; each row's arithmetic is that of B=1.
const int b = int(threadgroup_position_in_grid.z);
const device bfloat *pr = proj + (int64_t)b * S * NP;
state += (int64_t)b * KEEP * C;
conv_input += (int64_t)b * (KEEP + S) * C;
const uint c0 = hd * 128 + lane * 4;
bfloat4 taps[4];
for (int i = 0; i < 4; ++i)
  taps[i] = *reinterpret_cast<const device bfloat4 *>(w + (c0 + i) * 4);
bfloat4 history[3];
for (int j = 0; j < 3; ++j) {
  history[j] = *reinterpret_cast<const device bfloat4 *>(state + j * C + c0);
  *reinterpret_cast<device bfloat4 *>(conv_input + j * C + c0) = history[j];
}
for (int s = 0; s < S; ++s) {
  bfloat4 x4 = *reinterpret_cast<const device bfloat4 *>(pr + s * NP + c0);
  *reinterpret_cast<device bfloat4 *>(conv_input + (s + 3) * C + c0) = x4;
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
        (is_q ? q : k) + (((int64_t)(b * S + s) * HK + (is_q ? hd : hd - HK)) * 128 + lane * 4);
    // Match MLX row_reduce_simple on 128 BF16 elements: four products and
    // additions per lane followed by a BF16 SIMD sum.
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
    device bfloat *out = (device bfloat *)v + ((int64_t)(b * S + s) * HV + hv) * D + lane * 4;
    for (int i = 0; i < 4; i++)
      out[i] = bfloat(vals[i]);
    if (lane == 0) {
      // The shim's exact gate chain.
      const device bfloat *row = pr + (int64_t)s * NP;
      const bfloat x = row[A_OFF + hv] + ((const device bfloat *)dt_bias)[hv];
      const bfloat safe = shim_logaddexp_bf16(bfloat(0), x);
      const bfloat sp = static_cast<float>(x) > 20.0f ? x : safe;
      const float neg =
          -metal::precise::exp(static_cast<float>(((const device bfloat *)a_log)[hv]));
      ((device float *)g)[(b * S + s) * HV + hv] =
          metal::precise::exp(neg * static_cast<float>(sp));
      ((device bfloat *)beta)[(b * S + s) * HV + hv] =
          static_cast<bfloat>(shim_sigmoid_bf16(row[B_OFF + hv]));
    }
  }
}
