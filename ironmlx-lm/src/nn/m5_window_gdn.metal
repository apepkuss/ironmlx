// The gated-delta recurrence of one or more requests' verification windows,
// from the projected rows to the output projection's input. A threadgroup
// takes one value head of one request: its rows' convolutions, norms and
// gates, the kept rows of the request's last window into its state, then
// the rows of the tree, each from its parent's state.
//
// With S the state before a row, g its decay and k, q, v, beta its inputs:
//   delta = (v - g (S k)) beta,  output = g (S q) + delta (k . q),
//   and the state after it is g S + delta k'.
// A row that no other follows leaves the state as it was.
constexpr int C = 8192, NP = 12352, Z_OFF = 8192, B_OFF = 12288, A_OFF = 12320;
constexpr int HK = 16, HV = 32, D = 128, SG = 16;
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
const int hv = int(threadgroup_position_in_grid.y), hk = hv / 2;
const int request = int(threadgroup_position_in_grid.z);
const auto at = plan + request * PLAN;
const int first = at[0], S = at[1], kept = at[2];
const auto parent = parents + first;
const auto which = at + 3;
const device bfloat *conv = convs[request];
const device bfloat *held = helds[request];
const device float *base = states[request];
device bfloat *hold = holds[request];
const device bfloat *pr = proj + int64_t(first) * NP;
const device bfloat *a_log = constants_ + C * 4, *dt_bias = a_log + HV, *gamma = dt_bias + HV;

threadgroup bfloat Q[ROWS * D], K[ROWS * D], V[ROWS * D], Y[ROWS * D];
threadgroup float G[ROWS], KQ[ROWS];
threadgroup bfloat BETA[ROWS];

// A SIMD group takes a row's query and key, or its value and gates.
for (int task = sg; task < 2 * S; task += SG) {
  const int s = task % S;
  float query[4] = {0, 0, 0, 0}, kq = 0;
  for (int role = task < S ? 0 : 2; role < (task < S ? 2 : 3); ++role) {
    const uint c0 = (role == 0 ? hk : role == 1 ? HK + hk : 2 * HK + hv) * D + lane * 4;
    const bfloat4 x4 = *reinterpret_cast<const device bfloat4 *>(pr + s * NP + c0);
    // The three inputs before this row on its path, then the state after it.
    bfloat4 history[3];
    for (int j = 2, a = s; j >= 0; --j) {
      a = a >= 0 ? parent[a] : a - 1;
      history[j] = a >= 0 ? *reinterpret_cast<const device bfloat4 *>(pr + a * NP + c0)
                          : *reinterpret_cast<const device bfloat4 *>(conv + (3 + a) * C + c0);
    }
    if (role == 2 || hv % 2 == 0) {
      device bfloat *out = conv_out + int64_t(3 * (first + s)) * C + c0;
      *reinterpret_cast<device bfloat4 *>(out) = history[1];
      *reinterpret_cast<device bfloat4 *>(out + C) = history[2];
      *reinterpret_cast<device bfloat4 *>(out + 2 * C) = x4;
    }
    float vals[4];
    for (int i = 0; i < 4; ++i) {
      const bfloat4 taps = *reinterpret_cast<const device bfloat4 *>(constants_ + (c0 + i) * 4);
      float acc = 0;
      for (int j = 0; j < 3; ++j)
        acc = metal::fma(float(history[j][i]), float(taps[j]), acc);
      acc = metal::fma(float(x4[i]), float(taps[3]), acc);
      vals[i] = float(silu[as_type<ushort>(bfloat(acc))]);
    }
    if (role < 2) {
      // MLX's sum of 128 BF16 squares: four per lane, then a BF16 SIMD sum.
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
        if (role == 0) {
          const bfloat scaled = bfloat(normalized * bfloat(0.08838834764831845f));
          Q[s * D + lane * 4 + i] = scaled;
          query[i] = float(scaled);
        } else {
          K[s * D + lane * 4 + i] = normalized;
          if (hv % 2 == 0)
            hold[HELD_K + (s * HK + hk) * D + lane * 4 + i] = normalized;
          kq = metal::fma(float(normalized), query[i], kq);
        }
      }
    } else {
      for (int i = 0; i < 4; ++i)
        V[s * D + lane * 4 + i] = bfloat(vals[i]);
      if (lane == 0) {
        // The shim's exact gate chain.
        const device bfloat *row = pr + s * NP;
        const bfloat x = row[A_OFF + hv] + dt_bias[hv];
        const bfloat safe = shim_logaddexp_bf16(bfloat(0), x);
        const bfloat sp = static_cast<float>(x) > 20.0f ? x : safe;
        const float neg = -metal::precise::exp(static_cast<float>(a_log[hv]));
        const float g = metal::precise::exp(neg * static_cast<float>(sp));
        G[s] = g;
        BETA[s] = static_cast<bfloat>(shim_sigmoid_bf16(row[B_OFF + hv]));
        reinterpret_cast<device float *>(hold + HELD_G)[s * HV + hv] = g;
      }
    }
  }
  // The key's product with the query, for the output of a row.
  if (task < S) {
    kq = simd_sum(kq);
    if (lane == 0)
      KQ[s] = kq;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// A row of the state goes to four lanes, 32 of its columns each, and a SIMD
// group takes eight rows: a product with it is each lane's own 32 terms, then
// the four lanes' in pairs, which leaves every one of them the same sum.
{
  const int quarter = int(lane) & 3, dv = sg * 8 + (int(lane) >> 2);
  const int cell = (hv * D + dv) * D + quarter * 32;
  float4 state[8];
  for (int i = 0; i < 8; ++i)
    state[i] = *reinterpret_cast<const device float4 *>(base + cell + 4 * i);
