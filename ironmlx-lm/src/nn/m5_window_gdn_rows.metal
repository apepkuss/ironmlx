  device float *after = afters[request] + cell;
  for (int i = 0; i < 8; ++i)
    *reinterpret_cast<device float4 *>(after + 4 * i) = state[i];
  // The plan's chains of rows, each chain from the state the window starts
  // from, which this lane has just written.
  const auto program = at + 3 + ROWS;
  for (int chain = 0, word = 1; chain < program[0]; ++chain) {
    for (int i = 0; i < 8; ++i)
      state[i] = *reinterpret_cast<const device float4 *>(after + 4 * i);
    for (int moved = program[word++]; moved > 0; --moved) {
      // A row that moves the state on, then those that read what it leaves.
      const int t = program[word];
      const threadgroup bfloat *key = K + t * D + quarter * 32;
      const float2 sums = iron_gdn_products(state, key, Q + t * D + quarter * 32);
      const float g = G[t];
      const float delta = metal::fma(-g, sums.x, float(V[t * D + dv])) * float(BETA[t]);
      if (quarter == 0) {
        Y[t * D + dv] = static_cast<bfloat>(metal::fma(delta, KQ[t], g * sums.y));
        reinterpret_cast<device float *>(hold + HELD_DELTA)[(t * HV + hv) * D + dv] = delta;
      }
      for (int i = 0; i < 8; ++i)
        state[i] = metal::fma(float4(*reinterpret_cast<const threadgroup bfloat4 *>(key + 4 * i)),
                              float4(delta), state[i] * g);
      const int read = program[word + 1];
      for (int n = 0; n < read; ++n) {
        const int r = program[word + 2 + n];
        const float2 sums = iron_gdn_products(state, K + r * D + quarter * 32, Q + r * D + quarter * 32);
        const float g = G[r];
        const float delta = metal::fma(-g, sums.x, float(V[r * D + dv])) * float(BETA[r]);
        if (quarter == 0) {
          Y[r * D + dv] = static_cast<bfloat>(metal::fma(delta, KQ[r], g * sums.y));
          reinterpret_cast<device float *>(hold + HELD_DELTA)[(r * HV + hv) * D + dv] = delta;
        }
      }
      word += 2 + read;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int s = sg; s < S; s += SG) {
  float v[4], sum = 0;
  for (int i = 0; i < 4; ++i) {
    v[i] = float(Y[s * D + lane * 4 + i]);
    sum += v[i] * v[i];
  }
  const float inverse = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1e-6f);
  for (int i = 0; i < 4; ++i) {
    const int d = int(lane) * 4 + i;
    const bfloat normalized = gamma[d] * bfloat(v[i] * inverse);
    const bfloat z = pr[s * NP + Z_OFF + hv * D + d];
    y[((first + s) * HV + hv) * D + d] = bfloat(float(normalized) * sig[as_type<ushort>(z)]);
  }
}
