// Takes the kept rows of `held` into the lane's 32 columns of a value row's `state`.
  for (int t = 0; t < kept; ++t) {
    const int r = which[t];
    const device bfloat *from = held + HELD_K + (r * HK + hk) * D + quarter * 32;
    const float g = reinterpret_cast<const device float *>(held + HELD_G)[r * HV + hv];
    const float4 delta = reinterpret_cast<const device float *>(held + HELD_DELTA)[(r * HV + hv) * D + dv];
    for (int i = 0; i < 8; ++i)
      state[i] = metal::fma(float4(*reinterpret_cast<const device bfloat4 *>(from + 4 * i)), delta,
                            state[i] * g);
  }
