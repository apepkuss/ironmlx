  bfloat val = bfloat(simd_sum(value));
  if (lane == 0)
    partial[8][slot] = bfloat(float(val) * float(prob[token]));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (slot == 0 && lane < 4 * STREAMS) {
  uint col = lane % 4;
  bfloat z = 0;
  for (uint r = 0; r < 8; ++r)
    z = bfloat(z + partial[r][col]);
  bfloat result = bfloat(z + partial[8][col]);
  if constexpr (STREAMS == 4) {
    {
      uint h = lane / 4, i = (4 * token + h) * 2048 + row + col;
      volatile bfloat update = gate[token * 4 + h] * result;
      y[i] = residual[i] + update;
    }
  } else {
    y[token * 2048 + row + lane] = result;
  }
}
