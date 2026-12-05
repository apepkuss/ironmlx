uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
uint token = threadgroup_position_in_grid.y, row = threadgroup_position_in_grid.x;
threadgroup float parts[64][32];
for (uint i = sg; i < 64; i += SG) {
  uint k = i * 128 + lane * 4;
  auto act = float4(*reinterpret_cast<const device bfloat4 *>(x + token * 8192 + k));
  auto code = float4(*reinterpret_cast<const device uchar4 *>(
      reinterpret_cast<const device uchar *>(w) + row * 8192 + k));
  float z = 0, sx = 0;
  for (uint j = 0; j < 4; ++j) {
    z += act[j] * code[j];
    sx += act[j];
  }
  parts[i][lane] = float(sc[row * 128 + k / 64]) * z + sx * float(bias[row * 128 + k / 64]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float val = 0;
  for (int i = 0; i < 64; ++i)
    val += parts[i][lane];
  val = simd_sum(val);
  if (lane == 0) {
    bfloat v = bfloat(val) * bfloat(.25f);
    auto t = 1 / (1 + metal::precise::exp(metal::abs(v)));
    bfloat g = v < 0 ? t : 1 - t;
    y[token * 4 + row] = g * bfloat(2.0f);
  }
}
