// Each SIMD group mixes 256 columns across all four streams. Keep the
// 32 partial products per lane in the same order as the affine4 gather.
uint lane = thread_index_in_simdgroup;
uint stripe = simdgroup_index_in_threadgroup;
uint token = threadgroup_position_in_grid.y;
threadgroup float terms[4][32][32];
bfloat mixed_values[8] = {};
for (uint h = 0; h < 4; ++h) {
  uint block = h * 8 + stripe;
  uint k = block * 256 + lane * 8;
  uint idx = token * 8192 + k;
  float sum = 0;
  float4 a[2];
  for (uint j = 0; j < 2; ++j) {
    bfloat4 v = *reinterpret_cast<const device bfloat4 *>(norm + idx + 4*j);
    bfloat4 g = *reinterpret_cast<const device bfloat4 *>(gates + idx + 4*j);
    for (uint i = 0; i < 4; ++i) {
      volatile bfloat p = sig[as_type<ushort>(g[i])] * v[i];
      mixed_values[4*j+i] = bfloat(mixed_values[4*j+i] + p);
    }
    float4 x = float4(v);
    sum += x.x + x.y + x.z + x.w;
    a[j] = x * float4(1, 1.f/16, 1.f/256, 1.f/4096);
  }
  for (uint row = 0; row < 4; ++row) {
    ushort2 code = as_type<ushort2>(w[row * 1024 + k / 8]);
    float dot = 0;
    for (uint j = 0; j < 2; ++j) {
      uint c = code[j];
      dot += a[j].x * (c & 15) + a[j].y * (c & 240)
           + a[j].z * (c & 3840) + a[j].w * (c & 61440);
    }
    uint group = row * 128 + k / 64;
    terms[row][block][lane] = float(sc[group])*dot + float(bias[group])*sum;
  }
}
for (uint i = 0; i < 8; ++i)
  mixed[token * 2048 + stripe * 256 + lane * 8 + i] = mixed_values[i] * bfloat(.25f);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (stripe < 4) {
  float z = 0;
  for (uint i = 0; i < 32; ++i)
    z += terms[stripe][i][lane];
  bfloat scaled = bfloat(simd_sum(z)) * bfloat(.25f);
  if (lane == 0)
    injection[token * 4 + stripe] = sig[as_type<ushort>(scaled)] * bfloat(2);
}
