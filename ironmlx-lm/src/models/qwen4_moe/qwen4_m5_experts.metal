// Two affine4 gather projections share one activation load and reduction layout.
// Accumulate each group in the same lane order as MLX affine_gather_qmv_fast.
const uint lane = thread_index_in_simdgroup;
const uint row = (threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup) * NR;
const uint grid_slot = threadgroup_position_in_grid.y;
const uint route = (grid_slot / ROUTES) * TOPK + grid_slot % ROUTES;
const uint token = route / TOPK, expert = indices[route];
float g[NR] = {0}, u[NR] = {0};
for (uint base = 0; base < K; base += 512) {
  const uint k = base + lane * 16;
  const device bfloat *src = x + token * K + k;
  float input[16], sum = 0;
  for (uint i = 0; i < 16; i += 4) {
    float4 a = float4(*reinterpret_cast<const device bfloat4 *>(src + i));
    sum += a.x + a.y + a.z + a.w;
    input[i] = a.x;
    input[i + 1] = a.y / 16.0f;
    input[i + 2] = a.z / 256.0f;
    input[i + 3] = a.w / 4096.0f;
  }
  for (uint r = 0; r < NR; ++r) {
    uint output = expert * N + row + r;
    uint code = output * (K / 8) + k / 8;
    uint group = output * (K / 64) + k / 64;
    ushort4 gc = *reinterpret_cast<const device ushort4 *>(gw + code);
    ushort4 uc = *reinterpret_cast<const device ushort4 *>(uw + code);
    float ga = 0, ua = 0;
    for (uint i = 0; i < 4; ++i) {
      uint j = 4 * i;
      ga += input[j] * (gc[i] & 15) + input[j + 1] * (gc[i] & 240) + input[j + 2] * (gc[i] & 3840) +
            input[j + 3] * (gc[i] & 61440);
      ua += input[j] * (uc[i] & 15) + input[j + 1] * (uc[i] & 240) + input[j + 2] * (uc[i] & 3840) +
            input[j + 3] * (uc[i] & 61440);
    }
    g[r] += float(gs[group]) * ga + sum * float(gb[group]);
    u[r] += float(us[group]) * ua + sum * float(ub[group]);
  }
}
for (uint r = 0; r < NR; ++r) {
  float a = simd_sum(g[r]), b = simd_sum(u[r]);
  if (lane == 0) {
    bfloat gate = bfloat(a);
    activation[route * N + row + r] = silu[as_type<ushort>(gate)] * bfloat(b);
  }
}
