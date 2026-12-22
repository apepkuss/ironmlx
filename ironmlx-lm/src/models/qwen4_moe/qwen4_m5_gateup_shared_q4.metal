// One SIMD group per shared channel, with the same lane reduction as
// affine4 Q1. Channel zero also computes the scalar shared expert gate.
{
  uint grid = threadgroup_position_in_grid.y, slot = grid % ROUTES;
  if (slot >= TOPK) {
    uint token = grid / ROUTES, lane = thread_index_in_simdgroup;
    uint row = (slot - TOPK) * (N / NR) + threadgroup_position_in_grid.x * SG +
               simdgroup_index_in_threadgroup;
    float g = 0, u = 0, r = 0;
    for (uint k = lane * 16; k < K; k += 512) {
      uint offset = row * K + k;
      auto gc = *reinterpret_cast<const device ushort4 *>(sgw + offset / 8);
      auto uc = *reinterpret_cast<const device ushort4 *>(suw + offset / 8);
      auto rc = *reinterpret_cast<const device ushort4 *>(srw + k / 8);
      float gd = 0, ud = 0, rd = 0, sum = 0;
      for (uint j = 0; j < 4; ++j) {
        float4 v = float4(*reinterpret_cast<const device bfloat4 *>(x + token * K + k + 4 * j));
        sum += v.x + v.y + v.z + v.w;
        v *= float4(1, 1.f / 16, 1.f / 256, 1.f / 4096);
        gd += v.x * (gc[j] & 15) + v.y * (gc[j] & 240) + v.z * (gc[j] & 3840) + v.w * (gc[j] & 61440);
        ud += v.x * (uc[j] & 15) + v.y * (uc[j] & 240) + v.z * (uc[j] & 3840) + v.w * (uc[j] & 61440);
        if (row == 0)
          rd += v.x * (rc[j] & 15) + v.y * (rc[j] & 240) + v.z * (rc[j] & 3840) + v.w * (rc[j] & 61440);
      }
      g += float(sgs[offset / 64]) * gd + float(sgb[offset / 64]) * sum;
      u += float(sus[offset / 64]) * ud + float(sub[offset / 64]) * sum;
      if (row == 0)
        r += float(srs[k / 64]) * rd + float(srb[k / 64]) * sum;
    }
    bfloat gate = bfloat(simd_sum(g)), up = bfloat(simd_sum(u));
    if (lane == 0)
      shared_act[token * N + row] = silu[as_type<ushort>(gate)] * up;
    if (row == 0) {
      bfloat z = bfloat(simd_sum(r));
      auto e = 1 / (1 + metal::precise::exp(metal::abs(z)));
      if (lane == 0)
        shared_prob[token] = z < 0 ? e : 1 - e;
    }
    return;
  }
}
