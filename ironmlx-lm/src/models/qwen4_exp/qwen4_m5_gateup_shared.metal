// The shared expert fills four additional route slots. It reads the same
// token activation while the routed groups project their selected experts.
{
  uint route_grid = threadgroup_position_in_grid.y, slot = route_grid % ROUTES;
  if (slot >= 8) {
    uint token = route_grid / ROUTES, lane = thread_index_in_simdgroup;
    uint row = (slot - 8) * (N / NR) + threadgroup_position_in_grid.x * SG +
               simdgroup_index_in_threadgroup;
    float gsum = 0, usum = 0, rsum = 0;
    for (uint k = lane * 8; k < 2048; k += 256) {
      uint at = row * 2048 + k;
      auto x8 = *reinterpret_cast<const device vec<bfloat, 8> *>(x + token * 2048 + k);
      auto g8 = *reinterpret_cast<const device vec<uchar, 8> *>(
          reinterpret_cast<const device uchar *>(sgw) + at);
      auto u8 = *reinterpret_cast<const device vec<uchar, 8> *>(
          reinterpret_cast<const device uchar *>(suw) + at);
      float gd = 0, ud = 0, sum = 0;
      for (uint j = 0; j < 8; ++j) {
        float v = x8[j];
        sum += v;
        gd += v * float(g8[j]);
        ud += v * float(u8[j]);
      }
      gsum += float(sgs[at / 128]) * gd + float(sgb[at / 128]) * sum;
      usum += float(sus[at / 128]) * ud + float(sub[at / 128]) * sum;
      if (row == 0) {
        auto r8 = *reinterpret_cast<const device vec<uchar, 8> *>(
            reinterpret_cast<const device uchar *>(srw) + k);
        float rd = 0;
        for (uint j = 0; j < 8; ++j)
          rd += float(x8[j]) * float(r8[j]);
        rsum += float(srs[k / 64]) * rd + float(srb[k / 64]) * sum;
      }
    }
    bfloat g = bfloat(simd_sum(gsum)), u = bfloat(simd_sum(usum));
    if (lane == 0)
      shared_act[token * 512 + row] = silu[as_type<ushort>(g)] * u;
    if (row == 0) {
      bfloat z = bfloat(simd_sum(rsum));
      auto e = 1 / (1 + metal::precise::exp(metal::abs(z)));
      if (lane == 0)
        shared_prob[token] = z < 0 ? e : 1 - e;
    }
    return;
  }
}
