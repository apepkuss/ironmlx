// Match affine8 Q1 lane products while sharing the input between both
// projections and several verification positions.
const uint lane = thread_index_in_simdgroup;
const uint channel = thread_position_in_grid.x / 32;
if (channel == 512) {
  for (uint m = 0; m < M; ++m) {
    float acc = 0;
    for (uint k = lane * 8; k < 2048; k += 256) {
      const auto v = *reinterpret_cast<const device vec<bfloat, 8> *>(x + m * 2048 + k);
      const auto w = *reinterpret_cast<const device vec<uchar, 8> *>(
          reinterpret_cast<const device uchar *>(rw) + k);
      float dot = 0, sum = 0;
      for (uint j = 0; j < 8; ++j) {
        dot += float(v[j]) * float(w[j]);
        sum += float(v[j]);
      }
      acc += float(rs[k / 64]) * dot + float(rb[k / 64]) * sum;
    }
    const bfloat z = bfloat(simd_sum(acc));
    if (lane == 0) {
      auto t = 1 / (1 + metal::precise::exp(metal::abs(z)));
      prob[m] = z < 0 ? t : 1 - t;
    }
  }
  return;
}
float gate[M] = {};
float up[M] = {};
for (uint k = lane * 8; k < 2048; k += 256) {
  const uint offset = channel * 2048 + k;
  const auto g = *reinterpret_cast<const device vec<uchar, 8> *>(
      reinterpret_cast<const device uchar *>(gw) + offset);
  const auto u = *reinterpret_cast<const device vec<uchar, 8> *>(
      reinterpret_cast<const device uchar *>(uw) + offset);
  const uint group = offset / 128;
  for (uint m = 0; m < M; ++m) {
    const auto v = *reinterpret_cast<const device vec<bfloat, 8> *>(x + m * 2048 + k);
    float sum = 0, gate_dot = 0, up_dot = 0;
    for (uint j = 0; j < 8; ++j) {
      sum += float(v[j]);
      gate_dot += float(v[j]) * float(g[j]);
      up_dot += float(v[j]) * float(u[j]);
    }
    gate[m] += float(gs[group]) * gate_dot + float(gb[group]) * sum;
    up[m] += float(us[group]) * up_dot + float(ub[group]) * sum;
  }
}
for (uint m = 0; m < M; ++m) {
  const bfloat z = bfloat(simd_sum(gate[m]));
  const bfloat u = bfloat(simd_sum(up[m]));
  if (lane == 0) {
    y[m * 512 + channel] = silu[as_type<ushort>(z)] * u;
  }
}
