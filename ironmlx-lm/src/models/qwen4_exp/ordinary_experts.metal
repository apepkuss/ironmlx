// One SIMD group computes neighboring output channels from the original
// per-expert affine4 layout. Keep the eight routed inputs on the GPU.
uint lane = thread_index_in_simdgroup;
uint route = GATE ? threadgroup_position_in_grid.y : simdgroup_index_in_threadgroup;
threadgroup bfloat weighted[9 * ROWS];
uint first = (GATE ? threadgroup_position_in_grid.x * SG + simdgroup_index_in_threadgroup
                   : threadgroup_position_in_grid.x) *
             ROWS;
if constexpr (GATE) {
  if (route == 8 && first == 0) {
    float value = 0;
    for (uint k = lane * 8; k < K; k += 256) {
      auto a = vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + k));
      auto w = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
          reinterpret_cast<const device uchar *>(rw) + k));
      float sum = 0, dot = 0;
      for (uint j = 0; j < 8; j++) {
        sum += a[j];
        dot += a[j] * w[j];
      }
      value += float(rs[k / 64]) * dot + sum * float(rb[k / 64]);
    }
    bfloat z = bfloat(simd_sum(value));
    if (lane == 0)
      out[9 * N] = sig[as_type<ushort>(z)];
  }
}
if (route == 8) {
  float ag[ROWS] = {}, au[ROWS] = {};
  for (uint block = 0; block < K; block += 256) {
    uint k = block + lane * 8;
    auto ax =
        vec<float, 8>(*reinterpret_cast<const device vec<bfloat, 8> *>(x + (GATE ? 0 : 8 * K) + k));
    float sum = 0;
    for (uint j = 0; j < 8; j++)
      sum += ax[j];
    for (uint r = 0; r < ROWS; r++) {
      uint row = first + r, group = row * (K / 128) + k / 128;
      auto gc = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
          reinterpret_cast<const device uchar *>(swg) + row * K + k));
      float gd = 0;
      for (uint j = 0; j < 8; j++)
        gd += ax[j] * gc[j];
      ag[r] += float(ssg[group]) * gd + sum * float(sbg[group]);
      if constexpr (GATE) {
        auto uc = vec<float, 8>(*reinterpret_cast<const device vec<uchar, 8> *>(
            reinterpret_cast<const device uchar *>(swu) + row * K + k));
        float ud = 0;
        for (uint j = 0; j < 8; j++)
          ud += ax[j] * uc[j];
        au[r] += float(ssu[group]) * ud + sum * float(sbu[group]);
      }
    }
  }
  for (uint r = 0; r < ROWS; r++) {
    bfloat a = bfloat(simd_sum(ag[r]));
    if constexpr (GATE) {
      bfloat b = bfloat(simd_sum(au[r]));
      if (lane == 0)
        out[8 * N + first + r] = silu[as_type<ushort>(a)] * b;
    } else if (lane == 0)
      weighted[8 * ROWS + r] = a * x[9 * K];
  }
} else {
  uint expert = ids[route];
  float sums_g[ROWS] = {}, sums_u[ROWS] = {};
  for (uint block = 0; block < K; block += 512) {
    uint k = block + lane * 16;
    float4 a[4];
    float sum = 0;
    for (uint j = 0; j < 4; ++j) {
      auto v =
          float4(*reinterpret_cast<const device bfloat4 *>(x + (GATE ? 0 : route * K) + k + j * 4));
      sum += v.x + v.y + v.z + v.w;
      a[j] = v * float4(1.f, 1.f / 16.f, 1.f / 256.f, 1.f / 4096.f);
    }
    for (uint r = 0; r < ROWS; ++r) {
      uint row = expert * N + first + r, idx = row * (K / 8) + k / 8,
           group = row * (K / 64) + k / 64;
      auto gcode = *reinterpret_cast<const device ushort4 *>(wg + idx);
      ushort4 ucode = 0;
      if constexpr (GATE)
        ucode = *reinterpret_cast<const device ushort4 *>(wu + idx);
      float gdot = 0, udot = 0;
      for (uint j = 0; j < 4; ++j) {
        uint c = gcode[j];
        auto v = a[j];
        gdot += v.x * (c & 15) + v.y * (c & 240) + v.z * (c & 3840) + v.w * (c & 61440);
        if constexpr (GATE) {
          c = ucode[j];
          udot += v.x * (c & 15) + v.y * (c & 240) + v.z * (c & 3840) + v.w * (c & 61440);
        }
      }
      sums_g[r] += float(sg[group]) * gdot + sum * float(bg[group]);
      if constexpr (GATE)
        sums_u[r] += float(su[group]) * udot + sum * float(bu[group]);
    }
  }
  for (uint r = 0; r < ROWS; ++r) {
    bfloat a = bfloat(simd_sum(sums_g[r]));
    if constexpr (GATE) {
      bfloat b = bfloat(simd_sum(sums_u[r]));
      if (lane == 0)
        out[route * N + first + r] = silu[as_type<ushort>(a)] * b;
    } else if (lane == 0)
      weighted[route * ROWS + r] = a * scores[route];
  }
}
if constexpr (!GATE) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint t = thread_index_in_threadgroup;
  if (t < 4 * ROWS) {
    uint r = t % ROWS, h = t / ROWS;
    bfloat sum = 0;
    for (uint i = 0; i < 8; i++)
      sum = bfloat(sum + weighted[i * ROWS + r]);
    bfloat y = sum + weighted[8 * ROWS + r];
    volatile bfloat contribution = y * injection[h];
    uint idx = h * 2048 + first + r;
    out[idx] = residual[idx] + contribution;
  }
}
