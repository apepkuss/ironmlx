// One SIMD group serves two adjacent queries and the eight query heads of
// one KV head on the M5 tensor units. Rows 0..7 are the first query's
// heads, rows 8..15 the second's. Both walk the union of their page
// selections, 32 keys at a time, and each row keeps only keys of its own
// pages before its own end: S = Q K^T and O += P V with an online softmax
// per row. A last tile holds the incomplete block before each end, as the
// reference kernel attends it.
constexpr int D = 256, TK = 32;
const ushort lane = thread_index_in_simdgroup;
const int pair = threadgroup_position_in_grid.y % PAIRS;
const int kv = threadgroup_position_in_grid.y / PAIRS;
const int qa = 2 * pair, qb = qa + 1;
const int end_a = ends[qa];
const int end_b = qb < Q_LEN ? ends[qb] : 0;
const int size = ksize[0];
const int slots = counts[pair] * 4;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;

threadgroup bfloat KV[TK * 128];
threadgroup half P[16 * TK];
threadgroup int kpos[TK];
threadgroup uchar kmask[TK];

const device bfloat *qbase = queries + size_t(pair * 2 + kv) * 16 * D;
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQlo(
    (device bfloat *)qbase, dextents<int32_t, 2>(128, 16), array<int32_t, 2>({1, D}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQhi(
    (device bfloat *)qbase + 128, dextents<int32_t, 2>(128, 16), array<int32_t, 2>({1, D}));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(KV, dextents<int32_t, 2>(128, TK));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV(KV, dextents<int32_t, 2>(128, TK));
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(P, dextents<int32_t, 2>(TK, 16));
constexpr auto dS = matmul2d_descriptor(16, TK, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dS, execution_simdgroup> opS;
matmul2d<dO, execution_simdgroup> opO;
auto Olo = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
auto Ohi = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
for (int i = 0; i < 64; i++) {
  Olo[i] = 0.0f;
  Ohi[i] = 0.0f;
}
float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
const device bfloat *kbase = keys + size_t(kv) * size * D;
const device bfloat *vbase = values + size_t(kv) * size * D;
const int tail = (end_a / 4) * 4;

for (int kt = 0; kt < slots + TK; kt += TK) {
  // Tiles at or past `slots` are the open-block tile.
  const bool open_tile = kt >= slots;
  {
    const int r = lane;
    int pos = -1;
    uchar mask = 0;
    if (!open_tile) {
      const int slot = kt + r;
      if (slot < slots) {
        const int entry = pages[pair * 1024 + slot / 4];
        pos = (entry >> 2) * 4 + slot % 4;
        const bool va = (entry & 1) && pos < end_a && pos < size;
        const bool vb = (entry & 2) && pos < end_b && pos < size;
        mask = uchar(va) | uchar(vb) << 1;
      }
    } else if (r < 4) {
      pos = tail + r;
      const bool va = pos < end_a && pos < size;
      const bool vb = end_b / 4 * 4 == tail && pos < end_b && pos < size;
      mask = uchar(va) | uchar(vb) << 1;
    }
    kpos[r] = mask ? pos : -1;
    kmask[r] = mask;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto S = opS.template get_destination_cooperative_tensor<decltype(tQlo), decltype(tK), float>();
  for (int i = 0; i < TK / 2; i++)
    S[i] = 0.0f;
  for (int hk = 0; hk < 2; hk++) {
    for (int e = lane; e < TK * 128 / 8; e += 32) {
      const int row = e / 16, col = hk * 128 + (e % 16) * 8;
      const int pos = kpos[row];
      ((threadgroup vec<bfloat, 8> *)KV)[e] =
          pos >= 0 ? *(const device vec<bfloat, 8> *)(kbase + size_t(pos) * D + col) : vec<bfloat, 8>(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hk == 0)
      opS.run(tQlo, tK, S);
    else
      opS.run(tQhi, tK, S);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Element i is row fm + 8 * ((i >> 2) & 1), key (i >> 3) * 16 + fn + (i & 3).
  float f[2];
  for (int half_row = 0; half_row < 2; half_row++) {
    float s[8], x = -INFINITY;
    for (int i = 0; i < 8; i++) {
      const int e = (i >> 2) * 8 + half_row * 4 + (i & 3);
      const int key = (i >> 2) * 16 + fn + (i & 3);
      s[i] = (kmask[key] >> half_row) & 1 ? S[e] * float(scale[0]) : -INFINITY;
      x = max(x, s[i]);
    }
    x = max(x, simd_shuffle_xor(x, 1));
    x = max(x, simd_shuffle_xor(x, 8));
    const float next = max(m[half_row], x);
    f[half_row] = (x == -INFINITY) ? 1.0f : fast::exp(m[half_row] - next);
    float y = 0.0f;
    for (int i = 0; i < 8; i++) {
      const float p = (s[i] == -INFINITY) ? 0.0f : fast::exp(s[i] - next);
      y += p;
      P[(fm + 8 * half_row) * TK + (i >> 2) * 16 + fn + (i & 3)] = half(p);
    }
    y += simd_shuffle_xor(y, 1);
    y += simd_shuffle_xor(y, 8);
    if (x != -INFINITY) {
      l[half_row] = l[half_row] * f[half_row] + y;
      m[half_row] = next;
    }
  }
  for (int i = 0; i < 64; i++) {
    const float scale_row = f[(i >> 2) & 1];
    Olo[i] *= scale_row;
    Ohi[i] *= scale_row;
  }
  for (int hv = 0; hv < 2; hv++) {
    for (int e = lane; e < TK * 128 / 8; e += 32) {
      const int row = e / 16, col = hv * 128 + (e % 16) * 8;
      const int pos = kpos[row];
      ((threadgroup vec<bfloat, 8> *)KV)[e] =
          pos >= 0 ? *(const device vec<bfloat, 8> *)(vbase + size_t(pos) * D + col) : vec<bfloat, 8>(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hv == 0)
      opO.run(tP, tV, Olo);
    else
      opO.run(tP, tV, Ohi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

for (int half_row = 0; half_row < 2; half_row++) {
  const int query = half_row ? qb : qa;
  if (query >= Q_LEN)
    continue;
  const float inv = l[half_row] == 0.0f ? 0.0f : 1.0f / l[half_row];
  device bfloat *dst = out + ((kv * 8 + fm) * Q_LEN + query) * D;
  for (int q = half_row; q < 16; q += 2) {
    for (int j = 0; j < 4; j++) {
      dst[(q >> 1) * 16 + fn + j] = bfloat(Olo[4 * q + j] * inv);
      dst[128 + (q >> 1) * 16 + fn + j] = bfloat(Ohi[4 * q + j] * inv);
    }
  }
}
