// The pair kernel over one contiguous span of history pages [lo, hi):
// each SIMD group walks the part of its pair's page union that falls in
// the span, then the open-block tile if its page is in the span, carrying
// the online-softmax state (per lane: row maxima, normalizers and the
// unnormalized output fragments) between spans. `keys`/`values` hold only
// the span's pages, so key positions are taken relative to the span.
constexpr int D = 256, TK = 32;
const ushort lane = thread_index_in_simdgroup;
const int group = threadgroup_position_in_grid.y;
const int pair = group % PAIRS;
const int kv = group / PAIRS;
const int qa = 2 * pair, qb = qa + 1;
const int end_a = ends[qa];
const int end_b = qb < Q_LEN ? ends[qb] : 0;
const int lo = span[0], hi = span[1];
const int size = (hi - lo) * 4;
const int base = lo * 4;
const int count = counts[pair];
const device int *row_pages = pages + pair * 1024;
auto lower = [&](int page) {
  int a = 0, b = count;
  while (a < b) {
    const int mid = (a + b) / 2;
    if ((row_pages[mid] >> 2) < page)
      a = mid + 1;
    else
      b = mid;
  }
  return a;
};
const int first = lower(lo) * 4;
const int slots = lower(hi) * 4;
const int tail = (end_a / 4) * 4;
const bool open = tail / 4 >= lo && tail / 4 < hi;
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
const size_t at = size_t(group) * 32 + lane;
for (int i = 0; i < 64; i++) {
  Olo[i] = o_in[at * 128 + i];
  Ohi[i] = o_in[at * 128 + 64 + i];
}
float m[2] = {m_in[at * 2], m_in[at * 2 + 1]}, l[2] = {l_in[at * 2], l_in[at * 2 + 1]};
const device bfloat *kbase = keys + size_t(kv) * size * D;
const device bfloat *vbase = values + size_t(kv) * size * D;

for (int kt = first; kt < slots + (open ? TK : 0); kt += TK) {
  // Tiles at or past `slots` are the open-block tile.
  const bool open_tile = kt >= slots;
  {
    const int r = lane;
    int pos = -1;
    uchar mask = 0;
    if (!open_tile) {
      const int slot = kt + r;
      if (slot < slots) {
        const int entry = row_pages[slot / 4];
        pos = (entry >> 2) * 4 + slot % 4;
        const bool va = (entry & 1) && pos < end_a;
        const bool vb = (entry & 2) && pos < end_b;
        mask = uchar(va) | uchar(vb) << 1;
      }
    } else if (r < 4) {
      pos = tail + r;
      const bool va = pos < end_a;
      const bool vb = end_b / 4 * 4 == tail && pos < end_b;
      mask = uchar(va) | uchar(vb) << 1;
    }
    kpos[r] = mask ? pos - base : -1;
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

for (int i = 0; i < 64; i++) {
  o_out[at * 128 + i] = Olo[i];
  o_out[at * 128 + 64 + i] = Ohi[i];
}
m_out[at * 2] = m[0];
m_out[at * 2 + 1] = m[1];
l_out[at * 2] = l[0];
l_out[at * 2 + 1] = l[1];
