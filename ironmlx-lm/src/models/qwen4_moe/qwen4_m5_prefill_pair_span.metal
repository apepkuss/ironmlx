// The pair kernel over one contiguous span of history pages [lo, hi):
// each SIMD group walks the part of its pair's page union that falls in
// the span, then the open-block tile if its page is in the span, carrying
// the online-softmax state (per lane: row maxima, normalizers and the
// unnormalized output fragments) between spans. `keys`/`values` hold only
// the span's pages, so key positions are taken relative to the span.
constexpr int D = 256, TK = 96, SL = 32, NS = D / SL;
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

threadgroup bfloat KV[TK * SL];
threadgroup half P[16 * TK];
threadgroup int kpos[TK];
threadgroup uchar kmask[TK];

const device bfloat *qbase = queries + size_t(pair * 2 + kv) * 16 * D;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> query_slice;
typedef vec<ulong, 4> row_bytes;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(KV, dextents<int32_t, 2>(SL, TK));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV(KV, dextents<int32_t, 2>(SL, TK));
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(P, dextents<int32_t, 2>(TK, 16));
constexpr auto dS = matmul2d_descriptor(16, TK, SL, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dO = matmul2d_descriptor(16, SL, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dS, execution_simdgroup> opS;
matmul2d<dO, execution_simdgroup> opO;
// One output fragment per slice (cooperative tensors do not form arrays):
// element i of fragment s is row fm + 8 * ((i >> 2) & 1), column
// s * SL + (i >> 3) * 16 + fn + (i & 3).
#define SLICES(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define FRAGMENT(s) auto O##s = opO.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
SLICES(FRAGMENT)
const size_t at = size_t(group) * 32 + lane;
#define RESUME(s) O##s[i] = o_in[at * 128 + s * (SL / 2) + i];
for (int i = 0; i < SL / 2; i++) {
  SLICES(RESUME)
}
float m[2] = {m_in[at * 2], m_in[at * 2 + 1]}, l[2] = {l_in[at * 2], l_in[at * 2 + 1]};
const device bfloat *kbase = keys + size_t(kv) * size * D;
const device bfloat *vbase = values + size_t(kv) * size * D;

for (int kt = first; kt < slots + (open ? TK : 0); kt += TK) {
  // Tiles at or past `slots` are the open-block tile.
  const bool open_tile = kt >= slots;
  for (int r = lane; r < TK; r += 32) {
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
  auto S = opS.template get_destination_cooperative_tensor<query_slice, decltype(tK), float>();
  for (int i = 0; i < TK / 2; i++)
    S[i] = 0.0f;
  for (int s = 0; s < NS; s++) {
    for (int row = lane; row < TK; row += 32) {
      const int pos = kpos[row];
      const device row_bytes *src = (const device row_bytes *)(kbase + size_t(max(pos, 0)) * D + s * SL);
      threadgroup row_bytes *dst = (threadgroup row_bytes *)(KV + row * SL);
      for (int c = 0; c < SL / 16; c++)
        dst[c] = pos >= 0 ? src[c] : row_bytes(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    query_slice tQ((device bfloat *)qbase + s * SL, dextents<int32_t, 2>(SL, 16), array<int32_t, 2>({1, D}));
    opS.run(tQ, tK, S);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Element i is row fm + 8 * ((i >> 2) & 1), key (i >> 3) * 16 + fn + (i & 3).
  float f[2];
  for (int half_row = 0; half_row < 2; half_row++) {
    float s[TK / 4], x = -INFINITY;
    for (int i = 0; i < TK / 4; i++) {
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
    for (int i = 0; i < TK / 4; i++) {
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
  // A row whose maximum did not move rescales by exactly one; most tiles
  // leave both of a lane's rows there.
#define RESCALE(s) O##s[i] *= scale_row;
  if (f[0] != 1.0f || f[1] != 1.0f)
    for (int i = 0; i < SL / 2; i++) {
      const float scale_row = f[(i >> 2) & 1];
      SLICES(RESCALE)
    }
#define ACCUMULATE(s)                                                                      \
  for (int row = lane; row < TK; row += 32) {                                              \
    const int pos = kpos[row];                                                             \
    const device row_bytes *src =                                                          \
        (const device row_bytes *)(vbase + size_t(max(pos, 0)) * D + s * SL);              \
    threadgroup row_bytes *dst = (threadgroup row_bytes *)(KV + row * SL);                 \
    for (int c = 0; c < SL / 16; c++)                                                      \
      dst[c] = pos >= 0 ? src[c] : row_bytes(0);                                           \
  }                                                                                        \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
  opO.run(tP, tV, O##s);                                                                   \
  threadgroup_barrier(mem_flags::mem_threadgroup);
  SLICES(ACCUMULATE)
}

#define SUSPEND(s) o_out[at * 128 + s * (SL / 2) + i] = O##s[i];
for (int i = 0; i < SL / 2; i++) {
  SLICES(SUSPEND)
}
m_out[at * 2] = m[0];
m_out[at * 2 + 1] = m[1];
l_out[at * 2] = l[0];
l_out[at * 2 + 1] = l[1];
