// One SIMD group serves two adjacent queries and the eight query heads of
// one KV head on the M5 tensor units. Rows 0..7 are the first query's
// heads, rows 8..15 the second's. Both walk the union of their page
// selections, TK keys at a time, and each row keeps only keys of its own
// pages before its own end: S = Q K^T and O += P V with an online softmax
// per row. A last tile holds the incomplete block before each end, as the
// reference kernel attends it.
//
// Keys and values are packed 8-bit rows (flash_core::kv_pack). A tile passes
// through threadgroup memory one SL-wide slice of the head dimension at a
// time, and each lane reads whole rows of a slice, 32 contiguous bytes of
// history, back into the tile as the BF16 values they stand for.
constexpr int D = 256, TK = 96, SL = 32, NS = D / SL;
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

threadgroup bfloat KV[TK * SL];
threadgroup half P[16 * TK];
threadgroup int kpos[TK];
threadgroup uchar kmask[TK];

const device bfloat *qbase = queries + size_t(pair * 2 + kv) * 16 * D;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> query_slice;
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
#define CLEAR(s) O##s[i] = 0.0f;
for (int i = 0; i < SL / 2; i++) {
  SLICES(CLEAR)
}
float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
constexpr int ROW_BYTES = 264;
const device uchar *kbase = keys + size_t(kv) * size * ROW_BYTES;
const device uchar *vbase = values + size_t(kv) * size * ROW_BYTES;
// A row's slice `s` of `base`, or zeros for a slot without a key.
#define IRON_TILE_ROW(base, s)                                                             \
  {                                                                                        \
    const int pos = kpos[row];                                                             \
    const device uchar *from = base + size_t(max(pos, 0)) * ROW_BYTES;                     \
    const float unit = pos >= 0 ? iron_kv_scale(from) : 0.f;                               \
    const device vec<char, 8> *src = (const device vec<char, 8> *)(from + s * SL);         \
    threadgroup vec<bfloat, 8> *dst = (threadgroup vec<bfloat, 8> *)(KV + row * SL);       \
    for (int c = 0; c < SL / 8; c++)                                                       \
      dst[c] = vec<bfloat, 8>(vec<float, 8>(src[c]) * unit);                               \
  }
const int tail = (end_a / 4) * 4;

for (int kt = 0; kt < slots + TK; kt += TK) {
  // Tiles at or past `slots` are the open-block tile.
  const bool open_tile = kt >= slots;
  for (int r = lane; r < TK; r += 32) {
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
  auto S = opS.template get_destination_cooperative_tensor<query_slice, decltype(tK), float>();
  for (int i = 0; i < TK / 2; i++)
    S[i] = 0.0f;
  for (int s = 0; s < NS; s++) {
    for (int row = lane; row < TK; row += 32)
      IRON_TILE_ROW(kbase, s)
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
  for (int row = lane; row < TK; row += 32)                                                \
    IRON_TILE_ROW(vbase, s)                                                                \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                         \
  opO.run(tP, tV, O##s);                                                                   \
  threadgroup_barrier(mem_flags::mem_threadgroup);
  SLICES(ACCUMULATE)
}

for (int half_row = 0; half_row < 2; half_row++) {
  const int query = half_row ? qb : qa;
  if (query >= Q_LEN)
    continue;
  const float inv = l[half_row] == 0.0f ? 0.0f : 1.0f / l[half_row];
  device bfloat *dst = out + ((kv * 8 + fm) * Q_LEN + query) * D;
#define STORE(s) dst[s * SL + (q >> 1) * 16 + fn + j] = bfloat(O##s[4 * q + j] * inv);
  for (int q = half_row; q < SL / 8; q += 2)
    for (int j = 0; j < 4; j++) {
      SLICES(STORE)
    }
}
