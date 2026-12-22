// Attention of a proposal block over one span of keys: 8 query heads of a key
// head by L query rows, split in halves of 32 rows a SIMD group. K and V are
// read in place, 32 keys a step, with an online softmax; the next kernel
// combines the spans.
constexpr int D = 128, TK = 32;
const uint lane = thread_index_in_simdgroup;
const int kv = threadgroup_position_in_grid.y / 2, part = threadgroup_position_in_grid.y % 2;
const int span = threadgroup_position_in_grid.z, spans = threadgroups_per_grid.z;
const int T = k_shape[2], rows = 4 * L;
const int from = T * span / spans, to = T * (span + 1) / spans;
const device bfloat *qb = q + (size_t(kv) * 8 + part * 4) * L * D;
const device bfloat *kb = k + size_t(kv) * k_strides[1];
const device bfloat *vb = v + size_t(kv) * v_strides[1];
constexpr auto score = matmul2d_descriptor(
    32, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto blend = matmul2d_descriptor(
    32, 32, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<score, execution_simdgroup> opS;
matmul2d<blend, execution_simdgroup> opO;
threadgroup half P[32 * TK];
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> rows_t;
tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(P, dextents<int32_t, 2>(TK, 32));
const rows_t tQ((device bfloat *)qb, dextents<int32_t, 2>(D, rows));
#define COLUMNS(X) X(0) X(1) X(2) X(3)
#define DECLARE(c) auto O##c = opO.template get_destination_cooperative_tensor<decltype(tP), rows_t, float>();
COLUMNS(DECLARE)
#define CLEAR(c) O##c[i] = 0.f;
for (int i = 0; i < 32; ++i) {
  COLUMNS(CLEAR)
}
// Elements 4b to 4b + 3 are row r + 8 (b & 1) + 16 (b >> 2) and the columns
// from c + 16 ((b >> 1) & 1) on; a row is spread over four lanes.
const int r0 = int(((lane >> 2) & 4) | ((lane >> 1) & 3));
const int c0 = int((((lane >> 2) & 2) | (lane & 1)) * 4);
float top[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, mass[4] = {};
for (int key = from; key < to; key += TK) {
  const int keys = min(TK, to - key);
  const rows_t tK((device bfloat *)kb + size_t(key) * D, dextents<int32_t, 2>(D, keys));
  const rows_t tV((device bfloat *)vb + size_t(key) * D, dextents<int32_t, 2>(D, keys));
  auto S = opS.template get_destination_cooperative_tensor<rows_t, rows_t, float>();
  opS.run(tQ, tK, S);
  float shrink[4];
  for (int j = 0; j < 4; ++j) {
    const int row = r0 + 8 * j, b = (j & 1) + 4 * (j >> 1);
    float s[8], high = -INFINITY;
    for (int i = 0; i < 8; ++i) {
      const int at = c0 + 16 * (i >> 2) + (i & 3);
      s[i] = row < rows && at < keys
                 ? S[4 * (b + 2 * (i >> 2)) + (i & 3)] * scale[0] +
                       float(mask[(row % L) * T + key + at])
                 : -INFINITY;
      high = max(high, s[i]);
    }
    high = max(high, simd_shuffle_xor(high, 1));
    high = max(high, simd_shuffle_xor(high, 8));
    const float next = max(top[j], high);
    shrink[j] = next == top[j] || next == -INFINITY ? 1.f : fast::exp(top[j] - next);
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
      const float p = s[i] == -INFINITY ? 0.f : fast::exp(s[i] - next);
      sum += p;
      P[row * TK + c0 + 16 * (i >> 2) + (i & 3)] = half(p);
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    mass[j] = mass[j] * shrink[j] + sum;
    top[j] = next;
  }
#define RESCALE(c) O##c[i] *= shrink[((i >> 2) & 1) + 2 * (i >> 4)];
  for (int i = 0; i < 32; ++i) {
    COLUMNS(RESCALE)
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
#define BLEND(c)                   \
  {                                \
    auto vs = tV.slice(c * 32, 0); \
    opO.run(tP, vs, O##c);         \
  }
  COLUMNS(BLEND)
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
const int base = ((kv * 2 + part) * spans + span) * 32;
for (int j = 0; j < 4; ++j)
  if ((lane & 9) == 0) {
    sums[base + r0 + 8 * j] = mass[j];
    tops[base + r0 + 8 * j] = top[j];
  }
for (int i = 0; i < 32; ++i) {
  const int b = i >> 2, row = r0 + 8 * (b & 1) + 16 * (b >> 2);
  const int at = (base + row) * D + c0 + 16 * ((b >> 1) & 1) + (i & 3);
#define STORE(c) partials[at + 32 * c] = O##c[i];
  COLUMNS(STORE)
}
