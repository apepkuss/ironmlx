// Two adjacent queries attend the union of their page selections over
// packed 8-bit keys and values (flash_core::kv_pack), in integer products
// on the M5 tensor units. A threadgroup of eight SIMD groups serves the
// eight query heads of one KV head for both queries, STEP pages at a time,
// and a last entry holds the incomplete block before each end, as the
// reference kernel attends it.
//
// A query head and a row of softmax weights each become 16-bit codes of
// their largest element, split into a high and a low byte: the 16 rows of
// a product are the eight heads' high bytes, then their low bytes, and the
// two sums join as high * 256 + low. A row's scale goes onto its score, a
// value row's onto the score as well (as a power of two), so the weights
// are coded as they multiply the value codes.
//
// For scores a SIMD group takes eight pages of the step over all
// dimensions; for values it takes 32 dimensions over all the step's keys.
// The codes go from the rows into the tensor units' registers as they are:
// of a 16x32 product a lane owns rows y and y + 8 (a head's two bytes) and
// two runs of four columns, at x and x + 16; of the keys it owns tokens
// y + 8 a and the same runs of dimensions.
constexpr int D = 256, M = 16, R = 2, STEP = 64, TOK = STEP * 4, STAGE = 64, ROW_BYTES = 264;
constexpr float CODE = 127 * 256 + 127, NONE = -0x1p100f, LEAST = 0x1p-60f;
constexpr float LOG2E = 1.4426950408889634f;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int pair = threadgroup_position_in_grid.y % PAIRS;
const int kv = threadgroup_position_in_grid.y / PAIRS;
const int qa = 2 * pair, qb = qa + 1;
const int end_a = ends[qa];
const int end_b = qb < Q_LEN ? ends[qb] : 0;
const int size = ksize[0];
const int listed = counts[pair];
const int tail = (end_a / 4) * 4;
const bool b_open = end_b / 4 * 4 == tail;
const ushort y = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
const ushort x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4;

threadgroup int8_t codes[R * M * D];
threadgroup int8_t weights[R * M * TOK];
threadgroup int rows_of[TOK];
threadgroup float query_scale[R * 8];
threadgroup uchar query_bad[R * 8];
threadgroup float heights[8 * R * 8];
threadgroup float added[8 * R * 8];

// The SIMD group codes its head of both queries.
const device bfloat *qbase = queries + size_t(pair * 2 + kv) * M * D;
for (ushort r = 0; r < R; ++r) {
  const device vec<bfloat, 4> *row =
      reinterpret_cast<const device vec<bfloat, 4> *>(qbase + (r * 8 + sg) * D);
  const vec<bfloat, 4> raw[2] = {row[lane], row[lane + 32]};
  const float4 value[2] = {float4(raw[0]), float4(raw[1])};
  const float4 size4 = max(abs(value[0]), abs(value[1]));
  const float largest = simd_max(max(max(size4.x, size4.y), max(size4.z, size4.w)));
  // Fast math may fold isnan away: read the exponent bits.
  uint bad = 0;
  for (ushort k = 0; k < 2; ++k)
    for (ushort i = 0; i < 4; ++i)
      bad |= uint((as_type<ushort>(raw[k][i]) & 0x7F80u) == 0x7F80u);
  bad = simd_or(bad);
  const float inverse = largest > 0x1p-100f ? CODE / largest : 0.0f;
  for (ushort k = 0; k < 2; ++k) {
    const int4 code = int4(clamp(rint(value[k] * inverse), -CODE, CODE)), high = (code + 128) >> 8;
    *reinterpret_cast<threadgroup char4 *>(codes + (r * M + sg) * D + 4 * (lane + 32 * k)) = char4(high);
    *reinterpret_cast<threadgroup char4 *>(codes + (r * M + 8 + sg) * D + 4 * (lane + 32 * k)) =
        char4(code - high * 256);
  }
  if (lane == 0) {
    // Scores come out as powers of two.
    query_scale[r * 8 + sg] = float(scale[0]) * LOG2E * largest / CODE;
    query_bad[r * 8 + sg] = uchar(bad);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto dS = matmul2d_descriptor(M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dO = matmul2d_descriptor(M, 32, STAGE, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dS, execution_simdgroup> qk;
matmul2d<dO, execution_simdgroup> pv;
typedef tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> Bytes;
typedef decltype(qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int>()) Keys;
typedef decltype(pv.template get_right_input_cooperative_tensor<int8_t, int8_t, int>()) Values;
const device uchar *kbase = keys + size_t(kv) * size * ROW_BYTES;
const device uchar *vbase = values + size_t(kv) * size * ROW_BYTES;

// Entry `index` of the walk: its first position, or -1 past the walk, and
// which of the two queries selected it.
struct Entry {
  int pos;
  bool a, b;
};
const auto entry_at = [&](int index) __attribute__((always_inline)) {
  Entry e{-1, false, false};
  if (index < listed) {
    const int word = pages[pair * 1024 + index];
    e.pos = (word >> 2) * 4;
    e.a = word & 1;
    e.b = word & 2;
  } else if (index == listed) {
    e.pos = tail;
    e.a = true;
    e.b = b_open;
  }
  return e;
};
// The high and low sums of run c of a lane's fragment, joined.
#define JOINED(t, c)                                                                       \
  (int4(t[8 * c], t[8 * c + 1], t[8 * c + 2], t[8 * c + 3]) * 256 +                        \
   int4(t[8 * c + 4], t[8 * c + 5], t[8 * c + 6], t[8 * c + 7]))

float reference[R], total[R];
float4 running[R][2];
for (ushort r = 0; r < R; ++r) {
  reference[r] = NONE;
  total[r] = 0.0f;
  running[r][0] = running[r][1] = float4(0.0f);
}
for (int first = 0; first <= listed; first += STEP) {
  // Scores: the SIMD group's eight entries. The lane's keys are tokens
  // y + 8 a of them; one nobody attends reads the head's first row and
  // weighs nothing.
  const bool reads = first + sg * 8 <= listed;
  int mine[4];
  for (ushort a = 0; a < 4; ++a) {
    const Entry e = entry_at(first + sg * 8 + (y >> 2) + 2 * a);
    const int pos = e.pos + (y & 3);
    const bool seen = e.pos >= 0 && pos < size && ((e.a && pos < end_a) || (e.b && pos < end_b));
    mine[a] = seen ? pos : 0;
    if (x == 0)
      rows_of[sg * 32 + y + 8 * a] = mine[a];
  }
  auto S0 = qk.template get_destination_cooperative_tensor<Bytes, Keys, int>();
  auto S1 = qk.template get_destination_cooperative_tensor<Bytes, Keys, int>();
  for (ushort e = 0; e < 16; ++e)
    S0[e] = S1[e] = 0;
  if (reads) {
#pragma clang loop unroll(disable)
    for (ushort d = 0; d < D; d += 32) {
      auto k8 = qk.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
#pragma unroll
      for (ushort run = 0; run < 2; ++run)
#pragma unroll
        for (ushort a = 0; a < 4; ++a) {
          const char4 c = *reinterpret_cast<const device char4 *>(
              kbase + size_t(mine[a]) * ROW_BYTES + d + x + 16 * run);
#pragma unroll
          for (ushort j = 0; j < 4; ++j)
            k8[16 * run + 4 * a + j] = c[j];
        }
      Bytes q0(codes + d, dextents<int32_t, 2>(32, M), array<int32_t, 2>({1, D}));
      Bytes q1(codes + M * D + d, dextents<int32_t, 2>(32, M), array<int32_t, 2>({1, D}));
      qk.run(q0, k8, S0);
      qk.run(q1, k8, S1);
    }
  }
  // The lane's scores are head y's over entries x / 4 and x / 4 + 4 of the
  // SIMD group, four tokens each.
  float4 height[R][2], inverse_scales[2];
  float most[R] = {NONE, NONE};
  uint poison = 0;
  for (ushort c = 0; c < 2; ++c) {
    const Entry e = entry_at(first + sg * 8 + (x >> 2) + 4 * c);
    const int4 pos = e.pos + int4(0, 1, 2, 3);
    const bool4 held = bool4(e.pos >= 0) && pos < size;
    const bool4 seen[R] = {held && bool4(e.a) && pos < end_a, held && bool4(e.b) && pos < end_b};
    const bool4 any_seen = seen[0] || seen[1];
    float4 key_scales(0.0f), value_scales(1.0f);
    uint4 scale_bits(0);
    for (ushort j = 0; j < 4; ++j)
      if (any_seen[j]) {
        key_scales[j] = iron_kv_scale(kbase + size_t(pos[j]) * ROW_BYTES);
        value_scales[j] = iron_kv_scale(vbase + size_t(pos[j]) * ROW_BYTES);
        scale_bits[j] = uint((as_type<uint>(key_scales[j]) & 0x7F800000u) == 0x7F800000u ||
                             (as_type<uint>(value_scales[j]) & 0x7F800000u) == 0x7F800000u);
      }
    const float4 counted = max(value_scales, LEAST), lift = log2(counted);
    inverse_scales[c] = 1.0f / counted;
    for (ushort r = 0; r < R; ++r) {
      const float4 score = float4(r ? JOINED(S1, c) : JOINED(S0, c));
      height[r][c] = select(float4(NONE), fma(score, key_scales * query_scale[r * 8 + y], lift), seen[r]);
      most[r] = max(most[r], max(max(height[r][c].x, height[r][c].y), max(height[r][c].z, height[r][c].w)));
      poison |= uint(any(seen[r] && scale_bits != 0u)) << r;
    }
  }
  for (ushort r = 0; r < R; ++r) {
    float largest = max(most[r], simd_shuffle_xor(most[r], 1));
    largest = max(largest, simd_shuffle_xor(largest, 8));
    if (x == 0)
      heights[(sg * R + r) * 8 + y] = largest;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float top[R];
  for (ushort r = 0; r < R; ++r) {
    top[r] = NONE;
    for (ushort s = 0; s < 8; ++s)
      top[r] = max(top[r], heights[(s * R + r) * 8 + y]);
    float sum = 0.0f;
    for (ushort c = 0; c < 2; ++c) {
      const float4 weight = select(CODE * fast::exp2(height[r][c] - top[r]), float4(0.0f), height[r][c] == NONE);
      sum += dot(weight, inverse_scales[c]);
      const int4 code = int4(rint(weight)), high = (code + 128) >> 8;
      const ushort token = (sg * 8 + (x >> 2) + 4 * c) * 4;
      *reinterpret_cast<threadgroup char4 *>(weights + (r * M + y) * TOK + token) = char4(high);
      *reinterpret_cast<threadgroup char4 *>(weights + (r * M + 8 + y) * TOK + token) = char4(code - high * 256);
    }
    // A row that is not finite leaves its queries not finite.
    if ((poison >> r) & 1u)
      sum = as_type<float>(0x7FC00000u);
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (x == 0)
      added[(sg * R + r) * 8 + y] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Values: the SIMD group's 32 dimensions over the step's tokens.
  auto O0 = pv.template get_destination_cooperative_tensor<Bytes, Values, int>();
  auto O1 = pv.template get_destination_cooperative_tensor<Bytes, Values, int>();
  for (ushort e = 0; e < 16; ++e)
    O0[e] = O1[e] = 0;
#pragma clang loop unroll(disable)
  for (ushort stage = 0; stage < TOK / STAGE; ++stage) {
    if (first + stage * (STAGE / 4) > listed)
      break;
    auto v8 = pv.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
#pragma unroll
    for (ushort e = 0; e < 2 * STAGE; e += 4) {
      const auto index = v8.get_multidimensional_index(e);
      const char4 c = *reinterpret_cast<const device char4 *>(
          vbase + size_t(rows_of[stage * STAGE + ushort(index[1])]) * ROW_BYTES + sg * 32 + ushort(index[0]));
#pragma unroll
      for (ushort j = 0; j < 4; ++j)
        v8[e + j] = c[j];
    }
    Bytes w0(weights + stage * STAGE, dextents<int32_t, 2>(STAGE, M), array<int32_t, 2>({1, TOK}));
    Bytes w1(weights + M * TOK + stage * STAGE, dextents<int32_t, 2>(STAGE, M), array<int32_t, 2>({1, TOK}));
    pv.run(w0, v8, O0);
    pv.run(w1, v8, O1);
  }
  for (ushort r = 0; r < R; ++r) {
    float sum = 0.0f;
    for (ushort s = 0; s < 8; ++s)
      sum += added[(s * R + r) * 8 + y];
    const float next = max(reference[r], top[r]);
    const float keep = fast::exp2(reference[r] - next), add = fast::exp2(top[r] - next);
    reference[r] = next;
    total[r] = total[r] * keep + sum * add;
    for (ushort c = 0; c < 2; ++c)
      running[r][c] = fma(running[r][c], float4(keep), float4(r ? JOINED(O1, c) : JOINED(O0, c)) * add);
  }
  // The next step overwrites the weights and rows: every lane must be past
  // the products.
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (ushort r = 0; r < R; ++r) {
  const int query = r ? qb : qa;
  if (query >= Q_LEN)
    continue;
  device bfloat *dst = out + (size_t(kv * 8 + y) * Q_LEN + query) * D + sg * 32 + x;
  for (ushort c = 0; c < 2; ++c) {
    const vec<bfloat, 4> value = vec<bfloat, 4>(total[r] == 0.0f ? float4(0.0f) : running[r][c] / total[r]);
    if (query_bad[r * 8 + y])
      *reinterpret_cast<device ushort4 *>(dst + 16 * c) = ushort4(0x7FC0);
    else
      *reinterpret_cast<device vec<bfloat, 4> *>(dst + 16 * c) = value;
  }
}
