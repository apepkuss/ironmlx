// Attention of a window's rows over their selected keys in packed 8-bit rows,
// on the M5 tensor units. A threadgroup takes one row, one KV head with its
// eight query heads, and one class of blocks (block % CLASSES): it walks the
// blocks of that class the row selected in order, SLOTS positions a step,
// scores the queries against the positions' codes in one product and adds the
// weighted codes into sums the units keep, each row's scale applied to its
// score or its weight. A position from the window on is the row of the row's
// path there, so a row sums the same positions in the same order whatever
// window it is part of. `queries` holds [KV head][row][query head].
constexpr int D = 256, M = 8, SLOTS = 64;
const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int tid = sg * 32 + lane;
const int seq = queries_shape[1], base = offset[0], words = flags_shape[1];
// One row of threadgroups: the KV head first, then the row, then the part.
const int group = threadgroup_position_in_grid.x;
const int kv = group % 2, row = (group / 2) % seq, part = group / (2 * seq);
const int frozen = prefix_k_shape[2];
const device int *path = slots + row * 9;
const int end = base + path[0] + 1;
threadgroup int8_t stage[SLOTS * D];
threadgroup float4 score_cells[M * SLOTS / 4];
threadgroup float *scores = reinterpret_cast<threadgroup float *>(score_cells);
threadgroup bfloat weights[M * SLOTS];
threadgroup float key_scale[SLOTS], value_scale[SLOTS];
threadgroup int where[SLOTS / 4], filled;
threadgroup uint any[256];
constexpr auto pv = matmul2d_descriptor(
    M, D, SLOTS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv, execution_simdgroups<8>> add;
auto W = tensor(weights, dextents<int, 2>{SLOTS, M}, array<int, 2>{1, SLOTS})
             .template slice<SLOTS, M>(0, 0);
auto KV = tensor(stage, dextents<int, 2>{D, SLOTS}, array<int, 2>{1, D})
              .template slice<D, SLOTS>(0, 0);
auto ST = tensor(scores, dextents<int, 2>{SLOTS, M}, array<int, 2>{1, SLOTS})
              .template slice<SLOTS, M>(0, 0);
auto sum = add.template get_destination_cooperative_tensor<decltype(W), decltype(KV), float>();
for (ushort i = 0; i < sum.get_capacity(); ++i)
  sum[i] = 0;
constexpr auto qk =
    matmul2d_descriptor(M, SLOTS, D, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<qk, execution_simdgroups<8>> score;
auto Q = tensor((device bfloat *)queries + (kv * seq + row) * 8 * D, dextents<int, 2>{D, M},
                array<int, 2>{1, D})
             .template slice<D, M>(0, 0);
// The row's pages of this class, a word a thread.
for (int i = tid; i < words; i += 256)
  any[i] = flags[(row * words + i) * 32 + part];
threadgroup_barrier(mem_flags::mem_threadgroup);
// The address of position `at`'s key and value rows, or null where the
// row does not reach.
const auto key_row = [&](int at) -> const device uchar * {
  if (at >= end)
    return nullptr;
  if (at >= base)
    return window_k + kv * window_k_strides[1] + path[1 + at - base] * window_k_strides[2];
  if (at < frozen)
    return prefix_k + kv * prefix_k_strides[1] + at * prefix_k_strides[2];
  return tail_k + kv * tail_k_strides[1] + (at - frozen) * tail_k_strides[2];
};
const auto value_row = [&](int at) -> const device uchar * {
  if (at >= end)
    return nullptr;
  if (at >= base)
    return window_v + kv * window_v_strides[1] + path[1 + at - base] * window_v_strides[2];
  if (at < frozen)
    return prefix_v + kv * prefix_v_strides[1] + at * prefix_v_strides[2];
  return tail_v + kv * tail_v_strides[1] + (at - frozen) * tail_v_strides[2];
};
float total = 0;
int word = 0;
uint bits = words > 0 ? any[0] : 0u;
for (;;) {
  if (tid == 0) {
    int n = 0;
    while (n < SLOTS / 4) {
      if (bits == 0) {
        if (++word >= words)
          break;
        bits = any[word];
        continue;
      }
      where[n++] = (word * 32 + int(ctz(bits))) * 32 + part;
      bits &= bits - 1;
    }
    filled = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (filled == 0)
    break;
  for (int cell = tid; cell < SLOTS * 8; cell += 256) {
    // Every thread moves 32 codes of a position's key.
    const int slot = cell / 8, c = (cell % 8) * 32;
    const int at = slot / 4 < filled ? where[slot / 4] * 4 + slot % 4 : end;
    const device uchar *k = key_row(at);
    vec<ulong, 4> key = vec<ulong, 4>(0);
    if (k)
      for (int j = 0; j < 4; ++j)
        key[j] = reinterpret_cast<const device ulong *>(k + c)[j];
    if (c == 0) {
      const device uchar *v = value_row(at);
      // No scale marks a position the row does not attend.
      key_scale[slot] = k ? iron_kv_scale(k) * (1.f / 16) : NAN;
      value_scale[slot] = v ? iron_kv_scale(v) : 0.f;
    }
    for (int j = 0; j < 4; ++j)
      reinterpret_cast<threadgroup ulong *>(stage + slot * D + c)[j] = key[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    auto S = score.template get_destination_cooperative_tensor<decltype(Q), decltype(KV), float>();
    score.run(Q, KV, S);
    S.store(ST);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The values replace the keys while eight positions of a query head a
  // thread become weights: each position's, and that times its value row's
  // scale for the product over the codes.
  for (int cell = tid; cell < SLOTS * 8; cell += 256) {
    const int slot = cell / 8, c = (cell % 8) * 32;
    const int at = slot / 4 < filled ? where[slot / 4] * 4 + slot % 4 : end;
    const device uchar *v = value_row(at);
    vec<ulong, 4> value = vec<ulong, 4>(0);
    if (v)
      for (int j = 0; j < 4; ++j)
        value[j] = reinterpret_cast<const device ulong *>(v + c)[j];
    for (int j = 0; j < 4; ++j)
      reinterpret_cast<threadgroup ulong *>(stage + slot * D + c)[j] = value[j];
  }
  for (int cell = tid; cell < M * SLOTS / 8; cell += 256) {
    const int f = cell / (SLOTS / 8), first = (cell % (SLOTS / 8)) * 8;
    for (int j = 0; j < 8; ++j) {
      const int s = first + j;
      const float scale = key_scale[s];
      const float p = isnan(scale) ? 0.f : fast::exp(scores[f * SLOTS + s] * scale);
      scores[f * SLOTS + s] = p;
      weights[f * SLOTS + s] = bfloat(p * value_scale[s]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  add.run(W, KV, sum);
  // A query head's mass in position order.
  if (tid < M)
    for (int s = 0; s < SLOTS; s += 4) {
      const float4 p = *reinterpret_cast<threadgroup float4 *>(scores + tid * SLOTS + s);
      total += p[0];
      total += p[1];
      total += p[2];
      total += p[3];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (ushort i = 0; i < sum.get_capacity(); ++i)
  if (sum.is_valid_element(i)) {
    const auto at = sum.get_multidimensional_index(i);
    const int cell = (row * 16 + kv * 8 + int(at[1])) * CLASSES + part;
    partials[cell * D + int(at[0])] = bfloat(sum[i]);
  }
if (tid < M)
  sums[(row * 16 + kv * 8 + tid) * CLASSES + part] = total;
