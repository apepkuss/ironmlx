// ROWS window rows and one KV head's attention over one class of 64-key runs
// (run % CLASSES), on the M5 tensor units. Runs and their blocks of 16 sit at
// multiples of their size, and the units add a block's products in a fixed
// tree and the blocks one by one onto the running sum, so a key a row skips
// adds an exact zero: a row's bits depend neither on the rows beside it nor on where the
// committed history ends. Scores stay within the range of exp() (both sides
// are RMS normalized), so no running maximum is needed.
constexpr int D = 256, B = 16, HEADS = 8, DIMS = 64, M = ROWS * HEADS;
const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int cls = threadgroup_position_in_grid.x, first = threadgroup_position_in_grid.y * ROWS;
const int kv = threadgroup_position_in_grid.z;
const int seq = queries_shape[2], base = offset[0], words = flags_shape[1];
const int frozen = prefix_k_shape[2], count = min(ROWS, seq - first);
int end = 0;
for (int r = 0; r < count; ++r)
  end = max(end, base + slots[(first + r) * 9] + 1);
threadgroup bfloat weight[M * 64];
threadgroup float mass[4 * M];
threadgroup bfloat queries_of[M * D];

constexpr auto score_desc = matmul2d_descriptor(
    M, B, D, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto run_desc = matmul2d_descriptor(
    M, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<score_desc, execution_simdgroup> score_op;
matmul2d<run_desc, execution_simdgroup> run_op;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Rows;
// The group's queries by row, then head.
for (int i = sg * 32 + lane; i < M * D / 8; i += 128) {
  const int line = i / (D / 8), r = line / HEADS, c = i % (D / 8) * 8;
  reinterpret_cast<threadgroup vec<bfloat, 8> *>(queries_of + line * D + c)[0] = r < count
      ? *reinterpret_cast<const device vec<bfloat, 8> *>(queries + ((kv * HEADS + line % HEADS) * seq + first + r) * D + c)
      : vec<bfloat, 8>(0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
auto Q = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(queries_of, dextents<int32_t, 2>(D, M));
auto W = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
    weight, dextents<int32_t, 2>(64, M));
auto like = Rows((device bfloat *)prefix_v, dextents<int32_t, 2>(D, 64)).slice(0, 0);
auto acc0 = run_op.template get_destination_cooperative_tensor<decltype(W), decltype(like), float>();
auto acc1 = run_op.template get_destination_cooperative_tensor<decltype(W), decltype(like), float>();
for (ushort i = 0; i < acc0.get_capacity(); ++i)
  acc0[i] = acc1[i] = 0;
float total[ROWS * HEADS / 32 + 1] = {};

for (int run = cls * 64; run < end; run += CLASSES * 64) {
  const int page = run / 4;
  // The sixteen pages of the run each row reads.
  uint pages_of[ROWS], all = 0;
  for (int r = 0; r < ROWS; ++r) {
    const uint flag = r < count && lane < 16 && run + lane * 4 < base + slots[(first + r) * 9] + 1
        ? (flags[((first + r) * words + page / 1024) * 32 + page % 32 + lane] >> (page / 32 % 32)) & 1
        : 0;
    pages_of[r] = simd_or(flag << lane);
    all |= pages_of[r];
  }
  if (all == 0)
    continue;
  // Rows read the same keys up to the window; past it each reads its own.
  const bool whole = run + 64 <= base;
  const bool in_prefix = whole && run + 64 <= frozen, in_tail = whole && run >= frozen;
  const int passes = whole ? 1 : count;
  for (int pass = 0; pass < passes; ++pass) {
    if (!whole && pages_of[pass] == 0)
      continue;
    // Where the run's keys and values lie and how far apart.
    const device bfloat *keys = own_k, *values = own_v;
    int step_k = D, step_v = D;
    if (in_prefix) {
      step_k = prefix_k_strides[2], step_v = prefix_v_strides[2];
      keys = prefix_k + kv * prefix_k_strides[1] + (int64_t)run * step_k;
      values = prefix_v + kv * prefix_v_strides[1] + (int64_t)run * step_v;
    } else if (in_tail) {
      step_k = tail_k_strides[2], step_v = tail_v_strides[2];
      keys = tail_k + kv * tail_k_strides[1] + (int64_t)(run - frozen) * step_k;
      values = tail_v + kv * tail_v_strides[1] + (int64_t)(run - frozen) * step_v;
    } else {
      const int held = whole ? seq * RUNS : (first + pass) * RUNS + (run - base / 64 * 64) / 64;
      keys += (held * 2 + kv) * 64 * D;
      values += (held * 2 + kv) * 64 * D;
    }
    float sum[ROWS * HEADS / 32 + 1] = {};
    const uint mine = ((whole ? all : pages_of[pass]) >> (sg * 4)) & 15;
    if (mine != 0) {
      auto K = Rows((device bfloat *)keys + sg * B * step_k, dextents<int32_t, 2>(D, B),
          array<int32_t, 2>({1, step_k}));
      auto S = score_op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
      score_op.run(Q, K, S);
      for (ushort i = 0; i < S.get_capacity(); ++i)
        if (S.is_valid_element(i)) {
          const auto to = S.get_multidimensional_index(i);
          const int r = to[1] / HEADS, key = sg * B + to[0];
          const bool read = r < count && (whole || r == pass) && (pages_of[r] >> (key / 4)) & 1 &&
              run + key < base + slots[(first + r) * 9] + 1;
          weight[to[1] * 64 + key] = bfloat(read ? fast::exp(S[i] * (1.f / 16)) : 0.f);
        }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int l = lane, n = 0; l < M; l += 32, ++n)
        for (int i = 0; i < B; ++i)
          sum[n] += float(weight[l * 64 + sg * B + i]);
    } else {
      for (int l = lane; l < M; l += 32)
        for (int i = 0; i < B / 8; ++i)
          reinterpret_cast<threadgroup vec<uint, 4> *>(weight + l * 64 + sg * B)[i] = vec<uint, 4>(0);
    }
    for (int l = lane, n = 0; l < M; l += 32, ++n)
      mass[sg * M + l] = sum[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int l = lane, n = 0; l < M; l += 32, ++n)
      for (int b = 0; b < 4; ++b)
        total[n] += mass[b * M + l];
    auto V = Rows((device bfloat *)values, dextents<int32_t, 2>(D, 64),
        array<int32_t, 2>({1, step_v}));
    auto a = V.slice(sg * DIMS, 0), b = V.slice(sg * DIMS + 32, 0);
    run_op.run(W, a, acc0);
    run_op.run(W, b, acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
for (ushort i = 0; i < acc0.get_capacity(); ++i)
  if (acc0.is_valid_element(i)) {
    const auto to = acc0.get_multidimensional_index(i);
    const int r = to[1] / HEADS;
    if (r >= count)
      continue;
    device bfloat *line = partials +
        (((first + r) * 16 + kv * HEADS + int(to[1]) % HEADS) * CLASSES + cls) * D + sg * DIMS + int(to[0]);
    line[0] = bfloat(acc0[i]);
    line[32] = bfloat(acc1[i]);
  }
if (sg == 0)
  for (int l = lane, n = 0; l < M; l += 32, ++n)
    if (l / HEADS < count)
      sums[((first + l / HEADS) * 16 + kv * HEADS + l % HEADS) * CLASSES + cls] = total[n];
