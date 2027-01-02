// Up to ROWS window rows and one KV head's attention over one class of 64-key
// runs (run % CLASSES), on the M5 tensor units. Runs and their blocks of 16
// sit at multiples of their size from the start of the text, and the units
// add a block's products in a fixed tree and the blocks one by one onto the
// running sum, so a key a row does not see adds an exact zero: a row's bits
// depend neither on the rows beside it nor on what the cache still holds.
// Queries and keys are RMS normalized, which keeps exp() of every score in
// range, so no running maximum is needed.
constexpr int D = 128, EACH = 16, B = 16, DIMS = 32, M = ROWS * EACH;
const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
// Threadgroup `slot` takes the class of run params[8] + slot: the classes that
// hold a run of this window come first, and only params[9] of them are run.
const int slot = threadgroup_position_in_grid.x, live = params[9];
const int cls = (params[8] + slot) % CLASSES, kv = threadgroup_position_in_grid.z;
const int rows = params[0], base = params[1], held = params[2], runs = params[3], own = params[4];
const int window = params[5], padded = params[6];
const float scale = as_type<float>(params[7]);
const int first = threadgroup_position_in_grid.y * ROWS, count = min(ROWS, rows - first);
int end = 0, start = INT_MAX;
int ends[ROWS], starts[ROWS];
for (int r = 0; r < ROWS; ++r) {
  ends[r] = r < count ? base + paths[(first + r) * STRIDE] + 1 : 0;
  starts[r] = max(held, window > 0 ? ends[r] - window : 0);
  if (r < count) {
    end = max(end, ends[r]);
    start = min(start, starts[r]);
  }
}
threadgroup bfloat weight[M * 64];
threadgroup float mass[4 * M];

constexpr auto score_desc = matmul2d_descriptor(
    M, B, D, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr auto run_desc = matmul2d_descriptor(
    M, DIMS, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<score_desc, execution_simdgroup> score_op;
matmul2d<run_desc, execution_simdgroup> run_op;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> Rows;
auto Q = Rows((device bfloat *)queries + (kv * padded + first) * EACH * D,
    dextents<int32_t, 2>(D, M));
auto W = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
    weight, dextents<int32_t, 2>(64, M));
auto like = Rows((device bfloat *)v, dextents<int32_t, 2>(D, 64)).slice(0, 0);
auto acc = run_op.template get_destination_cooperative_tensor<decltype(W), decltype(like), float>();
for (ushort i = 0; i < acc.get_capacity(); ++i)
  acc[i] = 0;
float total[M / 32 + 1] = {};

const int lowest = start / 64;
for (int index = lowest + (cls - lowest % CLASSES + CLASSES) % CLASSES; index * 64 < end;
     index += CLASSES) {
  const int run = index * 64;
  const bool open = index >= base / 64;
  // The rows of a tree each read the window's keys along their own path.
  const int passes = open && own > 1 ? count : 1;
  for (int pass = 0; pass < passes; ++pass) {
    if (passes > 1 && run >= ends[pass])
      continue;
    const device bfloat *keys = own_k, *values = own_v;
    int step_k = D, step_v = D;
    if (open || run < held) {
      const int which = open ? (own > 1 ? first + pass : 0) * runs + index - base / 64 : own * runs;
      keys += (which * 2 + kv) * 64 * D;
      values += (which * 2 + kv) * 64 * D;
    } else {
      step_k = k_strides[2], step_v = v_strides[2];
      keys = k + kv * k_strides[1] + int64_t(run - held) * step_k;
      values = v + kv * v_strides[1] + int64_t(run - held) * step_v;
    }
    auto K = Rows((device bfloat *)keys + sg * B * step_k, dextents<int32_t, 2>(D, B),
        array<int32_t, 2>({1, step_k}));
    auto S = score_op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
    score_op.run(Q, K, S);
    for (ushort i = 0; i < S.get_capacity(); ++i)
      if (S.is_valid_element(i)) {
        const auto to = S.get_multidimensional_index(i);
        const int r = to[1] / EACH, key = sg * B + to[0], pos = run + key;
        const bool read = (passes == 1 || r == pass) && pos >= starts[r] && pos < ends[r];
        weight[to[1] * 64 + key] = bfloat(read ? fast::exp(S[i] * scale) : 0.f);
      }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int l = lane; l < M; l += 32) {
      float sum = 0;
      for (int i = 0; i < B; ++i)
        sum += float(weight[l * 64 + sg * B + i]);
      mass[sg * M + l] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int l = lane, n = 0; l < M; l += 32, ++n)
      for (int b = 0; b < 4; ++b)
        total[n] += mass[b * M + l];
    auto V = Rows((device bfloat *)values, dextents<int32_t, 2>(D, 64),
        array<int32_t, 2>({1, step_v}));
    auto part = V.slice(sg * DIMS, 0);
    run_op.run(W, part, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
for (ushort i = 0; i < acc.get_capacity(); ++i)
  if (acc.is_valid_element(i)) {
    const auto to = acc.get_multidimensional_index(i);
    const int r = to[1] / EACH, h = kv * EACH + to[1] % EACH;
    if (r < count)
      partials[(((first + r) * 32 + h) * live + slot) * D + sg * DIMS + to[0]] = acc[i];
  }
if (sg == 0)
  for (int l = lane, n = 0; l < M; l += 32, ++n)
    if (l / EACH < count)
      sums[((first + l / EACH) * 32 + kv * EACH + l % EACH) * live + slot] = total[n];
