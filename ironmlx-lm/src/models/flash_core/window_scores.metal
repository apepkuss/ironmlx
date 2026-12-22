// Block scores of a window's rows on the M5 tensor units: every SIMD group
// takes 32 blocks for eight rows of four index heads, so all rows share one
// read of the pooled keys. An element's dot product runs over the head
// dimension alone: it has the same bits in every window. `peaks` is the best
// score of each tile of 32 blocks, which lets the selection skip most tiles.
constexpr int D = 128, B = 32, HEADS = 4, M = 8 * HEADS;
const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int tid = sg * 32 + lane;
const int seq = query_shape[2], first = keys_shape[2], second = blocks[0] - first;
// The tail starts a threadgroup of its own, so each has one open tile at most.
const int tiles = (first + GROUPS * B - 1) / (GROUPS * B) * GROUPS;
const int at = threadgroup_position_in_grid.x * GROUPS + sg;
threadgroup bfloat rows[M * D], pad[B * D];
threadgroup float product[GROUPS * M * B];
// Queries by row, then head.
for (int i = tid; i < M * D / 4; i += GROUPS * 32) {
  const int line = i / (D / 4), row = line / HEADS, head = line % HEADS, c = (i % (D / 4)) * 4;
  reinterpret_cast<threadgroup bfloat4 *>(rows + line * D + c)[0] =
      row < seq ? *reinterpret_cast<const device bfloat4 *>(query + (head * seq + row) * D + c)
                : bfloat4(0);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const bool in_tail = at >= tiles;
const int from = (in_tail ? at - tiles : at) * B, count = min(B, (in_tail ? second : first) - from);
if (count <= 0)
  return;
const device bfloat *source = (in_tail ? tail : keys) + from * D;
constexpr auto desc =
    matmul2d_descriptor(M, B, D, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
auto Q = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
    rows, dextents<int32_t, 2>(D, M));
threadgroup float *mine = product + sg * M * B;
auto keep = [&](thread auto &S) {
  for (ushort i = 0; i < S.get_capacity(); ++i)
    if (S.is_valid_element(i)) {
      const auto p = S.get_multidimensional_index(i);
      mine[p[1] * B + p[0]] = max(0.f, S[i]);
    }
};
if (count == B) {
  auto K = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
      (device bfloat *)source, dextents<int32_t, 2>(D, B));
  auto S = op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
  op.run(Q, K, S);
  keep(S);
} else {
  for (int i = lane; i < B * D / 4; i += 32)
    reinterpret_cast<threadgroup bfloat4 *>(pad)[i] =
        i < count * D / 4 ? reinterpret_cast<const device bfloat4 *>(source)[i] : bfloat4(0);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  auto K = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
      pad, dextents<int32_t, 2>(D, B));
  auto S = op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
  op.run(Q, K, S);
  keep(S);
}
simdgroup_barrier(mem_flags::mem_threadgroup);
for (int r = 0; r < seq; ++r) {
  float sum = 0;
  for (int h = 0; h < HEADS; ++h)
    sum += mine[(r * HEADS + h) * B + min(lane, B - 1)];
  sum /= scale[0];
  if (lane < count)
    scores[r * blocks[0] + (in_tail ? first : 0) + from + lane] = sum;
  // The tile's best block, as the selection orders scores.
  const uint best =
      simd_max(lane < count ? (isnan(sum) ? 0xffffffffu : as_type<uint>(max(0.f, sum))) : 0u);
  if (lane == 0)
    peaks[r * blocks[1] + at] = best;
}
