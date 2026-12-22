// Prefill index scores on the M5 tensor units. Each SIMD group holds 16
// query rows and each tile 32 pooled keys: S_h = Q_h K^T for the four index
// heads, then the reference ReLU (NaN passes through), head sum from zero in
// head order and division by the scale. Only the order of each 128-term dot
// product differs from MLX's FP32 matmul.
constexpr int D = 128, TK = 32, QG = 64;
const int seq = dims[0], blocks = dims[1], padded = dims[2];
const ushort lane = thread_index_in_simdgroup;
const ushort sg = simdgroup_index_in_threadgroup;
const int tid = thread_position_in_threadgroup.x;
const int q0 = threadgroup_position_in_grid.y * QG + sg * 16;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const float divisor = scale[0];

threadgroup bfloat K[TK * D];
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(K, dextents<int32_t, 2>(D, TK));
constexpr auto dS = matmul2d_descriptor(16, TK, D, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dS, execution_simdgroup> opS;

for (int t = 0; t < TILES; t++) {
  const int k0 = (threadgroup_position_in_grid.x * TILES + t) * TK;
  if (k0 >= blocks)
    break;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < TK * D / 8; e += 128) {
    const int key = k0 + e / 16, col = (e % 16) * 8;
    ((threadgroup vec<bfloat, 8> *)K)[e] =
        key < blocks ? *(const device vec<bfloat, 8> *)(keys + size_t(key) * D + col) : vec<bfloat, 8>(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[16];
  for (int i = 0; i < 16; i++)
    acc[i] = 0.0f;
  for (int h = 0; h < 4; h++) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        (device bfloat *)query + (size_t(h) * padded + q0) * D, dextents<int32_t, 2>(D, 16),
        array<int32_t, 2>({1, D}));
    auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    for (int i = 0; i < 16; i++)
      S[i] = 0.0f;
    opS.run(tQ, tK, S);
    for (int i = 0; i < 16; i++) {
      const float v = S[i];
      acc[i] += isnan(v) ? v : (v > 0.f ? v : 0.f);
    }
  }
  // Element i is row fm + 8 * ((i >> 2) & 1), key (i >> 3) * 16 + fn + (i & 3).
  uint best[2] = {0u, 0u};
  for (int i = 0; i < 16; i++) {
    const int q = q0 + fm + 8 * ((i >> 2) & 1);
    const int k = k0 + (i >> 3) * 16 + fn + (i & 3);
    const float v = acc[i] / divisor;
    if (q < seq && k < blocks)
      scores[size_t(q) * blocks + k] = v;
    // As the page selection orders scores.
    best[(i >> 2) & 1] = max(best[(i >> 2) & 1], isnan(v) ? 0xffffffffu : as_type<uint>(max(0.f, v)));
  }
  // A row's 32 keys of the tile sit on the four lanes that differ in bits 0
  // and 3: its peak lets the selection skip the tile.
  for (int side = 0; side < 2; side++) {
    uint peak = max(best[side], simd_shuffle_xor(best[side], ushort(1)));
    peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
    const int q = q0 + fm + 8 * side;
    if ((lane & 9) == 0 && q < seq)
      peaks[size_t(q) * dims[3] + k0 / TK] = peak;
  }
}
