// Attention of a window's rows over their selected keys: one SIMD group sums
// one class of one row's positions (position % CLASSES) for HEADS heads that
// share a KV head. Scores stay within the range of exp() (both sides are RMS
// normalized), so the weights need no running maximum, and the classes of a
// row depend on its own positions alone.
constexpr int D = 256, N = D / 32;
const int lane = thread_index_in_simdgroup;
const int first = int(thread_position_in_grid.y) * HEADS;
const int row = int(thread_position_in_grid.x) / 32, cls = int(thread_position_in_grid.z);
const int seq = queries_shape[2], base = offset[0], words = flags_shape[1];
const int frozen = prefix_k_shape[2], kv = first / 8;
const device int *path = slots + row * 9;
const int end = base + path[0] + 1;
typedef vec<bfloat, 4> half_row;
float4 query[HEADS][N / 4], kept[HEADS][N / 4] = {};
float total[HEADS] = {};
for (int h = 0; h < HEADS; ++h)
  for (int j = 0; j < N / 4; ++j)
    query[h][j] = float4(reinterpret_cast<const device half_row *>(
                      queries + ((first + h) * seq + row) * D + lane * N)[j]) *
                  (1.f / 16);
for (int word = 0; word < words; ++word) {
  uint bits = flags[(row * words + word) * 32 + (cls / 4) % 32];
  while (bits != 0) {
    const int at = (word * 32 + int(ctz(bits))) * 128 + cls;
    bits &= bits - 1;
    if (at >= end)
      break;
    const device bfloat *k, *v;
    if (at >= base) {
      const int slot = path[1 + at - base];
      k = window_k + kv * window_k_strides[1] + slot * window_k_strides[2];
      v = window_v + kv * window_v_strides[1] + slot * window_v_strides[2];
    } else if (at < frozen) {
      k = prefix_k + kv * prefix_k_strides[1] + at * prefix_k_strides[2];
      v = prefix_v + kv * prefix_v_strides[1] + at * prefix_v_strides[2];
    } else {
      k = tail_k + kv * tail_k_strides[1] + (at - frozen) * tail_k_strides[2];
      v = tail_v + kv * tail_v_strides[1] + (at - frozen) * tail_v_strides[2];
    }
    float4 key[N / 4], value[N / 4];
    for (int j = 0; j < N / 4; ++j) {
      key[j] = float4(reinterpret_cast<const device half_row *>(k + lane * N)[j]);
      value[j] = float4(reinterpret_cast<const device half_row *>(v + lane * N)[j]);
    }
    for (int h = 0; h < HEADS; ++h) {
      float score = 0;
      for (int j = 0; j < N / 4; ++j)
        score += dot(query[h][j], key[j]);
      const float p = fast::exp(simd_sum(score));
      total[h] += p;
      for (int j = 0; j < N / 4; ++j)
        kept[h][j] = fma(float4(p), value[j], kept[h][j]);
    }
  }
}
for (int h = 0; h < HEADS; ++h) {
  const int at = (row * 16 + first + h) * CLASSES + cls;
  if (lane == 0)
    sums[at] = total[h];
  for (int j = 0; j < N / 4; ++j)
    reinterpret_cast<device half_row *>(partials + at * D + lane * N)[j] = half_row(kept[h][j]);
}
