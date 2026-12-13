// Normalizes the pair span state into the pair kernel's output layout.
constexpr int D = 256;
const ushort lane = thread_index_in_simdgroup;
const int group = threadgroup_position_in_grid.y;
const int pair = group % PAIRS;
const int kv = group / PAIRS;
const int qa = 2 * pair, qb = qa + 1;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const size_t at = size_t(group) * 32 + lane;
for (int half_row = 0; half_row < 2; half_row++) {
  const int query = half_row ? qb : qa;
  if (query >= Q_LEN)
    continue;
  const float l = l_in[at * 2 + half_row];
  const float inv = l == 0.0f ? 0.0f : 1.0f / l;
  device bfloat *dst = out + ((kv * 8 + fm) * Q_LEN + query) * D;
  for (int q = half_row; q < 16; q += 2) {
    for (int j = 0; j < 4; j++) {
      dst[(q >> 1) * 16 + fn + j] = bfloat(o_in[at * 128 + 4 * q + j] * inv);
      dst[128 + (q >> 1) * 16 + fn + j] = bfloat(o_in[at * 128 + 64 + 4 * q + j] * inv);
    }
  }
}
