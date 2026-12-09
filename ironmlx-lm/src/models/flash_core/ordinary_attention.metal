/*
MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/
// Copyright © 2024 Apple Inc. Adapted from MLX sdpa_vector.h at 65383d68c.
// Keep logical token-to-partial assignment and BF16 intermediate rounding.
const int head = int(threadgroup_position_in_grid.x);
const int block = int(threadgroup_position_in_grid.z) * 4 + simdgroup_index_in_threadgroup;
const int lane = int(thread_index_in_simdgroup);
constexpr int E = D / 32;
float q[E];
float o[E] = {0};
for (int j = 0; j < E; j++)
  q[j] = float(scale[0]) * float(queries[head * D + lane * E + j]);
float maximum = -3.4028234663852886e38f;
float sum = 0;
auto accumulate = [&](int pos) {
  bool tail = pos >= packed_size[0];
  int stride = tail ? packed_size[1] : packed_size[0];
  int offset = ((head / GQA) * stride + pos - (tail ? packed_size[0] : 0)) * D + lane * E;
  auto key = tail ? tail_keys : keys;
  auto value = tail ? tail_values : values;
  float score = 0;
  for (int j = 0; j < E; j++)
    score += q[j] * float(key[offset + j]);
  score = simd_sum(score);
  float next = max(maximum, score);
  float factor = fast::exp(maximum - next);
  float exp_score = fast::exp(score - next);
  maximum = next;
  sum = sum * factor + exp_score;
  for (int j = 0; j < E; j++)
    o[j] = o[j] * factor + exp_score * float(value[offset + j]);
};

for (int i = block; i < int(n_keys[0]); i += 32 * BLOCKS) {
  uint present = page_map[(i / (32 * BLOCKS)) * (BLOCKS / RATIO) + block / RATIO];
  while (present) {
    int pos = i + int(ctz(present)) * BLOCKS;
    if (pos < int(n_keys[0]))
      accumulate(pos);
    present &= present - 1;
  }
}
if (lane == 0) {
  sums[head * BLOCKS + block] = sum;
  maxs[head * BLOCKS + block] = maximum;
}
int dst = (((head * (BLOCKS / 32) + block / 32) * 32 + lane) * 32 + block % 32) * E;
for (int j = 0; j < E; j++)
  partials[dst + j] = T(o[j]);
