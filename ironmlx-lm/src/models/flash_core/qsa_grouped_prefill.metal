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
// Each SIMD group owns the same interleaved positions as the reference.
// Heads in a GQA group share each packed K/V load: HEADS consecutive query
// heads per threadgroup, GROUP query heads per KV head. SG SIMD groups (32 or
// 16) share a query; with 32 each one also writes eight output dimensions.
const int lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
const int query = threadgroup_position_in_grid.y % Q_LEN;
const int head = (threadgroup_position_in_grid.y / Q_LEN) * HEADS;
const int end = ends[query];
constexpr int E = 8;
float q[HEADS][E], outv[HEADS][E] = {};
float mx[HEADS], sums[HEADS] = {};
for (int h = 0; h < HEADS; ++h) {
  mx[h] = -3.4028234663852886e38f;
  for (int j = 0; j < E; ++j)
    q[h][j] = float(scale[0]) * float(queries[((head + h) * Q_LEN + query) * 256 + lane * E + j]);
}
for (int slot = sg; slot < 2048 + 32; slot += SG) {
  int pos;
  if (slot < 2048) {
    int b = blocks[query * 512 + slot / 4];
    pos = b * 4 + slot % 4;
  } else {
    pos = (end / 4) * 4 + (slot - 2048);
  }
  if (pos < 0 || pos >= end)
    continue;
  size_t idx = ((head / GROUP) * ksize[0] + pos) * 256 + lane * E;
  auto key = *reinterpret_cast<const device vec<bfloat, 8> *>(keys + idx);
  auto value = *reinterpret_cast<const device vec<bfloat, 8> *>(values + idx);
  for (int h = 0; h < HEADS; ++h) {
    float z = 0;
    for (int j = 0; j < E; ++j)
      z += q[h][j] * float(key[j]);
    z = simd_sum(z);
    float next = max(mx[h], z), a = fast::exp(mx[h] - next), b = fast::exp(z - next);
    sums[h] = sums[h] * a + b;
    mx[h] = next;
    for (int j = 0; j < E; ++j)
      outv[h][j] = outv[h][j] * a + b * float(value[j]);
  }
}
// Lane i of every SIMD group combines SIMD group i's partials; lanes past
// SG contribute nothing.
threadgroup float group_mx[SG], group_sum[SG], temp[32 * SG];
const bool source = lane < SG;
for (int h = 0; h < HEADS; ++h) {
  if (lane == 0) {
    group_mx[sg] = mx[h];
    group_sum[sg] = sums[h];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float local_max = source ? group_mx[lane] : -3.4028234663852886e38f;
  float maximum = simd_max(local_max);
  float a = source ? fast::exp(local_max - maximum) : 0.0f;
  float sum = simd_sum(source ? group_sum[lane] * a : 0.0f);
  for (int j = 0; j < E; ++j) {
    temp[lane * SG + sg] = outv[h][j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = sg; d < 32; d += SG) {
      float v = simd_sum(source ? temp[d * SG + lane] * a : 0.0f);
      if (lane == 0)
        out[((head + h) * Q_LEN + query) * 256 + d * E + j] = bfloat(sum == 0 ? 0 : v / sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
