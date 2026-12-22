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
// One SIMD group visits each selected key for four of its query heads.
constexpr int heads_per_group = 2;
constexpr int elements = D / 32;
const int first_head = int(thread_position_in_grid.y) * heads_per_group;
const int pos = int(thread_position_in_grid.x) / 32;
const int block = int(threadgroup_position_in_grid.z);
const int end = int(offset[0]) + pos + 1;
const int lane = int(thread_index_in_simdgroup);
float query[heads_per_group][elements];
float weighted[heads_per_group][elements] = {};
float maximum[heads_per_group];
float sum[heads_per_group] = {};
for (int h = 0; h < heads_per_group; ++h) {
  maximum[h] = -3.4028234663852886e38f;
  const size_t row = (first_head + h) * queries_strides[1] + pos * queries_strides[2];
  for (int j = 0; j < elements; ++j) {
    query[h][j] =
        float(scale[0]) * float(queries[row + (lane * elements + j) * queries_strides[3]]);
  }
}
constexpr int pages = BLOCKS / RATIO;
const int words = flags_shape[1];
for (int word = 0; word < words; ++word) {
  uint included = flags[(pos * words + word) * pages + block / RATIO];
  while (included != 0) {
    const int token = (word * 32 + int(ctz(included))) * BLOCKS + block;
    included &= included - 1;
    if (token >= end)
      break;
    const bool in_prefix = token < prefix_k_shape[2];
    const int index = in_prefix ? token : token - prefix_k_shape[2];
    auto ks = in_prefix ? prefix_k_strides : keys_strides;
    auto vs = in_prefix ? prefix_v_strides : values_strides;
    const size_t key_offset = (first_head / GQA) * ks[1] + index * ks[2] + lane * elements * ks[3];
    const size_t value_offset =
        (first_head / GQA) * vs[1] + index * vs[2] + lane * elements * vs[3];
    float key[elements], value[elements];
    const device T *kp =
        reinterpret_cast<const device T *>(in_prefix ? prefix_k : keys) + key_offset;
    const device T *vp =
        reinterpret_cast<const device T *>(in_prefix ? prefix_v : values) + value_offset;
    if (PACKED) {
      // Packed 8-bit rows: strides count bytes, and a row carries its scale.
      const device uchar *kr = reinterpret_cast<const device uchar *>(in_prefix ? prefix_k : keys) +
                               (first_head / GQA) * ks[1] + index * ks[2];
      const device uchar *vr =
          reinterpret_cast<const device uchar *>(in_prefix ? prefix_v : values) +
          (first_head / GQA) * vs[1] + index * vs[2];
      const float key_scale = iron_kv_scale(kr), value_scale = iron_kv_scale(vr);
      for (int j = 0; j < elements; j += 4) {
        const float4 a = iron_kv_values(kr, lane * elements + j, key_scale);
        const float4 b = iron_kv_values(vr, lane * elements + j, value_scale);
        for (int i = 0; i < 4; ++i) {
          key[j + i] = a[i];
          value[j + i] = b[i];
        }
      }
    } else if (ks[3] == 1 && vs[3] == 1) {
      auto packed_key = *reinterpret_cast<const device vec<T, elements> *>(kp);
      auto packed_value = *reinterpret_cast<const device vec<T, elements> *>(vp);
      for (int j = 0; j < elements; ++j) {
        key[j] = float(packed_key[j]);
        value[j] = float(packed_value[j]);
      }
    } else {
      for (int j = 0; j < elements; ++j) {
        key[j] = float(kp[j * ks[3]]);
        value[j] = float(vp[j * vs[3]]);
      }
    }
    for (int h = 0; h < heads_per_group; ++h) {
      float score = 0;
      for (int j = 0; j < elements; ++j)
        score += query[h][j] * key[j];
      score = simd_sum(score);
      const float next = max(maximum[h], score);
      const float factor = fast::exp(maximum[h] - next);
      const float probability = fast::exp(score - next);
      maximum[h] = next;
      sum[h] = sum[h] * factor + probability;
      for (int j = 0; j < elements; ++j) {
        weighted[h][j] = weighted[h][j] * factor + probability * value[j];
      }
    }
  }
}
for (int h = 0; h < heads_per_group; ++h) {
  const int row = ((first_head + h) * int(queries_shape[2]) + pos) * BLOCKS + block;
  if (lane == 0) {
    sums[row] = sum[h];
    maxs[row] = maximum[h];
  }
  for (int j = 0; j < elements; ++j)
    partials[row * D + lane * elements + j] = T(weighted[h][j]);
}
