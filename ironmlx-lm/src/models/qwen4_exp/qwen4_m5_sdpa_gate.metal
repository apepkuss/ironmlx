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
constexpr uint TILE = 32, SG = 4;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint head = threadgroup_position_in_grid.y, pos = threadgroup_position_in_grid.z;
const uint dim = threadgroup_position_in_grid.x * TILE;
const uint hpos = head * threadgroups_per_grid.z + pos;
partials += hpos * BLOCKS * D;
sums += hpos * BLOCKS;
maxs += hpos * BLOCKS;
float max_score = -3.4028234663852886e38f;
for (uint b = lane; b < BLOCKS; b += 32)
  max_score = max(max_score, maxs[b]);
max_score = simd_max(max_score);
float sum = 0;
for (uint b = lane; b < BLOCKS; b += 32)
  sum += fast::exp(maxs[b] - max_score) * sums[b];
sum = simd_sum(sum);
threadgroup float partial[32][TILE + 1];
for (uint cls = sg; cls < 32; cls += SG) {
  float z = 0;
  if (lane < TILE) {
    for (uint b = cls; b < BLOCKS; b += 32)
      z += fast::exp(maxs[b] - max_score) * float(partials[b * D + dim + lane]);
    partial[cls][lane] = z;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint d = sg; d < TILE; d += SG) {
  float z = simd_sum(partial[lane][d]);
  if (sum != 0)
    z = z / sum;
  if (lane == 0) {
    T g = gate[pos * gate_strides[1] + head * gate_strides[2] + (dim + d) * gate_strides[3]];
    auto t = 1 / (1 + metal::precise::exp(metal::abs(g)));
    T sig = g < 0 ? t : 1 - t;
    out[(pos * threadgroups_per_grid.y + head) * D + dim + d] = T(z) * sig;
  }
}
