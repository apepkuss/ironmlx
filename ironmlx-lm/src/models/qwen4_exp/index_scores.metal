// MLX's full-FP32 matmul accumulates in 8-wide K fragments on this GPU.
// All four index heads of each query stay in the same SIMD group.
const uint lane = thread_index_in_simdgroup;
const uint tile = thread_position_in_grid.x / 32, pair = thread_position_in_grid.y;
const uint row = ((lane / 4) & 4) + ((lane / 2) % 4);
const uint col = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
const uint pos = 2 * pair + row / 4, head = row % 4;
const uint prefix = keys_shape[2], blocks = prefix + (HAS_TAIL ? tail_shape[2] : 0),
           seq = query_shape[2];
simdgroup_float8x8 accum(0.f);
for (uint k = 0; k < 128; k += 8) {
  simdgroup_float8x8 a, b;
  for (uint j = 0; j < 2; ++j) {
    a.thread_elements()[j] = pos < seq
                                 ? float(query[head * query_strides[1] + pos * query_strides[2] +
                                               (k + col + j) * query_strides[3]])
                                 : 0.f;
    const uint page = tile * 8 + col + j;
    float key = 0;
    if (page < prefix)
      key = float(keys[page * keys_strides[2] + (k + row) * keys_strides[3]]);
    else if (HAS_TAIL && page < blocks)
      key = float(tail[(page - prefix) * tail_strides[2] + (k + row) * tail_strides[3]]);
    b.thread_elements()[j] = key;
  }
  simdgroup_multiply_accumulate(accum, a, b, accum);
}
for (uint j = 0; j < 2; ++j) {
  const float value = max(0.f, accum.thread_elements()[j]);
  float sum = 0;
  for (uint h = 0; h < 4; ++h)
    sum += simd_shuffle(value, ushort((lane & ~6u) + h * 2));
  const uint page = tile * 8 + col + j;
  if (head == 0 && pos < seq && page < blocks)
    scores[pos * blocks + page] = sum / scale[0];
}
