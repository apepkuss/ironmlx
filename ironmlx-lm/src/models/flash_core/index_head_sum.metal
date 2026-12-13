// One pass over the four heads' FP32 index products: MLX's maximum(x, 0)
// (NaN passes through), a head sum from zero in head order, then division by
// the scale, matching the unfused ops bit for bit. Each thread writes four
// consecutive scores.
const uint n = uint(products_shape[2]) * uint(products_shape[3]);
const uint first = thread_position_in_grid.x * 4;
const float divisor = scale[0];
for (uint i = first; i < min(first + 4, n); ++i) {
  float sum = 0;
  for (uint h = 0; h < 4; ++h) {
    const float v = products[h * n + i];
    sum += isnan(v) ? v : (v > 0.f ? v : 0.f);
  }
  scores[i] = sum / divisor;
}
