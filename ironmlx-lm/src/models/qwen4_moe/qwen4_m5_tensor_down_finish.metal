// The total of qwen4_m5_tensor_down.metal's PARTS sums in input order, and the
// activations of its low-rank outputs and injection gates.
const int M = sums_shape[1], n = thread_position_in_grid.x * 4, row = thread_position_in_grid.y;
const device float *from = sums + row * NPAD + n;
float4 total = *reinterpret_cast<const device float4 *>(from);
for (int run = 1; run < PARTS; ++run)
  total += *reinterpret_cast<const device float4 *>(from + run * M * NPAD);
const bfloat4 scaled = bfloat4(total) * bfloat4(bfloat(.25f));
for (int i = 0; i < 4; ++i) {
  auto t = 1 / (1 + metal::precise::exp(metal::abs(scaled[i])));
  const bfloat gate = scaled[i] < 0 ? t : 1 - t;
  if (n < 256)
    activated[row * 256 + n + i] = bfloat(scaled[i] * gate);
  else if (n < 260)
    injection[row * 4 + n - 256 + i] = bfloat(gate * bfloat(2.0f));
}
if (NPAD == 256 && n < 4)
  *reinterpret_cast<device bfloat4 *>(injection + row * 4) = bfloat4(0);
