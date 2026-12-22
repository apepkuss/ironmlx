// Combine the spans of every query row: thread x holds four values.
constexpr int D = 128;
const uint row = thread_position_in_grid.y, col = thread_position_in_grid.x * 4;
const uint head = row / L, l = row % L;
const uint part = head / 4, at = (head % 4) * L + l, spans = sums_shape[0] / 128;
float top = -INFINITY;
for (uint s = 0; s < spans; ++s)
  top = max(top, tops[(part * spans + s) * 32 + at]);
float mass = 0;
float4 z = float4(0);
for (uint s = 0; s < spans; ++s) {
  const uint base = (part * spans + s) * 32 + at;
  const float w = tops[base] == -INFINITY ? 0.f : fast::exp(tops[base] - top);
  mass += w * sums[base];
  z += w * *reinterpret_cast<const device float4 *>(partials + base * D + col);
}
*reinterpret_cast<device bfloat4 *>(out + row * D + col) = bfloat4(z / mass);
