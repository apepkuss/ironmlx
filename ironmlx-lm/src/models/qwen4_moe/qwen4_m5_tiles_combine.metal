// A token's eight weighted experts in slot order, then its gated shared
// expert, BF16; with STREAMS 4 also the hyper-connection's residual update.
const uint i = thread_position_in_grid.x * 4, token = thread_position_in_grid.y;
const uint rows = scores_shape[0];
auto of = [&](uint route) {
  return *reinterpret_cast<const device bfloat4 *>(part + route * 2048 + i);
};
bfloat4 z = bfloat4(0);
for (uint r = 0; r < 8; ++r)
  z = bfloat4(z + bfloat4(of(token * 8 + r) * scores[token * 8 + r]));
z = bfloat4(z + bfloat4(float4(of(rows * 8 + token)) * float(prob[token])));
if (STREAMS == 4) {
  for (uint h = 0; h < 4; ++h) {
    const uint o = (4 * token + h) * 2048 + i;
    *reinterpret_cast<device bfloat4 *>(y + o) =
        bfloat4(*reinterpret_cast<const device bfloat4 *>(residual + o) +
                bfloat4(gate[token * 4 + h] * z));
  }
} else {
  *reinterpret_cast<device bfloat4 *>(y + token * 2048 + i) = z;
}
