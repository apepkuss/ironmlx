// Add up the classes of each row and head in order and apply the output gate.
constexpr uint D = 256;
const uint lane = thread_index_in_simdgroup;
const uint at = threadgroup_position_in_grid.y, dim = thread_position_in_grid.x;
const uint row = at / 16, head = at % 16;
const device bfloat *part = partials + at * CLASSES * D + dim;
const device float *mass = sums + at * CLASSES;
float z = 0, total = 0;
for (uint c = 0; c < CLASSES; ++c) {
  z += float(part[c * D]);
  total += mass[c];
}
const bfloat g = gate[row * gate_strides[1] + head * gate_strides[2] + dim * gate_strides[3]];
const auto t = 1 / (1 + metal::precise::exp(metal::abs(g)));
const bfloat open = g < 0 ? t : 1 - t;
out[at * D + dim] = bfloat(z / total) * open;
