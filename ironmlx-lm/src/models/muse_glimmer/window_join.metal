// Adds up the classes of each row and head in order, under the output gate.
constexpr uint D = 128;
const uint at = threadgroup_position_in_grid.y, dim = thread_position_in_grid.x;
const device float *part = partials + at * CLASSES * D + dim;
const device float *mass = sums + at * CLASSES;
float z = 0, total = 0;
for (uint c = 0; c < CLASSES; ++c) {
  z += part[c * D];
  total += mass[c];
}
const float open = 1 / (1 + metal::exp(-float(gate[at * D + dim])));
out[at * D + dim] = bfloat(z / total * open);
