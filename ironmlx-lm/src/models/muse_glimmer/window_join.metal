// Adds up the classes of each row and head in order, under the output gate.
// The partials hold the `live` classes from class `low` on; a class without
// one added an exact zero.
constexpr uint D = 128;
const uint at = threadgroup_position_in_grid.y, dim = thread_position_in_grid.x;
const uint low = span[0], live = span[1];
const device float *part = partials + at * live * D + dim;
const device float *mass = sums + at * live;
float z = 0, total = 0;
for (uint c = 0; c < CLASSES; ++c) {
  const uint slot = (c + CLASSES - low) % CLASSES;
  if (slot < live) {
    z += part[slot * D];
    total += mass[slot];
  }
}
const float open = 1 / (1 + metal::exp(-float(gate[at * D + dim])));
out[at * D + dim] = bfloat(z / total * open);
