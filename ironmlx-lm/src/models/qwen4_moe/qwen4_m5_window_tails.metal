// The runs of 64 keys and values no contiguous buffer holds: for each row the
// RUNS from the one its own path starts in, then the one in which the frozen
// history meets the keys kept since. Positions past a path's end are zero.
constexpr int D = 256;
const int c = thread_position_in_grid.x * 4, n = thread_position_in_grid.y;
const int slot = n % 64, kv = n / 64 % 2, which = n / 128;
const int base = offset[0], frozen = prefix_k_shape[2];
const bool own = which < ROWS * RUNS;
const int pos = own ? base / 64 * 64 + which % RUNS * 64 + slot : frozen / 64 * 64 + slot;
const device int *path = slots + which / RUNS * 9;
const device bfloat *k = nullptr, *v = nullptr;
if (pos >= base) {
  if (own && pos - base <= path[0]) {
    const int at = path[1 + pos - base];
    k = window_k + kv * window_k_strides[1] + at * window_k_strides[2];
    v = window_v + kv * window_v_strides[1] + at * window_v_strides[2];
  }
} else if (pos < frozen) {
  k = prefix_k + kv * prefix_k_strides[1] + pos * prefix_k_strides[2];
  v = prefix_v + kv * prefix_v_strides[1] + pos * prefix_v_strides[2];
} else {
  k = tail_k + kv * tail_k_strides[1] + (pos - frozen) * tail_k_strides[2];
  v = tail_v + kv * tail_v_strides[1] + (pos - frozen) * tail_v_strides[2];
}
const int to = n * D + c;
*reinterpret_cast<device bfloat4 *>(keys + to) =
    k ? *reinterpret_cast<const device bfloat4 *>(k + c) : bfloat4(0);
*reinterpret_cast<device bfloat4 *>(values + to) =
    v ? *reinterpret_cast<const device bfloat4 *>(v + c) : bfloat4(0);
