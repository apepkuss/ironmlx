// The runs of 64 keys and values that the cache does not hold as one: for
// each path the `runs` from the one the window starts in, then the run in
// which the cache begins. Positions the cache or the path lacks are zero.
constexpr int D = 128;
const int base = params[1], held = params[2], runs = params[3], own = params[4];
const int c = thread_position_in_grid.x * 4, n = thread_position_in_grid.y;
const int slot = n % 64, kv = n / 64 % 2, which = n / 128;
const bool mine = which < own * runs;
const int pos = mine ? base / 64 * 64 + which % runs * 64 + slot : held / 64 * 64 + slot;
int from = -1;
if (pos >= held && pos < base) {
  from = pos - held;
} else if (mine && pos >= base) {
  if (own == 1) {
    // A chain's rows share one run, where they lie in their own order.
    if (pos - base < params[0])
      from = pos - held;
  } else {
    const device int *path = paths + which / runs * STRIDE;
    if (pos - base <= path[0])
      from = base - held + path[1 + pos - base];
  }
}
const int to = n * D + c;
bfloat4 a = bfloat4(0), b = bfloat4(0);
if (from >= 0) {
  a = *reinterpret_cast<const device bfloat4 *>(
      k + kv * k_strides[1] + int64_t(from) * k_strides[2] + c);
  b = *reinterpret_cast<const device bfloat4 *>(
      v + kv * v_strides[1] + int64_t(from) * v_strides[2] + c);
}
*reinterpret_cast<device bfloat4 *>(keys + to) = a;
*reinterpret_cast<device bfloat4 *>(values + to) = b;
