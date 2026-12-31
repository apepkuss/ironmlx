// The runs of 64 keys and values no contiguous buffer holds: for each row the
// RUNS from the one its own path starts in, then for each request the one in
// which its frozen history meets the keys kept since. Positions past a path's
// end are zero.
const int to = n * D + c;
const bool own = which < total * RUNS;
const int pos = own ? base / 64 * 64 + which % RUNS * 64 + slot : frozen / 64 * 64 + slot;
const device int *path = slots + which / RUNS * 9;
const device bfloat *k = nullptr, *v = nullptr;
if (pos >= base) {
  if (own && pos - base <= path[0]) {
    const int at = first + path[1 + pos - base];
    k = window_k + kv * window_k_strides[1] + at * window_k_strides[2];
    v = window_v + kv * window_v_strides[1] + at * window_v_strides[2];
  }
} else if (pos < frozen) {
  k = frozen_k + int64_t(pos) * frozen_step_k;
  v = frozen_v + int64_t(pos) * frozen_step_v;
} else {
  k = since_k + int64_t(pos - frozen) * since_step_k;
  v = since_v + int64_t(pos - frozen) * since_step_v;
}
*reinterpret_cast<device bfloat4 *>(keys + to) =
    k ? *reinterpret_cast<const device bfloat4 *>(k + c) : bfloat4(0);
*reinterpret_cast<device bfloat4 *>(values + to) =
    v ? *reinterpret_cast<const device bfloat4 *>(v + c) : bfloat4(0);
