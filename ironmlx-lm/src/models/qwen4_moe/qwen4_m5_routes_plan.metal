// Cut the routes, sorted by expert, into tiles of up to 32 rows of one
// expert: (expert, first row, rows), then zeros.
// The route count is data: a chunk length must not compile a kernel.
const uint e = thread_index_in_threadgroup;
const uint R = ids_shape[0], T = min(256u, R) + R / 32;
threadgroup uint first[257], at[257];
uint lo = 0, hi = R;
while (lo < hi) {
  const uint mid = (lo + hi) / 2;
  if (ids[mid] < e)
    lo = mid + 1;
  else
    hi = mid;
}
first[e] = lo;
if (e == 0)
  first[256] = R;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (e == 0) {
  uint total = 0;
  for (uint i = 0; i < 256; ++i) {
    at[i] = total;
    total += (first[i + 1] - first[i] + 31) / 32;
  }
  at[256] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint t = at[e], row = first[e]; t < at[e + 1]; ++t, row += 32) {
  tiles[3 * t] = e;
  tiles[3 * t + 1] = row;
  tiles[3 * t + 2] = min(32u, first[e + 1] - row);
}
for (uint t = e; t < T; t += 256)
  if (t >= at[256])
    tiles[3 * t] = tiles[3 * t + 1] = tiles[3 * t + 2] = 0;
