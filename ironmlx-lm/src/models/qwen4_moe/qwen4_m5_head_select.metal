uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup,
     tid = thread_position_in_threadgroup.x;
uint tile = threadgroup_position_in_grid.x, m = threadgroup_position_in_grid.y;
threadgroup atomic_uint count;
threadgroup uint list[256], win[4], wrow[4];
if (!tid)
  atomic_store_explicit(&count, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
uint offset = tile * 256;
float bound = lower[m], norm = length[m];
for (uint i = tid; i < 256; i += 128) {
  uint n = offset + i;
  float coarse = c[m * N + n], upper = coarse + metal::abs(coarse) * .004f + norm * err[n] + 1.e-5f;
  if (!isfinite(upper) || !isfinite(bound) || !isfinite(norm) || float(bfloat(upper)) >= bound)
    list[atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed)] = n;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float best = -INFINITY;
uint id = 0xffffffffu;
for (uint j = sg; j < atomic_load_explicit(&count, memory_order_relaxed); j += 4) {
  uint n = list[j];
  float z = float(bfloat(head_dot<WINDOW>(x + m * 2048, w, sc, bias, n, lane)));
  if ((isnan(z) && (!isnan(best) || n < id)) || z > best || (z == best && n < id)) {
    best = z;
    id = n;
  }
}
if (lane == 0) {
  win[sg] = as_type<uint>(best);
  wrow[sg] = id;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!tid) {
  for (uint j = 0; j < 4; ++j) {
    float z = as_type<float>(win[j]);
    if ((isnan(z) && (!isnan(best) || wrow[j] < id)) || z > best || (z == best && wrow[j] < id)) {
      best = z;
      id = wrow[j];
    }
  }
  vals[m * (N / 256) + tile] = best;
  ids[m * (N / 256) + tile] = id;
}
