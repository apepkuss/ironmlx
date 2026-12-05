// Buckets match the native SDPA partial assignment. Each set bit skips
// a run of unselected keys without renumbering the retained keys.
uint t = thread_index_in_threadgroup;
threadgroup atomic_uint local[CAP];
const uint words = sizes[1], classes = sizes[2];
for (uint i = t; i < words * classes; i += 256)
  atomic_store_explicit(&local[i], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = t; i < ids_shape[2]; i += 256) {
  uint p = ids[i];
  atomic_fetch_or_explicit(&local[p / (32 * classes) * classes + p % classes],
                           1u << ((p / classes) % 32), memory_order_relaxed);
}
if (t == 0 && sizes[0] % RATIO) {
  uint p = sizes[0] / RATIO;
  atomic_fetch_or_explicit(&local[p / (32 * classes) * classes + p % classes],
                           1u << ((p / classes) % 32), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = t; i < words * classes; i += 256)
  bits[i] = atomic_load_explicit(&local[i], memory_order_relaxed);
