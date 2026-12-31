// Tiles of up to 16 rows that share an expert, for any number of tokens: one
// thread counts an expert's routes, the tiles follow in expert order and
// every route then takes the next slot of its expert's. The slots a route
// falls in differ from run to run; a row's sums do not depend on them.
const uint me = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint group = simdgroup_index_in_threadgroup;
const uint R = ids_shape[0] * 8, all = R + ids_shape[0], limit = bound[0];
threadgroup atomic_uint counts[THREADS];
threadgroup uint first[THREADS], totals[THREADS / 32], used;
device IronTile *out = reinterpret_cast<device IronTile *>(tiles);
atomic_store_explicit(&counts[me], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = me; r < all; r += THREADS)
  atomic_fetch_add_explicit(&counts[r < R ? ids[r] : 256u], 1u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint count = atomic_load_explicit(&counts[me], memory_order_relaxed);
const uint mine = (count + 15) / 16, within = simd_prefix_exclusive_sum(mine);
if (lane == 31)
  totals[group] = within + mine;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint start = within;
for (uint g = 0; g < group; ++g)
  start += totals[g];
first[me] = start;
if (me == THREADS - 1)
  used = start + mine;
for (uint j = 0; j < mine; ++j) {
  out[start + j].expert = me;
  out[start + j].rows = min(16u, count - 16 * j);
}
atomic_store_explicit(&counts[me], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = used + me; i < limit; i += THREADS)
  out[i].rows = 0;
for (uint r = me; r < all; r += THREADS) {
  const uint expert = r < R ? ids[r] : 256u;
  const uint rank = atomic_fetch_add_explicit(&counts[expert], 1u, memory_order_relaxed);
  out[first[expert] + rank / 16].route[rank % 16] = ushort(r);
}
threadgroup_barrier(mem_flags::mem_device);
// The slots past an expert's last route repeat its last tile's first.
if (count % 16 != 0) {
  device IronTile &last = out[start + mine - 1];
  for (uint i = count % 16; i < 16; ++i)
    last.route[i] = last.route[0];
}
