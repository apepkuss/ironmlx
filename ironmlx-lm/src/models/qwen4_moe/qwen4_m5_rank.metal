// Prefer the first row when two BF16 logits tie, matching MLX argmax.
uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup,
     sg = simdgroup_index_in_threadgroup;
float best = -INFINITY;
uint index = 0xffffffffu;
for (uint i = tid; i < uint(logits_shape[2]); i += 256) {
  float v = float(logits[i]);
  if (v > best || (v == best && i < index)) {
    best = v;
    index = i;
  }
}
float value = simd_max(best);
uint pos = simd_min(value == best ? index : 0xffffffffu);
threadgroup float values[8];
threadgroup uint positions[8];
if (!lane) {
  values[sg] = value;
  positions[sg] = pos;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!sg) {
  float v = lane < 8 ? values[lane] : -INFINITY;
  float peak = simd_max(v);
  uint id = simd_min(lane < 8 && v == peak ? positions[lane] : 0xffffffffu);
  if (!lane)
    token[0] = ids[min(id, uint(logits_shape[2] - 1))];
}
