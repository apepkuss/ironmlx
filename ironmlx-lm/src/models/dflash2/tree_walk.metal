// Grow the proposal tree best first: expand the node just taken, scoring its
// 16 candidates by their logit and the rank-256 edge from its token, then
// take the most probable proposal left. One SIMD group per candidate.
// `confidence` is a node's log-probability after its parent; `parents` counts
// rows, where row 0 is the anchor and row i + 1 is node i.
const uint lane = thread_index_in_simdgroup, c = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
constexpr uint GROUPS = N * 16;
threadgroup float score[16], joint[GROUPS], own[GROUPS];
threadgroup uint previous, depth;
threadgroup float reach;
if (tid < GROUPS)
  joint[tid] = -INFINITY;
if (tid == 0) {
  previous = anchor[0];
  depth = 0;
  reach = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint node = 0; node < N; ++node) {
  if (depth < L) {
    const uint token = candidates[depth * 16 + c];
    const device bfloat *p = pred + previous * 256 + lane * 8;
    const device bfloat *h = hidden + depth * 256 + lane * 8;
    const device bfloat *s = succ + token * 256 + lane * 8;
    float edge = 0;
    for (uint i = 0; i < 8; ++i)
      edge += float(bfloat(bfloat(p[i] * h[i]) * s[i]));
    edge = simd_sum(edge);
    if (lane == 0)
      score[c] = token == uint(reserved[0])
                     ? -INFINITY
                     : float(bfloat(logits[depth * V + token] + bfloat(edge)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c == 0) {
      const float mine = lane < 16 ? score[lane] : -INFINITY;
      const float best = simd_max(mine);
      const float total = simd_sum(lane < 16 ? metal::exp(mine - best) : 0.f);
      if (lane < 16) {
        own[node * 16 + lane] = mine - best - metal::log(total);
        joint[node * 16 + lane] = reach + own[node * 16 + lane];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint best = 0;
    for (uint i = 1; i < (node + 1) * 16; ++i)
      if (joint[i] > joint[best])
        best = i;
    // Candidates of group g follow row g at that row's depth.
    const uint group = best / 16;
    uint level = 0;
    for (uint row = group; row != 0; row = uint(parents[row - 1]))
      ++level;
    reach = joint[best];
    joint[best] = -INFINITY;
    previous = candidates[level * 16 + best % 16];
    tokens[node] = previous;
    parents[node] = int(group);
    confidence[node] = own[best];
    depth = level + 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
