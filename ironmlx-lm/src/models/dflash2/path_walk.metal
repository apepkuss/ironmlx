// Walk the proposal positions greedily: each scores its 16 candidates by
// their logit and the rank-256 edge from the token chosen before. One SIMD
// group per candidate. `confidence` is the choice's log-softmax.
const uint lane = thread_index_in_simdgroup, c = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.x, tid = thread_index_in_threadgroup;
threadgroup float score[16];
threadgroup uint previous;
if (tid == 0)
  previous = anchor[row];
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint pos = 0; pos < L; ++pos) {
  const uint at = row * L + pos;
  const uint token = candidates[at * 16 + c];
  const device bfloat *p = pred + previous * 256 + lane * 8;
  const device bfloat *h = hidden + at * 256 + lane * 8;
  const device bfloat *s = succ + token * 256 + lane * 8;
  float edge = 0;
  for (uint i = 0; i < 8; ++i)
    edge += float(bfloat(bfloat(p[i] * h[i]) * s[i]));
  edge = simd_sum(edge);
  if (lane == 0)
    score[c] = float(bfloat(logits[at * V + token] + bfloat(edge)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint best = 0;
    for (uint i = 1; i < 16; ++i)
      if (score[i] > score[best])
        best = i;
    float total = 0;
    for (uint i = 0; i < 16; ++i)
      total += metal::exp(score[i] - score[best]);
    previous = candidates[at * 16 + best];
    tokens[at] = previous;
    confidence[at] = -metal::log(total);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
