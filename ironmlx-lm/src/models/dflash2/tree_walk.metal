// Grow the proposal tree best first: expand the node just taken, scoring its
// 16 candidates by their logit and the rank-256 edge from its token, then
// take the most probable proposal left. One SIMD group per candidate.
// `confidence` is a node's log-probability after its parent; `parents` counts
// rows, where row 0 is the anchor and row i + 1 is node i. With CHANCE the
// order follows the chances those probabilities stand for; `confidence` stays
// the probability. With DRAW a row's children are draws from its candidates
// without replacement, at the temperature `draw[2]` holds, in the order drawn
// (`draw[0..2]` seed them); the tree then takes, best first, each row's next
// draw. `draws` holds, for each of the N rows that have candidates, their 16
// tokens, their probabilities (float bits) and their place in the order drawn
// (255 past the last one the walk looked at).
const uint lane = thread_index_in_simdgroup, c = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
constexpr uint GROUPS = N * 16;
threadgroup float score[16], joint[GROUPS], own[GROUPS], key[GROUPS];
threadgroup uint drawn[N];
threadgroup uint previous, depth;
threadgroup float reach;
if (tid < GROUPS) {
  joint[tid] = -INFINITY;
  if constexpr (DRAW) {
    key[tid] = -INFINITY;
    draws[tid / 16 * 48 + 32 + tid % 16] = 255;
    if (tid < N)
      drawn[tid] = 0;
  }
}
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
      float mine = lane < 16 ? score[lane] : -INFINITY;
      if constexpr (DRAW)
        mine /= as_type<float>(draw[2]);
      const float best = simd_max(mine);
      const float total = simd_sum(lane < 16 ? metal::exp(mine - best) : 0.f);
      if (lane < 16) {
        const float o = mine - best - metal::log(total);
        own[node * 16 + lane] = o;
        // What the tree ranks by is the chance the target takes a candidate,
        // which its probability here overstates, more so past the first
        // position: logit(chance) = A + B logit(probability), in thousandths.
        float chance = o;
        if constexpr (CHANCE) {
          const float q = clamp(metal::exp(o), 2.5e-3f, 1 - 2.5e-3f);
          const float z = (depth == 0 ? A1 : A2) * 1e-3f +
                          (depth == 0 ? B1 : B2) * 1e-3f * metal::log(q / (1 - q));
          chance = -metal::log(1 + metal::exp(-z));
        }
        joint[node * 16 + lane] = reach + chance;
        if constexpr (DRAW) {
          // Gumbel noise of (seed, row, candidate): the largest keys are
          // draws without replacement.
          ulong x = (ulong(draw[0]) | (ulong(draw[1]) << 32)) ^ ulong(node * 16 + lane);
          x += 0x9e3779b97f4a7c15ul;
          x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
          x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
          x ^= x >> 31;
          const float u = (float(x >> 40) + .5f) / 16777216.f;
          key[node * 16 + lane] = o - metal::log(-metal::log(u));
          draws[node * 48 + lane] = candidates[depth * 16 + lane];
          draws[node * 48 + 16 + lane] = as_type<uint>(metal::exp(o));
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint best = 0;
    if constexpr (DRAW) {
      // Every row offers its next draw alone.
      float most = -INFINITY;
      for (uint g = 0; g <= node; ++g) {
        uint next = g * 16;
        for (uint i = g * 16 + 1; i < g * 16 + 16; ++i)
          if (key[i] > key[next])
            next = i;
        if (key[next] > -INFINITY && (joint[next] > most || most == -INFINITY)) {
          most = joint[next];
          best = next;
        }
      }
      if (key[best] > -INFINITY) {
        key[best] = -INFINITY;
        draws[best / 16 * 48 + 32 + best % 16] = drawn[best / 16]++;
      }
    } else {
      for (uint i = 1; i < (node + 1) * 16; ++i)
        if (joint[i] > joint[best])
          best = i;
    }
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
if constexpr (DRAW) {
  if (tid == 0)
    for (uint g = 0; g < N; ++g) {
      uint next = g * 16;
      for (uint i = g * 16 + 1; i < g * 16 + 16; ++i)
        if (key[i] > key[next])
          next = i;
      if (key[next] > -INFINITY)
        draws[g * 48 + 32 + next % 16] = drawn[g];
    }
}
