// `ids` are a row's C largest logits, largest first, lower id first.
const uint row = thread_position_in_grid.x;
const device bfloat *values = logits + row * V;
const device uint *id = ids + row * C;
const int k = int(filters[3]);
const float cutoff = values[id[k - 1]], top = values[id[0]];
bool sure = metal::isfinite(top) && metal::isfinite(cutoff) && values[id[C - 1]] < cutoff;
int count = k;
while (count < C && float(values[id[count]]) >= cutoff)
  ++count;
float p[C], total = 0;
for (int i = 0; i < count; ++i) {
  p[i] = metal::exp((float(values[id[i]]) - top) / filters[0]);
  total += p[i];
}
// Nucleus: entries are already in (probability, lower id) order.
int kept = 0;
float mass = 0;
while (kept < count && (filters[1] >= 1 || mass < filters[1])) {
  p[kept] /= total;
  mass += p[kept++];
}
const float least = filters[2] * p[0];
uint order[C];
int support = 0;
float sum = 0;
for (int i = 0; i < kept; ++i) {
  if (!(p[i] > 0 && p[i] >= least))
    continue;
  sum += p[i];
  int at = support++;
  while (at > 0 && id[order[at - 1]] > id[i]) {
    order[at] = order[at - 1];
    --at;
  }
  order[at] = i;
}
const float threshold = uniforms[row] * sum;
float cumulative = 0;
uint chosen = id[order[support - 1]];
for (int i = 0; i < support; ++i) {
  cumulative += p[order[i]];
  if (cumulative > threshold) {
    chosen = id[order[i]];
    break;
  }
}
tokens[row] = chosen;
certain[row] = sure && support > 0 ? 1 : 0;
