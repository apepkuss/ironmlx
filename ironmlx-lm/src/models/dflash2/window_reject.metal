// A row's token by recursive rejection sampling over the children its draft
// drew: the filtered distribution of window_sample.metal is p, the row's 16
// candidates' probabilities q. Each draw x, in the order drawn, is kept with
// probability min(1, p(x) / q(x)); after a rejection p becomes its residual
// max(p - q, 0) and q loses x. With no draw kept the token comes from the
// last residual. Every draw the walk looked at is tested, with a row or not,
// so the token is a draw from p whatever the draft proposed.
const uint row = thread_position_in_grid.x;
const device T *values = logits + row * V;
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
// The support in id order, normalized.
uint token[C];
float left[C];
for (int i = 0; i < support; ++i) {
  token[i] = id[order[i]];
  left[i] = p[order[i]] / sum;
}
ulong state = (ulong(seeds[row * 2]) | (ulong(seeds[row * 2 + 1]) << 32));
uint chosen = 0;
bool taken = false;
if (row < uint(filters[4]) && support > 0) {
  const device uint *mine = draws + row * 48;
  float q[16], rest = 0;
  // The candidates' place in the support, or -1.
  int place[16];
  for (int i = 0; i < 16; ++i) {
    q[i] = as_type<float>(mine[16 + i]);
    rest += q[i];
    place[i] = -1;
    for (int j = 0; j < support; ++j)
      if (token[j] == mine[i])
        place[i] = j;
  }
  for (uint turn = 0; turn < 16 && !taken; ++turn) {
    int x = -1;
    for (int i = 0; i < 16; ++i)
      if (mine[32 + i] == turn)
        x = i;
    if (x < 0 || !(q[x] > 0) || !(rest > 0))
      break;
    state += 0x9e3779b97f4a7c15ul;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    z ^= z >> 31;
    const float u = float(z >> 40) / 16777216.f;
    const float mass = place[x] < 0 ? 0 : left[place[x]];
    if (u * q[x] < mass * rest) {
      chosen = mine[x];
      taken = true;
      break;
    }
    float after[C], remain = 0;
    for (int j = 0; j < support; ++j)
      after[j] = left[j];
    for (int i = 0; i < 16; ++i)
      if (place[i] >= 0 && q[i] > 0)
        after[place[i]] = metal::max(left[place[i]] - q[i] / rest, 0.f);
    for (int j = 0; j < support; ++j)
      remain += after[j];
    if (!(remain > 0))
      break;
    for (int j = 0; j < support; ++j)
      left[j] = after[j] / remain;
    rest -= q[x];
    q[x] = 0;
  }
}
if (!taken && support > 0) {
  state += 0x9e3779b97f4a7c15ul;
  ulong z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
  z ^= z >> 31;
  const float u = float(z >> 40) / 16777216.f;
  float all = 0;
  for (int j = 0; j < support; ++j)
    all += left[j];
  float cumulative = 0;
  chosen = token[support - 1];
  for (int j = 0; j < support; ++j) {
    cumulative += left[j];
    if (cumulative > u * all) {
      chosen = token[j];
      break;
    }
  }
}
tokens[row] = chosen;
certain[row] = sure && support > 0 ? 1 : 0;
