// The program of each request's window from its rows' parents: what
// `m5_window_gdn::program` writes on the host, here for a tree the host has
// yet to read.
const int request = int(thread_position_in_grid.x);
const auto from = outline + request * PLAN;
device int *to = plan + request * PLAN;
for (int i = 0; i < 3 + ROWS; ++i)
  to[i] = from[i];
const int S = from[1];
// The trees of few rows come in constant memory.
const auto parent = parents + from[0];
// The rows after each row, and the rows that have rows after them.
uint after[ROWS], above[ROWS], moves = 0;
for (int t = 0; t < ROWS; ++t)
  after[t] = above[t] = 0;
for (int t = 1; t < S; ++t) {
  const int p = clamp(parent[t], 0, t - 1);
  after[p] |= 1u << t;
  above[t] = above[p] | 1u << p;
  moves |= 1u << p;
}
// A chain goes down the first of a row's branches; the others wait.
int waiting[ROWS], held = 1, word = 4 + ROWS, chains = 0;
waiting[0] = 0;
while (held > 0) {
  int row = waiting[--held];
  const int count = word++;
  int moved = 0;
  for (int a = 0; a < S; ++a) {
    if ((above[row] >> a) & 1) {
      to[word++] = a;
      to[word++] = 0;
      ++moved;
    }
  }
  while (true) {
    const uint read = after[row] & ~moves, below = after[row] & moves;
    to[word++] = row;
    to[word++] = popcount(read);
    for (int r = 0; r < S; ++r)
      if ((read >> r) & 1)
        to[word++] = r;
    ++moved;
    if (below == 0)
      break;
    const int next = ctz(below);
    for (int other = S - 1; other > next; --other)
      if ((below >> other) & 1)
        waiting[held++] = other;
    row = next;
  }
  to[count] = moved;
  ++chains;
}
to[3 + ROWS] = chains;
for (; word < PLAN; ++word)
  to[word] = 0;
