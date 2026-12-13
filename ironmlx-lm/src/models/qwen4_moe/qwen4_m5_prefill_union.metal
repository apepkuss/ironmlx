// The sorted union of the page selections of queries 2p and 2p + 1. Each
// entry is page * 4 + owners (1: first query, 2: second, 3: both). The
// order depends only on the page numbers, so the attention that walks it
// reduces in the same order on every run.
const int tid = thread_position_in_threadgroup.x;
const int pair = threadgroup_position_in_grid.y;
const int qa = 2 * pair, qb = qa + 1;
threadgroup int A[512], B[512], pre[512];
A[tid] = pages[qa * 512 + tid];
B[tid] = qb < Q_LEN ? pages[qb * 512 + tid] : -1;
threadgroup_barrier(mem_flags::mem_threadgroup);
// Bitonic sort of both lists, ascending; empty slots (-1) come first.
for (int k = 2; k <= 512; k <<= 1) {
  for (int j = k >> 1; j > 0; j >>= 1) {
    const int i = tid, partner = i ^ j;
    if (partner > i) {
      const bool up = (i & k) == 0;
      int x = A[i], y = A[partner];
      if ((x > y) == up) {
        A[i] = y;
        A[partner] = x;
      }
      x = B[i];
      y = B[partner];
      if ((x > y) == up) {
        B[i] = y;
        B[partner] = x;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
auto lower = [](threadgroup const int *list, int value) {
  int lo = 0, hi = 512;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (list[mid] < value)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
};
const int b = B[tid];
const int in_a = b >= 0 ? lower(A, b) : 512;
const bool b_only = b >= 0 && (in_a == 512 || A[in_a] != b);
// Exclusive prefix count of second-only pages.
pre[tid] = b_only ? 1 : 0;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int step = 1; step < 512; step <<= 1) {
  const int add = tid >= step ? pre[tid - step] : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  pre[tid] += add;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
const int inclusive = pre[tid];
const int before = inclusive - (b_only ? 1 : 0);
const int a_empty = lower(A, 0);
const int b_total = pre[511];
device int *row = out + pair * 1024;
const int a = A[tid];
if (a >= 0) {
  const int lb = lower(B, a);
  const bool shared = lb < 512 && B[lb] == a;
  const int b_before = lb == 0 ? 0 : pre[lb - 1];
  row[(tid - a_empty) + b_before] = a * 4 + 1 + (shared ? 2 : 0);
}
if (b_only)
  row[before + (in_a - a_empty)] = b * 4 + 2;
if (tid == 0)
  counts[pair] = (512 - a_empty) + b_total;
