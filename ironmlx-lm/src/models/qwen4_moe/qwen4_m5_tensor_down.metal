// Hyper-connection down projection, [M, 8192] by [N, 8192] affine4 with the
// four injection gates after the 256 low-rank outputs: the sums over each of
// PARTS runs of inputs. A tensor op takes about a microsecond however little
// it reads, so a SIMD group's chain is two ops long, and the few output tiles
// spread over PARTS threadgroups each to reach every core's tensor unit.
const uint lane = thread_index_in_simdgroup;
const int sg = simdgroup_index_in_threadgroup;
const int tile = threadgroup_position_in_grid.x / PARTS,
          run = threadgroup_position_in_grid.x % PARTS;
const int top = M > 8 ? int(threadgroup_position_in_grid.y) * 8 : 0;
constexpr int STEP = 128 / (PARTS * SK);
const int first = (run * SK + sg) * STEP;
IronTile acc = iron_tile(x + top * 8192, 8192, M - top, w, sb, NPAD, tile, first, first + STEP, lane);
threadgroup float4 part[SK * 64];
for (int f = 0; f < 2; ++f)
  part[(sg * 2 + f) * 32 + lane] = acc.v[f];
threadgroup_barrier(mem_flags::mem_threadgroup);
const int row = top + iron_tile_row(lane), col = iron_tile_col(lane);
if (sg == 0 && row < M)
  for (int f = 0; f < 2; ++f) {
    for (int s = 1; s < SK; ++s)
      acc.v[f] += part[(s * 2 + f) * 32 + lane];
    *reinterpret_cast<device float4 *>(
        sums + (run * M + row) * NPAD + tile * 32 + f * 16 + col) = acc.v[f];
  }
