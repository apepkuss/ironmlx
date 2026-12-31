// The gated-delta recurrence of a prefill chunk, 16 rows at a time, on the M5
// tensor units. A SIMD group carries 16 rows of a value head's state through
// the chunk in the registers of its products' results, two tiles of 32 key
// columns, each row scaled by a power of two into the range of 16-bit floats.
// Within a block the state after row t is
//   S_t = G_t S_0 + sum_{j <= t} c_tj d_j k_j^T
// (gdn_chunk_prepare.metal), so a block is three sets of products:
//   [M | O] = S_0 [K Q]^T
//   [U | O1] = (V - G M) [updates | outputs], y = G O + O1
//   S = G_(B-1) S_0 + U K
// A product is slow with 32-bit operands, so each enters as the sum of two
// 16-bit halves, high and low, and the sums are those of the row-by-row
// kernel in another order.
//
// The chain of products is what a block costs, so the two SIMD groups of a
// threadgroup share the 16 rows, each with half of the key columns: they
// pass each other their parts of M and O once a block, then each solves for
// the updates and brings its own columns forward. Each also takes one of the
// two groups of eight rows: it convolves that group's values from the
// layer's projection (the arithmetic of qwen4_m5_gdn_prefill.metal), passes
// them along, and stores that group's outputs.
//
// Of a 16-row product a lane owns rows y and y + 8 and, of every 16 columns,
// the four from x: element 4 r + i of a left operand is row y + 8 r, input
// x + i; element 8 h + 4 r + i of a result is row y + 8 r, column
// 16 h + x + i. Nothing moves between lanes.
//
// `z`, the gated norm's rows, is not read here. As an input it has its
// projection finish before the scan starts: MLX runs dispatches that do not
// depend on each other side by side, and a projection beside the scan takes
// the tensor units its chain of products waits for.
constexpr int B = 16, D = 128, HV = 32, HK = 16, WIDTH = 8192, KEEP = 3, PARTS = 2;
const ushort lane = thread_index_in_simdgroup;
const int hv = int(threadgroup_position_in_grid.z), hk = hv / 2;
const int first_row = int(threadgroup_position_in_grid.y) * 16;
// T rows; the last block's rows past them hold no values and store nothing.
const int padded = int(decay_shape[1]), blocks = padded / B, T = int(qkv_shape[1]);
const ushort x = ((lane >> 3) & 1) * 8 + (lane & 1) * 4, y = ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3);
const size_t row0 = size_t(hv) * D + first_row + y;
const ushort part = simdgroup_index_in_threadgroup;
const int first_column = D / PARTS * part;
// By turns, as one group may still read a block's sums while the other writes
// the next one's: [turn][part][lane] holds M and O of the lane's two rows,
// then the values of its own.
threadgroup float4 passed[2][PARTS][32][5];
// The lane's own row of the values: its channel of the projection.
const uint channel = uint(2 * HK + hv) * D + first_row + y + 8 * part;
const float4 taps = float4(*reinterpret_cast<const device bfloat4 *>(w + channel * 4));

constexpr auto outer_shape = matmul2d_descriptor(
    16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto update_shape = matmul2d_descriptor(
    16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<outer_shape, execution_simdgroup> outer;
matmul2d<update_shape, execution_simdgroup> update;
typedef tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> brains;
typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> halves;
auto high = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto low = outer.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto residual_high = update.template get_left_input_cooperative_tensor<half, half, float>();
auto residual_low = update.template get_left_input_cooperative_tensor<half, half, float>();
auto update_high = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto update_low = update.template get_left_input_cooperative_tensor<half, bfloat, float>();
// A cooperative tensor cannot be an array element: tile g holds the state's
// columns 32 g on.
#define TILES(X) X(0) X(1)
#define STATE(g) auto s##g = update.template get_destination_cooperative_tensor<decltype(update_high), brains, float>();
TILES(STATE)
float2 bound = 0.0f, inverse;
#define LOAD(g)                                                                            \
  _Pragma("clang loop unroll(full)")                                                       \
  for (ushort h = 0; h < 2; ++h)                                                           \
    _Pragma("clang loop unroll(full)")                                                     \
    for (ushort r = 0; r < 2; ++r) {                                                       \
      const float4 value = *reinterpret_cast<const device float4 *>(                       \
          state_in + (row0 + 8 * r) * D + first_column + 32 * g + 16 * h + x);                            \
      bound[r] = max(bound[r], iron_largest(value));                                       \
      _Pragma("clang loop unroll(full)")                                                   \
      for (ushort i = 0; i < 4; ++i)                                                       \
        s##g[8 * h + 4 * r + i] = value[i];                                                \
    }
TILES(LOAD)
bound = max(bound, simd_shuffle_xor(bound, 1));
bound = max(bound, simd_shuffle_xor(bound, 8));
{
  const float2 scale = iron_half_scale(bound, inverse);
#define SCALE(g)                                                                           \
  _Pragma("clang loop unroll(full)")                                                       \
  for (ushort e = 0; e < 16; ++e)                                                          \
    s##g[e] *= scale[(e >> 2) & 1];
  TILES(SCALE)
}
const device float *G = decay + size_t(hv) * padded;
// For the lanes of a block's first four rows: the three rows before them.
float3 carried = float3(float(conv[channel]), float(conv[WIDTH + channel]), float(conv[2 * WIDTH + channel]));
for (int block = 0; block < blocks; ++block) {
  const int first = block * B;
  const size_t at = size_t(hv) * blocks + block;
  device bfloat *rows = (device bfloat *)kq + (size_t(hk) * blocks + block) * 2 * B * D;
  // What the rows hold now bounds them more closely than the sum of what
  // the blocks so far could have added.
  {
    float2 held = 0.0f;
#define HELD(g)                                                                            \
  _Pragma("clang loop unroll(full)")                                                       \
  for (ushort e = 0; e < 16; ++e)                                                          \
    held[(e >> 2) & 1] = max(held[(e >> 2) & 1], abs(s##g[e]));
    TILES(HELD)
    held = max(held, simd_shuffle_xor(held, 1));
    held = max(held, simd_shuffle_xor(held, 8));
    bound = min(bound, held * inverse);
  }
  // [M | O] = S [K Q]^T
  auto sums = outer.template get_destination_cooperative_tensor<decltype(high), brains, float>();
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < 16; ++e)
    sums[e] = 0.0f;
#define OUTER(g)                                                                           \
  _Pragma("clang loop unroll(full)")                                                       \
  for (ushort h = 0; h < 2; ++h) {                                                         \
    _Pragma("clang loop unroll(full)")                                                     \
    for (ushort r = 0; r < 2; ++r) {                                                       \
      const float4 value(s##g[8 * h + 4 * r], s##g[8 * h + 4 * r + 1],                     \
                         s##g[8 * h + 4 * r + 2], s##g[8 * h + 4 * r + 3]);                \
      const half4 top = half4(value), rest = half4(value - float4(top));                   \
      _Pragma("clang loop unroll(full)")                                                   \
      for (ushort i = 0; i < 4; ++i) {                                                     \
        high[4 * r + i] = top[i];                                                          \
        low[4 * r + i] = rest[i];                                                          \
      }                                                                                    \
    }                                                                                      \
    brains right(rows + first_column + 32 * g + 16 * h, dextents<int32_t, 2>(16, 2 * B),   \
                 array<int32_t, 2>({1, D}));                                               \
    outer.run(low, right, sums);                                                           \
    outer.run(high, right, sums);                                                          \
  }
  TILES(OUTER)
  // R = V - G M, then [U | O1] = R [updates | outputs]. A row's residuals
  // share a scale.
  const float4 decayed = *reinterpret_cast<const device float4 *>(G + first + x);
  float4 outputs[2], updates[2], residual[2];
  #pragma clang loop unroll(full)
  for (ushort r = 0; r < 2; ++r) {
    const float4 memory = float4(sums[4 * r], sums[4 * r + 1], sums[4 * r + 2], sums[4 * r + 3]) * inverse[r];
    outputs[r] = float4(sums[8 + 4 * r], sums[8 + 4 * r + 1], sums[8 + 4 * r + 2], sums[8 + 4 * r + 3]) * inverse[r];
    passed[block & 1][part][lane][r] = memory;
    passed[block & 1][part][lane][2 + r] = outputs[r];
    residual[r] = memory;
  }
  {
    // Rows first + x on of the lane's own values: the convolution over the
    // three rows before each (the state below KEEP, then the chunk's), SiLU.
    float4 own;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      const int r = min(first + int(x) + j, T - 1);
      own[j] = float(qkv[size_t(r) * WIDTH + channel]);
    }
    // The three rows before the lane's first: the last three of the lane
    // with the four rows before, in the block before for the first four.
    const float3 near = simd_shuffle_xor(own.yzw, 1), far = simd_shuffle_xor(own.yzw, 9);
    const float3 beside = (lane & 1) ? near : far;
    const float3 before = x == 0 ? carried : beside;
    carried = beside;
    const float inputs[7] = {before.x, before.y, before.z, own.x, own.y, own.z, own.w};
    float4 value;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      float acc = 0;
      #pragma clang loop unroll(full)
      for (int j = 0; j < 3; ++j)
        acc = metal::fma(inputs[i + j], taps[j], acc);
      acc = metal::fma(inputs[i + 3], taps[3], acc);
      value[i] = first + x + i < T ? float(silu[as_type<ushort>(bfloat(acc))]) : 0.0f;
    }
    passed[block & 1][part][lane][4] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort r = 0; r < 2; ++r) {
    residual[r] += passed[block & 1][1 - part][lane][r];
    outputs[r] += passed[block & 1][1 - part][lane][2 + r];
    residual[r] = fma(-decayed, residual[r], passed[block & 1][r][lane][4]);
  }
  float2 unit;
  {
    float2 most(iron_largest(residual[0]), iron_largest(residual[1]));
    most = max(most, simd_shuffle_xor(most, 1));
    most = max(most, simd_shuffle_xor(most, 8));
    const float2 scale = iron_half_scale(most, unit);
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
      const float4 value = residual[r] * scale[r];
      const half4 top = half4(value), rest = half4(value - float4(top));
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < 4; ++i) {
        residual_high[4 * r + i] = top[i];
        residual_low[4 * r + i] = rest[i];
      }
    }
  }
  {
    halves rows_high((device half *)high_parts + at * B * 2 * B, dextents<int32_t, 2>(2 * B, B));
    halves rows_low((device half *)low_parts + at * B * 2 * B, dextents<int32_t, 2>(2 * B, B));
    auto solved = update.template get_destination_cooperative_tensor<decltype(residual_high), halves, float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 16; ++e)
      solved[e] = 0.0f;
    update.run(residual_low, rows_low, solved);
    update.run(residual_low, rows_high, solved);
    update.run(residual_high, rows_low, solved);
    update.run(residual_high, rows_high, solved);
    const float4 update_unit = *reinterpret_cast<const device float4 *>(units + at * 2 * B + x);
    const float4 output_unit = *reinterpret_cast<const device float4 *>(units + at * 2 * B + B + x);
    // One unit at a time: their product may underflow where the sums' does
    // not.
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < 2; ++r) {
      updates[r] = float4(solved[4 * r], solved[4 * r + 1], solved[4 * r + 2], solved[4 * r + 3]) * update_unit * unit[r];
      outputs[r] = fma(decayed, outputs[r],
                       float4(solved[8 + 4 * r], solved[8 + 4 * r + 1], solved[8 + 4 * r + 2], solved[8 + 4 * r + 3]) *
                           output_unit * unit[r]);
      if (r == part)
        *reinterpret_cast<device bfloat4 *>(out + ((size_t(hv) * blocks + block) * D + first_row + y + 8 * r) * B + x) =
            bfloat4(outputs[r]);
    }
  }
  // S = G_(B-1) S + U K. The bound on a row grows by its updates' sizes
  // times the largest key element, and by no less than those sizes: the
  // updates enter the product at the same scale. Half holds twice what the
  // scale lets the bound reach.
  const float kept = G[first + B - 1];
  float2 grown(dot(abs(updates[0]), float4(1.0f)), dot(abs(updates[1]), float4(1.0f)));
  grown += simd_shuffle_xor(grown, 1);
  grown += simd_shuffle_xor(grown, 8);
  bound = bound * kept + grown * max(float(key_most[at]), 1.0f);
  float2 next_inverse;
  const float2 next_scale = iron_half_scale(bound, next_inverse);
  const float2 keep = kept * min(inverse * next_scale, float2(MAXFLOAT));
  #pragma clang loop unroll(full)
  for (ushort r = 0; r < 2; ++r) {
    const float4 value = updates[r] * next_scale[r];
    const half4 top = half4(value), rest = half4(value - float4(top));
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
      update_high[4 * r + i] = top[i];
      update_low[4 * r + i] = rest[i];
    }
  }
#define UPDATE(g)                                                                          \
  {                                                                                        \
    _Pragma("clang loop unroll(full)")                                                     \
    for (ushort e = 0; e < 16; ++e)                                                        \
      s##g[e] *= keep[(e >> 2) & 1];                                                       \
    brains right(rows + first_column + 32 * g, dextents<int32_t, 2>(32, B),                \
                 array<int32_t, 2>({1, D}));                                               \
    update.run(update_low, right, s##g);                                                   \
    update.run(update_high, right, s##g);                                                  \
  }
  TILES(UPDATE)
  inverse = next_inverse;
}
#define STORE(g)                                                                           \
  _Pragma("clang loop unroll(full)")                                                       \
  for (ushort h = 0; h < 2; ++h)                                                           \
    _Pragma("clang loop unroll(full)")                                                     \
    for (ushort r = 0; r < 2; ++r)                                                         \
      *reinterpret_cast<device float4 *>(                                                  \
          state_out + (row0 + 8 * r) * D + first_column + 32 * g + 16 * h + x) =           \
          float4(s##g[8 * h + 4 * r], s##g[8 * h + 4 * r + 1], s##g[8 * h + 4 * r + 2],    \
                 s##g[8 * h + 4 * r + 3]) * inverse[r];
TILES(STORE)
