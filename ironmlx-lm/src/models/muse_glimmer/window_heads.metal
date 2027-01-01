// Queries and keys of a window's rows: RMS norm of every head, then the
// rotation of the row's position, one SIMD group a head. Queries are laid out
// [KV head][row][query head of it] for the products that follow.
constexpr int D = 128, HEADS = 32, KV = 2, EACH = HEADS / KV;
const int lane = thread_index_in_simdgroup, at = threadgroup_position_in_grid.x;
const int rows = params[0], padded = params[1];
const int row = at / (HEADS + KV), head = at % (HEADS + KV);
const bool query = head < HEADS;
const device bfloat *x = query ? q + (row * HEADS + head) * D : k + (row * KV + head - HEADS) * D;
const float2 first = float2(x[lane * 2], x[lane * 2 + 1]);
const float2 second = float2(x[D / 2 + lane * 2], x[D / 2 + lane * 2 + 1]);
const float mean = simd_sum(dot(first, first) + dot(second, second)) * (1.f / D);
const float inverse = rsqrt(mean + as_type<float>(params[2]));
float2 a = first * inverse, b = second * inverse;
if (params[3] != 0) {
  const float2 place = float2(lane * 2, lane * 2 + 1) * (2.f / D);
  const float2 theta = float(positions[row]) * metal::exp2(-place * as_type<float>(params[4]));
  const float2 c = metal::fast::cos(theta), s = metal::fast::sin(theta);
  const float2 turned = a * c - b * s;
  b = a * s + b * c;
  a = turned;
}
device bfloat *y = query
    ? queries + ((head / EACH * padded + row) * EACH + head % EACH) * D
    : keys + ((head - HEADS) * rows + row) * D;
y[lane * 2] = bfloat(a.x);
y[lane * 2 + 1] = bfloat(a.y);
y[D / 2 + lane * 2] = bfloat(b.x);
y[D / 2 + lane * 2 + 1] = bfloat(b.y);
