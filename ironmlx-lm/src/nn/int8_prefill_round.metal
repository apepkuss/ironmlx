// One simdgroup rounds 64 inputs of one row to int8 codes, with the largest
// magnitude of the 64 as 127. AS[row, group] = (step, step * sum(codes)).
const uint lane = thread_index_in_simdgroup, run = thread_position_in_grid.x / 32;
const uint base = run * 64;
const float lo = float(X[base + lane]), hi = float(X[base + 32 + lane]);
const bool finite = simd_all(isfinite(lo) && isfinite(hi));
const float top = finite ? simd_max(max(abs(lo), abs(hi))) : 0.0f;
const float step = top / 127.0f;
const float inv = top > 0.0f ? 127.0f / top : 0.0f;
const char a = char(clamp(rint(finite ? lo * inv : 0.0f), -127.0f, 127.0f));
const char b = char(clamp(rint(finite ? hi * inv : 0.0f), -127.0f, 127.0f));
Q[base + lane] = a;
Q[base + 32 + lane] = b;
const int total = simd_sum(int(a) + int(b));
if (lane == 0) {
    // An input that is not finite leaves its row not finite.
    AS[run * 2] = finite ? step : NAN;
    AS[run * 2 + 1] = float(total) * step;
}
