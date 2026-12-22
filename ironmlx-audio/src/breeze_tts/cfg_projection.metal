// Each SIMD group evaluates four output rows for both CFG inputs.
// Preserve the serial GEMV lane assignment and summation order.
const uint tid = thread_position_in_grid.x;
const uint lane = tid % 32;
const uint start = (tid / 32) * 4;
float a[4] = {0}, b[4] = {0};
for (uint base = 0; base < K; base += 128) {
    uint col = base + lane * 4;
    float x0[4], x1[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        x0[j] = float(x[col + j]);
        x1[j] = float(x[K + col + j]);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            float w = float(weight[(start + i) * K + col + j]);
            a[i] += w * x0[j];
            b[i] += w * x1[j];
        }
    }
}
#pragma clang loop unroll(full)
for (uint i = 0; i < 4; ++i) {
    #pragma clang loop unroll(full)
    for (ushort delta = 16; delta > 0; delta >>= 1) {
        a[i] += simd_shuffle_down(a[i], delta);
        b[i] += simd_shuffle_down(b[i], delta);
    }
    if (lane == 0) {
        out[start + i] = static_cast<__typeof__(*out)>(a[i]);
        out[N + start + i] = static_cast<__typeof__(*out)>(b[i]);
    }
}
