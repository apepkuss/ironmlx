// Rows of int8 codes times an affine4 weight in the M5 tiled layout. A
// simdgroup owns 32 rows x 32 columns: per 64 inputs it multiplies the codes
// by the weight's 4-bit codes on the tensor unit, exactly, and folds the
// integer products into fp32 sums with the row's step and the weight's
// (scale, bias) of those 64 inputs.
constexpr int GROUPS = K / 64;
const uint lane = thread_index_in_simdgroup;
const int k_slice = ((lane >> 2) & 2) | (lane & 1);
const int row_lane = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int row_base = threadgroup_position_in_grid.x * 32 + row_lane;
const int column_base = threadgroup_position_in_grid.y * 64 + 32 * simdgroup_index_in_threadgroup;
const int tile = column_base / NT;
constexpr auto desc =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto init =
    matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> mma;
matmul2d<init, execution_simdgroup> first;
auto lhs = mma.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto rhs = mma.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
auto dot0 = mma.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), int32_t>();
auto dot1 = mma.template get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), int32_t>();
float sums[2][16] = {};

// Register use decides this kernel's speed: reading the products or the
// coefficients a second time per group costs 30-40%, and holding four more
// values per row across the fold several times that.
for (int g = 0; g < GROUPS; ++g) {
    uint2 weights[4];
    #pragma unroll
    for (int column = 0; column < 4; ++column) {
        const int in_tile = column_base % NT + row_lane + column * 8;
        weights[column] = ((device const uint2*)W)[((tile * GROUPS + g) * NT + in_tile) * 4 + k_slice];
    }
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        #pragma unroll
        for (int column = 0; column < 4; ++column) {
            // Four contiguous nibbles into four bytes.
            const uint nibbles = (weights[column][step / 2] >> (16 * (step % 2))) & 0xffff;
            const uint pairs = (nibbles | (nibbles << 8)) & 0x00ff00ff;
            const char4 codes = as_type<char4>((pairs | (pairs << 4)) & 0x0f0f0f0f);
            rhs[4 * column] = codes.x;
            rhs[4 * column + 1] = codes.y;
            rhs[4 * column + 2] = codes.z;
            rhs[4 * column + 3] = codes.w;
        }
        #pragma unroll
        for (int block = 0; block < 2; ++block) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = row_base + block * 16 + r * 8;
                const char4 codes = *(device const char4*)(Q + row * K + g * 64 + 16 * k_slice + 4 * step);
                lhs[r * 4] = codes.x;
                lhs[r * 4 + 1] = codes.y;
                lhs[r * 4 + 2] = codes.z;
                lhs[r * 4 + 3] = codes.w;
            }
            if (block == 0) {
                if (step == 0) first.run(lhs, rhs, dot0);
                else mma.run(lhs, rhs, dot0);
            } else {
                if (step == 0) first.run(lhs, rhs, dot1);
                else mma.run(lhs, rhs, dot1);
            }
        }
    }
    // A weight's scale and bias are two BF16 values, read as one word.
    const device uint* coefficients = (const device uint*)SB + g * NW + column_base + 4 * k_slice;
    const uint4 affine0 = *(const device uint4*)coefficients;
    const uint4 affine1 = *(const device uint4*)(coefficients + 16);
    float2 steps[2][2];
    #pragma unroll
    for (int block = 0; block < 2; ++block)
        #pragma unroll
        for (int r = 0; r < 2; ++r)
            steps[block][r] = ((device const float2*)AS)[(row_base + block * 16 + r * 8) * GROUPS + g];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        const uint affine = e < 8 ? affine0[e % 4] : affine1[e % 4];
        const float weight_scale = float(as_type<bfloat>(ushort(affine & 65535)));
        const float weight_bias = float(as_type<bfloat>(ushort(affine >> 16)));
        const int r = (e / 4) % 2;
        const float2 a0 = steps[0][r], a1 = steps[1][r];
        sums[0][e] = fma(a0.x * weight_scale, float(dot0[e]), fma(a0.y, weight_bias, sums[0][e]));
        sums[1][e] = fma(a1.x * weight_scale, float(dot1[e]), fma(a1.y, weight_bias, sums[1][e]));
    }
}
#pragma unroll
for (int e = 0; e < 16; ++e) {
    const int col = column_base + 4 * k_slice + e % 4 + 16 * (e / 8);
    const int row = row_base + 8 * ((e / 4) % 2);
    bfloat16_t lo = bfloat16_t(sums[0][e]), hi = bfloat16_t(sums[1][e]);
#if GLU
    // MLX's SwiGLU of the rounded products.
    const bfloat16_t g0 = Gate[row * NW + col], g1 = Gate[(row + 16) * NW + col];
    lo = (g0 * IronSigmoid()(g0)) * lo;
    hi = (g1 * IronSigmoid()(g1)) * hi;
#endif
    Y[row * NW + col] = lo;
    Y[(row + 16) * NW + col] = hi;
}
