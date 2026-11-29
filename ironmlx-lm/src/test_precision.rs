//! Process-wide MLX precision for tests.
//!
//! The `ironmlx` binary disables TF32 before MLX initializes, so FP32 matmuls
//! run in full FP32 in production. MLX otherwise uses TF32 for FP32 matmuls on
//! GPUs with neural accelerators (Apple GPU generation 17+) and caches the
//! setting on first read. Tests that compare fused kernels with MLX matmuls
//! must see the production setting, so set it from a process constructor,
//! before libtest starts scheduling tests. An explicit value is kept.

#[ctor::ctor(unsafe)]
fn match_production_mlx_precision() {
    if std::env::var_os("MLX_ENABLE_TF32").is_none() {
        std::env::set_var("MLX_ENABLE_TF32", "0");
    }
}
