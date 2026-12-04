//! Metal capture (debug / profiling) — wraps `mlx::core::metal::start_capture`
//! and `stop_capture` from MLX C++.
//!
//! Used to produce Xcode-readable `.gputrace` bundles for per-kernel Metal
//! profiling. The output file can be opened in Xcode to inspect each kernel's
//! GPU time, occupancy, argument binding, etc.
//!
//! # Requirements
//!
//! Capture requires the `MTL_CAPTURE_ENABLED=1` environment variable at the
//! time the process starts (Apple's gating for debug-mode capture). Without
//! it, `start_capture` throws "Metal Capture is not enabled".
//!
//! # Example
//!
//! ```no_run
//! use mlx::metal;
//!
//! # fn main() -> mlx::Result<()> {
//! metal::start("/tmp/my_run.gputrace")?;
//! // ... run MLX ops you want to profile ...
//! metal::stop()?;
//! # Ok(())
//! # }
//! ```
//!
//! Open the resulting `.gputrace` in Xcode (File → Open) to view per-kernel
//! timing.

use crate::{Error, Result};

/// Configure the exact MLX Metal library loaded by this process.
///
/// Call this before creating any MLX device, stream, or array. IronMLX's App
/// launcher uses it to pin the helper to `IronMLX.app/Contents/Resources/
/// mlx.metallib` without relying on an environment variable or MLX's internal
/// fallback search order.
pub fn set_metallib_path(path: &str) -> Result<()> {
    mlx_sys::metal::ffi::set_metallib_path(path).map_err(Error::from)
}

/// Initialize the MLX device and run one kernel from its metallib, so a
/// missing, corrupt or unrelated resource fails here with its reason instead
/// of at the first request.
pub fn verify_runtime() -> Result<()> {
    let probe = crate::Array::try_from((&[2_f32][..], &[1_i32][..]))?;
    let sum = crate::ops::binary::add(&probe, &probe)?.to_vec::<f32>()?;
    if sum == [4.0] {
        Ok(())
    } else {
        Err(Error::Mlx(format!("Metal probe returned {sum:?}")))
    }
}

/// Open an Xcode-compatible `.gputrace` file at `path` and start capturing
/// every Metal command submitted on the default device until [`stop`] is
/// called.
///
/// Errors if Metal capture is not enabled (set `MTL_CAPTURE_ENABLED=1` before
/// process start), the path is not writable, or a capture is already running.
pub fn start(path: &str) -> Result<()> {
    mlx_sys::metal::ffi::start_capture(path).map_err(Error::from)
}

/// Finalize the in-progress capture started by [`start`]. Errors if no
/// capture is active.
pub fn stop() -> Result<()> {
    mlx_sys::metal::ffi::stop_capture().map_err(Error::from)
}

/// Return the Metal device's architecture name as reported by MLX
/// (`MTLDevice.architecture.name` via `mlx::core::metal::device_info()`).
///
/// Examples on Apple Silicon:
/// - `"apple_g13s"` — M1 Pro / M1 Pro Max (16-core GPU)
/// - `"apple_g13d"` — M1 Pro Max (32-core GPU)
/// - `"apple_g14g"` — M2
/// - `"apple_g15p"` — M3 Pro / M3 Max
///
/// Used by diagnostics that need per-chip Metal behavior without
/// re-implementing the Metal device query in Rust.
///
/// Errors if the Metal backend isn't available on this system.
pub fn architecture() -> Result<String> {
    mlx_sys::metal::ffi::device_architecture().map_err(Error::from)
}

/// Whether MLX may use its NAX (neural accelerator) kernels on this device
/// and OS (`mlx::core::metal::is_nax_available()`): the condition MLX checks
/// before choosing a NAX kernel, such as its full attention for head dims
/// 64, 96 and 128.
///
/// Errors if the Metal backend isn't available on this system.
pub fn nax_available() -> Result<bool> {
    mlx_sys::metal::ffi::nax_available().map_err(Error::from)
}

/// Precompiled prefill kernel libraries for Apple GPU generation 17+.
pub use mlx_sys::shaders as prefill_shaders;

/// Configure the QMM M-tile prefill library (an empty path disables it).
/// Must run before the first prefill; returns `false` if it is too late.
pub fn set_prefill_qmm_mtile_library(path: &str) -> bool {
    mlx_sys::metal::ffi::set_prefill_qmm_mtile_library(path)
}

/// Configure the D256 NAX prefill attention library (an empty path disables
/// it). Must run before the first prefill; returns `false` if it is too late.
pub fn set_prefill_d256_nax_library(path: &str) -> bool {
    mlx_sys::metal::ffi::set_prefill_d256_nax_library(path)
}

/// Fewest keys at which a causal attention chunk of any GQA layout takes the
/// D256 NAX prefill attention (0: only the dense 27B layout). Must run
/// before the first prefill; returns `false` if it is too late.
pub fn set_prefill_d256_nax_min_keys(keys: i32) -> bool {
    mlx_sys::metal::ffi::set_prefill_d256_nax_min_keys(keys)
}

/// Fewest keys at which a query block of at most 8 rows (decode, speculative
/// verify) takes the split-K D256 NAX attention (0: never; needs the D256 NAX
/// library). Must run before the first attention; returns `false` if it is
/// too late.
pub fn set_decode_d256_nax_min_keys(keys: i32) -> bool {
    mlx_sys::metal::ffi::set_decode_d256_nax_min_keys(keys)
}

/// The fewest keys at which short query blocks take the split-K D256 NAX
/// attention, or 0 if it cannot run. Resolves the settings: call only after
/// the profile configured them.
pub fn decode_d256_nax_active_min_keys() -> i32 {
    mlx_sys::metal::ffi::decode_d256_nax_active_min_keys()
}

/// Run the BM128 QMM M-tile kernel for every affine4/g64 prefill chunk of at
/// least 256 rows (bit-identical to MLX's kernel), not only the dense 27B MLP
/// shapes. Must run before the first QMM; returns `false` if it is too late.
pub fn set_prefill_qmm_mtile_any_shape(enabled: bool) -> bool {
    mlx_sys::metal::ffi::set_prefill_qmm_mtile_any_shape(enabled)
}

/// Enable or disable the masked causal softmax prefill fallback. Must run
/// before the first prefill; returns `false` if it is too late.
pub fn set_prefill_masked_softmax(enabled: bool) -> bool {
    mlx_sys::metal::ffi::set_prefill_masked_softmax(enabled)
}

/// Whether MLX routes FP32 matrix products through TF32.
pub fn tf32_enabled() -> bool {
    mlx_sys::metal::ffi::tf32_enabled()
}
