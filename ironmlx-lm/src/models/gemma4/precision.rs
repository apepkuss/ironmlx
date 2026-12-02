//! Floating dtype Gemma 4 computes in on this Mac.
//!
//! Gemma 4 activations and K/V follow the dtype of its floating weights,
//! which the published checkpoints store as BF16. Apple GPUs of generation
//! 13 and 14 (M1, M2) run BF16 arithmetic no faster than F32, while F16 runs
//! at the double 16-bit rate, so there the BF16 weights load as F16 and the
//! whole model computes in F16. F16 keeps the BF16 size, and its range
//! (65504) covers Gemma 4's residual stream with a wide margin.

use anyhow::bail;
use mlx::Dtype;

use crate::Result;

/// Overrides the automatic choice: `auto` (default), `bf16` or `f16`.
pub const FLOAT_DTYPE_ENV: &str = "IRONMLX_GEMMA4_FLOAT_DTYPE";

/// Newest Apple GPU generation without fast BF16 arithmetic (M2).
const LAST_SLOW_BF16_GENERATION: u32 = 14;

/// Whether `model_type` (a config root) is a Gemma 4 target, drafter or
/// text-only checkpoint, all of which must share one activation dtype.
pub(crate) fn is_gemma4_model_type(model_type: &str) -> bool {
    matches!(
        model_type,
        "gemma4"
            | "gemma4_unified"
            | "gemma4_text"
            | "gemma4_unified_text"
            | "gemma4_assistant"
            | "gemma4_unified_assistant"
    )
}

/// The dtype Gemma 4's BF16 weights load as on this GPU, or `None` to keep
/// them BF16.
pub(crate) fn bf16_weight_load_dtype() -> Result<Option<Dtype>> {
    let setting = std::env::var(FLOAT_DTYPE_ENV).ok();
    let architecture = ironmlx_core::m5_profile::hardware_architecture();
    resolve(setting.as_deref(), architecture.as_deref())
}

fn resolve(setting: Option<&str>, architecture: Option<&str>) -> Result<Option<Dtype>> {
    match setting.unwrap_or("auto") {
        "auto" => Ok(architecture
            .and_then(ironmlx_core::m5_profile::gpu_generation)
            .filter(|&generation| generation <= LAST_SLOW_BF16_GENERATION)
            .map(|_| Dtype::Float16)),
        "bf16" => Ok(None),
        "f16" => Ok(Some(Dtype::Float16)),
        other => bail!("{FLOAT_DTYPE_ENV} must be auto, bf16 or f16, got `{other}`"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_m1_and_m2_compute_in_f16_by_default() {
        for arch in [
            "applegpu_g13s",
            "applegpu_g13p",
            "applegpu_g14g",
            "applegpu_g14d",
        ] {
            assert_eq!(resolve(None, Some(arch)).unwrap(), Some(Dtype::Float16));
        }
        for arch in ["applegpu_g15s", "applegpu_g16p", "applegpu_g17s", "unknown"] {
            assert_eq!(resolve(Some("auto"), Some(arch)).unwrap(), None);
        }
        assert_eq!(resolve(None, None).unwrap(), None);
        assert_eq!(resolve(Some("bf16"), Some("applegpu_g13s")).unwrap(), None);
        assert_eq!(
            resolve(Some("f16"), Some("applegpu_g17s")).unwrap(),
            Some(Dtype::Float16)
        );
        assert!(resolve(Some("f32"), Some("applegpu_g17s")).is_err());
    }
}
