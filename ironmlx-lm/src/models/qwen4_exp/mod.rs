//! Qwen3.8 Flash-Next (`qwen4_exp`): its graph, load plan, DFlash2 target and
//! memory rules. Request state, storage and generic kernels come from
//! [`super::flash_core`], shared with Qwen4 MoE.
pub mod attention;
pub mod config;
#[cfg(unix)]
pub use super::flash_core::{cache, layer_state};
#[cfg(unix)]
mod dflash2;
pub use super::flash_core::history;
pub mod hyper;
pub mod math;
#[cfg(unix)]
mod model;
#[cfg(feature = "test-support")]
pub use super::flash_core::paged_moe::PagedMoe;
#[cfg(unix)]
use super::flash_core::{paged_moe, paged_qsa};
#[cfg(unix)]
pub mod ple;
pub use super::flash_core::ple_index;
#[cfg(unix)]
pub mod ple_rows;
#[cfg(unix)]
pub mod text_model;
#[cfg(unix)]
mod vision;
#[cfg(unix)]
mod weight_residency;

#[cfg(unix)]
pub mod load_plan;

/// Flash-Next's image input: the Qwen3-VL processor with the pinned MLX-VLM
/// NumPy rescaling arithmetic (text-only without a `vision_config`).
pub fn vision_input_config(
    loader: &crate::core::Loader,
    max_image_pixels: Option<i32>,
) -> crate::Result<crate::core::vision_input::VisionInputConfig> {
    super::qwen3_5::image_processor::QwenImageInput::config_from_loader(
        loader,
        max_image_pixels,
        super::qwen3_5::image_processor::Rescale::NumpyReference,
        false,
    )
}

use super::flash_core::qsa_kernel;
