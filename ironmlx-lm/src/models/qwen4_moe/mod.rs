//! Qwen4 MoE (`qwen4_moe`): its graph, M5 execution profile, embedded MTP
//! head, load plan and memory rules. Request state, storage and generic kernels
//! come from [`super::flash_core`], shared with Qwen3.8 Flash-Next.
pub mod attention;
pub mod config;
pub use super::flash_core::history;
#[cfg(unix)]
pub use super::flash_core::{cache, layer_state};
#[cfg(unix)]
mod expert_loan;
pub mod hyper;
mod layout;
use super::flash_core::index_scores;
pub(crate) use layout::{normalize_text, normalize_vision};
pub mod math;
#[cfg(unix)]
mod model;
#[cfg(unix)]
mod ordinary_decode;
mod ordinary_hc;
use super::flash_core::ordinary_sdpa;
#[cfg(feature = "test-support")]
pub use super::flash_core::paged_moe::PagedMoe;
#[cfg(unix)]
use super::flash_core::{paged_moe, paged_qsa};
#[cfg(unix)]
pub mod ple;
pub use super::flash_core::ple_index;
pub(crate) mod m5_rows;
pub(crate) mod m5_tiles;
mod m5_window;
#[cfg(unix)]
pub mod ple_rows;
#[cfg(unix)]
mod ple_stream;
pub(crate) mod qwen4_m5;
#[cfg(unix)]
mod qwen4_m5_draft;
mod qwen4_m5_head;
mod qwen4_m5_ple;
mod qwen4_m5_sdpa;
#[cfg(unix)]
pub mod text_model;
pub use text_model::{default_kv_precision, set_default_kv_precision};
#[cfg(unix)]
mod vision;
#[cfg(unix)]
mod weight_residency;
mod window_tree;

#[cfg(unix)]
pub mod load_plan;

#[cfg(unix)]
use super::flash_core::indexed_sdpa;
use super::flash_core::qsa_kernel;

pub mod mtp;

#[cfg(unix)]
mod dflash2;
mod draft_alignment;
#[cfg(unix)]
mod m1_verify;

/// Most pixels a Qwen4 MoE input image keeps by default (8192 image tokens),
/// unless `--max-image-pixels` sets another limit within the checkpoint's own
/// 16,777,216. On M5 Max one image costs about 3 s at 4 MP, 10 s at 8 MP and
/// 33 s at 16 MP; 8 MP keeps a Retina laptop screenshot at full resolution.
pub const QWEN4_DEFAULT_MAX_IMAGE_PIXELS: i32 = 8_388_608;

/// Qwen4 MoE's image input: the Qwen3-VL processor with the pinned MLX-VLM
/// NumPy rescaling arithmetic, [`QWEN4_DEFAULT_MAX_IMAGE_PIXELS`] unless a
/// cap is given, and structured image parts for its chat template.
pub fn vision_input_config(
    loader: &crate::core::Loader,
    max_image_pixels: Option<i32>,
) -> crate::Result<crate::core::vision_input::VisionInputConfig> {
    super::qwen3_5::image_processor::QwenImageInput::config_from_loader(
        loader,
        max_image_pixels.or(Some(QWEN4_DEFAULT_MAX_IMAGE_PIXELS)),
        super::qwen3_5::image_processor::Rescale::NumpyReference,
        true,
    )
}

#[cfg(all(test, unix))]
mod verify_rows_tests;
