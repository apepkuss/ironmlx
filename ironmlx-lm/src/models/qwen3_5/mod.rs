//! Qwen3.5 dense model with text and VL runtime paths.
//!
//! Hybrid 32-layer model alternating gated-full-attention (`AttnKind::Full`)
//! and gated-delta-net linear attention (`AttnKind::Linear`) by
//! `(layer_idx + 1) % full_attention_interval == 0`.

mod config;
mod dflash2_lane;
mod model;
pub(crate) mod speculative;
mod text_model;

pub mod cross_modal;
pub mod image_processor;

pub use config::{Qwen35Config, RopeParams, VisionConfig};
pub use model::{Qwen35Model, MIN_KV_CACHE_CAP_FOR_GPU_PERF};
pub use text_model::Qwen35TextModel;

/// Image input of a Qwen3.5 / Qwen3.6 checkpoint (text-only without a
/// `vision_config`). `max_image_pixels` caps the processor's range.
pub fn vision_input_config(
    loader: &crate::core::Loader,
    max_image_pixels: Option<i32>,
) -> crate::Result<crate::core::vision_input::VisionInputConfig> {
    image_processor::QwenImageInput::config_from_loader(
        loader,
        max_image_pixels,
        image_processor::Rescale::Float,
        false,
    )
}
