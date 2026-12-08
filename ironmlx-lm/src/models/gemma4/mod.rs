//! Gemma4 model support.
//!
//! Scope: `model_type=gemma4` and `model_type=gemma4_unified` with
//! dense or MoE text blocks. Vision supports image + text prompts.
//! Audio/video remain intentionally out of scope.

mod attention;
mod config;
mod cross_modal;
mod decoder_layer;
pub(crate) mod drafter;
pub mod image_processor;
mod mlp;
mod model;
mod moe;
mod ops;
pub(crate) mod precision;
mod profile;
mod quant_fusion;
mod rope;
mod text_model;
pub(crate) mod vision;

pub use config::{
    Gemma4AssistantConfig, Gemma4Config, Gemma4LayerKind, Gemma4RopeParams, Gemma4TextConfig,
    Gemma4VisionConfig,
};
pub use drafter::Gemma4AssistantModel;
pub use drafter::{
    draft_position_for_shared_kv, shared_kv_row_prefix_on, shared_kv_row_trim_suffix_on,
};
pub use model::Gemma4Model;
pub use text_model::{Gemma4SharedKvStates, Gemma4TextModel};

pub use attention::SharedKv;
pub use config::Gemma4VisionRopeParams;
pub use drafter::{gemma4_shared_kv_from_cache_on, Gemma4DrafterStepOutput};
pub use text_model::Gemma4TextForwardOutput;

/// Image input of a Gemma4 checkpoint (text-only without a vision encoder).
pub fn vision_input_config(
    loader: &crate::core::Loader,
) -> crate::Result<crate::core::vision_input::VisionInputConfig> {
    let config = Gemma4Config::from_loader(loader)?;
    Ok(match config.vision_config {
        Some(vision_config) => {
            crate::core::vision_input::VisionInputConfig::image(image_processor::Gemma4ImageInput {
                vision_config,
                image_token_id: config.image_token_id,
            })
        }
        None => crate::core::vision_input::VisionInputConfig::TextOnly,
    })
}

#[cfg(test)]
mod tests {
    use mlx::Dtype;

    #[test]
    fn drafter_sliding_mask_is_bidirectional() {
        let mask = super::drafter::build_bidirectional_swa_mask_for_test(
            2,
            4,
            6,
            3,
            None,
            0,
            Dtype::Float32,
        )
        .unwrap()
        .expect("window requires a mask");
        let values: Vec<f32> = mask.to_vec().unwrap();
        let k_len = 6usize;
        let at = |q: usize, k: usize| values[q * k_len + k];

        assert!(at(0, 0).is_infinite() && at(0, 0).is_sign_negative());
        assert_eq!(at(0, 2), 0.0);
        assert_eq!(at(0, 5), 0.0);
        assert_eq!(at(1, 3), 0.0);
        assert_eq!(at(1, 5), 0.0);
    }
}
