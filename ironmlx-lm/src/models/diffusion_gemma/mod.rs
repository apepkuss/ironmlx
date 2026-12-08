mod attention;
mod config;
mod generation;
mod model;
mod moe;
mod ops;
mod rope;

pub use config::{DiffusionGemmaConfig, DiffusionGemmaGenerationConfig, DiffusionGemmaTextConfig};
pub use generation::{
    generate_image_text, generate_image_text_with_events,
    generate_image_text_with_events_constrained, generate_text, generate_text_with_events,
    generate_text_with_events_constrained, DiffusionGemmaEventSink, DiffusionGemmaGenerateEvent,
};
pub use model::DiffusionGemmaModel;

pub use config::{DiffusionGemmaLayerKind, DiffusionGemmaRopeParams, DiffusionGemmaSamplerConfig};
pub use model::DiffusionGemmaCache;

/// DiffusionGemma's image input: the Gemma4 image processor and
/// placeholders. Every DiffusionGemma checkpoint has a vision encoder.
pub fn vision_input_config(
    config: &DiffusionGemmaConfig,
) -> crate::Result<crate::core::vision_input::VisionInputConfig> {
    let vision_config = config
        .vision_config
        .clone()
        .ok_or_else(|| anyhow::anyhow!("DiffusionGemma config has no vision_config"))?;
    Ok(crate::core::vision_input::VisionInputConfig::image(
        super::gemma4::image_processor::Gemma4ImageInput {
            vision_config,
            image_token_id: config.image_token_id,
        },
    ))
}
