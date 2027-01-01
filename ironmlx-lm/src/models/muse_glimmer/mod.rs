//! Muse Glimmer: dense text decoder with interleaved sliding-window and full
//! attention, and a windowed vision tower.
pub mod config;
mod dflash2;
pub mod image_processor;
mod layers;
mod model;
mod ops;
mod vision;
mod window;
pub use config::MuseGlimmerConfig;
pub use dflash2::ensure_dflash2_target;
pub use model::MuseGlimmerModel;

/// Image input of a Muse Glimmer checkpoint (text-only without a vision
/// tower). `max_image_pixels` lowers the size images are resized to
/// (`None`: the model's own limit).
pub fn vision_input_config(
    loader: &crate::core::Loader,
    max_image_pixels: Option<i32>,
) -> crate::Result<crate::core::vision_input::VisionInputConfig> {
    let config = MuseGlimmerConfig::from_loader(loader)?;
    Ok(match config.vision_config {
        Some(vision) => crate::core::vision_input::VisionInputConfig::image(
            image_processor::MuseGlimmerImageInput::new(
                &vision,
                config.image_token_id,
                max_image_pixels,
            )?,
        ),
        None => crate::core::vision_input::VisionInputConfig::TextOnly,
    })
}
