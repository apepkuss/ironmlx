//! Muse Glimmer text and vision configuration.
use anyhow::{ensure, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct MuseGlimmerConfig {
    pub model_type: String,
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
    #[serde(default = "image_token")]
    pub image_token_id: i32,
}
fn image_token() -> i32 {
    200_092
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextLayerKind {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub sliding_window: i32,
    pub layer_types: Vec<TextLayerKind>,
    /// RoPE base of each layer; 0 for a layer without position encoding.
    pub layer_rope_theta: Vec<f32>,
    pub rms_norm_eps: f32,
    /// Epsilon of the two norms applied to a block's output.
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub max_position_embeddings: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionLayerKind {
    WindowAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub patch_size: i32,
    pub patch_temporal: i32,
    pub merge_size: i32,
    pub pos_emb_height: i32,
    pub pos_emb_width: i32,
    pub layer_norm_eps: f32,
    pub layer_types: Vec<VisionLayerKind>,
    pub rope_parameters: VisionRope,
    /// Whether patch (row, column) reads the position table at (row, column).
    /// Checkpoints without the flag were trained reading it transposed.
    #[serde(default)]
    pub use_ij_pos_encoding: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionRope {
    pub rope_theta: f32,
}

impl MuseGlimmerConfig {
    pub fn from_value(value: &serde_json::Value) -> Result<Self> {
        let config: Self = serde_json::from_value(value.clone())?;
        ensure!(
            config.model_type == "muse_glimmer",
            "expected a Muse Glimmer configuration"
        );
        config.text_config.validate()?;
        if let Some(vision) = &config.vision_config {
            vision.validate()?;
        }
        ensure!(
            (0..config.text_config.vocab_size).contains(&config.image_token_id),
            "Muse Glimmer image token is outside the vocabulary"
        );
        Ok(config)
    }

    pub fn from_loader(loader: &crate::core::Loader) -> Result<Self> {
        Self::from_value(loader.config_raw_value())
    }
}

impl TextConfig {
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types[layer] == TextLayerKind::SlidingAttention
    }

    /// The layer's RoPE base, `None` for a layer without position encoding.
    pub fn rope_theta(&self, layer: usize) -> Option<f32> {
        Some(self.layer_rope_theta[layer]).filter(|theta| *theta != 0.0)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden_size > 0
                && self.intermediate_size > 0
                && self.num_hidden_layers > 0
                && self.vocab_size > 0
                && self.sliding_window > 0
                && self.max_position_embeddings > 0,
            "invalid Muse Glimmer text dimensions"
        );
        ensure!(
            self.num_attention_heads > 0
                && self.num_key_value_heads > 0
                && self.num_attention_heads % self.num_key_value_heads == 0
                && self.head_dim > 0
                && self.head_dim % 2 == 0,
            "invalid Muse Glimmer attention dimensions"
        );
        ensure!(
            self.layer_types.len() == self.num_hidden_layers
                && self.layer_rope_theta.len() == self.num_hidden_layers,
            "Muse Glimmer needs an attention type and a RoPE base for every layer"
        );
        ensure!(
            self.layer_rope_theta
                .iter()
                .all(|theta| theta.is_finite() && *theta >= 0.0)
                && [
                    self.rms_norm_eps,
                    self.post_norm_eps,
                    self.qk_scale_factor,
                    self.output_multiplier,
                    self.final_logit_softcapping,
                ]
                .iter()
                .all(|x| x.is_finite() && *x > 0.0),
            "invalid Muse Glimmer numerical parameters"
        );
        Ok(())
    }
}

impl VisionConfig {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.hidden_size > 0
                && self.intermediate_size > 0
                && self.num_hidden_layers > 0
                && self.num_attention_heads > 0
                && self.hidden_size % self.num_attention_heads == 0
                && (self.hidden_size / self.num_attention_heads) % 4 == 0
                && self.patch_size > 0
                && self.patch_temporal > 0
                && self.merge_size > 0
                && self.pos_emb_height > 0
                && self.pos_emb_height == self.pos_emb_width
                && self.layer_types.len() == self.num_hidden_layers
                && self.layer_norm_eps > 0.0
                && self.rope_parameters.rope_theta > 0.0,
            "invalid Muse Glimmer vision configuration"
        );
        Ok(())
    }
}
