use anyhow::anyhow;
use serde_json::Value;

use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArchitecture {
    /// Qwen3.5 dense execution graph. This also covers Qwen3.6 and Qwen3.8
    /// dense checkpoints that declare `model_type = "qwen3_5"`.
    Qwen35Dense,
    /// Qwen3.5 MoE execution graph. This also covers Qwen3.6 MoE checkpoints
    /// that declare `model_type = "qwen3_5_moe"`.
    Qwen35Moe,
    /// Qwen3.8 Flash-Next HC/GDN/QSA/PLE execution graph.
    Qwen38FlashNext,
    /// Qwen4 MoE using the shared HC/GDN/QSA/PLE execution graph.
    Qwen4Moe,
    /// Gemma4 dense execution graph. This accepts both tower-based
    /// `model_type = "gemma4"` checkpoints and encoder-free
    /// `model_type = "gemma4_unified"` checkpoints.
    Gemma4,
    Glm4MoeLite,
    /// Standard Llama-family GQA dense decoder. MiniCPM5-1B ships
    /// `model_type = "llama"` / `architectures = ["LlamaForCausalLM"]` and is a
    /// plain GQA dense checkpoint (no MoE / MLA / sliding-window / Q-K norm).
    Llama,
    /// Inkling 2 looped MoE decoder with an optional vision tower.
    Inkling2,
    /// Muse Glimmer dense decoder (interleaved sliding-window and full
    /// attention) with an optional vision tower.
    MuseGlimmer,
    /// MiniCPM-V-4.6 (`model_type = "minicpmv4_6"`). A vision-language model
    /// whose language backbone is Qwen3.5-text verbatim
    /// (`text_config.model_type = "qwen3_5_text"`; mlx-vlm derives its
    /// `LanguageModel` from `Qwen35LanguageModel`). The text path runs on the
    /// shared [`Qwen35Dense`](Self::Qwen35Dense) execution graph; the SigLIP
    /// vision tower + resampler are NOT yet supported, so image inputs are out
    /// of scope (text-only).
    MiniCpmV46,
    /// DiffusionGemma block-diffusion architecture (`model_type =
    /// "diffusion_gemma"`). Text-only support uses a dedicated serial
    /// canvas-denoising generation path rather than the causal-LM scheduler.
    DiffusionGemma,
}

impl ModelArchitecture {
    pub const EXPECTED_MODEL_TYPES: &'static str =
        "'qwen3_5', 'qwen3_5_moe', 'qwen4_exp', 'qwen4_moe', 'gemma4', 'gemma4_unified', 'glm4_moe_lite', 'llama', 'minicpmv4_6', 'inkling2_loop', 'inkling2', 'muse_glimmer', or 'diffusion_gemma'";

    pub fn from_config_value(raw: &Value) -> Result<Self> {
        let model_type = raw
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("config.json missing model_type"))?;
        Self::from_model_type(model_type)
    }

    pub fn from_model_type(model_type: &str) -> Result<Self> {
        match model_type {
            "qwen3_5" => Ok(Self::Qwen35Dense),
            "qwen3_5_moe" => Ok(Self::Qwen35Moe),
            "qwen4_exp" => Ok(Self::Qwen38FlashNext),
            "qwen4_moe" => Ok(Self::Qwen4Moe),
            "gemma4" | "gemma4_unified" => Ok(Self::Gemma4),
            "glm4_moe_lite" => Ok(Self::Glm4MoeLite),
            "llama" => Ok(Self::Llama),
            "inkling2" | "inkling2_loop" => Ok(Self::Inkling2),
            "muse_glimmer" => Ok(Self::MuseGlimmer),
            "minicpmv4_6" => Ok(Self::MiniCpmV46),
            "diffusion_gemma" => Ok(Self::DiffusionGemma),
            other => Err(anyhow!(
                "unsupported model_type: {other} (expected {})",
                Self::EXPECTED_MODEL_TYPES
            )),
        }
    }

    pub fn model_type(self) -> &'static str {
        match self {
            Self::Qwen35Dense => "qwen3_5",
            Self::Qwen35Moe => "qwen3_5_moe",
            Self::Qwen38FlashNext => "qwen4_exp",
            Self::Qwen4Moe => "qwen4_moe",
            Self::Gemma4 => "gemma4",
            Self::Glm4MoeLite => "glm4_moe_lite",
            Self::Llama => "llama",
            Self::Inkling2 => "inkling2_loop",
            Self::MuseGlimmer => "muse_glimmer",
            Self::MiniCpmV46 => "minicpmv4_6",
            Self::DiffusionGemma => "diffusion_gemma",
        }
    }

    /// The architecture's image input, built by its own model module.
    /// `max_image_pixels` is the server's image size cap (`None`: the
    /// model's default).
    pub fn vision_input_config(
        self,
        loader: &crate::core::Loader,
        max_image_pixels: Option<i32>,
    ) -> Result<crate::core::vision_input::VisionInputConfig> {
        use super::{gemma4, inkling2, minicpmv4_6, muse_glimmer, qwen3_5, qwen4_exp, qwen4_moe};
        match self {
            Self::Qwen35Dense | Self::Qwen35Moe => {
                qwen3_5::vision_input_config(loader, max_image_pixels)
            }
            Self::Qwen38FlashNext => qwen4_exp::vision_input_config(loader, max_image_pixels),
            Self::Qwen4Moe => qwen4_moe::vision_input_config(loader, max_image_pixels),
            Self::Inkling2 => inkling2::vision_input_config(loader, max_image_pixels),
            Self::MuseGlimmer => muse_glimmer::vision_input_config(loader, max_image_pixels),
            Self::Gemma4 => gemma4::vision_input_config(loader),
            Self::MiniCpmV46 => minicpmv4_6::vision_input_config(loader),
            Self::Glm4MoeLite | Self::Llama => {
                Ok(crate::core::vision_input::VisionInputConfig::TextOnly)
            }
            Self::DiffusionGemma => Err(anyhow!(
                "diffusion vision configuration requires its dedicated loader"
            )),
        }
    }

    pub fn uses_flash_graph(self) -> bool {
        matches!(self, Self::Qwen38FlashNext | Self::Qwen4Moe)
    }

    pub fn supports_prompt_lookup(self) -> bool {
        !matches!(
            self,
            Self::DiffusionGemma
                | Self::Inkling2
                | Self::MuseGlimmer
                | Self::Qwen38FlashNext
                | Self::Qwen4Moe
        )
    }
}

#[cfg(test)]
mod tests {
    use super::ModelArchitecture;

    #[test]
    fn prompt_lookup_is_limited_to_causal_scheduler_architectures() {
        for architecture in [
            ModelArchitecture::Qwen35Dense,
            ModelArchitecture::Qwen35Moe,
            ModelArchitecture::Gemma4,
            ModelArchitecture::Glm4MoeLite,
            ModelArchitecture::Llama,
            ModelArchitecture::MiniCpmV46,
        ] {
            assert!(architecture.supports_prompt_lookup(), "{architecture:?}");
        }
        assert!(!ModelArchitecture::DiffusionGemma.supports_prompt_lookup());
    }
}
