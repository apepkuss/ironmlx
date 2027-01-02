//! Model loader — opens a directory containing `config.json` +
//! `tokenizer_config.json` + safetensors weights, exposes tensor lookup
//! by full key and parsed quantization metadata.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Context};
use mlx::{Array, Dtype};
use serde::{Deserialize, Serialize};

use super::load_observer::{CancelFlag, LoadObserver, WeightComponent};
use crate::Result;

/// Default number of weight bytes per evaluation chunk while a loader
/// materializes its tensors. Each finished chunk is a progress report and a
/// cancellation point.
pub const WEIGHT_EVAL_CHUNK_BYTES: u64 = 1 << 30;

/// Measurement-only override of [`WEIGHT_EVAL_CHUNK_BYTES`]; `0` evaluates all
/// weights in one call.
const WEIGHT_EVAL_CHUNK_BYTES_ENV: &str = "IRONMLX_WEIGHT_EVAL_CHUNK_BYTES";

fn weight_eval_chunk_bytes() -> u64 {
    std::env::var(WEIGHT_EVAL_CHUNK_BYTES_ENV)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(WEIGHT_EVAL_CHUNK_BYTES)
}

/// Storage bytes retained by the runtime after loader sanitization, split by
/// the runtime component that consumes them. This is a storage inventory,
/// not a promise of additional first-use memory liability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadedTensorComponentBytes {
    pub text: usize,
    pub vision: usize,
}

// Preserve existing public import paths while the weight contract is separated.
pub use super::weights::{QuantMeta, QuantMode};
use super::weights::{WeightMap, WeightSource};

/// Metadata-only compatibility result used before weight transfer begins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelMetadataPreflight {
    pub model_type: String,
    pub artifact_role: &'static str,
    pub quantization: Option<QuantizationMetadataPreflight>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QuantizationMetadataPreflight {
    pub mode: &'static str,
    pub bits: i32,
    pub group_size: i32,
    pub override_count: usize,
}

fn is_dflash2_draft_metadata(config: &serde_json::Value) -> bool {
    config
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|architectures| {
            architectures
                .iter()
                .any(|value| value.as_str() == Some("DFlash2DraftModel"))
        })
}

fn positive_integer(config: &serde_json::Value, key: &str) -> Result<i64> {
    let value = config
        .get(key)
        .and_then(serde_json::Value::as_i64)
        .ok_or_else(|| anyhow!("DFlash2 config missing integer {key}"))?;
    if value <= 0 {
        return Err(anyhow!(
            "DFlash2 config {key} must be positive, got {value}"
        ));
    }
    Ok(value)
}

fn validate_dflash2_draft_metadata(config: &serde_json::Value) -> Result<()> {
    if config.get("model_type").and_then(serde_json::Value::as_str) != Some("qwen3") {
        return Err(anyhow!("DFlash2 draft model_type must be qwen3"));
    }

    let hidden_size = positive_integer(config, "hidden_size")?;
    let vocab_size = positive_integer(config, "vocab_size")?;
    let _num_hidden_layers = positive_integer(config, "num_hidden_layers")?;
    if config["is_causal"] == true {
        crate::models::dflash2::DFlash2Config::parse(config)?;
        return Ok(());
    }
    // A draft may write the key as null and leave its target's depth to the
    // runtime. That is a draft this version does not run, not a broken one:
    // the "unsupported DFlash2 configuration:" prefix lets a client still
    // download its files.
    if config
        .get("num_target_layers")
        .is_some_and(serde_json::Value::is_null)
    {
        return Err(anyhow!(
            "unsupported DFlash2 configuration: num_target_layers is not stated"
        ));
    }
    let num_target_layers = positive_integer(config, "num_target_layers")?;
    let dflash = config
        .get("dflash_config")
        .ok_or_else(|| anyhow!("DFlash2 config missing dflash_config"))?;
    let block_size = positive_integer(dflash, "block_size")?;
    let conv_group_size = positive_integer(dflash, "conv_group_size")?;
    let _conv_kernel_size = positive_integer(dflash, "conv_kernel_size")?;
    let _selector_rank = positive_integer(dflash, "selector_rank")?;
    let selector_top_k = positive_integer(dflash, "selector_top_k")?;

    if block_size < 2 {
        return Err(anyhow!(
            "DFlash2 config block_size must be at least 2, got {block_size}"
        ));
    }
    if hidden_size % conv_group_size != 0 {
        return Err(anyhow!(
            "DFlash2 conv_group_size {conv_group_size} must divide hidden_size {hidden_size}"
        ));
    }
    if selector_top_k > vocab_size {
        return Err(anyhow!(
            "DFlash2 selector_top_k {selector_top_k} exceeds vocab_size {vocab_size}"
        ));
    }

    let mask_token_id = dflash
        .get("mask_token_id")
        .and_then(serde_json::Value::as_i64)
        .ok_or_else(|| anyhow!("DFlash2 config missing integer mask_token_id"))?;
    if !(0..vocab_size).contains(&mask_token_id) {
        return Err(anyhow!(
            "DFlash2 mask_token_id {mask_token_id} is outside vocab_size {vocab_size}"
        ));
    }

    let target_layer_ids = dflash
        .get("target_layer_ids")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow!("DFlash2 config missing target_layer_ids"))?;
    if target_layer_ids.is_empty() {
        return Err(anyhow!("DFlash2 target_layer_ids must not be empty"));
    }
    let mut previous = None;
    for value in target_layer_ids {
        let layer_id = value
            .as_i64()
            .ok_or_else(|| anyhow!("DFlash2 target_layer_ids must contain integers"))?;
        if !(0..num_target_layers).contains(&layer_id) {
            return Err(anyhow!(
                "DFlash2 target layer {layer_id} is outside num_target_layers {num_target_layers}"
            ));
        }
        if previous.is_some_and(|prior| layer_id <= prior) {
            return Err(anyhow!(
                "DFlash2 target_layer_ids must be unique and strictly increasing"
            ));
        }
        previous = Some(layer_id);
    }

    // The context projection concatenates every tapped target layer, so the
    // tap count is independent of the draft depth.
    Ok(())
}

const FRACTIONAL_Q4_DRAFTS_ONLY: &str =
    "unsupported quantization: a fractional_q4 checkpoint loads as a DFlash2 draft only";

/// Validate architecture and quantization metadata without opening weights.
///
/// Tensor storage is still validated by [`Loader`] when the completed snapshot
/// is opened.
pub fn preflight_model_metadata(model_dir: &Path) -> Result<ModelMetadataPreflight> {
    let config_path = model_dir.join("config.json");
    if !config_path.exists() && model_dir.join("mlx_config.json").exists() {
        return preflight_laya_metadata(model_dir);
    }
    let config_raw: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(&config_path)
            .with_context(|| format!("opening {}", config_path.display()))?,
    )
    .with_context(|| format!("parsing {}", config_path.display()))?;
    let model_type = config_raw
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| anyhow!("config.json missing model_type"))?;

    let artifact_role = if model_type == "embedding_gemma2" {
        crate::models::embedding_gemma2::validate_config(&config_raw)?;
        "embedding"
    } else if is_dflash2_draft_metadata(&config_raw) {
        validate_dflash2_draft_metadata(&config_raw)?;
        "dflash2_drafter"
    } else {
        match model_type {
            "qwen3_5_mtp" => "qwen_mtp",
            "gemma4_assistant" | "gemma4_unified_assistant" => "gemma4_drafter",
            _ => {
                crate::models::ModelArchitecture::from_model_type(model_type)?;
                match model_type {
                    "qwen4_exp" => {
                        crate::models::qwen4_exp::config::from_root(&config_raw)?;
                    }
                    "qwen4_moe" => {
                        let cfg = crate::models::qwen4_moe::config::from_root(&config_raw)?;
                        crate::models::qwen4_moe::load_plan::validate_checkpoint(
                            &config_raw,
                            &cfg,
                        )?;
                    }
                    _ => {}
                }
                "base"
            }
        }
    };

    if super::fractional_q4::declared(&config_raw)? {
        anyhow::ensure!(
            artifact_role == "dflash2_drafter",
            "{FRACTIONAL_Q4_DRAFTS_ONLY}"
        );
        return Ok(ModelMetadataPreflight {
            model_type: model_type.to_owned(),
            artifact_role,
            quantization: Some(QuantizationMetadataPreflight {
                mode: "fractional_q4",
                bits: 4,
                group_size: super::fractional_q4::GROUP,
                override_count: 0,
            }),
        });
    }
    let optiq_metadata = load_optiq_metadata(model_dir)?;
    let quant = parse_quant_meta_with_optiq(&config_raw, optiq_metadata.as_ref())?;
    let quant_overrides = match quant {
        Some(global) => {
            parse_quant_overrides_with_optiq(&config_raw, global, optiq_metadata.as_ref())?
        }
        None => HashMap::new(),
    };
    let quantization = quant.map(|value| QuantizationMetadataPreflight {
        mode: match value.mode {
            QuantMode::Affine => "affine",
            QuantMode::OptiQ => "optiq",
            QuantMode::Mxfp4 => "mxfp4",
            QuantMode::Mxfp8 => "mxfp8",
        },
        bits: value.bits,
        group_size: value.group_size,
        override_count: quant_overrides.len(),
    });

    Ok(ModelMetadataPreflight {
        model_type: model_type.to_owned(),
        artifact_role,
        quantization,
    })
}

fn preflight_laya_metadata(model_dir: &Path) -> Result<ModelMetadataPreflight> {
    let mlx_config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(model_dir.join("mlx_config.json"))?)?;
    let encoder: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(model_dir.join("encoder/config.json"))?)?;
    let agent: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(model_dir.join("rl_agent_config.json"))?)?;
    if mlx_config.get("format").and_then(serde_json::Value::as_str) != Some("laya-mlx")
        || mlx_config
            .get("format_version")
            .and_then(serde_json::Value::as_u64)
            != Some(1)
        || mlx_config
            .get("repository")
            .and_then(serde_json::Value::as_str)
            != Some("aac6fef/laya-multilingual-mlx")
        || mlx_config.get("dtype").and_then(serde_json::Value::as_str) != Some("float16")
        || encoder
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            != Some("modernbert")
        || agent.get("max_len").and_then(serde_json::Value::as_u64) != Some(1024)
        || agent
            .get("head_max_len")
            .and_then(serde_json::Value::as_u64)
            != Some(256)
    {
        return Err(anyhow!("unsupported Laya multilingual MLX metadata"));
    }
    Ok(ModelMetadataPreflight {
        model_type: "laya_multilingual_mlx".into(),
        artifact_role: "decision",
        quantization: None,
    })
}

/// HF `eos_token_id` field — single int or list of ints.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    /// Single end-of-sequence token id.
    Single(u32),
    /// Multiple end-of-sequence token ids.
    Multi(Vec<u32>),
}

/// Subset of `tokenizer_config.json` fields ironmlx cares about.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct TokenizerConfig {
    /// Jinja chat template string.
    #[serde(default)]
    pub chat_template: Option<String>,
    /// EOS token literal (e.g. `"</s>"`).
    #[serde(default)]
    pub eos_token: Option<String>,
    /// BOS token literal.
    #[serde(default)]
    pub bos_token: Option<String>,
    /// Pad token literal.
    #[serde(default)]
    pub pad_token: Option<String>,
    /// EOS token id(s) — single or list.
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
}

impl TokenizerConfig {
    /// Load tokenizer configuration and fall back to a standalone
    /// `chat_template.jinja` when the JSON does not inline a template.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let config_path = model_dir.join("tokenizer_config.json");
        let mut config = if config_path.exists() {
            serde_json::from_reader(
                std::fs::File::open(&config_path)
                    .with_context(|| format!("opening {}", config_path.display()))?,
            )
            .with_context(|| format!("parsing {}", config_path.display()))?
        } else {
            Self::default()
        };

        if config.chat_template.is_none() {
            let template_path = model_dir.join("chat_template.jinja");
            if template_path.exists() {
                config.chat_template = Some(
                    std::fs::read_to_string(&template_path)
                        .with_context(|| format!("reading {}", template_path.display()))?,
                );
            }
        }

        Ok(config)
    }
}

/// Eagerly evaluated safetensors model loader. Owns tensor data and parsed config.
pub struct Loader {
    weights: WeightMap,
    tokenizer_config: TokenizerConfig,
    config_raw: serde_json::Value,
    model_dir: std::path::PathBuf,
    cancelled: CancelFlag,
}

#[derive(Debug, Clone, Copy)]
enum SanitizeMode {
    Text {
        keep_vision_tower: bool,
    },
    Mtp,
    Gemma4Drafter,
    DFlash2Draft,
    #[cfg(unix)]
    FlashText {
        resident_budget_bytes: u64,
        paged_experts: bool,
    },
    /// Only the vision encoder's tensors (read and evaluated on their own).
    VisionOnly,
    Embedding {
        keep_vision_tower: bool,
        keep_audio_tower: bool,
    },
}

impl SanitizeMode {
    fn weight_component(self) -> WeightComponent {
        match self {
            Self::Mtp | Self::Gemma4Drafter | Self::DFlash2Draft => WeightComponent::Draft,
            Self::Text { .. }
            | Self::FlashText { .. }
            | Self::VisionOnly
            | Self::Embedding { .. } => WeightComponent::Main,
        }
    }
}

impl WeightSource for Loader {
    fn tensor(&self, key: &str) -> Result<&Array> {
        Loader::tensor(self, key)
    }

    fn tensor_opt(&self, key: &str) -> Option<&Array> {
        Loader::tensor_opt(self, key)
    }

    fn contains(&self, key: &str) -> bool {
        Loader::contains(self, key)
    }

    fn quant_meta_for(&self, prefix: &str) -> Option<QuantMeta> {
        Loader::quant_meta_for(self, prefix)
    }
}

impl Loader {
    /// Flash text loading. PLE remains in bounded positional-I/O
    /// storage and vision/MTP are excluded before any eager evaluation.
    /// Callers must compute a FlashLoadPlan before opening this loader.
    #[cfg(unix)]
    pub fn open_flash_text(model_dir: &Path, resident_budget_bytes: u64) -> Result<Self> {
        Self::open_flash_text_with(
            model_dir,
            resident_budget_bytes,
            false,
            &LoadObserver::noop(),
        )
    }

    #[cfg(unix)]
    pub fn open_flash_text_paged(model_dir: &Path, resident_budget_bytes: u64) -> Result<Self> {
        Self::open_flash_text_with(
            model_dir,
            resident_budget_bytes,
            true,
            &LoadObserver::noop(),
        )
    }

    /// Flash text loading reporting weight progress to `observer`, and
    /// stopping with [`super::LoadCancelled`] once it is cancelled.
    /// `paged_experts` leaves the routed experts to bounded SSD paging.
    #[cfg(unix)]
    pub fn open_flash_text_with(
        model_dir: &Path,
        resident_budget_bytes: u64,
        paged_experts: bool,
        observer: &LoadObserver,
    ) -> Result<Self> {
        Self::open_impl(
            model_dir,
            SanitizeMode::FlashText {
                resident_budget_bytes,
                paged_experts,
            },
            observer,
        )
    }
    /// Open a directory containing `config.json`, `tokenizer_config.json`,
    /// and `model.safetensors` (single-file) or `model.safetensors.index.json`
    /// (sharded). Retained weights are eagerly read/evaluated on the load thread.
    ///
    /// `vision_tower.*` keys are **dropped** during sanitize — use
    /// [`Loader::open_multimodal`] when the vision encoder weights are needed.
    pub fn open(model_dir: &Path) -> Result<Self> {
        Self::open_with(model_dir, &LoadObserver::noop())
    }

    /// [`Loader::open`] reporting weight progress to `observer`, and stopping
    /// with [`LoadCancelled`](super::load_observer::LoadCancelled) once it is
    /// cancelled.
    pub fn open_with(model_dir: &Path, observer: &LoadObserver) -> Result<Self> {
        Self::open_impl(
            model_dir,
            SanitizeMode::Text {
                keep_vision_tower: false,
            },
            observer,
        )
    }

    /// Like [`Loader::open`] but retains `vision_tower.*` keys so that the
    /// VisionTower can load its weights from the same Loader instance.
    /// Used for multimodal (VL) inference paths.
    pub fn open_multimodal(model_dir: &Path) -> Result<Self> {
        Self::open_multimodal_with(model_dir, &LoadObserver::noop())
    }

    /// [`Loader::open_multimodal`] observed by `observer` (see
    /// [`Loader::open_with`]).
    pub fn open_multimodal_with(model_dir: &Path, observer: &LoadObserver) -> Result<Self> {
        Self::open_impl(
            model_dir,
            SanitizeMode::Text {
                keep_vision_tower: true,
            },
            observer,
        )
    }

    /// Open only the vision encoder's tensors of a multimodal checkpoint,
    /// with the same values [`Loader::open_multimodal`] gives them. The text
    /// model's tensors are dropped before anything is read, so a serving
    /// path that left the encoder out (see [`Loader::drop_vision_tower`]) can
    /// load it on first use without materializing the model again.
    pub fn open_vision(model_dir: &Path) -> Result<Self> {
        Self::open_impl(model_dir, SanitizeMode::VisionOnly, &LoadObserver::noop())
    }

    /// Open a standalone Qwen MTP draft-head checkpoint.
    ///
    /// These repositories are not full language models: their weights live at
    /// root paths such as `fc.weight`, `layers.0.*`, and `norm.weight`.
    pub fn open_mtp(model_dir: &Path) -> Result<Self> {
        Self::open_mtp_with(model_dir, &LoadObserver::noop())
    }

    /// [`Loader::open_mtp`] observed by `observer` as [`WeightComponent::Draft`].
    pub fn open_mtp_with(model_dir: &Path, observer: &LoadObserver) -> Result<Self> {
        Self::open_impl(model_dir, SanitizeMode::Mtp, observer)
    }

    /// Open a standalone Gemma4 assistant/drafter checkpoint.
    ///
    /// Gemma4 assistant repositories are independent models that consume the
    /// base Gemma4 model's shared K/V states. They use root tensors such as
    /// `pre_projection.*`, `post_projection.*`, `masked_embedding.*`, and a
    /// small `model.*` drafter backbone.
    pub fn open_gemma4_drafter(model_dir: &Path) -> Result<Self> {
        Self::open_gemma4_drafter_with(model_dir, &LoadObserver::noop())
    }

    /// [`Loader::open_gemma4_drafter`] observed by `observer` as
    /// [`WeightComponent::Draft`].
    pub fn open_gemma4_drafter_with(model_dir: &Path, observer: &LoadObserver) -> Result<Self> {
        Self::open_impl(model_dir, SanitizeMode::Gemma4Drafter, observer)
    }

    /// Open a standalone DFlash2 draft checkpoint.
    ///
    /// DFlash2 checkpoints are auxiliary artifacts: they intentionally omit
    /// token embeddings and an LM head and instead borrow both from the target
    /// model. Their root tensor names must therefore be preserved verbatim.
    pub fn open_dflash2(model_dir: &Path) -> Result<Self> {
        Self::open_dflash2_with(model_dir, &LoadObserver::noop())
    }

    /// [`Loader::open_dflash2`] observed by `observer` as
    /// [`WeightComponent::Draft`].
    pub fn open_dflash2_with(model_dir: &Path, observer: &LoadObserver) -> Result<Self> {
        Self::open_impl(model_dir, SanitizeMode::DFlash2Draft, observer)
    }

    /// Load only the text encoder, preserving converted norm weights.
    pub fn open_embedding(model_dir: &Path) -> Result<Self> {
        Self::open_impl(
            model_dir,
            SanitizeMode::Embedding {
                keep_vision_tower: false,
                keep_audio_tower: false,
            },
            &LoadObserver::noop(),
        )
    }

    /// Load the text and vision encoders, excluding the unused audio encoder.
    pub fn open_image_embedding(model_dir: &Path) -> Result<Self> {
        Self::open_impl(
            model_dir,
            SanitizeMode::Embedding {
                keep_vision_tower: true,
                keep_audio_tower: false,
            },
            &LoadObserver::noop(),
        )
    }

    /// Load supported text, vision and audio embedding components.
    pub fn open_multimodal_embedding(model_dir: &Path) -> Result<Self> {
        Self::open_impl(
            model_dir,
            SanitizeMode::Embedding {
                keep_vision_tower: true,
                keep_audio_tower: true,
            },
            &LoadObserver::noop(),
        )
    }

    fn open_impl(
        model_dir: &Path,
        sanitize_mode: SanitizeMode,
        observer: &LoadObserver,
    ) -> Result<Self> {
        Self::open_impl_with_chunk(
            model_dir,
            sanitize_mode,
            observer,
            weight_eval_chunk_bytes(),
        )
    }

    /// Open with an explicit eval chunk size (`0`: one eval of every tensor).
    fn open_impl_with_chunk(
        model_dir: &Path,
        sanitize_mode: SanitizeMode,
        observer: &LoadObserver,
        chunk_bytes: u64,
    ) -> Result<Self> {
        observer.check_cancelled()?;
        let config_path = model_dir.join("config.json");
        let config_raw: serde_json::Value = serde_json::from_reader(
            std::fs::File::open(&config_path)
                .with_context(|| format!("opening {}", config_path.display()))?,
        )
        .with_context(|| format!("parsing {}", config_path.display()))?;

        let uniform_qwen4 = crate::models::qwen4_moe::config::uniform_affine4(&config_raw);
        #[cfg(unix)]
        if let SanitizeMode::FlashText {
            resident_budget_bytes,
            paged_experts,
        } = sanitize_mode
        {
            match config_raw["model_type"].as_str() {
                Some("qwen4_moe") => crate::models::qwen4_moe::config::from_root(&config_raw)?,
                _ => crate::models::qwen4_exp::config::from_root(&config_raw)?,
            };
            let files = crate::core::tensor_file::ModelTensorFiles::open(model_dir)?;
            let bytes = files
                .tensors()
                .filter(|(key, _)| flash_resident_tensor(key, paged_experts, uniform_qwen4))
                .try_fold(0u64, |n, (_, info)| n.checked_add(info.bytes()))
                .context("Flash resident weight bytes overflow")?;
            anyhow::ensure!(bytes <= resident_budget_bytes,
                "Flash resident weights require {bytes} bytes, reservation is {resident_budget_bytes}");
        }

        let tokenizer_config = TokenizerConfig::from_model_dir(model_dir)?;

        let optiq_metadata = load_optiq_metadata(model_dir)?;
        let quant = parse_quant_meta_with_optiq(&config_raw, optiq_metadata.as_ref())?;
        let mut quant_overrides = match quant {
            Some(global) => {
                parse_quant_overrides_with_optiq(&config_raw, global, optiq_metadata.as_ref())?
            }
            None => HashMap::new(),
        };

        anyhow::ensure!(
            matches!(sanitize_mode, SanitizeMode::DFlash2Draft)
                || !super::fractional_q4::declared(&config_raw)?,
            "{FRACTIONAL_Q4_DRAFTS_ONLY}"
        );
        let mut tensors = load_safetensors(model_dir)?;
        if matches!(
            sanitize_mode,
            SanitizeMode::Text {
                keep_vision_tower: true
            } | SanitizeMode::VisionOnly
        ) {
            load_optiq_vision_sidecar(model_dir, &config_raw, &mut tensors)?;
        }
        if config_raw["model_type"]
            .as_str()
            .is_some_and(crate::models::gemma4::precision::is_gemma4_model_type)
        {
            if let Some(dtype) = crate::models::gemma4::precision::bf16_weight_load_dtype()? {
                tracing::info!(
                    ?dtype,
                    "Gemma 4 BF16 weights load in the faster dtype for this GPU"
                );
                for tensor in tensors.values_mut() {
                    if tensor.dtype() == mlx::Dtype::Bfloat16 {
                        *tensor = mlx::ops::cast::astype(tensor, dtype)?;
                    }
                }
            }
        }

        match sanitize_mode {
            #[cfg(unix)]
            SanitizeMode::FlashText { paged_experts, .. } => {
                if uniform_qwen4 {
                    anyhow::ensure!(
                        !tensors
                            .keys()
                            .any(|k| k.starts_with("language_model.") || k.starts_with("mtp.")),
                        "mixed Qwen4 layouts"
                    );
                    crate::models::qwen4_moe::normalize_text(&mut tensors)?;
                }
                tensors.retain(|key, _| flash_resident_tensor(key, paged_experts, uniform_qwen4));
                Self::sanitize(&mut tensors, &config_raw, false)?;
            }
            SanitizeMode::Embedding {
                keep_vision_tower,
                keep_audio_tower,
            } => {
                crate::models::embedding_gemma2::validate_config(&config_raw)?;
                tensors.retain(|key, _| {
                    key.starts_with("language_model.")
                        || (keep_vision_tower
                            && (key.starts_with("vision_tower.")
                                || key.starts_with("embed_vision.")))
                        || (keep_audio_tower
                            && (key.starts_with("audio_tower.") || key.starts_with("embed_audio.")))
                });
                tensors = tensors
                    .into_iter()
                    .map(|(key, value)| (normalize_quant_prefix(&key), value))
                    .collect();
            }
            SanitizeMode::Text { keep_vision_tower } => {
                if matches!(
                    config_raw["model_type"].as_str(),
                    Some("inkling2" | "inkling2_loop")
                ) {
                    let config = crate::models::inkling2::Inkling2Config::from_value(&config_raw)?;
                    crate::models::inkling2::oq::normalize(
                        &mut tensors,
                        &mut quant_overrides,
                        &config,
                        keep_vision_tower,
                    )?;
                }
                Self::sanitize(&mut tensors, &config_raw, keep_vision_tower)?;
            }
            SanitizeMode::Mtp if config_raw["model_type"] == "qwen4_moe" => {
                tensors.retain(|key, _| key.starts_with("mtp."));
                anyhow::ensure!(
                    !tensors.is_empty(),
                    "Qwen4 snapshot has no embedded MTP tensors"
                );
            }
            SanitizeMode::Mtp => Self::sanitize_mtp(&mut tensors, &config_raw)?,
            SanitizeMode::Gemma4Drafter => {
                Self::sanitize_gemma4_drafter(&mut tensors, &config_raw)?
            }
            SanitizeMode::DFlash2Draft => Self::sanitize_dflash2_draft(&mut tensors, &config_raw)?,
            // Text sanitizing never rewrites encoder tensors.
            SanitizeMode::VisionOnly => {
                tensors.retain(|key, _| is_vision_tensor_key(key));
                if uniform_qwen4 {
                    crate::models::qwen4_moe::normalize_vision(&mut tensors)?;
                }
            }
        }
        if matches!(
            config_raw
                .get("model_type")
                .and_then(serde_json::Value::as_str),
            Some("inkling2" | "inkling2_loop")
        ) && !matches!(sanitize_mode, SanitizeMode::VisionOnly)
        {
            let weights = WeightMap::new(tensors.clone(), quant, quant_overrides.clone());
            let experts = crate::models::inkling2::validate_experts(&weights, &config_raw)?;
            let ordinary = tensors
                .iter()
                .filter(|(key, _)| {
                    !key.strip_suffix(".scales")
                        .or_else(|| key.strip_suffix(".biases"))
                        .is_some_and(|prefix| experts.contains(prefix))
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            validate_quantized_storage_manifest(&ordinary, quant, &quant_overrides)?;
        } else {
            validate_quantized_storage_manifest(&tensors, quant, &quant_overrides)?;
        }
        observer.check_cancelled()?;

        // Eagerly evaluate all tensors on the loading thread so that no lazy
        // stream-tagged computation remains in the weight arrays.  This
        // eliminates a thread-safety hazard: if any sanitize step produced a
        // lazy result (e.g. transpose_axes, +1.0 norm-shift), its primitive is
        // tagged with the current thread's default MLX stream.  That stream's
        // CommandEncoder lives in *this* thread's thread_local map.  A later
        // inference call on a different thread (e.g. tokio blocking-pool)
        // would find no encoder for that stream index and panic with
        // "There is no Stream(gpu, N) in current thread."
        //
        // After eval() all tensors are plain data buffers — subsequent threads
        // can read them without any stream dependency.
        //
        // Chunked evaluation submits and waits on every chunk from this same
        // loading thread and stream: chunk k+1 is queued before waiting on
        // chunk k, and a cancelled or failed load drains the queued chunk
        // before returning.
        observer.begin_weights(
            sanitize_mode.weight_component(),
            tensor_storage_bytes(&tensors) as u64,
        );
        eval_weights_in_chunks(&tensors, observer, chunk_bytes)?;

        Ok(Self {
            weights: WeightMap::new(tensors, quant, quant_overrides),
            tokenizer_config,
            config_raw,
            model_dir: model_dir.to_path_buf(),
            cancelled: observer.cancel_flag(),
        })
    }

    /// Whether the load these weights were read for has been cancelled since.
    pub(crate) fn cancelled(&self) -> &CancelFlag {
        &self.cancelled
    }

    /// Returns tensor by full key, or error if absent. A model being built
    /// asks for every weight it keeps, so a cancelled load stops here.
    pub fn tensor(&self, key: &str) -> Result<&Array> {
        self.cancelled.check()?;
        self.weights
            .tensor_opt(key)
            .ok_or_else(|| anyhow!("Loader: missing tensor key `{key}`"))
    }

    /// Drop the vision-encoder tensors of a multimodal loader before any
    /// model is built from it, so the encoder is not resident until a model
    /// loads it on first use ([`Loader::open_vision`]).
    pub fn drop_vision_tower(&mut self) {
        self.weights.retain(|key, _| !is_vision_tensor_key(key));
    }

    /// Drop loader-owned references to projections replaced by a
    /// model-private fused tensor. The constructed model must already own the
    /// fused result before this is called.
    pub(crate) fn release_projection_prefixes(&mut self, prefixes: &[String]) {
        self.weights.retain(|key, _| {
            !prefixes.iter().any(|prefix| {
                key == prefix
                    || key
                        .strip_prefix(prefix)
                        .is_some_and(|suffix| suffix.starts_with('.'))
            })
        });
    }

    /// Returns tensor by full key, or None if absent.
    pub fn tensor_opt(&self, key: &str) -> Option<&Array> {
        self.weights.tensor_opt(key)
    }

    /// True iff the key is present.
    pub fn contains(&self, key: &str) -> bool {
        self.weights.contains(key)
    }

    /// Iterator over all loaded tensor keys.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.weights.tensors().keys().map(|s| s.as_str())
    }

    /// The sanitized, eagerly loaded tensors.
    pub fn loaded_tensors(&self) -> impl Iterator<Item = &Array> {
        self.weights.tensors().values()
    }

    /// Total storage bytes of the sanitized, eagerly loaded tensors.
    pub fn loaded_tensor_bytes(&self) -> usize {
        tensor_storage_bytes(self.weights.tensors())
    }

    /// Storage bytes grouped by the runtime component that consumes them.
    /// This is metadata-only accounting and never evaluates or touches tensor
    /// contents; `open_impl` has already eagerly evaluated retained tensors.
    pub fn loaded_tensor_component_bytes(&self) -> LoadedTensorComponentBytes {
        tensor_component_storage_bytes(self.weights.tensors())
    }

    /// Quantization metadata, or None if model is not quantized.
    pub fn quant_meta(&self) -> Option<QuantMeta> {
        self.weights.quant_meta()
    }

    /// Quantization metadata for a tensor prefix. Per-prefix overrides in
    /// `config.json` take precedence over the global quantization metadata.
    pub fn quant_meta_for(&self, prefix: &str) -> Option<QuantMeta> {
        self.weights.quant_meta_for(prefix)
    }

    /// Parse model-specific config struct via serde.
    pub fn config<T: serde::de::DeserializeOwned>(&self) -> Result<T> {
        Ok(serde_json::from_value(self.config_raw.clone())?)
    }

    /// Raw `serde_json::Value` of the parsed `config.json`. Used by model-
    /// specific code that needs to navigate nested keys (e.g. `text_config`)
    /// without a wrapping struct.
    pub fn config_raw_value(&self) -> &serde_json::Value {
        &self.config_raw
    }

    /// HF checkpoint sanitize aligned with model-specific text-only loading.
    ///
    /// Mutates `weights` in place:
    /// 0. Drop non-text tower keys when the caller requests text-only loading.
    ///    Strip `language_model.` prefix from all remaining keys so that downstream
    ///    code can use plain `model.*` paths (e.g. `model.embed_tokens.weight`).
    ///    Also drops `vit_merger.*` and `merger.*` (MiniCPM-V-4.6 resampler weights,
    ///    not needed for text-only inference).
    /// 1. Strips `mtp.*` keys (the dedicated MTP head — see P8c).
    /// 2. If `text_config.tie_word_embeddings`, drops `lm_head.{weight,scales,biases}`.
    /// 3. `transpose_axes [0, 2, 1]` on `conv1d.weight` tensors whose last dim != 1
    ///    (HF stores them as `[out, in, k]`; MLX Conv1d wants `[out, k, in]`).
    /// 4. Adds `1.0` to all 1-D RmsNorm weights at known suffixes when either
    ///    `mtp.*` was present OR an unsanitized conv1d was detected — the HF
    ///    "offset gamma" convention.
    fn sanitize(
        weights: &mut HashMap<String, Array>,
        config_raw: &serde_json::Value,
        keep_vision_tower: bool,
    ) -> Result<()> {
        if matches!(
            config_raw
                .get("model_type")
                .and_then(serde_json::Value::as_str),
            Some("inkling2" | "inkling2_loop")
        ) {
            crate::models::inkling2::Inkling2Config::from_value(config_raw)?;
            weights.retain(|key, _| keep_vision_tower || !key.starts_with("model.vision_tower."));
            return Ok(());
        }
        let is_qwen35 = is_qwen35_offset_gamma_model(config_raw);

        // 0. Drop non-text tower/embedder keys unless caller explicitly
        //    requests the vision path. Audio is not supported by any ironmlx
        //    path yet, so it is always discarded before conv/norm detection.
        if keep_vision_tower {
            weights.retain(|k, _| !k.starts_with("audio_tower.") && !k.starts_with("embed_audio."));
        } else {
            weights.retain(|k, _| {
                !k.starts_with("vision_tower.")
                    && !k.starts_with("vision_embedder.")
                    && !k.starts_with("audio_tower.")
                    && !k.starts_with("embed_vision.")
                    && !k.starts_with("embed_audio.")
                    && !k.starts_with("model.encoder.vision_tower.")
                    && !k.starts_with("model.encoder.embed_vision.")
                    && !k.starts_with("vit_merger.")
                    && !k.starts_with("merger.")
                    && !k.starts_with("vision_adapter.")
                    && !k.starts_with("vision_projection.")
            });
        }

        // Strip language_model. prefix when present so downstream code can use
        // plain model.* paths.  This matches the multimodal Qwen3.5 checkpoint
        // layout where text-model weights sit under language_model.*.
        if weights.keys().any(|k| k.starts_with("language_model.")) {
            let old: HashMap<String, Array> = std::mem::take(weights);
            for (k, v) in old {
                let new_key = k
                    .strip_prefix("language_model.")
                    .map_or(k.clone(), str::to_owned);
                weights.insert(new_key, v);
            }
        }

        // Detection BEFORE mutation (after prefix strip so keys are in model.* form).
        let has_mtp = weights.keys().any(|k| k.contains("mtp."));
        let has_unsanitized_conv1d = weights.iter().any(|(k, v)| {
            k.ends_with("conv1d.weight") && v.shape().as_slice().last().copied().unwrap_or(1) != 1
        });
        let should_shift_norm = is_qwen35 && (has_mtp || has_unsanitized_conv1d);

        // 1. Strip mtp.*
        weights.retain(|k, _| !k.contains("mtp."));

        // 2. Strip lm_head if tied.
        let tie = config_raw
            .get("text_config")
            .and_then(|tc| tc.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .or_else(|| {
                config_raw
                    .get("tie_word_embeddings")
                    .and_then(|v| v.as_bool())
            })
            .unwrap_or(false);
        if tie {
            weights.remove("lm_head.weight");
            weights.remove("lm_head.scales");
            weights.remove("lm_head.biases");
        }

        // 3. conv1d.weight transpose_axes [0, 2, 1] if old form.
        let conv1d_keys: Vec<String> = weights
            .iter()
            .filter(|(k, v)| {
                k.ends_with("conv1d.weight")
                    && v.shape().as_slice().len() == 3
                    && v.shape().as_slice().last().copied() != Some(1)
            })
            .map(|(k, _)| k.clone())
            .collect();
        for k in conv1d_keys {
            let v = weights.get(&k).expect("key just collected").clone();
            // HF [out, in, k] → MLX [out, k, in] : axes permutation [0, 2, 1].
            let moved = mlx::ops::shape::transpose_axes(&v, &[0_i32, 2, 1][..])?;
            weights.insert(k, moved);
        }

        // 4. RMSNorm +1.0 shift if triggered.
        if should_shift_norm {
            shift_offset_gamma_norms(weights, &["model.norm.weight"])?;
        }
        Ok(())
    }

    /// Sanitize a standalone Qwen MTP draft-head checkpoint.
    ///
    /// New mlx-community MTP repos store the MTP head at root paths, not under
    /// `mtp.*`; these root keys must be retained. Qwen's offset-gamma RmsNorm
    /// convention still applies to every MTP norm tensor.
    fn sanitize_mtp(
        weights: &mut HashMap<String, Array>,
        config_raw: &serde_json::Value,
    ) -> Result<()> {
        let model_type = config_raw
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("MTP config.json missing model_type"))?;
        if model_type != "qwen3_5_mtp" {
            return Err(anyhow!(
                "Loader::open_mtp expected model_type=qwen3_5_mtp, got {model_type}"
            ));
        }

        weights.retain(|k, _| {
            !k.starts_with("vision_tower.")
                && !k.starts_with("audio_tower.")
                && !k.starts_with("embed_vision.")
                && !k.starts_with("embed_audio.")
                && !k.starts_with("vit_merger.")
                && !k.starts_with("merger.")
        });

        shift_offset_gamma_norms(
            weights,
            &[
                "pre_fc_norm_hidden.weight",
                "pre_fc_norm_embedding.weight",
                "norm.weight",
            ],
        )
    }

    /// Validate a DFlash2 auxiliary checkpoint without rewriting its tensor
    /// namespace. The model implementation owns the complete tensor-shape
    /// contract; the loader only prevents this mode from being used for a
    /// plain Qwen3 base model or a legacy DFlash draft.
    fn sanitize_dflash2_draft(
        weights: &mut HashMap<String, Array>,
        config_raw: &serde_json::Value,
    ) -> Result<()> {
        if !is_dflash2_draft_metadata(config_raw) {
            return Err(anyhow!(
                "Loader::open_dflash2 expected architectures to contain DFlash2DraftModel"
            ));
        }
        validate_dflash2_draft_metadata(config_raw)
            .context("Loader::open_dflash2 metadata validation")?;
        if super::fractional_q4::declared(config_raw)? {
            super::fractional_q4::into_affine(weights)?;
        }
        Ok(())
    }

    /// Sanitize a standalone Gemma4 assistant/drafter checkpoint.
    fn sanitize_gemma4_drafter(
        weights: &mut HashMap<String, Array>,
        config_raw: &serde_json::Value,
    ) -> Result<()> {
        let model_type = config_raw
            .get("model_type")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Gemma4 drafter config.json missing model_type"))?;
        if !matches!(model_type, "gemma4_assistant" | "gemma4_unified_assistant") {
            return Err(anyhow!(
                "Loader::open_gemma4_drafter expected model_type=gemma4_assistant or gemma4_unified_assistant, got {model_type}"
            ));
        }

        weights.retain(|k, _| {
            !k.starts_with("vision_tower.")
                && !k.starts_with("vision_embedder.")
                && !k.starts_with("audio_tower.")
                && !k.starts_with("embed_vision.")
                && !k.starts_with("embed_audio.")
                && !k.starts_with("vit_merger.")
                && !k.starts_with("merger.")
        });

        let tie = config_raw
            .get("text_config")
            .and_then(|tc| tc.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .or_else(|| {
                config_raw
                    .get("tie_word_embeddings")
                    .and_then(|v| v.as_bool())
            })
            .unwrap_or(false);
        if tie {
            weights.remove("lm_head.weight");
            weights.remove("lm_head.scales");
            weights.remove("lm_head.biases");
        }

        if let Some(ordering) = weights.remove("masked_embedding.token_ordering") {
            let ordering = mlx::ops::cast::astype(&ordering, Dtype::Int32)?;
            weights.insert("masked_embedding.token_ordering".to_owned(), ordering);
        }
        Ok(())
    }

    /// Tokenizer config (chat template, eos token, etc.).
    pub fn tokenizer_config(&self) -> &TokenizerConfig {
        &self.tokenizer_config
    }

    /// Path to the model directory.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }
}

fn tensor_bytes(tensor: &Array) -> usize {
    tensor.size().saturating_mul(tensor.dtype().byte_size())
}

#[cfg(unix)]
fn flash_resident_tensor(key: &str, paged_experts: bool, uniform_qwen4: bool) -> bool {
    let text = if uniform_qwen4 {
        (key.starts_with("model.") && !key.starts_with("model.vision_tower."))
            || key.starts_with("lm_head.")
    } else {
        key.starts_with("language_model.")
    };
    text && !key.contains(".ngram_embedding.")
        && !key.contains("mtp.")
        && (!paged_experts || !key.contains(".mlp.switch_mlp."))
}

fn tensor_storage_bytes(tensors: &HashMap<String, Array>) -> usize {
    tensors.values().fold(0usize, |total, tensor| {
        total.saturating_add(tensor_bytes(tensor))
    })
}

/// Evaluate `tensors` in key order, at least `chunk_bytes` per chunk (`0`: one
/// chunk). Each finished chunk is reported to `observer`, after which the load
/// stops with `LoadCancelled` if it was cancelled.
///
/// Pipelined: chunk k+1 is queued with `async_eval` before waiting on chunk k,
/// so MLX always has a chunk queued (waiting on each chunk alone measured 2-7%
/// slower than one eval of every tensor). On cancellation or any error the
/// queued chunk is drained before returning, so no MLX work started here
/// outlives the call.
fn eval_weights_in_chunks(
    tensors: &HashMap<String, Array>,
    observer: &LoadObserver,
    chunk_bytes: u64,
) -> Result<()> {
    let mut in_flight = None;
    let result = submit_weight_chunks(tensors, observer, chunk_bytes, &mut in_flight);
    if result.is_err() {
        if let Some(queued) = in_flight {
            // The returned error stays the cancellation or original failure.
            let _ = mlx::transforms::eval(&queued.tensors);
        }
        settle_failed_reads();
    }
    result
}

/// Wait for what a failed load still has queued and drop its errors. MLX
/// keeps a failed read's error on this thread's CPU stream, and on its GPU
/// stream where a sanitize step waited for the read, until something on the
/// stream throws it. Loading threads are reused: left there, the error fails
/// a later request of another model that happens to run on this one.
fn settle_failed_reads() {
    let streams = [mlx::Device::cpu(), mlx::Device::gpu(0)].map(mlx::default_stream);
    // Waiting on a stream throws and drops its error. The GPU can hand one
    // on, so stop once both are clean in the same pass.
    for _ in 0..64 {
        let clean = streams.map(|stream| mlx::transforms::synchronize_stream(stream).is_ok());
        if clean == [true, true] {
            return;
        }
    }
    tracing::warn!("reads of a failed load did not settle");
}

fn submit_weight_chunks<'a>(
    tensors: &'a HashMap<String, Array>,
    observer: &LoadObserver,
    chunk_bytes: u64,
    in_flight: &mut Option<WeightChunk<'a>>,
) -> Result<()> {
    let mut keys: Vec<&String> = tensors.keys().collect();
    keys.sort_unstable();
    let mut chunk = WeightChunk::default();
    for key in keys {
        let tensor = &tensors[key];
        chunk.tensors.push(tensor);
        chunk.bytes = chunk.bytes.saturating_add(tensor_bytes(tensor) as u64);
        if chunk_bytes != 0 && chunk.bytes >= chunk_bytes {
            submit_weight_chunk(std::mem::take(&mut chunk), in_flight, observer)?;
        }
    }
    if !chunk.tensors.is_empty() {
        submit_weight_chunk(chunk, in_flight, observer)?;
    }
    match in_flight.take() {
        Some(last) => finish_weight_chunk(last, observer),
        None => Ok(()),
    }
}

#[derive(Default)]
struct WeightChunk<'a> {
    tensors: Vec<&'a Array>,
    bytes: u64,
}

/// Queue `chunk` on this thread's stream, then wait for the chunk queued
/// before it. `in_flight` always holds the chunk still queued in MLX.
fn submit_weight_chunk<'a>(
    chunk: WeightChunk<'a>,
    in_flight: &mut Option<WeightChunk<'a>>,
    observer: &LoadObserver,
) -> Result<()> {
    mlx::transforms::async_eval(&chunk.tensors).context("Loader::open: eager eval of weights")?;
    match in_flight.replace(chunk) {
        Some(previous) => finish_weight_chunk(previous, observer),
        None => Ok(()),
    }
}

fn finish_weight_chunk(chunk: WeightChunk<'_>, observer: &LoadObserver) -> Result<()> {
    mlx::transforms::eval(&chunk.tensors).context("Loader::open: eager eval of weights")?;
    observer.add_weight_bytes(chunk.bytes);
    observer.check_cancelled()
}

fn tensor_component_storage_bytes(tensors: &HashMap<String, Array>) -> LoadedTensorComponentBytes {
    tensors.iter().fold(
        LoadedTensorComponentBytes::default(),
        |mut bytes, (key, tensor)| {
            let storage = tensor.size().saturating_mul(tensor.dtype().byte_size());
            if is_vision_tensor_key(key) {
                bytes.vision = bytes.vision.saturating_add(storage);
            } else {
                bytes.text = bytes.text.saturating_add(storage);
            }
            bytes
        },
    )
}

fn is_vision_tensor_key(key: &str) -> bool {
    const VISION_PREFIXES: &[&str] = &[
        "vision_tower.",
        "model.vision_tower.",
        "vision_embedder.",
        "embed_vision.",
        "model.encoder.vision_tower.",
        "model.encoder.embed_vision.",
        "vit_merger.",
        "merger.",
        "vision_adapter.",
        "vision_projection.",
    ];
    VISION_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

fn validate_quantized_storage_manifest(
    tensors: &HashMap<String, Array>,
    quant: Option<QuantMeta>,
    quant_overrides: &HashMap<String, QuantMeta>,
) -> Result<()> {
    let mut scale_prefixes: Vec<String> = tensors
        .keys()
        .filter_map(|key| key.strip_suffix(".scales").map(str::to_owned))
        .collect();
    scale_prefixes.sort();

    for prefix in scale_prefixes {
        let weight_key = format!("{prefix}.weight");
        let scales_key = format!("{prefix}.scales");
        let biases_key = format!("{prefix}.biases");
        let weight = tensors.get(&weight_key).ok_or_else(|| {
            anyhow!("{prefix}: quantized storage has `{scales_key}` but missing `{weight_key}`")
        })?;
        let scales = tensors
            .get(&scales_key)
            .expect("scale key was collected from tensors");
        let biases = tensors.get(&biases_key);
        let qmeta = quant_overrides
            .get(&prefix)
            .copied()
            .or(quant)
            .ok_or_else(|| {
                anyhow!(
                    "{prefix}: quantized storage exists but Loader has no quantization metadata"
                )
            })?;
        qmeta.validate_storage(&prefix, weight, scales, biases)?;
    }

    let mut bias_prefixes: Vec<String> = tensors
        .keys()
        .filter_map(|key| key.strip_suffix(".biases").map(str::to_owned))
        .collect();
    bias_prefixes.sort();
    for prefix in bias_prefixes {
        let scales_key = format!("{prefix}.scales");
        if !tensors.contains_key(&scales_key) {
            return Err(anyhow!(
                "{prefix}: quantized storage has `{prefix}.biases` but missing `{scales_key}`"
            ));
        }
    }

    Ok(())
}

fn quant_config_value(config_raw: &serde_json::Value) -> Option<&serde_json::Value> {
    config_raw
        .get("quantization")
        .or_else(|| config_raw.get("quantization_config"))
}

#[cfg(test)]
fn parse_quant_meta(config_raw: &serde_json::Value) -> Result<Option<QuantMeta>> {
    parse_quant_meta_with_optiq(config_raw, None)
}

fn parse_quant_meta_with_optiq(
    config_raw: &serde_json::Value,
    optiq_metadata: Option<&serde_json::Value>,
) -> Result<Option<QuantMeta>> {
    if let Some(metadata) = optiq_metadata {
        validate_optiq_metadata(metadata)?;
    }
    if super::fractional_q4::declared(config_raw)? {
        return Ok(Some(super::fractional_q4::affine_meta()));
    }
    let Some(q) = quant_config_value(config_raw) else {
        if optiq_metadata.is_some() {
            return Err(anyhow!(
                "optiq_metadata.json present but config.json has no quantization metadata"
            ));
        }
        return Ok(None);
    };
    let force_mode = optiq_metadata.map(|_| QuantMode::OptiQ);
    Ok(Some(parse_quant_meta_value_with_mode(
        q,
        None,
        force_mode,
        "quantization",
    )?))
}

#[cfg(test)]
fn parse_quant_overrides(
    config_raw: &serde_json::Value,
    global: QuantMeta,
) -> Result<HashMap<String, QuantMeta>> {
    parse_quant_overrides_with_optiq(config_raw, global, None)
}

fn parse_quant_overrides_with_optiq(
    config_raw: &serde_json::Value,
    global: QuantMeta,
    optiq_metadata: Option<&serde_json::Value>,
) -> Result<HashMap<String, QuantMeta>> {
    if super::fractional_q4::declared(config_raw)? {
        return Ok(HashMap::new());
    }
    let Some(q) = quant_config_value(config_raw) else {
        return Ok(HashMap::new());
    };
    let q_obj = q
        .as_object()
        .ok_or_else(|| anyhow!("quantization must be a JSON object"))?;
    let mut overrides = HashMap::new();

    for (key, value) in q_obj {
        if value.as_object().is_none()
            || (value.get("bits").is_none() && value.get("group_size").is_none())
        {
            continue;
        }
        // Inkling validates its mixed routed-expert storage from tensor shapes,
        // including the FP32 per-expert scale, outside the generic quantizer.
        if matches!(
            config_raw["model_type"].as_str(),
            Some("inkling2" | "inkling2_loop")
        ) && key
            .strip_prefix("model.layers.")
            .and_then(|path| path.split_once('.'))
            .is_some_and(|(layer, name)| {
                layer.parse::<usize>().is_ok()
                    && matches!(name, "mlp.experts.w13" | "mlp.experts.w2")
            })
            && value.get("mode").and_then(serde_json::Value::as_str) == Some("nvfp4")
        {
            if value["bits"].as_u64() != Some(4) || value["group_size"].as_u64() != Some(16) {
                return Err(anyhow!("invalid NVFP4 expert metadata for {key}"));
            }
            continue;
        }
        let prefix = normalize_quant_prefix(key);
        let force_mode = (global.mode == QuantMode::OptiQ).then_some(QuantMode::OptiQ);
        let default_mode = override_default_mode(global.mode, value);
        let meta = parse_quant_meta_value_with_mode(
            value,
            Some(default_mode),
            force_mode,
            &format!("quantization.{key}"),
        )?;
        overrides.insert(prefix, meta);
    }

    if let Some(metadata) = optiq_metadata {
        let per_layer = optiq_per_layer(metadata)?;
        for (key, value) in per_layer {
            let prefix = normalize_quant_prefix(key);
            let meta = parse_quant_meta_value_with_mode(
                value,
                Some(global.mode),
                Some(QuantMode::OptiQ),
                &format!("optiq_metadata.per_layer.{key}"),
            )?;
            if let Some(existing) = overrides.get(&prefix) {
                if *existing != meta {
                    return Err(anyhow!(
                        "quantization.{prefix} conflicts with optiq_metadata.per_layer.{key}: config={existing:?}, optiq_metadata={meta:?}"
                    ));
                }
            } else {
                overrides.insert(prefix, meta);
            }
        }
    }

    Ok(overrides)
}

fn override_default_mode(global_mode: QuantMode, value: &serde_json::Value) -> QuantMode {
    let bits = value.get("bits").and_then(serde_json::Value::as_i64);
    let group_size = value.get("group_size").and_then(serde_json::Value::as_i64);
    match global_mode {
        QuantMode::Mxfp4 if bits != Some(4) || group_size != Some(32) => QuantMode::Affine,
        QuantMode::Mxfp8 if bits != Some(8) || group_size != Some(32) => QuantMode::Affine,
        mode => mode,
    }
}

fn parse_quant_meta_value_with_mode(
    q: &serde_json::Value,
    default_mode: Option<QuantMode>,
    force_mode: Option<QuantMode>,
    context_name: &str,
) -> Result<QuantMeta> {
    let group_size_i64 = q
        .get("group_size")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("{context_name}.group_size missing or non-int"))?;
    let group_size = i32::try_from(group_size_i64)
        .with_context(|| format!("{context_name}.group_size out of i32 range"))?;
    let bits_i64 = q
        .get("bits")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("{context_name}.bits missing or non-int"))?;
    let bits =
        i32::try_from(bits_i64).with_context(|| format!("{context_name}.bits out of i32 range"))?;
    let mode = match force_mode {
        Some(QuantMode::OptiQ) => match q.get("mode").and_then(|m| m.as_str()) {
            Some("affine") | Some("optiq") | None => QuantMode::OptiQ,
            Some(other) => {
                return Err(anyhow!(
                    "unsupported {context_name}.mode `{other}` for OptiQ affine-compatible storage"
                ));
            }
        },
        Some(mode) => mode,
        None => match q.get("mode").and_then(|m| m.as_str()) {
            Some("affine") => QuantMode::Affine,
            Some("optiq") => QuantMode::OptiQ,
            Some("mxfp4") => QuantMode::Mxfp4,
            Some("mxfp8") => QuantMode::Mxfp8,
            Some(other) => return Err(anyhow!("unsupported {context_name}.mode `{other}`")),
            None => default_mode.unwrap_or(QuantMode::Affine),
        },
    };
    validate_quant_meta_contract(mode, bits, group_size, context_name)?;
    Ok(QuantMeta {
        group_size,
        bits,
        mode,
    })
}

fn validate_quant_meta_contract(
    mode: QuantMode,
    bits: i32,
    group_size: i32,
    context_name: &str,
) -> Result<()> {
    match mode {
        QuantMode::Affine if !matches!(group_size, 32 | 64 | 128) => Err(anyhow!(
            "unsupported {context_name}.group_size `{group_size}` for affine quantization; supported values are 32, 64, and 128"
        )),
        QuantMode::Affine if matches!(bits, 2 | 4 | 5 | 6 | 8) => Ok(()),
        QuantMode::Affine => Err(anyhow!(
            "unsupported {context_name}.bits `{bits}` for affine quantization; supported bits are 2, 4, 5, 6, and 8"
        )),
        QuantMode::OptiQ if group_size != 64 => Err(anyhow!(
            "unsupported {context_name}.group_size `{group_size}` for OptiQ quantization; supported group_size is 64"
        )),
        QuantMode::OptiQ if matches!(bits, 2 | 4 | 8) => Ok(()),
        QuantMode::OptiQ => Err(anyhow!(
            "unsupported {context_name}.bits `{bits}` for OptiQ quantization; supported bits are 2, 4, and 8"
        )),
        QuantMode::Mxfp4 if bits == 4 && group_size == 32 => Ok(()),
        QuantMode::Mxfp4 => Err(anyhow!(
            "{context_name}.mode `mxfp4` requires bits=4 and group_size=32, got bits={bits} and group_size={group_size}"
        )),
        QuantMode::Mxfp8 if bits == 8 && group_size == 32 => Ok(()),
        QuantMode::Mxfp8 => Err(anyhow!(
            "{context_name}.mode `mxfp8` requires bits=8 and group_size=32, got bits={bits} and group_size={group_size}"
        )),
    }
}

fn load_optiq_metadata(model_dir: &Path) -> Result<Option<serde_json::Value>> {
    let path = model_dir.join("optiq_metadata.json");
    if !path.exists() {
        return Ok(None);
    }
    let metadata: serde_json::Value = serde_json::from_reader(
        std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    validate_optiq_metadata(&metadata)?;
    Ok(Some(metadata))
}

fn validate_optiq_metadata(metadata: &serde_json::Value) -> Result<()> {
    let method = metadata
        .get("method")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("optiq_metadata.method missing or non-string"))?;
    if method != "optiq_mixed_precision" {
        return Err(anyhow!("unsupported optiq_metadata.method `{method}`"));
    }
    let per_layer = optiq_per_layer(metadata)?;
    if per_layer.is_empty() {
        return Err(anyhow!("optiq_metadata.per_layer must not be empty"));
    }
    for (key, value) in per_layer {
        if key.trim().is_empty() {
            return Err(anyhow!(
                "optiq_metadata.per_layer contains an empty tensor prefix"
            ));
        }
        parse_quant_meta_value_with_mode(
            value,
            None,
            Some(QuantMode::OptiQ),
            &format!("optiq_metadata.per_layer.{key}"),
        )?;
    }
    validate_optiq_metadata_optional_number(metadata, "target_bpw")?;
    validate_optiq_metadata_optional_number(metadata, "achieved_bpw")?;
    validate_optiq_metadata_optional_number(metadata, "threshold")?;
    validate_optiq_metadata_optional_string(metadata, "base_model")?;
    validate_optiq_metadata_optional_string(metadata, "reference")?;
    validate_optiq_metadata_bit_counts(metadata, per_layer.len())?;
    Ok(())
}

fn validate_optiq_metadata_optional_number(metadata: &serde_json::Value, key: &str) -> Result<()> {
    if let Some(value) = metadata.get(key) {
        if !value.is_number() {
            return Err(anyhow!("optiq_metadata.{key} must be numeric when present"));
        }
    }
    Ok(())
}

fn validate_optiq_metadata_optional_string(metadata: &serde_json::Value, key: &str) -> Result<()> {
    if let Some(value) = metadata.get(key) {
        if !value.is_string() {
            return Err(anyhow!(
                "optiq_metadata.{key} must be a string when present"
            ));
        }
    }
    Ok(())
}

fn validate_optiq_metadata_count(metadata: &serde_json::Value, key: &str) -> Result<Option<usize>> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    let count = value
        .as_u64()
        .ok_or_else(|| anyhow!("optiq_metadata.{key} must be a non-negative integer count"))?;
    usize::try_from(count)
        .with_context(|| format!("optiq_metadata.{key} out of usize range"))
        .map(Some)
}

fn validate_optiq_metadata_bit_counts(
    metadata: &serde_json::Value,
    per_layer_count: usize,
) -> Result<()> {
    let low = validate_optiq_metadata_count(metadata, "n_low_bits")?;
    let high = validate_optiq_metadata_count(metadata, "n_high_bits")?;
    if let (Some(low), Some(high)) = (low, high) {
        let total = low
            .checked_add(high)
            .ok_or_else(|| anyhow!("optiq_metadata n_low_bits+n_high_bits overflows"))?;
        if total != per_layer_count {
            return Err(anyhow!(
                "optiq_metadata n_low_bits+n_high_bits must equal per_layer count {per_layer_count}, got {total}"
            ));
        }
    }
    Ok(())
}

fn optiq_per_layer(
    metadata: &serde_json::Value,
) -> Result<&serde_json::Map<String, serde_json::Value>> {
    metadata
        .get("per_layer")
        .and_then(|v| v.as_object())
        .ok_or_else(|| anyhow!("optiq_metadata.per_layer missing or non-object"))
}

fn load_optiq_vision_sidecar(
    model_dir: &Path,
    config_raw: &serde_json::Value,
    tensors: &mut HashMap<String, Array>,
) -> Result<()> {
    let Some(sidecar) = config_raw
        .get("optiq_vision")
        .and_then(|v| v.get("sidecar"))
        .and_then(|v| v.as_str())
    else {
        return Ok(());
    };
    let sidecar_path = model_dir.join(sidecar);
    let (sidecar_tensors, _meta) = mlx::io::load_safetensors(
        sidecar_path
            .to_str()
            .ok_or_else(|| anyhow!("non-utf8 path: {}", sidecar_path.display()))?,
    )
    .map_err(|e| anyhow!("load_safetensors {}: {e}", sidecar_path.display()))?;
    for (key, tensor) in sidecar_tensors {
        if tensors.insert(key.clone(), tensor).is_some() {
            return Err(anyhow!(
                "optiq vision sidecar `{sidecar}` duplicates tensor key `{key}`"
            ));
        }
    }
    Ok(())
}

/// Module path a quantization override applies to: the loader matches
/// overrides against weight prefixes after stripping one leading
/// `language_model.` (multimodal checkpoints store the text tower there).
pub(crate) fn normalize_quant_prefix(key: &str) -> String {
    key.strip_prefix("language_model.")
        .unwrap_or(key)
        .to_owned()
}

fn shift_offset_gamma_norms(weights: &mut HashMap<String, Array>, exact: &[&str]) -> Result<()> {
    const NORM_SUFFIXES: &[&str] = &[
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
    ];
    let keys_to_shift: Vec<String> = weights
        .iter()
        .filter(|(k, v)| {
            v.shape().as_slice().len() == 1
                && (NORM_SUFFIXES.iter().any(|s| k.ends_with(s)) || exact.iter().any(|s| k == s))
        })
        .map(|(k, _)| k.clone())
        .collect();
    for k in keys_to_shift {
        let v = weights.get(&k).expect("key just collected").clone();
        let shifted = &v + 1.0_f32;
        weights.insert(k, shifted);
    }
    Ok(())
}

fn is_qwen35_offset_gamma_model(config_raw: &serde_json::Value) -> bool {
    let top = config_raw.get("model_type").and_then(|v| v.as_str());
    let text = config_raw
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|v| v.as_str());
    top.is_some_and(|m| m == "qwen3_5" || m == "qwen3_5_moe")
        || text.is_some_and(|m| m == "qwen3_5_text" || m == "qwen3_5_moe_text")
}

fn load_safetensors(model_dir: &Path) -> Result<HashMap<String, Array>> {
    let single = model_dir.join("model.safetensors");
    let sharded = model_dir.join("model.safetensors.index.json");

    if single.exists() {
        let (tensors, _meta) = mlx::io::load_safetensors(
            single
                .to_str()
                .ok_or_else(|| anyhow!("non-utf8 path: {}", single.display()))?,
        )
        .map_err(|e| anyhow!("load_safetensors {}: {e}", single.display()))?;
        return Ok(tensors);
    }

    if sharded.exists() {
        let idx_text = std::fs::read_to_string(&sharded)?;
        let idx: serde_json::Value = serde_json::from_str(&idx_text)?;
        let weight_map = idx
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| anyhow!("safetensors index missing weight_map"))?;

        let mut shards: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for v in weight_map.values() {
            if let Some(s) = v.as_str() {
                shards.insert(s.to_owned());
            }
        }

        let mut all = HashMap::new();
        for shard_name in shards {
            let shard_path = model_dir.join(&shard_name);
            let (tensors, _meta) = mlx::io::load_safetensors(
                shard_path
                    .to_str()
                    .ok_or_else(|| anyhow!("non-utf8 path: {}", shard_path.display()))?,
            )
            .map_err(|e| anyhow!("load_safetensors {}: {e}", shard_path.display()))?;
            all.extend(tensors);
        }
        return Ok(all);
    }

    Err(anyhow!(
        "no model.safetensors or model.safetensors.index.json in {}",
        model_dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx::Array;
    use serde_json::json;
    use serial_test::serial;
    use std::collections::HashMap;

    #[test]
    fn metadata_preflight_accepts_laya_decision_checkpoint() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-laya-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("encoder")).expect("create encoder directory");
        std::fs::write(dir.join("mlx_config.json"), r#"{"format":"laya-mlx","format_version":1,"repository":"aac6fef/laya-multilingual-mlx","dtype":"float16"}"#).expect("write MLX config");
        std::fs::write(
            dir.join("encoder/config.json"),
            r#"{"model_type":"modernbert"}"#,
        )
        .expect("write encoder config");
        std::fs::write(
            dir.join("rl_agent_config.json"),
            r#"{"max_len":1024,"head_max_len":256}"#,
        )
        .expect("write agent config");
        let result = preflight_model_metadata(&dir).expect("preflight Laya metadata");
        assert_eq!(result.model_type, "laya_multilingual_mlx");
        assert_eq!(result.artifact_role, "decision");
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_accepts_supported_architecture_and_quantization() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"llama","quantization":{"mode":"affine","bits":4,"group_size":64}}"#,
        )
        .expect("write config");

        let result = preflight_model_metadata(&dir).expect("preflight supported metadata");

        assert_eq!(result.model_type, "llama");
        assert_eq!(result.artifact_role, "base");
        let quantization = result.quantization.expect("quantization");
        assert_eq!(quantization.mode, "affine");
        assert_eq!(quantization.bits, 4);
        assert_eq!(quantization.group_size, 64);
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_accepts_qwen38_affine8_contract() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "quantization": {"mode": "affine", "bits": 8, "group_size": 64},
                "quantization_config": {"mode": "affine", "bits": 8, "group_size": 64},
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "dtype": "bfloat16",
                    "num_hidden_layers": 64,
                    "hidden_size": 5120,
                    "vocab_size": 248320
                },
                "vision_config": {
                    "model_type": "qwen3_5",
                    "depth": 27,
                    "out_hidden_size": 5120
                }
            }))
            .expect("encode config"),
        )
        .expect("write config");

        let result = preflight_model_metadata(&dir).expect("preflight Qwen3.8 affine8 metadata");

        assert_eq!(result.model_type, "qwen3_5");
        assert_eq!(result.artifact_role, "base");
        let quantization = result.quantization.expect("quantization");
        assert_eq!(quantization.mode, "affine");
        assert_eq!(quantization.bits, 8);
        assert_eq!(quantization.group_size, 64);
        assert_eq!(quantization.override_count, 0);
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_rejects_unsupported_architecture_before_weights() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(dir.join("config.json"), r#"{"model_type":"not_supported"}"#)
            .expect("write config");

        let error = preflight_model_metadata(&dir).expect_err("reject unsupported architecture");

        assert!(error.to_string().contains("unsupported model_type"));
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_rejects_unsupported_quantization_before_weights() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"llama","quantization":{"mode":"nvfp4","bits":4,"group_size":16}}"#,
        )
        .expect("write config");

        let error = preflight_model_metadata(&dir).expect_err("reject unsupported quantization");

        let message = error.to_string();
        assert!(message.contains("unsupported quantization.mode"));
        assert!(message.contains("nvfp4"));
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_accepts_dflash2_draft_without_base_architecture_support() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {
                    "block_size": 8,
                    "conv_group_size": 16,
                    "conv_kernel_size": 2,
                    "mask_token_id": 248070,
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    "target_layer_ids": [5, 19, 33, 47, 61]
                },
                "hidden_size": 5120,
                "model_type": "qwen3",
                "num_hidden_layers": 5,
                "num_target_layers": 64,
                "vocab_size": 248320
            }))
            .expect("encode config"),
        )
        .expect("write config");

        let result = preflight_model_metadata(&dir).expect("preflight DFlash2 metadata");

        assert_eq!(result.model_type, "qwen3");
        assert_eq!(result.artifact_role, "dflash2_drafter");
        assert_eq!(result.quantization, None);
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_accepts_independent_dflash2_context_layers() {
        let mut config = json!({
            "model_type": "qwen3",
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 6,
            "num_target_layers": 40,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 248077,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]
            }
        });
        validate_dflash2_draft_metadata(&config).expect("eight taps feeding six draft layers");

        for ids in [
            json!([]),
            json!([1, 6, 11, 16, 22, 27, 32, 40]),
            json!([1, 6, 11, 16, 22, 27, 32, 32]),
            json!([1, 6, 11, 16, 22, 27, 37, 32]),
            json!([1, 6, 11, 16, 22, 27, 32, "37"]),
        ] {
            config["dflash_config"]["target_layer_ids"] = ids;
            let error = validate_dflash2_draft_metadata(&config).expect_err("malformed layers");
            assert!(!error
                .to_string()
                .starts_with("unsupported DFlash2 configuration:"));
        }
        config["dflash_config"]["target_layer_ids"] = json!([1, 6, 11, 16, 22, 27, 32, 37]);
        config.as_object_mut().unwrap().remove("num_target_layers");
        let error = validate_dflash2_draft_metadata(&config).expect_err("missing target count");
        assert!(!error
            .to_string()
            .starts_with("unsupported DFlash2 configuration:"));
        config["num_target_layers"] = json!(null);
        let error = validate_dflash2_draft_metadata(&config).expect_err("unstated target count");
        assert_eq!(
            error.to_string(),
            "unsupported DFlash2 configuration: num_target_layers is not stated"
        );
    }

    #[test]
    fn metadata_preflight_rejects_malformed_dflash2_draft() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures": ["DFlash2DraftModel"],
                "dflash_config": {
                    "block_size": 8,
                    "conv_group_size": 16,
                    "conv_kernel_size": 2,
                    "mask_token_id": 248070,
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    "target_layer_ids": [5, 19, 19, 47, 61]
                },
                "hidden_size": 5120,
                "model_type": "qwen3",
                "num_hidden_layers": 5,
                "num_target_layers": 64,
                "vocab_size": 248320
            }))
            .expect("encode config"),
        )
        .expect("write config");

        let error = preflight_model_metadata(&dir).expect_err("reject malformed DFlash2 metadata");

        assert!(error
            .to_string()
            .contains("target_layer_ids must be unique and strictly increasing"));
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn metadata_preflight_does_not_treat_plain_qwen3_as_dflash2() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-model-preflight-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create preflight dir");
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3"}"#).expect("write config");

        let error = preflight_model_metadata(&dir).expect_err("reject plain qwen3 metadata");

        assert!(error.to_string().contains("unsupported model_type"));
        std::fs::remove_dir_all(dir).expect("cleanup preflight dir");
    }

    #[test]
    fn tokenizer_config_loads_standalone_chat_template() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-tokenizer-config-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create tokenizer config dir");
        std::fs::write(dir.join("tokenizer_config.json"), "{}\n").expect("write tokenizer config");
        std::fs::write(dir.join("chat_template.jinja"), "standalone-template\n")
            .expect("write standalone template");

        let config = TokenizerConfig::from_model_dir(&dir).expect("load tokenizer config");

        assert_eq!(
            config.chat_template.as_deref(),
            Some("standalone-template\n")
        );
        std::fs::remove_dir_all(dir).expect("cleanup tokenizer config dir");
    }

    #[test]
    fn tokenizer_config_prefers_inline_chat_template() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-tokenizer-config-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create tokenizer config dir");
        std::fs::write(
            dir.join("tokenizer_config.json"),
            "{\"chat_template\":\"inline-template\"}\n",
        )
        .expect("write tokenizer config");
        std::fs::write(dir.join("chat_template.jinja"), "standalone-template\n")
            .expect("write standalone template");

        let config = TokenizerConfig::from_model_dir(&dir).expect("load tokenizer config");

        assert_eq!(config.chat_template.as_deref(), Some("inline-template"));
        std::fs::remove_dir_all(dir).expect("cleanup tokenizer config dir");
    }

    #[test]
    fn parse_quant_meta_affine_4bit() {
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
        });
        let q = parse_quant_meta(&cfg).unwrap().expect("quant");
        assert_eq!(q.group_size, 64);
        assert_eq!(q.bits, 4);
        assert_eq!(q.mode, QuantMode::Affine);
    }

    #[test]
    fn parse_quant_meta_affine_2bit() {
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 2, "mode": "affine" }
        });
        let q = parse_quant_meta(&cfg).unwrap().expect("quant");
        assert_eq!(q.group_size, 64);
        assert_eq!(q.bits, 2);
        assert_eq!(q.mode, QuantMode::Affine);
    }

    #[test]
    fn parse_quant_meta_mxfp4_exact_contract() {
        let cfg = json!({
            "quantization": { "group_size": 32, "bits": 4, "mode": "mxfp4" }
        });
        let q = parse_quant_meta(&cfg).unwrap().expect("quant");
        assert_eq!(q.group_size, 32);
        assert_eq!(q.bits, 4);
        assert_eq!(q.mode, QuantMode::Mxfp4);
        assert_eq!(q.mode.mlx_backend_mode(), "mxfp4");
        assert!(!q.mode.uses_affine_storage());
        assert_eq!(q.mode.output_dtype(Dtype::Uint8, None), Dtype::Bfloat16);
    }

    #[test]
    fn parse_quant_meta_mxfp8_exact_contract() {
        let cfg = json!({
            "quantization_config": { "group_size": 32, "bits": 8, "mode": "mxfp8" }
        });
        let q = parse_quant_meta(&cfg).unwrap().expect("quant");
        assert_eq!(q.group_size, 32);
        assert_eq!(q.bits, 8);
        assert_eq!(q.mode, QuantMode::Mxfp8);
        assert_eq!(q.mode.mlx_backend_mode(), "mxfp8");
        assert!(!q.mode.uses_affine_storage());
        assert_eq!(q.mode.output_dtype(Dtype::Uint8, None), Dtype::Bfloat16);
    }

    #[test]
    fn parse_quant_overrides_inherit_mxfp_mode() {
        let cfg = json!({
            "quantization": {
                "group_size": 32,
                "bits": 4,
                "mode": "mxfp4",
                "language_model.model.layers.0.mlp.down_proj": {
                    "group_size": 32,
                    "bits": 4
                }
            }
        });
        let global = parse_quant_meta(&cfg).unwrap().expect("global quant");
        let overrides = parse_quant_overrides(&cfg, global).unwrap();
        assert_eq!(
            overrides["model.layers.0.mlp.down_proj"].mode,
            QuantMode::Mxfp4
        );
    }

    #[test]
    fn parse_quant_overrides_infer_affine_when_mxfp_contract_does_not_match() {
        let cfg = json!({
            "quantization": {
                "group_size": 32,
                "bits": 4,
                "mode": "mxfp4",
                "model.decoder.layers.0.mlp.down_proj": {
                    "group_size": 64,
                    "bits": 8
                }
            }
        });
        let global = parse_quant_meta(&cfg).unwrap().expect("global quant");
        let overrides = parse_quant_overrides(&cfg, global).unwrap();
        let override_meta = overrides
            .get("model.decoder.layers.0.mlp.down_proj")
            .expect("mixed affine override");

        assert_eq!(override_meta.mode, QuantMode::Affine);
        assert_eq!(override_meta.bits, 8);
        assert_eq!(override_meta.group_size, 64);
    }

    #[test]
    fn parse_quant_meta_rejects_invalid_mxfp_parameters() {
        for (mode, bits, group_size) in [
            ("mxfp4", 8, 32),
            ("mxfp4", 4, 64),
            ("mxfp8", 4, 32),
            ("mxfp8", 8, 64),
        ] {
            let cfg = json!({
                "quantization": {
                    "group_size": group_size,
                    "bits": bits,
                    "mode": mode
                }
            });
            let err = parse_quant_meta(&cfg).expect_err("invalid MXFP contract must fail");
            let message = err.to_string();
            assert!(message.contains(mode), "unexpected error: {message}");
            assert!(message.contains("requires"), "unexpected error: {message}");
        }
    }

    fn affine_storage(bits: i32, weight_shape: &[i32], params_shape: &[i32]) -> Result<()> {
        let meta = QuantMeta {
            group_size: 64,
            bits,
            mode: QuantMode::Affine,
        };
        let weight = Array::zeros(weight_shape, Dtype::Uint32).unwrap();
        let scales = Array::zeros(params_shape, Dtype::Bfloat16).unwrap();
        let biases = Array::zeros(params_shape, Dtype::Bfloat16).unwrap();
        meta.validate_storage(
            "model.layers.0.mlp.down_proj",
            &weight,
            &scales,
            Some(&biases),
        )
    }

    #[test]
    fn affine_storage_accepts_exact_5bit_and_6bit_layouts() {
        affine_storage(5, &[10240, 400], &[10240, 40]).expect("valid 5-bit affine storage");
        affine_storage(6, &[10240, 480], &[10240, 40]).expect("valid 6-bit affine storage");
        affine_storage(5, &[4, 2, 10], &[4, 2, 1]).expect("valid batched 5-bit affine storage");
    }

    #[test]
    fn optiq_storage_uses_strict_affine_compatible_contract() {
        let meta = QuantMeta {
            group_size: 64,
            bits: 4,
            mode: QuantMode::OptiQ,
        };
        let weight = Array::zeros((2, 8), Dtype::Uint32).unwrap();
        let scales = Array::zeros((2, 1), Dtype::Bfloat16).unwrap();
        let biases = Array::zeros((2, 1), Dtype::Bfloat16).unwrap();
        meta.validate_storage("proj", &weight, &scales, Some(&biases))
            .expect("valid OptiQ affine-compatible storage");

        let err = meta
            .validate_storage("proj", &weight, &scales, None)
            .expect_err("OptiQ storage requires biases");
        assert!(err.to_string().contains("OptiQ"), "{err:#}");

        let invalid_group = QuantMeta {
            group_size: 128,
            bits: 4,
            mode: QuantMode::OptiQ,
        };
        let err = invalid_group
            .validate_storage("proj", &weight, &scales, Some(&biases))
            .expect_err("OptiQ group size is fixed");
        assert!(err.to_string().contains("supported value is 64"), "{err:#}");
    }

    #[test]
    fn quantized_storage_manifest_validates_all_quantized_tensors() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.layers.0.mlp.down_proj.weight".to_owned(),
            Array::zeros((2, 8), Dtype::Uint32).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.down_proj.scales".to_owned(),
            Array::zeros((2, 1), Dtype::Bfloat16).unwrap(),
        );
        tensors.insert(
            "model.layers.0.mlp.down_proj.biases".to_owned(),
            Array::zeros((2, 1), Dtype::Bfloat16).unwrap(),
        );
        let global = QuantMeta {
            group_size: 64,
            bits: 4,
            mode: QuantMode::OptiQ,
        };
        validate_quantized_storage_manifest(&tensors, Some(global), &HashMap::new())
            .expect("valid OptiQ manifest");

        tensors.remove("model.layers.0.mlp.down_proj.weight");
        let err = validate_quantized_storage_manifest(&tensors, Some(global), &HashMap::new())
            .expect_err("scale without packed weight must fail");
        assert!(err.to_string().contains("missing"), "{err:#}");
    }

    #[test]
    fn quantized_storage_manifest_rejects_orphan_biases() {
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.layers.0.mlp.down_proj.biases".to_owned(),
            Array::zeros((2, 1), Dtype::Bfloat16).unwrap(),
        );
        let err = validate_quantized_storage_manifest(&tensors, None, &HashMap::new())
            .expect_err("orphan quant biases must fail");
        assert!(err.to_string().contains("missing"), "{err:#}");
    }

    #[test]
    fn parse_quant_meta_falls_back_to_quantization_config() {
        let cfg = json!({
            "quantization_config": { "group_size": 128, "bits": 8, "mode": "affine" }
        });
        let q = parse_quant_meta(&cfg).unwrap().expect("quant");
        assert_eq!(q.bits, 8);
        assert_eq!(q.group_size, 128);
    }

    #[test]
    fn parse_quant_overrides_normalizes_language_model_prefix() {
        let cfg = json!({
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "language_model.model.layers.0.mlp.gate": {
                    "group_size": 64,
                    "bits": 8
                }
            }
        });
        let global = parse_quant_meta(&cfg).unwrap().expect("global quant");
        let overrides = parse_quant_overrides(&cfg, global).unwrap();

        assert_eq!(
            overrides["model.layers.0.mlp.gate"],
            QuantMeta {
                group_size: 64,
                bits: 8,
                mode: QuantMode::Affine,
            }
        );
    }

    #[test]
    fn parse_quant_overrides_preserve_mixed_affine_bits() {
        let cfg = json!({
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "model.layers.0.mlp.down_proj": {
                    "group_size": 64,
                    "bits": 2
                },
                "model.layers.1.mlp.down_proj": {
                    "group_size": 128,
                    "bits": 8
                }
            }
        });
        let global = parse_quant_meta(&cfg).unwrap().expect("global quant");
        let overrides = parse_quant_overrides(&cfg, global).unwrap();

        assert_eq!(
            overrides["model.layers.0.mlp.down_proj"],
            QuantMeta {
                group_size: 64,
                bits: 2,
                mode: QuantMode::Affine,
            }
        );
        assert_eq!(
            overrides["model.layers.1.mlp.down_proj"],
            QuantMeta {
                group_size: 128,
                bits: 8,
                mode: QuantMode::Affine,
            }
        );
    }

    #[test]
    fn parse_quant_meta_with_optiq_metadata_marks_independent_mode() {
        let cfg = json!({
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "language_model.model.layers.0.mlp.down_proj": {
                    "group_size": 64,
                    "bits": 8
                }
            }
        });
        let optiq = json!({
            "method": "optiq_mixed_precision",
            "per_layer": {
                "language_model.model.layers.0.mlp.down_proj": {
                    "group_size": 64,
                    "bits": 8
                }
            }
        });

        let global = parse_quant_meta_with_optiq(&cfg, Some(&optiq))
            .unwrap()
            .expect("global quant");
        let overrides = parse_quant_overrides_with_optiq(&cfg, global, Some(&optiq)).unwrap();

        assert_eq!(
            global,
            QuantMeta {
                group_size: 64,
                bits: 4,
                mode: QuantMode::OptiQ,
            }
        );
        assert_eq!(
            overrides["model.layers.0.mlp.down_proj"],
            QuantMeta {
                group_size: 64,
                bits: 8,
                mode: QuantMode::OptiQ,
            }
        );
    }

    #[test]
    fn parse_quant_meta_accepts_explicit_optiq_mode_without_sidecar() {
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 4, "mode": "optiq" }
        });
        let q = parse_quant_meta(&cfg).unwrap().expect("quant");
        assert_eq!(
            q,
            QuantMeta {
                group_size: 64,
                bits: 4,
                mode: QuantMode::OptiQ,
            }
        );
        assert_eq!(q.mode.mlx_backend_mode(), "affine");
    }

    #[test]
    fn parse_quant_meta_rejects_optiq_group_size_outside_contract() {
        let cfg = json!({
            "quantization": { "group_size": 128, "bits": 4, "mode": "optiq" }
        });
        let err = parse_quant_meta(&cfg).expect_err("OptiQ group size must be strict");
        assert!(err.to_string().contains("group_size"), "{err:#}");
    }

    #[test]
    fn parse_quant_overrides_accepts_optiq_per_layer_not_duplicated_in_config() {
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
        });
        let optiq = json!({
            "method": "optiq_mixed_precision",
            "per_layer": {
                "language_model.model.layers.3.self_attn.q_proj": {
                    "group_size": 64,
                    "bits": 8
                }
            }
        });
        let global = parse_quant_meta_with_optiq(&cfg, Some(&optiq))
            .unwrap()
            .expect("global quant");
        let overrides = parse_quant_overrides_with_optiq(&cfg, global, Some(&optiq)).unwrap();

        assert_eq!(
            overrides["model.layers.3.self_attn.q_proj"],
            QuantMeta {
                group_size: 64,
                bits: 8,
                mode: QuantMode::OptiQ,
            }
        );
    }

    #[test]
    fn parse_quant_overrides_rejects_conflicting_optiq_per_layer() {
        let cfg = json!({
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "model.layers.3.self_attn.q_proj": {
                    "group_size": 64,
                    "bits": 4
                }
            }
        });
        let optiq = json!({
            "method": "optiq_mixed_precision",
            "per_layer": {
                "model.layers.3.self_attn.q_proj": {
                    "group_size": 64,
                    "bits": 8
                }
            }
        });
        let global = parse_quant_meta_with_optiq(&cfg, Some(&optiq))
            .unwrap()
            .expect("global quant");
        let err = parse_quant_overrides_with_optiq(&cfg, global, Some(&optiq))
            .expect_err("conflicting OptiQ metadata should fail");
        assert!(err.to_string().contains("conflicts with optiq_metadata"));
    }

    #[test]
    fn parse_quant_meta_rejects_unknown_optiq_method() {
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
        });
        let optiq = json!({
            "method": "not_optiq",
            "per_layer": {}
        });
        let err = parse_quant_meta_with_optiq(&cfg, Some(&optiq))
            .expect_err("unknown optiq method should fail");
        assert!(err
            .to_string()
            .contains("unsupported optiq_metadata.method"));
    }

    #[test]
    fn optiq_metadata_requires_non_empty_per_layer() {
        let optiq = json!({
            "method": "optiq_mixed_precision",
            "per_layer": {}
        });
        let err = validate_optiq_metadata(&optiq).expect_err("empty OptiQ per_layer must fail");
        assert!(err.to_string().contains("must not be empty"), "{err:#}");
    }

    #[test]
    fn optiq_metadata_validates_count_fields() {
        let optiq = json!({
            "method": "optiq_mixed_precision",
            "n_low_bits": 1,
            "n_high_bits": 1,
            "target_bpw": 5.0,
            "achieved_bpw": 5.2,
            "threshold": 0.0,
            "base_model": "mlx-community/base",
            "reference": "optiq",
            "per_layer": {
                "model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 4},
                "model.layers.0.self_attn.k_proj": {"group_size": 64, "bits": 8}
            }
        });
        validate_optiq_metadata(&optiq).expect("valid OptiQ metadata");

        let bad = json!({
            "method": "optiq_mixed_precision",
            "n_low_bits": 1,
            "n_high_bits": 0,
            "per_layer": {
                "model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 4},
                "model.layers.0.self_attn.k_proj": {"group_size": 64, "bits": 8}
            }
        });
        let err = validate_optiq_metadata(&bad).expect_err("count mismatch must fail");
        assert!(err.to_string().contains("per_layer count"), "{err:#}");
    }

    #[test]
    #[serial(mlx_metal)]
    fn open_multimodal_loads_optiq_vision_sidecar_but_text_open_does_not() {
        let dir =
            std::env::temp_dir().join(format!("ironmlx-optiq-sidecar-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            json!({
                "model_type": "gemma4",
                "optiq_vision": {
                    "sidecar": "optiq_vision.safetensors",
                    "dtype": "bfloat16",
                    "n_tensors": 1
                }
            })
            .to_string(),
        )
        .unwrap();

        let main_tensor: Array = (&[1.0_f32][..], (1_i32,)).try_into().unwrap();
        let vision_tensor: Array = (&[2.0_f32][..], (1_i32,)).try_into().unwrap();
        let mut main = HashMap::new();
        main.insert(
            "language_model.model.embed_tokens.weight".to_owned(),
            main_tensor,
        );
        let mut sidecar = HashMap::new();
        sidecar.insert("vision_tower.patch_embed.weight".to_owned(), vision_tensor);
        let metadata = HashMap::new();
        mlx::io::save_safetensors(
            dir.join("model.safetensors").to_str().unwrap(),
            &main,
            &metadata,
        )
        .unwrap();
        mlx::io::save_safetensors(
            dir.join("optiq_vision.safetensors").to_str().unwrap(),
            &sidecar,
            &metadata,
        )
        .unwrap();

        let text_loader = Loader::open(&dir).unwrap();
        assert!(text_loader.contains("model.embed_tokens.weight"));
        assert!(!text_loader.contains("vision_tower.patch_embed.weight"));

        let mut multimodal_loader = Loader::open_multimodal(&dir).unwrap();
        assert!(multimodal_loader.contains("model.embed_tokens.weight"));
        assert!(multimodal_loader.contains("vision_tower.patch_embed.weight"));

        multimodal_loader.drop_vision_tower();
        assert!(multimodal_loader.contains("model.embed_tokens.weight"));
        assert!(!multimodal_loader.contains("vision_tower.patch_embed.weight"));
        assert_eq!(multimodal_loader.loaded_tensor_component_bytes().vision, 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn quant_meta_for_prefers_override_then_falls_back_to_global() {
        let global = QuantMeta {
            group_size: 64,
            bits: 4,
            mode: QuantMode::Affine,
        };
        let override_meta = QuantMeta {
            group_size: 64,
            bits: 8,
            mode: QuantMode::Affine,
        };
        let mut quant_overrides = HashMap::new();
        quant_overrides.insert("model.layers.0.mlp.gate".to_owned(), override_meta);
        let loader = Loader {
            weights: WeightMap::new(HashMap::new(), Some(global), quant_overrides),
            tokenizer_config: TokenizerConfig::default(),
            config_raw: json!({}),
            model_dir: std::path::PathBuf::new(),
            cancelled: CancelFlag::default(),
        };

        assert_eq!(
            loader.quant_meta_for("model.layers.0.mlp.gate"),
            Some(override_meta)
        );
        assert_eq!(
            loader.quant_meta_for("model.layers.0.self_attn.q_proj"),
            Some(global)
        );
        let source: &dyn WeightSource = &loader;
        assert_eq!(
            source.quant_meta_for("model.layers.0.mlp.gate"),
            Some(override_meta)
        );
        assert_eq!(
            source.quant_meta_for("model.layers.0.self_attn.q_proj"),
            Some(global)
        );
        assert_eq!(
            source.tensor("absent").unwrap_err().to_string(),
            "Loader: missing tensor key `absent`"
        );
        assert!(!source.contains("absent"));
        assert!(source.tensor_opt("absent").is_none());
    }

    #[test]
    fn parse_quant_meta_returns_none_when_absent() {
        let cfg = json!({ "model_type": "qwen3_5" });
        assert!(parse_quant_meta(&cfg).unwrap().is_none());
    }

    #[test]
    fn parse_quant_meta_errors_on_unknown_mode() {
        let cfg = json!({
            "quantization": { "group_size": 64, "bits": 4, "mode": "fp8" }
        });
        assert!(parse_quant_meta(&cfg).is_err());
    }

    #[test]
    fn parse_quant_meta_accepts_affine_5bit_and_6bit() {
        for bits in [5, 6] {
            let cfg = json!({
                "quantization": {
                    "group_size": 64,
                    "bits": bits,
                    "mode": "affine",
                    "model.layers.0.mlp.down_proj": {
                        "group_size": 64,
                        "bits": bits
                    }
                }
            });
            let global = parse_quant_meta(&cfg).unwrap().expect("global quant");
            let overrides = parse_quant_overrides(&cfg, global).unwrap();
            assert_eq!(
                global,
                QuantMeta {
                    group_size: 64,
                    bits,
                    mode: QuantMode::Affine,
                }
            );
            assert_eq!(overrides["model.layers.0.mlp.down_proj"], global);
        }
    }

    #[test]
    fn optiq_does_not_accept_affine_5bit_or_6bit() {
        for bits in [5, 6] {
            let cfg = json!({
                "quantization": { "group_size": 64, "bits": bits, "mode": "affine" }
            });
            let optiq = json!({
                "method": "optiq_mixed_precision",
                "per_layer": {
                    "model.layers.0.self_attn.q_proj": {
                        "group_size": 64,
                        "bits": 4
                    }
                }
            });
            let err = parse_quant_meta_with_optiq(&cfg, Some(&optiq))
                .expect_err("OptiQ contract must remain limited to its existing widths");
            assert!(err.to_string().contains("OptiQ"), "{err:#}");
        }
    }

    #[test]
    fn eos_token_id_single_or_multi() {
        let s: EosTokenId = serde_json::from_str("42").unwrap();
        assert!(matches!(s, EosTokenId::Single(42)));
        let m: EosTokenId = serde_json::from_str("[1, 2, 3]").unwrap();
        match m {
            EosTokenId::Multi(v) => assert_eq!(v, vec![1, 2, 3]),
            _ => panic!("expected Multi"),
        }
    }

    fn empty_text_config() -> serde_json::Value {
        serde_json::json!({"text_config": {}})
    }
    fn qwen35_text_config() -> serde_json::Value {
        serde_json::json!({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}})
    }
    fn gemma4_text_config() -> serde_json::Value {
        serde_json::json!({"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}})
    }
    fn gemma4_unified_text_config() -> serde_json::Value {
        serde_json::json!({"model_type": "gemma4_unified", "text_config": {"model_type": "gemma4_unified_text"}})
    }
    fn tied_text_config() -> serde_json::Value {
        serde_json::json!({"text_config": {"tie_word_embeddings": true}})
    }

    #[test]
    fn sanitize_strips_mtp_keys_and_shifts_norm() {
        let mut w: HashMap<String, Array> = HashMap::new();
        // mtp.* presence triggers should_shift_norm
        let mtp_arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert(
            "mtp.layers.0.input_layernorm.weight".into(),
            mtp_arr.clone(),
        );
        // a main-model norm at a known suffix
        let norm_arr: Array = (&[0.5_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert(
            "model.layers.0.input_layernorm.weight".into(),
            norm_arr.clone(),
        );

        Loader::sanitize(&mut w, &qwen35_text_config(), false).unwrap();

        // mtp.* is gone.
        assert!(!w.contains_key("mtp.layers.0.input_layernorm.weight"));
        // main-model norm got +1.0 shift.
        let shifted = w.get("model.layers.0.input_layernorm.weight").unwrap();
        let v: Vec<f32> = shifted.to_vec().unwrap();
        for x in v {
            assert!((x - 1.5).abs() < 1e-6, "expected 1.5 (0.5+1.0), got {x}");
        }
    }

    #[test]
    fn sanitize_mtp_root_weights_preserves_root_keys_and_shifts_norms() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let norm: Array = (&[0.25_f32; 4][..], (4_i32,)).try_into().unwrap();
        for key in [
            "pre_fc_norm_hidden.weight",
            "pre_fc_norm_embedding.weight",
            "norm.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
        ] {
            w.insert(key.to_owned(), norm.clone());
        }
        let fc: Array = (&[2.0_f32; 8][..], &[2_i32, 4][..]).try_into().unwrap();
        w.insert("fc.weight".to_owned(), fc);

        Loader::sanitize_mtp(&mut w, &serde_json::json!({"model_type": "qwen3_5_mtp"})).unwrap();

        assert!(w.contains_key("fc.weight"));
        for key in [
            "pre_fc_norm_hidden.weight",
            "pre_fc_norm_embedding.weight",
            "norm.weight",
            "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.self_attn.q_norm.weight",
            "layers.0.self_attn.k_norm.weight",
        ] {
            let shifted = w.get(key).unwrap();
            let values: Vec<f32> = shifted.to_vec().unwrap();
            for x in values {
                assert!((x - 1.25).abs() < 1e-6, "{key} should be shifted, got {x}");
            }
        }
    }

    #[test]
    fn sanitize_gemma4_drafter_preserves_assistant_roots_and_casts_ordering() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let weight: Array = (&[1.0_f32; 8][..], &[2_i32, 4][..]).try_into().unwrap();
        let ordering: Array = (&[3_i64, 1, 2][..], &[3_i32][..]).try_into().unwrap();
        w.insert("pre_projection.weight".to_owned(), weight.clone());
        w.insert("post_projection.weight".to_owned(), weight.clone());
        w.insert("model.embed_tokens.weight".to_owned(), weight.clone());
        w.insert(
            "masked_embedding.embedding.weight".to_owned(),
            weight.clone(),
        );
        w.insert("masked_embedding.token_ordering".to_owned(), ordering);
        w.insert("lm_head.weight".to_owned(), weight.clone());
        w.insert(
            "vision_tower.patch_embedder.input_proj.weight".to_owned(),
            weight,
        );

        Loader::sanitize_gemma4_drafter(
            &mut w,
            &serde_json::json!({
                "model_type": "gemma4_assistant",
                "tie_word_embeddings": true,
                "text_config": {"tie_word_embeddings": true}
            }),
        )
        .unwrap();

        assert!(w.contains_key("pre_projection.weight"));
        assert!(w.contains_key("post_projection.weight"));
        assert!(w.contains_key("model.embed_tokens.weight"));
        assert!(w.contains_key("masked_embedding.embedding.weight"));
        assert!(!w.contains_key("lm_head.weight"));
        assert!(!w.contains_key("vision_tower.patch_embedder.input_proj.weight"));
        assert_eq!(
            w.get("masked_embedding.token_ordering").unwrap().dtype(),
            mlx::Dtype::Int32
        );
    }

    #[test]
    fn sanitize_gemma4_drafter_rejects_non_assistant_model_type() {
        let mut w: HashMap<String, Array> = HashMap::new();

        let err =
            Loader::sanitize_gemma4_drafter(&mut w, &serde_json::json!({"model_type": "gemma4"}))
                .expect_err("base Gemma4 is not a drafter checkpoint");

        assert!(err.to_string().contains("gemma4_assistant"));
    }

    #[test]
    fn sanitize_conv1d_moveaxis_when_3d_last_not_one() {
        let mut w: HashMap<String, Array> = HashMap::new();
        // shape [out=2, in=3, k=4] → after transpose_axes [0,2,1] → [2, 4, 3]
        let data: Vec<f32> = (0..(2 * 3 * 4)).map(|i| i as f32).collect();
        let arr: Array = (data.as_slice(), &[2_i32, 3, 4][..]).try_into().unwrap();
        w.insert("model.layers.0.linear_attn.conv1d.weight".into(), arr);

        Loader::sanitize(&mut w, &empty_text_config(), false).unwrap();

        let after = w.get("model.layers.0.linear_attn.conv1d.weight").unwrap();
        assert_eq!(after.shape().as_slice(), &[2, 4, 3]);
    }

    #[test]
    fn sanitize_strips_lm_head_when_tied() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let h: Array = (&[0.0_f32; 4][..], (2_i32, 2)).try_into().unwrap();
        w.insert("lm_head.weight".into(), h.clone());
        w.insert("lm_head.scales".into(), h.clone());
        w.insert("model.embed_tokens.weight".into(), h);

        Loader::sanitize(&mut w, &tied_text_config(), false).unwrap();

        assert!(!w.contains_key("lm_head.weight"));
        assert!(!w.contains_key("lm_head.scales"));
        // embed_tokens preserved.
        assert!(w.contains_key("model.embed_tokens.weight"));
    }

    #[test]
    fn tensor_storage_bytes_sums_real_loaded_tensor_buffers() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let f32_arr = Array::zeros((2_i32, 3), mlx::Dtype::Float32).unwrap();
        let bf16_arr = Array::zeros((5_i32,), mlx::Dtype::Bfloat16).unwrap();
        let u8_arr = Array::zeros((7_i32,), mlx::Dtype::Uint8).unwrap();
        w.insert("model.f32.weight".into(), f32_arr);
        w.insert("model.bf16.weight".into(), bf16_arr);
        w.insert("model.u8.weight".into(), u8_arr);

        assert_eq!(super::tensor_storage_bytes(&w), 6 * 4 + 5 * 2 + 7);
    }

    #[test]
    fn tensor_component_storage_bytes_separates_all_supported_vision_prefixes() {
        let mut weights: HashMap<String, Array> = HashMap::new();
        let tensor = || Array::zeros((2_i32, 3), mlx::Dtype::Float32).unwrap();
        weights.insert("model.layers.0.self_attn.q_proj.weight".into(), tensor());
        for key in [
            "vision_tower.blocks.0.attn.qkv.weight",
            "vision_embedder.patch_dense.weight",
            "embed_vision.weight",
            "model.encoder.vision_tower.embeddings.weight",
            "model.encoder.embed_vision.weight",
            "vit_merger.proj.weight",
            "merger.mlp.0.linear_1.weight",
        ] {
            weights.insert(key.into(), tensor());
        }

        let bytes = super::tensor_component_storage_bytes(&weights);
        assert_eq!(bytes.text, 2 * 3 * 4);
        assert_eq!(bytes.vision, 7 * 2 * 3 * 4);
        assert_eq!(
            bytes.text.saturating_add(bytes.vision),
            super::tensor_storage_bytes(&weights)
        );
    }

    #[test]
    fn sanitize_no_norm_shift_when_neither_trigger() {
        let mut w: HashMap<String, Array> = HashMap::new();
        // No mtp.*, conv1d already in correct form.
        let conv: Array = (&[0.0_f32; 8][..], &[2_i32, 4, 1][..]).try_into().unwrap();
        w.insert("layers.0.linear_attn.conv1d.weight".into(), conv);
        let norm: Array = (&[0.5_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert("model.norm.weight".into(), norm);

        Loader::sanitize(&mut w, &empty_text_config(), false).unwrap();

        let n = w.get("model.norm.weight").unwrap();
        let v: Vec<f32> = n.to_vec().unwrap();
        for x in v {
            assert!((x - 0.5).abs() < 1e-6, "norm should stay at 0.5, got {x}");
        }
    }

    #[test]
    fn sanitize_gemma4_audio_conv_does_not_shift_text_norm() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let conv: Array = (&[0.0_f32; 2 * 3 * 5][..], &[2_i32, 3, 5][..])
            .try_into()
            .unwrap();
        w.insert("audio_tower.depthwise_conv1d.weight".into(), conv);
        let norm: Array = (&[0.5_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert("language_model.model.norm.weight".into(), norm);

        Loader::sanitize(&mut w, &gemma4_text_config(), false).unwrap();

        assert!(
            !w.contains_key("audio_tower.depthwise_conv1d.weight"),
            "text-only Gemma4 load must drop audio tower keys before conv handling"
        );
        let n = w.get("model.norm.weight").unwrap();
        let v: Vec<f32> = n.to_vec().unwrap();
        for x in v {
            assert!(
                (x - 0.5).abs() < 1e-6,
                "Gemma4 norm should stay at 0.5, got {x}"
            );
        }
    }

    #[test]
    fn sanitize_drops_vision_tower_keys() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        // vision_tower.* should be dropped when keep_vision_tower=false.
        w.insert("vision_tower.encoder.layers.0.weight".into(), arr.clone());
        w.insert("vision_tower.patch_embed.proj.weight".into(), arr.clone());
        // plain model.* key should be preserved.
        w.insert("model.embed_tokens.weight".into(), arr.clone());

        Loader::sanitize(&mut w, &empty_text_config(), false).unwrap();

        assert!(
            !w.contains_key("vision_tower.encoder.layers.0.weight"),
            "vision_tower key must be dropped"
        );
        assert!(
            !w.contains_key("vision_tower.patch_embed.proj.weight"),
            "vision_tower key must be dropped"
        );
        assert!(
            w.contains_key("model.embed_tokens.weight"),
            "plain model.* key must be preserved"
        );
    }

    #[test]
    fn sanitize_drops_diffusion_gemma_encoder_vision_keys_for_text_only() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert(
            "model.encoder.vision_tower.encoder.layers.0.weight".into(),
            arr.clone(),
        );
        w.insert(
            "model.encoder.embed_vision.embedding_projection.weight".into(),
            arr.clone(),
        );
        w.insert(
            "model.encoder.language_model.layers.0.layer_scalar".into(),
            arr.clone(),
        );
        w.insert("model.decoder.embed_tokens.weight".into(), arr.clone());

        Loader::sanitize(&mut w, &empty_text_config(), false).unwrap();

        assert!(!w.contains_key("model.encoder.vision_tower.encoder.layers.0.weight"));
        assert!(!w.contains_key("model.encoder.embed_vision.embedding_projection.weight"));
        assert!(w.contains_key("model.encoder.language_model.layers.0.layer_scalar"));
        assert!(w.contains_key("model.decoder.embed_tokens.weight"));
    }

    #[test]
    fn sanitize_keeps_resampler_keys_when_multimodal() {
        // keep_vision_tower=true → vit_merger.* / merger.* must be retained.
        let mut w: HashMap<String, Array> = HashMap::new();
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert("vit_merger.pre_norm.weight".into(), arr.clone());
        w.insert("vit_merger.self_attn.q_proj.weight".into(), arr.clone());
        w.insert("merger.mlp.0.linear_1.weight".into(), arr.clone());
        w.insert("merger.mlp.0.pre_norm.weight".into(), arr.clone());
        w.insert("vision_tower.encoder.layers.0.weight".into(), arr.clone());
        w.insert("model.embed_tokens.weight".into(), arr.clone());

        Loader::sanitize(&mut w, &empty_text_config(), true).unwrap();

        assert!(
            w.contains_key("vit_merger.pre_norm.weight"),
            "vit_merger.* must be kept when keep_vision_tower=true"
        );
        assert!(
            w.contains_key("vit_merger.self_attn.q_proj.weight"),
            "vit_merger.* must be kept when keep_vision_tower=true"
        );
        assert!(
            w.contains_key("merger.mlp.0.linear_1.weight"),
            "merger.* must be kept when keep_vision_tower=true"
        );
        assert!(
            w.contains_key("merger.mlp.0.pre_norm.weight"),
            "merger.* must be kept when keep_vision_tower=true"
        );
        assert!(
            w.contains_key("vision_tower.encoder.layers.0.weight"),
            "vision_tower.* must be kept when keep_vision_tower=true"
        );
    }

    #[test]
    fn sanitize_drops_resampler_keys_when_text_only() {
        // keep_vision_tower=false → vit_merger.* / merger.* must be dropped.
        let mut w: HashMap<String, Array> = HashMap::new();
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        w.insert("vit_merger.pre_norm.weight".into(), arr.clone());
        w.insert("vit_merger.self_attn.q_proj.weight".into(), arr.clone());
        w.insert("merger.mlp.0.linear_1.weight".into(), arr.clone());
        w.insert("merger.mlp.0.pre_norm.weight".into(), arr.clone());
        w.insert("vision_tower.encoder.layers.0.weight".into(), arr.clone());
        w.insert("model.embed_tokens.weight".into(), arr.clone());

        Loader::sanitize(&mut w, &empty_text_config(), false).unwrap();

        assert!(
            !w.contains_key("vit_merger.pre_norm.weight"),
            "vit_merger.* must be dropped when keep_vision_tower=false"
        );
        assert!(
            !w.contains_key("vit_merger.self_attn.q_proj.weight"),
            "vit_merger.* must be dropped when keep_vision_tower=false"
        );
        assert!(
            !w.contains_key("merger.mlp.0.linear_1.weight"),
            "merger.* must be dropped when keep_vision_tower=false"
        );
        assert!(
            !w.contains_key("merger.mlp.0.pre_norm.weight"),
            "merger.* must be dropped when keep_vision_tower=false"
        );
        assert!(
            !w.contains_key("vision_tower.encoder.layers.0.weight"),
            "vision_tower.* must be dropped when keep_vision_tower=false"
        );
        assert!(
            w.contains_key("model.embed_tokens.weight"),
            "plain model.* key must be preserved"
        );
    }

    #[test]
    fn sanitize_keeps_vision_tower_keys_when_requested() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        // vision_tower.* must be retained when keep_vision_tower=true.
        w.insert("vision_tower.patch_embed.proj.weight".into(), arr.clone());
        w.insert(
            "embed_vision.embedding_projection.weight".into(),
            arr.clone(),
        );
        // Audio is still unsupported and must not survive open_multimodal.
        w.insert("audio_tower.layers.0.weight".into(), arr.clone());
        w.insert(
            "embed_audio.embedding_projection.weight".into(),
            arr.clone(),
        );
        w.insert("model.embed_tokens.weight".into(), arr.clone());

        Loader::sanitize(&mut w, &empty_text_config(), true).unwrap();

        assert!(
            w.contains_key("vision_tower.patch_embed.proj.weight"),
            "vision_tower key must be kept when keep_vision_tower=true"
        );
        assert!(
            w.contains_key("embed_vision.embedding_projection.weight"),
            "embed_vision key must be kept when keep_vision_tower=true"
        );
        assert!(
            !w.contains_key("audio_tower.layers.0.weight"),
            "audio_tower key must be dropped even when keep_vision_tower=true"
        );
        assert!(
            !w.contains_key("embed_audio.embedding_projection.weight"),
            "embed_audio key must be dropped even when keep_vision_tower=true"
        );
        assert!(
            w.contains_key("model.embed_tokens.weight"),
            "plain model.* key must be preserved"
        );
    }

    #[test]
    fn sanitize_drops_unified_vision_embedder_keys_only_for_text_only() {
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();

        let mut text_only: HashMap<String, Array> = HashMap::new();
        text_only.insert("vision_embedder.patch_dense.weight".into(), arr.clone());
        text_only.insert("vision_embedder.patch_ln1.weight".into(), arr.clone());
        text_only.insert(
            "embed_vision.embedding_projection.weight".into(),
            arr.clone(),
        );
        text_only.insert(
            "language_model.model.embed_tokens.weight".into(),
            arr.clone(),
        );

        Loader::sanitize(&mut text_only, &gemma4_unified_text_config(), false).unwrap();

        assert!(
            !text_only.contains_key("vision_embedder.patch_dense.weight"),
            "text-only Gemma4 unified load must drop vision_embedder.*"
        );
        assert!(
            !text_only.contains_key("vision_embedder.patch_ln1.weight"),
            "text-only Gemma4 unified load must drop all vision_embedder.*"
        );
        assert!(
            !text_only.contains_key("embed_vision.embedding_projection.weight"),
            "text-only Gemma4 unified load must drop embed_vision.*"
        );
        assert!(
            text_only.contains_key("model.embed_tokens.weight"),
            "language_model. text prefix should still be stripped"
        );

        let mut multimodal: HashMap<String, Array> = HashMap::new();
        multimodal.insert("vision_embedder.patch_dense.weight".into(), arr.clone());
        multimodal.insert("vision_embedder.patch_ln1.weight".into(), arr.clone());
        multimodal.insert(
            "embed_vision.embedding_projection.weight".into(),
            arr.clone(),
        );
        multimodal.insert("audio_tower.depthwise_conv1d.weight".into(), arr.clone());
        multimodal.insert(
            "embed_audio.embedding_projection.weight".into(),
            arr.clone(),
        );
        multimodal.insert(
            "language_model.model.embed_tokens.weight".into(),
            arr.clone(),
        );

        Loader::sanitize(&mut multimodal, &gemma4_unified_text_config(), true).unwrap();

        assert!(
            multimodal.contains_key("vision_embedder.patch_dense.weight"),
            "multimodal Gemma4 unified load must keep vision_embedder.*"
        );
        assert!(
            multimodal.contains_key("vision_embedder.patch_ln1.weight"),
            "multimodal Gemma4 unified load must keep all vision_embedder.*"
        );
        assert!(
            multimodal.contains_key("embed_vision.embedding_projection.weight"),
            "multimodal Gemma4 unified load must keep embed_vision.*"
        );
        assert!(
            !multimodal.contains_key("audio_tower.depthwise_conv1d.weight"),
            "audio tower keys remain unsupported and must be dropped"
        );
        assert!(
            !multimodal.contains_key("embed_audio.embedding_projection.weight"),
            "audio embedder keys remain unsupported and must be dropped"
        );
        assert!(
            multimodal.contains_key("model.embed_tokens.weight"),
            "language_model. text prefix should still be stripped"
        );
    }

    #[test]
    fn sanitize_strips_language_model_prefix() {
        let mut w: HashMap<String, Array> = HashMap::new();
        let arr: Array = (&[1.0_f32; 4][..], (4_i32,)).try_into().unwrap();
        // language_model. prefix should be stripped.
        w.insert(
            "language_model.model.embed_tokens.weight".into(),
            arr.clone(),
        );
        w.insert(
            "language_model.model.layers.0.self_attn.q_proj.weight".into(),
            arr.clone(),
        );
        // vision_tower mixed in should also be dropped.
        w.insert("vision_tower.foo.weight".into(), arr.clone());

        Loader::sanitize(&mut w, &empty_text_config(), false).unwrap();

        // prefix-stripped keys must exist.
        assert!(
            w.contains_key("model.embed_tokens.weight"),
            "language_model. prefix must be stripped"
        );
        assert!(
            w.contains_key("model.layers.0.self_attn.q_proj.weight"),
            "language_model. prefix must be stripped"
        );
        // original prefixed keys must not exist.
        assert!(
            !w.contains_key("language_model.model.embed_tokens.weight"),
            "original prefixed key must be removed"
        );
        // vision_tower must be dropped.
        assert!(
            !w.contains_key("vision_tower.foo.weight"),
            "vision_tower key must be dropped"
        );
    }

    mod load_observer_tests {
        use super::super::*;
        use crate::core::load_observer::{LoadCancelled, LoadObserver, WeightComponent};
        use serde_json::json;
        use serial_test::serial;
        use std::collections::HashMap;

        const TENSOR_COUNT: usize = 4;
        const TENSOR_ELEMENTS: i32 = 16;
        const TENSOR_BYTES: u64 = TENSOR_ELEMENTS as u64 * 4;

        struct Fixture(std::path::PathBuf);

        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn fixture() -> Fixture {
            let dir = std::env::temp_dir()
                .join(format!("ironmlx-load-observer-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("config.json"),
                json!({ "model_type": "llama" }).to_string(),
            )
            .unwrap();
            let mut tensors = HashMap::new();
            for layer in 0..TENSOR_COUNT {
                let values = vec![layer as f32; TENSOR_ELEMENTS as usize];
                let tensor: Array = (&values[..], (TENSOR_ELEMENTS,)).try_into().unwrap();
                tensors.insert(format!("model.layers.{layer}.mlp.weight"), tensor);
            }
            mlx::io::save_safetensors(
                dir.join("model.safetensors").to_str().unwrap(),
                &tensors,
                &HashMap::new(),
            )
            .unwrap();
            Fixture(dir)
        }

        fn text_mode() -> SanitizeMode {
            SanitizeMode::Text {
                keep_vision_tower: true,
            }
        }

        fn is_load_cancelled(error: &anyhow::Error) -> bool {
            error.downcast_ref::<LoadCancelled>().is_some()
        }

        #[test]
        #[serial(mlx_metal)]
        fn chunked_eval_reports_monotonic_progress_to_total() {
            let fixture = fixture();
            let observer = LoadObserver::new();
            let loader =
                Loader::open_impl_with_chunk(&fixture.0, text_mode(), &observer, TENSOR_BYTES)
                    .unwrap();

            let progress = observer.progress_log();
            assert_eq!(progress.len(), TENSOR_COUNT, "{progress:?}");
            assert!(
                progress.windows(2).all(|pair| pair[0] <= pair[1]),
                "{progress:?}"
            );
            let snapshot = observer.snapshot();
            assert_eq!(snapshot.component, Some(WeightComponent::Main));
            assert_eq!(snapshot.bytes_done, snapshot.bytes_total);
            assert_eq!(progress.last().copied(), Some(snapshot.bytes_total));
            assert_eq!(snapshot.bytes_total, loader.loaded_tensor_bytes() as u64);
            assert!(!snapshot.cancelled);
        }

        #[test]
        #[serial(mlx_metal)]
        fn cancel_before_open_returns_load_cancelled() {
            let fixture = fixture();
            let observer = LoadObserver::new();
            observer.cancel();

            let error = match Loader::open_with(&fixture.0, &observer) {
                Ok(_) => panic!("a cancelled observer must stop the load"),
                Err(error) => error,
            };
            assert!(is_load_cancelled(&error), "{error:#}");
            assert!(observer.progress_log().is_empty());
        }

        #[test]
        #[serial(mlx_metal)]
        fn cancel_between_chunks_stops_early() {
            let fixture = fixture();
            let observer = LoadObserver::new();
            observer.cancel_after_first_progress();

            let error = match Loader::open_impl_with_chunk(
                &fixture.0,
                text_mode(),
                &observer,
                TENSOR_BYTES,
            ) {
                Ok(_) => panic!("cancelling after the first chunk must stop the load"),
                Err(error) => error,
            };
            assert!(is_load_cancelled(&error), "{error:#}");
            let snapshot = observer.snapshot();
            assert!(snapshot.cancelled);
            assert_eq!(snapshot.bytes_done, TENSOR_BYTES);
            assert!(snapshot.bytes_done < snapshot.bytes_total, "{snapshot:?}");
            // Chunk 2 was already queued when chunk 1 finished; draining it on
            // cancellation must not report it as progress.
            assert_eq!(observer.progress_log(), vec![TENSOR_BYTES]);
        }

        #[test]
        #[serial(mlx_metal)]
        fn a_failed_read_does_not_reach_later_work_on_the_thread() {
            // The file shrinks between opening it and reading its tensors, so
            // several queued reads fail and not only the one reported.
            const TENSORS: usize = 96;
            const BYTES: usize = 1 << 18;
            let fixture = fixture();
            let path = fixture.0.join("model.safetensors");
            let tensors = (0..TENSORS)
                .map(|i| {
                    let zeros = Array::zeros([BYTES as i32], mlx::Dtype::Uint8).unwrap();
                    (format!("t{i:03}"), zeros)
                })
                .collect::<HashMap<_, _>>();
            mlx::io::save_safetensors(path.to_str().unwrap(), &tensors, &HashMap::new()).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let chunk = 8 * BYTES as u64;
            let mut leaked = Vec::new();
            for round in 0..50 {
                // Some tensors as they are in the file, and some behind a
                // sanitize step, which has the GPU wait for the reads: the
                // failure then sits on both of this thread's streams.
                let mut tensors = load_safetensors(&fixture.0).unwrap();
                for (key, tensor) in &mut tensors {
                    if key.ends_with(['1', '3', '5', '7', '9']) {
                        *tensor = mlx::ops::cast::astype(tensor, mlx::Dtype::Uint32).unwrap();
                    }
                }
                std::fs::write(&path, &bytes[..bytes.len() / 3]).unwrap();
                eval_weights_in_chunks(&tensors, &LoadObserver::new(), chunk)
                    .expect_err("two thirds of the file are gone");
                std::fs::write(&path, &bytes).unwrap();

                // What another model's request on this thread would run.
                for _ in 0..3 {
                    let zeros = Array::zeros([4], mlx::Dtype::Float32).unwrap();
                    if mlx::transforms::eval(&[&(&zeros + &zeros)]).is_err() {
                        leaked.push(round);
                    }
                }
                let tensors = load_safetensors(&fixture.0).unwrap();
                if eval_weights_in_chunks(&tensors, &LoadObserver::new(), chunk).is_err() {
                    leaked.push(round);
                }
            }
            assert!(leaked.is_empty(), "failed rounds {leaked:?}");
        }

        #[test]
        #[serial(mlx_metal)]
        fn cancel_after_the_reads_stops_model_construction() {
            let fixture = fixture();
            let observer = LoadObserver::new();
            let loader =
                Loader::open_impl_with_chunk(&fixture.0, text_mode(), &observer, TENSOR_BYTES)
                    .unwrap();
            let key = "model.layers.0.mlp.weight";
            loader.tensor(key).unwrap();
            observer.cancel();
            let error = loader.tensor(key).expect_err("the load was cancelled");
            assert!(is_load_cancelled(&error), "{error:#}");
            assert!(loader.cancelled().check().is_err());
        }

        #[test]
        #[serial(mlx_metal)]
        fn chunk_size_zero_evaluates_once() {
            let fixture = fixture();
            let observer = LoadObserver::new();
            let loader =
                Loader::open_impl_with_chunk(&fixture.0, text_mode(), &observer, 0).unwrap();

            let total = loader.loaded_tensor_bytes() as u64;
            assert_eq!(total, TENSOR_BYTES * TENSOR_COUNT as u64);
            assert_eq!(observer.progress_log(), vec![total]);
        }
    }
}
