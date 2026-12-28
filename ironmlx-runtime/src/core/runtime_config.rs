//! Model registry, resolved execution configuration and resource policies.
//! These types have no HTTP, network listener or command-line dependency.

use crate::core::prompt_lookup::PromptLookupConfig;
use crate::core::scheduler_autotune::SchedulerAutotuneRuntimeProfile;
use crate::core::scheduler_resolution::SchedulerProfileKind;
use anyhow::{bail, Context, Result};
use ironmlx_lm::models::ModelArchitecture;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Duration;
use {
    crate::core::cache::ActiveKvOffloadConfig, crate::core::cache::PagedPrefixCacheConfig,
    crate::core::cache::PrefixLruCacheConfig,
    ironmlx_lm::core::cache::turboquant_kv::TurboQuantKVBits,
};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub repetition_penalty: Option<f32>,
}

impl SamplingDefaults {
    pub fn merge_with_override(self, override_defaults: Self) -> Self {
        Self {
            temperature: override_defaults.temperature.or(self.temperature),
            top_p: override_defaults.top_p.or(self.top_p),
            top_k: override_defaults.top_k.or(self.top_k),
            repetition_penalty: override_defaults
                .repetition_penalty
                .or(self.repetition_penalty),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineLoadPolicy {
    Preload,
    #[default]
    Lazy,
    Disabled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineModelManifest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<super::audio_execution::AudioModelResources>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<ironmlx_decision::DecisionSettings>,
    pub id: String,
    pub path: PathBuf,
    #[serde(default)]
    pub load_policy: EngineLoadPolicy,
    #[serde(default)]
    pub default: bool,
    #[serde(default)]
    pub scheduler_profile: Option<PathBuf>,
    #[serde(default)]
    pub mtp_model_dir: Option<PathBuf>,
    #[serde(default)]
    pub mtp_draft_tokens: Option<usize>,
    #[serde(default)]
    pub prompt_lookup: Option<PromptLookupConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_table: Option<ironmlx_lm::core::residency::NgramTableMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_precision: Option<ironmlx_lm::core::residency::KvPrecision>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnginePoolManifest {
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub max_loaded_models: Option<usize>,
    pub models: Vec<EngineModelManifest>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineRegistryError {
    EmptyModelId,
    DuplicateModelId {
        id: String,
    },
    EmptyManifest,
    NoEnabledModels,
    InvalidMaxLoadedModels,
    PreloadCapacityExceeded {
        preload_count: usize,
        max_loaded_models: usize,
    },
    UnknownModel {
        id: String,
    },
    ModelDisabled {
        id: String,
    },
    AmbiguousDefault,
    DuplicateDefaultModels {
        first: String,
        second: String,
    },
    ConflictingDefaultModels {
        top_level: String,
        model: String,
    },
}

impl std::fmt::Display for EngineRegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyModelId => write!(f, "engine model id must not be empty"),
            Self::DuplicateModelId { id } => write!(f, "duplicate engine model id `{id}`"),
            Self::EmptyManifest => write!(f, "engine pool manifest must contain at least one model"),
            Self::NoEnabledModels => write!(
                f,
                "engine pool manifest must contain at least one enabled model"
            ),
            Self::InvalidMaxLoadedModels => {
                write!(f, "engine pool max_loaded_models must be >= 1")
            }
            Self::PreloadCapacityExceeded {
                preload_count,
                max_loaded_models,
            } => write!(
                f,
                "engine pool preload model count ({preload_count}) exceeds max_loaded_models ({max_loaded_models})"
            ),
            Self::UnknownModel { id } => write!(f, "unknown engine model `{id}`"),
            Self::ModelDisabled { id } => write!(f, "engine model `{id}` is disabled"),
            Self::AmbiguousDefault => {
                write!(f, "request model is required when multiple models are enabled")
            }
            Self::DuplicateDefaultModels { first, second } => write!(
                f,
                "engine pool manifest declares multiple default models: `{first}` and `{second}`"
            ),
            Self::ConflictingDefaultModels { top_level, model } => write!(
                f,
                "engine pool manifest default_model `{top_level}` conflicts with model default `{model}`"
            ),
        }
    }
}

impl std::error::Error for EngineRegistryError {}

#[derive(Debug, Clone)]
pub struct EngineRegistry {
    models: Vec<EngineModelManifest>,
    index: HashMap<String, usize>,
    default_model: Option<String>,
    max_loaded_models: Option<usize>,
}

impl EngineRegistry {
    pub fn new(manifest: EnginePoolManifest) -> Result<Self, EngineRegistryError> {
        if manifest.models.is_empty() {
            return Err(EngineRegistryError::EmptyManifest);
        }
        if manifest.max_loaded_models == Some(0) {
            return Err(EngineRegistryError::InvalidMaxLoadedModels);
        }

        let mut index = HashMap::with_capacity(manifest.models.len());
        let mut seen = HashSet::with_capacity(manifest.models.len());
        let mut model_default: Option<String> = None;
        for (idx, model) in manifest.models.iter().enumerate() {
            if model.id.is_empty() {
                return Err(EngineRegistryError::EmptyModelId);
            }
            if !seen.insert(model.id.clone()) {
                return Err(EngineRegistryError::DuplicateModelId {
                    id: model.id.clone(),
                });
            }
            index.insert(model.id.clone(), idx);
            if model.default {
                match model_default.as_ref() {
                    Some(first) => {
                        return Err(EngineRegistryError::DuplicateDefaultModels {
                            first: first.clone(),
                            second: model.id.clone(),
                        });
                    }
                    None => model_default = Some(model.id.clone()),
                }
            }
        }

        let enabled_count = manifest
            .models
            .iter()
            .filter(|model| model.load_policy != EngineLoadPolicy::Disabled)
            .count();
        if enabled_count == 0 {
            return Err(EngineRegistryError::NoEnabledModels);
        }
        if let Some(max_loaded_models) = manifest.max_loaded_models {
            let preload_count = manifest
                .models
                .iter()
                .filter(|model| model.load_policy == EngineLoadPolicy::Preload)
                .count();
            if preload_count > max_loaded_models {
                return Err(EngineRegistryError::PreloadCapacityExceeded {
                    preload_count,
                    max_loaded_models,
                });
            }
        }

        if let Some(default_model) = manifest.default_model.as_ref() {
            match index.get(default_model) {
                Some(idx) if manifest.models[*idx].load_policy == EngineLoadPolicy::Disabled => {
                    return Err(EngineRegistryError::ModelDisabled {
                        id: default_model.clone(),
                    });
                }
                Some(_) => {}
                None => {
                    return Err(EngineRegistryError::UnknownModel {
                        id: default_model.clone(),
                    });
                }
            }
        }

        let default_model = match (manifest.default_model, model_default) {
            (Some(top_level), Some(model)) if top_level != model => {
                return Err(EngineRegistryError::ConflictingDefaultModels { top_level, model });
            }
            (Some(top_level), _) => Some(top_level),
            (None, model_default) => model_default,
        };

        Ok(Self {
            models: manifest.models,
            index,
            default_model,
            max_loaded_models: manifest.max_loaded_models,
        })
    }

    pub fn empty(max_loaded_models: Option<usize>) -> Result<Self, EngineRegistryError> {
        if max_loaded_models == Some(0) {
            return Err(EngineRegistryError::InvalidMaxLoadedModels);
        }
        Ok(Self {
            models: Vec::new(),
            index: HashMap::new(),
            default_model: None,
            max_loaded_models,
        })
    }

    pub fn upsert_model(
        &mut self,
        mut model: EngineModelManifest,
        set_default: bool,
    ) -> Result<(), EngineRegistryError> {
        if model.id.is_empty() {
            return Err(EngineRegistryError::EmptyModelId);
        }
        let was_current_default = self.default_model.as_deref() == Some(model.id.as_str());
        let becomes_default = set_default || self.default_model.is_none() || was_current_default;
        model.default = becomes_default;
        if becomes_default {
            for existing in &mut self.models {
                existing.default = false;
            }
        }
        match self.index.get(&model.id).copied() {
            Some(idx) => {
                self.models[idx] = model.clone();
            }
            None => {
                let idx = self.models.len();
                self.index.insert(model.id.clone(), idx);
                self.models.push(model.clone());
            }
        }
        if becomes_default {
            self.default_model = Some(model.id);
        }
        Ok(())
    }

    pub fn remove_model(&mut self, id: &str) -> bool {
        let Some(idx) = self.index.remove(id) else {
            return false;
        };
        self.models.remove(idx);
        self.index.clear();
        for (idx, model) in self.models.iter().enumerate() {
            self.index.insert(model.id.clone(), idx);
        }
        if self.default_model.as_deref() == Some(id) {
            self.default_model = self.servable_models().first().map(|model| model.id.clone());
        }
        true
    }

    pub fn set_default_model(&mut self, id: &str) -> Result<(), EngineRegistryError> {
        let Some(model) = self.model(id) else {
            return Err(EngineRegistryError::UnknownModel { id: id.to_string() });
        };
        if model.load_policy == EngineLoadPolicy::Disabled {
            return Err(EngineRegistryError::ModelDisabled { id: id.to_string() });
        }
        for model in &mut self.models {
            model.default = model.id == id;
        }
        self.default_model = Some(id.to_string());
        Ok(())
    }

    pub(crate) fn restore_default_model(
        &mut self,
        default_model: Option<String>,
    ) -> Result<(), EngineRegistryError> {
        match default_model {
            Some(id) if self.model(&id).is_some() => self.set_default_model(&id),
            Some(_) | None => {
                for model in &mut self.models {
                    model.default = false;
                }
                self.default_model = None;
                Ok(())
            }
        }
    }

    pub fn resolve_model_id(&self, requested: Option<&str>) -> Result<&str, EngineRegistryError> {
        if let Some(requested) = requested.filter(|value| !value.is_empty()) {
            let Some(model) = self.model(requested) else {
                return Err(EngineRegistryError::UnknownModel {
                    id: requested.to_string(),
                });
            };
            if model.load_policy == EngineLoadPolicy::Disabled {
                return Err(EngineRegistryError::ModelDisabled {
                    id: requested.to_string(),
                });
            }
            return Ok(model.id.as_str());
        }

        if let Some(default_model) = self.default_model.as_deref() {
            return Ok(default_model);
        }

        let enabled = self.servable_models();
        let mut enabled = enabled.iter();
        let Some(model) = enabled.next() else {
            return Err(EngineRegistryError::AmbiguousDefault);
        };
        if enabled.next().is_none() {
            Ok(model.id.as_str())
        } else {
            Err(EngineRegistryError::AmbiguousDefault)
        }
    }

    pub fn servable_models(&self) -> Vec<&EngineModelManifest> {
        self.models
            .iter()
            .filter(|model| model.load_policy != EngineLoadPolicy::Disabled)
            .collect()
    }

    pub fn servable_models_owned(&self) -> Vec<EngineModelManifest> {
        self.models
            .iter()
            .filter(|model| model.load_policy != EngineLoadPolicy::Disabled)
            .cloned()
            .collect()
    }

    pub fn model(&self, id: &str) -> Option<&EngineModelManifest> {
        self.index.get(id).map(|idx| &self.models[*idx])
    }

    pub fn models(&self) -> &[EngineModelManifest] {
        &self.models
    }

    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    pub fn max_loaded_models(&self) -> Option<usize> {
        self.max_loaded_models
    }
}

#[derive(Debug, Clone)]
pub struct EngineMtpSettings {
    pub model_dir: PathBuf,
    pub draft_tokens: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct EngineModelConfig {
    pub audio: Option<super::audio_execution::AudioModelResources>,
    pub decision: Option<ironmlx_decision::DecisionSettings>,
    pub id: String,
    pub path: PathBuf,
    pub load_policy: EngineLoadPolicy,
    pub default: bool,
    pub pinned: bool,
    pub scheduler_runtime_profile: Option<SchedulerAutotuneRuntimeProfile>,
    /// Whether `scheduler_runtime_profile` is the default configuration or a
    /// dedicated profile; absent for runtimes without a causal scheduler.
    pub scheduler_profile_kind: Option<SchedulerProfileKind>,
    pub mtp: Option<EngineMtpSettings>,
    pub prompt_lookup: Option<PromptLookupConfig>,
    /// How to hold the model's n-gram embedding table, for a model that has
    /// one; None uses the model's own default.
    pub ngram_table: Option<ironmlx_lm::core::residency::NgramTableMode>,
    /// The precision of its keys and values, for a model that offers a
    /// choice; None uses the start's default.
    pub kv_precision: Option<ironmlx_lm::core::residency::KvPrecision>,
    pub sampling_defaults: SamplingDefaults,
    /// Used by Chat Completions and Responses requests that omit their output budget.
    pub default_max_output_tokens: Option<usize>,
    pub capabilities: EngineModelCapabilities,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineModelCapabilities {
    pub runtime_kind: &'static str,
    pub supports_streaming: bool,
    pub supports_vision: bool,
    pub supports_audio: bool,
    pub supports_mtp: bool,
    pub supports_prompt_lookup: bool,
    pub supports_speculative_decoding: bool,
    pub supports_kv_cache: bool,
    pub supported_sampling_parameters: &'static [&'static str],
    /// Most requests the model's MTP decodes together, when it declares a
    /// limit; a per-model concurrency above it is refused with MTP on.
    pub mtp_batch_limit: Option<usize>,
}

impl EngineModelCapabilities {
    pub fn separation() -> Self {
        Self {
            runtime_kind: "audio_separation",
            ..Self::alignment()
        }
    }

    pub fn diarization() -> Self {
        Self {
            runtime_kind: "diarization",
            ..Self::asr()
        }
    }

    pub fn alignment() -> Self {
        Self {
            runtime_kind: "alignment",
            supports_streaming: false,
            ..Self::asr()
        }
    }

    pub fn asr() -> Self {
        Self {
            runtime_kind: "asr",
            supports_audio: true,
            supports_streaming: true,
            ..Self::audio()
        }
    }
    pub fn image_generation() -> Self {
        Self {
            runtime_kind: "image_generation",
            supports_streaming: false,
            supports_vision: false,
            supports_audio: false,
            supports_mtp: false,
            supports_prompt_lookup: false,
            supports_speculative_decoding: false,
            supports_kv_cache: false,
            supported_sampling_parameters: &["seed", "size", "inference_steps"],
            mtp_batch_limit: None,
        }
    }

    pub fn embedding() -> Self {
        Self {
            runtime_kind: "embedding",
            supports_streaming: false,
            ..Self::audio()
        }
    }

    pub fn decision() -> Self {
        Self {
            runtime_kind: "decision",
            supports_streaming: false,
            ..Self::audio()
        }
    }

    pub fn audio() -> Self {
        Self {
            runtime_kind: "tts",
            supports_streaming: true,
            supports_vision: false,
            supports_audio: false,
            supports_mtp: false,
            supports_prompt_lookup: false,
            supports_speculative_decoding: false,
            supports_kv_cache: false,
            supported_sampling_parameters: &[],
            mtp_batch_limit: None,
        }
    }

    pub fn for_architecture(
        architecture: ModelArchitecture,
        supports_vision: bool,
    ) -> EngineModelCapabilities {
        let is_diffusion = architecture == ModelArchitecture::DiffusionGemma;
        let supports_mtp = matches!(
            architecture,
            ModelArchitecture::Qwen35Dense
                | ModelArchitecture::Qwen35Moe
                | ModelArchitecture::Gemma4
        );
        EngineModelCapabilities {
            runtime_kind: if is_diffusion {
                "block_diffusion"
            } else {
                "causal"
            },
            supports_streaming: true,
            supports_vision,
            supports_audio: false,
            supports_mtp,
            supports_prompt_lookup: architecture.supports_prompt_lookup(),
            supports_speculative_decoding: supports_mtp
                || architecture == ModelArchitecture::Qwen38FlashNext,
            supports_kv_cache: !is_diffusion,
            supported_sampling_parameters: if is_diffusion {
                &["max_tokens", "temperature", "seed"]
            } else {
                &[
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "repetition_penalty",
                    "seed",
                ]
            },
            mtp_batch_limit: None,
        }
    }
}

impl EngineModelConfig {
    pub(crate) fn manifest_view(&self) -> EngineModelManifest {
        EngineModelManifest {
            audio: self.audio.clone(),
            decision: self.decision,
            id: self.id.clone(),
            path: self.path.clone(),
            load_policy: self.load_policy,
            default: self.default,
            scheduler_profile: None,
            mtp_model_dir: self.mtp.as_ref().map(|mtp| mtp.model_dir.clone()),
            mtp_draft_tokens: self.mtp.as_ref().and_then(|mtp| mtp.draft_tokens),
            prompt_lookup: self.prompt_lookup,
            ngram_table: self.ngram_table,
            kv_precision: self.kv_precision,
        }
    }

    pub(crate) fn storage(&self) -> crate::core::flash_load::StorageChoices {
        crate::core::flash_load::StorageChoices {
            ngram_table: self.ngram_table,
            kv_precision: self.kv_precision,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EnginePoolConfig {
    pub default_model: Option<String>,
    pub max_loaded_models: Option<usize>,
    pub models: Vec<EngineModelConfig>,
}

impl EnginePoolConfig {
    pub(crate) fn registry_manifest(&self) -> EnginePoolManifest {
        EnginePoolManifest {
            default_model: self.default_model.clone(),
            max_loaded_models: self.max_loaded_models,
            models: self
                .models
                .iter()
                .map(EngineModelConfig::manifest_view)
                .collect(),
        }
    }

    pub(crate) fn validate_enabled_model_architectures(&self) -> Result<()> {
        for model in &self.models {
            validate_engine_model_config(model)?;
            if matches!(
                model.capabilities.runtime_kind,
                "embedding" | "asr" | "alignment" | "diarization" | "audio_separation"
            ) && self.default_model.as_deref() == Some(model.id.as_str())
            {
                bail!(
                    "{} models cannot be the default generation model",
                    model.capabilities.runtime_kind
                );
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_engine_model_config(model: &EngineModelConfig) -> Result<()> {
    if matches!(
        model.capabilities.runtime_kind,
        "asr" | "alignment" | "diarization" | "audio_separation"
    ) {
        if model.load_policy == EngineLoadPolicy::Disabled {
            return Ok(());
        }
        let role = if model.capabilities.runtime_kind == "audio_separation" {
            ironmlx_audio::bandit::preflight_model_metadata(&model.path)?.artifact_role
        } else if model.capabilities.runtime_kind == "diarization" {
            ironmlx_audio::diarization::preflight_model_metadata(&model.path)?.artifact_role
        } else {
            ironmlx_audio::qwen3_asr::preflight_model_metadata(&model.path)?.artifact_role
        };
        let expected = if role == "audio_separation" {
            EngineModelCapabilities::separation()
        } else if role == "diarization" {
            EngineModelCapabilities::diarization()
        } else if role == "alignment" {
            EngineModelCapabilities::alignment()
        } else {
            EngineModelCapabilities::asr()
        };
        if model.capabilities != expected
            || model.default
            || model.audio.is_some()
            || model.decision.is_some()
            || model.scheduler_runtime_profile.is_some()
            || model.mtp.is_some()
            || model.prompt_lookup.is_some()
            || model.default_max_output_tokens.is_some()
            || model.sampling_defaults != SamplingDefaults::default()
        {
            bail!("Audio input models do not accept TTS, decision or generation settings");
        }
        return Ok(());
    }
    if let Some(settings) = model.decision {
        settings.validate()?;
        if model.capabilities.runtime_kind != "decision" {
            bail!("decision settings require a decision model");
        }
    }
    if model.default_max_output_tokens == Some(0) {
        bail!("default_max_output_tokens must be greater than zero");
    }
    if model.load_policy == EngineLoadPolicy::Disabled {
        return Ok(());
    }
    if let Some(audio) = &model.audio {
        audio.execution.validate_for_sample_rate(
            if super::audio_execution::is_breeze(&model.path)? {
                24000
            } else {
                22050
            },
        )?;
        if model.mtp.is_some()
            || model.prompt_lookup.is_some()
            || model.scheduler_runtime_profile.is_some()
            || model.sampling_defaults != SamplingDefaults::default()
            || model.default_max_output_tokens.is_some()
        {
            bail!("audio models do not accept causal scheduler, MTP, PromptLookup or sampling overrides");
        }
        if model.capabilities != EngineModelCapabilities::audio() {
            bail!("audio model capability mismatch");
        }
        return Ok(());
    }
    if model.capabilities.runtime_kind == "embedding" {
        ironmlx_lm::core::loader::preflight_model_metadata(&model.path)?;
        let mut expected = EngineModelCapabilities::embedding();
        expected.supports_vision =
            ironmlx_lm::models::embedding_gemma2::checkpoint_supports_images(&model.path)?;
        expected.supports_audio =
            ironmlx_lm::models::embedding_gemma2::checkpoint_supports_audio(&model.path)?;
        if !ironmlx_lm::models::embedding_gemma2::is_checkpoint(&model.path)?
            || model.capabilities != expected
            || model.default
            || model.audio.is_some()
            || model.decision.is_some()
            || model.scheduler_runtime_profile.is_some()
            || model.mtp.is_some()
            || model.prompt_lookup.is_some()
            || model.default_max_output_tokens.is_some()
            || model.sampling_defaults != SamplingDefaults::default()
        {
            bail!("embedding models do not accept generation settings");
        }
        return Ok(());
    }
    if model.capabilities.runtime_kind == "decision" {
        if !ironmlx_decision::is_laya_checkpoint(&model.path)? {
            bail!("unsupported decision checkpoint");
        }
        if model.capabilities != EngineModelCapabilities::decision()
            || model.scheduler_runtime_profile.is_some()
            || model.mtp.is_some()
            || model.prompt_lookup.is_some()
            || model.default_max_output_tokens.is_some()
            || model.sampling_defaults != SamplingDefaults::default()
        {
            bail!("decision models do not accept generation settings");
        }
        return Ok(());
    }
    if model.capabilities.runtime_kind == "image_generation" {
        let metadata = ironmlx_image::preflight_model_metadata(&model.path)?;
        if metadata.model_type != "qwen_image_2_1"
            || model.capabilities != EngineModelCapabilities::image_generation()
            || model.scheduler_runtime_profile.is_some()
            || model.mtp.is_some()
            || model.prompt_lookup.is_some()
            || model.default_max_output_tokens.is_some()
            || model.sampling_defaults != SamplingDefaults::default()
        {
            bail!("Qwen Image 2.1 model capability or execution settings mismatch");
        }
        return Ok(());
    }
    let config_path = model.path.join("config.json");
    let raw = std::fs::read_to_string(&config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    let config: serde_json::Value =
        serde_json::from_str(&raw).with_context(|| format!("parsing {}", config_path.display()))?;
    let architecture = ModelArchitecture::from_config_value(&config).with_context(|| {
        format!(
            "engine model `{}` has unsupported architecture in {}",
            model.id,
            config_path.display()
        )
    })?;
    if let Some(prompt_lookup) = model.prompt_lookup {
        prompt_lookup.validate()?;
        if !architecture.supports_prompt_lookup() {
            bail!(
                "engine model `{}` configures PromptLookup for unsupported architecture `{}`; disable PromptLookup",
                model.id,
                architecture.model_type()
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct EnginePagedPrefixCacheSettings {
    pub save_mode: crate::core::cache::prefix_save::PrefixSaveMode,
    /// SSD store directory; `None` keeps prefixes in memory only.
    pub root: Option<PathBuf>,
    pub block_size: i32,
    pub max_pages: Option<i32>,
    pub max_disk_bytes: Option<usize>,
    pub disk_quota: Option<crate::core::cache::disk_quota::DiskQuota>,
}

#[derive(Debug, Clone)]
pub struct EngineRuntimeOptions {
    pub m1_profile: ironmlx_core::m1_profile::M1ProfileMode,
    pub kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    pub scheduler_autotune_report: bool,
    pub paged_prefix_cache: Option<EnginePagedPrefixCacheSettings>,
    pub prefix_lru_cache_max_bytes: Option<usize>,
    /// Cap on the pixels an input image is resized to (`None`: the default).
    pub max_image_pixels: Option<i32>,
    pub model_ttl: Option<Duration>,
    pub memory_limits: EnginePoolMemoryLimits,
    pub active_kv_offload: ActiveKvOffloadConfig,
    /// Whether loaded weights are kept GPU-resident.
    pub resident_weights: crate::core::resident_weights::ResidentWeightsMode,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EnginePoolMemoryLimits {
    pub total_memory_limit_bytes: Option<usize>,
    pub model_memory_limit_bytes: Option<usize>,
}

/// The launch's limit a load would pass, and what it was measured by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryLimitScope {
    /// `--memory-limit-model-gb`: the weights of all loaded models.
    Model,
    /// `--memory-limit-total-gb`: weights, KV cache and runtime overhead.
    Total,
}

/// What a load would add to a limit, next to what others already hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryDemand {
    pub needed_bytes: usize,
    pub in_use_bytes: usize,
    /// The model also runs in less, and not even that fits: `needed_bytes`
    /// is what it takes with nothing given up.
    pub adaptive: bool,
}

/// A load refused by one of the launch's memory limits.
#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "engine pool {} memory limit exceeded: model={model_id} needed={} in_use={} > limit={limit_bytes}",
    if *scope == MemoryLimitScope::Model { "model" } else { "total" },
    demand.needed_bytes,
    demand.in_use_bytes
)]
pub struct MemoryLimitExceeded {
    pub scope: MemoryLimitScope,
    pub model_id: String,
    pub demand: MemoryDemand,
    pub limit_bytes: usize,
}

impl MemoryLimitExceeded {
    /// Which limit refused the load, by how much, and what helps. The
    /// Dashboard reads the amounts back to say it in its language.
    pub fn user_message(&self) -> String {
        // What others hold is no part of the reason when the model is over
        // the limit by itself; it may then not even have been counted.
        let alone = self.demand.in_use_bytes == 0
            || (!self.demand.adaptive && self.demand.needed_bytes > self.limit_bytes);
        // Limits are set in GiB, which the settings call GB. Amounts round
        // up, so that they never read as fitting.
        let gb = |bytes: usize| (bytes as f64 / (1u64 << 30) as f64 * 10.0).ceil() / 10.0;
        let (name, needs, others, covers) = match self.scope {
            MemoryLimitScope::Model => (
                "Model memory limit",
                "this model's weights need",
                "the weights of loaded models take",
                "It counts model weights only, not KV cache or runtime overhead.",
            ),
            MemoryLimitScope::Total => (
                "Total memory limit",
                "this model needs",
                "loaded models and the runtime take",
                "It counts weights, KV cache and runtime overhead.",
            ),
        };
        let mut help = Vec::new();
        if !alone {
            help.push("unload a loaded model".to_owned());
        }
        if self.demand.adaptive && self.scope == MemoryLimitScope::Total {
            help.push("lower this model's context or concurrent requests".to_owned());
        }
        help.push(format!("raise the \"{name}\" setting (or set it to Auto)"));
        let last = help.pop().expect("one way out at least");
        let help = if help.is_empty() {
            last
        } else {
            format!("{}, or {last}", help.join(", "))
        };
        let mut chars = help.chars();
        let help: String = chars
            .next()
            .map(|first| first.to_uppercase().chain(chars).collect())
            .unwrap_or_default();
        let beside = if alone {
            String::new()
        } else {
            format!(" {others} {:.1} GB,", gb(self.demand.in_use_bytes))
        };
        format!(
            "{name} reached: {needs} {}{:.1} GB,{beside} and the limit is {:.1} GB. {covers} {help}, then try again.",
            if self.demand.adaptive { "up to " } else { "" },
            gb(self.demand.needed_bytes),
            self.limit_bytes as f64 / (1u64 << 30) as f64,
        )
    }

    /// The same for a model that `serve` starts with: nothing else is loaded,
    /// and the ways out are launch options.
    pub fn startup_message(&self) -> String {
        let gb = |bytes: usize| (bytes as f64 / (1u64 << 30) as f64 * 10.0).ceil() / 10.0;
        let (name, flag, needs, covers, less) = match self.scope {
            MemoryLimitScope::Model => (
                "Model memory limit",
                "--memory-limit-model-gb",
                "this model's weights need",
                "It counts model weights only, not KV cache or runtime overhead.",
                "Raise",
            ),
            MemoryLimitScope::Total => (
                "Total memory limit",
                "--memory-limit-total-gb",
                "this model needs",
                "It counts weights, KV cache and runtime overhead.",
                // Only an adaptive load was measured with its context.
                if self.demand.adaptive {
                    "Lower --max-cache-cap or --max-sequences, or raise"
                } else {
                    "Raise"
                },
            ),
        };
        format!(
            "{name} reached: {needs} {}{:.1} GB, and {flag} allows {:.1} GB. {covers} {less} {flag} (or leave it out), then try again.",
            if self.demand.adaptive { "up to " } else { "" },
            gb(self.demand.needed_bytes),
            self.limit_bytes as f64 / (1u64 << 30) as f64,
        )
    }
}

impl EnginePoolMemoryLimits {
    /// Refuse a load whose weights, beside those loaded, pass the model limit.
    pub fn check_model_memory_limit(&self, model_id: &str, demand: MemoryDemand) -> Result<()> {
        Self::check(
            MemoryLimitScope::Model,
            self.model_memory_limit_bytes,
            model_id,
            demand,
        )
    }

    /// Refuse a load that, beside all that is in memory, passes the total limit.
    pub fn check_total_memory_limit(&self, model_id: &str, demand: MemoryDemand) -> Result<()> {
        Self::check(
            MemoryLimitScope::Total,
            self.total_memory_limit_bytes,
            model_id,
            demand,
        )
    }

    fn check(
        scope: MemoryLimitScope,
        limit: Option<usize>,
        model_id: &str,
        demand: MemoryDemand,
    ) -> Result<()> {
        match limit {
            Some(limit_bytes)
                if demand.needed_bytes.saturating_add(demand.in_use_bytes) > limit_bytes =>
            {
                Err(MemoryLimitExceeded {
                    scope,
                    model_id: model_id.to_owned(),
                    demand,
                    limit_bytes,
                }
                .into())
            }
            _ => Ok(()),
        }
    }
}

impl EngineRuntimeOptions {
    pub(crate) fn paged_prefix_cache_config(
        &self,
        model_id: &str,
        scheduler_config: crate::core::scheduler_autotune::SchedulerAutotuneProfileConfig,
    ) -> Result<Option<PagedPrefixCacheConfig>> {
        let Some(settings) = self.paged_prefix_cache.as_ref() else {
            return Ok(None);
        };
        let max_pages = match settings.max_pages {
            Some(max_pages) => max_pages,
            None => {
                let tokens = scheduler_config
                    .max_cache_cap
                    .saturating_mul(scheduler_config.b_max);
                let pages = tokens.div_ceil(settings.block_size as usize).max(1);
                i32::try_from(pages).context("derived paged prefix cache max_pages exceeds i32")?
            }
        };
        match settings.root.as_ref() {
            Some(root) => PagedPrefixCacheConfig::new_with_max_disk_bytes(
                root,
                model_id.to_string(),
                settings.block_size,
                max_pages,
                settings.max_disk_bytes,
            ),
            None => PagedPrefixCacheConfig::memory_only(
                model_id.to_string(),
                settings.block_size,
                max_pages,
            ),
        }
        .map(|mut config| {
            config.disk_quota = settings.disk_quota.clone();
            Some(config.with_save_mode(settings.save_mode))
        })
    }

    pub(crate) fn prefix_lru_cache_config(
        &self,
        paged_prefix_cache: Option<&PagedPrefixCacheConfig>,
    ) -> Result<Option<PrefixLruCacheConfig>> {
        let Some(max_bytes) = self.prefix_lru_cache_max_bytes else {
            return Ok(None);
        };
        if paged_prefix_cache.is_none() {
            bail!("prefix LRU cache requires paged prefix cache");
        }
        PrefixLruCacheConfig::new(max_bytes).map(Some)
    }
}

#[cfg(test)]
mod flash_capability_tests {
    use super::*;
    #[test]
    fn flash_model_management_exposes_qualified_images_and_dflash_without_legacy_modes() {
        let vl =
            EngineModelCapabilities::for_architecture(ModelArchitecture::Qwen38FlashNext, true);
        assert!(vl.supports_vision && vl.supports_streaming && vl.supports_speculative_decoding);
        assert!(!vl.supports_audio && !vl.supports_mtp && !vl.supports_prompt_lookup);
        let text =
            EngineModelCapabilities::for_architecture(ModelArchitecture::Qwen38FlashNext, false);
        assert!(!text.supports_vision);
    }
}
