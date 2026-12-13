//! Runtime profile identity from native model and execution options.

use crate::core::scheduler_autotune::{
    SchedulerActiveKvContext, SchedulerAutotuneRuntimeContext, SchedulerExecutionModel,
    SchedulerKvQuantization, SchedulerPrefixCacheContext, SchedulerSpeculativeContext,
    SchedulerSpeculativeMode, SchedulerWeightQuantizationContext,
};
use crate::Result;
use anyhow::{bail, Context};
use ironmlx_lm::models::ModelArchitecture;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
const FINGERPRINT_SAMPLE_BYTES: usize = 4096;
pub struct SchedulerProfileContextOptions<'a> {
    pub mtp_model_dir: Option<&'a Path>,
    pub mtp_draft_tokens: Option<usize>,
    pub prompt_lookup: Option<crate::core::prompt_lookup::PromptLookupConfig>,
    pub kv_quantization: SchedulerKvQuantization,
    pub paged_prefix_cache_enabled: bool,
    pub paged_prefix_cache_block_size: i32,
    pub paged_prefix_cache_max_pages: Option<i32>,
    pub prefix_lru_cache_max_bytes: Option<usize>,
    pub ssd_prefix_cache_max_bytes: Option<usize>,
    pub active_kv_offload: bool,
    pub logical_kv_cap_tokens: usize,
    pub memory_limit_total_bytes: Option<usize>,
    pub memory_limit_model_bytes: Option<usize>,
    /// The n-gram table mode asked for; `None` follows the model's default.
    pub ngram_table: Option<ironmlx_lm::core::residency::NgramTableMode>,
}

pub fn build_scheduler_runtime_context(
    model_dir: &Path,
    mut options: SchedulerProfileContextOptions<'_>,
) -> Result<SchedulerAutotuneRuntimeContext> {
    let config_path = model_dir.join("config.json");
    let config_bytes = std::fs::read(&config_path)
        .with_context(|| format!("reading {}", config_path.display()))?;
    let config: serde_json::Value = serde_json::from_slice(&config_bytes)
        .with_context(|| format!("parsing {}", config_path.display()))?;
    let architecture = ModelArchitecture::from_config_value(&config)?;
    if architecture.uses_flash_graph() {
        options.kv_quantization = SchedulerKvQuantization::None;
        options.active_kv_offload = false;
        options.paged_prefix_cache_enabled = false;
        options.prefix_lru_cache_max_bytes = None;
        options.ssd_prefix_cache_max_bytes = None;
    }
    let model_revision_fingerprint = model_fingerprint(model_dir, &config_bytes)?;
    let ngram_table = crate::core::flash_load::resident_component_options(model_dir)?
        .into_iter()
        .find(|option| option.id == ironmlx_lm::core::residency::NGRAM_TABLE_COMPONENT_ID)
        .map(|option| options.ngram_table.unwrap_or(option.default));
    let weight_quantization = weight_quantization_context(model_dir, &config)?;

    let speculative = match (options.mtp_model_dir, options.prompt_lookup) {
        (Some(mtp_model_dir), prompt_lookup) => {
            if !mtp_model_dir.is_dir() {
                bail!(
                    "MTP model path must point to a local directory: {}",
                    mtp_model_dir.display()
                );
            }
            let mode = match (architecture, prompt_lookup.is_some()) {
                (
                    ModelArchitecture::Qwen35Dense
                    | ModelArchitecture::Qwen35Moe
                    | ModelArchitecture::Qwen4Moe,
                    false,
                ) => SchedulerSpeculativeMode::QwenMtp,
                (ModelArchitecture::Qwen35Dense | ModelArchitecture::Qwen35Moe, true) => {
                    SchedulerSpeculativeMode::QwenMtpPromptLookup
                }
                (ModelArchitecture::Gemma4, false) => SchedulerSpeculativeMode::Gemma4Drafter,
                (ModelArchitecture::Gemma4, true) => {
                    SchedulerSpeculativeMode::Gemma4DrafterPromptLookup
                }
                (ModelArchitecture::Inkling2, false) => SchedulerSpeculativeMode::InklingDspark,
                _ => bail!("scheduler profile does not support this MTP configuration"),
            };
            let draft_config =
                std::fs::read(mtp_model_dir.join("config.json")).with_context(|| {
                    format!("reading {}", mtp_model_dir.join("config.json").display())
                })?;
            let neural_fingerprint = model_fingerprint(mtp_model_dir, &draft_config)?;
            let source_fingerprint = prompt_lookup.map_or(neural_fingerprint.clone(), |config| {
                format!(
                    "neural={neural_fingerprint};lookup=min={};max={};draft={};history={};entries={};cross_request={}",
                    config.min_ngram,
                    config.max_ngram,
                    config.max_draft_tokens,
                    config.history_window_tokens,
                    config.max_index_entries,
                    config.cross_request
                )
            });
            let draft_tokens = if mode == SchedulerSpeculativeMode::InklingDspark {
                crate::core::model_validation::resolve_inkling_dspark_block(
                    &config,
                    options.mtp_draft_tokens,
                )? - 1
            } else {
                crate::core::speculative::resolve_mtp_draft_tokens(
                    &config,
                    options
                        .mtp_draft_tokens
                        .map(crate::core::speculative::MtpDraftTokensArg::Explicit)
                        .unwrap_or(crate::core::speculative::MtpDraftTokensArg::Omitted),
                )
            };
            SchedulerSpeculativeContext {
                mode,
                source_fingerprint: Some(source_fingerprint),
                draft_tokens: Some(draft_tokens),
            }
        }
        (None, Some(config)) => SchedulerSpeculativeContext {
            mode: SchedulerSpeculativeMode::PromptLookup,
            source_fingerprint: Some(format!(
                "min={};max={};draft={};history={};entries={};cross_request={}",
                config.min_ngram,
                config.max_ngram,
                config.max_draft_tokens,
                config.history_window_tokens,
                config.max_index_entries,
                config.cross_request
            )),
            draft_tokens: Some(config.max_draft_tokens),
        },
        (None, None) => SchedulerSpeculativeContext {
            mode: SchedulerSpeculativeMode::Disabled,
            source_fingerprint: None,
            draft_tokens: None,
        },
    };

    let block_size = usize::try_from(options.paged_prefix_cache_block_size)
        .context("paged prefix cache block size must be positive")?;
    let resident_cap_tokens = if options.active_kv_offload && options.paged_prefix_cache_enabled {
        let hot_window_pages =
            usize::try_from(crate::core::scheduler::default_active_kv_hot_window_pages(
                options.paged_prefix_cache_block_size,
            ))
            .context("active KV hot window pages must be positive")?;
        Some(
            hot_window_pages
                .saturating_mul(block_size)
                .min(options.logical_kv_cap_tokens.max(1)),
        )
    } else {
        None
    };

    let prefix_cache = if options.paged_prefix_cache_enabled {
        SchedulerPrefixCacheContext {
            enabled: true,
            block_size: Some(block_size),
            max_pages: options
                .paged_prefix_cache_max_pages
                .map(usize::try_from)
                .transpose()
                .context("paged prefix cache max pages must be positive")?,
            lru_max_bytes: options.prefix_lru_cache_max_bytes,
            ssd_max_bytes: options.ssd_prefix_cache_max_bytes,
        }
    } else {
        SchedulerPrefixCacheContext {
            enabled: false,
            block_size: None,
            max_pages: None,
            lru_max_bytes: None,
            ssd_max_bytes: None,
        }
    };

    Ok(SchedulerAutotuneRuntimeContext {
        execution_model: SchedulerExecutionModel::RollingV1,
        model_architecture: architecture.model_type().to_string(),
        model_fingerprint: model_revision_fingerprint,
        weight_quantization,
        speculative,
        kv_quantization: options.kv_quantization,
        prefix_cache,
        active_kv: SchedulerActiveKvContext {
            enabled: options.active_kv_offload,
            resident_cap_tokens,
        },
        logical_kv_cap_tokens: options.logical_kv_cap_tokens,
        memory_limit_total_bytes: options.memory_limit_total_bytes,
        memory_limit_model_bytes: options.memory_limit_model_bytes,
        ngram_table,
    })
}

fn weight_quantization_context(
    model_dir: &Path,
    config: &serde_json::Value,
) -> Result<SchedulerWeightQuantizationContext> {
    let quantization = config
        .get("quantization")
        .or_else(|| config.get("quantization_config"));
    let optiq_path = model_dir.join("optiq_metadata.json");
    let optiq_bytes = optiq_path
        .exists()
        .then(|| std::fs::read(&optiq_path))
        .transpose()
        .with_context(|| format!("reading {}", optiq_path.display()))?;
    let mode = if ironmlx_lm::models::inkling2::is_oq_checkpoint(config) {
        "inkling2-oq".to_string()
    } else if optiq_bytes.is_some() {
        "optiq".to_string()
    } else if let Some(quantization) = quantization {
        quantization
            .get("mode")
            .or_else(|| quantization.get("method"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("affine")
            .to_string()
    } else {
        "bf16".to_string()
    };
    let mut fingerprint = StableHasher::new();
    fingerprint.update(mode.as_bytes());
    if let Some(quantization) = quantization {
        fingerprint.update(&serde_json::to_vec(quantization)?);
    }
    if let Some(optiq_bytes) = optiq_bytes {
        fingerprint.update(&optiq_bytes);
    }
    Ok(SchedulerWeightQuantizationContext {
        mode,
        fingerprint: fingerprint.finish(),
    })
}

fn model_fingerprint(model_dir: &Path, config_bytes: &[u8]) -> Result<String> {
    let mut hasher = StableHasher::new();
    hasher.update(config_bytes);
    let mut weight_files = std::fs::read_dir(model_dir)
        .with_context(|| format!("reading model directory {}", model_dir.display()))?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .collect::<Vec<_>>();
    weight_files.sort();
    if weight_files.is_empty() {
        hasher.update(b"no-safetensors");
    }
    for path in weight_files {
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .context("model weight file name must be UTF-8")?;
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("reading metadata for {}", path.display()))?
            .len();
        hasher.update(name.as_bytes());
        hasher.update(&len.to_le_bytes());
        let mut sample = vec![0_u8; FINGERPRINT_SAMPLE_BYTES.min(len as usize)];
        if !sample.is_empty() {
            file.read_exact(&mut sample)
                .with_context(|| format!("reading fingerprint head from {}", path.display()))?;
            hasher.update(&sample);
        }
        if len > FINGERPRINT_SAMPLE_BYTES as u64 {
            file.seek(SeekFrom::End(-(FINGERPRINT_SAMPLE_BYTES as i64)))
                .with_context(|| format!("seeking fingerprint tail in {}", path.display()))?;
            let mut tail = vec![0_u8; FINGERPRINT_SAMPLE_BYTES];
            file.read_exact(&mut tail)
                .with_context(|| format!("reading fingerprint tail from {}", path.display()))?;
            hasher.update(&tail);
        }
    }
    Ok(hasher.finish())
}

struct StableHasher(u64);

impl StableHasher {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }

    fn finish(self) -> String {
        format!("{:016x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{build_scheduler_runtime_context, SchedulerProfileContextOptions, StableHasher};
    use crate::core::scheduler_autotune::{SchedulerKvQuantization, SchedulerSpeculativeMode};

    #[test]
    fn stable_hasher_is_deterministic() {
        let mut left = StableHasher::new();
        left.update(b"model");
        let mut right = StableHasher::new();
        right.update(b"model");
        assert_eq!(left.finish(), right.finish());
    }

    #[test]
    fn runtime_context_captures_model_and_serving_factors() {
        let temp_dir = unique_temp_dir("scheduler-profile-context");
        let model_dir = temp_dir.join("model");
        let mtp_dir = temp_dir.join("mtp");
        create_model(
            &model_dir,
            r#"{"model_type":"qwen3_5","quantization":{"mode":"affine","bits":4}}"#,
            b"main-weights-v1",
        );
        create_model(&mtp_dir, r#"{"model_type":"qwen3_5_mtp"}"#, b"mtp-weights");

        let context = build_scheduler_runtime_context(
            &model_dir,
            SchedulerProfileContextOptions {
                mtp_model_dir: Some(&mtp_dir),
                mtp_draft_tokens: Some(3),
                prompt_lookup: None,
                kv_quantization: SchedulerKvQuantization::K3V4,
                paged_prefix_cache_enabled: true,
                paged_prefix_cache_block_size: 256,
                paged_prefix_cache_max_pages: Some(512),
                prefix_lru_cache_max_bytes: Some(1_048_576),
                ssd_prefix_cache_max_bytes: Some(8 * 1024 * 1024 * 1024),
                active_kv_offload: true,
                logical_kv_cap_tokens: 65_536,
                memory_limit_total_bytes: Some(96 * 1024 * 1024 * 1024),
                memory_limit_model_bytes: Some(64 * 1024 * 1024 * 1024),
                ngram_table: None,
            },
        )
        .expect("build runtime context");

        assert_eq!(context.model_architecture, "qwen3_5");
        assert_eq!(context.weight_quantization.mode, "affine");
        assert_eq!(context.speculative.mode, SchedulerSpeculativeMode::QwenMtp);
        assert_eq!(context.speculative.draft_tokens, Some(3));
        assert!(context.speculative.source_fingerprint.is_some());
        assert_eq!(context.kv_quantization, SchedulerKvQuantization::K3V4);
        assert_eq!(context.prefix_cache.block_size, Some(256));
        assert_eq!(context.prefix_cache.max_pages, Some(512));
        assert!(context.active_kv.enabled);
        assert!(context.active_kv.resident_cap_tokens.is_some());
        assert_eq!(context.logical_kv_cap_tokens, 65_536);
        assert_eq!(
            context.memory_limit_total_bytes,
            Some(96 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            context.memory_limit_model_bytes,
            Some(64 * 1024 * 1024 * 1024)
        );

        std::fs::write(model_dir.join("model.safetensors"), b"main-weights-v2")
            .expect("replace model weights");
        let changed = build_scheduler_runtime_context(
            &model_dir,
            SchedulerProfileContextOptions {
                mtp_model_dir: Some(&mtp_dir),
                mtp_draft_tokens: Some(3),
                prompt_lookup: None,
                kv_quantization: SchedulerKvQuantization::K3V4,
                paged_prefix_cache_enabled: true,
                paged_prefix_cache_block_size: 256,
                paged_prefix_cache_max_pages: Some(512),
                prefix_lru_cache_max_bytes: Some(1_048_576),
                ssd_prefix_cache_max_bytes: Some(8 * 1024 * 1024 * 1024),
                active_kv_offload: true,
                logical_kv_cap_tokens: 65_536,
                memory_limit_total_bytes: Some(96 * 1024 * 1024 * 1024),
                memory_limit_model_bytes: Some(64 * 1024 * 1024 * 1024),
                ngram_table: None,
            },
        )
        .expect("rebuild runtime context");
        assert_ne!(context.model_fingerprint, changed.model_fingerprint);

        let prefix_disabled = build_scheduler_runtime_context(
            &model_dir,
            SchedulerProfileContextOptions {
                mtp_model_dir: None,
                mtp_draft_tokens: None,
                prompt_lookup: None,
                kv_quantization: SchedulerKvQuantization::None,
                paged_prefix_cache_enabled: false,
                paged_prefix_cache_block_size: 256,
                paged_prefix_cache_max_pages: Some(512),
                prefix_lru_cache_max_bytes: None,
                ssd_prefix_cache_max_bytes: Some(8 * 1024 * 1024 * 1024),
                active_kv_offload: false,
                logical_kv_cap_tokens: 32_768,
                memory_limit_total_bytes: None,
                memory_limit_model_bytes: None,
                ngram_table: None,
            },
        )
        .expect("build prefix-disabled context");
        assert_eq!(
            prefix_disabled.prefix_cache,
            crate::core::scheduler_autotune::SchedulerPrefixCacheContext {
                enabled: false,
                block_size: None,
                max_pages: None,
                lru_max_bytes: None,
                ssd_max_bytes: None,
            }
        );

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    #[test]
    fn runtime_context_fingerprints_all_prompt_lookup_parameters() {
        let temp_dir = unique_temp_dir("scheduler-profile-prompt-lookup");
        let model_dir = temp_dir.join("model");
        create_model(
            &model_dir,
            r#"{"model_type":"qwen3_5"}"#,
            b"main-weights-v1",
        );
        let base = crate::core::prompt_lookup::PromptLookupConfig {
            min_ngram: 2,
            max_ngram: 4,
            max_draft_tokens: 4,
            history_window_tokens: 4096,
            max_index_entries: 8192,
            cross_request: false,
        };
        let build = |prompt_lookup| {
            build_scheduler_runtime_context(
                &model_dir,
                SchedulerProfileContextOptions {
                    mtp_model_dir: None,
                    mtp_draft_tokens: None,
                    prompt_lookup: Some(prompt_lookup),
                    kv_quantization: SchedulerKvQuantization::None,
                    paged_prefix_cache_enabled: false,
                    paged_prefix_cache_block_size: 256,
                    paged_prefix_cache_max_pages: None,
                    prefix_lru_cache_max_bytes: None,
                    ssd_prefix_cache_max_bytes: None,
                    active_kv_offload: false,
                    logical_kv_cap_tokens: 32768,
                    memory_limit_total_bytes: None,
                    memory_limit_model_bytes: None,
                    ngram_table: None,
                },
            )
            .expect("build prompt lookup context")
        };
        let context = build(base);
        assert_eq!(
            context.speculative.mode,
            SchedulerSpeculativeMode::PromptLookup
        );
        assert_eq!(context.speculative.draft_tokens, Some(4));
        let baseline_fingerprint = context
            .speculative
            .source_fingerprint
            .expect("source fingerprint");

        for changed in [
            crate::core::prompt_lookup::PromptLookupConfig {
                min_ngram: 3,
                ..base
            },
            crate::core::prompt_lookup::PromptLookupConfig {
                max_ngram: 5,
                ..base
            },
            crate::core::prompt_lookup::PromptLookupConfig {
                max_draft_tokens: 5,
                ..base
            },
            crate::core::prompt_lookup::PromptLookupConfig {
                history_window_tokens: 8192,
                ..base
            },
            crate::core::prompt_lookup::PromptLookupConfig {
                max_index_entries: 16384,
                ..base
            },
            crate::core::prompt_lookup::PromptLookupConfig {
                cross_request: true,
                ..base
            },
        ] {
            assert_ne!(
                build(changed).speculative.source_fingerprint.as_deref(),
                Some(baseline_fingerprint.as_str())
            );
        }

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    #[test]
    fn runtime_context_distinguishes_qwen_hybrid_from_neural_only() {
        let temp_dir = unique_temp_dir("scheduler-profile-hybrid");
        let model_dir = temp_dir.join("model");
        let mtp_dir = temp_dir.join("mtp");
        create_model(
            &model_dir,
            r#"{"model_type":"qwen3_5"}"#,
            b"main-weights-v1",
        );
        create_model(&mtp_dir, r#"{"model_type":"qwen3_5_mtp"}"#, b"mtp-weights");
        let build = |prompt_lookup| {
            build_scheduler_runtime_context(
                &model_dir,
                SchedulerProfileContextOptions {
                    mtp_model_dir: Some(&mtp_dir),
                    mtp_draft_tokens: Some(3),
                    prompt_lookup,
                    kv_quantization: SchedulerKvQuantization::None,
                    paged_prefix_cache_enabled: false,
                    paged_prefix_cache_block_size: 256,
                    paged_prefix_cache_max_pages: None,
                    prefix_lru_cache_max_bytes: None,
                    ssd_prefix_cache_max_bytes: None,
                    active_kv_offload: false,
                    logical_kv_cap_tokens: 32768,
                    memory_limit_total_bytes: None,
                    memory_limit_model_bytes: None,
                    ngram_table: None,
                },
            )
            .expect("build speculative context")
        };
        let neural = build(None);
        let hybrid = build(Some(
            crate::core::prompt_lookup::PromptLookupConfig::default(),
        ));

        assert_eq!(neural.speculative.mode, SchedulerSpeculativeMode::QwenMtp);
        assert_eq!(
            hybrid.speculative.mode,
            SchedulerSpeculativeMode::QwenMtpPromptLookup
        );
        assert_ne!(neural.fingerprint(), hybrid.fingerprint());
        assert!(hybrid
            .speculative
            .source_fingerprint
            .as_deref()
            .is_some_and(|fingerprint| fingerprint.contains(";lookup=")));

        std::fs::remove_dir_all(temp_dir).expect("cleanup temp dir");
    }

    fn create_model(path: &Path, config: &str, weights: &[u8]) {
        std::fs::create_dir_all(path).expect("create model dir");
        std::fs::write(path.join("config.json"), config).expect("write model config");
        std::fs::write(path.join("model.safetensors"), weights).expect("write model weights");
    }

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()))
    }
}
