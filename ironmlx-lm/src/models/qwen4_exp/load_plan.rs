//! Metadata-only admission. The 30 GiB PLE table is always read on demand;
//! routed experts are either resident or served by a separately bounded cache.
use super::{
    config::FlashTextConfig,
    text_model::{ExpertPagingOptions, FlashExecutionOptions, FlashTextModel},
};
use crate::core::{
    residency::{ExpertResidency, ResidencyPlan, ResidencyRequest},
    tensor_file::ModelTensorFiles,
    Loader,
};
use anyhow::{ensure, Context, Result};
use std::{path::Path, sync::Arc};
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[derive(Clone, Debug)]
pub struct FlashLoadRequest {
    pub usable_bytes: u64,
    /// The most weights the load may hold; `None` bounds them by memory alone.
    pub weight_limit_bytes: Option<u64>,
    pub max_sequences: usize,
    pub max_cache_cap: usize,
    pub prefill_chunk_size: usize,
    pub draft_bytes: u64,
    pub active_pages: Option<crate::core::active_pages::ActivePagesConfig>,
    pub expert_residency: ExpertResidency,
    pub expert_cache_limit_bytes: u64,
    pub execution: FlashExecutionOptions,
}
impl FlashLoadRequest {
    pub fn new(
        usable_bytes: u64,
        max_sequences: usize,
        max_cache_cap: usize,
        prefill_chunk_size: usize,
        draft_bytes: u64,
    ) -> Self {
        Self {
            usable_bytes,
            weight_limit_bytes: None,
            max_sequences,
            max_cache_cap,
            prefill_chunk_size,
            draft_bytes,
            active_pages: None,
            expert_residency: ExpertResidency::Auto,
            // SSD-paged experts take whatever the plan leaves: the hit rate
            // decode reads at keeps rising with the cache, and under hard
            // memory pressure the cache shrinks back to
            // `FlashTextModel::RELEASED_EXPERT_CACHE_BYTES`.
            expert_cache_limit_bytes: u64::MAX,
            execution: FlashExecutionOptions::default(),
        }
    }
    /// Optional explicit process configuration, shared by App and CLI. Invalid
    /// settings are errors, never a silent return to full-weight loading.
    pub fn with_environment(mut self) -> Result<Self> {
        self.execution = FlashExecutionOptions::from_environment()?;
        if let Ok(value) = std::env::var("IRONMLX_FLASH_EXPERT_RESIDENCY") {
            self.expert_residency = match value.as_str() {
                "auto" => ExpertResidency::Auto,
                "full" => ExpertResidency::Full,
                "ssd" => ExpertResidency::Ssd,
                _ => anyhow::bail!("IRONMLX_FLASH_EXPERT_RESIDENCY must be auto, full or ssd"),
            };
        }
        if let Ok(value) = std::env::var("IRONMLX_FLASH_EXPERT_CACHE_MIB") {
            self.expert_cache_limit_bytes = value
                .parse::<u64>()
                .context("invalid Flash expert cache MiB")?
                .checked_mul(MIB)
                .context("Flash cache size overflow")?;
        }
        if let Some(config) = self.active_pages.as_mut() {
            for (name, target, scale) in [
                (
                    "IRONMLX_FLASH_ACTIVE_CACHE_MIB",
                    &mut config.cache_bytes,
                    MIB,
                ),
                ("IRONMLX_FLASH_ACTIVE_PACK_MIB", &mut config.pack_bytes, MIB),
            ] {
                if let Ok(value) = std::env::var(name) {
                    *target = usize::try_from(
                        value
                            .parse::<u64>()?
                            .checked_mul(scale)
                            .context("Flash active RAM budget overflow")?,
                    )?;
                }
            }
            if let Ok(value) = std::env::var("IRONMLX_FLASH_ACTIVE_DISK_GIB") {
                config.disk_bytes = value
                    .parse::<u64>()?
                    .checked_mul(GIB)
                    .context("Flash active disk quota overflow")?;
            }
            config.validate()?;
        }
        Ok(self)
    }
}
#[derive(Clone, Debug, serde::Serialize)]
pub struct FlashLoadPlan {
    pub active_pages: Option<crate::core::active_pages::ActivePagesConfig>,
    pub residency: ResidencyPlan,
    pub fixed_weight_bytes: u64,
    pub vision_weight_bytes: u64,
    pub ple_cache_bytes: usize,
    pub ple_staging_bytes: usize,
    pub qsa_scratch_bytes: usize,
    pub paging: Option<ExpertPagingOptions>,
    #[serde(skip)]
    pub execution: FlashExecutionOptions,
}
/// Validate the checkpoint geometry before admitting weight downloads or loads.
pub(crate) fn validate_checkpoint(root: &serde_json::Value, cfg: &FlashTextConfig) -> Result<()> {
    let (width, group) = (2560, 32);
    ensure!(
        cfg.hidden_size == width
            && cfg.num_hidden_layers == 48
            && cfg.hc_count == 4
            && cfg.num_attention_heads == 24
            && cfg.num_key_value_heads == 2
            && cfg.head_dim == 256
            && cfg.linear_num_value_heads == 48
            && cfg.linear_key_head_dim == 128
            && cfg.linear_value_head_dim == 128
            && cfg.linear_num_key_heads == 16
            && cfg.linear_conv_kernel_dim == 4
            && cfg.num_experts == 512
            && cfg.num_experts_per_tok == 10
            && cfg.moe_intermediate_size == 640,
        "unsupported {} serving geometry",
        root["model_type"]
    );
    if let Some(value) = root.get("vision_config").filter(|v| !v.is_null()) {
        let vision: crate::models::qwen3_5::VisionConfig = serde_json::from_value(value.clone())?;
        ensure!(
            vision.depth == 27
                && vision.hidden_size == 1152
                && vision.num_heads == 16
                && vision.intermediate_size == 4304
                && vision.out_hidden_size == width
                && vision.patch_size == 16
                && vision.temporal_patch_size == 2
                && vision.spatial_merge_size == 2
                && vision.in_channels == 3
                && vision.num_position_embeddings == 2304
                && vision.deepstack_visual_indexes.is_empty(),
            "unsupported {} vision geometry",
            root["model_type"]
        );
    }
    let quant = &root["quantization"];
    ensure!(
        quant["bits"] == 4
            && quant["group_size"] == group
            && quant
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("affine")
                == "affine",
        "{} requires affine 4-bit group-{group} base quantization",
        root["model_type"]
    );
    Ok(())
}

impl FlashLoadPlan {
    pub fn inspect(path: &Path, request: &FlashLoadRequest) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(path.join("config.json"))?)?;
        let cfg = super::config::from_root(&root)?;
        validate_checkpoint(&root, &cfg)?;
        ensure!(
            request.max_sequences > 0
                && request.max_cache_cap > 0
                && request.max_cache_cap <= cfg.max_position_embeddings as usize,
            "invalid Flash serving capacity"
        );
        let files = ModelTensorFiles::open(path)?;
        let mut fixed = 0u64;
        let mut experts = 0u64;
        let mut vision = 0u64;
        let mut ple_tables = 0u64;
        for (name, info) in files.tensors() {
            if name.starts_with("vision_tower.") || name.starts_with("visual.") {
                vision = vision
                    .checked_add(info.bytes())
                    .context("Flash vision bytes overflow")?;
                continue;
            }
            if name.contains(".ngram_embedding.") {
                ple_tables = ple_tables
                    .checked_add(info.bytes())
                    .context("PLE table size overflow")?;
                continue;
            }
            if name.starts_with("mtp.") || name.contains(".mtp.") {
                continue;
            }
            if name.contains(".mlp.switch_mlp.") {
                experts = experts
                    .checked_add(info.bytes())
                    .context("Flash expert bytes overflow")?;
            } else {
                fixed = fixed
                    .checked_add(info.bytes())
                    .context("Flash resident bytes overflow")?;
            }
        }
        ensure!(
            fixed > 0 && experts > 0,
            "Flash tensor inventory is incomplete"
        );
        let ple_cache = 64 * MIB;
        let chunk = if request.prefill_chunk_size == 0 {
            request.max_cache_cap
        } else {
            request.prefill_chunk_size.min(request.max_cache_cap)
        };
        let scratch = (chunk as u64)
            .checked_mul(request.max_cache_cap as u64)
            .and_then(|n| n.checked_mul(4))
            .context("Flash QSA scratch overflow")?
            .max(64 * MIB);
        // Include immutable old/new KV handles and up to eight recurrent
        // verification snapshots. This conservative envelope is used by both
        // initial load planning and per-request runtime admission.
        if let Some(config) = &request.active_pages {
            validate_active_config(config, &cfg)?;
            let sparse_layers = cfg
                .layer_types
                .iter()
                .filter(|kind| kind.as_str() != "linear_attention")
                .count() as u64;
            let ratio = cfg.indexer_compress_ratio as u64;
            let token_bytes = (cfg.num_key_value_heads as u64)
                .checked_mul(cfg.head_dim as u64)
                .and_then(|n| n.checked_mul(4))
                .context("Flash active-state token estimate overflow")?;
            // One ratio-sized immutable record plus its checksum header. Extra
            // pages cover speculative and branch-local tails without reusing
            // any slot still pinned by a verification snapshot.
            let pages = (request.max_cache_cap as u64)
                .div_ceil(ratio)
                .checked_add(128)
                .context("Flash active-state page estimate overflow")?;
            let disk = token_bytes
                .checked_mul(ratio)
                .and_then(|n| n.checked_add(40))
                .and_then(|n| n.checked_mul(pages))
                .and_then(|n| n.checked_mul(sparse_layers))
                .and_then(|n| n.checked_mul(request.max_sequences as u64))
                .context("Flash active-state disk estimate overflow")?;
            ensure!(disk <= config.disk_bytes, "Flash active-state disk quota cannot fit configured context/concurrency: required={disk}, quota={}", config.disk_bytes);
        }
        let (per_token, fixed_per_sequence) = flash_cache_cost(request.active_pages.is_some());
        let sequence_bytes = (request.max_cache_cap as u64)
            .checked_mul(per_token)
            .and_then(|n| n.checked_add(fixed_per_sequence))
            .context("Flash cache envelope overflow")?;
        let temporary = scratch
            .checked_add(4 * GIB + 32 * MIB)
            .context("Flash temporary bytes overflow")?;
        let budget = ResidencyRequest {
            mode: request.expert_residency,
            usable_bytes: request.usable_bytes,
            weight_limit_bytes: request.weight_limit_bytes,
            fixed_weight_bytes: fixed
                .checked_add(vision)
                .context("Flash fixed bytes overflow")?,
            expert_weight_bytes: experts,
            minimum_expert_bytes: experts / (cfg.num_hidden_layers as u64 * cfg.num_experts as u64)
                * cfg.num_experts_per_tok as u64
                + cfg.num_experts_per_tok as u64 * 2048,
            expert_cache_limit_bytes: Some(request.expert_cache_limit_bytes),
            ple_cache_bytes: ple_cache * cfg.ple_layer_ids.len() as u64,
            draft_bytes: request.draft_bytes,
            sequences: request.max_sequences,
            sequence_bytes,
            temporary_bytes: temporary,
        };
        let residency=budget.plan().context("Flash memory plan rejected: use auto/ssd expert residency or reduce Max Sequences/context capacity; fixed weights, request state, vision/draft and temporary work must still fit")?;
        let paging = (residency.mode == ExpertResidency::Ssd).then_some(ExpertPagingOptions {
            cache_bytes: usize::try_from(residency.resident_expert_bytes)?,
            staging_bytes: 16 * MIB as usize,
            // Already covered by the fixed temporary envelope. Artificially
            // shrinking this cap on 32 GiB would repeatedly repack the same
            // layer without releasing any admission reservation.
            pack_bytes: 2 * GIB as usize,
        });
        Ok(Self {
            active_pages: request.active_pages.clone(),
            residency,
            fixed_weight_bytes: fixed,
            vision_weight_bytes: vision,
            ple_cache_bytes: ple_cache as usize,
            ple_staging_bytes: 16 * MIB as usize,
            qsa_scratch_bytes: usize::try_from(scratch)?,
            paging,
            execution: request.execution,
        })
    }
    /// Orders plans for the same request by what they keep: resident experts
    /// rank above SSD paging. Admission waits for a recovering host rather
    /// than adopt a lower rank.
    pub fn capability_rank(&self) -> u8 {
        u8::from(self.residency.mode != ExpertResidency::Ssd) * 8
    }

    pub fn open_loader(&self, path: &Path) -> Result<Loader> {
        self.open_loader_with(path, &crate::core::LoadObserver::noop())
    }

    /// [`Self::open_loader`] reporting weight progress to `observer`.
    pub fn open_loader_with(
        &self,
        path: &Path,
        observer: &crate::core::LoadObserver,
    ) -> Result<Loader> {
        if self.paging.is_some() {
            Loader::open_flash_text_with(path, self.fixed_weight_bytes, true, observer)
        } else {
            Loader::open_flash_text_with(
                path,
                self.fixed_weight_bytes + self.residency.resident_expert_bytes,
                false,
                observer,
            )
        }
    }
    /// `resident_weights`: the user's `--resident-weights`, which the
    /// model's text-weight lease follows.
    pub fn build_model(
        &self,
        loader: &Loader,
        resident_weights: crate::core::residency::ResidentWeightsMode,
    ) -> Result<FlashTextModel> {
        let mut model = FlashTextModel::from_loader_with_paging(
            loader,
            Arc::new(ModelTensorFiles::open(loader.model_dir())?),
            self.ple_cache_bytes,
            self.ple_staging_bytes,
            self.qsa_scratch_bytes,
            self.paging,
            self.execution,
            resident_weights,
        )?;
        if let Some(config) = &self.active_pages {
            model = model.with_active_state(config.clone())?;
        }
        model.resident_bytes = model
            .resident_bytes
            .checked_add(usize::try_from(self.vision_weight_bytes)?)
            .and_then(|n| n.checked_add(self.qsa_scratch_bytes))
            .and_then(|n| n.checked_add((4 * GIB + 32 * MIB) as usize))
            .context("Flash runtime reservation overflow")?;
        tracing::info!(mode=?self.residency.mode,expert_cache_bytes=self.residency.resident_expert_bytes,peak_bytes=self.residency.peak_bytes,weight_bytes=self.residency.weight_bytes,usable_bytes=self.residency.usable_bytes,max_sequences=self.residency.sequences,"Flash memory plan admitted");
        self.residency.warn_sequence_limit();
        Ok(model)
    }
}
/// Persistent attention history Flash-Next keeps per token, beside about
/// 116 MB of recurrent state per sequence.
pub const FLASH_PERSISTENT_BYTES_PER_TOKEN: u64 = 28_416;
/// Request reservation per token: the persistent history plus one and a half
/// copies of it for the copy-on-write appends and snapshots that coexist with
/// it. On M5 Max one request's peak grows about 70.5 KB per context token
/// (15.5K to 31.5K); the fixed per-sequence and temporary envelopes cover the
/// rest. Hot prefix snapshots are not charged here: the prefix cache has its
/// own limit and the memory governor reclaims it under pressure, so charging
/// it to every sequence at full context sent four 32K requests' experts to
/// SSD on 128 GB.
pub const FLASH_CACHE_BYTES_PER_TOKEN: u64 = FLASH_PERSISTENT_BYTES_PER_TOKEN * 5 / 2;
// Indexer history, pooled summaries, metadata and transactional copies remain
// proportional to logical context. Selected KV gathers are separately bounded.
pub const FLASH_TIERED_CACHE_BYTES_PER_TOKEN: u64 = 16_384;
pub const FLASH_FIXED_BYTES_PER_SEQUENCE: u64 = 2 * GIB;
// At the largest warm threshold, eight BF16 KV generations plus recurrent
// snapshots can exceed 2 GiB. Keep that peak in per-sequence admission rather
// than borrowing the shared gather/expert temporary reservation.
pub const FLASH_TIERED_FIXED_BYTES_PER_SEQUENCE: u64 = 3 * GIB;
pub(crate) fn validate_active_config(
    config: &crate::core::active_pages::ActivePagesConfig,
    cfg: &FlashTextConfig,
) -> Result<()> {
    config.validate()?;
    ensure!(
        cfg.num_attention_heads == 24
            && cfg.num_key_value_heads == 2
            && cfg.head_dim == 256
            && cfg.indexer_compress_ratio == 4,
        "Flash active-state paging requires qualified 24/2-head D256 ratio-4 geometry"
    );
    let token_bytes = cfg.num_key_value_heads as u64 * cfg.head_dim as u64 * 4;
    let query_bytes = (cfg.indexer_budget as u64)
        .checked_add(cfg.indexer_compress_ratio as u64)
        .and_then(|n| n.checked_mul(token_bytes))
        .context("Flash active-state gather estimate overflow")?;
    let warm_bytes = (config.cache_bytes as u64).max(4096 * token_bytes);
    ensure!(config.pack_bytes as u64 >= query_bytes.max(warm_bytes), "Flash active-state gather budget must fit one sparse query and bounded warm-history rollback: minimum={} bytes",query_bytes.max(warm_bytes));
    Ok(())
}
/// Conservative per-token and per-sequence reservation for the storage contract.
pub fn flash_cache_cost(tiered: bool) -> (u64, u64) {
    if tiered {
        (
            FLASH_TIERED_CACHE_BYTES_PER_TOKEN,
            FLASH_TIERED_FIXED_BYTES_PER_SEQUENCE,
        )
    } else {
        (FLASH_CACHE_BYTES_PER_TOKEN, FLASH_FIXED_BYTES_PER_SEQUENCE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flash_root() -> serde_json::Value {
        let mut root: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen38_flash_next/config.json"
        ))
        .unwrap();
        // The Flash-Next fixture omits the checkpoint's base quantization.
        root["quantization"] = serde_json::json!({"bits": 4, "group_size": 32, "mode": "affine"});
        root
    }

    fn checkpoint_accepts(root: &serde_json::Value) -> bool {
        let cfg = super::super::config::from_root(root).unwrap();
        validate_checkpoint(root, &cfg).is_ok()
    }

    #[test]
    fn expert_cache_defaults_to_the_plan_headroom_without_relaxing_state_cost() {
        for usable in [24 * GIB, 56 * GIB, 100 * GIB] {
            assert_eq!(
                FlashLoadRequest::new(usable, 1, 4096, 512, 0).expert_cache_limit_bytes,
                u64::MAX
            );
        }
        assert_eq!(FLASH_CACHE_BYTES_PER_TOKEN, 71_040);
        assert_eq!(flash_cache_cost(false).0, 71_040);
        assert_eq!(flash_cache_cost(true).0, 16_384);
    }

    #[test]
    fn checkpoint_geometry_is_flash_next_only() {
        assert!(checkpoint_accepts(&flash_root()));
        let mut qwen4_heads = flash_root();
        qwen4_heads["text_config"]["num_attention_heads"] = 16.into();
        assert!(!checkpoint_accepts(&qwen4_heads));
        let mut qwen4_quant_group = flash_root();
        qwen4_quant_group["quantization"]["group_size"] = 64.into();
        assert!(!checkpoint_accepts(&qwen4_quant_group));
    }
}
