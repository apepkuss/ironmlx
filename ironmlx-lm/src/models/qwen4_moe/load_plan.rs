//! Metadata-only admission. The n-gram (PLE) table is held in memory or read
//! on demand, as the request chooses and memory allows; routed experts are
//! either resident or served by a separately bounded cache.
use super::{
    config::FlashTextConfig,
    text_model::{ExpertPagingOptions, Qwen4ExecutionOptions, Qwen4TextModel},
};
use crate::core::{
    residency::{
        ExpertResidency, InsufficientMemory, KvPrecision, KvPrecisionOption, KvPrecisionReport,
        NgramTableMode, NgramTableReport, ResidencyPlan, ResidencyRequest, ResidentComponentOption,
    },
    tensor_file::ModelTensorFiles,
    Loader,
};
use anyhow::{ensure, Context, Result};
use std::{path::Path, sync::Arc};
const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Prefill chunks tried, largest first, when the requested one leaves no room
/// for resident experts. On a 32 GB M1 Pro resident experts decode 2.2 to 2.8
/// times as fast as paged ones, while the smallest chunk costs a 26K prompt
/// 5 to 8% of its time to first token.
const RESIDENT_PREFILL_CHUNKS: [usize; 3] = [1024, 512, 256];
/// What `auto` leaves unplanned for an image request before it lowers the
/// chunk of a load that cannot lend experts to the encode
/// ([`Qwen4LoadPlan::lendable_layers`]). Paged experts make this room by
/// shrinking their cache; resident ones cannot, and with 0.5 GB left a
/// 1024x1024 image was refused. Encoding a 1792x1792 image reserves 2.2 GB
/// on top of the plan.
const IMAGE_ROOM_BYTES: u64 = 3 * GIB;

#[derive(Clone, Debug)]
pub struct Qwen4LoadRequest {
    pub usable_bytes: u64,
    /// The most weights the load may hold; `None` bounds them by memory alone.
    pub weight_limit_bytes: Option<u64>,
    pub max_sequences: usize,
    pub max_cache_cap: usize,
    pub prefill_chunk_size: usize,
    pub draft_bytes: u64,
    pub active_pages: Option<crate::core::active_pages::ActivePagesConfig>,
    /// The user's n-gram table choice; `None` streams the table on the M5
    /// path and otherwise takes [`NgramTableMode::default_for`].
    pub ngram_table: Option<NgramTableMode>,
    /// The user's K/V precision; `None` takes [`super::default_kv_precision`].
    pub kv_precision: Option<KvPrecision>,
    /// Installed memory, for the default n-gram table choice; 0 if unknown.
    pub physical_ram_bytes: u64,
    pub expert_residency: ExpertResidency,
    pub expert_cache_limit_bytes: u64,
    pub execution: Qwen4ExecutionOptions,
}
impl Qwen4LoadRequest {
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
            ngram_table: None,
            kv_precision: None,
            physical_ram_bytes: 0,
            expert_residency: ExpertResidency::Auto,
            // SSD-paged experts take whatever the plan leaves: the hit rate
            // decode reads at keeps rising with the cache, and under hard
            // memory pressure the cache shrinks back to
            // `Qwen4TextModel::RELEASED_EXPERT_CACHE_BYTES`.
            expert_cache_limit_bytes: u64::MAX,
            execution: Qwen4ExecutionOptions::default(),
        }
    }
    /// Optional explicit process configuration, shared by App and CLI. Invalid
    /// settings are errors, never a silent return to full-weight loading.
    pub fn with_environment(mut self) -> Result<Self> {
        self.execution = Qwen4ExecutionOptions::from_environment()?;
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
pub struct Qwen4LoadPlan {
    pub active_pages: Option<crate::core::active_pages::ActivePagesConfig>,
    pub residency: ResidencyPlan,
    pub fixed_weight_bytes: u64,
    pub resident_ple_bytes: u64,
    /// `None` when the checkpoint's n-gram table cannot be held resident.
    pub ngram_table: Option<NgramTableReport>,
    pub kv_precision: KvPrecisionReport,
    m5_projection_bytes: u64,
    #[serde(skip)]
    m5: super::qwen4_m5::Qwen4M5Profile,
    /// Memory left beside the configured context when the M5 weights were
    /// planned, and what they needed: reported once for the adopted plan.
    #[serde(skip)]
    m5_headroom_bytes: u64,
    #[serde(skip)]
    m5_required_bytes: u64,
    pub vision_weight_bytes: u64,
    pub ple_cache_bytes: usize,
    pub ple_staging_bytes: usize,
    pub qsa_scratch_bytes: usize,
    #[serde(skip)]
    pub prefill_peak: crate::core::model::PrefillPeak,
    /// Per-token and per-sequence request reservation the plan was made for.
    pub request_cache_cost: (u64, u64),
    /// What the plan holds for one prefill chunk or layer-major window.
    pub prefill_temporary_bytes: u64,
    /// The prefill chunk that keeps the experts resident, when the requested
    /// one did not; the model never runs a larger one.
    pub resident_prefill_chunk: Option<usize>,
    /// Layers whose resident experts make room for an image encode the plan
    /// left none for. Only the plain path does so: a draft, the M5 path and
    /// request K/V on the SSD hold experts or forwards of their own.
    pub lendable_layers: usize,
    pub paging: Option<ExpertPagingOptions>,
    #[serde(skip)]
    pub execution: Qwen4ExecutionOptions,
}
/// Whether every routed expert has the checkpoint's base quantization, as
/// `expert_loan` rebuilds them.
fn uniform_experts(root: &serde_json::Value) -> bool {
    root["quantization"]
        .as_object()
        .is_some_and(|quant| !quant.keys().any(|key| key.contains(".switch_mlp.")))
}

/// Whether this checkpoint's n-gram table has the layout the resident
/// lookup kernels read.
fn ngram_table_resident_capable(cfg: &FlashTextConfig, table_bytes: u64) -> Result<bool> {
    Ok(table_bytes > 0
        && !cfg.ple_layer_ids.is_empty()
        && cfg.ple_embed_dim == 2048
        && cfg.ple_index(0)?.heads() == 16)
}

/// The n-gram table mode of a load whose user has not chosen one. With the
/// M5 path the rows a window needs are read while its first layer runs, from
/// a file cache the load fills, so streaming costs no speed there and leaves
/// the table's memory to the system; other loads keep
/// [`NgramTableMode::default_for`].
fn default_ngram_table(table_bytes: u64, physical_ram_bytes: u64, m5: bool) -> NgramTableMode {
    if m5 {
        NgramTableMode::Stream
    } else {
        NgramTableMode::default_for(table_bytes, physical_ram_bytes)
    }
}

/// Size of the n-gram table a load could hold resident, from `config.json`
/// and the checkpoint headers only; `None` if it cannot be resident.
pub fn resident_ngram_table_bytes(path: &Path) -> Result<Option<u64>> {
    let root: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(path.join("config.json"))?)?;
    let cfg = super::config::from_root(&root)?;
    let files = ModelTensorFiles::open(path)?;
    let mut table = 0u64;
    for (name, info) in files.tensors() {
        if name.contains(".ngram_embedding.") {
            table = table
                .checked_add(info.bytes())
                .context("PLE table size overflow")?;
        }
    }
    Ok(ngram_table_resident_capable(&cfg, table)?.then_some(table))
}

/// The weights a user of this checkpoint may hold resident or stream.
pub fn resident_component_options(
    path: &Path,
    physical_ram_bytes: u64,
) -> Result<Vec<ResidentComponentOption>> {
    // Whether a load takes the M5 path, as far as the machine decides it.
    let m5 = super::qwen4_m5::Qwen4M5Profile::for_model(true)?.is_enabled();
    Ok(resident_ngram_table_bytes(path)?
        .map(|bytes| ResidentComponentOption {
            id: crate::core::residency::NGRAM_TABLE_COMPONENT_ID,
            bytes,
            default: default_ngram_table(bytes, physical_ram_bytes, m5),
        })
        .into_iter()
        .collect())
}

/// Validate the checkpoint geometry before admitting weight downloads or loads.
pub(crate) fn validate_checkpoint(root: &serde_json::Value, cfg: &FlashTextConfig) -> Result<()> {
    let (width, layers, heads, value_heads, experts, selected, intermediate, group) =
        (2048, 40, 16, 32, 256, 8, 512, 64);
    ensure!(
        cfg.hidden_size == width
            && cfg.num_hidden_layers == layers
            && cfg.hc_count == 4
            && cfg.num_attention_heads == heads
            && cfg.num_key_value_heads == 2
            && cfg.head_dim == 256
            && cfg.linear_num_value_heads == value_heads
            && cfg.linear_key_head_dim == 128
            && cfg.linear_value_head_dim == 128
            && cfg.linear_num_key_heads == 16
            && cfg.linear_conv_kernel_dim == 4
            && cfg.num_experts == experts
            && cfg.num_experts_per_tok == selected
            && cfg.moe_intermediate_size == intermediate,
        "unsupported {} serving geometry",
        root["model_type"]
    );
    // The request-state cost below is derived from this geometry.
    ensure!(
        qwen4_persistent_bytes_per_token(cfg) == QWEN4_PERSISTENT_BYTES_PER_TOKEN
            && root["text_config"]["mtp_num_hidden_layers"]
                .as_u64()
                .unwrap_or(0)
                <= 1,
        "unsupported qwen4_moe attention history geometry"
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

impl Qwen4LoadPlan {
    /// Plans the load. Where the requested prefill chunk would page the
    /// experts, or refuse the load, a smaller one that keeps them resident is
    /// taken instead. If the checkpoint reads images, `auto` does so only
    /// where experts can be lent to their encode, or with
    /// [`IMAGE_ROOM_BYTES`] to spare; `full` puts text speed first. Loads
    /// with a draft or with request K/V on the SSD keep
    /// the requested chunk: their paths are not qualified with a lowered one.
    pub fn inspect(path: &Path, request: &Qwen4LoadRequest) -> Result<Self> {
        if request.max_sequences > 1 && request.draft_bytes != 0 && drafts_with_dflash2(path)? {
            return Self::inspect_shared_window(path, request);
        }
        let requested = Self::inspect_chunk(path, request);
        let short = match &requested {
            Ok(plan) => plan.residency.mode == ExpertResidency::Ssd,
            Err(error) => error.downcast_ref::<InsufficientMemory>().is_some(),
        };
        if !short
            || request.expert_residency == ExpertResidency::Ssd
            || request.prefill_chunk_size == 0
            || request.draft_bytes != 0
            || request.active_pages.is_some()
        {
            return requested;
        }
        let chunk = request.prefill_chunk_size.min(request.max_cache_cap);
        for smaller in RESIDENT_PREFILL_CHUNKS {
            if smaller >= chunk {
                continue;
            }
            let resident = Self::inspect_chunk(
                path,
                &Qwen4LoadRequest {
                    prefill_chunk_size: smaller,
                    expert_residency: ExpertResidency::Full,
                    ..request.clone()
                },
            );
            if let Ok(mut plan) = resident {
                // Memory pressure releases a resident n-gram table.
                let room = (plan.residency.usable_bytes - plan.residency.peak_bytes)
                    .saturating_add(plan.resident_ple_bytes);
                if request.expert_residency == ExpertResidency::Auto
                    && plan.vision_weight_bytes > 0
                    && plan.lendable_layers == 0
                    && room < IMAGE_ROOM_BYTES
                {
                    continue;
                }
                plan.resident_prefill_chunk = Some(smaller);
                return Ok(plan);
            }
        }
        requested
    }

    /// The plan of a target that DFlash2 drafts for. Only the M5 window
    /// verifies several requests in one pass; without it they decode one
    /// after another. Concurrency takes only the room one request leaves: it
    /// never costs the window, the resident experts or the n-gram table.
    fn inspect_shared_window(path: &Path, request: &Qwen4LoadRequest) -> Result<Self> {
        let plan = |max_sequences| {
            Self::inspect_chunk(
                path,
                &Qwen4LoadRequest {
                    max_sequences,
                    ..request.clone()
                },
            )
        };
        let single = plan(1)?;
        if !single.m5.window() {
            return Ok(single);
        }
        let most = request
            .max_sequences
            .min(super::dflash2::SHARED_WINDOW_REQUESTS);
        for sequences in (2..=most).rev() {
            let layout = PlanLayout {
                sequences,
                ..single.layout()
            };
            if let Ok(shared) = plan(sequences) {
                if shared.layout() == layout {
                    return Ok(shared);
                }
            }
        }
        Ok(single)
    }

    /// [`Self::inspect`] with exactly the requested prefill chunk.
    fn inspect_chunk(path: &Path, request: &Qwen4LoadRequest) -> Result<Self> {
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
            if name.starts_with("vision_tower.")
                || name.starts_with("visual.")
                || name.starts_with("model.vision_tower.")
            {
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
        let requested = request
            .kv_precision
            .unwrap_or_else(super::text_model::default_kv_precision);
        // Pages on the SSD hold the same rows as a history in memory.
        let kv_precision = KvPrecisionReport {
            requested,
            mode: requested,
        };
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
            let row = crate::models::flash_core::kv_pack::row_bytes(
                cfg.head_dim,
                kv_precision.mode == KvPrecision::Int8,
            );
            let token_bytes = (cfg.num_key_value_heads as u64)
                .checked_mul(2)
                .and_then(|n| n.checked_mul(row as u64))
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
        // Both execution paths load the embedded draft when requested.
        // Only the optional M5 projection tables depend on the GPU profile.
        let draft_bytes = request.draft_bytes;
        let tiered = request.active_pages.is_some();
        let (per_token, fixed_per_sequence) =
            request_cache_cost(tiered, draft_bytes != 0, kv_precision.mode);
        let sequence_bytes = (request.max_cache_cap as u64)
            .checked_mul(per_token)
            .and_then(|n| n.checked_add(fixed_per_sequence))
            .context("Flash cache envelope overflow")?;
        // The K/V a chunk appends, as the governor counts it.
        let kv_per_token =
            qwen4_persistent_bytes_per_token(&cfg) - packed_saving(kv_precision.mode);
        // One chunk (or layer-major window) as the governor plans it at the
        // largest context: the QSA scores over the whole context in
        // `scratch`; the rest of the context's share is in `sequence_bytes`.
        let temporary_for = |rows: usize, query: usize| -> Result<u64> {
            scratch
                .checked_add(
                    prefill_peak(rows, kv_per_token as usize).transient_bytes(query, 0) as u64,
                )
                .and_then(|n| n.checked_add(kv_per_token.checked_mul(query as u64)?))
                .context("Flash temporary bytes overflow")
        };
        let temporary = temporary_for(0, chunk)?;
        let mut budget = ResidencyRequest {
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
            draft_bytes,
            sequences: request.max_sequences,
            sequence_bytes,
            temporary_bytes: temporary,
        };
        let mut residency=budget.plan().context("Flash memory plan rejected: use auto/ssd expert residency or reduce Max Sequences/context capacity; fixed weights, request state, vision/draft and temporary work must still fit")?;
        // Paged experts prefill in layer-major windows: plan one whole
        // window, or the scheduler shrinks each against the expert cache.
        // Where it does not fit, the plan keeps the chunk and windows shrink.
        // With request K/V on the SSD every chunk runs in one pass
        // (`Qwen4TextModel::layer_major_rows`): room for a window would only
        // come out of the expert cache.
        let layer_major_rows = if residency.mode == ExpertResidency::Ssd
            && request.prefill_chunk_size != 0
            && !tiered
        {
            let window = temporary_for(chunk, chunk * super::text_model::LAYER_MAJOR_CHUNKS)?;
            let plan_with = |temporary: u64| {
                let mut windowed = budget.clone();
                windowed.temporary_bytes = temporary;
                windowed
                    .plan()
                    .ok()
                    .filter(|plan| plan.mode == ExpertResidency::Ssd)
                    .map(|plan| (windowed, plan))
            };
            // MLX reuses a layer's packed experts for the next layer's pack
            // only with room to cache them; without it every pack is a fresh
            // allocation (30K prefill pack time 1.0 s with room, 1.8 s
            // without). Room for two layers' packs, unless that takes more
            // than an eighth of the expert cache, whose decode reads cost more
            // on small machines.
            let pack_reuse = experts / cfg.num_hidden_layers as u64 * 2;
            let bare = plan_with(window);
            let reuse = window
                .checked_add(pack_reuse)
                .and_then(plan_with)
                .filter(|(_, plan)| {
                    bare.as_ref().is_some_and(|(_, bare)| {
                        plan.resident_expert_bytes.saturating_mul(8)
                            >= bare.resident_expert_bytes.saturating_mul(7)
                    })
                });
            if let Some((windowed, plan)) = reuse.or(bare) {
                budget = windowed;
                residency = plan;
            }
            chunk
        } else {
            0
        };
        let mut m5 =
            super::qwen4_m5::Qwen4M5Profile::for_model(residency.mode == ExpertResidency::Full)?;
        let mut m5_projection_bytes = 0u64;
        let mut m5_headroom_bytes = 0u64;
        let mut m5_required_bytes = 0u64;
        // Uniform affine-4 already stores both projections in a single
        // buffer. The split shares that storage and uses no MTP tables.
        if m5.is_enabled() && !super::config::uniform_affine4(&root) {
            // The M5 profile adds one joined copy of each branch HC down and
            // injection projection. Attention projections are joined on every
            // profile and their split views share the joined buffer.
            let mut projections = 0u64;
            for (name, info) in files.tensors() {
                let copies = u64::from(
                    name.contains(".input_mix_weight_down.")
                        || name.contains(".block_inject_weight."),
                );
                projections = projections
                    .checked_add(
                        info.bytes()
                            .checked_mul(copies)
                            .context("Qwen4 projection size overflow")?,
                    )
                    .context("Qwen4 projection budget overflow")?;
            }
            let mtp_tables = if budget.draft_bytes != 0 {
                // The four-bit verifier head with its exact bounds, the draft
                // candidate rows, and request-local prompt examples and
                // gathered output rows.
                let vocab = u64::from(cfg.vocab_size);
                let h = u64::try_from(cfg.hidden_size)?;
                vocab
                    .checked_mul(h / 2 + h / 64 * 4 + 4)
                    .and_then(|table| table.checked_add(super::qwen4_m5_draft::DraftBase::bytes(h)))
                    .and_then(|table| {
                        table.checked_add((residency.sequences as u64).checked_mul(128 * MIB)?)
                    })
                    .context("Qwen4 MTP-budget overflow")?
            } else {
                0
            };
            let headroom = residency.weight_headroom_bytes();
            // Keep the M5 projections ahead of the MTP tables: without the
            // tables MTP drafts through the ordinary projection, while
            // without the projections the whole model leaves the M5 path.
            m5_projection_bytes = projections
                .checked_add(mtp_tables)
                .context("Qwen4 dedicated weight budget overflow")?;
            m5_headroom_bytes = headroom;
            m5_required_bytes = m5_projection_bytes;
            if headroom < m5_projection_bytes && headroom >= projections {
                m5 = m5.without_mtp_tables();
                m5_projection_bytes = projections;
            }
            if headroom >= m5_projection_bytes {
                budget.fixed_weight_bytes = budget
                    .fixed_weight_bytes
                    .checked_add(m5_projection_bytes)
                    .context("Qwen4 dedicated weight budget overflow")?;
                residency = budget.plan()?;
            } else {
                m5 = super::qwen4_m5::Qwen4M5Profile::disabled_for_memory();
                m5_projection_bytes = 0;
            }
        }
        // A DFlash2 verification window keeps a tiled copy of the dense
        // projections. Without room for it the window runs in two passes.
        if m5.is_enabled()
            && super::config::uniform_affine4(&root)
            && budget.draft_bytes != 0
            && std::env::var_os("IRONMLX_QWEN4_WINDOW").is_none_or(|v| v != "off")
        {
            let mut dense = 0u64;
            for (name, info) in files.tensors() {
                if [
                    ".linear_attn.in_proj_",
                    ".linear_attn.out_proj.",
                    "_proj.",
                    ".input_mix_weight_",
                    "lm_head.",
                ]
                .iter()
                .any(|part| name.contains(part))
                    && !name.contains(".mlp.")
                    && !name.contains("vision")
                    && !name.contains("visual")
                {
                    dense = dense
                        .checked_add(info.bytes())
                        .context("Qwen4 window size overflow")?;
                }
            }
            let window = crate::nn::m5_window::WindowTiles::bytes_for(dense);
            if residency.weight_headroom_bytes() >= window {
                budget.fixed_weight_bytes = budget
                    .fixed_weight_bytes
                    .checked_add(window)
                    .context("Qwen4 window budget overflow")?;
                residency = budget.plan()?;
                m5_projection_bytes = window;
                m5 = m5.with_window();
            }
        }
        // The table takes only what experts, the M5 weights and the MTP
        // tables leave: it never shrinks the expert cache or drops them.
        let ngram_table = if ngram_table_resident_capable(&cfg, ple_tables)? {
            let requested = request.ngram_table.unwrap_or_else(|| {
                default_ngram_table(ple_tables, request.physical_ram_bytes, m5.is_enabled())
            });
            let available = residency.weight_headroom_bytes();
            let fits = requested == NgramTableMode::Resident && ple_tables <= available && {
                let mut with_table = budget.clone();
                with_table.ple_cache_bytes = with_table
                    .ple_cache_bytes
                    .checked_add(ple_tables)
                    .context("resident PLE budget overflow")?;
                match with_table.plan() {
                    Ok(plan)
                        if plan.mode == residency.mode
                            && plan.resident_expert_bytes == residency.resident_expert_bytes
                            && plan.sequences == residency.sequences =>
                    {
                        residency = plan;
                        true
                    }
                    _ => false,
                }
            };
            Some(NgramTableReport {
                requested,
                mode: if fits {
                    NgramTableMode::Resident
                } else {
                    NgramTableMode::Stream
                },
                table_bytes: ple_tables,
                available_bytes: (requested == NgramTableMode::Resident && !fits)
                    .then_some(available),
            })
        } else {
            None
        };
        let resident_ple_bytes = match ngram_table {
            Some(report) if report.mode == NgramTableMode::Resident => report.table_bytes,
            _ => 0,
        };
        let paging = (residency.mode == ExpertResidency::Ssd).then_some(ExpertPagingOptions {
            cache_bytes: usize::try_from(residency.resident_expert_bytes)?,
            staging_bytes: 16 * MIB as usize,
            // A cap, not an allocation: one layer's pack sits inside the
            // measured prefill transient (`prefill_peak`). Artificially
            // shrinking this cap on 32 GiB would repeatedly repack the same
            // layer without releasing any admission reservation.
            pack_bytes: 2 * GIB as usize,
            prefill_rows: layer_major_rows,
        });
        let lends = residency.mode == ExpertResidency::Full
            && vision > 0
            && draft_bytes == 0
            && !tiered
            && !m5.is_enabled()
            && uniform_experts(&root);
        Ok(Self {
            active_pages: request.active_pages.clone(),
            residency,
            fixed_weight_bytes: fixed,
            resident_ple_bytes,
            ngram_table,
            kv_precision,
            m5_projection_bytes,
            m5,
            m5_headroom_bytes,
            m5_required_bytes,
            vision_weight_bytes: vision,
            ple_cache_bytes: ple_cache as usize,
            ple_staging_bytes: 16 * MIB as usize,
            qsa_scratch_bytes: usize::try_from(scratch)?,
            prefill_peak: prefill_peak(layer_major_rows, kv_per_token as usize),
            request_cache_cost: (per_token, fixed_per_sequence),
            prefill_temporary_bytes: budget.temporary_bytes,
            resident_prefill_chunk: None,
            lendable_layers: if lends {
                super::expert_loan::LENDABLE_LAYERS
            } else {
                0
            },
            paging,
            execution: request.execution,
        })
    }
    /// What a plan for a larger context or more requests must keep of this one
    /// to replace it.
    fn layout(&self) -> PlanLayout {
        PlanLayout {
            capability_rank: self.capability_rank(),
            residency: self.residency.mode,
            sequences: self.residency.sequences,
            resident_ple_bytes: self.resident_ple_bytes,
            m5_projection_bytes: self.m5_projection_bytes,
            resident_prefill_chunk: self.resident_prefill_chunk,
            pages_request_kv: self.active_pages.is_some(),
        }
    }

    /// Orders plans for the same request by what they keep: resident experts
    /// first, then the M5 path, its MTP tables and the resident n-gram table.
    /// Admission waits for a recovering host rather than adopt a lower rank.
    pub fn capability_rank(&self) -> u8 {
        let experts = u8::from(self.residency.mode != ExpertResidency::Ssd);
        let m5 = match self.m5.status() {
            super::qwen4_m5::Qwen4M5Status::Enabled => 2,
            super::qwen4_m5::Qwen4M5Status::EnabledWithoutMtpTables => 1,
            _ => 0,
        };
        experts * 8 + m5 * 2 + u8::from(self.resident_ple_bytes > 0)
    }

    fn report_execution_profile(&self) {
        use super::qwen4_m5::Qwen4M5Status;
        if let Some(NgramTableReport {
            table_bytes,
            available_bytes: Some(available_bytes),
            ..
        }) = self.ngram_table
        {
            tracing::warn!(
                required_bytes = table_bytes,
                available_bytes,
                "Qwen4 n-gram table does not fit resident beside the rest of the model; \
                 streaming it for this load"
            );
        }
        match self.m5.status() {
            Qwen4M5Status::NotApplicable => return,
            Qwen4M5Status::EnabledWithoutMtpTables => tracing::warn!(
                headroom_bytes = self.m5_headroom_bytes,
                required_bytes = self.m5_required_bytes,
                "Qwen4 M5 MTP tables do not fit beside the configured context; \
                 MTP drafts use the ordinary projection"
            ),
            Qwen4M5Status::DisabledInsufficientMemory => tracing::warn!(
                headroom_bytes = self.m5_headroom_bytes,
                required_bytes = self.m5_required_bytes,
                "Qwen4 M5 path disabled: its dedicated weights do not fit beside the \
                 configured context; reduce the context or concurrent requests to enable it"
            ),
            _ => {}
        }
        tracing::info!(
            status = self.m5.status().as_str(),
            resident_ple_bytes = self.resident_ple_bytes,
            m5_projection_bytes = self.m5_projection_bytes,
            verification_window = self.m5.window(),
            "Qwen4 MoE execution profile adopted"
        );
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
    ) -> Result<Qwen4TextModel> {
        let mut model = Qwen4TextModel::from_planned_loader(
            loader,
            Arc::new(ModelTensorFiles::open(loader.model_dir())?),
            self.ple_cache_bytes,
            self.ple_staging_bytes,
            self.qsa_scratch_bytes,
            self.paging,
            self.execution,
            self.m5,
            resident_weights,
            self.lendable_layers,
        )?;
        if self.resident_ple_bytes > 0 {
            model.load_resident_ple(self.resident_ple_bytes, loader.cancelled())?;
        } else if self.m5.is_enabled() {
            model.fill_ngram_file_cache()?;
        }
        // The pages of an active state hold the rows of this precision.
        model.kv_precision = self.kv_precision.mode;
        if let Some(config) = &self.active_pages {
            model = model.with_active_state(config.clone())?;
        }
        model.resident_bytes = model
            .resident_bytes
            .checked_add(usize::try_from(self.vision_weight_bytes)?)
            .and_then(|n| n.checked_add(usize::try_from(self.m5_projection_bytes).ok()?))
            .and_then(|n| n.checked_add(usize::try_from(self.prefill_temporary_bytes).ok()?))
            .context("Flash runtime reservation overflow")?;
        model.prefill_peak = Some(self.prefill_peak);
        model.prefill_chunk_limit = self.resident_prefill_chunk;
        model.prefill_room_bytes = usize::try_from(
            self.prefill_temporary_bytes.saturating_add(
                self.residency
                    .usable_bytes
                    .saturating_sub(self.residency.peak_bytes),
            ),
        )?;
        model.request_cache_cost = (
            usize::try_from(self.request_cache_cost.0)?,
            usize::try_from(self.request_cache_cost.1)?,
        );
        tracing::info!(mode=?self.residency.mode,expert_cache_bytes=self.residency.resident_expert_bytes,peak_bytes=self.residency.peak_bytes,weight_bytes=self.residency.weight_bytes,usable_bytes=self.residency.usable_bytes,max_sequences=self.residency.sequences,"Flash memory plan admitted");
        self.residency.warn_sequence_limit();
        if let Some(chunk) = self.resident_prefill_chunk {
            tracing::info!(
                prefill_chunk_size = chunk,
                "Qwen4 prefill chunk lowered so the experts stay in memory instead of on SSD"
            );
        }
        self.report_execution_profile();
        Ok(model)
    }
}
// Deliberately conservative vs measured persistent cost (28,416 B/token,
// about 116 MB recurrent state). Covers KV copy-on-write and Q8 snapshots.
pub const FLASH_CACHE_BYTES_PER_TOKEN: u64 = 196_608;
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
        cfg.num_attention_heads == 16
            && cfg.num_key_value_heads == 2
            && cfg.head_dim == 256
            && cfg.indexer_compress_ratio == 4,
        "Flash active-state paging requires qualified 16/2-head D256 ratio-4 geometry"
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
/// Persistent attention history Qwen4 keeps per token: BF16 K and V, raw
/// and block-pooled index keys on each QSA layer plus the embedded MTP layer
/// (11 x 2,368 B). Measured growth on M5 Max is about 24.4 KB per token.
pub const QWEN4_PERSISTENT_BYTES_PER_TOKEN: u64 = 26_048;
/// Request reservation per token: the persistent history plus five eighths
/// of it. Prefill appends no longer keep a second history copy, so with MTP
/// on M5 Max the peak footprint grows about 40.5 KB per context token
/// during prefill (136K to 502K: 41.2 to 55.1 GiB, which includes the
/// indexer scores the shared scratch also covers) and 26.3 KB during MTP
/// decoding; MLX's own peak grows 37.1 KB per token from 128K to 1M. This
/// covers a whole prefill per sequence without the scratch.
pub const QWEN4_CACHE_BYTES_PER_TOKEN: u64 = QWEN4_PERSISTENT_BYTES_PER_TOKEN * 13 / 8;
/// Request reservation per token without the MTP draft: the persistent
/// history plus three eighths of it. The prefill growth measured with MTP
/// (40.5 KB per context token above, 8 KB of it the scratch's indexer
/// scores) is ten eighths; the eighth over it is margin.
pub const QWEN4_UNDRAFTED_CACHE_BYTES_PER_TOKEN: u64 = QWEN4_PERSISTENT_BYTES_PER_TOKEN * 11 / 8;
/// What packed 8-bit keys and values ([`KvPrecision::Int8`]) take off a token's
/// history: each of the 11 layers keeps four rows of 256 values, 264 bytes a
/// row instead of 512. Only the stored rows shrink; what a prefill holds
/// beside them does not, so a reservation drops by this much and keeps its
/// margin. Measured on M5 Max 128 GiB with a DFlash2 draft, one request in a
/// fresh process, peak footprint over the idle one at 128K, 256K and 1M
/// tokens: 6.2, 9.1 and 28.1 GiB with BF16 rows, 4.8, 7.1 and 18.5 GiB
/// packed, that is 25.6 against 16.0 KB per token from 128K to 1M.
pub const QWEN4_PACKED_KV_SAVED_BYTES_PER_TOKEN: u64 = 11
    * 4
    * (2 * crate::models::flash_core::kv_pack::ROW as u64
        - crate::models::flash_core::kv_pack::PACKED_ROW as u64);
/// Per-sequence reservation without the MTP draft. The recurrent state of
/// the 30 linear-attention layers is about 62 MiB; this leaves room for its
/// copies. The 2 GiB with MTP also covers up to eight verification
/// snapshots and the old and new K/V handles a verification holds.
pub const QWEN4_UNDRAFTED_FIXED_BYTES_PER_SEQUENCE: u64 = 512 * MIB;
/// Prefill-chunk transient per token of context beyond what the process
/// footprint already shows and the chunk's QSA scores: the copy-on-write
/// history appends.
pub const QWEN4_PREFILL_BYTES_PER_CONTEXT_TOKEN: u64 = QWEN4_PERSISTENT_BYTES_PER_TOKEN / 8;

/// What one prefill forward holds beyond the process
/// footprint and the K/V it appends; `layer_major_rows` runs a window in
/// passes of that many rows. Measured per forward (MLX peak over the active
/// memory before it), 2048-token chunks resident and 16384-token windows
/// paged, contexts to 240K: at most 2.6 GB plus 13.6 KB per context token,
/// whatever the context capacity, every forward under this estimate by at
/// least 0.57 GB. Each row of a pass holds QSA scores over the context (4
/// bytes a token) beside twice the copy-on-write history appends; at 1M
/// context a 2048-token chunk adds 13.7 GiB over the footprint, under the
/// 17 GiB this estimates. The scores are counted for the rows a chunk has:
/// counted for a full chunk whatever its length, the last tokens of a 1M
/// prompt were refused over an estimate of 15 GiB for a one-token chunk.
pub(crate) fn prefill_peak(
    layer_major_rows: usize,
    kv_bytes_per_token: usize,
) -> crate::core::model::PrefillPeak {
    crate::core::model::PrefillPeak {
        // Gathers, expert and n-gram staging and the forward's own work.
        fixed_bytes: (512 * MIB + 32 * MIB) as usize,
        bytes_per_token: MIB as usize,
        pass_tokens: layer_major_rows,
        bytes_per_chunk_token: if layer_major_rows == 0 {
            0
        } else {
            super::text_model::LAYER_MAJOR_BYTES_PER_TOKEN
        },
        bytes_per_context_token: 2 * QWEN4_PREFILL_BYTES_PER_CONTEXT_TOKEN as usize,
        bytes_per_token_per_context_token: 4,
        kv_bytes_per_token,
    }
}

/// The peak the scheduler plans a chunk with. Request K/V paged to SSD does
/// not change what a chunk holds: QSA still scores the whole context from the
/// indexer state in memory and gathers a bounded key budget. Such a model
/// runs every chunk in one pass (`Qwen4TextModel::layer_major_rows`).
/// Measured as [`prefill_peak`] was, 2048-token chunks with request K/V
/// paged on M5 Max 128 GiB: 1.21 GiB at an empty context rising to 5.53 GiB
/// at 1M with experts resident, and at most 2.84 GiB to 200K with experts on
/// SSD; every forward under this estimate by at least 1.07 GiB. Without it
/// the governor falls back to a dense score matrix for every head, about
/// 60 GiB a chunk at 1M, and shrinks every chunk of a long prefill.
pub(crate) fn scheduler_prefill_peak(
    peak: crate::core::model::PrefillPeak,
    pages_request_kv: bool,
) -> crate::core::model::PrefillPeak {
    if pages_request_kv {
        crate::core::model::PrefillPeak {
            pass_tokens: 0,
            bytes_per_chunk_token: 0,
            ..peak
        }
    } else {
        peak
    }
}

pub(crate) fn qwen4_persistent_bytes_per_token(cfg: &FlashTextConfig) -> u64 {
    cfg.prefix_disk_cost(true).bytes_per_token as u64
}

/// Request-state reservation: Qwen4's own attention history, or the tiered
/// active-state contract when request KV is paged. A plan charges less for
/// [`KvPrecision::Int8`] and gives the model its own figure.
pub fn model_cache_cost(tiered: bool) -> (u64, u64) {
    request_cache_cost(tiered, true, KvPrecision::Bf16)
}

fn packed_saving(kv: KvPrecision) -> u64 {
    match kv {
        KvPrecision::Bf16 => 0,
        KvPrecision::Int8 => QWEN4_PACKED_KV_SAVED_BYTES_PER_TOKEN,
    }
}

/// Request-state reservation for a load with or without the MTP draft, whose
/// histories hold `kv` rows. One paged to the SSD keeps none of them in memory.
pub fn request_cache_cost(tiered: bool, draft: bool, kv: KvPrecision) -> (u64, u64) {
    if tiered {
        flash_cache_cost(tiered)
    } else if draft {
        (
            QWEN4_CACHE_BYTES_PER_TOKEN - packed_saving(kv),
            FLASH_FIXED_BYTES_PER_SEQUENCE,
        )
    } else {
        (
            QWEN4_UNDRAFTED_CACHE_BYTES_PER_TOKEN - packed_saving(kv),
            QWEN4_UNDRAFTED_FIXED_BYTES_PER_SEQUENCE,
        )
    }
}

/// The K/V precisions the family offers, and this start's default.
pub fn kv_precision_option() -> KvPrecisionOption {
    KvPrecisionOption {
        options: &[KvPrecision::Bf16, KvPrecision::Int8],
        default: super::text_model::default_kv_precision(),
    }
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

/// Whether the checkpoint is the uniform 4-bit one, which has no MTP head and
/// is drafted for by DFlash2.
fn drafts_with_dflash2(path: &Path) -> Result<bool> {
    let root: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(path.join("config.json"))?)?;
    Ok(super::config::uniform_affine4(&root))
}

/// Contexts a load that sets none may serve beyond the scheduler default,
/// largest first.
const DEFAULT_CONTEXT_STEPS: [usize; 3] = [262_144, 131_072, 65_536];
/// What a larger default context leaves unplanned, so that other processes
/// and the host's own use do not push the load onto a weaker plan.
const DEFAULT_CONTEXT_MARGIN: u64 = 4 * GIB;
/// Installed memory below which the default stays at the scheduler's: there
/// the margin is a few GiB at most, which other applications can take.
const DEFAULT_CONTEXT_MIN_RAM: u64 = 64 * GIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlanLayout {
    capability_rank: u8,
    residency: ExpertResidency,
    sequences: usize,
    resident_ple_bytes: u64,
    m5_projection_bytes: u64,
    resident_prefill_chunk: Option<usize>,
    pages_request_kv: bool,
}

/// The context a load serves when neither the load nor the launch sets one:
/// the largest step whose plan keeps everything the plan at
/// `request.max_cache_cap` keeps (resident experts, the M5 path and its MTP
/// tables, the resident n-gram table, concurrency and in-memory request KV)
/// and still leaves [`DEFAULT_CONTEXT_MARGIN`] unplanned; else that context,
/// which a machine with less than [`DEFAULT_CONTEXT_MIN_RAM`] always keeps.
/// `request.usable_bytes` should be what the machine admits, not what is free
/// now, so one machine always gets the same default.
pub fn default_context_cap(path: &Path, request: &Qwen4LoadRequest) -> Result<usize> {
    if request.physical_ram_bytes < DEFAULT_CONTEXT_MIN_RAM {
        return Ok(request.max_cache_cap);
    }
    let root: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(path.join("config.json"))?)?;
    let limit = super::config::from_root(&root)?.max_position_embeddings as usize;
    largest_default_context(request.max_cache_cap, limit, |cap| {
        let plan = Qwen4LoadPlan::inspect(
            path,
            &Qwen4LoadRequest {
                max_cache_cap: cap,
                ..request.clone()
            },
        )?;
        let unplanned = plan
            .residency
            .usable_bytes
            .saturating_sub(plan.residency.peak_bytes);
        Ok((plan.layout(), unplanned))
    })
}

/// [`default_context_cap`] over a planner returning each context's layout
/// and unplanned bytes.
fn largest_default_context<L: PartialEq>(
    base: usize,
    limit: usize,
    plan: impl Fn(usize) -> Result<(L, u64)>,
) -> Result<usize> {
    let (layout, _) = plan(base)?;
    for step in DEFAULT_CONTEXT_STEPS {
        if step <= base || step > limit {
            continue;
        }
        if let Ok((larger, unplanned)) = plan(step) {
            if larger == layout && unplanned >= DEFAULT_CONTEXT_MARGIN {
                return Ok(step);
            }
        }
    }
    Ok(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_m5_path_streams_the_ngram_table_unless_the_user_chose() {
        use NgramTableMode::{Resident, Stream};
        let (table, ram) = (10 * GIB, 128 * GIB);
        assert_eq!(default_ngram_table(table, ram, true), Stream);
        assert_eq!(default_ngram_table(table, ram, false), Resident);
        assert_eq!(default_ngram_table(table, 32 * GIB, false), Stream);
    }

    #[test]
    fn prefill_peak_counts_scores_for_the_rows_of_the_chunk() {
        let gib = |bytes: usize| bytes as f64 / GIB as f64;
        let peak = prefill_peak(0, 26_048);
        // A full chunk at 1M: as measured against (13.7 GiB), unchanged.
        let full = gib(peak.transient_bytes(2048, 1_018_148));
        assert!((16.0..17.5).contains(&full), "{full} GiB");
        // The one-token chunk that ends a 1M prompt holds one row of scores
        // and the history copies, not a full chunk's 8 GiB of scores.
        let last = gib(peak.transient_bytes(1, 1_018_148));
        assert!((6.5..7.5).contains(&last), "{last} GiB");
        // Halving a chunk gives back its share, so a chunk can be shrunk to
        // fit.
        let half = gib(peak.transient_bytes(1024, 1_018_148));
        assert!(full - half > 4.5, "{full} -> {half} GiB");
        // Layer-major windows hold one pass of rows, as before.
        let windowed = prefill_peak(2048, 26_048);
        assert_eq!(
            windowed.transient_bytes(16_384, 240_000) - windowed.transient_bytes(16_384, 0),
            240_000 * (2048 * 4 + 2 * QWEN4_PREFILL_BYTES_PER_CONTEXT_TOKEN as usize)
        );
    }

    #[test]
    fn paged_request_kv_keeps_a_measured_prefill_peak() {
        let gib = |bytes: usize| bytes as f64 / GIB as f64;
        let kv = 26_048;
        // Resident request K/V: the plan's peak as it is.
        let windowed = prefill_peak(2048, kv);
        assert_eq!(scheduler_prefill_peak(windowed, false), windowed);

        // Paged: one pass a chunk, whatever windows the plan chose.
        let paged = scheduler_prefill_peak(windowed, true);
        assert_eq!(paged, prefill_peak(0, kv));
        // Above what a 2048-token chunk measured (GiB) at each context.
        for (context, measured) in [(0, 1.21), (491_520, 2.91), (1_015_808, 5.53)] {
            let planned = gib(paged.transient_bytes(2048, context));
            assert!(planned >= measured + 1.0, "{context}: {planned} GiB");
        }
        // And far below a dense score matrix for 16 heads at 1M (61 GiB).
        assert!(gib(paged.transient_bytes(2048, 1_015_808)) < 20.0);
    }

    #[test]
    fn default_context_is_the_largest_step_that_keeps_the_plan_with_margin() {
        // Layout 0 is the base plan; a planner gives each context a layout
        // and its unplanned bytes.
        let pick = |limit: usize, planner: fn(usize) -> (u8, u64)| {
            largest_default_context(32_768, limit, |cap| Ok(planner(cap))).unwrap()
        };
        let roomy = |cap: usize| (0, 40 * GIB - cap as u64 * 64 * 1024);
        assert_eq!(pick(1 << 20, roomy), 262_144);
        // A step past the model's context is never offered.
        assert_eq!(pick(131_072, roomy), 131_072);
        // Too little room left at 256K and 128K.
        let tight = |cap: usize| (0, (10 * GIB).saturating_sub(cap as u64 * 50 * 1024));
        assert_eq!(pick(1 << 20, tight), 65_536);
        // A larger context that changes the plan (fewer sequences, a
        // streamed table) is refused even with room to spare.
        let changes = |cap: usize| (u8::from(cap > 65_536), 40 * GIB);
        assert_eq!(pick(1 << 20, changes), 65_536);
        let small = |_: usize| (0, 2 * GIB);
        assert_eq!(pick(1 << 20, small), 32_768);
        // A base that does not plan is an error, a step that does not is skipped.
        assert!(
            largest_default_context(32_768, 1 << 20, |_| -> Result<(u8, u64)> {
                anyhow::bail!("does not fit")
            })
            .is_err()
        );
        assert_eq!(
            largest_default_context(32_768, 1 << 20, |cap| {
                anyhow::ensure!(cap < 262_144, "does not fit");
                Ok((0u8, 40 * GIB))
            })
            .unwrap(),
            131_072
        );
    }

    fn qwen4_root() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen4_moe/config.json"
        ))
        .unwrap()
    }

    fn checkpoint_accepts(root: &serde_json::Value) -> bool {
        let cfg = super::super::config::from_root(root).unwrap();
        validate_checkpoint(root, &cfg).is_ok()
    }

    /// A checkpoint of only the tensor inventory planning needs, with sparse
    /// weights.
    fn planned_checkpoint(expert_bytes: u64, vision_bytes: u64) -> Result<std::path::PathBuf> {
        use std::fs;
        use std::io::Write;

        let root = std::env::temp_dir().join(format!("ironmlx-plan-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&root)?;
        fs::write(root.join("config.json"), serde_json::to_vec(&qwen4_root())?)?;
        let end = 8 + expert_bytes;
        let mut tensors = serde_json::json!({
            "model.embed_tokens.weight": {"dtype":"U8","shape":[8],"data_offsets":[0,8]},
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": {
                "dtype":"U8","shape":[expert_bytes],"data_offsets":[8,end]
            }
        });
        if vision_bytes > 0 {
            tensors["vision_tower.patch_embed.proj.weight"] = serde_json::json!({
                "dtype":"U8","shape":[vision_bytes],"data_offsets":[end,end + vision_bytes]
            });
        }
        let mut header = serde_json::to_vec(&tensors)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = fs::File::create(root.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.set_len(8 + header.len() as u64 + end + vision_bytes)?;
        Ok(root)
    }

    #[test]
    fn a_smaller_prefill_chunk_keeps_experts_resident() -> Result<()> {
        let root = planned_checkpoint(18 * GIB, 0)?;
        let request =
            |usable: u64, chunk: usize| Qwen4LoadRequest::new(usable, 1, 16_384, chunk, 0);
        // What a resident load needs with each chunk.
        let peak = |chunk: usize| -> Result<u64> {
            let plan = Qwen4LoadPlan::inspect(&root, &request(64 * GIB, chunk))?;
            assert_eq!(plan.residency.mode, ExpertResidency::Full);
            assert_eq!(plan.resident_prefill_chunk, None);
            Ok(plan.residency.peak_bytes)
        };
        let outcome = |request: &Qwen4LoadRequest| -> Result<(ExpertResidency, Option<usize>)> {
            let plan = Qwen4LoadPlan::inspect(&root, request)?;
            assert!(plan.residency.peak_bytes <= request.usable_bytes);
            Ok((plan.residency.mode, plan.resident_prefill_chunk))
        };
        use ExpertResidency::{Full, Ssd};

        // A machine that already keeps them runs the requested chunk.
        assert_eq!(outcome(&request(peak(2048)?, 2048))?, (Full, None));
        // Otherwise the largest chunk that fits is taken, down to 256.
        assert_eq!(
            outcome(&request(peak(2048)? - 1, 2048))?,
            (Full, Some(1024))
        );
        assert_eq!(outcome(&request(peak(512)?, 2048))?, (Full, Some(512)));
        assert_eq!(outcome(&request(peak(256)?, 2048))?, (Full, Some(256)));
        assert_eq!(outcome(&request(peak(256)? - 1, 2048))?, (Ssd, None));
        // Never a larger chunk than the requested one.
        assert_eq!(outcome(&request(peak(512)? - 1, 512))?, (Full, Some(256)));
        assert_eq!(outcome(&request(peak(256)? - 1, 256))?, (Ssd, None));

        // Paged experts, a draft, request K/V on the SSD and a prompt kept
        // whole all leave the request as it is.
        let tight = request(peak(512)?, 2048);
        let mut paged = tight.clone();
        paged.expert_residency = Ssd;
        assert_eq!(outcome(&paged)?, (Ssd, None));
        let mut drafted = tight.clone();
        drafted.draft_bytes = 1;
        assert_eq!(outcome(&drafted)?, (Ssd, None));
        let mut tiered = tight.clone();
        tiered.active_pages = Some(crate::core::active_pages::ActivePagesConfig::for_memory(
            root.join("pages"),
            128 * GIB,
        ));
        assert_eq!(
            Qwen4LoadPlan::inspect(&root, &tiered)?.resident_prefill_chunk,
            None
        );
        assert_eq!(outcome(&request(peak(512)?, 0))?, (Ssd, None));

        // `full` takes the smaller chunk too, and still refuses past it.
        let mut full = tight.clone();
        full.expert_residency = Full;
        assert_eq!(outcome(&full)?, (Full, Some(512)));
        full.usable_bytes = peak(256)? - 1;
        assert!(Qwen4LoadPlan::inspect(&root, &full).is_err());

        // The model runs no chunk past the planned one, a whole prompt least.
        use super::super::text_model::limited_chunk;
        for (configured, ran) in [(2048, 512), (512, 512), (128, 128), (0, 512)] {
            assert_eq!(limited_chunk(configured, Some(512)), ran);
            assert_eq!(limited_chunk(configured, None), configured);
        }

        // A default context never grows at the price of a smaller chunk.
        let kept = Qwen4LoadPlan::inspect(&root, &request(peak(2048)?, 2048))?;
        let lowered = Qwen4LoadPlan::inspect(&root, &tight)?;
        assert!(kept.layout() != lowered.layout());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn auto_residency_lends_experts_to_images_or_leaves_them_room() -> Result<()> {
        use ExpertResidency::{Auto, Full, Ssd};
        let root = planned_checkpoint(18 * GIB, GIB)?;
        // A long context, whose scores a smaller chunk shrinks by gigabytes.
        let plan = |usable: u64, chunk: usize, mode: ExpertResidency| {
            let mut request = Qwen4LoadRequest::new(usable, 1, 262_144, chunk, 0);
            request.expert_residency = mode;
            Qwen4LoadPlan::inspect(&root, &request)
        };
        let full = |chunk| plan(128 * GIB, chunk, Full);
        let peak = |chunk| -> Result<u64> { Ok(full(chunk)?.residency.peak_bytes) };
        let outcome = |usable, mode| -> Result<(ExpertResidency, Option<usize>)> {
            let plan = plan(usable, 2048, mode)?;
            Ok((plan.residency.mode, plan.resident_prefill_chunk))
        };
        // A load that fits as requested stays as it was, room or not.
        assert_eq!(outcome(peak(2048)?, Auto)?, (Full, None));
        // `full` puts text speed first.
        assert_eq!(outcome(peak(1024)?, Full)?, (Full, Some(1024)));
        assert_eq!(outcome(peak(256)?, Full)?, (Full, Some(256)));
        if full(2048)?.lendable_layers > 0 {
            // The encode borrows its room: the largest chunk that fits.
            assert_eq!(outcome(peak(1024)?, Auto)?, (Full, Some(1024)));
            assert_eq!(outcome(peak(256)?, Auto)?, (Full, Some(256)));
            assert_eq!(outcome(peak(256)? - 1, Auto)?, (Ssd, None));
        } else {
            // An M5 test host: the largest chunk that leaves the room.
            let roomy = peak(256)? + IMAGE_ROOM_BYTES;
            assert!(roomy < peak(2048)?);
            assert_eq!(outcome(roomy, Auto)?, (Full, Some(256)));
            assert_eq!(outcome(roomy - 1, Auto)?, (Ssd, None));
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn only_a_plain_resident_load_that_reads_images_lends_experts() -> Result<()> {
        let with_vision = planned_checkpoint(18 * GIB, GIB)?;
        let text_only = planned_checkpoint(18 * GIB, 0)?;
        let mut request = Qwen4LoadRequest::new(64 * GIB, 1, 16_384, 1024, 0);
        let lends = |root: &Path, request: &Qwen4LoadRequest| -> Result<usize> {
            Ok(Qwen4LoadPlan::inspect(root, request)?.lendable_layers)
        };
        let plain = Qwen4LoadPlan::inspect(&with_vision, &request)?;
        let expected = if plain.m5.is_enabled() {
            0
        } else {
            super::super::expert_loan::LENDABLE_LAYERS
        };
        assert_eq!(plain.lendable_layers, expected);
        assert_eq!(lends(&text_only, &request)?, 0);
        request.draft_bytes = GIB;
        assert_eq!(lends(&with_vision, &request)?, 0);
        request.draft_bytes = 0;
        request.active_pages = Some(crate::core::active_pages::ActivePagesConfig::for_memory(
            with_vision.join("pages"),
            128 * GIB,
        ));
        assert_eq!(lends(&with_vision, &request)?, 0);
        request.active_pages = None;
        request.expert_residency = ExpertResidency::Ssd;
        assert_eq!(lends(&with_vision, &request)?, 0);
        std::fs::remove_dir_all(with_vision)?;
        std::fs::remove_dir_all(text_only)?;
        Ok(())
    }

    #[test]
    fn ordinary_load_accounts_for_draft_weights_and_request_state() -> Result<()> {
        use super::super::text_model::FlashVerifyOrder;
        use std::fs;

        // Force SSD experts so this exercises the ordinary path even on an M5
        // host.
        let root = planned_checkpoint(65536, 0)?;
        let mut request = Qwen4LoadRequest::new(32 * GIB, 2, 4096, 512, 0);
        request.expert_residency = ExpertResidency::Ssd;
        let unset = Qwen4LoadPlan::inspect(&root, &request)?;
        request.kv_precision = Some(KvPrecision::Bf16);
        let plain = Qwen4LoadPlan::inspect(&root, &request)?;
        // Each load carries its own K/V precision.
        request.kv_precision = Some(KvPrecision::Int8);
        let packed = Qwen4LoadPlan::inspect(&root, &request)?;
        request.active_pages = Some(crate::core::active_pages::ActivePagesConfig::for_memory(
            root.join("pages"),
            128 * GIB,
        ));
        let paged = Qwen4LoadPlan::inspect(&root, &request)?;
        request.active_pages = None;
        request.kv_precision = Some(KvPrecision::Bf16);
        request.draft_bytes = 256 * MIB;
        let drafted = Qwen4LoadPlan::inspect(&root, &request)?;
        request.execution.verify_order = FlashVerifyOrder::Token;
        let serial = Qwen4LoadPlan::inspect(&root, &request)?;
        request.usable_bytes = plain.residency.peak_bytes;
        request.max_sequences = 1;
        request.draft_bytes = request.usable_bytes;
        let over_budget = Qwen4LoadPlan::inspect(&root, &request);
        fs::remove_dir_all(root)?;

        assert_eq!(
            plain.request_cache_cost,
            request_cache_cost(false, false, KvPrecision::Bf16)
        );
        let report = |requested, mode| KvPrecisionReport { requested, mode };
        // A load that does not choose keeps 8-bit rows.
        assert_eq!(
            unset.kv_precision,
            report(KvPrecision::Int8, KvPrecision::Int8)
        );
        assert_eq!(
            plain.kv_precision,
            report(KvPrecision::Bf16, KvPrecision::Bf16)
        );
        assert_eq!(
            packed.kv_precision,
            report(KvPrecision::Int8, KvPrecision::Int8)
        );
        // Both sequences' reservations shrink, and so does the transient.
        assert_eq!(
            packed.request_cache_cost,
            request_cache_cost(false, false, KvPrecision::Int8)
        );
        assert!(
            plain.residency.peak_bytes - packed.residency.peak_bytes
                >= 2 * 4096 * QWEN4_PACKED_KV_SAVED_BYTES_PER_TOKEN
        );
        // A history on the SSD keeps the rows the load asked for.
        assert_eq!(
            paged.kv_precision,
            report(KvPrecision::Int8, KvPrecision::Int8)
        );
        assert_eq!(paged.request_cache_cost, flash_cache_cost(true));
        let (per_token, fixed) = request_cache_cost(false, true, KvPrecision::Bf16);
        // Without the M5 window DFlash2 decodes one request at a time, so the
        // plan holds one of the two sequences asked for.
        let (plain_per_token, plain_fixed) = plain.request_cache_cost;
        for plan in [drafted, serial] {
            assert_eq!(plan.request_cache_cost, (per_token, fixed));
            assert_eq!(plan.residency.sequences, 1);
            assert_eq!(
                plan.residency.peak_bytes + 2 * (plain_per_token * 4096 + plain_fixed),
                plain.residency.peak_bytes + 256 * MIB + per_token * 4096 + fixed
            );
        }
        assert!(over_budget.is_err());
        Ok(())
    }

    #[test]
    fn request_kv_on_the_ssd_leaves_the_window_room_to_the_experts() -> Result<()> {
        let root = planned_checkpoint(18 * GIB, 0)?;
        let plan = |usable: u64, kv: KvPrecision| {
            let mut request = Qwen4LoadRequest::new(usable, 1, 524_288, 2048, 0);
            request.expert_residency = ExpertResidency::Ssd;
            request.kv_precision = Some(kv);
            request.active_pages = Some(crate::core::active_pages::ActivePagesConfig::for_memory(
                root.join("pages"),
                128 * GIB,
            ));
            Qwen4LoadPlan::inspect(&root, &request)
        };
        // From the least such a load runs in, across the budgets where a
        // layer-major window it never runs would only just fit.
        let least = (1..=64 * 8)
            .map(|step| step * GIB / 8)
            .find(|&usable| plan(usable, KvPrecision::Bf16).is_ok())
            .context("no budget fits")?;
        for step in 0..64 {
            let usable = least + step * 64 * MIB;
            let wide = plan(usable, KvPrecision::Bf16)?;
            let packed = plan(usable, KvPrecision::Int8)?;
            let cache = |plan: &Qwen4LoadPlan| plan.residency.resident_expert_bytes;
            assert!(
                cache(&packed) >= cache(&wide),
                "{} MiB: {} < {}",
                usable / MIB,
                cache(&packed),
                cache(&wide)
            );
            // Every byte of a larger budget goes to the experts.
            assert_eq!(
                cache(&wide),
                cache(&plan(least, KvPrecision::Bf16)?) + step * 64 * MIB
            );
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn expert_cache_defaults_to_the_plan_headroom() {
        for usable in [24 * GIB, 56 * GIB, 100 * GIB] {
            assert_eq!(
                Qwen4LoadRequest::new(usable, 1, 4096, 512, 0).expert_cache_limit_bytes,
                u64::MAX
            );
        }
    }

    #[test]
    fn qwen4_state_cost_follows_its_attention_geometry() {
        let root = qwen4_root();
        let cfg = super::super::config::from_root(&root).unwrap();
        assert_eq!(qwen4_persistent_bytes_per_token(&cfg), 26_048);
        let draft = cfg.prefix_disk_cost(true);
        let plain = cfg.prefix_disk_cost(false);
        assert!(draft.bytes_per_token > plain.bytes_per_token);
        assert!(draft.fixed_bytes_per_sequence > 0);
        // Ten attention layers store four packed rows a token.
        assert_eq!(cfg.packed_kv_saved_bytes_per_token(), 10 * 4 * 248);
        // A stored sequence excludes the in-flight verifier copies.
        assert!(
            draft.bytes_per_token < request_cache_cost(false, true, KvPrecision::Bf16).0 as usize
        );
        assert_eq!(
            request_cache_cost(false, true, KvPrecision::Bf16),
            (42_328, FLASH_FIXED_BYTES_PER_SEQUENCE)
        );
        assert_eq!(model_cache_cost(true).0, 16_384);
        // Packed 8-bit rows take 248 bytes off each of a token's 44 rows,
        // with or without the draft; histories on the SSD stay as they are.
        assert_eq!(
            request_cache_cost(false, true, KvPrecision::Int8).0,
            42_328 - 10_912
        );
        assert_eq!(
            request_cache_cost(false, false, KvPrecision::Int8).0,
            35_816 - 10_912
        );
        assert_eq!(
            request_cache_cost(false, true, KvPrecision::Int8).1,
            request_cache_cost(false, true, KvPrecision::Bf16).1
        );
        assert_eq!(
            request_cache_cost(true, true, KvPrecision::Int8),
            request_cache_cost(true, true, KvPrecision::Bf16)
        );

        // SSD KV paging accepts Qwen4's 16 query heads, not arbitrary ones.
        let active = crate::core::active_pages::ActivePagesConfig::for_memory(
            std::env::temp_dir().join("qwen4-active-geometry"),
            128 * GIB,
        );
        validate_active_config(&active, &cfg).unwrap();
        let mut wide = cfg.clone();
        wide.num_attention_heads = 32;
        assert!(validate_active_config(&active, &wide).is_err());
    }

    #[test]
    fn mixed_expert_quantization_is_not_lent() {
        let mut root = qwen4_root();
        let bits = serde_json::json!({"group_size": 64, "bits": 6});
        root["quantization"]["model.layers.3.mlp.gate"] = bits.clone();
        assert!(uniform_experts(&root));
        root["quantization"]["model.layers.3.mlp.switch_mlp.up_proj"] = bits;
        assert!(!uniform_experts(&root));
    }

    #[test]
    fn checkpoint_geometry_is_qwen4_only() {
        assert!(checkpoint_accepts(&qwen4_root()));
        let mut flash_width = qwen4_root();
        flash_width["text_config"]["hidden_size"] = 2560.into();
        assert!(!checkpoint_accepts(&flash_width));
    }

    #[test]
    fn qwen4_checkpoint_rejects_unsupported_mtp_quantization_and_vision() {
        let mut two_mtp_layers = qwen4_root();
        two_mtp_layers["text_config"]["mtp_num_hidden_layers"] = 2.into();
        assert!(!checkpoint_accepts(&two_mtp_layers));

        let mut flash_quant_group = qwen4_root();
        flash_quant_group["quantization"]["group_size"] = 32.into();
        assert!(!checkpoint_accepts(&flash_quant_group));

        let mut eight_bit = qwen4_root();
        eight_bit["quantization"]["bits"] = 8.into();
        assert!(!checkpoint_accepts(&eight_bit));

        let mut deep_vision = qwen4_root();
        deep_vision["vision_config"]["depth"] = 32.into();
        assert!(!checkpoint_accepts(&deep_vision));

        let mut text_only = qwen4_root();
        text_only.as_object_mut().unwrap().remove("vision_config");
        assert!(checkpoint_accepts(&text_only));
    }
}
