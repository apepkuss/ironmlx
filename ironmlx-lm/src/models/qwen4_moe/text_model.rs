//! Flash-Next text graph. Metadata-only memory admission lives in load_plan;
//! runtime request/cache adaptation is kept separate from the native graph.
use super::{
    attention::{QsaAttention, QsaState},
    config::FlashTextConfig,
    hyper::HyperConnection,
    math::capture_hc_mean_on,
    paged_moe::PagedMoe,
    ple::PleLayer,
    ple_rows::PleRows,
    qwen4_m5::Qwen4M5Profile,
    window_tree,
};
use crate::core::load_observer::CancelFlag;
pub use crate::models::flash_core::layer_state::{FlashCache, FlashCacheSnapshot};
pub(crate) use crate::models::flash_core::layer_state::{LayerSnapshot, LayerState};
use crate::{
    core::{
        cache::GatedDeltaCache,
        paged_experts::{ExpertCacheStats, ExpertTableSpec, PagedExperts},
        residency::KvPrecision,
        tensor_file::ModelTensorFiles,
        Loader,
    },
    models::qwen3_5_moe::SparseMoeBlock,
    nn::{Embedding, GatedDeltaNet, Linear},
};
use anyhow::{ensure, Context, Result};
use mlx::{Array, Dtype, StreamOrDevice};
use std::sync::{Arc, Mutex};

enum Attention {
    Linear(Box<super::qwen4_m5::Delta>),
    Sparse(Box<QsaAttention>),
}
enum Moe {
    Resident(Arc<Mutex<SparseMoeBlock>>),
    Qwen4M5(Box<super::qwen4_m5::Experts>),
    Paged(Box<PagedMoe>),
}
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct ExpertPagingOptions {
    pub cache_bytes: usize,
    pub staging_bytes: usize,
    pub pack_bytes: usize,
    /// The configured prefill chunk. A longer window runs layer by layer
    /// over chunks of this many tokens, so each layer's experts are read
    /// once per window instead of once per chunk. 0: every window is one
    /// pass.
    pub prefill_rows: usize,
}
/// Chunks of [`ExpertPagingOptions::prefill_rows`] the scheduler sends in
/// one layer-major window.
pub(super) const LAYER_MAJOR_CHUNKS: usize = 8;

/// `configured` within `limit`; a configured 0 is a whole prompt.
pub(super) fn limited_chunk(configured: usize, limit: Option<usize>) -> usize {
    match limit {
        Some(limit) if configured == 0 || configured > limit => limit,
        _ => configured,
    }
}
/// Kept per window token across a layer-major window: the hyper-connection
/// streams before and after a layer, and the window's output.
pub(super) const LAYER_MAJOR_BYTES_PER_TOKEN: usize = 64 << 10;
/// Order in which a speculative window is verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlashVerifyOrder {
    #[default]
    Layer,
    Token,
}
/// Whether batches above one row run paged experts as one native group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlashPagedBatching {
    /// Native on a qualified GPU, per-row elsewhere.
    #[default]
    Auto,
    On,
    Off,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4ExecutionOptions {
    pub verify_order: FlashVerifyOrder,
    pub paged_batching: FlashPagedBatching,
}
impl Qwen4ExecutionOptions {
    /// Optional explicit process configuration. Invalid settings are errors.
    pub fn from_environment() -> Result<Self> {
        let verify_order = match std::env::var("IRONMLX_FLASH_VERIFY_ORDER")
            .unwrap_or_else(|_| "layer".to_owned())
            .as_str()
        {
            "layer" => FlashVerifyOrder::Layer,
            "token" => FlashVerifyOrder::Token,
            _ => anyhow::bail!("IRONMLX_FLASH_VERIFY_ORDER must be layer or token"),
        };
        let paged_batching = match std::env::var("IRONMLX_FLASH_PAGED_BATCHING")
            .unwrap_or_else(|_| "auto".to_owned())
            .as_str()
        {
            "auto" => FlashPagedBatching::Auto,
            "on" => FlashPagedBatching::On,
            "off" => FlashPagedBatching::Off,
            _ => anyhow::bail!("IRONMLX_FLASH_PAGED_BATCHING must be auto, on or off"),
        };
        Ok(Self {
            verify_order,
            paged_batching,
        })
    }
}
struct Layer {
    /// Dropped and compiled again with the experts it holds (`expert_loan`).
    decode: Mutex<Option<mlx::compile::CompiledFn>>,
    sparse_decode: Mutex<Option<super::ordinary_decode::SparseBlock>>,
    linear_block: Option<super::qwen4_m5::LinearBlock>,
    batch_linear_block: Option<super::qwen4_m5::BatchLinearBlock>,
    window_rows_block: Option<super::qwen4_m5::WindowRowsLinearBlock>,
    attention: Attention,
    ple: Option<PleLayer>,
    attn_hc: HyperConnection,
    mlp_hc: HyperConnection,
    mlp: Moe,
}
impl Layer {
    /// The single-token graphs. They hold the weights they were traced with.
    fn compile_decode(&self, index: i32) -> Result<()> {
        let Moe::Resident(experts) = &self.mlp else {
            return Ok(());
        };
        let attn = self
            .attn_hc
            .plain_weights()
            .context("missing attention mixer")?;
        let mlp = self.mlp_hc.plain_weights().context("missing MLP mixer")?;
        let poisoned = || anyhow::anyhow!("decode graph poisoned");
        match &self.attention {
            Attention::Linear(delta) => {
                *self.decode.lock().map_err(|_| poisoned())? =
                    Some(super::ordinary_decode::compile_layer(
                        attn,
                        delta.plain_weights().context("missing GDN")?,
                        mlp,
                        experts.clone(),
                        index,
                    )?);
            }
            Attention::Sparse(_) => {
                *self.sparse_decode.lock().map_err(|_| poisoned())? = Some(
                    super::ordinary_decode::compile_sparse(attn, mlp, experts.clone(), index)?,
                );
            }
        }
        Ok(())
    }
    /// The routed experts' tensors, if the loan can rebuild them.
    fn split_experts(
        &self,
    ) -> Result<
        Option<(
            super::expert_loan::LayerExperts,
            crate::core::weights::QuantMeta,
        )>,
    > {
        let Moe::Resident(experts) = &self.mlp else {
            return Ok(None);
        };
        let experts = experts
            .lock()
            .map_err(|_| anyhow::anyhow!("experts poisoned"))?;
        Ok(experts.routed().and_then(|routed| routed.split_affine()))
    }
    /// Runs the single-token graphs' first trace.
    fn trace_decode(&self, cfg: &FlashTextConfig) -> Result<()> {
        if cfg.hidden_size != 2048
            || cfg.hc_count != 4
            || cfg.linear_num_key_heads != 16
            || cfg.linear_num_value_heads != 32
            || cfg.linear_key_head_dim != 128
            || cfg.linear_value_head_dim != 128
            || cfg.linear_conv_kernel_dim != 4
        {
            return Ok(());
        }
        let zeros = |shape: &[i32], dtype| {
            Array::zeros(shape, dtype)?.contiguous_on(false, StreamOrDevice::Default)
        };
        let poisoned = || anyhow::anyhow!("decode graph poisoned");
        let hidden = zeros(&[1, 1, 8192], Dtype::Bfloat16)?;
        if let Some(graph) = &*self.decode.lock().map_err(|_| poisoned())? {
            let conv = zeros(&[1, 3, 8192], Dtype::Bfloat16)?;
            let state = zeros(&[1, 32, 128, 128], Dtype::Float32)?;
            graph.invoke_metal_block(&[&hidden, &conv, &state])?;
        }
        if let Some(block) = &*self.sparse_decode.lock().map_err(|_| poisoned())? {
            let gate = zeros(&[1, 1, 4], Dtype::Bfloat16)?;
            let branch = zeros(&[1, 1, 2048], Dtype::Bfloat16)?;
            block.before_attention.invoke_metal_block(&[&hidden])?;
            block
                .after_attention
                .invoke_metal_block(&[&hidden, &gate, &branch])?;
        }
        Ok(())
    }
    /// Whether the layer reads the streams themselves before its first
    /// mixer (the n-gram embedding does).
    fn reads_streams(&self, state: &LayerState) -> bool {
        self.ple.is_some() && matches!(state, LayerState::Linear { ple: Some(_), .. })
    }
}

/// What a layer hands to the next.
enum LayerOutput {
    Streams(Array),
    /// The expert output and the branch it returns to, not yet joined into
    /// the streams. The next layer's first mixer makes that residual update
    /// and its own normalization in one pass over the streams, where the
    /// two separately take two; the values are the same.
    Open(super::hyper::HyperBranch, Array),
}

pub struct FlashOutput {
    pub logits: Array,
    pub captures: Vec<Array>,
}
pub struct FlashHiddenOutput {
    pub hidden: Array,
    pub captures: Vec<Array>,
}

/// One request's part of a verification window that several share.
pub(super) struct SharedLane {
    /// `[1, rows]`.
    pub(super) ids: Array,
    /// [`Qwen4TextModel::start_window_on`]'s outputs, if it ran.
    pub(super) started: Option<Vec<Array>>,
    pub(super) tree: std::rc::Rc<window_tree::WindowTree>,
    /// `[3, 1, rows]`.
    pub(super) positions: Array,
    pub(super) cache: FlashCache,
}

pub(crate) type GroupPrefixes = Vec<Vec<Vec<LayerSnapshot>>>;
type GroupOutput = (Vec<FlashHiddenOutput>, GroupPrefixes);
pub struct Qwen4TextModel {
    pub(super) m1_draft: std::sync::OnceLock<std::sync::Weak<()>>,
    pub(super) dflash_instance: Option<crate::models::dflash2::DFlash2Instance>,
    embedding: Embedding,
    layers: Vec<Layer>,
    pub(super) mixer: HyperConnection,
    pub(super) head: Linear,
    pub config: FlashTextConfig,
    pub(crate) active_pages: Option<Arc<crate::core::active_pages::ActivePagesPool>>,
    pub(crate) paging_telemetry: Arc<crate::core::paging_stats::PagingTelemetry>,
    /// Checkpoint files read while the model runs.
    pub(super) files: Arc<ModelTensorFiles>,
    pub(crate) instance: Arc<()>,
    pub(crate) artifact_identity: String,
    pub(crate) resident_bytes: usize,
    pub(crate) quant: Option<crate::core::weights::QuantMeta>,
    pub(super) experts: Option<Arc<Mutex<PagedExperts>>>,
    /// The last layers' experts, where the plan lends them to image encodes.
    pub(super) expert_loan: Option<Mutex<super::expert_loan::ExpertLoan>>,
    pub(super) qwen4_m5: Qwen4M5Profile,
    /// Bytes of the resident n-gram table; 0 while its rows are streamed.
    resident_ple_bytes: std::sync::atomic::AtomicU64,
    pub(crate) layer_major_verify: bool,
    pub(crate) native_paged_batching: bool,
    pub(crate) native_batch_unqualified: bool,
    pub(crate) vision: crate::models::vision::VisionSlot,
    pub(crate) vision_config: Option<crate::models::qwen3_5::VisionConfig>,
    // Kept until model teardown; does not own KV or paged expert buffers.
    _weight_residency: Option<mlx::memory::WeightResidency>,
    /// The experts' lease where [`Self::finish_load`] rearranged them.
    expert_residency: Option<mlx::memory::WeightResidency>,
    weight_residency_report: Option<crate::core::residency::ResidentModel>,
    residency_binding_status: std::sync::atomic::AtomicU8,
    pub(crate) qsa_scratch_bytes: usize,
    pub(crate) mtp_enabled: std::sync::atomic::AtomicBool,
    /// [`ExpertPagingOptions::prefill_rows`]; 0 without paged experts.
    layer_major_rows: usize,
    /// The placeholder an image embedding replaces; -1 if none.
    image_token_id: i32,
    /// The load plan's prefill transient; `None` for a model built outside
    /// a load plan.
    pub(super) prefill_peak: Option<crate::core::model::PrefillPeak>,
    /// What the load plan leaves for one prefill chunk's working memory.
    pub(super) prefill_room_bytes: usize,
    /// The largest prefill chunk the load plan has memory for, when it is
    /// smaller than the configured one.
    pub(super) prefill_chunk_limit: Option<usize>,
    /// Per-token and per-sequence request reservation of an untiered load,
    /// as its plan made it.
    pub(super) request_cache_cost: (usize, usize),
    /// The precision its load decided for attention keys and values.
    pub(super) kv_precision: KvPrecision,
}

static DEFAULT_PACKED_KV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The K/V precision of loads that do not choose one: 8-bit rows unless the
/// start asked otherwise (`--kv-quant bf16`).
/// Set it before planning a load: a model keeps the precision of its plan.
pub fn set_default_kv_precision(kv: KvPrecision) {
    DEFAULT_PACKED_KV.store(
        kv == KvPrecision::Int8,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// See [`set_default_kv_precision`]; `IRONMLX_QWEN4_KV_INT8=0` keeps 16-bit
/// rows for tests.
pub fn default_kv_precision() -> KvPrecision {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if DEFAULT_PACKED_KV.load(std::sync::atomic::Ordering::Relaxed)
        && *ENV.get_or_init(|| std::env::var("IRONMLX_QWEN4_KV_INT8").map_or(true, |v| v != "0"))
    {
        KvPrecision::Int8
    } else {
        KvPrecision::Bf16
    }
}

impl Qwen4TextModel {
    pub(super) fn compile_layer_decode(&self, index: usize) -> Result<()> {
        self.layers[index].compile_decode(index as i32)
    }
    pub(super) fn drop_layer_experts(&self, index: usize) -> Result<()> {
        let layer = &self.layers[index];
        let poisoned = || anyhow::anyhow!("lent layer poisoned");
        *layer.decode.lock().map_err(|_| poisoned())? = None;
        *layer.sparse_decode.lock().map_err(|_| poisoned())? = None;
        if let Moe::Resident(experts) = &layer.mlp {
            experts.lock().map_err(|_| poisoned())?.set_routed(None);
        }
        Ok(())
    }
    pub(super) fn install_layer_experts(
        &self,
        index: usize,
        arrays: [Array; 9],
        quant: crate::core::weights::QuantMeta,
    ) -> Result<()> {
        let layer = &self.layers[index];
        let Moe::Resident(experts) = &layer.mlp else {
            anyhow::bail!("layer {index} has no resident experts");
        };
        let routed = crate::models::qwen3_5_moe::sparse_moe::RoutedExperts::from_split_affine(
            arrays, quant,
        )?;
        experts
            .lock()
            .map_err(|_| anyhow::anyhow!("experts poisoned"))?
            .set_routed(Some(routed));
        layer.compile_decode(index as i32)
    }

    /// Whether this model's caches keep their keys and values as packed
    /// 8-bit rows, in memory and in the pages of a history on the SSD.
    pub(crate) fn packs_kv(&self) -> bool {
        self.kv_precision == KvPrecision::Int8
    }

    pub(super) fn load_resident_ple(&mut self, bytes: u64, cancelled: &CancelFlag) -> Result<()> {
        // The table joins the text weights' residency decision: leased when
        // they are and both fit the device's recommended working set.
        let lease = self._weight_residency.as_ref().is_some_and(|text| {
            let limit = mlx::memory::snapshot().max_recommended_bytes.unwrap_or(0) as u64;
            (text.bytes() as u64).saturating_add(bytes) <= limit
        });
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.load_resident(lease, cancelled)?;
            }
        }
        self.resident_ple_bytes
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
        self.resident_bytes = self
            .resident_bytes
            .checked_add(usize::try_from(bytes)?)
            .context("PLE residency overflow")?;
        Ok(())
    }
    /// Have the system's file cache hold the n-gram table this model streams.
    pub(super) fn fill_ngram_file_cache(&self) -> Result<()> {
        self.layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .try_for_each(super::ple::PleLayer::fill_file_cache)
    }
    /// Return the resident n-gram table to checkpoint reads, which give the
    /// same rows. Runs between forwards, on the thread that drives them.
    pub(super) fn release_resident_ple(&self) -> Result<usize> {
        let bytes = self
            .resident_ple_bytes
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        if bytes == 0 {
            return Ok(0);
        }
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.release_resident()?;
            }
        }
        tracing::warn!(
            released_bytes = bytes,
            "Qwen4 n-gram table released under memory pressure; its rows are now read from the checkpoint"
        );
        Ok(usize::try_from(bytes)?)
    }
    /// What the paged expert cache keeps once memory pressure takes back the
    /// rest of the headroom the load plan gave it.
    pub(super) const RELEASED_EXPERT_CACHE_BYTES: usize = 4 << 30;
    /// Shrink the paged expert cache to [`Self::RELEASED_EXPERT_CACHE_BYTES`];
    /// later reads give the same experts. Runs between forwards, on the
    /// thread that drives them.
    pub(super) fn release_expert_cache(&self) -> Result<usize> {
        let Some(experts) = &self.experts else {
            return Ok(0);
        };
        let bytes = experts
            .lock()
            .map_err(|_| anyhow::anyhow!("paged expert cache poisoned"))?
            .shrink_to(Self::RELEASED_EXPERT_CACHE_BYTES);
        if bytes > 0 {
            tracing::warn!(
                released_bytes = bytes,
                "Qwen4 expert cache shrunk under memory pressure"
            );
        }
        Ok(bytes)
    }
    /// What was decided for the text-weight lease; `None` while experts are
    /// paged, which keeps no lease.
    pub fn weight_residency_report(&self) -> Option<crate::core::residency::ResidentModel> {
        self.weight_residency_report
    }
    /// Rearranges the experts for the kernels that read them, a layer at a
    /// time, and leases them where the text weights are leased. Call once the
    /// loader is dropped: each layer then frees the checkpoint's arrays.
    pub fn finish_load(&mut self) -> Result<()> {
        let started = std::time::Instant::now();
        let mut arrays = Vec::new();
        for layer in &self.layers {
            if let Moe::Qwen4M5(experts) = &layer.mlp {
                arrays.extend(experts.rearranged()?);
            }
        }
        if arrays.is_empty() {
            return Ok(());
        }
        if self._weight_residency.is_some() {
            self.expert_residency =
                super::weight_residency::lease_experts(&arrays.iter().collect::<Vec<_>>());
            if let (Some(lease), Some(report)) =
                (&self.expert_residency, &mut self.weight_residency_report)
            {
                report.resident_bytes += lease.bytes();
            }
        }
        tracing::info!(
            arrays = arrays.len(),
            leased = self.expert_residency.is_some(),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Qwen4 expert layout prepared"
        );
        Ok(())
    }
    pub(crate) fn bind_weight_residency(&self, target: StreamOrDevice) {
        if let Some(lease) = &self.expert_residency {
            let _ = lease.bind_on(target);
        }
        if let Some(loan) = &self.expert_loan {
            if let Ok(loan) = loan.lock() {
                for lease in loan.leases() {
                    let _ = lease.bind_on(target);
                }
            }
        }
        if let Some(lease) = &self._weight_residency {
            let result = lease.bind_on(target);
            let status = match &result {
                Ok(true) => 1,
                Ok(false) => 2,
                Err(_) => 3,
            };
            let previous = self
                .residency_binding_status
                .swap(status, std::sync::atomic::Ordering::Relaxed);
            if previous != status {
                match result {
                    Err(error) => {
                        tracing::warn!(%error, "Flash weight residency binding failed; using automatic Metal residency")
                    }
                    Ok(false) => tracing::debug!(
                        "Flash weight residency paused or queue capacity unavailable"
                    ),
                    Ok(true) => tracing::debug!("Flash weight residency bound to execution queue"),
                }
            }
        }
    }
    pub fn from_loader(
        loader: &Loader,
        files: Arc<ModelTensorFiles>,
        ple_cache_bytes: usize,
        ple_staging_bytes: usize,
        qsa_scratch_bytes: usize,
    ) -> Result<Self> {
        Self::from_loader_with_paging(
            loader,
            files,
            ple_cache_bytes,
            ple_staging_bytes,
            qsa_scratch_bytes,
            None,
            Qwen4ExecutionOptions::default(),
            crate::core::residency::ResidentWeightsMode::Auto,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_loader_with_paging(
        loader: &Loader,
        files: Arc<ModelTensorFiles>,
        ple_cache_bytes: usize,
        ple_staging_bytes: usize,
        qsa_scratch_bytes: usize,
        paging: Option<ExpertPagingOptions>,
        execution: Qwen4ExecutionOptions,
        resident_weights: crate::core::residency::ResidentWeightsMode,
    ) -> Result<Self> {
        let profile = Qwen4M5Profile::for_model(paging.is_none())?;
        Self::from_planned_loader(
            loader,
            files,
            ple_cache_bytes,
            ple_staging_bytes,
            qsa_scratch_bytes,
            paging,
            execution,
            profile,
            resident_weights,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_planned_loader(
        loader: &Loader,
        files: Arc<ModelTensorFiles>,
        ple_cache_bytes: usize,
        ple_staging_bytes: usize,
        qsa_scratch_bytes: usize,
        paging: Option<ExpertPagingOptions>,
        execution: Qwen4ExecutionOptions,
        qwen4_m5: Qwen4M5Profile,
        resident_weights: crate::core::residency::ResidentWeightsMode,
        lendable_layers: usize,
    ) -> Result<Self> {
        let mut cfg = super::config::from_root(loader.config_raw_value())?;
        cfg.folded_norms = super::config::uniform_affine4(loader.config_raw_value());
        let root = if cfg.folded_norms {
            ensure!(
                files
                    .info("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight")
                    .is_some()
                    && files
                        .info("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
                        .is_some_and(|t| t.shape == [260, 1024]),
                "Qwen4 affine-4 needs the per-head MLX-LM layout"
            );
            ""
        } else {
            "language_model."
        };
        let layer_major_verify = execution.verify_order == FlashVerifyOrder::Layer;
        let qualified =
            native_batch_qualified(ironmlx_core::m5_profile::hardware_architecture().as_deref());
        let native_paged_batching = match execution.paged_batching {
            FlashPagedBatching::Auto => qualified,
            FlashPagedBatching::On => true,
            FlashPagedBatching::Off => false,
        };
        let native_batch_unqualified =
            execution.paged_batching == FlashPagedBatching::Auto && !qualified;
        let telemetry = Arc::new(crate::core::paging_stats::PagingTelemetry::new(
            paging.is_some(),
        ));
        telemetry.set_execution_profile(qwen4_m5.status().as_str());
        let experts = paging
            .map(|options| -> Result<_> {
                let mut tables = Vec::new();
                for layer in 0..cfg.num_hidden_layers {
                    let prefix = format!("model.layers.{layer}.mlp.switch_mlp");
                    ensure!(!loader.contains(&format!("{prefix}.gate_proj.weight")),
                    "paged graph requires a loader that excluded routed experts before evaluation");
                    let quant = loader
                        .quant_meta_for(&format!("{prefix}.gate_proj"))
                        .context("missing expert quantization")?;
                    ensure!(
                        ["up_proj", "down_proj"]
                            .iter()
                            .all(|name| loader.quant_meta_for(&format!("{prefix}.{name}"))
                                == Some(quant)),
                        "paged Flash experts require matching gate/up/down quantization"
                    );
                    tables.push(ExpertTableSpec {
                        prefix: format!("{root}{prefix}"),
                        experts: cfg.num_experts as u32,
                        hidden: cfg.hidden_size,
                        intermediate: cfg.moe_intermediate_size,
                        quant,
                    });
                }
                Ok(Arc::new(Mutex::new(
                    PagedExperts::new(
                        Arc::clone(&files),
                        tables,
                        options.cache_bytes,
                        options.staging_bytes,
                        options.pack_bytes,
                    )?
                    .with_resident_entries(
                        resident_weights != crate::core::residency::ResidentWeightsMode::Off,
                    )
                    .with_telemetry(Arc::clone(&telemetry)),
                )))
            })
            .transpose()?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (index, kind) in cfg.layer_types.iter().enumerate() {
            let prefix = format!("model.layers.{index}");
            let attention = if kind == "linear_attention" {
                Attention::Linear(Box::new(super::qwen4_m5::Delta::new(
                    GatedDeltaNet::from_flash_weights_with_layout(
                        loader,
                        &format!("{prefix}.linear_attn"),
                        &cfg,
                        true,
                    )?,
                    qwen4_m5,
                )?))
            } else {
                Attention::Sparse(Box::new(
                    QsaAttention::from_weights(
                        loader,
                        &format!("{prefix}.self_attn"),
                        &cfg,
                        qsa_scratch_bytes,
                        qwen4_m5,
                    )?
                    .with_bounded_raw_index(),
                ))
            };
            let ple = cfg
                .ple_layer_ids
                .iter()
                .position(|&id| id == index + 1)
                .map(|ple_index| {
                    let address = cfg.ple_index(ple_index)?;
                    let width = cfg.ple_embed_dim as usize / address.heads();
                    let rows = PleRows::new(
                        Arc::clone(&files),
                        &format!("{root}{prefix}.ple.ple_embedding.ngram_embedding"),
                        address,
                        width,
                        ple_cache_bytes,
                        ple_staging_bytes,
                    )?
                    .with_packed_io(true)
                    .with_telemetry(Arc::clone(&telemetry));
                    PleLayer::from_weights(loader, &format!("{prefix}.ple"), &cfg, rows)
                })
                .transpose()?;
            let mut layer = Layer {
                decode: Mutex::new(None),
                sparse_decode: Mutex::new(None),
                linear_block: None,
                batch_linear_block: None,
                window_rows_block: None,
                attention,
                ple,
                attn_hc: HyperConnection::from_weights(
                    loader,
                    &format!("{prefix}.attn_hyper_connection"),
                    &cfg,
                    true,
                    qwen4_m5,
                )?,
                mlp_hc: HyperConnection::from_weights(
                    loader,
                    &format!("{prefix}.mlp_hyper_connection"),
                    &cfg,
                    true,
                    qwen4_m5,
                )?,
                mlp: if let Some(store) = &experts {
                    Moe::Paged(Box::new(PagedMoe::from_weights(
                        loader,
                        &format!("{prefix}.mlp"),
                        &cfg,
                        Arc::clone(store),
                        index,
                    )?))
                } else {
                    let mut moe = Box::new(SparseMoeBlock::from_loader_flash(
                        loader,
                        &format!("{prefix}.mlp"),
                        cfg.num_experts_per_tok,
                        cfg.norm_topk_prob,
                    )?);
                    if qwen4_m5.window() {
                        moe.move_experts_to_m5_store()?;
                    }
                    if qwen4_m5.is_enabled() {
                        Moe::Qwen4M5(Box::new(super::qwen4_m5::Experts::new(*moe, qwen4_m5)?))
                    } else {
                        Moe::Resident(Arc::new(Mutex::new(*moe)))
                    }
                },
            };
            if let (Attention::Linear(delta), Moe::Qwen4M5(experts)) =
                (&layer.attention, &layer.mlp)
            {
                let block = super::qwen4_m5::LinearBlock::new(
                    &layer.attn_hc,
                    delta,
                    &layer.mlp_hc,
                    experts,
                    qwen4_m5,
                )?;
                if !block.one_pass() {
                    layer.batch_linear_block = Some(super::qwen4_m5::BatchLinearBlock::new(
                        &layer.attn_hc,
                        delta,
                        &layer.mlp_hc,
                        experts,
                        qwen4_m5,
                    )?);
                }
                layer.linear_block = Some(block);
                layer.window_rows_block = Some(super::qwen4_m5::WindowRowsLinearBlock::new(
                    &layer.attn_hc,
                    delta,
                    &layer.mlp_hc,
                    experts,
                    qwen4_m5,
                    Self::VERIFY_WINDOW_ROWS.0,
                    Self::VERIFY_WINDOW_ROWS.1,
                )?);
            }
            // The thread that runs a lendable layer compiles it (`expert_loan`).
            if index + lendable_layers < cfg.num_hidden_layers {
                layer.compile_decode(index as i32)?;
            }
            layers.push(layer);
        }
        // Every lendable layer has to be one the loan can rebuild.
        let first_lendable = layers.len() - lendable_layers;
        let lendable = layers[first_lendable..]
            .iter()
            .map(Layer::split_experts)
            .collect::<Result<Option<Vec<_>>>>()?
            .filter(|experts| experts.windows(2).all(|pair| pair[0].1 == pair[1].1));
        let first_lendable = if lendable.is_some() {
            first_lendable
        } else {
            for (index, layer) in layers.iter().enumerate().skip(first_lendable) {
                layer.compile_decode(index as i32)?;
            }
            layers.len()
        };
        // Build the fixed B1 plans before the first request. Tracing records
        // operations and layouts without inferring a token or modifying a request cache.
        for layer in &layers {
            layer.trace_decode(&cfg)?;
        }
        let vision_config: Option<crate::models::qwen3_5::VisionConfig> = loader
            .config_raw_value()
            .get("vision_config")
            .filter(|v| !v.is_null())
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?;
        // The HC graph amplifies even small BF16 image perturbations: keep
        // the pinned reference's D72 -> D80 fused attention geometry. D96 NAX
        // padding and fused rotary change BF16 accumulation and must qualify
        // independently before being enabled.
        let vision = crate::models::vision::VisionSlot::from_loader(
            loader,
            vision_config.as_ref(),
            crate::models::vision::VisionNumerics::PinnedReference,
        )?;
        let mut fused = super::weight_residency::FusedProjections {
            arrays: Vec::new(),
            linear_inputs: true,
            sparse_inputs: true,
            hyper_down: true,
            experts: true,
        };
        for layer in &layers {
            let inputs = match &layer.attention {
                Attention::Linear(gdn) => gdn.fused_input_arrays()?,
                Attention::Sparse(attention) => attention.joint_projection_arrays(),
            };
            let all = match &layer.attention {
                Attention::Linear(_) => &mut fused.linear_inputs,
                Attention::Sparse(_) => &mut fused.sparse_inputs,
            };
            *all &= inputs.is_some();
            fused.experts &= match &layer.mlp {
                Moe::Qwen4M5(experts) => experts.rearranges()?,
                _ => false,
            };
            fused.arrays.extend(inputs.into_iter().flatten());
            for hc in [&layer.attn_hc, &layer.mlp_hc] {
                let joined = hc.joined_arrays()?;
                fused.hyper_down &= joined.is_some();
                fused.arrays.extend(joined.into_iter().flatten());
            }
        }
        // Wiring the weights takes most of a second and cannot be stopped.
        loader.cancelled().check()?;
        let (weight_residency, mut weight_residency_report) = super::weight_residency::prepare(
            loader,
            &fused,
            paging.is_none(),
            resident_weights,
            first_lendable,
        )?;
        let expert_loan = lendable.and_then(|experts| {
            let quant = experts.first()?.1;
            let experts: Vec<_> = experts.into_iter().map(|(arrays, _)| arrays).collect();
            Some(super::expert_loan::ExpertLoan::new(
                Arc::clone(&files),
                root,
                first_lendable,
                &experts,
                quant,
                weight_residency.is_some(),
            ))
        });
        if let (Some(loan), Some(report)) = (&expert_loan, &mut weight_residency_report) {
            report.resident_bytes += loan.leased_bytes();
        }
        drop(fused);
        let mixer = HyperConnection::from_weights(
            loader,
            "model.hyper_connection_mixer",
            &cfg,
            false,
            qwen4_m5,
        )?;
        let head = Linear::from_loader(loader, "lm_head")?;
        if qwen4_m5.window() {
            let mut tiles = Vec::new();
            let mut add = |arrays: Option<Vec<Array>>| -> Result<()> {
                tiles.extend(arrays.context("Qwen4 verification window layout")?);
                Ok(())
            };
            for layer in &layers {
                loader.cancelled().check()?;
                add(match &layer.attention {
                    Attention::Linear(gdn) => gdn.prepare_window_tiles()?,
                    Attention::Sparse(attention) => attention.prepare_window_tiles()?,
                })?;
                if let Some(ple) = &layer.ple {
                    add(ple.prepare_window_tiles()?)?;
                }
                add(layer.attn_hc.prepare_window_tiles()?)?;
                add(layer.mlp_hc.prepare_window_tiles()?)?;
            }
            add(mixer.prepare_window_tiles()?)?;
            // A six-bit head keeps its own kernels.
            if head.prepare_window_tiles(StreamOrDevice::Default)? {
                let arrays = head.window_tiles().into_iter().flat_map(|t| t.arrays());
                add(Some(arrays.collect()))?;
            }
            let bytes: usize = tiles.iter().map(|a| a.size() * a.dtype().byte_size()).sum();
            tracing::info!(
                bytes,
                arrays = tiles.len(),
                "Qwen4 verification window prepared"
            );
        }
        Ok(Self {
            vision,
            vision_config,
            m1_draft: Default::default(),
            dflash_instance: cfg
                .folded_norms
                .then(crate::models::dflash2::DFlash2Instance::new),
            embedding: Embedding::from_loader(loader, "model.embed_tokens")?,
            layers,
            mixer,
            head,
            config: cfg.clone(),
            instance: Arc::new(()),
            artifact_identity: crate::core::artifact_identity::artifact_identity(
                loader.model_dir(),
            )?,
            quant: loader.quant_meta(),
            resident_bytes: loader
                .loaded_tensor_bytes()
                .checked_add(
                    ple_cache_bytes
                        .checked_mul(cfg.ple_layer_ids.len())
                        .context("PLE cache reservation overflow")?,
                )
                .and_then(|n| n.checked_add(paging.map_or(0, |options| options.cache_bytes)))
                .context("Flash model residency overflow")?,
            experts,
            expert_loan: expert_loan.map(Mutex::new),
            qwen4_m5,
            resident_ple_bytes: std::sync::atomic::AtomicU64::new(0),
            active_pages: None,
            paging_telemetry: telemetry,
            files,
            layer_major_verify,
            native_paged_batching,
            native_batch_unqualified,
            _weight_residency: weight_residency,
            expert_residency: None,
            weight_residency_report,
            residency_binding_status: std::sync::atomic::AtomicU8::new(0),
            qsa_scratch_bytes,
            mtp_enabled: std::sync::atomic::AtomicBool::new(false),
            layer_major_rows: paging.map_or(0, |options| options.prefill_rows),
            image_token_id: loader
                .config_raw_value()
                .get("image_token_id")
                .and_then(serde_json::Value::as_i64)
                .and_then(|id| i32::try_from(id).ok())
                .unwrap_or(-1),
            prefill_peak: None,
            prefill_room_bytes: 0,
            prefill_chunk_limit: None,
            request_cache_cost: {
                let (token, fixed) =
                    super::load_plan::request_cache_cost(false, true, default_kv_precision());
                (token as usize, fixed as usize)
            },
            kv_precision: default_kv_precision(),
        })
    }

    /// The chunk a window runs layer by layer in, if any: paged experts
    /// with request state in memory.
    fn layer_major_rows(&self) -> Option<usize> {
        (self.layer_major_rows > 0 && self.active_pages.is_none()).then_some(self.layer_major_rows)
    }

    /// See [`crate::core::model::Model::prefill_chunk_tokens`].
    pub(crate) fn layer_major_chunk_tokens(&self, configured: usize) -> usize {
        match self.layer_major_rows() {
            Some(rows) if configured == rows => rows * LAYER_MAJOR_CHUNKS,
            _ => limited_chunk(configured, self.prefill_chunk_limit),
        }
    }

    pub(crate) fn active_cache_cost(&self) -> (usize, usize) {
        if self.active_pages.is_some() {
            let (token, fixed) = super::load_plan::model_cache_cost(true);
            (token as usize, fixed as usize)
        } else {
            self.request_cache_cost
        }
    }
    /// Configure disposable sparse KV storage before creating request caches.
    /// Rebinding invalidates older request/draft identities; they cannot be
    /// mixed with the arithmetic/storage contract of the returned model.
    pub fn with_active_state(
        mut self,
        config: crate::core::active_pages::ActivePagesConfig,
    ) -> Result<Self> {
        ensure!(
            self.active_pages.is_none(),
            "Flash active state already configured"
        );
        super::load_plan::validate_active_config(&config, &self.config)?;
        let pool = crate::core::active_pages::ActivePagesPool::new(config)?;
        let row =
            crate::models::flash_core::kv_pack::row_bytes(self.config.head_dim, self.packs_kv());
        pool.stats.set_hot_window_tokens(
            (pool.config.cache_bytes / (2 * self.config.num_key_value_heads as usize * row))
                .max(4096) as u64,
        );
        tracing::info!(
            read_cache_bytes = pool.config.cache_bytes,
            gather_payload_bytes = pool.config.pack_bytes,
            disk_quota_bytes = pool.config.disk_bytes,
            hot_window_tokens = pool.stats.snapshot().hot_window_tokens,
            "Flash active sparse KV paging enabled; indexer and recurrent state remain in RAM"
        );
        self.paging_telemetry
            .attach_active_state(Arc::clone(&pool.stats));
        self.active_pages = Some(pool);
        self.instance = Arc::new(());
        Ok(self)
    }
    pub fn expert_cache_stats(&self) -> Result<Option<ExpertCacheStats>> {
        self.experts
            .as_ref()
            .map(|store| {
                Ok(store
                    .lock()
                    .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?
                    .stats())
            })
            .transpose()
    }
    pub(crate) fn expert_paging_enabled(&self) -> bool {
        self.experts.is_some()
    }
    /// Whether batches above one row run paged experts as one native group.
    /// False with fully resident experts, with batching off, and with `auto`
    /// on a GPU that does not qualify.
    pub fn native_paged_batching_enabled(&self) -> bool {
        self.expert_paging_enabled() && self.native_paged_batching
    }

    pub fn new_cache(&self, cap: i32) -> Result<FlashCache> {
        let cfg = &self.config;
        // Say once a process which format each kind of cache holds.
        static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        let (packed, paged) = (self.packs_kv(), self.active_pages.is_some());
        let kind = 1 << (u8::from(packed) | u8::from(paged) << 1);
        if SAID.fetch_or(kind, std::sync::atomic::Ordering::Relaxed) & kind == 0 {
            tracing::info!(
                kv_rows = if packed { "int8" } else { "bf16" },
                ssd_paged = paged,
                "Qwen4 request caches keep their attention keys and values in this format"
            );
        }
        ensure!(
            crate::models::dflash2::cache_capacity_fits(cap, cfg.max_position_embeddings),
            "invalid Flash context capacity"
        );
        let mut layers = Vec::new();
        for layer in &self.layers {
            layers.push(match &layer.attention {
                Attention::Linear(gdn) => {
                    let c = gdn.config();
                    LayerState::Linear {
                        gdn: Box::new(GatedDeltaCache::new_with_cap(
                            1,
                            c.conv_kernel_size,
                            c.conv_dim(),
                            c.num_v_heads,
                            c.head_v_dim,
                            c.head_k_dim,
                            Dtype::Bfloat16,
                            cap,
                        )?),
                        ple: layer.ple.as_ref().map(PleLayer::new_state).transpose()?,
                    }
                }
                Attention::Sparse(_) => {
                    let state = QsaState::new(cap)?.with_packed_kv(self.packs_kv());
                    LayerState::Sparse(if let Some(pool) = &self.active_pages {
                        state.with_active_pages(Arc::clone(pool))
                    } else {
                        state
                    })
                }
            });
        }
        Ok(FlashCache {
            layers,
            position: 0,
            cap,
            instance: Arc::clone(&self.instance),
        })
    }

    /// See [`QsaAttention::prewarm_block_pooling_on`]; `None` for a model
    /// without a sparse layer.
    pub(super) fn prewarm_block_pooling_on(&self, target: StreamOrDevice) -> Result<Option<Array>> {
        self.layers
            .iter()
            .find_map(|layer| match &layer.attention {
                Attention::Sparse(attention) => Some(attention.prewarm_block_pooling_on(target)),
                _ => None,
            })
            .transpose()
    }

    pub fn forward_tokens_on(
        &self,
        tokens: &[u32],
        cache: &mut FlashCache,
        capture_layers: &[usize],
        target: StreamOrDevice,
    ) -> Result<FlashOutput> {
        let appends_only = super::attention::forward_appends_only(tokens.len());
        if appends_only {
            cache.thaw_resident_on(target)?;
        }
        let base = cache.rollback_point_for(appends_only);
        let result = self
            .forward_hidden_tokens_on(tokens, cache, capture_layers, target)
            .and_then(|output| {
                let logits = self.head.forward_on(&output.hidden, target)?;
                logits.eval()?;
                Ok(FlashOutput {
                    logits,
                    captures: output.captures,
                })
            });
        if result.is_err() {
            cache.roll_back(&base)?;
        }
        result
    }

    pub fn forward_hidden_tokens_on(
        &self,
        tokens: &[u32],
        cache: &mut FlashCache,
        capture_layers: &[usize],
        target: StreamOrDevice,
    ) -> Result<FlashHiddenOutput> {
        let _phase = crate::core::paging_stats::PhaseGuard::enter(if tokens.len() == 1 {
            crate::core::paging_stats::PagingPhase::Decode
        } else {
            crate::core::paging_stats::PagingPhase::Prefill
        });
        self.forward_inputs_on::<false>(tokens, cache, capture_layers, None, None, target)
    }

    pub(crate) fn forward_inputs_on<const M1: bool>(
        &self,
        tokens: &[u32],
        cache: &mut FlashCache,
        capture_layers: &[usize],
        positions: Option<&Array>,
        embeddings: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<FlashHiddenOutput> {
        self.bind_weight_residency(target);
        self.validate_request(tokens, cache, capture_layers)?;
        if let Some(p) = positions {
            ensure!(
                p.shape().as_slice() == [3, 1, tokens.len() as i32],
                "Flash positions must be [3,1,S]"
            );
        }
        if let Some(e) = embeddings {
            ensure!(
                e.shape().as_slice() == [1, tokens.len() as i32, self.config.hidden_size],
                "Flash embeddings must be [1,S,H]"
            );
        }
        // A lone token takes the verification window's kernels, so decode
        // steps and windows agree bit for bit.
        let _window = (tokens.len() == 1)
            .then(|| self.qwen4_m5.window_scope())
            .flatten();
        let appends_only = super::attention::forward_appends_only(tokens.len());
        if appends_only {
            cache.thaw_resident_on(target)?;
        }
        let base = cache.rollback_point_for(appends_only);
        let result =
            self.forward_inner::<M1>(tokens, cache, capture_layers, positions, embeddings, target);
        if result.is_err() {
            cache
                .roll_back(&base)
                .context("restoring failed Flash forward")?;
        }
        result
    }

    fn validate_request(
        &self,
        tokens: &[u32],
        cache: &FlashCache,
        capture_layers: &[usize],
    ) -> Result<()> {
        ensure!(
            tokens.iter().all(|&id| id < self.config.vocab_size),
            "invalid Flash token IDs"
        );
        self.validate_window(i32::try_from(tokens.len())?, cache, capture_layers)
    }

    fn validate_window(
        &self,
        seq: i32,
        cache: &FlashCache,
        capture_layers: &[usize],
    ) -> Result<()> {
        ensure!(seq > 0, "empty Flash input window");
        ensure!(
            Arc::ptr_eq(&self.instance, &cache.instance),
            "Flash cache belongs to another loaded model"
        );
        ensure!(
            cache
                .position
                .checked_add(seq)
                .is_some_and(|end| end <= cache.cap)
                && cache.layers.len() == self.layers.len(),
            "Flash cache capacity/architecture mismatch"
        );
        ensure!(
            capture_layers.windows(2).all(|v| v[0] < v[1])
                && capture_layers.iter().all(|&id| id < self.layers.len()),
            "invalid Flash capture layers"
        );
        Ok(())
    }

    /// Exact Q1 arithmetic with layer-major scheduling. Within a layer the
    /// request advances token by token; every projection/attention still has
    /// its Q1 shape. The whole window shares bounded graph submissions and
    /// the currently hot expert table. Prefix snapshots include PLE history.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_verify_hidden_tokens_on(
        &self,
        tokens: &[u32],
        device_ids: Option<&Array>,
        cache: &mut FlashCache,
        capture_layers: &[usize],
        positions: Option<&Array>,
        embeddings: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<(FlashHiddenOutput, Vec<Vec<LayerSnapshot>>)> {
        self.verify_positions_on::<false>(
            tokens,
            device_ids,
            cache,
            capture_layers,
            positions,
            embeddings,
            target,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_positions_on<const MERGE_POSITIONS: bool>(
        &self,
        tokens: &[u32],
        device_ids: Option<&Array>,
        cache: &mut FlashCache,
        capture_layers: &[usize],
        positions: Option<&Array>,
        embeddings: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<(FlashHiddenOutput, Vec<Vec<LayerSnapshot>>)> {
        let _phase = crate::core::paging_stats::PhaseGuard::enter(
            crate::core::paging_stats::PagingPhase::Verify,
        );
        let seq = device_ids.map_or(tokens.len() as i32, |a| a.shape().as_slice()[1]);
        let _window = self.qwen4_m5.window_scope();
        let whole = crate::nn::product_stable_qmm::stable_rows();
        // Without window tiles, five to eight positions take two passes.
        let wide = self.dflash_instance.is_some() && (whole + 1..=8).contains(&seq);
        if device_ids.is_some() {
            ensure!(
                (1..=whole).contains(&seq) || wide,
                "invalid device verifier window"
            );
            self.validate_window(seq, cache, capture_layers)?;
        } else {
            self.validate_request(tokens, cache, capture_layers)?;
        }
        ensure!(seq <= 8, "Flash verifier exceeds qualified Q8 width");
        let base = cache.snapshot();
        let result = (|| {
            let mut pending_histories = Vec::new();
            let mut host_tokens = std::borrow::Cow::Borrowed(tokens);
            let ids = if let Some(a) = device_ids {
                let bound = Array::try_from((&[self.config.vocab_size - 1][..], ()))?;
                a.minimum_on(&bound, target)?
            } else {
                Array::try_from((tokens, [1, seq]))?
            };
            let mut started = if device_ids.is_some() && embeddings.is_none() {
                WINDOW_START.take()
            } else {
                None
            };
            let started_staged = started.as_mut().and_then(take_staged);
            let started_ids = started.as_mut().and_then(Vec::pop);
            let staged = if device_ids.is_some() && host_tokens.is_empty() && !wide {
                match started_staged {
                    Some(staged) => Some(staged),
                    None => self.stage_window_on(
                        &ids,
                        window_tree::current(seq as usize)?.array(),
                        |index| cache.layers.get(index),
                        target,
                    )?,
                }
            } else {
                None
            };
            let embedding = match embeddings {
                Some(e) => e.clone(),
                None => self.embedding.forward_on(&ids, target)?,
            };
            let streams = vec![&embedding; self.config.hc_count as usize];
            let mut hyper = mlx::ops::shape::concatenate_on(&streams, -1, target)?;
            let mut captures = Vec::new();
            let mut prefixes: Vec<Vec<LayerSnapshot>> =
                (0..self.layers.len()).map(|_| Vec::new()).collect();
            let mut submitted = SubmittedGroup(None);
            let _batch = (self.qwen4_m5.is_enabled() && ((2..=whole).contains(&seq) || wide))
                .then(crate::nn::product_stable_qmm::q1_batch_scope);
            for (index, state) in cache.layers.iter_mut().enumerate() {
                let layer = &self.layers[index];
                let linear_ready = layer.linear_block.is_some()
                    && matches!((&*state,target),(LayerState::Linear{gdn,..},StreamOrDevice::Default) if gdn.offsets()[0]>0);
                let sparse_ready = matches!(
                    (&layer.mlp, &layer.attention, &*state),
                    (Moe::Qwen4M5(_), Attention::Sparse(_), LayerState::Sparse(_))
                ) && self.active_pages.is_none();
                if let Some(ids) = device_ids.filter(|_| {
                    host_tokens.is_empty()
                        && ((!linear_ready && !sparse_ready)
                            || (layer.ple.is_some() && wide)
                            || (layer.ple.is_some()
                                && staged.is_none()
                                && self
                                    .resident_ple_bytes
                                    .load(std::sync::atomic::Ordering::Relaxed)
                                    == 0))
                }) {
                    let values = ids.to_vec::<u32>()?;
                    ensure!(
                        values.iter().all(|&v| v < self.config.vocab_size),
                        "invalid Flash token IDs"
                    );
                    host_tokens = std::borrow::Cow::Owned(values);
                }
                let tokens = host_tokens.as_ref();
                if index == 0 {
                    if let (Some(started), LayerState::Linear { gdn, ple: None }) =
                        (started.take(), &mut *state)
                    {
                        let rows = seq as usize;
                        let block = layer
                            .linear_block
                            .as_ref()
                            .context("a window start needs the linear block")?;
                        block.commit(
                            &started,
                            gdn,
                            &*window_tree::current(rows)?,
                            Some(&mut prefixes[index]),
                        )?;
                        let width = self.config.hc_count * self.config.hidden_size;
                        hyper = started[0].slice(&[0, 0, 0][..], &[1, seq, width][..])?;
                        continue;
                    }
                }
                hyper = match (
                    &layer.linear_block,
                    &layer.mlp,
                    &layer.attention,
                    &mut *state,
                ) {
                    // A one-pass window takes one row as it takes more: a row's
                    // recurrence is the same in whichever window it comes.
                    (Some(block), _, Attention::Linear(_), LayerState::Linear { gdn, ple })
                        if ((2..=whole).contains(&seq) || wide || block.one_pass())
                            && matches!(target, StreamOrDevice::Default)
                            && gdn.offsets()[0] > 0 =>
                    {
                        if let (Some(ple), Some(state)) = (&layer.ple, ple) {
                            // PLE is causal across positions. Its outputs are inputs to
                            // the GDN block, so that block can still verify in parallel.
                            let mut states = Vec::with_capacity(seq as usize);
                            let lookup = device_ids.filter(|_| tokens.is_empty());
                            if lookup.is_some() {
                                pending_histories.push((index, state.history.clone()));
                            }
                            // The PLE projections and convolution follow the same
                            // row partition. Tile two consumes tile one's n-gram
                            // and convolution history, even on partial acceptance.
                            let y = verify_tiles(&hyper, wide, target, |h, start, end| {
                                let input = if wide {
                                    &tokens[start as usize..end as usize]
                                } else {
                                    tokens
                                };
                                let x = h + &ple.forward_collect_on(
                                    h,
                                    input,
                                    lookup.map(|_| match &staged {
                                        Some(staged) => super::ple::DeviceLookup::Staged(staged),
                                        None => super::ple::DeviceLookup::Tokens(&ids),
                                    }),
                                    state,
                                    Some(&mut states),
                                    target,
                                )?;
                                // The device has one layer queued when the host
                                // learns a window's width: hand it this much of
                                // the next before building the rest.
                                if index <= 1 && lookup.is_some() && self.qwen4_m5.is_enabled() {
                                    mlx::transforms::async_eval(&[&x])?;
                                }
                                let tree = window_tree::current((end - start) as usize)?;
                                block.forward(&x, gdn, &tree, Some(&mut prefixes[index]))
                            })?;
                            for (snapshot, ple) in prefixes[index].iter_mut().zip(states) {
                                if let LayerSnapshot::Linear(_, state) = snapshot {
                                    *state = Some(ple);
                                }
                            }
                            y
                        } else {
                            verify_tiles(&hyper, wide, target, |x, start, end| {
                                let tree = window_tree::current((end - start) as usize)?;
                                block.forward(x, gdn, &tree, Some(&mut prefixes[index]))
                            })?
                        }
                    }
                    (_, Moe::Qwen4M5(moe), Attention::Sparse(attn), LayerState::Sparse(cache))
                        if ((2..=whole).contains(&seq) || wide) && self.active_pages.is_none() =>
                    {
                        let _linear = crate::nn::product_stable_qmm::scope();
                        verify_tiles(&hyper, wide, target, |x, first, end| {
                            let part = if wide {
                                positions
                                    .map(|p| p.slice(&[0, 0, first][..], &[3, 1, end][..]))
                                    .transpose()?
                            } else {
                                None
                            };
                            let branch = layer.attn_hc.branch_on(x, target)?;
                            let y = attn.forward_window_on(
                                &branch.input,
                                cache,
                                part.as_ref().or(positions),
                                true,
                                target,
                            )?;
                            let mlp = layer.mlp_hc.after_branch_on(&branch, &y, target)?;
                            let _scope = crate::nn::moe_fast_path::scope();
                            moe.forward_branch_on(&mlp, target, index as i32)
                        })?
                    }
                    (_, Moe::Paged(moe), _, _) if MERGE_POSITIONS => {
                        // Attention and recurrence advance token by token;
                        // the window's routes are then read once and its
                        // experts loaded as one batch.
                        let mut branches = Vec::with_capacity(seq as usize);
                        for token in 0..seq {
                            let input = hyper.slice(
                                &[0, token, 0][..],
                                &[1, token + 1, self.config.hc_count * self.config.hidden_size][..],
                            )?;
                            branches.push(
                                self.forward_attention_branch_on::<true>(
                                    index,
                                    &tokens[token as usize..token as usize + 1],
                                    state,
                                    base.position + token,
                                    &input,
                                    None,
                                    None,
                                    positions
                                        .map(|p| {
                                            p.slice(&[0, 0, token][..], &[3, 1, token + 1][..])
                                        })
                                        .transpose()?
                                        .as_ref(),
                                    target,
                                )?,
                            );
                            if matches!(state, LayerState::Linear { .. }) {
                                prefixes[index].push(state.snapshot());
                            }
                        }
                        let inputs: Vec<_> = branches.iter().map(|b| b.input.clone()).collect();
                        let experts =
                            moe.forward_verify_positions_on(&inputs, target, index as i32)?;
                        let outputs = branches
                            .iter()
                            .zip(&experts)
                            .map(|(branch, y)| branch.combine_on(y, target))
                            .collect::<Result<Vec<_>>>()?;
                        let refs: Vec<&Array> = outputs.iter().collect();
                        mlx::ops::shape::concatenate_on(&refs, 1, target)?
                    }
                    _ => {
                        let mut outputs = Vec::new();

                        for token in 0..seq {
                            let input = hyper.slice(
                                &[0, token, 0][..],
                                &[1, token + 1, self.config.hc_count * self.config.hidden_size][..],
                            )?;
                            outputs.push(
                                self.forward_layer_on(
                                    index,
                                    &tokens[token as usize..token as usize + 1],
                                    state,
                                    base.position + token,
                                    &input,
                                    positions
                                        .map(|p| {
                                            p.slice(&[0, 0, token][..], &[3, 1, token + 1][..])
                                        })
                                        .transpose()?
                                        .as_ref(),
                                    target,
                                )?,
                            );
                            if matches!(state, LayerState::Linear { .. }) {
                                prefixes[index].push(state.snapshot());
                            }
                        }
                        let refs: Vec<&Array> = outputs.iter().collect();
                        mlx::ops::shape::concatenate_on(&refs, 1, target)?
                    }
                };
                let capture = capture_layers.binary_search(&index).is_ok();
                if capture {
                    captures.push(self.capture_layer_on(index, &hyper, target)?);
                }
                // The device is at most one layer behind when the host picks a
                // window's width, so the first layers go out one by one.
                // Every merged layer reads routes back to the CPU. That
                // already waits for the preceding layer's experts, whose
                // leases remain pinned through that readback. The final
                // outputs below drain the last layer.
                if !MERGE_POSITIONS && (index % 4 == 3 || (device_ids.is_some() && index <= 1)) {
                    if self.qwen4_m5.is_enabled() {
                        // All five Qwen4 draft taps end a four-layer group.
                        // Submit each mix with its producer instead of waiting
                        // for the last layer and evaluating the taps one by one.
                        if capture && self.dflash_instance.is_some() && device_ids.is_some() {
                            mlx::transforms::async_eval(&[&hyper, captures.last().unwrap()])?;
                        } else {
                            mlx::transforms::async_eval(&[&hyper])?;
                        }
                        submitted.0 = Some(hyper.clone());
                    } else {
                        hyper.eval()?;
                    }
                }
            }
            let hidden = if self.use_mtp_hidden() {
                hyper
            } else if self.dflash_instance.is_some()
                && self.qwen4_m5.is_enabled()
                && device_ids.is_some()
            {
                verify_tiles(&hyper, wide, target, |x, _, _| {
                    self.scheduler_hidden_on(x, target)
                })?
            } else {
                let mut mixed = Vec::new();
                for token in 0..seq {
                    let input = hyper.slice(
                        &[0, token, 0][..],
                        &[1, token + 1, self.config.hc_count * self.config.hidden_size][..],
                    )?;
                    mixed.push(self.scheduler_hidden_on(&input, target)?);
                }
                let refs: Vec<&Array> = mixed.iter().collect();
                mlx::ops::shape::concatenate_on(&refs, 1, target)?
            };
            if let Some(ids) = device_ids {
                mlx::transforms::async_eval(&[&hidden])?;
                submitted.0 = Some(hidden.clone());
                if host_tokens.is_empty() {
                    let values = match &started_ids {
                        Some(tokens) => started_tokens(tokens, seq as usize)?,
                        None => ids.to_vec::<u32>()?,
                    };
                    ensure!(
                        values.iter().all(|&v| v < self.config.vocab_size),
                        "invalid Flash token IDs"
                    );
                    host_tokens = std::borrow::Cow::Owned(values);
                }
                if staged.is_some() {
                    self.check_staged_windows()?;
                }
                for (layer, mut history) in pending_histories {
                    let tree = window_tree::current(host_tokens.len())?;
                    let base = history.clone();
                    let mut rows: Vec<super::ple_index::PleHistory> = Vec::new();
                    for ((snap, &token), &parent) in prefixes[layer]
                        .iter_mut()
                        .zip(host_tokens.iter())
                        .zip(tree.parents())
                    {
                        history = rows.get(parent as usize).unwrap_or(&base).clone();
                        history.advance_token(token)?;
                        let LayerSnapshot::Linear(_, Some(ple)) = snap else {
                            anyhow::bail!("missing PLE prefix")
                        };
                        ple.history = history.clone();
                        rows.push(history.clone());
                    }
                    let LayerState::Linear { ple: Some(ple), .. } = &mut cache.layers[layer] else {
                        anyhow::bail!("missing PLE state")
                    };
                    ple.history = history;
                }
            }
            if MERGE_POSITIONS {
                let mut outputs = vec![&hidden];
                outputs.extend(&captures);
                mlx::transforms::eval(&outputs)?;
            } else if device_ids.is_none()
                || (!captures.is_empty() && self.dflash_instance.is_none())
            {
                hidden.eval()?;
                for capture in &captures {
                    capture.eval()?;
                }
            }
            submitted.0 = None;
            cache.position += seq;
            Ok((FlashHiddenOutput { hidden, captures }, prefixes))
        })();
        if result.is_err() {
            cache.restore(&base)?;
        }
        result
    }

    /// The first layer over every row of one or more requests' windows, each
    /// its tokens `[1, W]`, the row each follows `[W]` i32 and its caches,
    /// which are only read. For each request the layer's outputs, then the
    /// tokens and the staged n-gram rows; `None` where the layer cannot run
    /// ahead.
    pub(super) fn start_windows_on(
        &self,
        windows: &[(&Array, &Array, &[crate::core::cache::layer::LayerCache])],
        target: StreamOrDevice,
    ) -> Result<Option<Vec<Vec<Array>>>> {
        use crate::core::cache::layer::LayerCache;
        let Some(layer) = self.layers.first() else {
            return Ok(None);
        };
        let (Some(block), None) = (&layer.linear_block, &layer.ple) else {
            return Ok(None);
        };
        let mut requests = Vec::with_capacity(windows.len());
        for (ids, _, cache) in windows {
            let Some(LayerCache::Flash(state)) = cache.first() else {
                return Ok(None);
            };
            let ([LayerState::Linear { gdn, ple: None }], &[1, rows @ 2..=8]) =
                (state.rows.as_slice(), ids.shape().as_slice())
            else {
                return Ok(None);
            };
            if gdn.offsets()[0] <= 0 {
                return Ok(None);
            }
            requests.push((&**gdn, rows as usize));
        }
        let total: usize = requests.iter().map(|(_, rows)| rows).sum();
        if windows.is_empty()
            || !matches!(target, StreamOrDevice::Default)
            || total > Self::SHARED_WINDOW_ROWS
        {
            return Ok(None);
        }
        let bound = Array::try_from((&[self.config.vocab_size - 1][..], ()))?;
        let ids: Vec<&Array> = windows.iter().map(|(ids, ..)| *ids).collect();
        let ids = match ids.as_slice() {
            [ids] => (*ids).clone(),
            ids => mlx::ops::shape::concatenate_on(ids, 1, target)?,
        }
        .astype_on(Dtype::Uint32, target)?
        .minimum_on(&bound, target)?;
        let mut tokens = Vec::with_capacity(windows.len());
        let mut first = 0;
        for (_, rows) in &requests {
            let end = first + *rows as i32;
            tokens.push(ids.slice_on([0, first], [1, end], target)?);
            first = end;
        }
        // The rows are read while the device runs this layer: those of a lone
        // window at once, those of several only when the host has seen the
        // tokens and picked the few it verifies.
        mlx::transforms::async_eval(&tokens.iter().collect::<Vec<_>>())?;
        let staged = if windows.len() > 1 {
            None
        } else {
            self.stage_windows_on(
                &tokens
                    .iter()
                    .zip(windows)
                    .map(|(ids, (_, parents, _))| (ids, *parents))
                    .collect::<Vec<_>>(),
                |window, index| match windows[window].2.get(index) {
                    Some(LayerCache::Flash(layer)) => layer.rows.first(),
                    _ => None,
                },
                target,
            )?
        };
        let _shared = (windows.len() > 1).then(crate::nn::product_stable_qmm::shared_scope);
        let hyper = self.window_streams_of_on(&ids, target)?;
        // The host has yet to read the trees: the device orders their rows.
        let mut outputs = if let [(_, parents, _)] = windows {
            block.run_ahead(&hyper, &requests, parents)?
        } else {
            let _window = self.qwen4_m5.window_scope();
            let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
            let mut parents: Vec<&Array> = windows.iter().map(|(_, parents, _)| *parents).collect();
            let rest = Array::zeros([(Self::SHARED_WINDOW_ROWS - total) as i32], Dtype::Int32)?;
            if rest.size() > 0 {
                parents.push(&rest);
            }
            let parents = mlx::ops::shape::concatenate_on(&parents, 0, target)?;
            block.run_ahead(&hyper, &requests, &parents)?
        };
        mlx::transforms::async_eval(&[&outputs[0][0]])?;
        let width = self.config.hc_count * self.config.hidden_size;
        let (mut first, shared) = (0, windows.len() > 1);
        let mut staged = staged.map(Vec::into_iter);
        for ((outputs, tokens), (_, rows)) in outputs.iter_mut().zip(tokens).zip(&requests) {
            let end = first + *rows as i32;
            if shared {
                outputs[0] = outputs[0].slice_on([0, first, 0], [1, end, width], target)?;
            }
            first = end;
            outputs.push(tokens);
            outputs.push(match staged.as_mut().and_then(Iterator::next) {
                Some(staged) => staged,
                None => Array::zeros([0], Dtype::Uint32)?,
            });
        }
        Ok(Some(outputs))
    }

    /// Start reading the n-gram rows of a window of `ids` `[1, W]` u32 whose
    /// tokens the host has not seen, given the layers' states before it.
    /// `None` when the table is resident or the model has no single lookup.
    fn stage_window_on<'a>(
        &self,
        ids: &Array,
        parents: &Array,
        state: impl Fn(usize) -> Option<&'a LayerState>,
        target: StreamOrDevice,
    ) -> Result<Option<Array>> {
        Ok(self
            .stage_windows_on(&[(ids, parents)], |_, index| state(index), target)?
            .and_then(|mut rows| rows.pop()))
    }

    /// [`Self::stage_window_on`] for several requests' windows at once,
    /// `state` given the window and the layer.
    fn stage_windows_on<'a>(
        &self,
        windows: &[(&Array, &Array)],
        state: impl Fn(usize, usize) -> Option<&'a LayerState>,
        target: StreamOrDevice,
    ) -> Result<Option<Vec<Array>>> {
        if !self.qwen4_m5.is_enabled() || !matches!(target, StreamOrDevice::Default) {
            return Ok(None);
        }
        let mut layers = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(index, layer)| Some((index, layer.ple.as_ref()?)));
        let (Some((index, ple)), None) = (layers.next(), layers.next()) else {
            return Ok(None);
        };
        let mut lookups = Vec::with_capacity(windows.len());
        for (window, (ids, parents)) in windows.iter().enumerate() {
            let Some(LayerState::Linear {
                ple: Some(state), ..
            }) = state(window, index)
            else {
                return Ok(None);
            };
            lookups.push((*ids, *parents, state));
        }
        ple.stage_on(&lookups, target)
    }

    /// [`Self::stage_windows_on`] for requests whose tokens the host has seen.
    fn stage_seen_windows_on(
        &self,
        lanes: &[SharedLane],
        tokens: &[Vec<u32>],
        target: StreamOrDevice,
    ) -> Result<Option<Vec<Array>>> {
        let mut layers = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(index, layer)| Some((index, layer.ple.as_ref()?)));
        let (Some((index, ple)), None) = (layers.next(), layers.next()) else {
            return Ok(None);
        };
        let mut lookups = Vec::with_capacity(lanes.len());
        for (lane, tokens) in lanes.iter().zip(tokens) {
            let Some(LayerState::Linear {
                ple: Some(state), ..
            }) = lane.cache.layers.get(index)
            else {
                return Ok(None);
            };
            lookups.push((tokens.as_slice(), lane.tree.parents(), state));
        }
        ple.stage_seen_on(&lookups, target)
    }

    /// Whether every window staged so far got its rows; a window that did not
    /// must not be used.
    fn check_staged_windows(&self) -> Result<()> {
        self.layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .try_for_each(super::ple::PleLayer::check_staged)
    }

    fn window_streams_of_on(&self, ids: &Array, target: StreamOrDevice) -> Result<Array> {
        let embedding = self.embedding.forward_on(ids, target)?;
        let streams = vec![&embedding; self.config.hc_count as usize];
        Ok(mlx::ops::shape::concatenate_on(&streams, -1, target)?)
    }

    /// The one multi-request verification shape with its own layer-major
    /// path: two requests with two tokens each fill the four positions the
    /// M5 Q1 kernels take in one pass.
    pub(crate) const VERIFY_WINDOW_ROWS: (usize, usize) = (2, 2);

    /// Whether [`Self::forward_verify_rows_on`] can take `rows` windows of
    /// `seq` tokens.
    pub(crate) fn verify_rows_ready(
        &self,
        rows: usize,
        seq: usize,
        target: StreamOrDevice,
    ) -> bool {
        (rows, seq) == Self::VERIFY_WINDOW_ROWS
            && self.batched_decode_ready(target)
            && self.layer_major_verify
    }

    /// Verification windows of equal width from several requests in one
    /// layer-major pass. Each position keeps the Q1 arithmetic of its own
    /// request's [`Self::forward_verify_hidden_tokens_on`]: the mixers,
    /// experts and head take all positions as one position-stable width, and
    /// each request's recurrence and attention run on its own tokens and
    /// state. Returns each request's hidden window and its prefix snapshots by
    /// layer. On error every cache is restored.
    pub(crate) fn forward_verify_rows_on(
        &self,
        tokens: &[u32],
        rows: &mut [FlashCache],
        positions: &[Option<Array>],
        target: StreamOrDevice,
    ) -> Result<(Vec<Array>, GroupPrefixes)> {
        let count = rows.len();
        ensure!(
            count > 0 && tokens.len().is_multiple_of(count) && positions.len() == count,
            "invalid Qwen4 verify rows"
        );
        let seq = tokens.len() / count;
        ensure!(
            self.verify_rows_ready(count, seq, target),
            "unsupported Qwen4 verify rows"
        );
        self.bind_weight_residency(target);
        for (r, row) in rows.iter().enumerate() {
            self.validate_request(&tokens[r * seq..(r + 1) * seq], row, &[])?;
            ensure!(row.position > 0, "Qwen4 verify rows need a prefix");
        }
        let _phase = crate::core::paging_stats::PhaseGuard::enter(
            crate::core::paging_stats::PagingPhase::Verify,
        );
        let bases: Vec<_> = rows.iter().map(FlashCache::snapshot).collect();
        let result = self.verify_rows_inner(tokens, rows, seq, positions, target);
        if result.is_err() {
            for (row, base) in rows.iter_mut().zip(&bases) {
                row.restore(base)?;
            }
        }
        result
    }

    fn verify_rows_inner(
        &self,
        tokens: &[u32],
        rows: &mut [FlashCache],
        seq: usize,
        positions: &[Option<Array>],
        target: StreamOrDevice,
    ) -> Result<(Vec<Array>, GroupPrefixes)> {
        let count = rows.len();
        let width = self.config.hc_count * self.config.hidden_size;
        let ids = Array::try_from((tokens, [1, tokens.len() as i32]))?;
        let embedding = self.embedding.forward_on(&ids, target)?;
        let streams = vec![&embedding; self.config.hc_count as usize];
        let mut hyper = mlx::ops::shape::concatenate_on(&streams, -1, target)?;
        let window = |a: &Array, r: usize| {
            let (lo, hi) = ((r * seq) as i32, ((r + 1) * seq) as i32);
            let w = a.shape().as_slice()[2];
            a.slice(&[0, lo, 0][..], &[1, hi, w][..])
        };
        let mut prefixes: GroupPrefixes = (0..self.layers.len())
            .map(|_| (0..count).map(|_| Vec::new()).collect())
            .collect();
        let mut submitted = SubmittedGroup(None);
        let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
        for (index, layer) in self.layers.iter().enumerate() {
            let block = layer.window_rows_block.as_ref().filter(|block| {
                block.shape() == (count, seq)
                    && rows.iter().all(|row| match &row.layers[index] {
                        LayerState::Linear { gdn, ple } => {
                            gdn.offsets()[0] > 0 && ple.is_some() == layer.ple.is_some()
                        }
                        LayerState::Sparse(_) => false,
                    })
            });
            hyper = if let Some(block) = block {
                let mut ple_states: Vec<Vec<super::ple::PleState>> =
                    (0..count).map(|_| Vec::new()).collect();
                let input = if let Some(ple) = &layer.ple {
                    let mut deltas = Vec::with_capacity(count);
                    for (r, row) in rows.iter_mut().enumerate() {
                        let LayerState::Linear {
                            ple: Some(state), ..
                        } = &mut row.layers[index]
                        else {
                            unreachable!()
                        };
                        deltas.push(ple.forward_collect_on(
                            &window(&hyper, r)?,
                            &tokens[r * seq..(r + 1) * seq],
                            None,
                            state,
                            Some(&mut ple_states[r]),
                            target,
                        )?);
                    }
                    &hyper
                        + &mlx::ops::shape::concatenate_on(
                            &deltas.iter().collect::<Vec<_>>(),
                            1,
                            target,
                        )?
                } else {
                    hyper.clone()
                };
                let mut caches = Vec::with_capacity(count);
                for row in rows.iter_mut() {
                    let position = row.position;
                    let LayerState::Linear { gdn, .. } = &mut row.layers[index] else {
                        unreachable!()
                    };
                    ensure!(gdn.offsets() == [position], "Qwen4 GDN position mismatch");
                    caches.push(&mut **gdn);
                }
                let y = block.forward(&input, &mut caches, &mut prefixes[index])?;
                for (snapshots, states) in prefixes[index].iter_mut().zip(ple_states) {
                    for (snapshot, ple) in snapshots.iter_mut().zip(states) {
                        if let LayerSnapshot::Linear(_, state) = snapshot {
                            *state = Some(ple);
                        }
                    }
                }
                y
            } else {
                match (&layer.attention, &layer.mlp) {
                    (Attention::Sparse(attention), Moe::Qwen4M5(moe))
                        if self.active_pages.is_none()
                            && rows
                                .iter()
                                .all(|row| matches!(row.layers[index], LayerState::Sparse(_))) =>
                    {
                        let _linear = crate::nn::product_stable_qmm::scope();
                        let branch = layer.attn_hc.branch_on(&hyper, target)?;
                        let mut ys = Vec::with_capacity(count);
                        for (r, row) in rows.iter_mut().enumerate() {
                            let position = row.position;
                            let LayerState::Sparse(state) = &mut row.layers[index] else {
                                unreachable!()
                            };
                            ensure!(state.offset == position, "Qwen4 QSA position mismatch");
                            ys.push(attention.forward_window_on(
                                &window(&branch.input, r)?,
                                state,
                                positions[r].as_ref(),
                                true,
                                target,
                            )?);
                        }
                        let y = mlx::ops::shape::concatenate_on(
                            &ys.iter().collect::<Vec<_>>(),
                            1,
                            target,
                        )?;
                        let mlp = layer.mlp_hc.after_branch_on(&branch, &y, target)?;
                        let _scope = crate::nn::moe_fast_path::scope();
                        moe.forward_branch_on(&mlp, target, index as i32)?
                    }
                    _ => anyhow::bail!("Qwen4 verify rows: layer {index} has no batched path"),
                }
            };
            ensure!(
                hyper.shape().as_slice() == [1, (count * seq) as i32, width],
                "Qwen4 verify rows hidden shape"
            );
            if index % 4 == 3 {
                mlx::transforms::async_eval(&[&hyper])?;
                submitted.0 = Some(hyper.clone());
            }
        }
        let hidden = if self.use_mtp_hidden() {
            hyper
        } else {
            let mut mixed = Vec::with_capacity(count * seq);
            for token in 0..(count * seq) as i32 {
                let input = hyper.slice(&[0, token, 0][..], &[1, token + 1, width][..])?;
                mixed.push(self.scheduler_hidden_on(&input, target)?);
            }
            mlx::ops::shape::concatenate_on(&mixed.iter().collect::<Vec<_>>(), 1, target)?
        };
        let hidden = (0..count)
            .map(|r| window(&hidden, r))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        mlx::transforms::eval(&hidden.iter().collect::<Vec<_>>())?;
        submitted.0 = None;
        for row in rows.iter_mut() {
            row.position += seq as i32;
        }
        Ok((hidden, prefixes))
    }

    /// Most rows of a pass that several requests' windows share.
    pub(super) const SHARED_WINDOW_ROWS: usize = 4 * window_tree::MAX_ROWS;

    /// Whether [`Self::verify_shared_window_on`] can take a pass at all.
    pub(super) fn shared_windows_ready(&self) -> bool {
        self.qwen4_m5.window() && self.layer_major_verify && self.active_pages.is_none()
    }

    /// One-pass verification windows of several requests, at most
    /// [`Self::SHARED_WINDOW_ROWS`] rows in all. Each request's rows have the
    /// arithmetic of its own window, whichever requests share the pass. The
    /// output holds every request's rows in turn; the snapshots are by layer,
    /// then request. On error every cache is restored.
    pub(super) fn verify_shared_window_on(
        &self,
        lanes: &mut [SharedLane],
        capture_layers: &[usize],
        target: StreamOrDevice,
    ) -> Result<(FlashHiddenOutput, GroupPrefixes)> {
        let rows: usize = lanes.iter().map(|lane| lane.tree.rows()).sum();
        ensure!(
            lanes.len() > 1
                && rows <= Self::SHARED_WINDOW_ROWS
                && lanes.iter().all(|lane| lane.tree.rows() > 1)
                && if self.use_mtp_hidden() {
                    capture_layers.is_empty()
                } else {
                    self.dflash_instance.is_some()
                }
                && self.shared_windows_ready()
                && matches!(target, StreamOrDevice::Default),
            "unsupported shared Qwen4 window"
        );
        for lane in lanes.iter() {
            self.validate_window(lane.tree.rows() as i32, &lane.cache, capture_layers)?;
            ensure!(
                lane.cache.position > 0,
                "a shared Qwen4 window needs a prefix"
            );
        }
        let _phase = crate::core::paging_stats::PhaseGuard::enter(
            crate::core::paging_stats::PagingPhase::Verify,
        );
        let bases: Vec<_> = lanes.iter().map(|lane| lane.cache.snapshot()).collect();
        let result = self.shared_window_inner(lanes, capture_layers, target);
        if result.is_err() {
            for (lane, base) in lanes.iter_mut().zip(&bases) {
                lane.cache.restore(base)?;
            }
        }
        result
    }

    fn shared_window_inner(
        &self,
        lanes: &mut [SharedLane],
        capture_layers: &[usize],
        target: StreamOrDevice,
    ) -> Result<(FlashHiddenOutput, GroupPrefixes)> {
        let _window = self.qwen4_m5.window_scope();
        let _shared = crate::nn::product_stable_qmm::shared_scope();
        let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
        let width = self.config.hc_count * self.config.hidden_size;
        let bound = Array::try_from((&[self.config.vocab_size - 1][..], ()))?;
        let mut spans = Vec::with_capacity(lanes.len());
        let mut end = 0;
        for lane in lanes.iter_mut() {
            let first = end;
            end += lane.tree.rows() as i32;
            spans.push((first, end));
            lane.ids = lane
                .ids
                .astype_on(Dtype::Uint32, target)?
                .minimum_on(&bound, target)?;
        }
        let total = end;
        let mut positions = vec![0; 3 * total as usize];
        for (lane, (first, end)) in lanes.iter().zip(&spans) {
            let own = lane.positions.to_vec::<i32>()?;
            let count = (end - first) as usize;
            for axis in 0..3 {
                positions[axis * total as usize + *first as usize..][..count]
                    .copy_from_slice(&own[axis * count..][..count]);
            }
        }
        let positions = Array::try_from((positions.as_slice(), [3, 1, total]))?;
        let mut started_ids = Vec::with_capacity(lanes.len());
        for lane in lanes.iter_mut() {
            started_ids.push(lane.started.as_mut().and_then(|started| {
                take_staged(started);
                started.pop()
            }));
        }
        let resident_ple = self
            .resident_ple_bytes
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0;
        let host_tokens = |r: usize, lane: &SharedLane| -> Result<Vec<u32>> {
            match &started_ids[r] {
                Some(ids) => started_tokens(ids, lane.tree.rows()),
                None => Ok(lane.ids.to_vec::<u32>()?),
            }
        };
        let mut tokens: Vec<Vec<u32>> = vec![Vec::new(); lanes.len()];
        let mut staged: Vec<Option<Array>> = vec![None; lanes.len()];
        if !resident_ple {
            for (r, (lane, tokens)) in lanes.iter().zip(&mut tokens).enumerate() {
                *tokens = host_tokens(r, lane)?;
            }
            if let Some(rows) = self.stage_seen_windows_on(lanes, &tokens, target)? {
                staged = rows.into_iter().map(Some).collect();
            }
        }
        let mut prefixes: GroupPrefixes = (0..self.layers.len())
            .map(|_| lanes.iter().map(|_| Vec::new()).collect())
            .collect();
        let mut histories = Vec::new();
        let mut captures = Vec::new();
        let mut submitted = SubmittedGroup(None);
        let mut hyper = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let next = if let Some(block) = &layer.linear_block {
                if index == 0 && lanes.iter().all(|lane| lane.started.is_some()) {
                    // Every request's own pass over its proposals already ran.
                    let mut parts = Vec::with_capacity(lanes.len());
                    for (lane, prefix) in lanes.iter_mut().zip(&mut prefixes[index]) {
                        let started = lane.started.take().expect("checked window start");
                        let LayerState::Linear { gdn, ple: None } = &mut lane.cache.layers[index]
                        else {
                            anyhow::bail!("a window start needs a plain linear layer")
                        };
                        block.commit(&started, gdn, &lane.tree, Some(prefix))?;
                        parts.push(
                            started[0]
                                .slice(&[0, 0, 0][..], &[1, lane.tree.rows() as i32, width][..])?,
                        );
                    }
                    mlx::ops::shape::concatenate_on(&parts.iter().collect::<Vec<_>>(), 1, target)?
                } else {
                    let mut input = match hyper.take() {
                        Some(hyper) => hyper,
                        None => {
                            let ids: Vec<&Array> = lanes.iter().map(|lane| &lane.ids).collect();
                            self.window_streams_of_on(
                                &mlx::ops::shape::concatenate_on(&ids, 1, target)?,
                                target,
                            )?
                        }
                    };
                    let mut ple_states: Vec<Vec<super::ple::PleState>> =
                        lanes.iter().map(|_| Vec::new()).collect();
                    if let Some(ple) = &layer.ple {
                        let mut deltas = Vec::with_capacity(lanes.len());
                        for (r, lane) in lanes.iter_mut().enumerate() {
                            let lookup = match &staged[r] {
                                Some(staged) => Some(super::ple::DeviceLookup::Staged(staged)),
                                None if resident_ple => {
                                    Some(super::ple::DeviceLookup::Tokens(&lane.ids))
                                }
                                None => None,
                            };
                            if lookup.is_none() && tokens[r].is_empty() {
                                tokens[r] = host_tokens(r, lane)?;
                            }
                            let LayerState::Linear {
                                ple: Some(state), ..
                            } = &mut lane.cache.layers[index]
                            else {
                                anyhow::bail!("missing PLE state")
                            };
                            if lookup.is_some() {
                                histories.push((index, r, state.history.clone()));
                            }
                            let _tree = window_tree::arm_shared(&lane.tree);
                            let (first, end) = spans[r];
                            deltas.push(ple.forward_collect_on(
                                &input.slice(&[0, first, 0][..], &[1, end, width][..])?,
                                &tokens[r],
                                lookup,
                                state,
                                Some(&mut ple_states[r]),
                                target,
                            )?);
                        }
                        input = &input
                            + &mlx::ops::shape::concatenate_on(
                                &deltas.iter().collect::<Vec<_>>(),
                                1,
                                target,
                            )?;
                        if index <= 1 {
                            mlx::transforms::async_eval(&[&input])?;
                        }
                    }
                    let states = lanes
                        .iter()
                        .map(|lane| match &lane.cache.layers[index] {
                            LayerState::Linear { gdn, .. } => Ok((&**gdn, &*lane.tree)),
                            LayerState::Sparse(_) => anyhow::bail!("expected a linear layer"),
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let (y, outputs) = block.run_shared(&input, &states)?;
                    for (r, (lane, outputs)) in lanes.iter_mut().zip(&outputs).enumerate() {
                        let LayerState::Linear { gdn, .. } = &mut lane.cache.layers[index] else {
                            unreachable!()
                        };
                        let prefix = &mut prefixes[index][r];
                        block.commit(outputs, gdn, &lane.tree, Some(prefix))?;
                        for (snapshot, ple) in
                            prefix.iter_mut().zip(std::mem::take(&mut ple_states[r]))
                        {
                            if let LayerSnapshot::Linear(_, state) = snapshot {
                                *state = Some(ple);
                            }
                        }
                    }
                    y
                }
            } else {
                let (Attention::Sparse(attention), Moe::Qwen4M5(moe)) =
                    (&layer.attention, &layer.mlp)
                else {
                    anyhow::bail!("Qwen4 layer {index} has no shared window")
                };
                let hyper = hyper.take().context("missing window streams")?;
                let _linear = crate::nn::product_stable_qmm::scope();
                let branch = layer.attn_hc.branch_on(&hyper, target)?;
                let mut states = lanes
                    .iter_mut()
                    .map(|lane| {
                        let position = lane.cache.position;
                        match &mut lane.cache.layers[index] {
                            LayerState::Sparse(state) if state.offset == position => {
                                Ok(super::attention::WindowLane {
                                    state,
                                    tree: std::rc::Rc::clone(&lane.tree),
                                    positions: &lane.positions,
                                })
                            }
                            _ => anyhow::bail!("Qwen4 QSA position mismatch"),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let y = attention.forward_shared_window_on(
                    &branch.input,
                    &mut states,
                    &positions,
                    target,
                )?;
                let mlp = layer.mlp_hc.after_branch_on(&branch, &y, target)?;
                let _scope = crate::nn::moe_fast_path::scope();
                moe.forward_branch_on(&mlp, target, index as i32)?
            };
            ensure!(
                next.shape().as_slice() == [1, total, width],
                "Qwen4 shared window shape"
            );
            let capture = capture_layers.binary_search(&index).is_ok();
            if capture {
                captures.push(self.capture_layer_on(index, &next, target)?);
            }
            if index % 4 == 3 || index <= 1 {
                if capture {
                    mlx::transforms::async_eval(&[&next, captures.last().unwrap()])?;
                } else {
                    mlx::transforms::async_eval(&[&next])?;
                }
                submitted.0 = Some(next.clone());
            }
            hyper = Some(next);
        }
        let hidden = self.scheduler_hidden_on(&hyper.context("missing window streams")?, target)?;
        mlx::transforms::async_eval(&[&hidden])?;
        submitted.0 = Some(hidden.clone());
        for (r, (lane, tokens)) in lanes.iter().zip(&mut tokens).enumerate() {
            if tokens.is_empty() {
                *tokens = host_tokens(r, lane)?;
            }
        }
        if staged.iter().any(Option::is_some) {
            self.check_staged_windows()?;
        }
        for (layer, r, base) in histories {
            let lane = &mut lanes[r];
            let mut rows: Vec<super::ple_index::PleHistory> = Vec::new();
            for ((snapshot, &token), &parent) in prefixes[layer][r]
                .iter_mut()
                .zip(&tokens[r])
                .zip(lane.tree.parents())
            {
                let mut history = rows.get(parent as usize).unwrap_or(&base).clone();
                history.advance_token(token)?;
                let LayerSnapshot::Linear(_, Some(ple)) = snapshot else {
                    anyhow::bail!("missing PLE prefix")
                };
                ple.history = history.clone();
                rows.push(history);
            }
            let LayerState::Linear { ple: Some(ple), .. } = &mut lane.cache.layers[layer] else {
                anyhow::bail!("missing PLE state")
            };
            ple.history = rows.pop().context("empty shared window")?;
        }
        submitted.0 = None;
        for lane in lanes.iter_mut() {
            lane.cache.position += lane.tree.rows() as i32;
        }
        Ok((FlashHiddenOutput { hidden, captures }, prefixes))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_on(
        &self,
        index: usize,
        tokens: &[u32],
        state: &mut LayerState,
        position: i32,
        input: &Array,
        positions: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        match self.forward_open_layer_on::<false>(
            index, tokens, state, position, input, None, false, None, positions, target,
        )? {
            LayerOutput::Streams(streams) => Ok(streams),
            LayerOutput::Open(..) => anyhow::bail!("Qwen4 layer left open unasked"),
        }
    }

    /// One layer. `open` is the previous layer's output still apart from its
    /// streams (see [`LayerOutput::Open`]), which `input` then does not
    /// hold; `leave_open` asks for this layer's output in that form, and is
    /// honoured only on the M5 expert route.
    #[allow(clippy::too_many_arguments)]
    fn forward_open_layer_on<const M1: bool>(
        &self,
        index: usize,
        tokens: &[u32],
        state: &mut LayerState,
        position: i32,
        input: &Array,
        open: Option<&(super::hyper::HyperBranch, Array)>,
        leave_open: bool,
        capture_input: Option<&mut Vec<Array>>,
        positions: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<LayerOutput> {
        let layer = &self.layers[index];
        ensure!(
            open.is_none() || tokens.len() > 1,
            "Qwen4 open layer input outside a chunk"
        );
        if let (Some(block), LayerState::Linear { gdn, ple }) = (&layer.linear_block, &mut *state) {
            if tokens.len() == 1
                && matches!(target, StreamOrDevice::Default)
                && position > 0
                && (ple.is_none() || block.one_pass())
            {
                ensure!(gdn.offsets() == [position], "Qwen4 GDN position mismatch");
                let x = if let (Some(ple), Some(state)) = (&layer.ple, ple) {
                    input + &ple.forward_on(input, tokens, state, target)?
                } else {
                    input.clone()
                };
                return block.step(&x, &mut [gdn]).map(LayerOutput::Streams);
            }
        }
        let decode = layer
            .decode
            .lock()
            .map_err(|_| anyhow::anyhow!("decode graph poisoned"))?;
        if let (Some(graph), LayerState::Linear { gdn, ple }) = (&*decode, &mut *state) {
            if tokens.len() == 1 && matches!(target, StreamOrDevice::Default) && position > 0 {
                ensure!(gdn.offsets() == [position], "Qwen4 GDN position mismatch");
                let x = if let (Some(ple), Some(state)) = (&layer.ple, ple) {
                    input + &ple.forward_on(input, tokens, state, target)?
                } else {
                    input.clone()
                };
                let [y, conv, recurrent]: [Array; 3] = graph
                    .invoke_metal_block(&[&x, gdn.conv_state(), gdn.recurrent_state()])?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Qwen4 decode graph output count"))?;
                gdn.advance(&[1])?;
                gdn.update_conv(conv);
                gdn.update_recurrent(recurrent);
                return Ok(LayerOutput::Streams(y));
            }
        }
        let sparse_decode = layer
            .sparse_decode
            .lock()
            .map_err(|_| anyhow::anyhow!("decode graph poisoned"))?;
        if let (Some(block), Attention::Sparse(attention), LayerState::Sparse(state)) =
            (&*sparse_decode, &layer.attention, &mut *state)
        {
            if tokens.len() == 1 && matches!(target, StreamOrDevice::Default) {
                ensure!(state.offset == position, "Qwen4 QSA offset mismatch");
                let [x, gate] = block
                    .before_attention
                    .invoke_metal_block(&[input])?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Qwen4 attention mixer arity"))?;
                let y = attention.forward_positions_on(&x, state, positions, target)?;
                let [out] = block
                    .after_attention
                    .invoke_metal_block(&[input, &gate, &y])?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Qwen4 sparse MLP outputs"))?;
                return Ok(LayerOutput::Streams(out));
            }
        }
        let branch = self.forward_attention_branch_on::<M1>(
            index,
            tokens,
            state,
            position,
            input,
            open,
            capture_input,
            positions,
            target,
        )?;
        let output = match &layer.mlp {
            Moe::Resident(moe) => moe
                .lock()
                .map_err(|_| anyhow::anyhow!("experts poisoned"))?
                .forward_on(&branch.input, target, index as i32)?,
            Moe::Qwen4M5(moe) => {
                let _m5 = crate::nn::moe_fast_path::scope();
                if leave_open {
                    let output = moe.forward_on(&branch.input, target, index as i32)?;
                    return Ok(LayerOutput::Open(branch, output));
                }
                return moe
                    .forward_branch_on(&branch, target, index as i32)
                    .map(LayerOutput::Streams);
            }
            Moe::Paged(moe) if M1 && tokens.len() > 1 => {
                moe.forward_m1_chunk_on(&branch.input, target, index as i32)?
            }
            Moe::Paged(moe) => moe.forward_on(&branch.input, target, index as i32)?,
        };
        branch.combine_on(&output, target).map(LayerOutput::Streams)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_attention_branch_on<const M1: bool>(
        &self,
        index: usize,
        tokens: &[u32],
        state: &mut LayerState,
        position: i32,
        input: &Array,
        open: Option<&(super::hyper::HyperBranch, Array)>,
        capture_input: Option<&mut Vec<Array>>,
        positions: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<super::hyper::HyperBranch> {
        let layer = &self.layers[index];
        let branch = if let Some((previous, output)) = open {
            ensure!(
                !layer.reads_streams(state),
                "Qwen4 open layer input before a layer that reads the streams"
            );
            layer.attn_hc.after_branch_on(previous, output, target)?
        } else {
            let mut hyper = input.clone();
            if let (
                Some(ple),
                LayerState::Linear {
                    ple: Some(state), ..
                },
            ) = (&layer.ple, &mut *state)
            {
                let delta = ple.forward_on(&hyper, tokens, state, target)?;
                hyper = mlx::ops::binary::add_on(&hyper, &delta, target)?;
            }
            // Ordinary weights only: a compiled mixer has its own path.
            let plain = if M1 && tokens.len() == 1 && matches!(target, StreamOrDevice::Default) {
                layer.attn_hc.plain_weights()
            } else {
                None
            };
            match plain {
                Some(weights) => weights
                    .lock()
                    .map_err(|_| anyhow::anyhow!("attention mixer poisoned"))?
                    .m1_branch_on(&hyper, target)?,
                None => layer.attn_hc.branch_on(&hyper, target)?,
            }
        };
        if let Some(captures) = capture_input {
            captures.push(branch.input.clone());
        }
        let output = match (&layer.attention, &mut *state) {
            (Attention::Linear(gdn), LayerState::Linear { gdn: state, .. }) => {
                ensure!(state.offsets() == [position], "Flash GDN position mismatch");
                if M1
                    && tokens.len() == 1
                    && position > 0
                    && matches!(target, StreamOrDevice::Default)
                {
                    super::m1_verify::recurrent_step(
                        gdn,
                        &branch.input,
                        state,
                        target,
                        index as i32,
                    )?
                } else {
                    gdn.forward_on(&branch.input, state, target, index as i32)?
                }
            }
            (Attention::Sparse(attention), LayerState::Sparse(state)) => {
                ensure!(state.offset == position, "Flash QSA position mismatch");
                attention.forward_rows_inner::<M1>(
                    &branch.input,
                    state,
                    positions,
                    false,
                    target,
                )?
            }
            _ => anyhow::bail!("Flash layer state mismatch"),
        };
        // Use the ordinary one-row fused residual and RMS update without
        // enabling the resident model's compiled graph or hardware profile.
        if M1 && tokens.len() == 1 && matches!(target, StreamOrDevice::Default) {
            if let Some(weights) = layer.mlp_hc.plain_weights() {
                return weights
                    .lock()
                    .map_err(|_| anyhow::anyhow!("MLP mixer poisoned"))?
                    .m1_after_branch_on(&branch, &output, target);
            }
        }
        layer.mlp_hc.after_branch_on(&branch, &output, target)
    }

    /// Layer-major requests with isolated attention/recurrent state and one
    /// shared routed expert execution per layer. Verification keeps Q1
    /// attention/HC arithmetic and records each token's rollback snapshot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_group_on(
        &self,
        tokens: &[Vec<u32>],
        rows: &mut [FlashCache],
        captures: &[usize],
        positions: &[Option<Array>],
        embeddings: &[Option<Array>],
        verify: bool,
        target: StreamOrDevice,
    ) -> Result<GroupOutput> {
        let mut hyper = Vec::new();
        let mut captured: Vec<Vec<Array>> = (0..rows.len()).map(|_| Vec::new()).collect();
        let mut prefixes: Vec<Vec<Vec<LayerSnapshot>>> = (0..self.layers.len())
            .map(|_| (0..rows.len()).map(|_| Vec::new()).collect())
            .collect();
        for (r, t) in tokens.iter().enumerate() {
            if t.is_empty() {
                hyper.push(None);
                continue;
            }
            self.validate_request(t, &rows[r], captures)?;
            let ids = Array::try_from((t.as_slice(), [1, t.len() as i32]))?;
            let embedding = match &embeddings[r] {
                Some(e) => e.clone(),
                None => self.embedding.forward_on(&ids, target)?,
            };
            hyper.push(Some(mlx::ops::shape::concatenate_on(
                &vec![&embedding; self.config.hc_count as usize],
                -1,
                target,
            )?));
        }
        for (index, layer) in self.layers.iter().enumerate() {
            let mut branches = Vec::new();
            let mut owners = Vec::new();
            for (r, t) in tokens.iter().enumerate() {
                let Some(hyper) = &hyper[r] else {
                    continue;
                };
                let chunks = if verify { t.len() } else { 1 };
                for token in 0..chunks {
                    let (start, end) = if verify {
                        (token as i32, token as i32 + 1)
                    } else {
                        (0, t.len() as i32)
                    };
                    let input = hyper.slice(
                        &[0, start, 0][..],
                        &[1, end, self.config.hc_count * self.config.hidden_size][..],
                    )?;
                    let p = positions[r]
                        .as_ref()
                        .map(|p| p.slice(&[0, 0, start][..], &[3, 1, end][..]))
                        .transpose()?;
                    let position = rows[r].position + start;
                    let branch = self.forward_attention_branch_on::<false>(
                        index,
                        &t[start as usize..end as usize],
                        &mut rows[r].layers[index],
                        position,
                        &input,
                        None,
                        None,
                        p.as_ref(),
                        target,
                    )?;
                    if verify && matches!(rows[r].layers[index], LayerState::Linear { .. }) {
                        prefixes[index][r].push(rows[r].layers[index].snapshot());
                    }
                    branches.push(branch);
                    owners.push(r);
                }
            }
            if branches.is_empty() {
                continue;
            }
            let inputs: Vec<_> = branches.iter().map(|b| b.input.clone()).collect();
            let output = match &layer.mlp {
                Moe::Paged(moe) => moe.forward_rows_on(&inputs, &owners, target, index as i32)?,
                Moe::Resident(moe) => inputs
                    .iter()
                    .map(|x| {
                        moe.lock()
                            .map_err(|_| anyhow::anyhow!("experts poisoned"))?
                            .forward_on(x, target, index as i32)
                    })
                    .collect::<Result<Vec<_>>>()?,
                Moe::Qwen4M5(moe) => {
                    let _m5 = crate::nn::moe_fast_path::scope();
                    inputs
                        .iter()
                        .map(|x| moe.forward_on(x, target, index as i32))
                        .collect::<Result<Vec<_>>>()?
                }
            };
            let mut per_row: Vec<Vec<Array>> = (0..rows.len()).map(|_| Vec::new()).collect();
            for ((branch, output), r) in branches.into_iter().zip(output).zip(owners) {
                per_row[r].push(branch.combine_on(&output, target)?);
            }
            for (r, parts) in per_row.into_iter().enumerate() {
                if parts.is_empty() {
                    continue;
                }
                let refs: Vec<_> = parts.iter().collect();
                let joined = mlx::ops::shape::concatenate_on(&refs, 1, target)?;
                if captures.binary_search(&index).is_ok() {
                    captured[r].push(self.capture_layer_on(index, &joined, target)?);
                }
                if index % 4 == 3 {
                    joined.eval()?;
                }
                hyper[r] = Some(joined);
            }
        }
        let mut outputs = Vec::new();
        for (r, h) in hyper.into_iter().enumerate() {
            let hidden = if let Some(h) = h {
                let hidden = if verify {
                    let parts = (0..tokens[r].len() as i32)
                        .map(|t| {
                            self.scheduler_hidden_on(
                                &h.slice(
                                    &[0, t, 0][..],
                                    &[1, t + 1, self.config.hc_count * self.config.hidden_size][..],
                                )?,
                                target,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    mlx::ops::shape::concatenate_on(&parts.iter().collect::<Vec<_>>(), 1, target)?
                } else {
                    self.scheduler_hidden_on(&h, target)?
                };
                hidden.eval()?;
                hidden
            } else {
                Array::zeros([1, 0, self.scheduler_hidden_width()], Dtype::Bfloat16)?
            };
            for c in &captured[r] {
                c.eval()?;
            }
            rows[r].position += tokens[r].len() as i32;
            outputs.push(FlashHiddenOutput {
                hidden,
                captures: std::mem::take(&mut captured[r]),
            });
        }
        Ok((outputs, prefixes))
    }

    /// Largest request count [`Self::forward_decode_rows_on`] takes at once.
    pub(crate) const DECODE_ROWS: usize = super::qwen4_m5::BatchLinearBlock::MAX_ROWS;

    /// Whether one decode token from each of several requests can run as one
    /// batch: resident M5 experts. With MTP loaded the rows keep their
    /// unmixed streams, as single-token decode does.
    pub(crate) fn batched_decode_ready(&self, target: StreamOrDevice) -> bool {
        matches!(target, StreamOrDevice::Default)
            && self.qwen4_m5.is_enabled()
            && self.experts.is_none()
            && self.active_pages.is_none()
            && self
                .layers
                .iter()
                .all(|layer| matches!(layer.mlp, Moe::Qwen4M5(_)))
    }

    /// One decode token for each of 2 to [`Self::DECODE_ROWS`] requests.
    /// Mixers and experts run the rows as one position-stable width; GDN,
    /// PLE and sparse attention run per row on that row's state. Each row's
    /// hidden state equals its own single-token forward.
    pub(crate) fn forward_decode_rows_on(
        &self,
        tokens: &[u32],
        rows: &mut [&mut FlashCache],
        positions: &[Option<Array>],
        target: StreamOrDevice,
    ) -> Result<Vec<Array>> {
        let count = rows.len();
        ensure!(
            (2..=Self::DECODE_ROWS).contains(&count)
                && tokens.len() == count
                && positions.len() == count
                && self.batched_decode_ready(target),
            "invalid Qwen4 batched decode"
        );
        self.bind_weight_residency(target);
        for (row, token) in rows.iter().zip(tokens) {
            self.validate_request(std::slice::from_ref(token), row, &[])?;
            ensure!(row.position > 0, "Qwen4 batched decode needs a prefix");
        }
        // The kernels of a lone token, as [`Self::forward_inputs_on`] takes.
        let _window = self.qwen4_m5.window_scope();
        let width = self.config.hc_count * self.config.hidden_size;
        let ids = Array::try_from((tokens, [1, count as i32]))?;
        let embedding = self.embedding.forward_on(&ids, target)?;
        let streams = vec![&embedding; self.config.hc_count as usize];
        let mut hyper = mlx::ops::shape::concatenate_on(&streams, -1, target)?;
        let mut submitted = SubmittedGroup(None);
        for (index, layer) in self.layers.iter().enumerate() {
            let linear = layer.linear_block.as_ref().filter(|_| {
                rows.iter().all(|row| match &row.layers[index] {
                    LayerState::Linear { ple, .. } => ple.is_some() == layer.ple.is_some(),
                    LayerState::Sparse(_) => false,
                })
            });
            let sparse = match (&layer.attention, &layer.mlp) {
                (Attention::Sparse(attention), Moe::Qwen4M5(moe))
                    if rows
                        .iter()
                        .all(|row| matches!(row.layers[index], LayerState::Sparse(_))) =>
                {
                    Some((attention, moe))
                }
                _ => None,
            };
            hyper = if let Some(block) = linear {
                // A PLE layer adds each row's own PLE input before the block.
                let input = if let Some(ple) = &layer.ple {
                    let mut deltas = Vec::with_capacity(count);
                    for (r, row) in rows.iter_mut().enumerate() {
                        let LayerState::Linear {
                            ple: Some(state), ..
                        } = &mut row.layers[index]
                        else {
                            unreachable!()
                        };
                        let x =
                            hyper.slice(&[0, r as i32, 0][..], &[1, r as i32 + 1, width][..])?;
                        deltas.push(ple.forward_on(&x, &tokens[r..r + 1], state, target)?);
                    }
                    &hyper
                        + &mlx::ops::shape::concatenate_on(
                            &deltas.iter().collect::<Vec<_>>(),
                            1,
                            target,
                        )?
                } else {
                    hyper.clone()
                };
                let mut caches = Vec::with_capacity(count);
                for row in rows.iter_mut() {
                    let position = row.position;
                    let LayerState::Linear { gdn, .. } = &mut row.layers[index] else {
                        unreachable!()
                    };
                    ensure!(gdn.offsets() == [position], "Qwen4 GDN position mismatch");
                    caches.push(&mut **gdn);
                }
                match &layer.batch_linear_block {
                    Some(batch) => batch.forward(&input, &mut caches)?,
                    None => block.step(&input, &mut caches)?,
                }
            } else if let Some((attention, moe)) = sparse {
                use super::attention::position_stable as stable;
                let branch = stable(|| layer.attn_hc.branch_on(&hyper, target))?;
                let mut states = Vec::with_capacity(count);
                for row in rows.iter_mut() {
                    let position = row.position;
                    let LayerState::Sparse(state) = &mut row.layers[index] else {
                        unreachable!()
                    };
                    ensure!(state.offset == position, "Qwen4 QSA position mismatch");
                    states.push(state);
                }
                let y = attention.forward_rows_on(&branch.input, &mut states, positions, target)?;
                let branch = stable(|| layer.mlp_hc.after_branch_on(&branch, &y, target))?;
                let _m5 = crate::nn::moe_fast_path::scope();
                moe.forward_branch_on(&branch, target, index as i32)?
            } else {
                let Moe::Qwen4M5(moe) = &layer.mlp else {
                    anyhow::bail!("Qwen4 batched decode needs M5 experts")
                };
                let mut branches = Vec::with_capacity(count);
                for (r, row) in rows.iter_mut().enumerate() {
                    let input =
                        hyper.slice(&[0, r as i32, 0][..], &[1, r as i32 + 1, width][..])?;
                    let position = row.position;
                    branches.push(self.forward_attention_branch_on::<false>(
                        index,
                        &tokens[r..r + 1],
                        &mut row.layers[index],
                        position,
                        &input,
                        None,
                        None,
                        positions[r].as_ref(),
                        target,
                    )?);
                }
                let join = |field: fn(&super::hyper::HyperBranch) -> &Array| {
                    mlx::ops::shape::concatenate_on(
                        &branches.iter().map(field).collect::<Vec<_>>(),
                        1,
                        target,
                    )
                };
                let branch = super::hyper::HyperBranch {
                    input: join(|b| &b.input)?,
                    residual: join(|b| &b.residual)?,
                    injection: join(|b| &b.injection)?,
                };
                let _m5 = crate::nn::moe_fast_path::scope();
                moe.forward_branch_on(&branch, target, index as i32)?
            };
            if index % 4 == 3 {
                mlx::transforms::async_eval(&[&hyper])?;
                submitted.0 = Some(hyper.clone());
            }
        }
        // The MTP head reads the unmixed streams; the head mixes them later.
        let mixed = if self.use_mtp_hidden() {
            hyper
        } else {
            let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
            self.mixer.final_mix_on(&hyper, target)?
        };
        let hidden_width = self.scheduler_hidden_width();
        let hidden = (0..count as i32)
            .map(|r| mixed.slice(&[0, r, 0][..], &[1, r + 1, hidden_width][..]))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        mlx::transforms::eval(&hidden.iter().collect::<Vec<_>>())?;
        submitted.0 = None;
        for row in rows.iter_mut() {
            row.position += 1;
        }
        Ok(hidden)
    }

    fn forward_inner<const M1: bool>(
        &self,
        tokens: &[u32],
        cache: &mut FlashCache,
        capture_layers: &[usize],
        positions: Option<&Array>,
        embeddings: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<FlashHiddenOutput> {
        if let Some(rows) = self.layer_major_rows().filter(|&rows| tokens.len() > rows) {
            return self.forward_window_by_layer(
                tokens,
                cache,
                capture_layers,
                positions,
                embeddings,
                rows,
                target,
            );
        }
        let seq = tokens.len() as i32;
        let mut chunk_scope =
            (self.qwen4_m5.window() && seq > 8 && matches!(target, StreamOrDevice::Default))
                .then(crate::nn::product_stable_qmm::chunk_scope);
        let mut hyper = self.window_streams_on(tokens, embeddings, target)?;
        let mut captures = Vec::new();
        // Resident single-token decode reads nothing back between groups, so
        // its groups are submitted without waiting. Paged paths keep the wait.
        let nonblocking = self.experts.is_none() && self.active_pages.is_none();
        let mut submitted = SubmittedGroup(None);
        // A prefill chunk hands each layer's output to the next still open
        // (see `LayerOutput::Open`), except where something reads the
        // streams between the two.
        let chunk = seq > 4
            && matches!(target, StreamOrDevice::Default)
            && hyper.dtype() == Dtype::Bfloat16;
        let mut open: Option<(super::hyper::HyperBranch, Array)> = None;
        // A draft tap at layer i consumes the attention input of i + 1.
        // Reuse that input unless PLE changes the streams before the mix.
        let reuse_taps =
            chunk && self.dflash_instance.is_some() && (M1 || self.qwen4_m5.is_enabled());
        let mut capture_input = false;
        // The drafted decode after a chunk reads its last hidden row alone,
        // so the last layer adds the others to its history and runs no more.
        let last = self.layers.len() - 1;
        let last_row = chunk_scope.is_some()
            && reuse_taps
            && positions.is_some()
            && nonblocking
            && capture_layers.last().is_none_or(|&layer| layer < last)
            && self.layers[last].ple.is_none()
            && !self.use_mtp_hidden();
        let mut last_hidden = None;
        for (index, state) in cache.layers.iter_mut().enumerate() {
            if let (true, true, LayerState::Sparse(state), Some(positions)) =
                (last_row, index == last, &mut *state, positions)
            {
                let branch = match open.take() {
                    Some((previous, output)) => self.layers[index]
                        .attn_hc
                        .after_branch_on(&previous, &output, target)?,
                    None => self.layers[index].attn_hc.branch_on(&hyper, target)?,
                };
                if capture_input {
                    captures.push(branch.input.clone());
                }
                last_hidden = Some(self.forward_last_row_on(
                    index,
                    &branch,
                    state,
                    positions,
                    &mut chunk_scope,
                    target,
                )?);
                break;
            }
            if self.layers[index].reads_streams(state) {
                if let Some((branch, output)) = open.take() {
                    hyper = super::qwen4_m5::combine_on(&branch, &output, target)?;
                }
            }
            let captured = capture_layers.binary_search(&index).is_ok();
            let leave_open = chunk && !captured && index + 1 < self.layers.len();
            match self.forward_open_layer_on::<M1>(
                index,
                tokens,
                state,
                cache.position,
                &hyper,
                open.as_ref(),
                leave_open,
                capture_input.then_some(&mut captures),
                positions,
                target,
            )? {
                LayerOutput::Streams(streams) => {
                    hyper = streams;
                    open = None;
                }
                LayerOutput::Open(branch, output) => open = Some((branch, output)),
            }
            capture_input = captured
                && reuse_taps
                && self
                    .layers
                    .get(index + 1)
                    .is_some_and(|layer| layer.ple.is_none());
            if captured && !capture_input {
                captures.push(self.capture_layer_on(index, &hyper, target)?);
            }
            // Submit bounded subgraphs; do not retain a 48-layer lazy graph.
            // An open layer's expert output is the last thing it computed.
            // The qualified M1 path is fully paged. Each following
            // layer synchronizes its routes and the final outputs below
            // are evaluated together, including any retained draft taps.
            if !M1 && index % 4 == 3 {
                let group = open.as_ref().map_or(&hyper, |(_, output)| output);
                if nonblocking {
                    mlx::transforms::async_eval(&[group])?;
                    submitted.0 = Some(group.clone());
                } else {
                    group.eval()?;
                }
            }
        }
        ensure!(open.is_none(), "Qwen4 last layer left open");
        let hidden = match last_hidden {
            Some(hidden) => hidden,
            None => self.scheduler_hidden_on(&hyper, target)?,
        };
        let mut outputs = vec![&hidden];
        outputs.extend(&captures);
        // A chunk whose caller waits for what it keeps of it is submitted and
        // left running: what the host does between two chunks then goes on
        // beside this one's last layers, not beside an idle GPU.
        if last_row && crate::models::dflash2::ChunkWaitLeftToCaller::held() {
            mlx::transforms::async_eval(&outputs)?;
        } else {
            mlx::transforms::eval(&outputs)?;
        }
        // `hidden` depends on every submitted group: nothing else is in
        // flight, and nothing at all unless the caller waits for it.
        submitted.0 = None;
        cache.position += seq;
        Ok(FlashHiddenOutput { hidden, captures })
    }

    /// The last layer of a prefill chunk when only its last row is read. The
    /// rows before it join the layer's history, and the last one runs as a
    /// decode token does, outside the chunk's scope.
    fn forward_last_row_on(
        &self,
        index: usize,
        branch: &super::hyper::HyperBranch,
        state: &mut QsaState,
        positions: &Array,
        chunk: &mut Option<crate::nn::product_stable_qmm::ChunkScope>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let layer = &self.layers[index];
        let (Attention::Sparse(attention), Moe::Qwen4M5(moe)) = (&layer.attention, &layer.mlp)
        else {
            anyhow::bail!("Qwen4 last layer is not a sparse M5 layer");
        };
        let rows = |a: &Array, axis: usize, from: i32, to: i32| -> Result<Array> {
            let (mut start, mut stop) = (vec![0; a.ndim()], a.shape().as_slice().to_vec());
            (start[axis], stop[axis]) = (from, to);
            Ok(a.slice_on(start.as_slice(), stop.as_slice(), target)?)
        };
        let seq = branch.input.shape().as_slice()[1];
        attention.append_on(
            &rows(&branch.input, 1, 0, seq - 1)?,
            state,
            &rows(positions, 2, 0, seq - 1)?,
            target,
        )?;
        *chunk = None;
        let _window = self.qwen4_m5.window_scope();
        let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
        let _linear = crate::nn::product_stable_qmm::scope();
        let row = super::hyper::HyperBranch {
            input: rows(&branch.input, 1, seq - 1, seq)?,
            injection: rows(&branch.injection, 1, seq - 1, seq)?,
            residual: rows(&branch.residual, 1, seq - 1, seq)?,
        };
        let y = attention.forward_window_on(
            &row.input,
            state,
            Some(&rows(positions, 2, seq - 1, seq)?),
            true,
            target,
        )?;
        let mlp = layer.mlp_hc.after_branch_on(&row, &y, target)?;
        let _experts = crate::nn::moe_fast_path::scope();
        let streams = moe.forward_branch_on(&mlp, target, index as i32)?;
        self.scheduler_hidden_on(&streams, target)
    }

    /// The hyper-connection streams entering the first layer.
    fn window_streams_on(
        &self,
        tokens: &[u32],
        embeddings: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let embedding = match embeddings {
            Some(e) => e.clone(),
            None => {
                let ids = Array::try_from((tokens, [1, tokens.len() as i32]))?;
                self.embedding.forward_on(&ids, target)?
            }
        };
        let streams = vec![&embedding; self.config.hc_count as usize];
        Ok(mlx::ops::shape::concatenate_on(&streams, -1, target)?)
    }

    /// A window longer than `rows` with paged experts: every layer runs over
    /// the window's `rows`-token chunks in order before the next layer
    /// starts. Each chunk meets exactly the operations it would as its own
    /// forward, so the result is that of the chunks run one after another,
    /// while each layer's routed experts are read once for the window.
    #[allow(clippy::too_many_arguments)]
    fn forward_window_by_layer(
        &self,
        tokens: &[u32],
        cache: &mut FlashCache,
        capture_layers: &[usize],
        positions: Option<&Array>,
        embeddings: Option<&Array>,
        rows: usize,
        target: StreamOrDevice,
    ) -> Result<FlashHiddenOutput> {
        let hidden_size = self.config.hidden_size;
        // Chunk ends as the scheduler places them: an image's placeholder
        // run stays in one chunk.
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < tokens.len() {
            let end = (start + rows).min(tokens.len());
            let end = if embeddings.is_some() {
                crate::core::model_input::extend_vl_chunk_end_for_image_pad(
                    tokens,
                    self.image_token_id,
                    start as i32,
                    end as i32,
                ) as usize
            } else {
                end
            };
            chunks.push((start, end));
            start = end;
        }
        let mut hypers = chunks
            .iter()
            .map(|&(start, end)| {
                let e = embeddings
                    .map(|e| e.slice(&[0, start as i32, 0][..], &[1, end as i32, hidden_size][..]))
                    .transpose()?;
                self.window_streams_on(&tokens[start..end], e.as_ref(), target)
            })
            .collect::<Result<Vec<_>>>()?;
        let chunk_positions = chunks
            .iter()
            .map(|&(start, end)| {
                positions
                    .map(|p| p.slice(&[0, 0, start as i32][..], &[3, 1, end as i32][..]))
                    .transpose()
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut captures: Vec<Vec<Array>> = vec![Vec::new(); chunks.len()];
        for (index, state) in cache.layers.iter_mut().enumerate() {
            let captured = capture_layers.binary_search(&index).is_ok();
            for (chunk, &(start, end)) in chunks.iter().enumerate() {
                let hyper = self.forward_layer_on(
                    index,
                    &tokens[start..end],
                    state,
                    cache.position + start as i32,
                    &hypers[chunk],
                    chunk_positions[chunk].as_ref(),
                    target,
                )?;
                if captured {
                    let capture = self.capture_layer_on(index, &hyper, target)?;
                    capture.eval()?;
                    captures[chunk].push(capture);
                }
                // Each chunk's layer is complete before the next chunk
                // reuses the layer's experts and state.
                hyper.eval()?;
                hypers[chunk] = hyper;
            }
        }
        let hidden = hypers
            .iter()
            .map(|hyper| self.scheduler_hidden_on(hyper, target))
            .collect::<Result<Vec<_>>>()?;
        let hidden =
            mlx::ops::shape::concatenate_on(&hidden.iter().collect::<Vec<_>>(), 1, target)?;
        hidden.eval()?;
        let captures = (0..capture_layers.len())
            .map(|layer| -> Result<Array> {
                let parts: Vec<&Array> = captures.iter().map(|chunk| &chunk[layer]).collect();
                let joined = mlx::ops::shape::concatenate_on(&parts, 1, target)?;
                joined.eval()?;
                Ok(joined)
            })
            .collect::<Result<Vec<_>>>()?;
        cache.position += tokens.len() as i32;
        Ok(FlashHiddenOutput { hidden, captures })
    }

    fn capture_layer_on(
        &self,
        index: usize,
        hyper: &Array,
        target: StreamOrDevice,
    ) -> Result<Array> {
        if self.dflash_instance.is_some() {
            // The draft's layer i reads the pre-attention mix of i+1.
            let next = self
                .layers
                .get(index + 1)
                .context("Qwen4 draft tap past last HC mix")?;
            // Match the launch geometry of the following GDN layer. A wide
            // QMM here rounds differently from its batched Q1 projections.
            let whole = crate::nn::product_stable_qmm::stable_rows();
            let wide = crate::nn::product_stable_qmm::q1_batch_armed()
                && (whole + 1..=8).contains(&hyper.shape().as_slice()[1]);
            return verify_tiles(hyper, wide, target, |x, _, _| {
                Ok(next.attn_hc.branch_on(x, target)?.input)
            });
        }
        capture_hc_mean_on(hyper, self.config.hc_count, self.config.hidden_size, target)
    }

    pub(crate) fn embed_on(&self, ids: &Array, target: StreamOrDevice) -> Result<Array> {
        self.embedding.forward_on(ids, target)
    }
    pub(crate) fn use_mtp_hidden(&self) -> bool {
        self.mtp_enabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn scheduler_hidden_width(&self) -> i32 {
        if self.use_mtp_hidden() {
            self.config.hc_count * self.config.hidden_size
        } else {
            self.config.hidden_size
        }
    }

    fn scheduler_hidden_on(&self, hyper: &Array, target: StreamOrDevice) -> Result<Array> {
        if self.use_mtp_hidden() {
            Ok(hyper.clone())
        } else {
            self.mixer.final_mix_on(hyper, target)
        }
    }

    pub(crate) fn project_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        if hidden.shape().as_slice().last()
            == Some(&(self.config.hc_count * self.config.hidden_size))
        {
            let mixed = {
                let _window = self.qwen4_m5.window_scope();
                self.mixer.final_mix_on(hidden, target)?
            };
            // Where windows verify in one pass, a lone row takes their
            // kernel: its logits do not depend on what it is projected with.
            if let (true, [1, rows, width]) = (self.qwen4_m5.window(), mixed.shape().as_slice()) {
                if let Some(head) = self.head.quantized_parts() {
                    let flat = mixed.reshape_on([*rows, *width], target)?;
                    if let Some(y) = super::qwen4_m5::head_rows_on(&flat, &head, target)? {
                        return Ok(mlx::ops::shape::expand_dims_on(&y, 0, target)?);
                    }
                }
            }
            self.head.forward_on(&mixed, target)
        } else {
            self.head.forward_on(hidden, target)
        }
    }
}

thread_local! {
    static WINDOW_START: std::cell::RefCell<Option<Vec<Array>>> =
        const { std::cell::RefCell::new(None) };
}

/// The staged n-gram rows that [`Qwen4TextModel::start_window_on`] put after
/// its layer's outputs, if it staged any.
fn take_staged(started: &mut Vec<Array>) -> Option<Array> {
    started.pop().filter(|staged| staged.size() > 0)
}

/// The first `rows` tokens a window start ran over, from the array
/// [`Qwen4TextModel::start_windows_on`] left behind its outputs. The device
/// writes them before the rest of the verify, so reading them does not wait
/// for that.
fn started_tokens(tokens: &Array, rows: usize) -> Result<Vec<u32>> {
    let mut tokens = tokens.to_vec::<u32>()?;
    ensure!(tokens.len() >= rows, "a window start of too few rows");
    tokens.truncate(rows);
    Ok(tokens)
}

/// Hands the next verify on this thread its first layer, already run over at
/// least as many tokens; unused outputs are dropped with the guard.
pub(super) struct WindowStart;

impl WindowStart {
    pub(super) fn arm(outputs: Vec<Array>) -> Self {
        WINDOW_START.set(Some(outputs));
        Self
    }
}

impl Drop for WindowStart {
    fn drop(&mut self) {
        WINDOW_START.set(None);
    }
}

/// The last group submitted without waiting. If the forward returns early,
/// dropping this waits for that group so no submitted work outlives the call.
struct SubmittedGroup(Option<Array>);

impl Drop for SubmittedGroup {
    fn drop(&mut self) {
        if let Some(group) = self.0.take() {
            let _ = group.eval();
        }
    }
}

/// B1 DFlash2 verifies up to eight positions. Two consecutive windows
/// keep each pass inside the 2–4 row M5 kernels. State advances in order
/// within a layer, and the single prefix list spans both windows.
fn verify_tiles(
    x: &Array,
    wide: bool,
    target: StreamOrDevice,
    mut run: impl FnMut(&Array, i32, i32) -> Result<Array>,
) -> Result<Array> {
    let n = x.shape().as_slice()[1];
    if !wide {
        return run(x, 0, n);
    }
    let width = x.shape().as_slice()[2];
    let mid = (n + 1) / 2;
    let slice = |a, b| x.slice(&[0, a, 0][..], &[1, b, width][..]);
    let left = run(&slice(0, mid)?, 0, mid)?;
    let right = run(&slice(mid, n)?, mid, n)?;
    Ok(mlx::ops::shape::concatenate_on(
        &[&left, &right],
        1,
        target,
    )?)
}

/// `auto` runs native paged batches on Apple GPU generation 17 (M5 family) or
/// newer, by Metal architecture name such as `applegpu_g17s`. Measured on M5
/// Max only.
fn native_batch_qualified(architecture: Option<&str>) -> bool {
    architecture
        .and_then(ironmlx_core::m5_profile::gpu_generation)
        .is_some_and(|generation| generation >= ironmlx_core::m5_profile::MIN_GPU_GENERATION)
}

#[cfg(test)]
mod native_batch_tests {
    use super::*;
    #[test]
    fn auto_requires_gpu_generation_17_or_newer() {
        for architecture in [
            "applegpu_g17",
            "applegpu_g17p",
            "applegpu_g17s",
            "applegpu_g18s",
        ] {
            assert!(native_batch_qualified(Some(architecture)), "{architecture}");
        }
        for architecture in [
            None,
            Some("applegpu_g13s"),
            Some("applegpu_g16s"),
            Some("applegpu_gx"),
            Some("Apple M5 Max"),
        ] {
            assert!(!native_batch_qualified(architecture), "{architecture:?}");
        }
    }
}
