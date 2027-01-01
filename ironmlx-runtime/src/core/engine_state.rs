//! Native model state and execution construction. HTTP routers consume these instances.

use crate::core::runtime_config::SamplingDefaults;
use crate::core::scheduler_autotune::{
    SchedulerAutotuneProfileConfig, SchedulerAutotuneRuntimeProfile,
    SchedulerAutotuneRuntimeRequest,
};
use crate::core::task_execution::RequestExecutionHandle;
use crate::core::{dflash2_actor, runtime_health as health, scheduler_actor};
use crate::Result;
use anyhow::Context;
use ironmlx_core::sampler::Sampler;
use ironmlx_lm::core::model::Model;
use ironmlx_lm::core::speculative_model::MtpSpeculativeModel;
use ironmlx_lm::core::tokenizer::Tokenizer;
use ironmlx_lm::core::vision::DenseVlMethods;
use ironmlx_lm::core::vision_input::VisionInputConfig;
use std::sync::Arc;
use tokio::sync::Mutex;
use {
    crate::core::cache::ActiveKvOffloadConfig, crate::core::cache::PagedPrefixCacheConfig,
    crate::core::cache::PrefixLruCacheConfig,
    ironmlx_lm::core::cache::turboquant_kv::TurboQuantKVBits,
};

/// Native model and execution state. The model is wrapped in a tokio Mutex —
/// concurrent requests serialize behind the lock (P4 single-stream contract).
///
/// `request_execution` selects either the mature SchedulerActor or the isolated
/// DFlash2 actor. Every ordinary HTTP request routes through SchedulerActor;
/// DFlash2 engines route every request to their actor. `GenerationStream`
/// remains available to benchmarks and diagnostics, but is not a serving path.
///
/// P5a-T5: CausalEngine is now generic over `M: Model + DenseVlMethods + Send +
/// 'static`. CLI call sites pass either `Qwen35Model` or `Qwen35MoeModel`
/// based on the checkpoint `model_type`.
///
/// `Clone` is implemented manually so the derive macro doesn't emit an
/// unwanted `M: Clone` bound — all fields clone without needing `M: Clone`
/// because `Arc<Mutex<M>>` and `Arc<...>` are `Clone` unconditionally.
pub struct CausalEngine<M: Model + DenseVlMethods + Send + 'static> {
    pub model: Arc<Mutex<M>>,
    pub tokenizer: Arc<Tokenizer>,
    pub model_id: String,
    /// Default prefill chunk size (max tokens per prefill forward). `0`
    /// disables chunking. Applied to every `GenerateRequest` constructed
    /// by the request handlers.
    pub prefill_chunk_size: usize,
    pub vision_input: VisionInputConfig,
    /// Request execution backend selected when this engine is built.
    pub request_execution: RequestExecutionHandle,
    /// True when the SchedulerActor was started with paged SSD prefix cache.
    pub paged_prefix_cache_enabled: bool,
    /// Whole-prompt checkpoints can reuse the last input token too.
    pub prefix_cache_whole_prompt: bool,
    /// Maximum concurrent in-flight requests routed to the SchedulerActor.
    pub b_max: usize,
    /// Admission-window deadline (milliseconds) — drain-window timeout.
    pub admission_deadline_ms: u64,
    /// FIFO admission queue capacity.
    pub admission_queue_max: usize,
    /// Effective cap_max = min(--max-cache-cap CLI flag, model.config.max_position_embeddings).
    /// Requests exceeding this capacity are rejected by admission.
    pub effective_cap_max: usize,
    /// Runtime scheduler profile. Base config is applied at boot; rules may
    /// select request-level chunk/cadence settings after tokenization.
    pub scheduler_runtime_profile: Arc<SchedulerAutotuneRuntimeProfile>,
    /// Model-level default sampling configuration. Request-level sampling
    /// fields still take precedence.
    pub sampling_defaults: SamplingDefaults,
    /// Output budget of a request that sets none, for the single-model
    /// servers; the engine pool applies its own per model.
    pub default_max_output_tokens: Option<usize>,
    /// Loaded model weight bytes captured once at load time so EnginePool
    /// guardrails do not need to lock the model later.
    pub model_weight_bytes: usize,
    /// Metadata-only mmap liability split by first-use component.
    pub static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    /// Engine-lifetime first-use tracker shared by Scheduler and direct
    /// execution diagnostics.
    pub cold_materialization_tracker: Arc<crate::core::process_memory::ColdMaterializationTracker>,
    /// Optional TurboQuant K/V bit-widths for full-attention KV cache reads.
    pub kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    /// True when PromptLookup is enabled for this model engine.
    pub prompt_lookup_enabled: bool,
    /// Runtime health snapshot collector. Holds shared Arc atomics
    /// wired to the SchedulerActor driver loop + BudgetState. B1-p2.5 G3.
    pub health_collector: Arc<health::SchedulerHealthCollector>,
    /// Per-loaded-engine token and prefix-cache usage. A new instance is
    /// created whenever the model is loaded, so unload/reload resets it.
    pub runtime_usage: Arc<crate::core::runtime_usage::ModelRuntimeUsageCounters>,
}

impl<M: Model + DenseVlMethods + Send + 'static> Clone for CausalEngine<M> {
    fn clone(&self) -> Self {
        CausalEngine {
            model: self.model.clone(),
            tokenizer: self.tokenizer.clone(),
            model_id: self.model_id.clone(),
            prefill_chunk_size: self.prefill_chunk_size,
            vision_input: self.vision_input.clone(),
            request_execution: self.request_execution.clone(),
            paged_prefix_cache_enabled: self.paged_prefix_cache_enabled,
            prefix_cache_whole_prompt: self.prefix_cache_whole_prompt,
            b_max: self.b_max,
            admission_deadline_ms: self.admission_deadline_ms,
            admission_queue_max: self.admission_queue_max,
            effective_cap_max: self.effective_cap_max,
            scheduler_runtime_profile: self.scheduler_runtime_profile.clone(),
            sampling_defaults: self.sampling_defaults,
            default_max_output_tokens: self.default_max_output_tokens,
            model_weight_bytes: self.model_weight_bytes,
            static_memory_estimate: self.static_memory_estimate,
            cold_materialization_tracker: self.cold_materialization_tracker.clone(),
            kv_cache_turboquant_bits: self.kv_cache_turboquant_bits,
            prompt_lookup_enabled: self.prompt_lookup_enabled,
            health_collector: self.health_collector.clone(),
            runtime_usage: self.runtime_usage.clone(),
        }
    }
}

pub fn validate_prompt_lookup_sampler(_enabled: bool, sampler: Sampler) -> Result<()> {
    anyhow::ensure!(
        sampler.temperature.is_finite(),
        "sampling temperature must be finite"
    );
    Ok(())
}

impl<M: Model + DenseVlMethods + Send + 'static> CausalEngine<M> {
    pub(crate) fn with_sampling_defaults(mut self, sampling_defaults: SamplingDefaults) -> Self {
        self.sampling_defaults = sampling_defaults;
        self
    }

    pub fn scheduler_request_config(
        &self,
        prompt_len: usize,
        max_new_tokens: usize,
    ) -> SchedulerAutotuneProfileConfig {
        let (active, queued) = self.request_execution.active_and_queued();
        self.scheduler_runtime_profile
            .select_config(SchedulerAutotuneRuntimeRequest {
                prompt_len,
                max_new_tokens,
                effective_concurrency: active.saturating_add(queued).saturating_add(1),
            })
    }

    /// `endpoint` is the API path serving the request (for example
    /// `/v1/chat/completions`), shown in the recent-request log.
    pub fn record_request_started(
        &self,
        input_tokens: u32,
        started_at: std::time::Instant,
        endpoint: &'static str,
    ) -> crate::core::runtime_usage::ModelRuntimeRequestTracker {
        let tracker = self
            .runtime_usage
            .start_request(u64::from(input_tokens), started_at, Some(endpoint))
            .with_persistence_context(
                &self.model_id,
                if self.request_execution.is_dflash2() {
                    "dflash2"
                } else {
                    "ordinary"
                },
                self.request_execution.active_and_queued().0,
            );
        if self.paged_prefix_cache_enabled && !self.request_execution.is_dflash2() {
            self.runtime_usage
                .record_prefix_cache_eligible_tokens(u64::from(
                    input_tokens.saturating_sub(u32::from(!self.prefix_cache_whole_prompt)),
                ));
        }
        tracker
    }
}

pub struct DirectRequestMemoryGuard {
    cold: Option<crate::core::process_memory::ColdMaterializationGuard>,
    vision: Option<crate::core::process_memory::MemoryReservation>,
}

impl DirectRequestMemoryGuard {
    pub fn commit(mut self) {
        drop(self.vision.take());
        if let Some(cold) = self.cold.take() {
            cold.commit();
        }
    }
}

pub fn begin_direct_request_memory<M>(
    state: &CausalEngine<M>,
    model: &M,
    request: &crate::core::generation_types::GenerateRequest,
) -> Result<DirectRequestMemoryGuard>
where
    M: Model + DenseVlMethods + Send + 'static,
{
    let governor = crate::core::process_memory::global_process_memory_governor();
    let components = crate::core::process_memory::MaterializationComponents::for_request(
        request.pixel_values.is_some(),
        false,
    );
    let cold = state
        .cold_materialization_tracker
        .begin(components, &governor)
        .map(Some)
        .map_err(|_| {
            let snapshot = governor.snapshot();
            anyhow::Error::new(
                crate::core::scheduler::SchedulerError::ColdMaterializationUnsafe {
                    requested_bytes: components.requested_bytes(state.static_memory_estimate),
                    current_bytes: snapshot.current_usage_bytes,
                    target_bytes: governor.reservation_target_bytes(),
                },
            )
        })?;
    let vision = crate::core::scheduler::reserve_vision_prefill_for_request(
        Some(&governor),
        model,
        request.pixel_values.as_deref(),
        request.image_grid_thw.as_deref(),
    )?;
    Ok(DirectRequestMemoryGuard { cold, vision })
}

#[derive(Clone)]
pub struct Gemma4DrafterEngine {
    pub base: CausalEngine<ironmlx_lm::models::Gemma4Model>,
    pub mtp_draft_tokens: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct MtpHealthDraftTokens {
    pub(crate) requested: usize,
    pub(crate) effective: usize,
}

impl Gemma4DrafterEngine {
    pub(crate) fn with_sampling_defaults(mut self, sampling_defaults: SamplingDefaults) -> Self {
        self.base = self.base.with_sampling_defaults(sampling_defaults);
        self
    }
}

pub(crate) trait SchedulerActorSpawner<M>
where
    M: Model + DenseVlMethods + Send + 'static,
{
    fn paged_prefix_cache(&self) -> Option<&PagedPrefixCacheConfig>;

    fn prompt_lookup_config(&self) -> Option<crate::core::prompt_lookup::PromptLookupConfig> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        self,
        model: Arc<Mutex<M>>,
        b_max: usize,
        admission_deadline: std::time::Duration,
        admission_queue_max: usize,
        effective_cap_max: usize,
        decode_cadence_mid_chunk_cap: usize,
        meta: ironmlx_lm::core::model::ModelMeta,
    ) -> Result<scheduler_actor::SchedulerActorHandle>;
}

pub(crate) struct PlainSchedulerActorSpawner {
    pub(crate) paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    pub(crate) prefix_lru_cache: Option<PrefixLruCacheConfig>,
    pub(crate) active_kv_offload: ActiveKvOffloadConfig,
}

impl<M> SchedulerActorSpawner<M> for PlainSchedulerActorSpawner
where
    M: Model + DenseVlMethods + Send + 'static,
{
    fn paged_prefix_cache(&self) -> Option<&PagedPrefixCacheConfig> {
        self.paged_prefix_cache.as_ref()
    }

    fn spawn(
        self,
        model: Arc<Mutex<M>>,
        b_max: usize,
        admission_deadline: std::time::Duration,
        admission_queue_max: usize,
        effective_cap_max: usize,
        decode_cadence_mid_chunk_cap: usize,
        meta: ironmlx_lm::core::model::ModelMeta,
    ) -> Result<scheduler_actor::SchedulerActorHandle> {
        if let Some(config) = self.paged_prefix_cache {
            if self.active_kv_offload.enabled {
                return Ok(
                    scheduler_actor::spawn_scheduler_actor_with_paged_prefix_cache_and_active_kv(
                        model,
                        b_max,
                        admission_deadline,
                        admission_queue_max,
                        effective_cap_max,
                        decode_cadence_mid_chunk_cap,
                        meta,
                        config,
                        self.prefix_lru_cache,
                        self.active_kv_offload,
                    )?,
                );
            }
            Ok(
                scheduler_actor::spawn_scheduler_actor_with_paged_prefix_cache(
                    model,
                    b_max,
                    admission_deadline,
                    admission_queue_max,
                    effective_cap_max,
                    decode_cadence_mid_chunk_cap,
                    meta,
                    config,
                    self.prefix_lru_cache,
                )?,
            )
        } else if self.active_kv_offload.enabled {
            Ok(
                scheduler_actor::spawn_scheduler_actor_with_active_kv_offload(
                    model,
                    b_max,
                    admission_deadline,
                    admission_queue_max,
                    effective_cap_max,
                    decode_cadence_mid_chunk_cap,
                    meta,
                    self.active_kv_offload,
                )?,
            )
        } else {
            Ok(scheduler_actor::spawn_scheduler_actor(
                model,
                b_max,
                admission_deadline,
                admission_queue_max,
                effective_cap_max,
                decode_cadence_mid_chunk_cap,
                meta,
            )?)
        }
    }
}

pub(crate) struct MtpSchedulerActorSpawner<H> {
    pub(crate) mtp: H,
    pub(crate) mtp_draft_tokens: usize,
    pub(crate) exact_qualification:
        crate::core::speculative_qualification::NeuralExactQualificationRuntimeConfig,
    pub(crate) prompt_lookup: Option<(
        crate::core::prompt_lookup::PromptLookupConfig,
        crate::core::prompt_lookup::PromptLookupQualificationRuntimeConfig,
    )>,
    pub(crate) paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    pub(crate) prefix_lru_cache: Option<PrefixLruCacheConfig>,
    pub(crate) active_kv_offload: ActiveKvOffloadConfig,
}

pub(crate) struct PromptLookupSchedulerActorSpawner {
    pub(crate) cfg: crate::core::prompt_lookup::PromptLookupConfig,
    pub(crate) qualification: crate::core::prompt_lookup::PromptLookupQualificationRuntimeConfig,
    pub(crate) paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    pub(crate) prefix_lru_cache: Option<PrefixLruCacheConfig>,
    pub(crate) active_kv_offload: ActiveKvOffloadConfig,
}

pub(crate) struct Gemma4DrafterSchedulerActorSpawner {
    pub(crate) drafter: Arc<Mutex<ironmlx_lm::models::gemma4::Gemma4AssistantModel>>,
    pub(crate) mtp_draft_tokens: usize,
    pub(crate) exact_qualification:
        crate::core::speculative_qualification::NeuralExactQualificationRuntimeConfig,
    pub(crate) prompt_lookup: Option<(
        crate::core::prompt_lookup::PromptLookupConfig,
        crate::core::prompt_lookup::PromptLookupQualificationRuntimeConfig,
    )>,
    pub(crate) paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    pub(crate) prefix_lru_cache: Option<PrefixLruCacheConfig>,
    pub(crate) active_kv_offload: ActiveKvOffloadConfig,
}

impl SchedulerActorSpawner<ironmlx_lm::models::Gemma4Model> for Gemma4DrafterSchedulerActorSpawner {
    fn paged_prefix_cache(&self) -> Option<&PagedPrefixCacheConfig> {
        self.paged_prefix_cache.as_ref()
    }

    fn prompt_lookup_config(&self) -> Option<crate::core::prompt_lookup::PromptLookupConfig> {
        self.prompt_lookup.as_ref().map(|(cfg, _)| *cfg)
    }

    fn spawn(
        self,
        model: Arc<Mutex<ironmlx_lm::models::Gemma4Model>>,
        b_max: usize,
        admission_deadline: std::time::Duration,
        admission_queue_max: usize,
        effective_cap_max: usize,
        decode_cadence_mid_chunk_cap: usize,
        meta: ironmlx_lm::core::model::ModelMeta,
    ) -> Result<scheduler_actor::SchedulerActorHandle> {
        if let Some((prompt_lookup, qualification)) = self.prompt_lookup {
            return scheduler_actor::spawn_scheduler_actor_with_gemma4_drafter_prompt_lookup(
                model,
                self.drafter,
                self.mtp_draft_tokens,
                prompt_lookup,
                qualification,
                b_max,
                admission_deadline,
                admission_queue_max,
                effective_cap_max,
                decode_cadence_mid_chunk_cap,
                meta,
                self.paged_prefix_cache,
                self.prefix_lru_cache,
                self.active_kv_offload,
            );
        }
        if self.active_kv_offload.enabled {
            Ok(
                scheduler_actor::spawn_scheduler_actor_with_gemma4_drafter_and_active_kv(
                    model,
                    self.drafter,
                    self.mtp_draft_tokens,
                    self.exact_qualification,
                    b_max,
                    admission_deadline,
                    admission_queue_max,
                    effective_cap_max,
                    decode_cadence_mid_chunk_cap,
                    meta,
                    self.paged_prefix_cache,
                    self.prefix_lru_cache,
                    self.active_kv_offload,
                )?,
            )
        } else {
            Ok(scheduler_actor::spawn_scheduler_actor_with_gemma4_drafter(
                model,
                self.drafter,
                self.mtp_draft_tokens,
                self.exact_qualification,
                b_max,
                admission_deadline,
                admission_queue_max,
                effective_cap_max,
                decode_cadence_mid_chunk_cap,
                meta,
                self.paged_prefix_cache,
                self.prefix_lru_cache,
            )?)
        }
    }
}

impl<M> SchedulerActorSpawner<M> for MtpSchedulerActorSpawner<M::MtpHead>
where
    M: Model + DenseVlMethods + MtpSpeculativeModel + Send + 'static,
    M::MtpHead: Send + 'static,
{
    fn paged_prefix_cache(&self) -> Option<&PagedPrefixCacheConfig> {
        self.paged_prefix_cache.as_ref()
    }

    fn prompt_lookup_config(&self) -> Option<crate::core::prompt_lookup::PromptLookupConfig> {
        self.prompt_lookup.as_ref().map(|(cfg, _)| *cfg)
    }

    fn spawn(
        self,
        model: Arc<Mutex<M>>,
        b_max: usize,
        admission_deadline: std::time::Duration,
        admission_queue_max: usize,
        effective_cap_max: usize,
        decode_cadence_mid_chunk_cap: usize,
        meta: ironmlx_lm::core::model::ModelMeta,
    ) -> Result<scheduler_actor::SchedulerActorHandle> {
        if let Some((prompt_lookup, qualification)) = self.prompt_lookup {
            return scheduler_actor::spawn_scheduler_actor_with_mtp_prompt_lookup(
                model,
                self.mtp,
                self.mtp_draft_tokens,
                prompt_lookup,
                qualification,
                b_max,
                admission_deadline,
                admission_queue_max,
                effective_cap_max,
                decode_cadence_mid_chunk_cap,
                meta,
                self.paged_prefix_cache,
                self.prefix_lru_cache,
                self.active_kv_offload,
            );
        }
        if self.active_kv_offload.enabled {
            Ok(
                scheduler_actor::spawn_scheduler_actor_with_mtp_and_active_kv(
                    model,
                    self.mtp,
                    self.mtp_draft_tokens,
                    self.exact_qualification,
                    b_max,
                    admission_deadline,
                    admission_queue_max,
                    effective_cap_max,
                    decode_cadence_mid_chunk_cap,
                    meta,
                    self.paged_prefix_cache,
                    self.prefix_lru_cache,
                    self.active_kv_offload,
                )?,
            )
        } else {
            Ok(scheduler_actor::spawn_scheduler_actor_with_mtp(
                model,
                self.mtp,
                self.mtp_draft_tokens,
                self.exact_qualification,
                b_max,
                admission_deadline,
                admission_queue_max,
                effective_cap_max,
                decode_cadence_mid_chunk_cap,
                meta,
                self.paged_prefix_cache,
                self.prefix_lru_cache,
            )?)
        }
    }
}

impl<M> SchedulerActorSpawner<M> for PromptLookupSchedulerActorSpawner
where
    M: Model + DenseVlMethods + Send + 'static,
{
    fn paged_prefix_cache(&self) -> Option<&PagedPrefixCacheConfig> {
        self.paged_prefix_cache.as_ref()
    }

    fn prompt_lookup_config(&self) -> Option<crate::core::prompt_lookup::PromptLookupConfig> {
        Some(self.cfg)
    }

    fn spawn(
        self,
        model: Arc<Mutex<M>>,
        b_max: usize,
        admission_deadline: std::time::Duration,
        admission_queue_max: usize,
        effective_cap_max: usize,
        decode_cadence_mid_chunk_cap: usize,
        meta: ironmlx_lm::core::model::ModelMeta,
    ) -> Result<scheduler_actor::SchedulerActorHandle> {
        scheduler_actor::spawn_scheduler_actor_with_prompt_lookup(
            model,
            self.cfg,
            self.qualification,
            b_max,
            admission_deadline,
            admission_queue_max,
            effective_cap_max,
            decode_cadence_mid_chunk_cap,
            meta,
            self.paged_prefix_cache,
            self.prefix_lru_cache,
            self.active_kv_offload,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn build_plain_app_state<M>(
    model: M,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    admission_queue_max: usize,
    max_cache_cap: usize,
    decode_cadence_mid_chunk_cap: usize,
    kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    scheduler_autotune_report: bool,
    vision_input_override: Option<VisionInputConfig>,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    active_kv_offload: ActiveKvOffloadConfig,
) -> Result<CausalEngine<M>>
where
    M: Model + DenseVlMethods + Send + 'static,
{
    let paged_prefix_cache =
        with_chat_turn_boundary(paged_prefix_cache, &tokenizer, model.m1_execution_plan());
    build_app_state(
        model,
        tokenizer,
        model_id,
        prefill_chunk_size,
        b_max,
        admission_deadline_ms,
        admission_queue_max,
        max_cache_cap,
        decode_cadence_mid_chunk_cap,
        kv_cache_turboquant_bits,
        scheduler_runtime_profile,
        scheduler_autotune_report,
        vision_input_override,
        static_memory_estimate,
        None,
        PlainSchedulerActorSpawner {
            paged_prefix_cache,
            prefix_lru_cache,
            active_kv_offload,
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_prompt_lookup_app_state<M>(
    model: M,
    cfg: crate::core::prompt_lookup::PromptLookupConfig,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    admission_queue_max: usize,
    max_cache_cap: usize,
    decode_cadence_mid_chunk_cap: usize,
    kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    scheduler_autotune_report: bool,
    vision_input_override: Option<VisionInputConfig>,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    active_kv_offload: ActiveKvOffloadConfig,
) -> Result<CausalEngine<M>>
where
    M: Model + DenseVlMethods + Send + 'static,
{
    let qualification =
        crate::core::prompt_lookup::PromptLookupQualificationRuntimeConfig::for_scheduler_profile(
            &scheduler_runtime_profile,
        )?;
    let paged_prefix_cache =
        with_chat_turn_boundary(paged_prefix_cache, &tokenizer, model.m1_execution_plan());
    build_app_state(
        model,
        tokenizer,
        model_id,
        prefill_chunk_size,
        b_max,
        admission_deadline_ms,
        admission_queue_max,
        max_cache_cap,
        decode_cadence_mid_chunk_cap,
        kv_cache_turboquant_bits,
        scheduler_runtime_profile,
        scheduler_autotune_report,
        vision_input_override,
        static_memory_estimate,
        None,
        PromptLookupSchedulerActorSpawner {
            cfg,
            qualification,
            paged_prefix_cache,
            prefix_lru_cache,
            active_kv_offload,
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_mtp_app_state<M>(
    model: M,
    mtp: M::MtpHead,
    mtp_draft_tokens: usize,
    prompt_lookup: Option<crate::core::prompt_lookup::PromptLookupConfig>,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    admission_queue_max: usize,
    max_cache_cap: usize,
    decode_cadence_mid_chunk_cap: usize,
    kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    scheduler_autotune_report: bool,
    vision_input_override: Option<VisionInputConfig>,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    active_kv_offload: ActiveKvOffloadConfig,
) -> Result<CausalEngine<M>>
where
    M: Model + DenseVlMethods + MtpSpeculativeModel + Send + 'static,
    M::MtpHead: Send + 'static,
{
    if let Some(limit) = M::MTP_ADMISSION_BATCH_LIMIT.filter(|&limit| b_max > limit) {
        tracing::warn!(
            b_max,
            mtp_batch_limit = limit,
            "MTP decodes at most {limit} requests together; with --max-sequences {b_max} \
             the others wait in the admission queue"
        );
    }
    let prompt_lookup = prompt_lookup
        .map(|cfg| -> Result<_> {
            let qualification = crate::core::prompt_lookup::PromptLookupQualificationRuntimeConfig::for_scheduler_profile_with_baseline(
                &scheduler_runtime_profile,
                crate::core::prompt_lookup::PromptLookupQualificationBaseline::QwenMtp,
            )?;
            Ok((cfg.validate()?, qualification))
        })
        .transpose()?;
    let exact_qualification =
        crate::core::speculative_qualification::NeuralExactQualificationRuntimeConfig::for_scheduler_profile(
            &scheduler_runtime_profile,
            crate::core::speculative_qualification::NeuralExactSource::QwenMtp,
        )?;
    let paged_prefix_cache =
        with_chat_turn_boundary(paged_prefix_cache, &tokenizer, model.m1_execution_plan());
    build_app_state(
        model,
        tokenizer,
        model_id,
        prefill_chunk_size,
        b_max,
        admission_deadline_ms,
        admission_queue_max,
        max_cache_cap,
        decode_cadence_mid_chunk_cap,
        kv_cache_turboquant_bits,
        scheduler_runtime_profile,
        scheduler_autotune_report,
        vision_input_override,
        static_memory_estimate,
        Some(MtpHealthDraftTokens {
            requested: mtp_draft_tokens,
            effective: mtp_draft_tokens,
        }),
        MtpSchedulerActorSpawner {
            mtp,
            mtp_draft_tokens,
            exact_qualification,
            prompt_lookup,
            paged_prefix_cache,
            prefix_lru_cache,
            active_kv_offload,
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_gemma4_drafter_app_state(
    model: ironmlx_lm::models::Gemma4Model,
    drafter: ironmlx_lm::models::gemma4::Gemma4AssistantModel,
    mtp_draft_tokens: usize,
    prompt_lookup: Option<crate::core::prompt_lookup::PromptLookupConfig>,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    admission_queue_max: usize,
    max_cache_cap: usize,
    decode_cadence_mid_chunk_cap: usize,
    kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    scheduler_autotune_report: bool,
    vision_input_override: Option<VisionInputConfig>,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    active_kv_offload: ActiveKvOffloadConfig,
) -> Result<Gemma4DrafterEngine> {
    let kv_cache_profile = kv_cache_turboquant_bits
        .map(|bits| bits.to_string())
        .unwrap_or_else(|| "unquantized".to_string());
    tracing::info!(
        requested_draft_tokens = mtp_draft_tokens,
        effective_draft_tokens = mtp_draft_tokens,
        scheduler_b_max = b_max,
        kv_cache = %kv_cache_profile,
        paged_prefix_cache_enabled = paged_prefix_cache.is_some(),
        "Gemma4 drafter cap resolved"
    );
    let prompt_lookup = prompt_lookup
        .map(|cfg| -> Result<_> {
            let qualification = crate::core::prompt_lookup::PromptLookupQualificationRuntimeConfig::for_scheduler_profile_with_baseline(
                &scheduler_runtime_profile,
                crate::core::prompt_lookup::PromptLookupQualificationBaseline::Gemma4Assistant,
            )?;
            Ok((cfg.validate()?, qualification))
        })
        .transpose()?;
    let exact_qualification =
        crate::core::speculative_qualification::NeuralExactQualificationRuntimeConfig::for_scheduler_profile(
            &scheduler_runtime_profile,
            crate::core::speculative_qualification::NeuralExactSource::Gemma4Assistant,
        )?;
    let drafter = Arc::new(Mutex::new(drafter));
    let paged_prefix_cache =
        with_chat_turn_boundary(paged_prefix_cache, &tokenizer, model.m1_execution_plan());
    let base = build_app_state(
        model,
        tokenizer,
        model_id.clone(),
        prefill_chunk_size,
        b_max,
        admission_deadline_ms,
        admission_queue_max,
        max_cache_cap,
        decode_cadence_mid_chunk_cap,
        kv_cache_turboquant_bits,
        scheduler_runtime_profile,
        scheduler_autotune_report,
        vision_input_override,
        static_memory_estimate,
        Some(MtpHealthDraftTokens {
            requested: mtp_draft_tokens,
            effective: mtp_draft_tokens,
        }),
        Gemma4DrafterSchedulerActorSpawner {
            drafter,
            mtp_draft_tokens,
            exact_qualification,
            prompt_lookup,
            paged_prefix_cache,
            prefix_lru_cache,
            active_kv_offload,
        },
    )
    .await?;

    Ok(Gemma4DrafterEngine {
        base,
        mtp_draft_tokens,
    })
}

/// The paged prefix cache, told where `tokenizer`'s chat prompts end the
/// part a follow-up turn shares.
fn with_chat_turn_boundary(
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    tokenizer: &Tokenizer,
    plan: Option<Arc<ironmlx_core::m1_profile::M1ExecutionPlan>>,
) -> Option<PagedPrefixCacheConfig> {
    paged_prefix_cache.map(|mut config| {
        namespace_m1_prefix_cache(&mut config, plan.as_deref());
        let turn_boundary = crate::core::chat_prefix::ChatTurnBoundary::probe(tokenizer);
        let continues_whole_prompt = turn_boundary.is_none()
            && crate::core::chat_prefix::ChatTurnBoundary::whole_prompt_continues(tokenizer);
        tracing::info!(
            generation_suffixes = ?turn_boundary.as_ref().map(|b| b.suffixes()),
            continues_whole_prompt,
            "paged prefix cache chat turn boundary"
        );
        config
            .with_turn_boundary(turn_boundary)
            .with_continues_whole_prompt(continues_whole_prompt)
    })
}

fn namespace_m1_prefix_cache(
    config: &mut PagedPrefixCacheConfig,
    plan: Option<&ironmlx_core::m1_profile::M1ExecutionPlan>,
) {
    if let Some(plan) = plan.filter(|plan| plan.is_active()) {
        config
            .model_id
            .push_str(&format!(";{}", plan.fingerprint()));
    }
}

/// KV quantization is one setting for every model served. A model whose
/// attention cannot read a TurboQuant cache runs on its own K/V storage.
fn supported_turboquant_bits<M: Model>(
    model: &M,
    model_id: &str,
    bits: Option<TurboQuantKVBits>,
) -> Option<TurboQuantKVBits> {
    let bits = bits?;
    if model.supports_turboquant_kv() {
        return Some(bits);
    }
    tracing::warn!(
        model = %model_id,
        kv_quant = %bits,
        "this model keeps its own KV cache storage; ignoring KV quantization for it"
    );
    None
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_app_state<M, S>(
    model: M,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    admission_queue_max: usize,
    max_cache_cap: usize,
    decode_cadence_mid_chunk_cap: usize,
    kv_cache_turboquant_bits: Option<TurboQuantKVBits>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    scheduler_autotune_report: bool,
    vision_input_override: Option<VisionInputConfig>,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    mtp_health_draft_tokens: Option<MtpHealthDraftTokens>,
    scheduler_actor_spawner: S,
) -> Result<CausalEngine<M>>
where
    M: Model + DenseVlMethods + Send + 'static,
    S: SchedulerActorSpawner<M>,
{
    // A model may run a longer chunk in passes of the configured size.
    let prefill_chunk_size = model.prefill_chunk_tokens(prefill_chunk_size);
    let mut scheduler_runtime_profile = scheduler_runtime_profile;
    for config in std::iter::once(&mut scheduler_runtime_profile.config).chain(
        scheduler_runtime_profile
            .rules
            .iter_mut()
            .map(|rule| &mut rule.config),
    ) {
        config.prefill_chunk_size = model.prefill_chunk_tokens(config.prefill_chunk_size);
    }
    let m1_plan = model.m1_execution_plan();
    let mut static_memory_estimate = static_memory_estimate;
    static_memory_estimate.text_cold_bytes = static_memory_estimate
        .text_cold_bytes
        .saturating_add(model.auxiliary_memory_bytes());
    let paging_telemetry = model.paging_telemetry();
    let checkpoint_files = model.checkpoint_files();
    let kv_cache_turboquant_bits =
        supported_turboquant_bits(&model, &model_id, kv_cache_turboquant_bits);
    let model = Arc::new(Mutex::new(model));
    let admission_deadline = std::time::Duration::from_millis(admission_deadline_ms);

    // 3f + P5a-T5: extract ModelMeta (which now carries max_position_embeddings)
    // inside a single async lock guard so serve<M>() doesn't need a concrete
    // model-specific `config()` method. `blocking_lock` would panic here because
    // `serve` runs inside a Tokio runtime (tests S5 of 3d / 3f-T4 caught this).
    let mut meta = {
        let guard = model.lock().await;
        // Paged storage holds every layer's K/V from position 0. A model
        // that keeps its K/V dense caches a sliding-window layer's window.
        if scheduler_actor_spawner.paged_prefix_cache().is_some()
            && !guard.prefix_cache_keeps_dense_kv()
        {
            guard.keep_full_kv_history();
        }
        let mut meta = guard.model_meta();
        // Quantized K/V costs what its packed form occupies, not the dense
        // figure, wherever the model can say what that is.
        if let Some(cost) =
            kv_cache_turboquant_bits.and_then(|bits| guard.turboquant_cache_cost(bits))
        {
            meta.cache_cost = Some(cost);
        }
        if let Some(config) = scheduler_actor_spawner.paged_prefix_cache() {
            if let (Some(root), Some(quota)) = (&config.root, &config.disk_quota) {
                let cap = max_cache_cap.min(meta.max_position_embeddings.max(0) as usize);
                let cost = guard.prefix_disk_cost(&meta, mtp_health_draft_tokens.is_some());
                quota.plan(
                    root,
                    cost.bytes_per_token
                        .saturating_mul(cap)
                        .saturating_add(cost.fixed_bytes_per_sequence),
                );
            }
        }
        meta
    };
    meta.weight_bytes =
        effective_model_weight_bytes(meta.weight_bytes, static_memory_estimate.total_cold_bytes());
    let model_max_context: usize = meta.max_position_embeddings.max(0) as usize;
    let effective_cap_max = max_cache_cap.min(model_max_context);
    if max_cache_cap > model_max_context {
        tracing::warn!(
            "max_cache_cap CLI flag {} exceeds model_max_context {} — capping at {}",
            max_cache_cap,
            model_max_context,
            model_max_context
        );
    }
    if scheduler_autotune_report {
        let report = crate::core::scheduler_autotune::build_scheduler_autotune_report(
            crate::core::scheduler_autotune::SchedulerAutotuneInput {
                model_name: model_id.clone(),
                meta,
                prefill_chunk_size,
                b_max,
                admission_deadline_ms,
                admission_queue_max,
                requested_max_cache_cap: max_cache_cap,
                effective_cap_max,
                decode_cadence_mid_chunk_cap,
                total_ram_bytes: crate::core::memory_budget::system_total_ram_bytes(),
            },
            crate::core::scheduler_autotune::prompt_batch_limits_for_model::<M>(b_max),
        );
        tracing::info!(
            target: "ironmlx::scheduler_autotune",
            "\n{}",
            report.render_text()
        );
    }

    let paged_prefix_cache_enabled = scheduler_actor_spawner.paged_prefix_cache().is_some();
    let prefix_cache_whole_prompt = scheduler_actor_spawner
        .paged_prefix_cache()
        .is_some_and(PagedPrefixCacheConfig::continues_whole_prompt);
    let prompt_lookup_config = scheduler_actor_spawner.prompt_lookup_config();
    let prompt_lookup_enabled = prompt_lookup_config.is_some();
    let scheduler_handle = scheduler_actor_spawner.spawn(
        model.clone(),
        b_max,
        admission_deadline,
        admission_queue_max,
        effective_cap_max,
        decode_cadence_mid_chunk_cap,
        meta,
    )?;
    let cold_materialization_tracker =
        crate::core::process_memory::ColdMaterializationTracker::new(static_memory_estimate);
    scheduler_handle
        .install_cold_materialization_tracker(Arc::clone(&cold_materialization_tracker))?;
    let vision_input = vision_input_override.unwrap_or(VisionInputConfig::TextOnly);

    let mtp_health = mtp_health_draft_tokens
        .map(|draft_tokens| {
            health::MtpHealthConfig::enabled(
                draft_tokens.requested,
                draft_tokens.effective,
                scheduler_handle.mtp_prefill_count.clone(),
                scheduler_handle.mtp_step_count.clone(),
                scheduler_handle.mtp_fallback_prefill_count.clone(),
                scheduler_handle.mtp_drafted_tokens.clone(),
                scheduler_handle.mtp_accepted_draft_tokens.clone(),
                scheduler_handle.mtp_windows.clone(),
                scheduler_handle.mtp_multi_token_windows.clone(),
                scheduler_handle.mtp_exact_sampling_windows.clone(),
                scheduler_handle.mtp_exact_acceptance_draws.clone(),
                scheduler_handle.mtp_exact_residual_corrections.clone(),
                scheduler_handle.mtp_exact_bonus_samples.clone(),
                scheduler_handle.mtp_draft_forward_us.clone(),
                scheduler_handle.mtp_verify_forward_us.clone(),
                scheduler_handle.mtp_projection_us.clone(),
                scheduler_handle.mtp_sampling_us.clone(),
                scheduler_handle.mtp_draft_host_sync_count.clone(),
                scheduler_handle.mtp_draft_host_sync_us.clone(),
                scheduler_handle.mtp_verify_accept_host_sync_count.clone(),
                scheduler_handle.mtp_verify_accept_host_sync_us.clone(),
                scheduler_handle.mtp_main_rollback_us.clone(),
                scheduler_handle.mtp_cache_commit_us.clone(),
                scheduler_handle.mtp_prefill_cache_commit_us.clone(),
                scheduler_handle.mtp_decode_cache_commit_us.clone(),
                scheduler_handle.mtp_cache_restore_us.clone(),
                scheduler_handle.neural_exact_qualification_stats.clone(),
            )
        })
        .unwrap_or_else(health::MtpHealthConfig::disabled);
    let prompt_lookup_health = prompt_lookup_config
        .map(|config| {
            health::PromptLookupHealthConfig::enabled(
                config,
                scheduler_handle.prompt_lookup_published_stats.clone(),
            )
        })
        .unwrap_or_else(health::PromptLookupHealthConfig::disabled);
    let mut health_collector = build_health_collector(
        model_id.clone(),
        model_max_context,
        b_max,
        admission_queue_max,
        &scheduler_handle,
        mtp_health,
        prompt_lookup_health,
        m1_plan,
    );
    let collector = Arc::get_mut(&mut health_collector).expect("new health collector");
    collector.paging = paging_telemetry;
    collector.checkpoint_files = checkpoint_files;
    let runtime_usage = scheduler_handle.runtime_usage.clone();

    Ok(CausalEngine {
        model,
        tokenizer: Arc::new(tokenizer),
        model_id,
        prefill_chunk_size,
        vision_input,
        request_execution: RequestExecutionHandle::Scheduler(Arc::new(scheduler_handle)),
        paged_prefix_cache_enabled,
        prefix_cache_whole_prompt,
        b_max,
        admission_deadline_ms,
        admission_queue_max,
        effective_cap_max, // 3f
        scheduler_runtime_profile: Arc::new(scheduler_runtime_profile),
        sampling_defaults: SamplingDefaults::default(),
        default_max_output_tokens: None,
        model_weight_bytes: meta.weight_bytes,
        static_memory_estimate,
        cold_materialization_tracker,
        kv_cache_turboquant_bits,
        prompt_lookup_enabled,
        health_collector,
        runtime_usage,
    })
}

pub(crate) fn effective_model_weight_bytes(
    meta_weight_bytes: usize,
    loaded_weight_bytes: usize,
) -> usize {
    loaded_weight_bytes.max(meta_weight_bytes)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_health_collector(
    model_id: String,
    model_max_context: usize,
    b_max: usize,
    admission_queue_max: usize,
    scheduler_handle: &scheduler_actor::SchedulerActorHandle,
    mtp: health::MtpHealthConfig,
    prompt_lookup: health::PromptLookupHealthConfig,
    m1_plan: Option<Arc<ironmlx_core::m1_profile::M1ExecutionPlan>>,
) -> Arc<health::SchedulerHealthCollector> {
    Arc::new(health::SchedulerHealthCollector {
        m1_plan,
        paging: None,
        checkpoint_files: None,
        start_time: std::time::Instant::now(),
        b_max,
        queue_max: admission_queue_max,
        model_name: model_id,
        max_position_embeddings: model_max_context as i32,
        b_active: scheduler_handle.b_active.clone(),
        b_queued: scheduler_handle.b_queued.clone(),
        background_paused: scheduler_handle.background_paused.clone(),
        background_preemptions: scheduler_handle.background_preemptions.clone(),
        background_resumes: scheduler_handle.background_resumes.clone(),
        admit_count: scheduler_handle.admit_count.clone(),
        batch_count: scheduler_handle.batch_count.clone(),
        admission_queue_full_count: scheduler_handle.admission_queue_full_count.clone(),
        memory_budget_exceeded_count: scheduler_handle.memory_budget_exceeded_count.clone(),
        kv_cache_active_bytes: scheduler_handle.kv_cache_active_bytes.clone(),
        kv_cache_soft_limit_bytes: scheduler_handle.kv_cache_soft_limit_bytes,
        kv_cache_logical_cap_tokens: scheduler_handle.kv_cache_logical_cap_tokens,
        kv_cache_resident_cap_tokens: scheduler_handle.kv_cache_resident_cap_tokens,
        kv_cache_budget_policy: scheduler_handle.kv_cache_budget_policy.to_string(),
        mtp,
        dflash2: health::DFlash2HealthConfig::disabled(),
        prompt_lookup,
        active_kv_offload: scheduler_handle.active_kv_offload.clone(),
        immutable_prefix_blocks: scheduler_handle.immutable_prefix_blocks.clone(),
    })
}
#[allow(clippy::too_many_arguments)]
pub async fn build_dflash2_engine<M>(
    model: M,
    draft: ironmlx_lm::models::DFlash2DraftModel,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    tensor_batch_max_width: usize,
    admission_queue_max: usize,
    max_cache_cap: usize,
    block_size: usize,
    draft_quantization_bits: Option<i32>,
    prefix_cache: Option<crate::core::cache::PrefixLruCacheConfig>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    vision_input: VisionInputConfig,
) -> Result<CausalEngine<M>>
where
    M: Model + DenseVlMethods + ironmlx_lm::models::dflash2::DFlash2Target + Send + 'static,
{
    build_dflash2_engine_with_options(
        model,
        draft,
        tokenizer,
        model_id,
        prefill_chunk_size,
        b_max,
        admission_deadline_ms,
        tensor_batch_max_width,
        admission_queue_max,
        max_cache_cap,
        block_size,
        crate::core::dflash2::DFlash2P2Options::default(),
        draft_quantization_bits,
        prefix_cache,
        None,
        scheduler_runtime_profile,
        static_memory_estimate,
        vision_input,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn build_dflash2_engine_with_options<M>(
    model: M,
    draft: ironmlx_lm::models::DFlash2DraftModel,
    tokenizer: Tokenizer,
    model_id: String,
    prefill_chunk_size: usize,
    b_max: usize,
    admission_deadline_ms: u64,
    tensor_batch_max_width: usize,
    admission_queue_max: usize,
    max_cache_cap: usize,
    block_size: usize,
    p2_options: crate::core::dflash2::DFlash2P2Options,
    draft_quantization_bits: Option<i32>,
    prefix_cache: Option<crate::core::cache::PrefixLruCacheConfig>,
    prefix_cache_disk: Option<crate::core::cache::DFlash2PrefixDiskConfig>,
    scheduler_runtime_profile: SchedulerAutotuneRuntimeProfile,
    static_memory_estimate: crate::core::process_memory::StaticMemoryEstimate,
    vision_input: VisionInputConfig,
) -> Result<CausalEngine<M>>
where
    M: Model + DenseVlMethods + ironmlx_lm::models::dflash2::DFlash2Target + Send + 'static,
{
    let is_dspark = draft.is_inkling_dspark();
    // Deferred vision weights can serve the first image even before the
    // encoder is resident. Both the processor and the target must support it.
    let supports_vision =
        vision_input.validate_image_input().is_ok() && model.dflash2_supports_images();
    let checkpoint_block_size = usize::try_from(draft.config().dflash_config.block_size)
        .context("DFlash2 checkpoint block_size")?;
    let block_size = crate::core::dflash2::resolve_dflash2_block_size(
        Some(block_size),
        checkpoint_block_size,
        block_size,
    )?
    .block_size;
    let m1_plan = model.m1_execution_plan();
    let mut static_memory_estimate = static_memory_estimate;
    static_memory_estimate.text_cold_bytes = static_memory_estimate
        .text_cold_bytes
        .saturating_add(model.auxiliary_memory_bytes());
    let paging_telemetry = model.paging_telemetry();
    let checkpoint_files = model.checkpoint_files();
    let model = Arc::new(Mutex::new(model));
    let (
        mut meta,
        dflash2_cache_cost,
        initial_draft_budget,
        target_execution_fingerprint,
        verify_profile,
        batched_execution,
        tensor_batching,
    ) = {
        let guard = model.lock().await;
        if let Some(config) = &prefix_cache_disk {
            if let Some(quota) = &config.disk_quota {
                let meta = guard.model_meta();
                let cap = max_cache_cap.min(meta.max_position_embeddings.max(0) as usize);
                let cost = guard.prefix_disk_cost(&meta, false);
                quota.plan(
                    &config.dir,
                    cost.bytes_per_token
                        .saturating_mul(cap)
                        .saturating_add(cost.fixed_bytes_per_sequence),
                );
            }
        }
        let capabilities = guard.dflash2_verify_capabilities();
        let batched_execution = capabilities.certifies_batched_execution();
        let tensor_batching = capabilities.certifies_tensor_batching();
        let initial_draft_budget = capabilities
            .max_draft_tokens(1)
            .unwrap_or(0)
            .min(block_size.saturating_sub(1));
        anyhow::ensure!(
            initial_draft_budget > 0,
            "DFlash2 verify profile {} has no certified B1 speculative width",
            capabilities.profile
        );
        (
            guard.model_meta(),
            guard.dflash2_target_cache_cost(),
            initial_draft_budget,
            guard.dflash2_execution_fingerprint(),
            capabilities.profile,
            batched_execution,
            tensor_batching,
        )
    };
    // A target that certifies only B1 verification also keeps request
    // prefill and cross-request tensor groups at B1.
    let tensor_batch_max_width = if tensor_batching {
        tensor_batch_max_width
    } else {
        1
    };
    tracing::info!(
        checkpoint_block_size,
        resolved_block_size = block_size,
        max_draft_tokens = initial_draft_budget,
        "DFlash2 runtime configuration resolved"
    );
    meta.weight_bytes =
        effective_model_weight_bytes(meta.weight_bytes, static_memory_estimate.total_cold_bytes());
    let model_max_context = meta.max_position_embeddings.max(0) as usize;
    let effective_cap_max = max_cache_cap.min(model_max_context);
    let budget_state = crate::core::memory_budget::validate_startup_budget_with_cost(
        b_max,
        effective_cap_max,
        &meta,
        dflash2_cache_cost.bytes_per_token,
        dflash2_cache_cost.fixed_bytes_per_sequence,
    )?;
    let tokenizer = Arc::new(tokenizer);
    let draft = {
        let model = Arc::clone(&model);
        let tokenizer = Arc::clone(&tokenizer);
        let pin_model_id = model_id.clone();
        let execution = crate::core::dflash2::DFlash2ExecutionOptions {
            block_size,
            p2: p2_options,
        };
        tokio::task::spawn_blocking(move || -> Result<_> {
            let guard = model.blocking_lock();
            let prompts = crate::core::dflash2::startup_warmup_requested();
            // A target that verifies draft trees samples its windows on the
            // GPU, with kernels of its own for each kind of sampler.
            let samplers = guard.dflash2_window_tree_rows() > 0;
            if prompts {
                crate::core::dflash2::run_dflash2_startup_warmup(
                    &*guard,
                    &draft,
                    &tokenizer,
                    execution,
                    prefill_chunk_size,
                )?;
            }
            if samplers {
                crate::core::dflash2::run_dflash2_sampler_warmup(
                    &*guard,
                    &draft,
                    &tokenizer,
                    execution,
                    prefill_chunk_size,
                )?;
            }
            if prompts || samplers {
                // The warmup's first forwards may have replaced weights with
                // the layouts the target builds lazily; keep those resident
                // too, once the warmup's own buffers are released.
                mlx::transforms::synchronize()?;
                crate::core::resident_weights::repin_all_allocated(&pin_model_id);
            }
            Ok(draft)
        })
        .await
        .context("DFlash2 startup warmup task")??
    };
    let cold_materialization_tracker =
        crate::core::process_memory::ColdMaterializationTracker::new(static_memory_estimate);
    let prefix_cache_enabled = prefix_cache.is_some() || prefix_cache_disk.is_some();
    let dflash2_handle = dflash2_actor::spawn_dflash2_actor(
        Arc::clone(&model),
        draft,
        Arc::clone(&tokenizer),
        dflash2_actor::DFlash2ActorConfig {
            block_size,
            p2_options,
            b_max,
            admission_deadline: std::time::Duration::from_millis(admission_deadline_ms),
            tensor_batch_max_width,
            admission_queue_max,
            effective_cap_max,
            budget_state,
            cache_cost: dflash2_cache_cost,
            prefix_cache_max_bytes: prefix_cache.map(|config| config.max_bytes),
            prefix_cache_disk: prefix_cache_disk.map(|config| (config, prefill_chunk_size)),
            initial_draft_budget,
            target_execution_fingerprint,
            verify_profile,
            batched_execution,
            tensor_batching,
        },
        Arc::clone(&cold_materialization_tracker),
    );
    let health_collector = Arc::new(health::SchedulerHealthCollector {
        m1_plan,
        paging: paging_telemetry,
        checkpoint_files,
        start_time: std::time::Instant::now(),
        b_max,
        queue_max: admission_queue_max,
        model_name: model_id.clone(),
        max_position_embeddings: meta.max_position_embeddings,
        b_active: dflash2_handle.b_active.clone(),
        b_queued: dflash2_handle.b_queued.clone(),
        background_paused: dflash2_handle.background_paused.clone(),
        background_preemptions: dflash2_handle.background_preemptions.clone(),
        background_resumes: dflash2_handle.background_resumes.clone(),
        admit_count: dflash2_handle.admit_count.clone(),
        batch_count: dflash2_handle.batch_count.clone(),
        admission_queue_full_count: dflash2_handle.admission_queue_full_count.clone(),
        memory_budget_exceeded_count: dflash2_handle.memory_budget_exceeded_count.clone(),
        kv_cache_active_bytes: dflash2_handle.kv_cache_active_bytes.clone(),
        kv_cache_soft_limit_bytes: dflash2_handle.kv_cache_soft_limit_bytes,
        kv_cache_logical_cap_tokens: dflash2_handle.kv_cache_logical_cap_tokens,
        kv_cache_resident_cap_tokens: dflash2_handle.kv_cache_resident_cap_tokens,
        kv_cache_budget_policy: dflash2_handle.kv_cache_budget_policy.to_owned(),
        mtp: if is_dspark {
            health::MtpHealthConfig::inkling_dspark(block_size - 1, &dflash2_handle)
        } else {
            health::MtpHealthConfig::disabled()
        },
        dflash2: health::DFlash2HealthConfig::enabled(
            checkpoint_block_size,
            block_size,
            initial_draft_budget,
            draft_quantization_bits,
            p2_options.tree_max_nodes,
            p2_options.position_keyed_sampling,
            dflash2_handle.admit_count.clone(),
            dflash2_handle.windows.clone(),
            dflash2_handle.drafted_tokens.clone(),
            dflash2_handle.accepted_draft_tokens.clone(),
            dflash2_handle.rollback_count.clone(),
            dflash2_handle.ordinary_windows.clone(),
            dflash2_handle.tree_windows.clone(),
            dflash2_handle.tree_drafted_nodes.clone(),
            dflash2_handle.tree_fallback_linear_windows.clone(),
            dflash2_handle.draft_budget_changes.clone(),
            dflash2_handle.current_draft_budget.clone(),
            dflash2_handle.latest_adaptive_acceptance_ewma_bits.clone(),
            dflash2_handle.verify_profile.clone(),
            dflash2_handle.prefix_fingerprint.clone(),
            dflash2_handle.tensor_batch_windows.clone(),
            dflash2_handle.tensor_batch_divergent_splits.clone(),
            dflash2_handle.tensor_batch_groups_created.clone(),
            dflash2_handle.tensor_batch_width_limit,
            dflash2_handle.tensor_batch_max_width.clone(),
            dflash2_handle.sampled_requests.clone(),
            dflash2_handle.exact_sampling_windows.clone(),
            dflash2_handle.exact_acceptance_draws.clone(),
            dflash2_handle.exact_residual_corrections.clone(),
            dflash2_handle.exact_bonus_samples.clone(),
            dflash2_handle.sampling_us.clone(),
            dflash2_handle.draft_build_us.clone(),
            dflash2_handle.draft_schedule_us.clone(),
            dflash2_handle.verify_build_us.clone(),
            dflash2_handle.projection_build_us.clone(),
            dflash2_handle.verify_schedule_us.clone(),
            dflash2_handle.host_sync_us.clone(),
            dflash2_handle.rollback_us.clone(),
            dflash2_handle.window_us.clone(),
            dflash2_handle.prefill_us.clone(),
            dflash2_handle.generation_us.clone(),
            dflash2_handle.latest_generation_tps_bits.clone(),
            dflash2_handle.latest_acceptance_rate_bits.clone(),
            dflash2_handle.peak_memory_bytes.clone(),
            dflash2_handle.prefix_cache_enabled,
            dflash2_handle.prefix_cache_max_bytes,
            dflash2_handle.prefix_cache_entries.clone(),
            dflash2_handle.prefix_cache_bytes.clone(),
            dflash2_handle.prefix_cache_hits.clone(),
            dflash2_handle.prefix_cache_misses.clone(),
            dflash2_handle.prefix_cache_saves.clone(),
            dflash2_handle.prefix_cache_evictions.clone(),
            dflash2_handle.prefix_cache_hit_tokens.clone(),
            dflash2_handle.runtime_usage.clone(),
        )
        .with_vision_support(supports_vision)
        .with_prefix_cache_disk(dflash2_handle.prefix_cache_disk.clone())
        .with_ragged_linear(dflash2_handle.ragged_linear.clone()),
        prompt_lookup: health::PromptLookupHealthConfig::disabled(),
        active_kv_offload: crate::core::cache::ActiveKvOffloadSharedStats::new(
            &ActiveKvOffloadConfig::disabled(),
        ),
        immutable_prefix_blocks: scheduler_actor::ImmutablePrefixBlockSharedStats::new(false),
    });
    let runtime_usage = Arc::clone(&dflash2_handle.runtime_usage);
    let state = CausalEngine {
        model,
        tokenizer,
        model_id,
        prefill_chunk_size,
        vision_input,
        request_execution: RequestExecutionHandle::DFlash2(Arc::new(dflash2_handle)),
        paged_prefix_cache_enabled: prefix_cache_enabled,
        prefix_cache_whole_prompt: true,
        b_max,
        admission_deadline_ms: 0,
        admission_queue_max,
        effective_cap_max,
        scheduler_runtime_profile: Arc::new(scheduler_runtime_profile),
        sampling_defaults: SamplingDefaults::default(),
        default_max_output_tokens: None,
        model_weight_bytes: meta.weight_bytes,
        static_memory_estimate,
        cold_materialization_tracker,
        kv_cache_turboquant_bits: None,
        prompt_lookup_enabled: false,
        health_collector,
        runtime_usage,
    };
    Ok(state)
}

#[cfg(test)]
mod weight_tests {
    use super::effective_model_weight_bytes;
    #[test]
    fn effective_model_weight_bytes_uses_loaded_tensor_bytes_when_larger() {
        assert_eq!(effective_model_weight_bytes(1_024, 4_096), 4_096);
    }

    #[test]
    fn effective_model_weight_bytes_keeps_meta_estimate_when_larger() {
        assert_eq!(effective_model_weight_bytes(4_096, 1_024), 4_096);
    }
}

#[cfg(test)]
mod health_tests {
    use super::*;
    use crate::core::scheduler_actor::test_support::test_scheduler_handle;
    use std::sync::atomic::Ordering;

    #[test]
    fn m1_cache_namespace_and_health_are_per_engine() {
        use ironmlx_core::m1_profile::{M1Device, M1ExecutionPlan};
        let pro = Arc::new(M1ExecutionPlan::resolve(true, Some(M1Device::Pro)));
        let max = M1ExecutionPlan::resolve(true, Some(M1Device::Max));
        let base =
            PagedPrefixCacheConfig::new("/tmp/unused-m1-cache", "same-model", 64, 16).unwrap();
        let mut unchanged = base.clone();
        namespace_m1_prefix_cache(&mut unchanged, None);
        assert_eq!(unchanged.model_id, base.model_id);
        let mut unsupported = base.clone();
        namespace_m1_prefix_cache(
            &mut unsupported,
            Some(&M1ExecutionPlan::resolve(true, None)),
        );
        assert_eq!(unsupported.model_id, base.model_id);
        let mut a = base.clone();
        let mut b = base;
        namespace_m1_prefix_cache(&mut a, Some(&pro));
        namespace_m1_prefix_cache(&mut b, Some(&max));
        assert_ne!(a.model_id, b.model_id);
        assert_ne!(a.model_id, unchanged.model_id);
        let handle = test_scheduler_handle();
        let collector = build_health_collector(
            "model-a".into(),
            4096,
            1,
            8,
            &handle,
            health::MtpHealthConfig::disabled(),
            health::PromptLookupHealthConfig::disabled(),
            Some(pro.clone()),
        );
        pro.record_narrow();
        let snapshot = collector.snapshot();
        assert_eq!(snapshot.m1_profiles[0].model, "model-a");
        assert_eq!(snapshot.m1_profiles[0].plan.narrow_projection_calls, 1);
        assert_eq!(snapshot.m1_profiles[0].plan.ane, "not_implemented");
    }

    #[test]
    fn health_collector_mtp_disabled_without_server_mtp_config() {
        let handle = test_scheduler_handle();
        let collector = build_health_collector(
            "test-model".to_string(),
            4096,
            1,
            8,
            &handle,
            health::MtpHealthConfig::disabled(),
            health::PromptLookupHealthConfig::disabled(),
            None,
        );
        let snapshot = collector.snapshot();

        assert!(!snapshot.mtp.enabled);
        assert_eq!(snapshot.mtp.draft_tokens, None);
        assert_eq!(snapshot.mtp.prefill_count, 0);
        assert_eq!(snapshot.mtp.step_count, 0);
        assert_eq!(snapshot.mtp.fallback_prefill_count, 0);
        assert_eq!(snapshot.mtp.drafted_tokens, 0);
        assert_eq!(snapshot.mtp.accepted_draft_tokens, 0);
    }

    #[test]
    fn health_collector_mtp_enabled_uses_scheduler_actor_counters() {
        let handle = test_scheduler_handle();
        handle.mtp_prefill_count.store(3, Ordering::Relaxed);
        handle.mtp_step_count.store(5, Ordering::Relaxed);
        handle
            .mtp_fallback_prefill_count
            .store(7, Ordering::Relaxed);
        handle.mtp_drafted_tokens.store(11, Ordering::Relaxed);
        handle
            .mtp_accepted_draft_tokens
            .store(13, Ordering::Relaxed);
        handle.mtp_windows.store(17, Ordering::Relaxed);
        handle.mtp_multi_token_windows.store(13, Ordering::Relaxed);
        handle.mtp_draft_forward_us.store(19, Ordering::Relaxed);
        handle.mtp_verify_forward_us.store(23, Ordering::Relaxed);
        handle.mtp_projection_us.store(29, Ordering::Relaxed);
        handle.mtp_sampling_us.store(31, Ordering::Relaxed);
        handle.mtp_main_rollback_us.store(37, Ordering::Relaxed);
        handle.mtp_cache_commit_us.store(41, Ordering::Relaxed);
        handle
            .mtp_prefill_cache_commit_us
            .store(17, Ordering::Relaxed);
        handle
            .mtp_decode_cache_commit_us
            .store(24, Ordering::Relaxed);
        handle.mtp_cache_restore_us.store(43, Ordering::Relaxed);
        let collector = build_health_collector(
            "test-model".to_string(),
            4096,
            1,
            8,
            &handle,
            health::MtpHealthConfig::enabled(
                2,
                2,
                handle.mtp_prefill_count.clone(),
                handle.mtp_step_count.clone(),
                handle.mtp_fallback_prefill_count.clone(),
                handle.mtp_drafted_tokens.clone(),
                handle.mtp_accepted_draft_tokens.clone(),
                handle.mtp_windows.clone(),
                handle.mtp_multi_token_windows.clone(),
                handle.mtp_exact_sampling_windows.clone(),
                handle.mtp_exact_acceptance_draws.clone(),
                handle.mtp_exact_residual_corrections.clone(),
                handle.mtp_exact_bonus_samples.clone(),
                handle.mtp_draft_forward_us.clone(),
                handle.mtp_verify_forward_us.clone(),
                handle.mtp_projection_us.clone(),
                handle.mtp_sampling_us.clone(),
                handle.mtp_draft_host_sync_count.clone(),
                handle.mtp_draft_host_sync_us.clone(),
                handle.mtp_verify_accept_host_sync_count.clone(),
                handle.mtp_verify_accept_host_sync_us.clone(),
                handle.mtp_main_rollback_us.clone(),
                handle.mtp_cache_commit_us.clone(),
                handle.mtp_prefill_cache_commit_us.clone(),
                handle.mtp_decode_cache_commit_us.clone(),
                handle.mtp_cache_restore_us.clone(),
                handle.neural_exact_qualification_stats.clone(),
            ),
            health::PromptLookupHealthConfig::disabled(),
            None,
        );
        let snapshot = collector.snapshot();

        assert!(snapshot.mtp.enabled);
        assert_eq!(snapshot.mtp.requested_draft_tokens, Some(2));
        assert_eq!(snapshot.mtp.draft_tokens, Some(2));
        assert_eq!(snapshot.mtp.prefill_count, 3);
        assert_eq!(snapshot.mtp.step_count, 5);
        assert_eq!(snapshot.mtp.fallback_prefill_count, 7);
        assert_eq!(snapshot.mtp.drafted_tokens, 11);
        assert_eq!(snapshot.mtp.accepted_draft_tokens, 13);
        assert_eq!(snapshot.mtp.windows, 17);
        assert_eq!(snapshot.mtp.multi_token_windows, 13);
        assert_eq!(snapshot.mtp.draft_forward_us, 19);
        assert_eq!(snapshot.mtp.verify_forward_us, 23);
        assert_eq!(snapshot.mtp.projection_us, 29);
        assert_eq!(snapshot.mtp.sampling_us, 31);
        assert_eq!(snapshot.mtp.main_rollback_us, 37);
        assert_eq!(snapshot.mtp.cache_commit_us, 41);
        assert_eq!(snapshot.mtp.prefill_cache_commit_us, 17);
        assert_eq!(snapshot.mtp.decode_cache_commit_us, 24);
        assert_eq!(snapshot.mtp.cache_restore_us, 43);
    }
}
