//! Native model pool: registry, load/unload, leases, memory admission and idle eviction.
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    Arc,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context};
use serde::Serialize;
use tokio::sync::{oneshot, watch, Mutex, Notify};

use crate::core::cache::{PagedPrefixCacheConfig, PrefixLruCacheConfig};
use crate::core::load_error::{classify_load_error, LoadFailed, RequestLoadFailed};
use crate::core::load_registry::{
    LoadActivity, LoadBegin, LoadCancelled, LoadHandle, LoadInProgress, LoadKind, LoadRegistry,
    LoadStage, LoadState, LoadTracker, LoadTriggerKind, LoadVariant, LoadWarning, WeightComponent,
};
use crate::core::process_memory::{
    global_process_memory_governor, MemoryReservation, PressureLevel, StaticMemoryEstimate,
};
use crate::core::prompt_lookup::PromptLookupConfig;
use crate::core::speculative::{MtpDraftTokensArg, MtpSpeculativeConfig};
use crate::Result;
use ironmlx_core::sampler::Sampler;
use ironmlx_image::models::QwenImage21Pipeline;
use ironmlx_lm::core::model::Model;
use ironmlx_lm::core::speculative_model::MtpSpeculativeModel;
use ironmlx_lm::models::muse_glimmer::MuseGlimmerModel;
use ironmlx_lm::models::qwen4_exp::text_model::FlashTextModel;
use ironmlx_lm::models::qwen4_moe::text_model::Qwen4TextModel;
use {ironmlx_lm::core::loader::Loader, ironmlx_lm::core::tokenizer::Tokenizer};
use {
    ironmlx_lm::models::DiffusionGemmaConfig, ironmlx_lm::models::DiffusionGemmaGenerationConfig,
    ironmlx_lm::models::DiffusionGemmaModel, ironmlx_lm::models::Gemma4Model,
    ironmlx_lm::models::Glm4MoeLiteModel, ironmlx_lm::models::LlamaModel,
    ironmlx_lm::models::MiniCpmV46Model, ironmlx_lm::models::ModelArchitecture,
    ironmlx_lm::models::Qwen35Model, ironmlx_lm::models::Qwen35MoeModel,
    ironmlx_lm::models::Qwen36MoeModel,
};

use crate::core::engine_state::{
    CausalEngine as AppState, Gemma4DrafterEngine as Gemma4DrafterAppState,
};
use crate::core::runtime_health as health;
use crate::core::runtime_metrics::{
    CausalMetricsSource, MemorySampling, ModelMetricsReading, ModelMetricsSource, ModelMode,
    RuntimeMetricsHub,
};
use ironmlx_lm::core::vision_input::VisionInputConfig;

pub use crate::core::runtime_config::*;

/// Bytes of the weight files under `model_paths`, each file counted once.
pub fn estimated_weight_bytes_for_roots<'a>(
    model_paths: impl IntoIterator<Item = &'a std::path::Path>,
) -> Result<usize> {
    let roots: Vec<PathBuf> = model_paths.into_iter().map(PathBuf::from).collect();
    let mut pending = roots.clone();
    let mut observed_files = HashSet::new();
    let mut bytes = 0usize;
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory)
            .with_context(|| format!("reading model directory {}", directory.display()))?
        {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                pending.push(entry.path());
                continue;
            }
            // Hugging Face snapshots expose weight shards as symlinks into
            // the blob store. `DirEntry::file_type` describes the symlink,
            // while `metadata` follows it to the authoritative file size.
            let metadata = std::fs::metadata(entry.path())?;
            if !metadata.is_file() {
                continue;
            }
            let path = entry.path();
            let is_weight = matches!(
                path.extension().and_then(|extension| extension.to_str()),
                Some("safetensors" | "gguf" | "bin")
            );
            if is_weight {
                let authoritative_path = std::fs::canonicalize(&path)
                    .with_context(|| format!("resolving model weight {}", path.display()))?;
                if observed_files.insert(authoritative_path) {
                    bytes = bytes.saturating_add(metadata.len() as usize);
                }
            }
        }
    }
    if bytes == 0 {
        let roots = roots
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        bail!("cannot estimate model load memory: no weight files found under {roots}");
    }
    Ok(bytes)
}

#[cfg(test)]
fn estimated_model_weight_bytes(model_path: &std::path::Path) -> Result<usize> {
    estimated_weight_bytes_for_roots([model_path])
}

fn estimated_engine_weight_bytes(model: &EngineModelConfig) -> Result<usize> {
    let weights = estimated_weight_bytes_for_roots(
        std::iter::once(model.path.as_path())
            .chain(
                model
                    .mtp
                    .iter()
                    .map(|settings| settings.model_dir.as_path()),
            )
            .chain(
                model
                    .audio
                    .iter()
                    .filter(|audio| !audio.derived_resources.as_os_str().is_empty())
                    .map(|audio| audio.derived_resources.as_path()),
            ),
    )?;
    let weights = weights
        .checked_mul(model.decision.unwrap_or_default().dtype.weight_multiplier())
        .ok_or_else(|| anyhow::anyhow!("model load size overflow"))?;
    // Audio additionally retains verified FSTs, dictionary bytes and their Rust
    // indexes. Count auxiliary weights and reserve conservative frontend growth
    // before loading, while actual resident use is sampled by the same governor.
    weights
        .checked_add(if model.audio.is_some() {
            1024 * 1024 * 1024
        } else {
            0
        })
        .ok_or_else(|| anyhow::anyhow!("model load size overflow"))
}

/// Refuse the model that `serve` starts with when its weights, with those of
/// its draft model, pass one of the launch's limits. Same estimate as a pool
/// load, taken before any weight is read. Flash-graph models plan their load
/// under the limits instead.
pub fn check_startup_memory_limits<'a>(
    limits: &EnginePoolMemoryLimits,
    model_id: &str,
    model_dir: &'a std::path::Path,
    draft_dir: Option<&'a std::path::Path>,
) -> Result<()> {
    if *limits == EnginePoolMemoryLimits::default() {
        return Ok(());
    }
    let bytes = estimated_weight_bytes_for_roots(std::iter::once(model_dir).chain(draft_dir))?;
    check_startup_weight_bytes(limits, model_id, bytes)
}

/// The same for weights of a known size.
pub fn check_startup_weight_bytes(
    limits: &EnginePoolMemoryLimits,
    model_id: &str,
    needed_bytes: usize,
) -> Result<()> {
    let demand = MemoryDemand {
        needed_bytes,
        in_use_bytes: 0,
        adaptive: false,
    };
    limits
        .check_model_memory_limit(model_id, demand)
        .and_then(|()| limits.check_total_memory_limit(model_id, demand))
        .map_err(|error| {
            match error
                .downcast_ref::<super::runtime_config::MemoryLimitExceeded>()
                .map(super::runtime_config::MemoryLimitExceeded::startup_message)
            {
                Some(message) => error.context(message),
                None => error,
            }
        })
}

#[derive(Clone)]
pub struct EnginePoolState {
    inner: Arc<EnginePoolInner>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineLoadedModelInfo {
    pub paging: Option<ironmlx_lm::core::paging_stats::PagingSnapshot>,
    pub ane: health::AneModelHealth,
    pub decision: Option<ironmlx_decision::DecisionSettings>,
    pub decision_metrics: Option<crate::core::decision_execution::DecisionMetricsSnapshot>,
    pub embedding_metrics: Option<crate::core::embedding_execution::EmbeddingMetricsSnapshot>,
    pub id: String,
    pub path: String,
    pub architecture: String,
    pub capabilities: EngineModelCapabilities,
    pub runtime_state: EngineRuntimeState,
    pub scheduler: Option<&'static str>,
    pub active_requests: usize,
    pub queued_requests: usize,
    pub queue_capacity: usize,
    pub usage: crate::core::runtime_usage::ModelRuntimeUsageSnapshot,
    pub active_kv_offload: Option<crate::core::cache::ActiveKvOffloadHealth>,
    pub is_default: bool,
    pub pinned: bool,
    pub max_position_embeddings: i32,
    /// Requested draft settings survive a temporary memory fallback. The
    /// next load (including an idle reload) must try the requested variant.
    pub mtp_model_dir: Option<String>,
    pub mtp_disabled_for_memory: bool,
    pub mtp_draft_tokens: Option<usize>,
    pub prompt_lookup: Option<PromptLookupConfig>,
    /// Native reasoning contract of the loaded chat template; `None` when the
    /// model exposes no supported native reasoning channel.
    pub native_output_dialect: Option<ironmlx_lm::core::native_output::NativeOutputDialect>,
    /// Scheduler configuration in effect; `None` without a causal scheduler.
    pub scheduler_profile: Option<crate::core::scheduler_resolution::SchedulerProfileKind>,
    /// How the loaded model holds its n-gram table, for a model that has one.
    pub ngram_table: Option<ironmlx_lm::core::residency::NgramTableReport>,
    /// The K/V precision this load uses, for a model that offers a choice.
    pub kv_precision: Option<ironmlx_lm::core::residency::KvPrecisionReport>,
    /// Set when the engine serves fewer concurrent sequences than configured
    /// so its experts stay in memory.
    pub sequence_limit: Option<ironmlx_lm::core::residency::SequenceLimitReport>,
}

/// The generation model a process serves outside its engine pool. The pool
/// then loads only models that work beside it, and counts it in its limits.
#[derive(Clone, Debug)]
pub struct PrimaryModel {
    pub id: String,
    pub weight_bytes: usize,
}

impl PrimaryModel {
    /// Another generation model would compete with the primary one for the
    /// requests, memory and GPU time it was started for.
    fn admits(&self, model: &EngineModelConfig) -> Result<()> {
        let admitted = matches!(
            model.capabilities.runtime_kind,
            "tts"
                | "asr"
                | "alignment"
                | "diarization"
                | "audio_separation"
                | "embedding"
                | "decision"
        ) && model.id != self.id;
        if admitted {
            return Ok(());
        }
        Err(crate::core::model_management::ModelCapabilityError {
            code: crate::core::model_management::PRIMARY_MODEL_UNLOAD_REQUIRED_CODE,
            message: format!(
                "`{}` is the only generation model this server runs. Unload it before loading `{}`.",
                self.id, model.id
            )
            .into(),
        }
        .into())
    }
}

struct EnginePoolInner {
    primary: Option<PrimaryModel>,
    asr_settings: Mutex<HashMap<String, super::asr_execution::AsrSettings>>,
    registry: Mutex<EngineRegistry>,
    slots: Mutex<HashMap<String, Arc<EngineSlot>>>,
    runtime: EngineRuntimeOptions,
    capacity_policy: EnginePoolCapacityPolicy,
    load_gate: Mutex<()>,
    load_registry: Arc<LoadRegistry>,
    /// Snapshot source of the App's runtime glance surfaces; every slot
    /// state change is published to it.
    metrics: Arc<RuntimeMetricsHub>,
    #[cfg(any(test, feature = "test-support"))]
    test_load_hook: std::sync::Mutex<Option<Arc<TestLoadHook>>>,
}

impl EnginePoolInner {
    fn new(
        registry: EngineRegistry,
        slots: HashMap<String, Arc<EngineSlot>>,
        runtime: EngineRuntimeOptions,
        capacity_policy: EnginePoolCapacityPolicy,
        metrics: Arc<RuntimeMetricsHub>,
    ) -> Self {
        Self::with_primary(
            None,
            LoadRegistry::new(),
            registry,
            slots,
            runtime,
            capacity_policy,
            metrics,
        )
    }

    fn with_primary(
        primary: Option<PrimaryModel>,
        load_registry: Arc<LoadRegistry>,
        registry: EngineRegistry,
        slots: HashMap<String, Arc<EngineSlot>>,
        runtime: EngineRuntimeOptions,
        capacity_policy: EnginePoolCapacityPolicy,
        metrics: Arc<RuntimeMetricsHub>,
    ) -> Self {
        if primary.is_none() {
            metrics.set_default_model(registry.default_model());
        }
        metrics.set_model_ttl(runtime.model_ttl);
        metrics.start_activity_clock();
        Self {
            primary,
            asr_settings: Mutex::new(HashMap::new()),
            registry: Mutex::new(registry),
            slots: Mutex::new(slots),
            runtime,
            capacity_policy,
            load_gate: Mutex::new(()),
            load_registry,
            metrics,
            #[cfg(any(test, feature = "test-support"))]
            test_load_hook: std::sync::Mutex::new(None),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    fn test_load_hook(&self) -> Option<Arc<TestLoadHook>> {
        self.test_load_hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

struct EngineSlot {
    ane_model: ironmlx_core::ane::Model,
    /// Cached at registration; loaded engines supply their actual admission cap.
    configured_context_window: Option<usize>,
    model: EngineModelConfig,
    runtime: EngineRuntimeOptions,
    active_requests: Arc<AtomicUsize>,
    /// When a request last gave back its lease; the idle time counts from
    /// here once it is later than the state's `last_used_unix_ms`.
    last_released_unix_ms: AtomicU64,
    pinned: AtomicBool,
    state: Mutex<EngineSlotState>,
    notify: Notify,
    /// The load this slot is running, from registration until the slot state
    /// records its result. Changed only while `state` is locked.
    pending_load: std::sync::Mutex<Option<PendingSlotLoad>>,
    metrics: Arc<RuntimeMetricsHub>,
    /// Whether this slot is the one the pool serves its model from. A slot a
    /// reload replaced (or a failed reload discarded) can still change state
    /// through tasks holding it, but must not overwrite the current slot's
    /// entry in the metrics hub.
    metrics_attached: AtomicBool,
    /// What the current load decided for the model's n-gram table.
    ngram_table: std::sync::Mutex<Option<ironmlx_lm::core::residency::NgramTableReport>>,
    /// What the current load decided for the model's K/V precision.
    kv_precision: std::sync::Mutex<Option<ironmlx_lm::core::residency::KvPrecisionReport>>,
    /// Set when the loaded engine serves fewer sequences than configured.
    sequence_limit: std::sync::Mutex<Option<ironmlx_lm::core::residency::SequenceLimitReport>>,
    /// What the loaded engine was admitted with, when a Flash plan set it.
    planned_memory: std::sync::Mutex<Option<PlannedMemory>>,
    /// The engine was released because its checkpoint files changed, and no
    /// load has succeeded since.
    files_changed: AtomicBool,
}

/// The memory a loaded Flash engine may grow to, as its plan was admitted.
/// Later loads count it as that admission did, not by what it holds so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlannedMemory {
    /// Weights with their caches: what the model limit counts.
    weight_bytes: usize,
    /// Weights, request state and temporary work: what the total limit counts.
    peak_bytes: usize,
}

impl PlannedMemory {
    fn of(plan: &super::flash_load::FlashPlan) -> Self {
        Self {
            weight_bytes: plan.weight_bytes() as usize,
            peak_bytes: plan.peak_bytes() as usize,
        }
    }
}

/// How the caller of a load is identified in the load registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineLoadOptions {
    /// Client-chosen registry id; generated when absent.
    pub load_id: Option<String>,
    pub trigger: LoadTriggerKind,
    /// Reported with the load's result when it succeeds.
    pub warning: Option<LoadWarning>,
}

impl EngineLoadOptions {
    pub fn new(trigger: LoadTriggerKind) -> Self {
        Self {
            load_id: None,
            trigger,
            warning: None,
        }
    }
}

/// A request waited for a load of a slot that the model no longer uses (a
/// reload replaced it, or restored the slot it replaced); resolve the model's
/// slot again.
#[derive(Debug, thiserror::Error)]
#[error("engine slot was replaced while waiting for its load")]
pub struct EngineSlotReplaced {
    /// The awaited load was cancelled: the request may still be served by an
    /// engine that is already loaded, but must not start a load itself.
    pub load_cancelled: bool,
}

/// Stable identity of what a model configuration loads. `pinned` and
/// `default` only affect pool policy, so two requests that differ only there
/// load the same engine.
pub fn engine_model_config_fingerprint(model: &EngineModelConfig) -> String {
    let mut normalized = model.clone();
    normalized.pinned = false;
    normalized.default = false;
    // FNV-1a over the Debug form: every field type is plain data without
    // hash-ordered collections, so equal configurations print identically.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in format!("{normalized:?}").bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn load_variant(model: &EngineModelConfig) -> LoadVariant {
    if model.mtp.is_some() {
        LoadVariant::Mtp
    } else {
        LoadVariant::Plain
    }
}

// Sampling defaults are read when a request is prepared. They do not
// change the weights, the scheduler, or the prefix cache contract.
fn only_sampling_changed(old: &EngineModelConfig, new: &EngineModelConfig) -> bool {
    if old.sampling_defaults == new.sampling_defaults {
        return false;
    }
    let mut updated = old.clone();
    updated.sampling_defaults = new.sampling_defaults;
    engine_model_config_fingerprint(&updated) == engine_model_config_fingerprint(new)
}

enum Replacement<'a> {
    Load,
    Reuse(EngineLease),
    // Keep the previous snapshot protected from deletion through rollback.
    Rebuild {
        previous: &'a Arc<EngineSlot>,
        _snapshot: Option<Arc<ModelSnapshotUseLease>>,
    },
}

/// A slot load other callers can join. The outcome is published once the
/// slot state holds the result.
#[derive(Clone)]
struct PendingSlotLoad {
    /// Registry id of the load; it finishes there only after a reload has
    /// settled which slot the model keeps.
    load_id: String,
    outcome: watch::Receiver<Option<SlotLoadOutcome>>,
}

#[derive(Debug, Clone)]
enum SlotLoadOutcome {
    Loaded,
    Cancelled,
    /// Classified like the starter's error, so joiners answer the same way.
    Failed(LoadFailed),
}

impl SlotLoadOutcome {
    fn failed(error: &anyhow::Error) -> Self {
        Self::Failed(LoadFailed::from_error(error))
    }

    fn aborted() -> Self {
        Self::Failed(LoadFailed {
            code: None,
            message: MODEL_LOAD_ABORTED.to_string(),
        })
    }
}

const MODEL_LOAD_ABORTED: &str = "model load ended without a result";

impl PendingSlotLoad {
    async fn wait(mut self) -> Result<()> {
        let outcome = match self.outcome.wait_for(Option::is_some).await {
            Ok(outcome) => outcome.clone(),
            Err(_) => None,
        };
        match outcome {
            Some(SlotLoadOutcome::Loaded) => Ok(()),
            Some(SlotLoadOutcome::Cancelled) => Err(LoadCancelled.into()),
            Some(SlotLoadOutcome::Failed(failed)) => Err(failed.into()),
            None => Err(anyhow::anyhow!(MODEL_LOAD_ABORTED)),
        }
    }
}

fn is_load_cancelled(error: &anyhow::Error) -> bool {
    error.downcast_ref::<LoadCancelled>().is_some()
}

/// Wait, usually half a second at most, for the footprint to follow what MLX
/// has released. An unload or a load that ended early gives its buffers back at
/// once, but the system takes another 100-200 ms to take the pages; a plan
/// made in between counts them as occupied and settles for less.
fn settle_released_memory() {
    /// What the process holds outside MLX's buffers stays well below this.
    const OUTSIDE_MLX: usize = 4 << 30;
    global_process_memory_governor().refresh_after_unload(&mut |snapshot| {
        let mlx = mlx::memory::snapshot();
        let held = mlx.active_bytes.saturating_add(mlx.cache_bytes);
        snapshot.current_usage_bytes <= held.saturating_add(OUTSIDE_MLX)
    });
}

/// Records the end of one slot load exactly once: the slot state, clearing
/// the pending load and waking joiners change together under the state lock.
/// Dropped without settling (a panic), it returns the slot to `Unloaded`.
struct SlotLoadSettler {
    slot: Arc<EngineSlot>,
    outcome: Option<watch::Sender<Option<SlotLoadOutcome>>>,
}

impl SlotLoadSettler {
    async fn settle(&mut self, state: EngineSlotState, outcome: SlotLoadOutcome) {
        let slot = self.slot.clone();
        let mut guard = slot.state.lock().await;
        *guard = state;
        slot.publish_metrics_state(&guard);
        self.publish(outcome);
    }

    /// Cancelled loads leave the slot unloaded, not failed, so the next
    /// request or load starts afresh.
    async fn settle_cancelled(&mut self) {
        let slot = self.slot.clone();
        let mut guard = slot.state.lock().await;
        let load_attempts = guard.load_attempts();
        *guard = EngineSlotState::Unloaded {
            reason: EngineUnloadReason::Manual,
            last_error: None,
            changed_unix_ms: unix_time_ms(),
            load_attempts,
        };
        slot.publish_metrics_state(&guard);
        self.publish(SlotLoadOutcome::Cancelled);
    }

    async fn settle_failed(&mut self, load_attempts: u64, error: &anyhow::Error) {
        let failure = LoadFailed::from_error(error);
        self.settle(
            EngineSlotState::Failed {
                last_error: format!("{error:#}"),
                failure: failure.clone(),
                failed_unix_ms: unix_time_ms(),
                load_attempts,
            },
            SlotLoadOutcome::Failed(failure),
        )
        .await;
    }

    /// Call with the slot state locked.
    fn publish(&mut self, outcome: SlotLoadOutcome) {
        self.slot.pending_load().take();
        self.slot.notify.notify_waiters();
        if let Some(sender) = self.outcome.take() {
            sender.send_replace(Some(outcome));
        }
    }
}

impl Drop for SlotLoadSettler {
    fn drop(&mut self) {
        let Some(sender) = self.outcome.take() else {
            return;
        };
        fn abort(slot: &EngineSlot, state: &mut EngineSlotState) {
            if matches!(
                state,
                EngineSlotState::Unloaded { .. } | EngineSlotState::Loading { .. }
            ) {
                let load_attempts = state.load_attempts();
                *state = EngineSlotState::Unloaded {
                    reason: EngineUnloadReason::Manual,
                    last_error: Some(MODEL_LOAD_ABORTED.to_string()),
                    changed_unix_ms: unix_time_ms(),
                    load_attempts,
                };
                slot.publish_metrics_state(state);
            }
            slot.pending_load().take();
            slot.notify.notify_waiters();
        }
        tracing::error!(model = %self.slot.model.id, "model load ended without settling its slot");
        let outcome = Some(SlotLoadOutcome::aborted());
        match self.slot.state.try_lock() {
            Ok(mut state) => {
                abort(&self.slot, &mut state);
                sender.send_replace(outcome);
            }
            Err(_) => {
                let slot = self.slot.clone();
                let settle = async move {
                    let mut state = slot.state.lock().await;
                    abort(&slot, &mut state);
                    sender.send_replace(outcome);
                };
                match tokio::runtime::Handle::try_current() {
                    Ok(runtime) => {
                        runtime.spawn(settle);
                    }
                    Err(_) => tracing::error!("no runtime to settle an aborted model load"),
                }
            }
        }
    }
}

/// Run a synchronous loader or model-construction section without stalling
/// the other tasks of a multi-threaded runtime. The section stays on the
/// current thread, which MLX weight evaluation requires.
fn run_load_section<T>(section: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(runtime) if runtime.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(section)
        }
        _ => section(),
    }
}

enum EngineSlotState {
    Unloaded {
        reason: EngineUnloadReason,
        last_error: Option<String>,
        changed_unix_ms: u64,
        load_attempts: u64,
    },
    Loading {
        started_unix_ms: u64,
        load_attempts: u64,
    },
    Loaded {
        mtp_disabled_for_memory: bool,
        engine: Arc<EngineVariant>,
        /// Created once per load: re-publishing the same source tells the
        /// metrics hub the engine (and its prefix-cache totals) is unchanged.
        metrics_source: Arc<dyn ModelMetricsSource>,
        snapshot_use_lease: Option<Arc<ModelSnapshotUseLease>>,
        loaded_unix_ms: u64,
        last_used_unix_ms: u64,
        load_attempts: u64,
        request_count: u64,
    },
    Draining {
        /// Keep the bounded Flash plan alive while external request leases
        /// still own the engine after the slot releases its Arc.
        flash_peak_bytes: usize,
        started_unix_ms: u64,
        load_attempts: u64,
        request_count: u64,
    },
    Failed {
        last_error: String,
        /// What later requests are told, classified like the first answer.
        failure: LoadFailed,
        failed_unix_ms: u64,
        load_attempts: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineUnloadReason {
    Startup,
    Evicted,
    Manual,
    Ttl,
    CapacityRejected,
    /// The checkpoint changed on disk; the request that noticed loads it again.
    FilesChanged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineRuntimeState {
    Disabled,
    Unloaded,
    Loading,
    Loaded,
    Draining,
    Failed,
    Missing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EngineLoadTrigger {
    Request,
    Control,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnginePoolCapacityPolicy {
    EvictLruIdle,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnginePoolCapacityDecision {
    Continue,
    Reject,
    TryEvictLruIdle,
}

fn decide_engine_pool_capacity(
    policy: EnginePoolCapacityPolicy,
    max_loaded_models: usize,
    loaded_count: usize,
) -> EnginePoolCapacityDecision {
    if loaded_count < max_loaded_models {
        return EnginePoolCapacityDecision::Continue;
    }
    match policy {
        EnginePoolCapacityPolicy::EvictLruIdle => EnginePoolCapacityDecision::TryEvictLruIdle,
        EnginePoolCapacityPolicy::Reject => EnginePoolCapacityDecision::Reject,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EvictionCandidate {
    id: String,
    last_used_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelTtlCandidate {
    id: String,
    state: EngineRuntimeState,
    active_requests: usize,
    pinned: bool,
    last_used_unix_ms: Option<u64>,
}

fn select_lru_eviction_candidate(mut candidates: Vec<EvictionCandidate>) -> Option<String> {
    candidates.sort_by(|left, right| {
        left.last_used_unix_ms
            .cmp(&right.last_used_unix_ms)
            .then_with(|| left.id.cmp(&right.id))
    });
    candidates.into_iter().next().map(|candidate| candidate.id)
}

fn select_model_ttl_unload_candidates(
    mut candidates: Vec<ModelTtlCandidate>,
    now_unix_ms: u64,
    ttl: Duration,
) -> Vec<String> {
    let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX);
    candidates.sort_by(|left, right| left.id.cmp(&right.id));
    candidates
        .into_iter()
        .filter(|candidate| {
            candidate.state == EngineRuntimeState::Loaded
                && candidate.active_requests == 0
                && !candidate.pinned
                && candidate
                    .last_used_unix_ms
                    .is_some_and(|last_used| now_unix_ms.saturating_sub(last_used) >= ttl_ms)
        })
        .map(|candidate| candidate.id)
        .collect()
}

fn model_ttl_sweep_interval(ttl: Duration) -> Duration {
    let seconds = ttl.as_secs().saturating_div(4).clamp(5, 60);
    Duration::from_secs(seconds)
}

fn unix_time_ms() -> u64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time before unix epoch")
        .as_millis();
    millis.min(u128::from(u64::MAX)) as u64
}

impl EngineSlotState {
    fn load_attempts(&self) -> u64 {
        match self {
            Self::Unloaded { load_attempts, .. }
            | Self::Loading { load_attempts, .. }
            | Self::Loaded { load_attempts, .. }
            | Self::Draining { load_attempts, .. }
            | Self::Failed { load_attempts, .. } => *load_attempts,
        }
    }

    fn runtime_snapshot(&self) -> EngineSlotRuntimeSnapshot {
        match self {
            Self::Unloaded {
                reason,
                last_error,
                changed_unix_ms,
                load_attempts,
            } => EngineSlotRuntimeSnapshot {
                state: EngineRuntimeState::Unloaded,
                unload_reason: Some(*reason),
                last_error: last_error.clone(),
                changed_unix_ms: Some(*changed_unix_ms),
                load_started_unix_ms: None,
                loaded_unix_ms: None,
                last_used_unix_ms: None,
                failed_unix_ms: None,
                load_attempts: *load_attempts,
                request_count: 0,
            },
            Self::Loading {
                started_unix_ms,
                load_attempts,
            } => EngineSlotRuntimeSnapshot {
                state: EngineRuntimeState::Loading,
                unload_reason: None,
                last_error: None,
                changed_unix_ms: None,
                load_started_unix_ms: Some(*started_unix_ms),
                loaded_unix_ms: None,
                last_used_unix_ms: None,
                failed_unix_ms: None,
                load_attempts: *load_attempts,
                request_count: 0,
            },
            Self::Loaded {
                loaded_unix_ms,
                last_used_unix_ms,
                load_attempts,
                request_count,
                ..
            } => EngineSlotRuntimeSnapshot {
                state: EngineRuntimeState::Loaded,
                unload_reason: None,
                last_error: None,
                changed_unix_ms: None,
                load_started_unix_ms: None,
                loaded_unix_ms: Some(*loaded_unix_ms),
                last_used_unix_ms: Some(*last_used_unix_ms),
                failed_unix_ms: None,
                load_attempts: *load_attempts,
                request_count: *request_count,
            },
            Self::Draining {
                started_unix_ms,
                load_attempts,
                request_count,
                ..
            } => EngineSlotRuntimeSnapshot {
                state: EngineRuntimeState::Draining,
                unload_reason: Some(EngineUnloadReason::Manual),
                last_error: None,
                changed_unix_ms: Some(*started_unix_ms),
                load_started_unix_ms: None,
                loaded_unix_ms: None,
                last_used_unix_ms: None,
                failed_unix_ms: None,
                load_attempts: *load_attempts,
                request_count: *request_count,
            },
            Self::Failed {
                last_error,
                failed_unix_ms,
                load_attempts,
                ..
            } => EngineSlotRuntimeSnapshot {
                state: EngineRuntimeState::Failed,
                unload_reason: None,
                last_error: Some(last_error.clone()),
                changed_unix_ms: None,
                load_started_unix_ms: None,
                loaded_unix_ms: None,
                last_used_unix_ms: None,
                failed_unix_ms: Some(*failed_unix_ms),
                load_attempts: *load_attempts,
                request_count: 0,
            },
        }
    }
}

#[derive(Debug, Clone)]
struct EngineSlotRuntimeSnapshot {
    state: EngineRuntimeState,
    unload_reason: Option<EngineUnloadReason>,
    last_error: Option<String>,
    changed_unix_ms: Option<u64>,
    load_started_unix_ms: Option<u64>,
    loaded_unix_ms: Option<u64>,
    last_used_unix_ms: Option<u64>,
    failed_unix_ms: Option<u64>,
    load_attempts: u64,
    request_count: u64,
}

#[derive(Clone)]
pub enum EngineVariant {
    Asr(super::asr_execution::AsrRuntime),
    Alignment(super::alignment_execution::AlignmentRuntime),
    Separation(super::separation_execution::SeparationRuntime),
    Diarization(super::diarization_execution::DiarizationRuntime),
    Embedding(super::embedding_execution::EmbeddingRuntime),
    Decision(super::decision_execution::DecisionRuntime),
    Audio(super::audio_execution::AudioRuntime),
    Qwen35(AppState<Qwen35Model>),
    Qwen35Moe(AppState<Qwen35MoeModel>),
    Qwen36Moe(AppState<Qwen36MoeModel>),
    Qwen38FlashNext(AppState<FlashTextModel>),
    Qwen4Moe(AppState<Qwen4TextModel>),
    Gemma4(AppState<Gemma4Model>),
    Gemma4Drafter(Box<Gemma4DrafterAppState>),
    Glm4MoeLite(AppState<Glm4MoeLiteModel>),
    Llama(AppState<LlamaModel>),
    Inkling2(AppState<ironmlx_lm::models::Inkling2Model>),
    MuseGlimmer(AppState<MuseGlimmerModel>),
    MiniCpmV46(AppState<MiniCpmV46Model>),
    DiffusionGemma(crate::core::diffusion_execution::DiffusionGemmaRuntime),
    QwenImage(crate::core::qwen_image_execution::QwenImageRuntime),
    /// Engine produced by the test load hook; holds no model.
    #[cfg(any(test, feature = "test-support"))]
    Test(TestEngine),
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
pub struct TestEngine {
    model_weight_bytes: usize,
    /// Usage counters the metrics hub reads, so tests can record into them.
    pub runtime_usage: Arc<crate::core::runtime_usage::ModelRuntimeUsageCounters>,
    /// Stands for a change of the engine's checkpoint files.
    pub files_changed: Arc<AtomicBool>,
}

pub struct EngineLease {
    engine: Arc<EngineVariant>,
    default_max_output_tokens: Option<usize>,
    /// The slot a request counts as active on, until this lease is dropped.
    /// A reply that is still streaming must keep its lease.
    request_slot: Option<Arc<EngineSlot>>,
    _snapshot_use_lease: Option<Arc<ModelSnapshotUseLease>>,
}

impl std::fmt::Debug for EngineLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineLease").finish_non_exhaustive()
    }
}

impl EngineLease {
    fn new(
        engine: Arc<EngineVariant>,
        default_max_output_tokens: Option<usize>,
        request_slot: Option<Arc<EngineSlot>>,
        snapshot_use_lease: Option<Arc<ModelSnapshotUseLease>>,
    ) -> Self {
        Self {
            engine,
            default_max_output_tokens,
            request_slot,
            _snapshot_use_lease: snapshot_use_lease,
        }
    }

    pub fn engine(&self) -> &EngineVariant {
        &self.engine
    }

    pub fn default_max_output_tokens(&self) -> Option<usize> {
        self.default_max_output_tokens
    }
}

#[derive(Debug)]
struct ModelSnapshotUseLease {
    file: File,
}

impl ModelSnapshotUseLease {
    fn acquire(model_path: &std::path::Path) -> Result<Option<Self>> {
        let canonical = std::fs::canonicalize(model_path)
            .with_context(|| format!("resolving model path {}", model_path.display()))?;
        let Some(commit) = canonical.file_name().and_then(|value| value.to_str()) else {
            return Ok(None);
        };
        if commit.len() != 40 || !commit.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Ok(None);
        }
        let Some(snapshots) = canonical.parent() else {
            return Ok(None);
        };
        if snapshots.file_name().and_then(|value| value.to_str()) != Some("snapshots") {
            return Ok(None);
        }
        let Some(repository) = snapshots.parent() else {
            return Ok(None);
        };
        let lock_directory = repository.join(".locks");
        std::fs::create_dir_all(&lock_directory).with_context(|| {
            format!(
                "creating model snapshot use lock directory {}",
                lock_directory.display()
            )
        })?;
        let lock_path = lock_directory.join(format!("{}.use.lock", commit.to_ascii_lowercase()));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("opening model snapshot use lock {}", lock_path.display()))?;
        // SAFETY: `file` owns a valid descriptor for the lifetime of this lease.
        let result = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
        if result != 0 {
            let error = std::io::Error::last_os_error();
            bail!(
                "acquiring model snapshot use lock {}: {}",
                lock_path.display(),
                error
            );
        }
        Ok(Some(Self { file }))
    }
}

impl Drop for ModelSnapshotUseLease {
    fn drop(&mut self) {
        // SAFETY: `self.file` remains open until after `drop` returns.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

impl Drop for EngineLease {
    fn drop(&mut self) {
        if let Some(slot) = &self.request_slot {
            slot.request_finished();
        }
    }
}

impl EnginePoolState {
    pub async fn new(config: EnginePoolConfig, runtime: EngineRuntimeOptions) -> Result<Self> {
        let registry = EngineRegistry::new(config.registry_manifest())?;
        config.validate_enabled_model_architectures()?;
        let metrics = RuntimeMetricsHub::new(MemorySampling::Cached);
        let mut slots = HashMap::with_capacity(config.models.len());
        for model in config.models {
            let pinned = model.pinned;
            let slot = Arc::new(EngineSlot::new_unloaded(
                model,
                runtime.clone(),
                pinned,
                metrics.clone(),
            ));
            slots.insert(slot.model.id.clone(), slot);
        }
        let state = Self {
            inner: Arc::new(EnginePoolInner::new(
                registry,
                slots,
                runtime,
                EnginePoolCapacityPolicy::EvictLruIdle,
                metrics,
            )),
        };
        state.preload().await?;
        Ok(state)
    }

    pub fn new_dynamic(
        runtime: EngineRuntimeOptions,
        max_loaded_models: Option<usize>,
    ) -> Result<Self> {
        let registry = EngineRegistry::empty(max_loaded_models)?;
        Ok(Self {
            inner: Arc::new(EnginePoolInner::new(
                registry,
                HashMap::new(),
                runtime,
                EnginePoolCapacityPolicy::Reject,
                RuntimeMetricsHub::new(MemorySampling::Cached),
            )),
        })
    }

    /// A dynamic pool beside `primary`, which the process serves itself. The
    /// pool reports to the server's own `load_registry` and `metrics`.
    pub fn new_beside(
        primary: PrimaryModel,
        load_registry: Arc<LoadRegistry>,
        metrics: Arc<RuntimeMetricsHub>,
        runtime: EngineRuntimeOptions,
        max_loaded_models: Option<usize>,
    ) -> Result<Self> {
        let registry = EngineRegistry::empty(max_loaded_models)?;
        Ok(Self {
            inner: Arc::new(EnginePoolInner::with_primary(
                Some(primary),
                load_registry,
                registry,
                HashMap::new(),
                runtime,
                EnginePoolCapacityPolicy::Reject,
                metrics,
            )),
        })
    }

    pub fn primary_model_id(&self) -> Option<&str> {
        self.inner
            .primary
            .as_ref()
            .map(|primary| primary.id.as_str())
    }

    /// Runtime metrics of this pool's models, for the metrics endpoints.
    pub fn metrics_hub(&self) -> Arc<RuntimeMetricsHub> {
        self.inner.metrics.clone()
    }

    pub fn start_model_ttl_sweeper(&self) {
        let Some(ttl) = self.inner.runtime.model_ttl else {
            return;
        };
        let pool = self.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(model_ttl_sweep_interval(ttl));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                interval.tick().await;
                let unloaded = pool.unload_expired_model_ttl_once(unix_time_ms()).await;
                if !unloaded.is_empty() {
                    tracing::info!(
                        "ironmlx EnginePool TTL unloaded idle models count={} ids={}",
                        unloaded.len(),
                        unloaded.join(",")
                    );
                }
            }
        });
    }

    pub fn start_memory_governor_monitor(&self) {
        let weak = Arc::downgrade(&self.inner);
        let interval_duration = global_process_memory_governor().config().poll_interval;
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(interval_duration);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut last_pressure_level = None;
            loop {
                interval.tick().await;
                let Some(inner) = weak.upgrade() else {
                    return;
                };
                let snapshot = global_process_memory_governor().sample_process();
                if last_pressure_level.replace(snapshot.pressure_level)
                    != Some(snapshot.pressure_level)
                {
                    inner.metrics.wake();
                }
                if snapshot.pressure_level == PressureLevel::Normal {
                    continue;
                }

                // MLX cache reclaim is idempotent and does not invalidate
                // request KV or model weights.
                mlx::transforms::clear_cache();
                // Only what keeps usage itself at or above the soft watermark:
                // a request's reservations are served where they are made,
                // and taking more evicts prefixes its follow-ups restore.
                let governor = global_process_memory_governor();
                let needed_bytes = governor.pressure_overage(&governor.refresh_process());
                match crate::core::cache::reclaim_process_prefix_lru_bytes(needed_bytes, None) {
                    Ok(reclaimed) if reclaimed.bytes > 0 => {
                        tracing::info!(
                            needed_bytes,
                            reclaimed_bytes = reclaimed.bytes,
                            covered_entries = reclaimed.covered_entries,
                            other_entries = reclaimed.other_entries,
                            ?snapshot.pressure_level,
                            "memory governor shrank process hot prefix cache"
                        );
                    }
                    Ok(_) => {}
                    Err(error) => {
                        tracing::warn!(%error, "memory governor hot-cache shrink failed");
                    }
                }
                // Cache reclaim may have resolved the peak. Re-sample before
                // selecting any newly idle model, and after every eviction.
                let governor = global_process_memory_governor();
                let mut snapshot = governor.refresh_process();
                if snapshot.pressure_level.rank() >= PressureLevel::Hard.rank() {
                    tracing::info!(
                        level = ?snapshot.pressure_level,
                        current_bytes = snapshot.current_usage_bytes,
                        ceiling_bytes = snapshot.effective_ceiling_bytes,
                        reserved_bytes = snapshot.reserved_bytes,
                        model_load_reserved_bytes = snapshot.model_load_reserved_bytes,
                        recovery_bytes = (snapshot.effective_ceiling_bytes as f64 * governor.config().recovery_ratio) as usize,
                        sample_sequence = snapshot.sample_sequence,
                        eviction_needed = idle_eviction_needed(snapshot, governor.config()),
                        "memory governor post-reclaim eviction decision"
                    );
                }
                while idle_eviction_needed(snapshot, governor.config()) {
                    let evict_all = snapshot.pressure_level == PressureLevel::Emergency;
                    if !pressure_may_evict_idle_engine(
                        snapshot.pressure_level,
                        inner.loaded_engine_count().await,
                    ) {
                        break;
                    }
                    match inner.evict_lru_idle_engine("memory-pressure").await {
                        Ok(true) => {
                            snapshot = governor.refresh_process();
                            if !evict_all {
                                break;
                            }
                        }
                        Ok(false) => break,
                        Err(error) => {
                            tracing::warn!(%error, "memory governor idle-model eviction failed");
                            break;
                        }
                    }
                }
            }
        });
    }

    pub(crate) async fn unload_expired_model_ttl_once(&self, now_unix_ms: u64) -> Vec<String> {
        let Some(ttl) = self.inner.runtime.model_ttl else {
            return Vec::new();
        };
        let slots_snapshot = self.inner.slots.lock().await.clone();
        let mut candidates = Vec::with_capacity(slots_snapshot.len());
        for (id, slot) in &slots_snapshot {
            if slot.model.load_policy == EngineLoadPolicy::Preload {
                continue;
            }
            candidates.push(slot.model_ttl_candidate(id).await);
        }
        let ids = select_model_ttl_unload_candidates(candidates, now_unix_ms, ttl);
        let mut unloaded = Vec::new();
        for id in ids {
            let Some(slot) = slots_snapshot.get(&id) else {
                continue;
            };
            if slot.unload_if_ttl_expired(now_unix_ms, ttl).await {
                unloaded.push(id);
            }
        }
        unloaded
    }

    async fn preload(&self) -> Result<()> {
        let models = self.inner.registry.lock().await.models().to_vec();
        for model in models {
            if model.load_policy != EngineLoadPolicy::Preload {
                continue;
            }
            let slot = {
                let slots = self.inner.slots.lock().await;
                slots
                    .get(&model.id)
                    .cloned()
                    .with_context(|| format!("missing engine slot `{}`", model.id))?
            };
            slot.ensure_loaded(
                &self.inner,
                EngineLoadTrigger::Control,
                EngineLoadOptions::new(LoadTriggerKind::Startup),
            )
            .await
            .with_context(|| {
                format!(
                    "preloading engine model `{}` from {}",
                    model.id,
                    model.path.display()
                )
            })?;
        }
        Ok(())
    }

    /// Model-specific execution limits without loading the checkpoint.
    pub async fn audio_execution_profile(
        &self,
        requested: &str,
    ) -> Result<super::audio_execution::AudioExecutionProfile> {
        let id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(requested))?
            .to_owned();
        let path = {
            let slots = self.inner.slots.lock().await;
            let slot = slots
                .get(&id)
                .ok_or_else(|| anyhow::anyhow!("model is not registered"))?;
            if slot.model.capabilities.runtime_kind != "tts" {
                bail!("model is not a TTS model");
            }
            slot.model.path.clone()
        };
        Ok(
            super::audio_execution::AudioExecutionProfile::for_sample_rate(
                if super::audio_execution::is_breeze(&path)? {
                    24000
                } else {
                    22050
                },
            ),
        )
    }

    pub async fn is_audio_model(&self, requested: Option<&str>) -> Result<bool> {
        let id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(requested)?
            .to_owned();
        let slots = self.inner.slots.lock().await;
        Ok(slots.get(&id).is_some_and(|slot| {
            slot.model.audio.is_some()
                || matches!(
                    slot.model.capabilities.runtime_kind,
                    "asr" | "alignment" | "diarization" | "audio_separation"
                )
        }))
    }

    pub async fn is_separation_model(&self, id: &str) -> Result<bool> {
        let id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(id))?
            .to_owned();
        Ok(self
            .inner
            .slots
            .lock()
            .await
            .get(&id)
            .is_some_and(|slot| slot.model.capabilities.runtime_kind == "audio_separation"))
    }

    pub async fn is_diarization_model(&self, id: &str) -> Result<bool> {
        self.inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(id))?;
        Ok(self
            .inner
            .slots
            .lock()
            .await
            .get(id)
            .is_some_and(|slot| slot.model.capabilities.runtime_kind == "diarization"))
    }

    pub async fn is_alignment_model(&self, id: &str) -> Result<bool> {
        self.inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(id))?;
        Ok(self
            .inner
            .slots
            .lock()
            .await
            .get(id)
            .is_some_and(|slot| slot.model.capabilities.runtime_kind == "alignment"))
    }

    pub async fn is_asr_model(&self, id: &str) -> Result<bool> {
        self.inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(id))?;
        Ok(self
            .inner
            .slots
            .lock()
            .await
            .get(id)
            .is_some_and(|slot| slot.model.capabilities.runtime_kind == "asr"))
    }

    pub async fn asr_settings(&self, id: &str) -> Result<super::asr_execution::AsrSettings> {
        anyhow::ensure!(
            self.is_asr_model(id).await?,
            "ASR settings require an ASR model"
        );
        Ok(self
            .inner
            .asr_settings
            .lock()
            .await
            .get(id)
            .copied()
            .unwrap_or_default())
    }

    pub async fn set_asr_settings(
        &self,
        id: &str,
        settings: super::asr_execution::AsrSettings,
    ) -> Result<()> {
        settings.validate()?;
        anyhow::ensure!(
            self.is_asr_model(id).await?,
            "ASR settings require an ASR model"
        );
        self.inner
            .asr_settings
            .lock()
            .await
            .insert(id.to_owned(), settings);
        Ok(())
    }

    pub async fn is_embedding_model(&self, id: &str) -> bool {
        let slots = self.inner.slots.lock().await;
        slots
            .get(id)
            .is_some_and(|slot| slot.model.capabilities.runtime_kind == "embedding")
    }

    pub async fn is_decision_model(&self, requested: Option<&str>) -> Result<bool> {
        let id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(requested)?
            .to_owned();
        Ok(self
            .inner
            .slots
            .lock()
            .await
            .get(&id)
            .is_some_and(|slot| slot.model.capabilities.runtime_kind == "decision"))
    }

    pub async fn decision_model_ids(&self) -> Vec<String> {
        let mut ids: Vec<_> = self
            .inner
            .slots
            .lock()
            .await
            .values()
            .filter(|slot| {
                slot.model.capabilities.runtime_kind == "decision"
                    && slot.model.load_policy != EngineLoadPolicy::Disabled
            })
            .map(|slot| slot.model.id.clone())
            .collect();
        ids.sort();
        ids
    }

    pub async fn resolve_engine(&self, requested: Option<&str>) -> Result<(String, EngineLease)> {
        let mut may_start_load = true;
        loop {
            let model_id = self
                .inner
                .registry
                .lock()
                .await
                .resolve_model_id(requested)?
                .to_string();
            let slot = {
                let slots = self.inner.slots.lock().await;
                slots
                    .get(&model_id)
                    .cloned()
                    .with_context(|| format!("missing engine slot `{model_id}`"))?
            };
            // A reload that ended while this request waited swapped the slot
            // (or restored the previous one): serve from the current slot. A
            // cancelled load is not restarted by the requests that waited on
            // it.
            let result = slot
                .lease_or_load(
                    &self.inner,
                    EngineLoadTrigger::Request,
                    EngineLoadOptions::new(LoadTriggerKind::Request),
                    may_start_load,
                )
                .await;
            if let Some(replaced) = result
                .as_ref()
                .err()
                .and_then(|error| error.downcast_ref::<EngineSlotReplaced>())
            {
                may_start_load &= !replaced.load_cancelled;
                continue;
            }
            return match result {
                Ok(engine) => Ok((model_id, engine)),
                Err(error) => {
                    // Classified before the model id joins the chain, the
                    // same way joiners and the failed slot classify it.
                    let classified = classify_load_error(&error);
                    let slot_failed =
                        matches!(*slot.state.lock().await, EngineSlotState::Failed { .. });
                    Err(error.context(RequestLoadFailed {
                        model_id,
                        classified,
                        slot_failed,
                    }))
                }
            };
        }
    }

    /// Loads in progress and recently finished, shared by every load path.
    pub fn load_registry(&self) -> Arc<LoadRegistry> {
        self.inner.load_registry.clone()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn install_test_load_hook(&self) -> Arc<TestLoadHook> {
        let hook = Arc::new(TestLoadHook::new());
        *self
            .inner
            .test_load_hook
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(hook.clone());
        hook
    }

    /// Wait for `active`, a load of the same model already in progress, when
    /// it loads the configuration identified by `config_fingerprint`;
    /// otherwise refuse with [`LoadInProgress`].
    pub async fn join_in_progress_load(
        &self,
        active: &LoadActivity,
        config_fingerprint: &str,
    ) -> Result<LoadActivity> {
        if active.config_fingerprint != config_fingerprint {
            return Err(LoadInProgress {
                load_id: active.load_id.clone(),
            }
            .into());
        }
        let finished = self
            .inner
            .load_registry
            .wait(&active.load_id)
            .await
            .with_context(|| format!("model load `{}` is no longer tracked", active.load_id))?;
        match finished.state {
            LoadState::Loaded => Ok(finished),
            LoadState::Cancelled => Err(LoadCancelled.into()),
            _ => Err(LoadFailed::from_recorded(
                finished.code.as_deref(),
                finished.message.as_deref(),
            )
            .into()),
        }
    }

    /// Metadata-only preview: no registration, eviction, reservation or MLX load.
    /// Admission is checked again at load time because host pressure may change.
    pub async fn preview_flash_load(
        &self,
        model: &EngineModelConfig,
    ) -> Result<Option<super::flash_load::FlashPlan>> {
        if !model.path.join("config.json").is_file() || !super::flash_load::is_flash(&model.path)? {
            return Ok(None);
        }
        let (_, occupied) = self
            .inner
            .planned_memory_envelope_excluding(&model.id)
            .await;
        let cfg = model
            .scheduler_runtime_profile
            .as_ref()
            .context("Flash scheduler profile missing")?
            .config;
        let path = model.path.clone();
        let draft_bytes = flash_mtp_bytes(model)?;
        let (limit, total_limit) = self.inner.flash_plan_limits(&model.id).await;
        let active = self.inner.runtime.active_kv_offload.clone();
        let storage = model.storage();
        tokio::task::spawn_blocking(move || {
            super::flash_load::plan_with_active_occupied(
                &path,
                cfg.b_max,
                cfg.max_cache_cap,
                cfg.prefill_chunk_size,
                draft_bytes,
                limit,
                total_limit,
                occupied,
                &active,
                storage,
            )
            .map(Some)
        })
        .await
        .context("Flash plan preview task")?
    }

    pub async fn load_model(&self, requested: &str) -> Result<EngineModelControlResult> {
        self.load_model_with(
            requested,
            EngineLoadOptions::new(LoadTriggerKind::OpenAiControl),
        )
        .await
    }

    pub async fn load_model_with(
        &self,
        requested: &str,
        options: EngineLoadOptions,
    ) -> Result<EngineModelControlResult> {
        let model_id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(requested))?
            .to_string();
        let slot = {
            let slots = self.inner.slots.lock().await;
            slots
                .get(&model_id)
                .cloned()
                .with_context(|| format!("missing engine slot `{model_id}`"))?
        };
        slot.ensure_loaded(&self.inner, EngineLoadTrigger::Control, options)
            .await
            .with_context(|| format!("loading engine model `{model_id}`"))?;
        Ok(slot.control_result().await)
    }

    pub async fn unload_model(&self, requested: &str) -> Result<EngineModelControlResult> {
        let model_id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(requested))?
            .to_string();
        let slot = {
            let slots = self.inner.slots.lock().await;
            slots
                .get(&model_id)
                .cloned()
                .with_context(|| format!("missing engine slot `{model_id}`"))?
        };
        slot.unload().await?;
        Ok(slot.control_result().await)
    }

    pub async fn reload_dynamic_model(
        &self,
        model: EngineModelConfig,
        set_default: bool,
    ) -> Result<EngineModelControlResult> {
        self.reload_dynamic_model_with(
            model,
            set_default,
            EngineLoadOptions::new(LoadTriggerKind::Admin),
        )
        .await
    }

    /// Load `model` into a new slot, replacing the registered one only when
    /// the load succeeds. The swap, load and rollback run in their own task:
    /// a dropped caller neither cancels the load nor leaves the pool half
    /// swapped.
    pub async fn reload_dynamic_model_with(
        &self,
        model: EngineModelConfig,
        set_default: bool,
        options: EngineLoadOptions,
    ) -> Result<EngineModelControlResult> {
        let pool = self.clone();
        tokio::spawn(async move { pool.run_dynamic_reload(model, set_default, options).await })
            .await
            .map_err(|error| anyhow::anyhow!("model reload task failed: {error}"))?
    }

    async fn run_dynamic_reload(
        &self,
        model: EngineModelConfig,
        set_default: bool,
        options: EngineLoadOptions,
    ) -> Result<EngineModelControlResult> {
        validate_engine_model_config(&model)?;
        let set_default = match &self.inner.primary {
            Some(primary) => {
                primary.admits(&model)?;
                false
            }
            None => set_default,
        };
        if set_default
            && matches!(
                model.capabilities.runtime_kind,
                "embedding" | "asr" | "alignment" | "diarization" | "audio_separation"
            )
        {
            bail!("embedding and ASR models cannot be the default generation model");
        }
        if model.load_policy == EngineLoadPolicy::Disabled {
            bail!("engine model `{}` is disabled", model.id);
        }
        let model_id = model.id.clone();
        let config_fingerprint = engine_model_config_fingerprint(&model);
        let current_slot = self.inner.slots.lock().await.get(&model_id).cloned();
        let replaces_loaded = match &current_slot {
            Some(slot) => slot.is_loaded().await,
            None => false,
        };
        #[cfg(any(test, feature = "test-support"))]
        if let Some(hook) = self.inner.test_load_hook() {
            hook.pause(TestLoadPause::BeforeRegistration).await;
        }
        // Registered before the slot swap: a second request for this model
        // joins or is refused instead of replacing the slot being loaded.
        let handle = match self.inner.load_registry.try_begin(LoadBegin {
            load_id: options.load_id,
            model: model_id.clone(),
            variant: load_variant(&model),
            kind: if replaces_loaded {
                LoadKind::Reload
            } else {
                LoadKind::Load
            },
            trigger: options.trigger,
            config_fingerprint: config_fingerprint.clone(),
            warning: options.warning,
        }) {
            Ok(handle) => handle,
            Err(active) => {
                self.join_in_progress_load(&active, &config_fingerprint)
                    .await?;
                let slot = self
                    .inner
                    .slots
                    .lock()
                    .await
                    .get(&model_id)
                    .cloned()
                    .with_context(|| format!("missing engine slot `{model_id}`"))?;
                return Ok(slot.control_result().await);
            }
        };

        let new_slot = Arc::new(EngineSlot::new_unloaded(
            model.clone(),
            self.inner.runtime.clone(),
            model.pinned,
            self.inner.metrics.clone(),
        ));
        // Requests that find the new slot join this load.
        let (outcome, outcome_receiver) = watch::channel(None);
        *new_slot.pending_load() = Some(PendingSlotLoad {
            load_id: handle.load_id().to_string(),
            outcome: outcome_receiver,
        });

        let old_slot = self.inner.slots.lock().await.remove(&model_id);
        if let Some(old_slot) = &old_slot {
            old_slot.detach_metrics().await;
        }
        let previous_default = self
            .inner
            .registry
            .lock()
            .await
            .default_model()
            .map(str::to_string);
        let was_previous_default = previous_default.as_deref() == Some(model_id.as_str());
        let registered = {
            let mut registry = self.inner.registry.lock().await;
            registry.remove_model(&model_id);
            let registered = registry
                .upsert_model(model.manifest_view(), set_default || was_previous_default)
                .and_then(|()| {
                    if previous_default.is_none()
                        && matches!(
                            model.capabilities.runtime_kind,
                            "embedding" | "asr" | "alignment" | "diarization" | "audio_separation"
                        )
                    {
                        registry.restore_default_model(None)?;
                    }
                    Ok(())
                });
            self.inner.publish_default_model(&registry);
            registered
        };
        if let Err(error) = registered {
            let error = anyhow::Error::from(error);
            let restored = self
                .restore_replaced_slot(&model_id, old_slot, was_previous_default, previous_default)
                .await;
            handle.finish_failed(&error);
            restored?;
            return Err(error);
        }
        self.inner
            .slots
            .lock()
            .await
            .insert(model_id.clone(), new_slot.clone());

        let tracker = handle.tracker();
        match new_slot
            .run_load(
                &self.inner,
                &tracker,
                outcome,
                EngineLoadTrigger::Control,
                old_slot.as_ref(),
            )
            .await
        {
            Ok(lease) => {
                // A control load holds no request; release the engine
                // reference so the model stays evictable.
                drop(lease);
                handle.finish_loaded();
                Ok(new_slot.control_result().await)
            }
            Err(error) => {
                let restored = self
                    .restore_replaced_slot(
                        &model_id,
                        old_slot,
                        was_previous_default,
                        previous_default,
                    )
                    .await;
                handle.finish_failed(&error);
                restored?;
                Err(error)
            }
        }
    }

    async fn restore_replaced_slot(
        &self,
        model_id: &str,
        old_slot: Option<Arc<EngineSlot>>,
        was_previous_default: bool,
        previous_default: Option<String>,
    ) -> Result<()> {
        let discarded = self.inner.slots.lock().await.remove(model_id);
        if let Some(discarded) = discarded {
            discarded.detach_metrics().await;
        }
        let restored = {
            let mut registry = self.inner.registry.lock().await;
            registry.remove_model(model_id);
            let restored = match old_slot.as_ref() {
                Some(old_slot) => {
                    registry.upsert_model(old_slot.model.manifest_view(), was_previous_default)
                }
                None => Ok(()),
            }
            .and_then(|()| registry.restore_default_model(previous_default));
            self.inner.publish_default_model(&registry);
            restored
        };
        restored?;
        if let Some(old_slot) = old_slot {
            // The discarded slot published its end (failed or cancelled)
            // over the model's entry; the restored slot is what serves it.
            old_slot.attach_metrics().await;
            self.inner
                .slots
                .lock()
                .await
                .insert(model_id.to_string(), old_slot);
        }
        Ok(())
    }

    pub async fn register_dynamic_model(
        &self,
        model: EngineModelConfig,
        set_default: bool,
        pinned: Option<bool>,
    ) -> Result<EngineModelControlResult> {
        validate_engine_model_config(&model)?;
        let set_default = match &self.inner.primary {
            Some(primary) => {
                primary.admits(&model)?;
                false
            }
            None => set_default,
        };
        if set_default
            && matches!(
                model.capabilities.runtime_kind,
                "embedding" | "asr" | "alignment" | "diarization" | "audio_separation"
            )
        {
            bail!("embedding and ASR models cannot be the default generation model");
        }
        let model_id = model.id.clone();
        let previous_default = self
            .inner
            .registry
            .lock()
            .await
            .default_model()
            .map(str::to_string);
        let existing_slot = self.inner.slots.lock().await.get(&model_id).cloned();
        let slot = match existing_slot {
            Some(existing) if existing.is_loaded_or_loading().await => {
                // Discovery registrations omit pinned so a stale scan cannot
                // overwrite a restore or an explicit pin/unpin operation.
                if let Some(pinned) = pinned {
                    existing.set_pinned(pinned);
                }
                existing
            }
            existing => {
                let pinned = pinned
                    .unwrap_or_else(|| existing.as_ref().is_some_and(|slot| slot.is_pinned()));
                let slot = Arc::new(EngineSlot::new_unloaded(
                    model.clone(),
                    self.inner.runtime.clone(),
                    pinned,
                    self.inner.metrics.clone(),
                ));
                if let Some(existing) = &existing {
                    existing.detach_metrics().await;
                }
                let replaced = {
                    let mut slots = self.inner.slots.lock().await;
                    let replaced = slots.insert(model_id.clone(), slot.clone());
                    // The new slot is unloaded: drop the replaced slot's entry
                    // (a failed load) before any load of the new slot runs.
                    if replaced.is_some() {
                        self.inner.metrics.remove(&model_id);
                    }
                    replaced
                };
                if let Some(replaced) = replaced {
                    if !existing.as_ref().is_some_and(|e| Arc::ptr_eq(e, &replaced)) {
                        replaced.detach_metrics().await;
                    }
                }
                slot
            }
        };
        {
            let mut registry = self.inner.registry.lock().await;
            let registered = registry
                .upsert_model(model.manifest_view(), set_default)
                .and_then(|()| {
                    if previous_default.is_none() && !set_default {
                        registry.restore_default_model(None)?;
                    }
                    Ok(())
                });
            self.inner.publish_default_model(&registry);
            registered?;
        }
        Ok(slot.control_result().await)
    }

    pub async fn unload_dynamic_model(&self, requested: &str) -> Result<EngineModelControlResult> {
        let model_id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(requested))?
            .to_string();
        let slot = {
            let slots = self.inner.slots.lock().await;
            slots
                .get(&model_id)
                .cloned()
                .with_context(|| format!("missing engine slot `{model_id}`"))?
        };
        slot.unload().await?;
        Ok(slot.control_result().await)
    }

    pub async fn set_model_pinned(
        &self,
        requested: &str,
        pinned: bool,
    ) -> Result<EngineModelControlResult> {
        let model_id = self
            .inner
            .registry
            .lock()
            .await
            .resolve_model_id(Some(requested))?
            .to_string();
        let slot = {
            let slots = self.inner.slots.lock().await;
            slots
                .get(&model_id)
                .cloned()
                .with_context(|| format!("missing engine slot `{model_id}`"))?
        };
        if !slot.is_loaded().await {
            bail!("engine model `{model_id}` is not loaded");
        }
        slot.set_pinned(pinned);
        Ok(slot.control_result().await)
    }

    pub async fn set_default_model(&self, requested: &str) -> Result<()> {
        if self.is_embedding_model(requested).await
            || self.is_asr_model(requested).await?
            || self.is_alignment_model(requested).await?
            || self.is_diarization_model(requested).await?
            || self.is_separation_model(requested).await?
        {
            bail!("embedding, ASR and alignment models cannot be the default generation model");
        }
        let mut registry = self.inner.registry.lock().await;
        registry.set_default_model(requested)?;
        self.inner.publish_default_model(&registry);
        Ok(())
    }

    pub async fn is_model_registered(&self, id: &str) -> bool {
        self.inner.registry.lock().await.model(id).is_some()
    }

    pub async fn is_model_loaded(&self, id: &str) -> bool {
        let slot = self.inner.slots.lock().await.get(id).cloned();
        match slot {
            Some(slot) => matches!(&*slot.state.lock().await, EngineSlotState::Loaded { .. }),
            None => false,
        }
    }

    pub async fn pending_requests(&self, id: &str) -> Option<usize> {
        let slot = self.inner.slots.lock().await.get(id).cloned();
        match slot {
            Some(slot) => slot.pending_requests().await,
            None => None,
        }
    }

    pub async fn loaded_model_infos(&self) -> Vec<EngineLoadedModelInfo> {
        let default_model = self
            .inner
            .registry
            .lock()
            .await
            .default_model()
            .map(str::to_string);
        let slots = self.inner.slots.lock().await.clone();
        let mut models = Vec::new();
        for (id, slot) in slots {
            let loaded = {
                let state = slot.state.lock().await;
                match &*state {
                    EngineSlotState::Loaded {
                        engine,
                        mtp_disabled_for_memory,
                        ..
                    } => Some((engine.clone(), *mtp_disabled_for_memory)),
                    _ => None,
                }
            };
            let Some((engine, mtp_disabled_for_memory)) = loaded else {
                continue;
            };
            let health = engine.loaded_health();
            let usage = engine.runtime_usage_snapshot();
            let decision_metrics = match &health {
                LoadedEngineHealth::Decision { metrics, .. } => Some(*metrics),
                _ => None,
            };
            let embedding_metrics = match &health {
                LoadedEngineHealth::Embedding { metrics, .. } => Some(*metrics),
                _ => None,
            };
            let active_kv_offload = match &health {
                LoadedEngineHealth::Causal(snapshot) if snapshot.active_kv_offload.enabled => {
                    Some(snapshot.active_kv_offload.clone())
                }
                LoadedEngineHealth::Causal(_)
                | LoadedEngineHealth::DiffusionGemma { .. }
                | LoadedEngineHealth::ImageGeneration { .. }
                | LoadedEngineHealth::Audio { .. }
                | LoadedEngineHealth::Decision { .. }
                | LoadedEngineHealth::Embedding { .. } => None,
            };
            let (scheduler, active_requests, queued_requests, queue_capacity) = match &health {
                LoadedEngineHealth::Causal(snapshot) => (
                    Some("continuous_batching"),
                    snapshot.scheduler.b_active,
                    snapshot.scheduler.b_queued,
                    snapshot.scheduler.queue_max,
                ),
                LoadedEngineHealth::DiffusionGemma {
                    scheduler,
                    active_requests,
                    queued_requests,
                    queue_capacity,
                }
                | LoadedEngineHealth::ImageGeneration {
                    scheduler,
                    active_requests,
                    queued_requests,
                    queue_capacity,
                }
                | LoadedEngineHealth::Audio {
                    scheduler,
                    active_requests,
                    queued_requests,
                    queue_capacity,
                }
                | LoadedEngineHealth::Embedding {
                    scheduler,
                    active_requests,
                    queued_requests,
                    queue_capacity,
                    ..
                }
                | LoadedEngineHealth::Decision {
                    scheduler,
                    active_requests,
                    queued_requests,
                    queue_capacity,
                    ..
                } => (
                    Some(*scheduler),
                    *active_requests,
                    *queued_requests,
                    *queue_capacity,
                ),
            };
            models.push(EngineLoadedModelInfo {
                paging: match &health {
                    LoadedEngineHealth::Causal(s) => s.paging.clone(),
                    _ => None,
                },
                ane: health::AneModelHealth::for_model(slot.ane_model),
                decision: slot.model.decision,
                decision_metrics,
                embedding_metrics,
                id: id.clone(),
                path: slot.model.path.to_string_lossy().into_owned(),
                architecture: engine.architecture().to_string(),
                capabilities: slot.model.capabilities.clone(),
                runtime_state: EngineRuntimeState::Loaded,
                scheduler,
                active_requests,
                queued_requests,
                queue_capacity,
                usage,
                active_kv_offload,
                is_default: self.inner.primary.is_none()
                    && default_model.as_deref() == Some(id.as_str()),
                max_position_embeddings: health.max_position_embeddings(),
                pinned: slot.is_pinned(),
                mtp_disabled_for_memory,
                mtp_model_dir: slot
                    .model
                    .mtp
                    .as_ref()
                    .map(|mtp| mtp.model_dir.to_string_lossy().into_owned()),
                mtp_draft_tokens: slot.model.mtp.as_ref().and_then(|mtp| mtp.draft_tokens),
                prompt_lookup: slot.model.prompt_lookup,
                native_output_dialect: engine.native_output_dialect(),
                scheduler_profile: slot.model.scheduler_profile_kind,
                ngram_table: *slot
                    .ngram_table
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                kv_precision: *slot
                    .kv_precision
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                sequence_limit: *slot
                    .sequence_limit
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            });
        }
        models.sort_by(|a, b| a.id.cmp(&b.id));
        models
    }

    pub async fn loaded_causal_health_snapshots(&self) -> Vec<health::HealthSnapshot> {
        let slots = self.inner.slots.lock().await.clone();
        let mut snapshots = Vec::new();
        for slot in slots.values() {
            let loaded = {
                let state = slot.state.lock().await;
                match &*state {
                    EngineSlotState::Loaded { engine, .. } => Some(engine.clone()),
                    _ => None,
                }
            };
            let Some(engine) = loaded else {
                continue;
            };
            if let LoadedEngineHealth::Causal(snapshot) = engine.loaded_health() {
                snapshots.push(*snapshot);
            }
        }
        snapshots
    }

    pub async fn clear_shared_prompt_lookup(
        &self,
        requested: Option<&str>,
    ) -> Result<(usize, usize)> {
        let requested_id = match requested {
            Some(requested) => Some(
                self.inner
                    .registry
                    .lock()
                    .await
                    .resolve_model_id(Some(requested))?
                    .to_string(),
            ),
            None => None,
        };
        let slots = self.inner.slots.lock().await.clone();
        let mut engines = Vec::new();
        for (id, slot) in slots {
            if requested_id
                .as_deref()
                .is_some_and(|requested| requested != id)
            {
                continue;
            }
            let engine = {
                let state = slot.state.lock().await;
                match &*state {
                    EngineSlotState::Loaded { engine, .. } => Some(engine.clone()),
                    _ => None,
                }
            };
            if let Some(engine) = engine {
                engines.push(engine);
            }
        }
        if requested_id.is_some() && engines.is_empty() {
            bail!(
                "engine model `{}` is not loaded",
                requested_id.as_deref().unwrap_or_default()
            );
        }
        let mut cleared_entries = 0_usize;
        for engine in &engines {
            cleared_entries =
                cleared_entries.saturating_add(engine.clear_shared_prompt_lookup().await?);
        }
        Ok((engines.len(), cleared_entries))
    }

    pub async fn model_snapshots(&self) -> Vec<EngineModelSnapshot> {
        let mut data = Vec::new();
        let models = self.inner.registry.lock().await.servable_models_owned();
        for model in models {
            let slot = {
                let slots = self.inner.slots.lock().await;
                slots.get(&model.id).cloned()
            };
            let (snapshot, context_window, default_max_output_tokens) = match slot {
                Some(slot) => {
                    let state = slot.state.lock().await;
                    let context_window = match &*state {
                        EngineSlotState::Loaded { engine, .. } => engine.context_window(),
                        _ => slot.configured_context_window,
                    };
                    (
                        state.runtime_snapshot(),
                        context_window,
                        slot.model.default_max_output_tokens,
                    )
                }
                None => (
                    EngineSlotRuntimeSnapshot {
                        state: EngineRuntimeState::Missing,
                        unload_reason: None,
                        last_error: Some("engine slot missing".to_string()),
                        changed_unix_ms: None,
                        load_started_unix_ms: None,
                        loaded_unix_ms: None,
                        last_used_unix_ms: None,
                        failed_unix_ms: None,
                        load_attempts: 0,
                        request_count: 0,
                    },
                    None,
                    None,
                ),
            };
            data.push(EngineModelSnapshot {
                id: model.id.clone(),
                context_window,
                // Causal serving has no independent output-only cap in model
                // metadata. Publish the deployment default when configured,
                // otherwise a conservative budget that leaves input room.
                max_output_tokens: super::model_capacity::advertised_max_output_tokens(
                    context_window,
                    default_max_output_tokens,
                ),
                load_policy: model.load_policy,
                state: snapshot.state,
                unload_reason: snapshot.unload_reason,
                last_error: snapshot.last_error,
                changed_unix_ms: snapshot.changed_unix_ms,
                load_started_unix_ms: snapshot.load_started_unix_ms,
                loaded_unix_ms: snapshot.loaded_unix_ms,
                last_used_unix_ms: snapshot.last_used_unix_ms,
                failed_unix_ms: snapshot.failed_unix_ms,
                load_attempts: snapshot.load_attempts,
                request_count: snapshot.request_count,
            });
        }
        data
    }

    pub async fn health_snapshot(&self) -> EnginePoolHealth {
        let mut models = Vec::new();
        let registry = self.inner.registry.lock().await;
        let default_model = registry.default_model().map(str::to_string);
        let max_loaded_models = registry.max_loaded_models();
        let registry_models = registry.models().to_vec();
        drop(registry);
        for model in registry_models {
            let slot = {
                let slots = self.inner.slots.lock().await;
                slots.get(&model.id).cloned()
            };
            let Some(slot) = slot else {
                models.push(EngineModelHealth {
                    id: model.id.clone(),
                    load_policy: model.load_policy,
                    pinned: false,
                    state: EngineRuntimeState::Missing,
                    unload_reason: None,
                    last_error: Some("engine slot missing".to_string()),
                    loaded_unix_ms: None,
                    last_used_unix_ms: None,
                    load_started_unix_ms: None,
                    failed_unix_ms: None,
                    load_attempts: 0,
                    request_count: 0,
                    loaded: None,
                });
                continue;
            };
            models.push(slot.health_snapshot().await);
        }
        let loaded_models = models
            .iter()
            .filter(|model| model.state == EngineRuntimeState::Loaded)
            .count();
        let failed_models = models
            .iter()
            .filter(|model| model.state == EngineRuntimeState::Failed)
            .count();
        let process_governor = global_process_memory_governor().sample_process();
        let prefix_store = crate::core::cache::process_async_prefix_store_queue().stats();
        let mut initial_reasons = Vec::new();
        if failed_models > 0 {
            initial_reasons.push(health::HealthDegradedReason::ModelFailed);
        }
        if crate::core::cache::process_async_prefix_store_queue().is_backpressured() {
            initial_reasons.push(health::HealthDegradedReason::PrefixStoreBackpressured);
        }
        let (status, degraded_reasons) =
            health::classify_process_status(&process_governor, initial_reasons);
        EnginePoolHealth {
            ane: health::AneHealth::current(),
            status,
            degraded_reasons,
            mode: "engine_pool",
            default_model,
            max_loaded_models,
            loaded_models,
            models,
            process_governor,
            prefix_store,
            version: env!("CARGO_PKG_VERSION"),
        }
    }
}

/// A controlled telemetry pulse for lifecycle regression, never a real
/// allocation or a production setting. Subsequent native samples remain real.
#[cfg(any(test, feature = "test-support"))]
fn diagnostic_model_load_pressure_pulse() {
    static FIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if std::env::var("IRONMLX_DIAGNOSTIC_MODEL_LOAD_PRESSURE_PULSE").as_deref() != Ok("1")
        || FIRED.swap(true, Ordering::SeqCst)
    {
        return;
    }
    let governor = global_process_memory_governor();
    let before = governor.refresh_process();
    let mut pulse = crate::core::process_memory::native_memory_telemetry();
    let peak = before
        .effective_ceiling_bytes
        .saturating_add(governor.config().emergency_overage_bytes);
    pulse.phys_footprint_bytes = Some(peak);
    pulse.mlx_active_bytes = Some(peak);
    let injected = governor.update(pulse);
    tracing::warn!(native_current_bytes=before.current_usage_bytes,injected_current_bytes=injected.current_usage_bytes,ceiling_bytes=injected.effective_ceiling_bytes,level=?injected.pressure_level,"controlled model-load telemetry pulse; no corresponding native allocation");
}

/// Admission and cache limits retain their hysteresis. Destructive model
/// reclamation stops once a fresh authoritative sample has already crossed
/// the same recovery watermark; a cooling-down grade alone is insufficient.
fn idle_eviction_needed(
    snapshot: crate::core::process_memory::MemoryGovernorSnapshot,
    config: crate::core::process_memory::MemoryGovernorConfig,
) -> bool {
    if snapshot.pressure_level.rank() < PressureLevel::Hard.rank() {
        return false;
    }
    if snapshot.telemetry_degraded || snapshot.effective_ceiling_bytes == 0 {
        return true;
    }
    let observed = snapshot.current_usage_bytes.saturating_add(
        snapshot
            .reserved_bytes
            .saturating_sub(snapshot.model_load_reserved_bytes),
    );
    observed > (snapshot.effective_ceiling_bytes as f64 * config.recovery_ratio) as usize
}

/// Whether the pressure monitor may unload an idle model. Unloading makes
/// room for the other loaded models; the last one has nobody to make room
/// for. It is idle only between two requests of whoever is using it, its
/// next request would load it straight back, and under the same pressure
/// that load may be refused. Only an emergency, with the process already
/// over its ceiling, takes the last model too.
fn pressure_may_evict_idle_engine(level: PressureLevel, loaded_engines: usize) -> bool {
    level == PressureLevel::Emergency || loaded_engines > 1
}

impl EnginePoolInner {
    async fn loaded_engine_count(&self) -> usize {
        let slots = self.slots.lock().await.clone();
        let mut loaded = 0;
        for slot in slots.values() {
            if matches!(&*slot.state.lock().await, EngineSlotState::Loaded { .. }) {
                loaded += 1;
            }
        }
        loaded
    }

    async fn plan_flash(
        &self,
        request: &super::flash_load::FlashPlanRequest<'_>,
        tracker: &LoadTracker,
    ) -> Result<super::flash_load::FlashPlan> {
        #[cfg(test)]
        if let Some(bytes) = self
            .test_load_hook()
            .and_then(|hook| hook.flash_budget_bytes.get().copied())
        {
            return request.inspect(bytes.saturating_sub(request.minimum_occupied));
        }
        let mut admission = request.admission();
        loop {
            match admission.poll() {
                super::flash_load::AdmissionStep::Done(plan) => return *plan,
                super::flash_load::AdmissionStep::Wait(delay) => {
                    tracker.checkpoint()?;
                    tokio::time::sleep(delay).await;
                }
            }
        }
    }

    /// Optimistic bound for deciding whether eviction is useful. Never use
    /// this estimate to admit a load; recompute from telemetry after release.
    async fn budget_after_idle_reclaim(
        &self,
        target_id: &str,
        planned_occupied: usize,
    ) -> Option<(usize, Option<usize>)> {
        let mut reclaimable = 0usize;
        let mut protected_weights = self
            .primary
            .as_ref()
            .map_or(0, |primary| primary.weight_bytes);
        let slots = self.slots.lock().await.clone();
        for (id, slot) in slots {
            if id == target_id {
                continue;
            }
            let state = slot.state.lock().await;
            if let EngineSlotState::Loaded { engine, .. } = &*state {
                if slot.can_evict(engine) {
                    reclaimable = reclaimable.saturating_add(
                        slot.flash_peak_bytes(engine)
                            .unwrap_or_else(|| engine.model_weight_bytes()),
                    );
                } else {
                    protected_weights = protected_weights.saturating_add(slot.weight_bytes(engine));
                }
            }
        }
        if reclaimable == 0 {
            return None;
        }
        let limits = self.runtime.memory_limits;
        let occupied = planned_occupied.saturating_sub(reclaimable);
        Some((
            self.machine_budget().saturating_sub(occupied),
            limits
                .model_memory_limit_bytes
                .map(|n| n.saturating_sub(protected_weights)),
        ))
    }

    /// What this machine and the launch's total limit admit with nothing
    /// occupied.
    fn machine_budget(&self) -> usize {
        #[cfg(test)]
        if let Some(bytes) = self
            .test_load_hook()
            .and_then(|hook| hook.flash_budget_bytes.get().copied())
        {
            return bytes;
        }
        super::flash_load::machine_budget(self.runtime.memory_limits.total_memory_limit_bytes)
    }

    fn memory_beside(&self, planned_occupied: usize) -> Result<super::flash_load::MemoryBeside> {
        #[cfg(test)]
        if let Some(machine_room) = self
            .test_load_hook()
            .and_then(|hook| hook.machine_rooms.lock().unwrap().pop_front())
        {
            return Ok(super::flash_load::MemoryBeside {
                occupied: planned_occupied,
                machine_room,
            });
        }
        super::flash_load::memory_beside(planned_occupied)
    }

    async fn ensure_capacity_for(
        &self,
        model: &EngineModelConfig,
        tracker: &LoadTracker,
    ) -> Result<(
        Option<MemoryReservation>,
        Option<super::flash_load::FlashPlan>,
    )> {
        let target_id = model.id.as_str();
        run_load_section(settle_released_memory);
        let (pool_has_flash, mut planned_occupied) =
            self.planned_memory_envelope_excluding(target_id).await;
        let (model_limit, total_limit) = self.flash_plan_limits(target_id).await;
        // Why no plan was found under the launch's limits; the checks below
        // then refuse by the limit that `flash_plan` exceeds.
        let mut over_limits = None;
        let mut flash_request = None;
        let mut flash_plan = if super::flash_load::is_flash(&model.path).unwrap_or(false) {
            let cfg = model
                .scheduler_runtime_profile
                .as_ref()
                .context("Flash scheduler profile missing")?
                .config;
            let mut request = super::flash_load::FlashPlanRequest {
                path: &model.path,
                batch: cfg.b_max,
                cap: cfg.max_cache_cap,
                chunk: cfg.prefill_chunk_size,
                draft_bytes: flash_mtp_bytes(model)?,
                weight_limit: model_limit,
                total_limit,
                minimum_occupied: planned_occupied,
                active: &self.runtime.active_kv_offload,
                storage: model.storage(),
            };
            let planned = loop {
                tracker.checkpoint()?;
                let result = self.plan_flash(&request, tracker).await;
                let Err(error) = &result else { break result };
                // Planning runs before the governor can reclaim idle engines.
                // Do not displace a model for malformed weights or a target
                // that still cannot fit after reclaiming every eligible slot.
                if !error.is::<ironmlx_lm::core::residency::InsufficientMemory>() {
                    break result;
                }
                let Some((budget, weights)) = self
                    .budget_after_idle_reclaim(target_id, planned_occupied)
                    .await
                else {
                    break result;
                };
                if request.inspect_under(budget, weights).is_err() {
                    break result;
                }
                tracker.checkpoint()?;
                if !self.evict_lru_idle_engine(target_id).await? {
                    break result;
                }
                // The load gate serializes loads. Each pass removes one slot.
                (_, planned_occupied) = self.planned_memory_envelope_excluding(target_id).await;
                request.minimum_occupied = planned_occupied;
                (request.weight_limit, _) = self.flash_plan_limits(target_id).await;
            };
            #[cfg(test)]
            if self
                .test_load_hook()
                .is_some_and(|hook| hook.flash_budget_bytes.get().is_some())
            {
                return Ok((None, Some(planned?)));
            }
            let plan = match planned {
                Ok(plan) => plan,
                // No plan fits under the launch's limits, with request KV on
                // the SSD or without: the load is refused below by the limit
                // the plan it would otherwise take exceeds.
                Err(error) if model_limit.is_some() || total_limit.is_some() => {
                    match request.inspect_past_refusing_limit() {
                        Ok(plan) => {
                            over_limits = Some(error);
                            plan
                        }
                        Err(_) => return Err(error),
                    }
                }
                Err(error) => return Err(error),
            };
            flash_request = Some(request);
            Some(plan)
        } else {
            None
        };
        // The model limit counts weights, everything else the whole load. Only
        // a Flash plan knows its request state ahead of time.
        let (mut limited_weight_bytes, mut estimated_bytes) = match &flash_plan {
            Some(plan) => {
                let planned = PlannedMemory::of(plan);
                (planned.weight_bytes, planned.peak_bytes)
            }
            None => {
                let weights = estimated_engine_weight_bytes(model)?;
                (weights, weights)
            }
        };
        let limits = &self.runtime.memory_limits;
        let adaptive = flash_plan.is_some();
        // Set once an idle engine was unloaded for this fixed-size load.
        let mut recovery: Option<super::flash_load::RecoveryWait> = None;
        // What a refused Flash load is up against: it could run in less, so
        // what the others hold is part of the reason.
        let total_in_use = if planned_occupied > 0
            && (over_limits.is_some() || (pool_has_flash && !adaptive))
        {
            let mut beside = self.memory_beside(planned_occupied)?;
            // Also allow the reverse switch: a fixed-size engine may need
            // space promised to a previous Flash engine's expert cache, on
            // the machine or under the launch's limits.
            if !adaptive {
                loop {
                    let over_machine = estimated_bytes > beside.machine_room;
                    let over_total = limits.total_memory_limit_bytes.is_some_and(|limit| {
                        estimated_bytes.saturating_add(beside.occupied) > limit
                    });
                    let over_weights = match limits.model_memory_limit_bytes {
                        Some(limit) => {
                            let loaded = self.loaded_model_weight_bytes_excluding(target_id).await;
                            limited_weight_bytes.saturating_add(loaded) > limit
                        }
                        None => false,
                    };
                    if !over_machine && !over_total && !over_weights {
                        break;
                    }
                    tracker.checkpoint()?;
                    // The system takes a second or so to take back what an
                    // unloaded engine held. While that would be enough, wait
                    // for it instead of refusing or unloading another engine.
                    if let Some(wait) = recovery.as_mut().filter(|_| !over_weights) {
                        let room = beside.machine_room.min(
                            limits
                                .total_memory_limit_bytes
                                .unwrap_or(usize::MAX)
                                .saturating_sub(beside.occupied),
                        );
                        if estimated_bytes <= self.machine_budget().saturating_sub(planned_occupied)
                            && wait.observe(
                                room,
                                super::flash_load::ADMISSION_PATIENCE_REJECTED,
                                std::time::Instant::now(),
                            ) == super::flash_load::WaitVerdict::Continue
                        {
                            tokio::time::sleep(super::flash_load::ADMISSION_POLL).await;
                            beside = self.memory_beside(planned_occupied)?;
                            continue;
                        }
                    }
                    let fits = self
                        .budget_after_idle_reclaim(target_id, planned_occupied)
                        .await
                        .is_some_and(|(room, weights)| {
                            estimated_bytes <= room
                                && weights.is_none_or(|limit| estimated_bytes <= limit)
                        });
                    if !fits || !self.evict_lru_idle_engine(target_id).await? {
                        if !over_machine {
                            // The checks below name the limit that refuses it.
                            break;
                        }
                        return Err(ironmlx_lm::core::residency::InsufficientMemory(format!(
                        "model load `{target_id}` does not fit beside the loaded models: needed={estimated_bytes}, available={}, occupied={}",
                        beside.machine_room, beside.occupied
                    )).into());
                    }
                    (_, planned_occupied) = self.planned_memory_envelope_excluding(target_id).await;
                    beside = self.memory_beside(planned_occupied)?;
                    recovery = Some(super::flash_load::RecoveryWait::new(
                        0,
                        std::time::Instant::now(),
                    ));
                }
            }
            beside.occupied
        } else {
            0
        };
        let weights_in_use = if over_limits.is_some() {
            self.loaded_model_weight_bytes_excluding(target_id).await
        } else {
            0
        };
        // A target that cannot fit by itself must not evict existing models
        // while attempting to reclaim capacity for an impossible load.
        limits.check_model_memory_limit(
            target_id,
            MemoryDemand {
                needed_bytes: limited_weight_bytes,
                in_use_bytes: weights_in_use,
                adaptive,
            },
        )?;
        limits.check_total_memory_limit(
            target_id,
            MemoryDemand {
                needed_bytes: estimated_bytes,
                in_use_bytes: total_in_use,
                adaptive,
            },
        )?;
        // Refused for the little that the process holds beside its models.
        if let Some(error) = over_limits {
            let occupied = super::flash_load::memory_beside(planned_occupied)?.occupied;
            limits.check_total_memory_limit(
                target_id,
                MemoryDemand {
                    needed_bytes: estimated_bytes,
                    in_use_bytes: occupied,
                    adaptive,
                },
            )?;
            return Err(error);
        }
        let governor = global_process_memory_governor();
        let first_snapshot = governor.sample_process();
        let mut first_reservation = if first_snapshot.pressure_level == PressureLevel::Normal {
            governor.try_reserve_model_load(estimated_bytes)
        } else {
            Err(
                crate::core::process_memory::MemoryReservationError::Pressure {
                    purpose: "model_load",
                    level: first_snapshot.pressure_level,
                },
            )
        };
        // An expert cache can fill the budget to the byte. Reserve first on
        // retry, so inspecting the checkpoint again cannot race the budget.
        if let (
            Some(request),
            Err(super::process_memory::MemoryReservationError::InsufficientHeadroom { .. }),
        ) = (flash_request, &first_reservation)
        {
            tracker.checkpoint()?;
            if let Some(reservation) = governor.reserve_model_load_up_to(estimated_bytes) {
                // Only a smaller cache is taken at once. A plan that gives up
                // more waits for memory below, as admission does.
                let smaller = request.inspect(reservation.bytes()).ok().filter(|smaller| {
                    flash_plan
                        .as_ref()
                        .is_some_and(|plan| smaller.keeps_capability_of(plan))
                });
                if let Some(smaller) = smaller {
                    let planned = PlannedMemory::of(&smaller);
                    anyhow::ensure!(
                        planned.peak_bytes <= reservation.bytes(),
                        "Flash plan exceeds its reservation"
                    );
                    tracing::info!(
                        model = target_id,
                        original = estimated_bytes,
                        revised = planned.peak_bytes,
                        "replanned Flash cache for reservation headroom"
                    );
                    first_reservation = Ok(reservation);
                    limited_weight_bytes = planned.weight_bytes;
                    estimated_bytes = planned.peak_bytes;
                    flash_plan = Some(smaller);
                }
            }
        }
        let memory_reservation = match first_reservation {
            Ok(reservation) => Some(reservation),
            Err(first_error) => {
                // One reclaim/retry attempt. Every action is idempotent:
                // clearing an empty MLX cache is a no-op, the prefix cache
                // gives up only what is still missing, and idle eviction
                // rechecks ownership while holding the slot lock.
                mlx::transforms::clear_cache();
                let needed_bytes = governor.reservation_shortfall(
                    &governor.refresh_process(),
                    estimated_bytes,
                    crate::core::process_memory::ReservationNeed::Admission,
                );
                let reclaimed =
                    crate::core::cache::reclaim_process_prefix_lru_bytes(needed_bytes, None)?;
                if reclaimed.bytes > 0 {
                    mlx::transforms::clear_cache();
                    // The release takes a few samples to show.
                    governor.refresh_after_release(&mut |snapshot| {
                        snapshot.pressure_level == PressureLevel::Normal
                    });
                    tracing::info!(
                        model = target_id,
                        needed_bytes,
                        reclaimed_bytes = reclaimed.bytes,
                        "hot prefix cache made room for a model load"
                    );
                }
                let evicted = self.evict_lru_idle_engine(target_id).await?;
                let retry_snapshot = governor.refresh_process();
                if retry_snapshot.pressure_level != PressureLevel::Normal {
                    bail!(
                        "process memory governor rejected model load `{target_id}` after one reclaim retry: first={first_error}; pressure={:?}",
                        retry_snapshot.pressure_level
                    );
                }
                let room = |snapshot: &super::process_memory::MemoryGovernorSnapshot| {
                    snapshot
                        .effective_ceiling_bytes
                        .saturating_sub(snapshot.current_usage_bytes)
                };
                // A just-unloaded engine's footprint keeps falling for a
                // moment after its buffers are released.
                let waits = flash_plan.is_some() || evicted || recovery.is_some();
                let mut wait = waits.then(|| {
                    super::flash_load::RecoveryWait::new(
                        room(&retry_snapshot),
                        std::time::Instant::now(),
                    )
                });
                loop {
                    let retry_error = match governor.try_reserve_model_load(estimated_bytes) {
                        Ok(reservation) => break Some(reservation),
                        Err(error) => error,
                    };
                    let Some(wait) = wait.as_mut() else {
                        bail!(
                            "process memory governor rejected model load `{target_id}` after one reclaim retry: first={first_error}; retry={retry_error}"
                        )
                    };
                    tracing::debug!(%retry_error, "model load waiting for its memory reservation");
                    tracker.checkpoint()?;
                    tokio::time::sleep(super::flash_load::ADMISSION_POLL).await;
                    let snapshot = governor.refresh_process();
                    let verdict = wait.observe(
                        room(&snapshot),
                        super::flash_load::ADMISSION_PATIENCE_REJECTED,
                        std::time::Instant::now(),
                    );
                    if snapshot.pressure_level != PressureLevel::Normal
                        || verdict == super::flash_load::WaitVerdict::Expired
                    {
                        return Err(anyhow::Error::new(retry_error).context(format!(
                            "process memory governor rejected model load `{target_id}` while waiting for memory to recover: first={first_error}; pressure={:?}",
                            snapshot.pressure_level
                        )));
                    }
                }
            }
        };
        let max_loaded_models = self.registry.lock().await.max_loaded_models();
        if let Some(max_loaded_models) = max_loaded_models {
            let loaded_count = self.loaded_count().await;
            match decide_engine_pool_capacity(self.capacity_policy, max_loaded_models, loaded_count)
            {
                EnginePoolCapacityDecision::Continue => {}
                EnginePoolCapacityDecision::Reject => {
                    bail!(
                        "engine pool capacity reached: max_loaded_models={max_loaded_models}, unload an existing model before loading `{target_id}`"
                    );
                }
                EnginePoolCapacityDecision::TryEvictLruIdle => {
                    if !self.evict_lru_idle_engine(target_id).await? {
                        bail!(
                            "engine pool capacity reached: max_loaded_models={max_loaded_models}, no idle lazy engine can be evicted"
                        );
                    }
                }
            }
        }

        // Reject known oversize loads before constructing MLX arrays. The
        // post-load check remains necessary for transformations whose live
        // allocation differs from the on-disk weight estimate.
        limits.check_model_memory_limit(
            target_id,
            MemoryDemand {
                needed_bytes: limited_weight_bytes,
                in_use_bytes: self.loaded_model_weight_bytes_excluding(target_id).await,
                adaptive,
            },
        )?;
        limits.check_total_memory_limit(
            target_id,
            MemoryDemand {
                needed_bytes: estimated_bytes,
                in_use_bytes: mlx::memory::snapshot().active_bytes,
                adaptive,
            },
        )?;
        Ok((memory_reservation, flash_plan))
    }

    /// The primary model stays the default whatever the pool holds.
    fn publish_default_model(&self, registry: &EngineRegistry) {
        if self.primary.is_none() {
            self.metrics.set_default_model(registry.default_model());
        }
    }

    async fn loaded_count(&self) -> usize {
        let mut loaded = usize::from(self.primary.is_some());
        let slots = self.slots.lock().await;
        for slot in slots.values() {
            if matches!(
                &*slot.state.lock().await,
                EngineSlotState::Loaded { .. } | EngineSlotState::Draining { .. }
            ) {
                loaded += 1;
            }
        }
        loaded
    }

    async fn check_memory_limits_after_load(
        &self,
        target_id: &str,
        engine: &EngineVariant,
        planned: Option<PlannedMemory>,
    ) -> Result<()> {
        let weight_bytes = planned.map_or(engine.model_weight_bytes(), |p| p.weight_bytes);
        let adaptive = planned.is_some();
        self.runtime.memory_limits.check_model_memory_limit(
            target_id,
            MemoryDemand {
                needed_bytes: weight_bytes,
                in_use_bytes: self.loaded_model_weight_bytes_excluding(target_id).await,
                adaptive,
            },
        )?;
        let active_bytes = mlx::memory::snapshot().active_bytes;
        let needed_bytes = weight_bytes.min(active_bytes);
        self.runtime.memory_limits.check_total_memory_limit(
            target_id,
            MemoryDemand {
                needed_bytes,
                in_use_bytes: active_bytes - needed_bytes,
                adaptive,
            },
        )?;
        Ok(())
    }

    async fn planned_memory_envelope_excluding(&self, exclude_id: &str) -> (bool, usize) {
        let slots = self.slots.lock().await.clone();
        let mut has_flash = false;
        let mut total = 0usize;
        for (id, slot) in slots {
            if id == exclude_id {
                continue;
            }
            let state = slot.state.lock().await;
            match &*state {
                EngineSlotState::Loaded { engine, .. } => {
                    if let Some(peak) = slot.flash_peak_bytes(engine) {
                        has_flash = true;
                        total = total.saturating_add(peak);
                    } else {
                        total = total.saturating_add(engine.model_weight_bytes());
                    }
                }
                EngineSlotState::Draining {
                    flash_peak_bytes, ..
                } if *flash_peak_bytes > 0 && slot.active_requests.load(Ordering::SeqCst) > 0 => {
                    has_flash = true;
                    total = total.saturating_add(*flash_peak_bytes);
                }
                _ => {}
            }
        }
        (has_flash, total)
    }

    /// The limits a Flash load plans under, as its admission checks them:
    /// the model limit less the models already loaded, and the total limit,
    /// which the planner measures against everything in memory.
    async fn flash_plan_limits(&self, target_id: &str) -> (Option<usize>, Option<usize>) {
        let limits = &self.runtime.memory_limits;
        let model_limit = match limits.model_memory_limit_bytes {
            Some(limit) => Some(
                limit.saturating_sub(self.loaded_model_weight_bytes_excluding(target_id).await),
            ),
            None => None,
        };
        (model_limit, limits.total_memory_limit_bytes)
    }

    async fn loaded_model_weight_bytes_excluding(&self, exclude_id: &str) -> usize {
        let slots_snapshot = self.slots.lock().await.clone();
        let mut total = self
            .primary
            .as_ref()
            .map_or(0, |primary| primary.weight_bytes);
        for (id, slot) in slots_snapshot {
            if id == exclude_id {
                continue;
            }
            if let EngineSlotState::Loaded { engine, .. } = &*slot.state.lock().await {
                total = total.saturating_add(slot.weight_bytes(engine));
            }
        }
        total
    }

    async fn evict_lru_idle_engine(&self, target_id: &str) -> Result<bool> {
        let mut candidates = Vec::new();
        let slots_snapshot = self.slots.lock().await.clone();
        for (id, slot) in &slots_snapshot {
            if id == target_id {
                continue;
            }
            let guard = slot.state.lock().await;
            let EngineSlotState::Loaded {
                engine,
                last_used_unix_ms,
                ..
            } = &*guard
            else {
                continue;
            };
            if slot.can_evict(engine) {
                candidates.push(EvictionCandidate {
                    id: id.clone(),
                    last_used_unix_ms: slot.idle_since(*last_used_unix_ms),
                });
            }
        }

        let Some(evict_id) = select_lru_eviction_candidate(candidates) else {
            return Ok(false);
        };
        let Some(slot) = self.slots.lock().await.get(&evict_id).cloned() else {
            return Ok(false);
        };
        let mut guard = slot.state.lock().await;
        let load_attempts = guard.load_attempts();
        let EngineSlotState::Loaded { engine, .. } = &*guard else {
            return Ok(false);
        };
        if !slot.can_evict(engine) {
            return Ok(false);
        }
        tracing::info!(
            model = %evict_id,
            target = target_id,
            active_requests = slot.active_requests.load(Ordering::SeqCst),
            engine_references = Arc::strong_count(engine),
            pinned = slot.is_pinned(),
            "memory eviction candidate rechecked under slot lock"
        );
        let previous = std::mem::replace(
            &mut *guard,
            EngineSlotState::Unloaded {
                reason: EngineUnloadReason::Evicted,
                last_error: None,
                changed_unix_ms: unix_time_ms(),
                load_attempts,
            },
        );
        slot.publish_metrics_state(&guard);
        drop(guard);
        slot.notify.notify_waiters();
        // The target plans with what is free now. Writes still queued for the
        // evicted model would hold their buffers through that plan.
        crate::core::cache::cancel_process_async_prefix_store_model(&evict_id);
        release_engine(previous, evict_id.clone()).await;
        tracing::info!(
            "ironmlx EnginePool evicted idle model id={} for target={}",
            evict_id,
            target_id
        );
        Ok(true)
    }
}

/// Drop a slot's loaded state and wait for its memory to come back, so the
/// next load plans with it.
async fn release_engine(loaded: EngineSlotState, model_id: String) {
    if let Err(error) = tokio::task::spawn_blocking(move || {
        drop(loaded);
        crate::core::cache::settle_process_async_prefix_store_model(&model_id);
        mlx::transforms::clear_cache();
        global_process_memory_governor().refresh_after_unload(&mut |_| false);
    })
    .await
    {
        tracing::warn!(%error, "could not wait for the engine's buffers to be released");
    }
}

impl EngineSlot {
    fn can_evict(&self, engine: &Arc<EngineVariant>) -> bool {
        self.model.load_policy != EngineLoadPolicy::Preload
            && !self.is_pinned()
            && self.active_requests.load(Ordering::SeqCst) == 0
            && Arc::strong_count(engine) == 1
    }

    fn planned_memory(&self) -> Option<PlannedMemory> {
        *self
            .planned_memory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The weights `engine`, loaded in this slot, counts for in the model limit.
    fn weight_bytes(&self, engine: &EngineVariant) -> usize {
        self.planned_memory()
            .map_or_else(|| engine.model_weight_bytes(), |p| p.weight_bytes)
    }

    /// All the memory a Flash engine loaded in this slot may grow to.
    fn flash_peak_bytes(&self, engine: &EngineVariant) -> Option<usize> {
        self.planned_memory()
            .map(|p| p.peak_bytes)
            .or_else(|| engine.flash_peak_bytes())
    }

    /// The replacement is registered and the old slot is detached. Move a
    /// Qwen4 engine across a sampling-only change. Otherwise release its
    /// weights before the planner takes a fresh process memory sample.
    async fn prepare_replacement<'a>(
        &self,
        old: &'a Arc<EngineSlot>,
        tracker: &LoadTracker,
        settler: &mut SlotLoadSettler,
    ) -> Result<Replacement<'a>> {
        let mut state = old.state.lock().await;
        let EngineSlotState::Loaded {
            engine,
            snapshot_use_lease,
            load_attempts,
            ..
        } = &mut *state
        else {
            return Ok(Replacement::Load);
        };
        if !matches!(engine.as_ref(), EngineVariant::Qwen4Moe(_)) {
            return Ok(Replacement::Load);
        }
        anyhow::ensure!(
            old.active_requests.load(Ordering::SeqCst) == 0 && engine.pending_requests() == 0,
            "cannot replace a Qwen4 model with active requests"
        );
        tracker.checkpoint()?;
        if only_sampling_changed(&old.model, &self.model) {
            tracker.begin_finishing(LoadStage::StartingEngine)?;
            let EngineVariant::Qwen4Moe(runtime) = Arc::make_mut(engine) else {
                unreachable!()
            };
            runtime.sampling_defaults = self.model.sampling_defaults;
            let lease = EngineLease::new(
                engine.clone(),
                self.model.default_max_output_tokens,
                None,
                snapshot_use_lease.clone(),
            );
            self.last_released_unix_ms.store(
                old.last_released_unix_ms.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
            *self
                .ngram_table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = *old
                .ngram_table
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *self
                .kv_precision
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = *old
                .kv_precision
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *self
                .sequence_limit
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = *old
                .sequence_limit
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut next = self.state.lock().await;
            std::mem::swap(&mut *state, &mut *next);
            self.publish_metrics_state(&next);
            settler.publish(SlotLoadOutcome::Loaded);
            tracing::info!(model = %self.model.id, "updated Qwen4 sampling defaults in place");
            return Ok(Replacement::Reuse(lease));
        }
        let snapshot = snapshot_use_lease.clone();
        let unloaded = EngineSlotState::Unloaded {
            reason: EngineUnloadReason::Manual,
            load_attempts: *load_attempts,
            last_error: None,
            changed_unix_ms: unix_time_ms(),
        };
        let previous_state = std::mem::replace(&mut *state, unloaded);
        drop(state);
        let id = old.model.id.clone();
        release_engine(previous_state, id).await;
        Ok(Replacement::Rebuild {
            previous: old,
            _snapshot: snapshot,
        })
    }

    /// Release a loaded engine whose checkpoint files changed: every request
    /// it still took would fail, until someone loads the model again. The
    /// caller, holding the slot state, then loads it like an unloaded model.
    /// An engine with requests in progress is left to them.
    async fn release_changed_files(&self, state: &mut EngineSlotState) {
        let EngineSlotState::Loaded {
            engine,
            load_attempts,
            ..
        } = &*state
        else {
            return;
        };
        if self.active_requests.load(Ordering::SeqCst) > 0
            || engine.pending_requests() > 0
            || !engine.checkpoint_files_changed()
        {
            return;
        }
        tracing::warn!(model = %self.model.id, "the model's files changed after it was loaded; loading it again");
        let unloaded = EngineSlotState::Unloaded {
            reason: EngineUnloadReason::FilesChanged,
            last_error: None,
            changed_unix_ms: unix_time_ms(),
            load_attempts: *load_attempts,
        };
        self.files_changed.store(true, Ordering::SeqCst);
        let previous = std::mem::replace(state, unloaded);
        self.publish_metrics_state(state);
        release_engine(previous, self.model.id.clone()).await;
        self.notify.notify_waiters();
    }

    /// Says that a failed load followed a change of the model's files, unless
    /// `error` has a known reason of its own, such as a lack of memory.
    fn explain_changed_files(&self, error: anyhow::Error) -> anyhow::Error {
        if self.files_changed.load(Ordering::SeqCst) && classify_load_error(&error).code.is_none() {
            error.context(super::load_error::ChangedFilesUnusable)
        } else {
            error
        }
    }

    /// The public load remains pending until the old configuration is
    /// serving again. Cancellation of the replacement must not cancel recovery.
    async fn reload_previous(self: &Arc<Self>, pool: &EnginePoolInner) -> Result<()> {
        let recovery = LoadRegistry::new().begin(LoadBegin {
            load_id: None,
            model: self.model.id.clone(),
            variant: load_variant(&self.model),
            kind: LoadKind::Reload,
            trigger: LoadTriggerKind::Admin,
            config_fingerprint: engine_model_config_fingerprint(&self.model),
            warning: None,
        });
        let result = self
            .load_under_gate(
                pool,
                &recovery.tracker(),
                SlotLoadSettler {
                    slot: self.clone(),
                    outcome: None,
                },
                EngineLoadTrigger::Control,
            )
            .await;
        match result {
            Ok(_) => {
                recovery.finish_loaded();
                Ok(())
            }
            Err(error) => {
                recovery.finish_failed(&error);
                Err(error)
            }
        }
    }

    fn new_unloaded(
        model: EngineModelConfig,
        runtime: EngineRuntimeOptions,
        pinned: bool,
        metrics: Arc<RuntimeMetricsHub>,
    ) -> Self {
        Self {
            ane_model: health::ane_model_from_snapshot(&model.path),
            configured_context_window: super::model_capacity::configured_context_window(&model),
            model,
            runtime,
            active_requests: Arc::new(AtomicUsize::new(0)),
            last_released_unix_ms: AtomicU64::new(0),
            pinned: AtomicBool::new(pinned),
            state: Mutex::new(EngineSlotState::Unloaded {
                reason: EngineUnloadReason::Startup,
                last_error: None,
                changed_unix_ms: unix_time_ms(),
                load_attempts: 0,
            }),
            notify: Notify::new(),
            pending_load: std::sync::Mutex::new(None),
            metrics,
            metrics_attached: AtomicBool::new(true),
            ngram_table: std::sync::Mutex::new(None),
            kv_precision: std::sync::Mutex::new(None),
            sequence_limit: std::sync::Mutex::new(None),
            planned_memory: std::sync::Mutex::new(None),
            files_changed: AtomicBool::new(false),
        }
    }

    /// Publish `state`, just assigned to this slot, to the metrics hub. Call
    /// with the slot state locked, so publishes keep the assignment order.
    fn publish_metrics_state(&self, state: &EngineSlotState) {
        if !self.metrics_attached.load(Ordering::SeqCst) {
            return;
        }
        let id = self.model.id.as_str();
        let kind = self.model.capabilities.runtime_kind;
        let mode = (kind == "causal").then_some(if self.model.mtp.is_some() {
            ModelMode::Mtp
        } else {
            ModelMode::Normal
        });
        match state {
            EngineSlotState::Loading { .. } => self.metrics.set_loading(id, kind, mode),
            EngineSlotState::Loaded {
                engine,
                metrics_source,
                last_used_unix_ms,
                mtp_disabled_for_memory,
                ..
            } => {
                let mode = if *mtp_disabled_for_memory {
                    Some(ModelMode::Normal)
                } else {
                    mode
                };
                let kv_precision = *self
                    .kv_precision
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                self.metrics.set_loaded(
                    id,
                    kind,
                    mode,
                    metrics_source.clone(),
                    Some(engine.model_weight_bytes() as u64),
                    kv_precision
                        .map(|report| report.mode.as_str().to_string())
                        .or_else(|| engine.turboquant_format()),
                );
                self.metrics
                    .set_last_used(id, self.idle_since(*last_used_unix_ms));
                self.metrics.set_ttl_unloadable(id, self.ttl_unloadable());
            }
            EngineSlotState::Failed { last_error, .. }
            | EngineSlotState::Unloaded {
                reason: EngineUnloadReason::CapacityRejected,
                last_error: Some(last_error),
                ..
            } => {
                self.metrics.set_failed(id, kind, mode, last_error.clone());
            }
            // Unloaded, cancelled, or a load that ended without a result.
            EngineSlotState::Unloaded { .. } => self.metrics.remove(id),
            // Still serving its in-flight requests: the entry stays loaded.
            EngineSlotState::Draining { .. } => {}
        }
    }

    /// The pool no longer serves the model from this slot. Taken under the
    /// state lock, so a publish already holding it finishes first and none
    /// starts after.
    async fn detach_metrics(&self) {
        let _state = self.state.lock().await;
        self.metrics_attached.store(false, Ordering::SeqCst);
    }

    /// The pool serves the model from this slot again, after a reload that
    /// replaced it failed or was cancelled. A loaded engine is what serves
    /// the model, so it replaces the discarded load's entry; otherwise that
    /// entry (failed with its error, or removed) describes the model.
    async fn attach_metrics(&self) {
        let state = self.state.lock().await;
        self.metrics_attached.store(true, Ordering::SeqCst);
        if matches!(&*state, EngineSlotState::Loaded { .. }) {
            self.publish_metrics_state(&state);
        }
    }

    fn pending_load(&self) -> std::sync::MutexGuard<'_, Option<PendingSlotLoad>> {
        self.pending_load
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn is_pinned(&self) -> bool {
        self.pinned.load(Ordering::SeqCst)
    }

    fn set_pinned(&self, pinned: bool) {
        self.pinned.store(pinned, Ordering::SeqCst);
        if self.metrics_attached.load(Ordering::SeqCst) {
            self.metrics
                .set_ttl_unloadable(&self.model.id, self.ttl_unloadable());
        }
    }

    /// Whether the idle-unload timer may unload this model; mirrors the
    /// skips in `unload_expired_model_ttl_once` / `unload_if_ttl_expired`.
    fn ttl_unloadable(&self) -> bool {
        self.model.load_policy != EngineLoadPolicy::Preload && !self.is_pinned()
    }

    async fn is_loaded_or_loading(&self) -> bool {
        let state = self.state.lock().await;
        matches!(
            &*state,
            EngineSlotState::Loaded { .. }
                | EngineSlotState::Loading { .. }
                | EngineSlotState::Draining { .. }
        ) || self.pending_load().is_some()
    }

    async fn is_loaded(&self) -> bool {
        matches!(&*self.state.lock().await, EngineSlotState::Loaded { .. })
    }

    /// Whether the pool still serves this model from this slot.
    async fn is_current_slot(self: &Arc<Self>, pool: &EnginePoolInner) -> bool {
        pool.slots
            .lock()
            .await
            .get(&self.model.id)
            .is_some_and(|slot| Arc::ptr_eq(slot, self))
    }

    /// Return a lease on the loaded engine, loading it first when needed.
    ///
    /// The load runs in its own task, registered in the pool's load registry
    /// before it queues for the load gate. Callers only wait for its result:
    /// dropping the returned future never cancels a load, and concurrent
    /// callers join the load already running for this slot. While another
    /// load of the same model is registered (a reload swapping slots), this
    /// slot waits for it instead of starting a second one.
    async fn ensure_loaded(
        self: &Arc<Self>,
        pool: &Arc<EnginePoolInner>,
        trigger: EngineLoadTrigger,
        options: EngineLoadOptions,
    ) -> Result<EngineLease> {
        self.lease_or_load(pool, trigger, options, true).await
    }

    /// [`Self::ensure_loaded`]; without `may_start_load` the slot is served
    /// only when loaded or by joining a load, and otherwise answers
    /// [`LoadCancelled`].
    async fn lease_or_load(
        self: &Arc<Self>,
        pool: &Arc<EnginePoolInner>,
        trigger: EngineLoadTrigger,
        options: EngineLoadOptions,
        may_start_load: bool,
    ) -> Result<EngineLease> {
        if self.model.load_policy == EngineLoadPolicy::Disabled {
            bail!("engine model `{}` is disabled", self.model.id);
        }

        enum Next<'a> {
            Wait(tokio::sync::futures::Notified<'a>),
            Join(PendingSlotLoad),
            JoinRegistered(String),
            Started(oneshot::Receiver<Result<EngineLease>>),
        }
        let mut load_id = options.load_id;
        loop {
            let next = {
                let mut state = self.state.lock().await;
                if trigger == EngineLoadTrigger::Request && may_start_load {
                    self.release_changed_files(&mut state).await;
                }
                match &mut *state {
                    EngineSlotState::Loaded {
                        engine,
                        snapshot_use_lease,
                        last_used_unix_ms,
                        request_count,
                        ..
                    } => {
                        let request_slot = if trigger == EngineLoadTrigger::Request {
                            let now = unix_time_ms();
                            *last_used_unix_ms = now;
                            if self.metrics_attached.load(Ordering::SeqCst) {
                                self.metrics.set_last_used(&self.model.id, now);
                            }
                            *request_count = request_count.saturating_add(1);
                            self.active_requests.fetch_add(1, Ordering::SeqCst);
                            Some(self.clone())
                        } else {
                            None
                        };
                        return Ok(EngineLease::new(
                            engine.clone(),
                            self.model.default_max_output_tokens,
                            request_slot,
                            snapshot_use_lease.clone(),
                        ));
                    }
                    EngineSlotState::Draining { .. } => {
                        if self.active_requests.load(Ordering::SeqCst) == 0 {
                            let load_attempts = state.load_attempts();
                            *state = EngineSlotState::Unloaded {
                                reason: EngineUnloadReason::Manual,
                                last_error: None,
                                changed_unix_ms: unix_time_ms(),
                                load_attempts,
                            };
                            self.publish_metrics_state(&state);
                        } else {
                            bail!("engine model `{}` is currently unloading", self.model.id);
                        }
                    }
                    EngineSlotState::Failed {
                        last_error,
                        failure,
                        ..
                    } if trigger == EngineLoadTrigger::Request && self.pending_load().is_none() => {
                        let failed_state =
                            format!("engine model `{}` is in failed state", self.model.id);
                        // Answer like the request that saw the load fail.
                        // The failure travels as `LoadFailed`, so the model
                        // id in the text cannot change its class; an
                        // unclassified one keeps the raw chain as its text.
                        let context = if failure.code.is_some() {
                            format!("{failed_state}: {last_error}")
                        } else {
                            failed_state
                        };
                        return Err(anyhow::Error::from(failure.clone()).context(context));
                    }
                    EngineSlotState::Loading { .. }
                    | EngineSlotState::Unloaded { .. }
                    | EngineSlotState::Failed { .. } => {}
                }
                let mut pending = self.pending_load();
                if let Some(load) = pending.as_ref() {
                    Next::Join(load.clone())
                } else if matches!(&*state, EngineSlotState::Loading { .. }) {
                    Next::Wait(self.notify.notified())
                } else if !may_start_load {
                    return Err(LoadCancelled.into());
                } else {
                    match pool.load_registry.try_begin(LoadBegin {
                        load_id: load_id.clone(),
                        model: self.model.id.clone(),
                        variant: load_variant(&self.model),
                        kind: LoadKind::Load,
                        trigger: options.trigger,
                        config_fingerprint: engine_model_config_fingerprint(&self.model),
                        warning: None,
                    }) {
                        Ok(handle) => {
                            load_id = None;
                            let (load, result) = self.spawn_load(pool, handle, trigger);
                            *pending = Some(load);
                            Next::Started(result)
                        }
                        Err(active) => Next::JoinRegistered(active.load_id),
                    }
                }
            };
            match next {
                Next::Wait(notified) => notified.await,
                Next::Join(load) => {
                    #[cfg(any(test, feature = "test-support"))]
                    if let Some(hook) = pool.test_load_hook() {
                        hook.note_join();
                    }
                    let load_id = load.load_id.clone();
                    let joined = load.wait().await;
                    if trigger == EngineLoadTrigger::Request {
                        // A reload finishes in the registry once it has kept
                        // or restored a slot; a request then needs that slot.
                        let _ = pool.load_registry.wait(&load_id).await;
                        if !self.is_current_slot(pool).await {
                            return Err(EngineSlotReplaced {
                                load_cancelled: joined.as_ref().is_err_and(is_load_cancelled),
                            }
                            .into());
                        }
                    }
                    joined?;
                }
                Next::JoinRegistered(active) => {
                    let finished = pool.load_registry.wait(&active).await;
                    if trigger == EngineLoadTrigger::Request && !self.is_current_slot(pool).await {
                        return Err(EngineSlotReplaced {
                            load_cancelled: finished
                                .as_ref()
                                .is_some_and(|load| load.state == LoadState::Cancelled),
                        }
                        .into());
                    }
                    match finished {
                        Some(load) if load.state == LoadState::Cancelled => {
                            return Err(LoadCancelled.into())
                        }
                        Some(load) if load.state == LoadState::Failed => {
                            return Err(LoadFailed::from_recorded(
                                load.code.as_deref(),
                                load.message.as_deref(),
                            )
                            .into())
                        }
                        _ => {}
                    }
                }
                Next::Started(result) => {
                    return result
                        .await
                        .unwrap_or_else(|_| Err(anyhow::anyhow!(MODEL_LOAD_ABORTED)));
                }
            }
        }
    }

    /// Start `handle`'s load of this slot in a task the caller does not own.
    /// Joiners wait on the returned pending load; the starter receives its
    /// lease (taken as the slot becomes loaded) or the original error.
    fn spawn_load(
        self: &Arc<Self>,
        pool: &Arc<EnginePoolInner>,
        handle: LoadHandle,
        trigger: EngineLoadTrigger,
    ) -> (PendingSlotLoad, oneshot::Receiver<Result<EngineLease>>) {
        let (outcome, outcome_receiver) = watch::channel(None);
        let (result_sender, result) = oneshot::channel();
        let load_id = handle.load_id().to_string();
        let slot = self.clone();
        let pool = pool.clone();
        tokio::spawn(async move {
            let tracker = handle.tracker();
            let loaded = slot.run_load(&pool, &tracker, outcome, trigger, None).await;
            match &loaded {
                Ok(_) => handle.finish_loaded(),
                Err(error) => handle.finish_failed(error),
            }
            let _ = result_sender.send(loaded);
        });
        (
            PendingSlotLoad {
                load_id,
                outcome: outcome_receiver,
            },
            result,
        )
    }

    /// Run one load of this slot to its end and record the result in the
    /// slot. Cancellation is honoured while queued for the load gate and at
    /// each checkpoint until the engine starts; a cancelled load leaves the
    /// slot `Unloaded`, and its memory reservation is released.
    ///
    /// Returns the starter's lease, taken together with `Loaded`: a request
    /// trigger already counts as an active request when the slot becomes
    /// loaded, so the next queued load cannot evict it as idle.
    async fn run_load(
        self: &Arc<Self>,
        pool: &EnginePoolInner,
        tracker: &LoadTracker,
        outcome: watch::Sender<Option<SlotLoadOutcome>>,
        trigger: EngineLoadTrigger,
        replacing: Option<&Arc<Self>>,
    ) -> Result<EngineLease> {
        let mut settler = SlotLoadSettler {
            slot: self.clone(),
            outcome: Some(outcome),
        };
        let _load_gate = tokio::select! {
            biased;
            () = tracker.cancelled() => {
                settler.settle_cancelled().await;
                return Err(LoadCancelled.into());
            }
            gate = pool.load_gate.lock() => gate,
        };
        // Serialize release, planning and any rollback with other model loads.
        // A cancellation while queued leaves the previous engine intact.
        let replacement = if let Some(old) = replacing {
            match self.prepare_replacement(old, tracker, &mut settler).await {
                Ok(Replacement::Reuse(lease)) => return Ok(lease),
                Ok(action) => action,
                Err(error) => {
                    if is_load_cancelled(&error) {
                        settler.settle_cancelled().await;
                    } else {
                        settler.settle_failed(0, &error).await;
                    }
                    return Err(error);
                }
            }
        } else {
            Replacement::Load
        };
        let result = self.load_under_gate(pool, tracker, settler, trigger).await;
        if let (
            Err(error),
            Replacement::Rebuild {
                previous,
                _snapshot,
            },
        ) = (&result, replacement)
        {
            if let Err(rollback) = previous.reload_previous(pool).await {
                bail!(
                    "reload failed: {error:#}; restoring the previous engine failed: {rollback:#}"
                );
            }
        }
        result
    }

    async fn load_under_gate(
        self: &Arc<Self>,
        pool: &EnginePoolInner,
        tracker: &LoadTracker,
        mut settler: SlotLoadSettler,
        trigger: EngineLoadTrigger,
    ) -> Result<EngineLease> {
        // Keep one load ID, cancellation token, replacement rollback and gate.
        // Only the effective configuration of the retry loses its draft.
        let mut effective = std::borrow::Cow::Borrowed(&self.model);
        let (
            engine,
            snapshot_use_lease,
            sequence_limit,
            ngram_table,
            kv_precision,
            planned,
            load_attempts,
        ) = loop {
            tracker.enter_stage(LoadStage::PreparingMemory);
            let mut admitted = false;
            let attempt: Result<_> = async {
                tracker.checkpoint()?;
                let (load_reservation, flash_plan) =
                    pool.ensure_capacity_for(&effective, tracker).await?;
                admitted = true;
                #[cfg(any(test, feature = "test-support"))]
                if let Some(hook) = pool.test_load_hook() {
                    hook.pause(TestLoadPause::AfterPreparingMemory).await;
                }
                tracker.checkpoint()?;
                let load_attempts = {
                    let mut state = self.state.lock().await;
                    let load_attempts = state.load_attempts().saturating_add(1);
                    *state = EngineSlotState::Loading {
                        started_unix_ms: unix_time_ms(),
                        load_attempts,
                    };
                    self.publish_metrics_state(&state);
                    self.notify.notify_waiters();
                    load_attempts
                };

                let sequence_limit = flash_plan
                    .as_ref()
                    .and_then(super::flash_load::FlashPlan::sequence_limit);
                let planned = flash_plan.as_ref().map(PlannedMemory::of);
                let ngram_table = flash_plan
                    .as_ref()
                    .and_then(super::flash_load::FlashPlan::ngram_table);
                let kv_precision = flash_plan
                    .as_ref()
                    .and_then(super::flash_load::FlashPlan::kv_precision);
                let snapshot_use_lease =
                    ModelSnapshotUseLease::acquire(&effective.path)?.map(Arc::new);
                #[cfg(any(test, feature = "test-support"))]
                let engine = match pool.test_load_hook() {
                    Some(hook) => hook.load(&effective, tracker).await,
                    None => {
                        load_engine_variant(&effective, &self.runtime, tracker, flash_plan).await
                    }
                }?;
                #[cfg(not(any(test, feature = "test-support")))]
                let engine =
                    load_engine_variant(&effective, &self.runtime, tracker, flash_plan).await?;
                before_engine_start(tracker)?;
                pool.check_memory_limits_after_load(&effective.id, &engine, planned)
                    .await?;
                #[cfg(any(test, feature = "test-support"))]
                diagnostic_model_load_pressure_pulse();
                if let Some(reservation) = load_reservation {
                    reservation.commit();
                }
                Ok((
                    engine,
                    snapshot_use_lease,
                    sequence_limit,
                    ngram_table,
                    kv_precision,
                    planned,
                    load_attempts,
                ))
            }
            .await;
            match attempt {
                Ok(loaded) => break loaded,
                Err(error)
                    if !tracker.is_cancelled() && can_retry_without_mtp(&effective, &error) =>
                {
                    // The failed engine, lease and reservation have been dropped.
                    tracing::warn!(model = %effective.id, %error, "Qwen4 MTP does not fit; retrying this load without MTP");
                    effective.to_mut().mtp = None;
                    if admitted {
                        mlx::transforms::clear_cache();
                    }
                }
                Err(error) => {
                    // The engine and its reservation are gone; what MLX keeps
                    // of their buffers would only hold the memory back.
                    if admitted {
                        mlx::transforms::clear_cache();
                    }
                    // A load that stops after its cancellation was accepted
                    // is a cancelled one, wherever it was stopped.
                    let error = if tracker.is_cancelled() && !is_load_cancelled(&error) {
                        tracing::debug!(%error, "cancelled load stopped with an error");
                        LoadCancelled.into()
                    } else {
                        self.explain_changed_files(error)
                    };
                    let load_attempts = self.state.lock().await.load_attempts();
                    if is_load_cancelled(&error) {
                        settler.settle_cancelled().await;
                    } else if admitted {
                        settler.settle_failed(load_attempts, &error).await;
                    } else {
                        settler
                            .settle(
                                EngineSlotState::Unloaded {
                                    reason: EngineUnloadReason::CapacityRejected,
                                    last_error: Some(format!("{error:#}")),
                                    changed_unix_ms: unix_time_ms(),
                                    load_attempts,
                                },
                                SlotLoadOutcome::failed(&error),
                            )
                            .await;
                    }
                    return Err(error);
                }
            }
        };
        let mtp_disabled_for_memory = self.model.mtp.is_some() && effective.mtp.is_none();
        if mtp_disabled_for_memory {
            tracker.loaded_without_mtp(mtp_memory_warning());
        }
        if let Some(report) = &sequence_limit {
            tracker.add_warning(sequence_limit_warning(report));
        }
        if let Some(warning) = ngram_table.as_ref().and_then(ngram_table_fallback_warning) {
            tracker.add_warning(warning);
        }
        tracing::info!(
            model_id = %self.model.id,
            ane_family = self.ane_model.as_str(),
            ane_mode = ironmlx_core::ane::mode().as_str(),
            ane_reason = ironmlx_core::ane::reason(self.ane_model),
            "model ANE execution policy"
        );
        *self
            .ngram_table
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = ngram_table;
        *self
            .kv_precision
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = kv_precision;
        *self
            .sequence_limit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = sequence_limit;
        *self
            .planned_memory
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = planned;
        self.files_changed.store(false, Ordering::SeqCst);
        global_process_memory_governor().sample_process();
        let now = unix_time_ms();
        let engine = Arc::new(engine);
        let request_slot = (trigger == EngineLoadTrigger::Request).then(|| {
            self.active_requests.fetch_add(1, Ordering::SeqCst);
            self.clone()
        });
        let lease = EngineLease::new(
            engine.clone(),
            self.model.default_max_output_tokens,
            request_slot,
            snapshot_use_lease.clone(),
        );
        settler
            .settle(
                EngineSlotState::Loaded {
                    mtp_disabled_for_memory,
                    metrics_source: engine.metrics_source(),
                    engine,
                    snapshot_use_lease,
                    loaded_unix_ms: now,
                    last_used_unix_ms: now,
                    load_attempts,
                    request_count: u64::from(trigger == EngineLoadTrigger::Request),
                },
                SlotLoadOutcome::Loaded,
            )
            .await;
        Ok(lease)
    }

    /// A request gave back its lease: it no longer counts as active, and the
    /// model's idle time starts over.
    fn request_finished(&self) {
        let now = unix_time_ms();
        self.last_released_unix_ms.fetch_max(now, Ordering::SeqCst);
        self.active_requests.fetch_sub(1, Ordering::SeqCst);
        if self.metrics_attached.load(Ordering::SeqCst) {
            self.metrics.set_last_used(&self.model.id, now);
        }
    }

    /// When the model was last busy: the later of its last request's start
    /// (`last_used_unix_ms`) and the last lease given back.
    fn idle_since(&self, last_used_unix_ms: u64) -> u64 {
        last_used_unix_ms.max(self.last_released_unix_ms.load(Ordering::SeqCst))
    }

    async fn model_ttl_candidate(&self, id: &str) -> ModelTtlCandidate {
        let snapshot = self.runtime_snapshot().await;
        ModelTtlCandidate {
            id: id.to_string(),
            state: snapshot.state,
            active_requests: self.active_requests.load(Ordering::SeqCst),
            pinned: self.is_pinned(),
            last_used_unix_ms: snapshot
                .last_used_unix_ms
                .map(|last_used| self.idle_since(last_used)),
        }
    }

    async fn unload_if_ttl_expired(&self, now_unix_ms: u64, ttl: Duration) -> bool {
        if self.model.load_policy == EngineLoadPolicy::Preload
            || self.is_pinned()
            || self.active_requests.load(Ordering::SeqCst) > 0
        {
            return false;
        }
        let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX);
        let mut state = self.state.lock().await;
        let load_attempts = state.load_attempts();
        let EngineSlotState::Loaded {
            last_used_unix_ms, ..
        } = &*state
        else {
            return false;
        };
        if now_unix_ms.saturating_sub(self.idle_since(*last_used_unix_ms)) < ttl_ms
            || self.active_requests.load(Ordering::SeqCst) > 0
        {
            return false;
        }
        *state = EngineSlotState::Unloaded {
            reason: EngineUnloadReason::Ttl,
            last_error: None,
            changed_unix_ms: now_unix_ms,
            load_attempts,
        };
        self.publish_metrics_state(&state);
        crate::core::cache::settle_process_async_prefix_store_model(&self.model.id);
        self.notify.notify_waiters();
        true
    }

    async fn unload(self: &Arc<Self>) -> Result<()> {
        if self.model.load_policy == EngineLoadPolicy::Preload {
            bail!(
                "engine model `{}` uses preload policy and cannot be unloaded",
                self.model.id
            );
        }
        if self.model.load_policy == EngineLoadPolicy::Disabled {
            bail!("engine model `{}` is disabled", self.model.id);
        }

        let mut state = self.state.lock().await;
        let load_attempts = state.load_attempts();
        match &*state {
            EngineSlotState::Loaded {
                engine,
                request_count,
                ..
            } => {
                if self.active_requests.load(Ordering::SeqCst) > 0 {
                    *state = EngineSlotState::Draining {
                        flash_peak_bytes: self.flash_peak_bytes(engine).unwrap_or(0),
                        started_unix_ms: unix_time_ms(),
                        load_attempts,
                        request_count: *request_count,
                    };
                    self.notify.notify_waiters();
                    self.schedule_finish_draining();
                    return Ok(());
                }
            }
            EngineSlotState::Loading { .. } => {
                bail!("engine model `{}` is currently loading", self.model.id);
            }
            EngineSlotState::Draining { .. } => {
                if self.active_requests.load(Ordering::SeqCst) > 0 {
                    self.schedule_finish_draining();
                    return Ok(());
                }
            }
            EngineSlotState::Unloaded { .. } | EngineSlotState::Failed { .. } => {}
        }
        *state = EngineSlotState::Unloaded {
            reason: EngineUnloadReason::Manual,
            last_error: None,
            changed_unix_ms: unix_time_ms(),
            load_attempts,
        };
        self.publish_metrics_state(&state);
        crate::core::cache::settle_process_async_prefix_store_model(&self.model.id);
        self.notify.notify_waiters();
        Ok(())
    }

    fn schedule_finish_draining(self: &Arc<Self>) {
        let slot = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                if slot.active_requests.load(Ordering::SeqCst) == 0 {
                    let mut state = slot.state.lock().await;
                    if matches!(&*state, EngineSlotState::Draining { .. }) {
                        let load_attempts = state.load_attempts();
                        *state = EngineSlotState::Unloaded {
                            reason: EngineUnloadReason::Manual,
                            last_error: None,
                            changed_unix_ms: unix_time_ms(),
                            load_attempts,
                        };
                        slot.publish_metrics_state(&state);
                        crate::core::cache::settle_process_async_prefix_store_model(&slot.model.id);
                        slot.notify.notify_waiters();
                    }
                    break;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
    }

    async fn runtime_snapshot(&self) -> EngineSlotRuntimeSnapshot {
        if self.model.load_policy == EngineLoadPolicy::Disabled {
            return EngineSlotRuntimeSnapshot {
                state: EngineRuntimeState::Disabled,
                unload_reason: None,
                last_error: None,
                changed_unix_ms: None,
                load_started_unix_ms: None,
                loaded_unix_ms: None,
                last_used_unix_ms: None,
                failed_unix_ms: None,
                load_attempts: 0,
                request_count: 0,
            };
        }
        self.state.lock().await.runtime_snapshot()
    }

    async fn pending_requests(&self) -> Option<usize> {
        let engine = {
            let state = self.state.lock().await;
            match &*state {
                EngineSlotState::Loaded { engine, .. } => Some(engine.clone()),
                _ => None,
            }
        };
        engine.map(|engine| engine.pending_requests())
    }

    async fn control_result(&self) -> EngineModelControlResult {
        let snapshot = self.runtime_snapshot().await;
        EngineModelControlResult {
            id: self.model.id.clone(),
            load_policy: self.model.load_policy,
            pinned: self.is_pinned(),
            state: snapshot.state,
            unload_reason: snapshot.unload_reason,
            last_error: snapshot.last_error,
            load_attempts: snapshot.load_attempts,
            request_count: snapshot.request_count,
        }
    }

    async fn health_snapshot(&self) -> EngineModelHealth {
        let snapshot = self.runtime_snapshot().await;
        let loaded = if snapshot.state == EngineRuntimeState::Loaded {
            let guard = self.state.lock().await;
            match &*guard {
                EngineSlotState::Loaded { engine, .. } => Some(engine.loaded_health()),
                _ => None,
            }
        } else {
            None
        };
        EngineModelHealth {
            id: self.model.id.clone(),
            load_policy: self.model.load_policy,
            pinned: self.is_pinned(),
            state: snapshot.state,
            unload_reason: snapshot.unload_reason,
            last_error: snapshot.last_error,
            loaded_unix_ms: snapshot.loaded_unix_ms,
            last_used_unix_ms: snapshot.last_used_unix_ms,
            load_started_unix_ms: snapshot.load_started_unix_ms,
            failed_unix_ms: snapshot.failed_unix_ms,
            load_attempts: snapshot.load_attempts,
            request_count: snapshot.request_count,
            loaded,
        }
    }
}

pub const MTP_MEMORY_WARNING_CODE: &str = "mtp_disabled_for_memory";

pub fn mtp_memory_warning() -> LoadWarning {
    LoadWarning {
        code: MTP_MEMORY_WARNING_CODE.to_owned(),
        message: "Not enough memory for MTP. The model loaded without it. Your setting is unchanged. Free memory or reduce the context size and reload to try again.".to_owned(),
    }
}

fn can_retry_without_mtp(model: &EngineModelConfig, error: &anyhow::Error) -> bool {
    let Some(mtp) = &model.mtp else {
        return false;
    };
    super::load_error::is_load_memory_shortfall(error)
        && super::flash_load::read_model_type(&model.path).is_ok_and(|kind| kind == "qwen4_moe")
        && super::model_validation::validate_mtp_pair(&model.path, &mtp.model_dir, mtp.draft_tokens)
            .is_ok_and(|pair| pair.compatible)
}

/// Flash models keep their text weights resident with a lease of their own
/// instead of the generic pins: record what was decided beside the pins, so
/// it shows in health and later decisions count it.
pub const NGRAM_TABLE_STREAMED_WARNING_CODE: &str = "ngram_table_streamed";

/// The load's notice when the user asked for a resident n-gram table that did
/// not fit, so this load streams it.
pub const SEQUENCE_LIMIT_WARNING_CODE: &str = "max_sequences_lowered";

/// The notice of a load that serves fewer concurrent requests than set.
pub fn sequence_limit_warning(
    report: &ironmlx_lm::core::residency::SequenceLimitReport,
) -> LoadWarning {
    LoadWarning {
        code: SEQUENCE_LIMIT_WARNING_CODE.to_owned(),
        message: format!(
            "Concurrent requests run {} at a time instead of {}: that is the most that fits \
             beside the model's experts in memory. Your setting is unchanged.",
            report.effective, report.requested
        ),
    }
}

pub fn ngram_table_fallback_warning(
    report: &ironmlx_lm::core::residency::NgramTableReport,
) -> Option<LoadWarning> {
    const GB: f64 = 1e9;
    report.fell_back().then(|| LoadWarning {
        code: NGRAM_TABLE_STREAMED_WARNING_CODE.to_owned(),
        message: format!(
            "The n-gram table needs {:.1} GB to stay resident but only {:.1} GB is left \
             beside the rest of the model; it is read from disk for this load.",
            report.table_bytes as f64 / GB,
            report.available_bytes.unwrap_or(0) as f64 / GB
        ),
    })
}

fn record_flash_residency(
    model_id: &str,
    runtime: &EngineRuntimeOptions,
    report: Option<crate::core::resident_weights::ResidentModel>,
) {
    if let Some(report) = report {
        crate::core::resident_weights::record_model_residency(
            &format!("{model_id} (text weights)"),
            runtime.resident_weights,
            report,
        );
    }
}

/// Reserved peak of a loaded Flash-graph model: its weights plus the request
/// state `cache_cost` charges per token and per sequence, given whether its
/// request KV is paged.
fn flash_reserved_peak(
    weights: usize,
    batch: usize,
    cap: usize,
    paging: Option<&ironmlx_lm::core::paging_stats::PagingTelemetry>,
    cache_cost: fn(bool) -> (u64, u64),
) -> usize {
    let active = paging.is_some_and(|p| p.active_state_enabled());
    let (token, fixed) = cache_cost(active);
    weights.saturating_add(
        batch.saturating_mul(
            cap.saturating_mul(token as usize)
                .saturating_add(fixed as usize),
        ),
    )
}

impl EngineVariant {
    fn flash_peak_bytes(&self) -> Option<usize> {
        fn peak<M>(state: &AppState<M>, cache_cost: fn(bool) -> (u64, u64)) -> usize
        where
            M: Model + ironmlx_lm::core::vision::DenseVlMethods + Send + 'static,
        {
            flash_reserved_peak(
                state.model_weight_bytes,
                state.b_max,
                state.effective_cap_max,
                state.health_collector.paging.as_deref(),
                cache_cost,
            )
        }
        match self {
            Self::Qwen38FlashNext(state) => Some(peak(
                state,
                ironmlx_lm::models::qwen4_exp::load_plan::flash_cache_cost,
            )),
            Self::Qwen4Moe(state) => Some(peak(
                state,
                ironmlx_lm::models::qwen4_moe::load_plan::model_cache_cost,
            )),
            _ => None,
        }
    }

    /// Whether the checkpoint files this engine still reads have changed.
    fn checkpoint_files_changed(&self) -> bool {
        let collector = match self {
            Self::Qwen38FlashNext(state) => &state.health_collector,
            Self::Qwen4Moe(state) => &state.health_collector,
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(engine) => return engine.files_changed.load(Ordering::SeqCst),
            _ => return false,
        };
        collector
            .checkpoint_files
            .as_ref()
            .is_some_and(|files| files.sources_changed())
    }

    fn context_window(&self) -> Option<usize> {
        let cap = match self {
            Self::Qwen35(state) => state.effective_cap_max,
            Self::Qwen35Moe(state) => state.effective_cap_max,
            Self::Qwen36Moe(state) => state.effective_cap_max,
            Self::Qwen38FlashNext(state) => state.effective_cap_max,
            Self::Qwen4Moe(state) => state.effective_cap_max,
            Self::Gemma4(state) => state.effective_cap_max,
            Self::Gemma4Drafter(state) => state.base.effective_cap_max,
            Self::Glm4MoeLite(state) => state.effective_cap_max,
            Self::Llama(state) => state.effective_cap_max,
            Self::Inkling2(state) => state.effective_cap_max,
            Self::MuseGlimmer(state) => state.effective_cap_max,
            Self::MiniCpmV46(state) => state.effective_cap_max,
            Self::DiffusionGemma(_)
            | Self::QwenImage(_)
            | Self::Audio(_)
            | Self::Asr(_)
            | Self::Alignment(_)
            | Self::Separation(_)
            | Self::Diarization(_)
            | Self::Decision(_)
            | Self::Embedding(_) => return None,
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => return None,
        };
        (cap > 0).then_some(cap)
    }

    async fn clear_shared_prompt_lookup(&self) -> Result<usize> {
        match self {
            Self::Qwen35(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Qwen35Moe(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Qwen36Moe(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Qwen38FlashNext(state) => {
                state.request_execution.clear_shared_prompt_lookup().await
            }
            Self::Qwen4Moe(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Gemma4(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Gemma4Drafter(state) => {
                state
                    .base
                    .request_execution
                    .clear_shared_prompt_lookup()
                    .await
            }
            Self::Glm4MoeLite(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Llama(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::Inkling2(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::MuseGlimmer(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::MiniCpmV46(state) => state.request_execution.clear_shared_prompt_lookup().await,
            Self::DiffusionGemma(_)
            | Self::QwenImage(_)
            | Self::Audio(_)
            | Self::Asr(_)
            | Self::Alignment(_)
            | Self::Separation(_)
            | Self::Diarization(_)
            | Self::Decision(_)
            | Self::Embedding(_) => Ok(0),
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => Ok(0),
        }
    }

    fn loaded_health(&self) -> LoadedEngineHealth {
        match self {
            Self::Separation(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Audio {
                    scheduler: "serial_separation",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::separation_execution::SEPARATION_QUEUE_CAPACITY,
                }
            }
            Self::Diarization(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Audio {
                    scheduler: "serial_diarization",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::diarization_execution::DIARIZATION_QUEUE_CAPACITY,
                }
            }
            Self::Alignment(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Audio {
                    scheduler: "serial_alignment",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::alignment_execution::ALIGNMENT_QUEUE_CAPACITY,
                }
            }
            Self::Asr(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Audio {
                    scheduler: "serial_asr",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::asr_execution::ASR_QUEUE_CAPACITY,
                }
            }
            Self::Embedding(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Embedding {
                    scheduler: "serial_embedding",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::embedding_execution::EMBEDDING_QUEUE_CAPACITY,
                    metrics: state.metrics(),
                }
            }
            Self::Decision(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Decision {
                    scheduler: "serial_decision",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::decision_execution::DECISION_QUEUE_CAPACITY,
                    metrics: state.metrics(),
                }
            }
            Self::Audio(state) => {
                let (active_requests, queued_requests) = state.active_and_queued();
                LoadedEngineHealth::Audio {
                    scheduler: "serial_audio",
                    active_requests,
                    queued_requests,
                    queue_capacity: super::audio_execution::AUDIO_QUEUE_CAPACITY,
                }
            }
            Self::Qwen35(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Qwen35Moe(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Qwen36Moe(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Qwen38FlashNext(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Qwen4Moe(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Gemma4(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Gemma4Drafter(state) => {
                LoadedEngineHealth::Causal(Box::new(state.base.health_collector.snapshot()))
            }
            Self::Glm4MoeLite(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Llama(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::Inkling2(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::MuseGlimmer(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::MiniCpmV46(state) => {
                LoadedEngineHealth::Causal(Box::new(state.health_collector.snapshot()))
            }
            Self::DiffusionGemma(state) => {
                let stats = state.lane.stats();
                LoadedEngineHealth::DiffusionGemma {
                    scheduler: "serial_block_diffusion",
                    active_requests: stats.active_requests,
                    queued_requests: stats.queued_requests,
                    queue_capacity: stats.queue_capacity,
                }
            }
            Self::QwenImage(state) => {
                let stats = state.lane.stats();
                LoadedEngineHealth::ImageGeneration {
                    scheduler: "serial_image_generation",
                    active_requests: stats.active_requests,
                    queued_requests: stats.queued_requests,
                    queue_capacity: stats.queue_capacity,
                }
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => LoadedEngineHealth::Audio {
                scheduler: "test",
                active_requests: 0,
                queued_requests: 0,
                queue_capacity: 0,
            },
        }
    }

    fn native_output_dialect(
        &self,
    ) -> Option<ironmlx_lm::core::native_output::NativeOutputDialect> {
        match self {
            Self::Qwen35(state) => state.tokenizer.native_output_dialect(),
            Self::Qwen35Moe(state) => state.tokenizer.native_output_dialect(),
            Self::Qwen36Moe(state) => state.tokenizer.native_output_dialect(),
            Self::Gemma4(state) => state.tokenizer.native_output_dialect(),
            Self::Gemma4Drafter(state) => state.base.tokenizer.native_output_dialect(),
            Self::Glm4MoeLite(state) => state.tokenizer.native_output_dialect(),
            Self::Llama(state) => state.tokenizer.native_output_dialect(),
            Self::Inkling2(state) => state.tokenizer.native_output_dialect(),
            Self::MuseGlimmer(state) => state.tokenizer.native_output_dialect(),
            Self::MiniCpmV46(state) => state.tokenizer.native_output_dialect(),
            Self::Qwen38FlashNext(state) => state.tokenizer.native_output_dialect(),
            Self::Qwen4Moe(state) => state.tokenizer.native_output_dialect(),
            Self::DiffusionGemma(state) => state.tokenizer.native_output_dialect(),
            Self::QwenImage(_)
            | Self::Audio(_)
            | Self::Asr(_)
            | Self::Alignment(_)
            | Self::Separation(_)
            | Self::Diarization(_)
            | Self::Decision(_)
            | Self::Embedding(_) => None,
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => None,
        }
    }

    fn architecture(&self) -> &'static str {
        match self {
            Self::Qwen35(_) => "qwen3_5",
            Self::Qwen35Moe(_) => "qwen3_5_moe",
            Self::Qwen36Moe(_) => "qwen3_6_moe",
            Self::Qwen38FlashNext(_) => "qwen4_exp",
            Self::Qwen4Moe(_) => "qwen4_moe",
            Self::Gemma4(_) => "gemma4",
            Self::Gemma4Drafter(_) => "gemma4",
            Self::Glm4MoeLite(_) => "glm4_moe_lite",
            Self::Llama(_) => "llama",
            Self::Inkling2(_) => "inkling2_loop",
            Self::MuseGlimmer(_) => "muse_glimmer",
            Self::MiniCpmV46(_) => "minicpmv4_6",
            Self::DiffusionGemma(_) => "diffusion_gemma",
            Self::QwenImage(_) => "qwen_image_2_1",
            Self::Audio(runtime) => runtime.architecture(),
            Self::Asr(_) => "qwen3_asr",
            Self::Alignment(_) => "qwen3_forced_aligner",
            Self::Separation(_) => "bandit_v2",
            Self::Diarization(_) => "nemotron_diarization",
            Self::Decision(_) => "laya_multilingual_mlx",
            Self::Embedding(_) => "embedding_gemma2",
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => "test",
        }
    }

    /// The TurboQuant format of the caches this engine makes, such as `k3v4`.
    fn turboquant_format(&self) -> Option<String> {
        let bits = match self {
            Self::Qwen35(state) => state.kv_cache_turboquant_bits,
            Self::Qwen35Moe(state) => state.kv_cache_turboquant_bits,
            Self::Qwen36Moe(state) => state.kv_cache_turboquant_bits,
            Self::Qwen38FlashNext(state) => state.kv_cache_turboquant_bits,
            Self::Qwen4Moe(state) => state.kv_cache_turboquant_bits,
            Self::Gemma4(state) => state.kv_cache_turboquant_bits,
            Self::Gemma4Drafter(state) => state.base.kv_cache_turboquant_bits,
            Self::Glm4MoeLite(state) => state.kv_cache_turboquant_bits,
            Self::Llama(state) => state.kv_cache_turboquant_bits,
            Self::Inkling2(state) => state.kv_cache_turboquant_bits,
            Self::MuseGlimmer(state) => state.kv_cache_turboquant_bits,
            Self::MiniCpmV46(state) => state.kv_cache_turboquant_bits,
            _ => None,
        };
        bits.map(|bits| bits.to_string().to_lowercase())
    }

    fn model_weight_bytes(&self) -> usize {
        match self {
            Self::Qwen35(state) => state.model_weight_bytes,
            Self::Qwen35Moe(state) => state.model_weight_bytes,
            Self::Qwen36Moe(state) => state.model_weight_bytes,
            Self::Qwen38FlashNext(state) => state.model_weight_bytes,
            Self::Qwen4Moe(state) => state.model_weight_bytes,
            Self::Gemma4(state) => state.model_weight_bytes,
            Self::Gemma4Drafter(state) => state.base.model_weight_bytes,
            Self::Glm4MoeLite(state) => state.model_weight_bytes,
            Self::Llama(state) => state.model_weight_bytes,
            Self::Inkling2(state) => state.model_weight_bytes,
            Self::MuseGlimmer(state) => state.model_weight_bytes,
            Self::MiniCpmV46(state) => state.model_weight_bytes,
            Self::DiffusionGemma(state) => state.model_weight_bytes,
            Self::QwenImage(state) => state.model_weight_bytes,
            Self::Audio(state) => state.model_weight_bytes(),
            Self::Asr(state) => state.model_weight_bytes(),
            Self::Alignment(state) => state.model_weight_bytes(),
            Self::Separation(state) => state.model_weight_bytes(),
            Self::Diarization(state) => state.model_weight_bytes(),
            Self::Decision(state) => state.model_weight_bytes(),
            Self::Embedding(state) => state.model_weight_bytes(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(state) => state.model_weight_bytes,
        }
    }

    fn pending_requests(&self) -> usize {
        match self {
            Self::Separation(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Diarization(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Alignment(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Asr(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Embedding(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Decision(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Audio(state) => {
                let (active, queued) = state.active_and_queued();
                active + queued
            }
            Self::Qwen35(state) => causal_pending_requests(state),
            Self::Qwen35Moe(state) => causal_pending_requests(state),
            Self::Qwen36Moe(state) => causal_pending_requests(state),
            Self::Qwen38FlashNext(state) => causal_pending_requests(state),
            Self::Qwen4Moe(state) => causal_pending_requests(state),
            Self::Gemma4(state) => causal_pending_requests(state),
            Self::Gemma4Drafter(state) => causal_pending_requests(&state.base),
            Self::Glm4MoeLite(state) => causal_pending_requests(state),
            Self::Llama(state) => causal_pending_requests(state),
            Self::Inkling2(state) => causal_pending_requests(state),
            Self::MuseGlimmer(state) => causal_pending_requests(state),
            Self::MiniCpmV46(state) => causal_pending_requests(state),
            Self::DiffusionGemma(state) => {
                let stats = state.lane.stats();
                stats.active_requests.saturating_add(stats.queued_requests)
            }
            Self::QwenImage(state) => {
                let stats = state.lane.stats();
                stats.active_requests.saturating_add(stats.queued_requests)
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => 0,
        }
    }

    fn runtime_usage_snapshot(&self) -> crate::core::runtime_usage::ModelRuntimeUsageSnapshot {
        match self {
            Self::Qwen35(state) => state.runtime_usage.snapshot(true),
            Self::Qwen35Moe(state) => state.runtime_usage.snapshot(true),
            Self::Qwen36Moe(state) => state.runtime_usage.snapshot(true),
            Self::Qwen38FlashNext(state) => state.runtime_usage.snapshot(true),
            Self::Qwen4Moe(state) => state.runtime_usage.snapshot(true),
            Self::Gemma4(state) => state.runtime_usage.snapshot(true),
            Self::Gemma4Drafter(state) => state.base.runtime_usage.snapshot(true),
            Self::Glm4MoeLite(state) => state.runtime_usage.snapshot(true),
            Self::Llama(state) => state.runtime_usage.snapshot(true),
            Self::Inkling2(state) => state.runtime_usage.snapshot(true),
            Self::MuseGlimmer(state) => state.runtime_usage.snapshot(true),
            Self::MiniCpmV46(state) => state.runtime_usage.snapshot(true),
            Self::DiffusionGemma(state) => state.runtime_usage.snapshot(false),
            Self::QwenImage(state) => state.runtime_usage.snapshot(false),
            Self::Audio(_) => Default::default(),
            Self::Asr(state) => state.usage(),
            Self::Alignment(state) => state.usage(),
            Self::Separation(state) => state.usage(),
            Self::Diarization(state) => state.usage(),
            Self::Decision(state) => state.usage(),
            Self::Embedding(state) => state.usage(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(_) => Default::default(),
        }
    }

    /// What the metrics hub reads for this engine: shared counters taken
    /// now, never the engine itself. The hub then neither delays an idle
    /// eviction (which needs the slot to hold the only engine reference) nor
    /// becomes the last owner whose drop joins an engine worker thread.
    fn metrics_source(&self) -> Arc<dyn ModelMetricsSource> {
        let causal = |health: &Arc<health::SchedulerHealthCollector>,
                      usage: &Arc<crate::core::runtime_usage::ModelRuntimeUsageCounters>|
         -> Arc<dyn ModelMetricsSource> {
            Arc::new(CausalMetricsSource::new(health.clone(), usage.clone()))
        };
        let queue = |active_and_queued: Box<dyn Fn() -> (usize, usize) + Send + Sync>,
                     queue_capacity: usize|
         -> Arc<dyn ModelMetricsSource> {
            Arc::new(QueueMetricsSource {
                active_and_queued,
                queue_capacity: Some(queue_capacity),
                usage: None,
                attach_waker: None,
            })
        };
        let lane = |lane: &Arc<crate::core::diffusion_execution::DiffusionGemmaLane>| {
            let lane = lane.clone();
            Box::new(move || {
                let stats = lane.stats();
                (stats.active_requests, stats.queued_requests)
            }) as Box<dyn Fn() -> (usize, usize) + Send + Sync>
        };
        match self {
            Self::Qwen35(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Qwen35Moe(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Qwen36Moe(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Gemma4(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Gemma4Drafter(state) => {
                causal(&state.base.health_collector, &state.base.runtime_usage)
            }
            Self::Glm4MoeLite(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Llama(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Inkling2(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::MuseGlimmer(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::MiniCpmV46(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Qwen38FlashNext(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Qwen4Moe(state) => causal(&state.health_collector, &state.runtime_usage),
            Self::Separation(state) => queue(
                Box::new(state.queue_counter()),
                super::separation_execution::SEPARATION_QUEUE_CAPACITY,
            ),
            Self::Diarization(state) => queue(
                Box::new(state.queue_counter()),
                super::diarization_execution::DIARIZATION_QUEUE_CAPACITY,
            ),
            Self::Alignment(state) => queue(
                Box::new(state.queue_counter()),
                super::alignment_execution::ALIGNMENT_QUEUE_CAPACITY,
            ),
            Self::Asr(state) => queue(
                Box::new(state.queue_counter()),
                super::asr_execution::ASR_QUEUE_CAPACITY,
            ),
            Self::Embedding(state) => queue(
                Box::new(state.queue_counter()),
                super::embedding_execution::EMBEDDING_QUEUE_CAPACITY,
            ),
            Self::Decision(state) => queue(
                Box::new(state.queue_counter()),
                super::decision_execution::DECISION_QUEUE_CAPACITY,
            ),
            Self::Audio(state) => Arc::new(QueueMetricsSource {
                active_and_queued: Box::new(state.queue_counter()),
                queue_capacity: Some(super::audio_execution::AUDIO_QUEUE_CAPACITY),
                usage: None,
                attach_waker: Some(Box::new(state.request_waker())),
            }),
            Self::DiffusionGemma(state) => Arc::new(QueueMetricsSource {
                active_and_queued: lane(&state.lane),
                queue_capacity: Some(state.lane.stats().queue_capacity),
                usage: Some((state.runtime_usage.clone(), false)),
                attach_waker: None,
            }),
            Self::QwenImage(state) => queue(lane(&state.lane), state.lane.stats().queue_capacity),
            #[cfg(any(test, feature = "test-support"))]
            Self::Test(engine) => Arc::new(QueueMetricsSource {
                active_and_queued: Box::new(|| (0, 0)),
                queue_capacity: None,
                usage: Some((engine.runtime_usage.clone(), true)),
                attach_waker: None,
            }),
        }
    }
}

/// Metrics of an engine without a causal scheduler, read from counters
/// shared with it.
struct QueueMetricsSource {
    active_and_queued: Box<dyn Fn() -> (usize, usize) + Send + Sync>,
    queue_capacity: Option<usize>,
    /// Usage counters of a language model, and whether its prefix cache
    /// applies.
    usage: Option<(
        Arc<crate::core::runtime_usage::ModelRuntimeUsageCounters>,
        bool,
    )>,
    /// For an engine that wakes the hub itself when a request starts to run.
    attach_waker: Option<AttachWaker>,
}

type AttachWaker = Box<dyn Fn(Arc<tokio::sync::Notify>) + Send + Sync>;

impl ModelMetricsSource for QueueMetricsSource {
    fn read(&self) -> Option<ModelMetricsReading> {
        let (active, queued) = (self.active_and_queued)();
        Some(ModelMetricsReading {
            active_requests: active as u64,
            queued_requests: queued as u64,
            queue_capacity: self.queue_capacity.map(|capacity| capacity as u64),
            decoding_requests: self
                .usage
                .as_ref()
                .map_or(0, |(usage, _)| usage.decoding_requests()),
            usage: self
                .usage
                .as_ref()
                .map(|(usage, prefix_cache)| usage.snapshot(*prefix_cache)),
            ..Default::default()
        })
    }

    fn attach_request_waker(&self, waker: &Arc<tokio::sync::Notify>) {
        if let Some((usage, _)) = &self.usage {
            usage.attach_request_waker(waker.clone());
        }
        if let Some(attach) = &self.attach_waker {
            attach(waker.clone());
        }
    }

    fn attach_activity(
        &self,
        recorder: &Arc<crate::core::runtime_activity::RuntimeActivityRecorder>,
        model_id: &str,
    ) {
        if let Some((usage, _)) = &self.usage {
            usage.attach_activity(recorder.clone(), Arc::from(model_id));
        }
    }
}

fn causal_pending_requests<M>(state: &AppState<M>) -> usize
where
    M: Model + ironmlx_lm::core::vision::DenseVlMethods + Send + 'static,
{
    let snapshot = state.health_collector.snapshot();
    let model_locked = usize::from(state.model.try_lock().is_err());
    snapshot
        .scheduler
        .b_active
        .saturating_add(snapshot.scheduler.b_queued)
        .saturating_add(model_locked)
}

#[derive(Debug)]
struct ResolvedEngineMtpConfig {
    model_dir: PathBuf,
    draft_tokens: usize,
}

fn flash_mtp_bytes(model: &EngineModelConfig) -> Result<u64> {
    if model.mtp.is_some() {
        ironmlx_lm::models::qwen4_moe::mtp::embedded_weight_bytes(&model.path)
    } else {
        Ok(0)
    }
}

fn resolve_engine_mtp_config(
    model: &EngineModelConfig,
    architecture: ModelArchitecture,
    raw_config: &serde_json::Value,
) -> Result<Option<ResolvedEngineMtpConfig>> {
    let Some(settings) = model.mtp.as_ref() else {
        return Ok(None);
    };
    match architecture {
        ModelArchitecture::Qwen35Dense
        | ModelArchitecture::Qwen35Moe
        | ModelArchitecture::Qwen4Moe
        | ModelArchitecture::Gemma4
        | ModelArchitecture::Inkling2 => {}
        _ => bail!(
            "engine model `{}` configures MTP for a non-Qwen/Gemma4/Inkling architecture",
            model.id
        ),
    }
    if !settings.model_dir.exists() {
        bail!(
            "engine model `{}` mtp_model_dir must point to a local directory (got '{}')",
            model.id,
            settings.model_dir.display()
        );
    }
    let validation = crate::core::model_validation::validate_mtp_pair(
        &model.path,
        &settings.model_dir,
        settings.draft_tokens,
    )?;
    if !validation.compatible {
        bail!(
            "engine model `{}` MTP validation failed: {}: {}",
            model.id,
            validation.reason_code,
            validation.message
        );
    }
    if architecture == ModelArchitecture::Inkling2 {
        return Ok(Some(ResolvedEngineMtpConfig {
            model_dir: settings.model_dir.clone(),
            draft_tokens: crate::core::model_validation::resolve_inkling_dspark_block(
                raw_config,
                settings.draft_tokens,
            )? - 1,
        }));
    }
    let draft_tokens = crate::core::speculative::resolve_mtp_draft_tokens(
        raw_config,
        settings
            .draft_tokens
            .map(MtpDraftTokensArg::Explicit)
            .unwrap_or(MtpDraftTokensArg::Omitted),
    );
    MtpSpeculativeConfig::new(draft_tokens, Sampler::greedy())?;
    Ok(Some(ResolvedEngineMtpConfig {
        model_dir: settings.model_dir.clone(),
        draft_tokens,
    }))
}

/// Logs how long each phase of a model load took, at the phase boundaries
/// that load-progress stages are reported at.
pub struct LoadStageTimer {
    model: String,
    started: Instant,
    stage_started: Instant,
}

impl LoadStageTimer {
    pub fn start(model: impl Into<String>) -> Self {
        let now = Instant::now();
        Self {
            model: model.into(),
            started: now,
            stage_started: now,
        }
    }

    /// Log `stage` as finished now and start timing the next stage.
    pub fn finish(&mut self, stage: &'static str) {
        let now = Instant::now();
        tracing::info!(
            model = %self.model,
            stage,
            elapsed_ms = now.duration_since(self.stage_started).as_millis() as u64,
            total_ms = now.duration_since(self.started).as_millis() as u64,
            "model load stage finished"
        );
        self.stage_started = now;
    }
}

/// Directory estimates of the weights this load will read, shown until each
/// loader reports its exact size.
fn plan_weight_progress(model: &EngineModelConfig, tracker: &LoadTracker) {
    if let Ok(bytes) = estimated_weight_bytes_for_roots([model.path.as_path()]) {
        tracker.set_component_estimate(WeightComponent::Main, bytes as u64);
    }
    if let Some(mtp) = &model.mtp {
        let bytes = if model.path == mtp.model_dir
            && super::flash_load::is_flash(&model.path).unwrap_or(false)
        {
            flash_mtp_bytes(model)
        } else {
            estimated_weight_bytes_for_roots([mtp.model_dir.as_path()]).map(|bytes| bytes as u64)
        };
        if let Ok(bytes) = bytes {
            tracker.set_component_estimate(WeightComponent::Draft, bytes);
        }
    }
}

/// The main weights are in memory; tokenizer and model construction follow.
fn after_main_weights(tracker: &LoadTracker) {
    tracker.enter_stage(LoadStage::BuildingModel);
}

/// Cancellation point after the model is built, before draft weights are read.
fn before_draft_weights(tracker: &LoadTracker) -> Result<()> {
    tracker.checkpoint()?;
    tracker.enter_stage(LoadStage::ReadingDraftWeights);
    Ok(())
}

/// Last cancellation point: once the scheduler actor starts the load runs to
/// its end.
fn before_engine_start(tracker: &LoadTracker) -> Result<()> {
    tracker.begin_finishing(LoadStage::StartingEngine)
}

async fn load_engine_variant(
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    tracker: &LoadTracker,
    flash_plan: Option<super::flash_load::FlashPlan>,
) -> Result<EngineVariant> {
    tracker.enter_stage(LoadStage::ReadingWeights);
    // The scheduler serves no more sequences than the memory plan reserves.
    let limited;
    let model = match flash_plan.as_ref() {
        Some(plan) if plan.sequence_limit().is_some() => {
            let mut config = model.clone();
            if let Some(profile) = config.scheduler_runtime_profile.as_mut() {
                profile.limit_b_max(plan.max_sequences());
            }
            limited = config;
            &limited
        }
        _ => model,
    };
    #[cfg(test)]
    run_load_section(|| tests::hold_load(&model.path));
    if model.capabilities.runtime_kind == "audio_separation" {
        return Ok(EngineVariant::Separation(
            super::separation_execution::SeparationRuntime::load(model.path.clone()).await?,
        ));
    }
    if model.capabilities.runtime_kind == "diarization" {
        return Ok(EngineVariant::Diarization(
            super::diarization_execution::DiarizationRuntime::load(model.path.clone()).await?,
        ));
    }
    if model.capabilities.runtime_kind == "alignment" {
        return Ok(EngineVariant::Alignment(
            super::alignment_execution::AlignmentRuntime::load(model.path.clone()).await?,
        ));
    }
    if model.capabilities.runtime_kind == "asr" {
        return Ok(EngineVariant::Asr(
            super::asr_execution::AsrRuntime::load(model.path.clone()).await?,
        ));
    }
    if model.capabilities.runtime_kind == "embedding" {
        return Ok(EngineVariant::Embedding(
            super::embedding_execution::EmbeddingRuntime::load(model.path.clone()).await?,
        ));
    }
    if model.capabilities.runtime_kind == "decision" {
        return Ok(EngineVariant::Decision(
            super::decision_execution::DecisionRuntime::load(
                model.path.clone(),
                model.decision.unwrap_or_default(),
            )
            .await?,
        ));
    }
    if let Some(audio) = &model.audio {
        return Ok(EngineVariant::Audio(
            super::audio_execution::AudioRuntime::load(model.path.clone(), audio.clone()).await?,
        ));
    }
    if model.capabilities.runtime_kind == "image_generation" {
        let model_weight_bytes = estimated_weight_bytes_for_roots([model.path.as_path()])?;
        let pipeline = run_load_section(|| QwenImage21Pipeline::load(&model.path))
            .with_context(|| format!("QwenImage21Pipeline::load {}", model.path.display()))?;
        return Ok(EngineVariant::QwenImage(
            crate::core::qwen_image_execution::QwenImageRuntime::new(
                pipeline,
                model.id.clone(),
                model_weight_bytes,
            ),
        ));
    }
    plan_weight_progress(model, tracker);
    let observer = tracker.observer();
    let loader = if let Some(plan) = &flash_plan {
        run_load_section(|| plan.open_loader_with(&model.path, &observer))?
    } else {
        run_load_section(|| Loader::open_multimodal_with(&model.path, &observer))
            .with_context(|| format!("Loader::open_multimodal {}", model.path.display()))?
    };
    after_main_weights(tracker);
    let component_bytes = loader.loaded_tensor_component_bytes();
    let static_memory_estimate =
        StaticMemoryEstimate::from_allocated_weights(component_bytes.text, component_bytes.vision);
    if flash_plan.is_none() {
        // Flash models keep their text weights resident with a lease of
        // their own (`record_flash_residency`), as the CLI does.
        crate::core::resident_weights::pin_loaded_weights(
            runtime.resident_weights,
            &model.id,
            loader.loaded_tensors(),
            loader.loaded_tensor_bytes(),
        );
    }
    let tokenizer =
        run_load_section(|| Tokenizer::from_loader(&loader)).context("Tokenizer::from_loader")?;
    let model_type = loader
        .config_raw_value()
        .get("model_type")
        .and_then(|value| value.as_str())
        .ok_or_else(|| anyhow::anyhow!("config.json missing model_type"))?;
    let architecture = ModelArchitecture::from_model_type(model_type)?;
    if architecture == ModelArchitecture::DiffusionGemma {
        let cfg = DiffusionGemmaConfig::from_loader(&loader)
            .context("DiffusionGemmaConfig::from_loader")?;
        let vision_input = ironmlx_lm::models::diffusion_gemma::vision_input_config(&cfg)?;
        let generation_config = DiffusionGemmaGenerationConfig::from_loader(&loader)
            .context("DiffusionGemmaGenerationConfig::from_loader")?;
        let model_impl = run_load_section(|| DiffusionGemmaModel::from_loader(&loader))
            .context("DiffusionGemmaModel::from_loader")?;
        before_engine_start(tracker)?;
        let state = crate::core::diffusion_execution::build_diffusion_gemma_app_state(
            model_impl,
            tokenizer,
            generation_config,
            model.id.clone(),
            static_memory_estimate.total_cold_bytes(),
            vision_input,
            model.sampling_defaults.temperature,
        );
        return Ok(EngineVariant::DiffusionGemma(state));
    }
    let mtp_config = resolve_engine_mtp_config(model, architecture, loader.config_raw_value())?;
    let prompt_lookup = model
        .prompt_lookup
        .map(PromptLookupConfig::validate)
        .transpose()?;
    let scheduler_config = model
        .scheduler_runtime_profile
        .as_ref()
        .context("causal engine model is missing scheduler runtime profile")?
        .config;
    let paged_prefix_cache = runtime.paged_prefix_cache_config(&model.id, scheduler_config)?;
    let prefix_lru_cache = runtime.prefix_lru_cache_config(paged_prefix_cache.as_ref())?;

    let vision_input = Some(VisionInputConfig::from_causal_loader(
        architecture,
        &loader,
        runtime.max_image_pixels,
    )?);
    match architecture {
        ModelArchitecture::Qwen35Dense => {
            let mut model_impl = run_load_section(|| Qwen35Model::from_loader(&loader))
                .context("Qwen35Model::from_loader")?;
            model_impl.configure_m1_profile(runtime.m1_profile);
            build_qwen35_engine(
                model_impl,
                tokenizer,
                model,
                runtime,
                static_memory_estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                mtp_config,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await
        }
        ModelArchitecture::Qwen35Moe => {
            if ironmlx_lm::models::is_qwen36_moe_config(loader.config_raw_value()) {
                let model_impl = run_load_section(|| Qwen36MoeModel::from_loader(&loader))
                    .context("Qwen36MoeModel::from_loader")?;
                build_qwen36_moe_engine(
                    model_impl,
                    tokenizer,
                    model,
                    runtime,
                    static_memory_estimate,
                    paged_prefix_cache,
                    prefix_lru_cache,
                    mtp_config,
                    prompt_lookup,
                    vision_input,
                    tracker,
                )
                .await
            } else {
                let model_impl = run_load_section(|| Qwen35MoeModel::from_loader(&loader))
                    .context("Qwen35MoeModel::from_loader")?;
                build_qwen35_moe_engine(
                    model_impl,
                    tokenizer,
                    model,
                    runtime,
                    static_memory_estimate,
                    paged_prefix_cache,
                    prefix_lru_cache,
                    mtp_config,
                    prompt_lookup,
                    vision_input,
                    tracker,
                )
                .await
            }
        }
        ModelArchitecture::Gemma4 => {
            let model_impl = run_load_section(|| Gemma4Model::from_loader(&loader))
                .context("Gemma4Model::from_loader")?;
            crate::core::resident_weights::pin_derived_weights(
                &model.id,
                model_impl.derived_weight_arrays(),
            );
            if let Some(mtp_config) = mtp_config {
                let state = build_gemma4_drafter_causal_state(
                    model_impl,
                    tokenizer,
                    model,
                    runtime,
                    static_memory_estimate,
                    paged_prefix_cache,
                    prefix_lru_cache,
                    mtp_config,
                    prompt_lookup,
                    vision_input,
                    tracker,
                )
                .await?;
                Ok(EngineVariant::Gemma4Drafter(Box::new(state)))
            } else if let Some(prompt_lookup) = prompt_lookup {
                let state = build_prompt_lookup_causal_state(
                    model_impl,
                    tokenizer,
                    model,
                    runtime,
                    static_memory_estimate,
                    paged_prefix_cache,
                    prefix_lru_cache,
                    prompt_lookup,
                    vision_input,
                    tracker,
                )
                .await?;
                Ok(EngineVariant::Gemma4(state))
            } else {
                let state = build_plain_causal_state(
                    model_impl,
                    tokenizer,
                    model,
                    runtime,
                    static_memory_estimate,
                    paged_prefix_cache,
                    prefix_lru_cache,
                    vision_input,
                    tracker,
                )
                .await?;
                Ok(EngineVariant::Gemma4(state))
            }
        }
        ModelArchitecture::Qwen38FlashNext => {
            let Some(super::flash_load::FlashPlan::FlashNext(plan)) = flash_plan.as_ref() else {
                bail!("Flash-Next load plan missing");
            };
            let model_impl = plan.build_model(&loader, runtime.resident_weights)?;
            record_flash_residency(&model.id, runtime, model_impl.weight_residency_report());
            // The Flash loader already materialized the retained weights;
            // only the deferred vision tower remains cold.
            let mut estimate = StaticMemoryEstimate::from_allocated_weights(
                component_bytes.text,
                plan.vision_weight_bytes as usize,
            );
            estimate.allocated.vision = false;
            drop(loader);
            // Global App KV settings apply only to architectures whose
            // complete auxiliary state has qualified those storage formats.
            let mut flash_runtime = runtime.clone();
            flash_runtime.kv_cache_turboquant_bits = None;
            flash_runtime.active_kv_offload = crate::core::cache::ActiveKvOffloadConfig::disabled();
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                &flash_runtime,
                estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::Qwen38FlashNext(state))
        }
        ModelArchitecture::Qwen4Moe => {
            let Some(super::flash_load::FlashPlan::Qwen4(plan)) = flash_plan.as_ref() else {
                bail!("Qwen4 MoE load plan missing");
            };
            let mut model_impl =
                run_load_section(|| plan.build_model(&loader, runtime.resident_weights))?;
            // The Qwen4 loader already materialized the retained weights;
            // only the deferred vision tower remains cold.
            let mut estimate = StaticMemoryEstimate::from_allocated_weights(
                component_bytes.text,
                plan.vision_weight_bytes as usize,
            );
            estimate.allocated.vision = false;
            drop(loader);
            run_load_section(|| model_impl.finish_load())?;
            record_flash_residency(&model.id, runtime, model_impl.weight_residency_report());
            // Global App KV settings apply only to architectures whose
            // complete auxiliary state has qualified those storage formats.
            let mut qwen4_runtime = runtime.clone();
            qwen4_runtime.kv_cache_turboquant_bits = None;
            qwen4_runtime.active_kv_offload = crate::core::cache::ActiveKvOffloadConfig::disabled();
            if let Some(mtp) = mtp_config {
                let state = build_mtp_causal_state(
                    model_impl,
                    tokenizer,
                    model,
                    &qwen4_runtime,
                    estimate,
                    paged_prefix_cache,
                    prefix_lru_cache,
                    mtp,
                    None,
                    vision_input,
                    tracker,
                )
                .await?;
                return Ok(EngineVariant::Qwen4Moe(state));
            }
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                &qwen4_runtime,
                estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::Qwen4Moe(state))
        }
        ModelArchitecture::Glm4MoeLite => {
            let model_impl = run_load_section(|| Glm4MoeLiteModel::from_loader(&loader))
                .context("Glm4MoeLiteModel::from_loader")?;
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                runtime,
                static_memory_estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::Glm4MoeLite(state))
        }
        ModelArchitecture::Llama => {
            let model_impl = run_load_section(|| LlamaModel::from_loader(&loader))
                .context("LlamaModel::from_loader")?;
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                runtime,
                static_memory_estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::Llama(state))
        }
        ModelArchitecture::Inkling2 => {
            let model_impl =
                run_load_section(|| ironmlx_lm::models::Inkling2Model::from_loader(&loader))
                    .context("ironmlx_lm::models::Inkling2Model::from_loader")?;
            if let Some(mtp) = mtp_config {
                anyhow::ensure!(
                    prompt_lookup.is_none(),
                    "Inkling DSpark cannot share decoding with PromptLookup"
                );
                // KV quantization and active KV offload are daemon-wide defaults;
                // DSpark only runs on the native KV cache, so it opts out here
                // instead of failing the load.
                if runtime.kv_cache_turboquant_bits.is_some() || runtime.active_kv_offload.enabled {
                    tracing::warn!(
                        model = %model.id,
                        kv_quant = ?runtime.kv_cache_turboquant_bits,
                        active_kv_offload = runtime.active_kv_offload.enabled,
                        "Inkling DSpark uses the native KV cache; ignoring KV quantization and active KV offload for this model"
                    );
                }
                let path = mtp.model_dir.join("mtp.safetensors");
                let draft = run_load_section(|| {
                    let draft = ironmlx_lm::models::DFlash2DraftModel::from_inkling_sidecar(
                        &loader, &path,
                    )?;
                    draft.prewarm_on(&model_impl)?;
                    anyhow::Ok(draft)
                })
                .context("loading bundled Inkling DSpark")?;
                let draft_bytes = std::fs::metadata(&path)?.len() as usize;
                let estimate = StaticMemoryEstimate::from_allocated_weights(
                    component_bytes.text.saturating_add(draft_bytes),
                    component_bytes.vision,
                );
                let prefix_cache_disk = inkling_dspark_prefix_disk(
                    paged_prefix_cache.as_ref(),
                    prefix_lru_cache.as_ref(),
                    model,
                );
                before_engine_start(tracker)?;
                let state = crate::core::engine_state::build_dflash2_engine_with_options(
                    model_impl,
                    draft,
                    tokenizer,
                    model.id.clone(),
                    scheduler_config.prefill_chunk_size,
                    1,
                    scheduler_config.admission_deadline_ms,
                    1,
                    scheduler_config.admission_queue_max,
                    scheduler_config.max_cache_cap,
                    mtp.draft_tokens + 1,
                    crate::core::dflash2::DFlash2P2Options::default(),
                    None,
                    prefix_lru_cache,
                    prefix_cache_disk,
                    model
                        .scheduler_runtime_profile
                        .clone()
                        .context("missing Inkling scheduler runtime profile")?,
                    estimate,
                    vision_input.context("missing Inkling vision configuration")?,
                )
                .await?
                .with_sampling_defaults(model.sampling_defaults);
                return Ok(EngineVariant::Inkling2(state));
            }
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                runtime,
                static_memory_estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::Inkling2(state))
        }
        ModelArchitecture::MuseGlimmer => {
            let model_impl = run_load_section(|| MuseGlimmerModel::from_loader(&loader))
                .context("MuseGlimmerModel::from_loader")?;
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                runtime,
                static_memory_estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::MuseGlimmer(state))
        }
        ModelArchitecture::MiniCpmV46 => {
            let model_impl =
                run_load_section(|| ironmlx_lm::models::minicpmv4_6::model_from_loader(&loader))
                    .context("minicpmv4_6::model_from_loader")?;
            let state = build_plain_or_prompt_lookup_causal_state(
                model_impl,
                tokenizer,
                model,
                runtime,
                static_memory_estimate,
                paged_prefix_cache,
                prefix_lru_cache,
                prompt_lookup,
                vision_input,
                tracker,
            )
            .await?;
            Ok(EngineVariant::MiniCpmV46(state))
        }
        ModelArchitecture::DiffusionGemma => unreachable!("handled before causal runtime setup"),
    }
}

#[allow(clippy::too_many_arguments)]
async fn build_qwen35_engine(
    model_impl: Qwen35Model,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    mtp_config: Option<ResolvedEngineMtpConfig>,
    prompt_lookup: Option<PromptLookupConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<EngineVariant> {
    if let Some(mtp_config) = mtp_config {
        let state = build_mtp_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            mtp_config,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await?;
        Ok(EngineVariant::Qwen35(state))
    } else {
        let state = build_plain_or_prompt_lookup_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await?;
        Ok(EngineVariant::Qwen35(state))
    }
}

#[allow(clippy::too_many_arguments)]
async fn build_qwen35_moe_engine(
    model_impl: Qwen35MoeModel,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    mtp_config: Option<ResolvedEngineMtpConfig>,
    prompt_lookup: Option<PromptLookupConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<EngineVariant> {
    if let Some(mtp_config) = mtp_config {
        let state = build_mtp_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            mtp_config,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await?;
        Ok(EngineVariant::Qwen35Moe(state))
    } else {
        let state = build_plain_or_prompt_lookup_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await?;
        Ok(EngineVariant::Qwen35Moe(state))
    }
}

#[allow(clippy::too_many_arguments)]
async fn build_qwen36_moe_engine(
    model_impl: Qwen36MoeModel,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    mtp_config: Option<ResolvedEngineMtpConfig>,
    prompt_lookup: Option<PromptLookupConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<EngineVariant> {
    if let Some(mtp_config) = mtp_config {
        let state = build_mtp_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            mtp_config,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await?;
        Ok(EngineVariant::Qwen36Moe(state))
    } else {
        let state = build_plain_or_prompt_lookup_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await?;
        Ok(EngineVariant::Qwen36Moe(state))
    }
}

/// The disk store behind an Inkling DSpark engine's prefix cache: the pool's
/// SSD prefix cache directory and size limit, as the ordinary channel of the
/// same model uses them. None without an SSD directory or an in-memory cache,
/// which the store sits behind.
fn inkling_dspark_prefix_disk(
    paged_prefix_cache: Option<&PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<&PrefixLruCacheConfig>,
    model: &EngineModelConfig,
) -> Option<crate::core::cache::DFlash2PrefixDiskConfig> {
    let paged = paged_prefix_cache?;
    prefix_lru_cache?;
    Some(crate::core::cache::DFlash2PrefixDiskConfig {
        dir: paged.root.clone()?,
        disk_quota: paged.disk_quota.clone(),
        max_bytes: paged
            .max_disk_bytes
            .map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
        model_dir: model.path.clone(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn build_plain_or_prompt_lookup_causal_state<M>(
    model_impl: M,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    prompt_lookup: Option<PromptLookupConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<AppState<M>>
where
    M: Model + ironmlx_lm::core::vision::DenseVlMethods + Send + 'static,
{
    if let Some(prompt_lookup) = prompt_lookup {
        build_prompt_lookup_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            prompt_lookup,
            vision_input,
            tracker,
        )
        .await
    } else {
        build_plain_causal_state(
            model_impl,
            tokenizer,
            model,
            runtime,
            static_memory_estimate,
            paged_prefix_cache,
            prefix_lru_cache,
            vision_input,
            tracker,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn build_plain_causal_state<M>(
    model_impl: M,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<AppState<M>>
where
    M: Model + ironmlx_lm::core::vision::DenseVlMethods + Send + 'static,
{
    before_engine_start(tracker)?;
    let profile = model
        .scheduler_runtime_profile
        .clone()
        .context("causal engine model is missing scheduler runtime profile")?;
    let state = crate::core::engine_state::build_plain_app_state(
        model_impl,
        tokenizer,
        model.id.clone(),
        profile.config.prefill_chunk_size,
        profile.config.b_max,
        profile.config.admission_deadline_ms,
        profile.config.admission_queue_max,
        profile.config.max_cache_cap,
        profile.config.decode_cadence_mid_chunk_cap,
        runtime.kv_cache_turboquant_bits,
        profile,
        runtime.scheduler_autotune_report,
        vision_input,
        paged_prefix_cache,
        prefix_lru_cache,
        static_memory_estimate,
        runtime.active_kv_offload.clone(),
    )
    .await?;
    Ok(state.with_sampling_defaults(model.sampling_defaults))
}

#[allow(clippy::too_many_arguments)]
async fn build_prompt_lookup_causal_state<M>(
    model_impl: M,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    prompt_lookup: PromptLookupConfig,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<AppState<M>>
where
    M: Model + ironmlx_lm::core::vision::DenseVlMethods + Send + 'static,
{
    before_engine_start(tracker)?;
    let profile = model
        .scheduler_runtime_profile
        .clone()
        .context("causal engine model is missing scheduler runtime profile")?;
    let state = crate::core::engine_state::build_prompt_lookup_app_state(
        model_impl,
        prompt_lookup,
        tokenizer,
        model.id.clone(),
        profile.config.prefill_chunk_size,
        profile.config.b_max,
        profile.config.admission_deadline_ms,
        profile.config.admission_queue_max,
        profile.config.max_cache_cap,
        profile.config.decode_cadence_mid_chunk_cap,
        runtime.kv_cache_turboquant_bits,
        profile,
        runtime.scheduler_autotune_report,
        vision_input,
        paged_prefix_cache,
        prefix_lru_cache,
        static_memory_estimate,
        runtime.active_kv_offload.clone(),
    )
    .await?;
    Ok(state.with_sampling_defaults(model.sampling_defaults))
}

#[allow(clippy::too_many_arguments)]
async fn build_mtp_causal_state<M>(
    model_impl: M,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    mut static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    mtp_config: ResolvedEngineMtpConfig,
    prompt_lookup: Option<PromptLookupConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<AppState<M>>
where
    M: Model + ironmlx_lm::core::vision::DenseVlMethods + MtpSpeculativeModel + Send + 'static,
    M::MtpHead: Send + 'static,
{
    before_draft_weights(tracker)?;
    let observer = tracker.observer();
    let mtp_loader =
        run_load_section(|| Loader::open_mtp_with(&mtp_config.model_dir, &observer))
            .with_context(|| format!("Loader::open_mtp {}", mtp_config.model_dir.display()))?;
    static_memory_estimate.set_allocated_speculative_weights(mtp_loader.loaded_tensor_bytes());
    let mtp = run_load_section(|| model_impl.load_mtp_head(&mtp_loader))
        .with_context(|| format!("loading MTP head from {}", mtp_config.model_dir.display()))?;
    before_engine_start(tracker)?;
    let profile = model
        .scheduler_runtime_profile
        .clone()
        .context("causal engine model is missing scheduler runtime profile")?;
    if model_impl.mtp_startup_warmup() {
        run_load_section(|| {
            crate::core::single_request::run_mtp_startup_warmup(
                &model_impl,
                &mtp,
                &tokenizer,
                mtp_config.draft_tokens,
                profile.config.prefill_chunk_size,
                profile.config.b_max,
            )
        })
        .context("MTP startup warmup")?;
    }
    let state = crate::core::engine_state::build_mtp_app_state(
        model_impl,
        mtp,
        mtp_config.draft_tokens,
        prompt_lookup,
        tokenizer,
        model.id.clone(),
        profile.config.prefill_chunk_size,
        profile.config.b_max,
        profile.config.admission_deadline_ms,
        profile.config.admission_queue_max,
        profile.config.max_cache_cap,
        profile.config.decode_cadence_mid_chunk_cap,
        runtime.kv_cache_turboquant_bits,
        profile,
        runtime.scheduler_autotune_report,
        vision_input,
        paged_prefix_cache,
        prefix_lru_cache,
        static_memory_estimate,
        runtime.active_kv_offload.clone(),
    )
    .await?;
    Ok(state.with_sampling_defaults(model.sampling_defaults))
}

#[allow(clippy::too_many_arguments)]
async fn build_gemma4_drafter_causal_state(
    model_impl: Gemma4Model,
    tokenizer: Tokenizer,
    model: &EngineModelConfig,
    runtime: &EngineRuntimeOptions,
    mut static_memory_estimate: StaticMemoryEstimate,
    paged_prefix_cache: Option<PagedPrefixCacheConfig>,
    prefix_lru_cache: Option<PrefixLruCacheConfig>,
    mtp_config: ResolvedEngineMtpConfig,
    prompt_lookup: Option<PromptLookupConfig>,
    vision_input: Option<VisionInputConfig>,
    tracker: &LoadTracker,
) -> Result<Gemma4DrafterAppState> {
    before_draft_weights(tracker)?;
    let observer = tracker.observer();
    let drafter_loader =
        run_load_section(|| Loader::open_gemma4_drafter_with(&mtp_config.model_dir, &observer))
            .with_context(|| {
                format!(
                    "Loader::open_gemma4_drafter {}",
                    mtp_config.model_dir.display()
                )
            })?;
    static_memory_estimate.set_allocated_speculative_weights(drafter_loader.loaded_tensor_bytes());
    let drafter = run_load_section(|| {
        ironmlx_lm::models::gemma4::Gemma4AssistantModel::from_loader(&drafter_loader)
    })
    .with_context(|| {
        format!(
            "loading Gemma4 assistant drafter from {}",
            mtp_config.model_dir.display()
        )
    })?;
    before_engine_start(tracker)?;
    let profile = model
        .scheduler_runtime_profile
        .clone()
        .context("causal engine model is missing scheduler runtime profile")?;
    let state = crate::core::engine_state::build_gemma4_drafter_app_state(
        model_impl,
        drafter,
        mtp_config.draft_tokens,
        prompt_lookup,
        tokenizer,
        model.id.clone(),
        profile.config.prefill_chunk_size,
        profile.config.b_max,
        profile.config.admission_deadline_ms,
        profile.config.admission_queue_max,
        profile.config.max_cache_cap,
        profile.config.decode_cadence_mid_chunk_cap,
        runtime.kv_cache_turboquant_bits,
        profile,
        runtime.scheduler_autotune_report,
        vision_input,
        paged_prefix_cache,
        prefix_lru_cache,
        static_memory_estimate,
        runtime.active_kv_offload.clone(),
    )
    .await?;
    Ok(state.with_sampling_defaults(model.sampling_defaults))
}

#[derive(Debug, Serialize)]
pub struct EngineModelControlResult {
    pub id: String,
    load_policy: EngineLoadPolicy,
    pinned: bool,
    pub state: EngineRuntimeState,
    #[serde(skip_serializing_if = "Option::is_none")]
    unload_reason: Option<EngineUnloadReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error: Option<String>,
    load_attempts: u64,
    request_count: u64,
}

#[derive(Debug, Serialize)]
pub struct EnginePoolHealth {
    ane: health::AneHealth,
    status: health::HealthStatus,
    degraded_reasons: Vec<health::HealthDegradedReason>,
    mode: &'static str,
    default_model: Option<String>,
    max_loaded_models: Option<usize>,
    loaded_models: usize,
    models: Vec<EngineModelHealth>,
    process_governor: crate::core::process_memory::MemoryGovernorSnapshot,
    prefix_store: crate::core::cache::AsyncPrefixStoreStats,
    version: &'static str,
}

#[derive(Debug, Serialize)]
struct EngineModelHealth {
    id: String,
    load_policy: EngineLoadPolicy,
    pinned: bool,
    state: EngineRuntimeState,
    #[serde(skip_serializing_if = "Option::is_none")]
    unload_reason: Option<EngineUnloadReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loaded_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_used_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    load_started_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failed_unix_ms: Option<u64>,
    load_attempts: u64,
    request_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    loaded: Option<LoadedEngineHealth>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum LoadedEngineHealth {
    Embedding {
        metrics: super::embedding_execution::EmbeddingMetricsSnapshot,
        scheduler: &'static str,
        active_requests: usize,
        queued_requests: usize,
        queue_capacity: usize,
    },
    Decision {
        scheduler: &'static str,
        active_requests: usize,
        queued_requests: usize,
        queue_capacity: usize,
        metrics: super::decision_execution::DecisionMetricsSnapshot,
    },
    Audio {
        scheduler: &'static str,
        active_requests: usize,
        queued_requests: usize,
        queue_capacity: usize,
    },
    Causal(Box<health::HealthSnapshot>),
    DiffusionGemma {
        scheduler: &'static str,
        active_requests: usize,
        queued_requests: usize,
        queue_capacity: usize,
    },
    ImageGeneration {
        scheduler: &'static str,
        active_requests: usize,
        queued_requests: usize,
        queue_capacity: usize,
    },
}

impl LoadedEngineHealth {
    fn max_position_embeddings(&self) -> i32 {
        match self {
            Self::Causal(snapshot) => snapshot.model.max_position_embeddings,
            Self::DiffusionGemma { .. }
            | Self::ImageGeneration { .. }
            | Self::Audio { .. }
            | Self::Decision { .. }
            | Self::Embedding { .. } => 0,
        }
    }
}

/// Points where [`TestLoadHook`] can hold a load so a test can act on it.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestLoadPause {
    /// A reload that has not registered in the load registry yet.
    BeforeRegistration,
    AfterPreparingMemory,
    ReadingWeights,
    BeforeDraftWeights,
    BeforeEngineStart,
    AfterEngineStart,
}

/// Replaces weight loading in tests: walks the stages and cancellation points
/// of a real load (through the same stage helpers) without reading weights,
/// and can pause at a [`TestLoadPause`] until released.
#[cfg(any(test, feature = "test-support"))]
pub struct TestLoadHook {
    #[cfg(test)]
    flash_budget_bytes: std::sync::OnceLock<usize>,
    /// Machine room to report to the next loads beside a Flash engine, one
    /// sample after another; real samples follow once they are used up.
    #[cfg(test)]
    machine_rooms: std::sync::Mutex<std::collections::VecDeque<usize>>,
    pause_at: std::sync::Mutex<Option<TestLoadPause>>,
    reached_sender: tokio::sync::mpsc::UnboundedSender<TestLoadPause>,
    reached: Mutex<tokio::sync::mpsc::UnboundedReceiver<TestLoadPause>>,
    release: Notify,
    loads_started: AtomicUsize,
    fail_with: std::sync::Mutex<Option<fn() -> anyhow::Error>>,
    joins: watch::Sender<usize>,
}

#[cfg(any(test, feature = "test-support"))]
impl TestLoadHook {
    fn new() -> Self {
        let (reached_sender, reached) = tokio::sync::mpsc::unbounded_channel();
        Self {
            #[cfg(test)]
            flash_budget_bytes: std::sync::OnceLock::new(),
            #[cfg(test)]
            machine_rooms: Default::default(),
            pause_at: std::sync::Mutex::new(None),
            reached_sender,
            reached: Mutex::new(reached),
            release: Notify::new(),
            loads_started: AtomicUsize::new(0),
            fail_with: std::sync::Mutex::new(None),
            joins: watch::channel(0).0,
        }
    }

    /// Wait until `count` callers in all have joined a slot load another
    /// caller started.
    pub async fn wait_joins(&self, count: usize) {
        let mut joins = self.joins.subscribe();
        tokio::time::timeout(
            Duration::from_secs(10),
            joins.wait_for(|joined| *joined >= count),
        )
        .await
        .expect("callers join the load")
        .expect("hook alive");
    }

    fn note_join(&self) {
        self.joins.send_modify(|joined| *joined += 1);
    }

    /// Fail later loads with this error once they have read the weights.
    pub fn fail_with(&self, error: Option<fn() -> anyhow::Error>) {
        *self.fail_with.lock().unwrap() = error;
    }

    pub fn pause_at(&self, pause: Option<TestLoadPause>) {
        *self.pause_at.lock().unwrap() = pause;
    }

    /// The pause point a load is now held at.
    pub async fn wait_reached(&self) -> TestLoadPause {
        tokio::time::timeout(Duration::from_secs(10), self.reached.lock().await.recv())
            .await
            .expect("load reaches its pause point")
            .expect("hook alive")
    }

    /// Let the held load continue.
    pub fn release(&self) {
        self.release.notify_one();
    }

    /// Loads that got past the load gate and memory preparation.
    pub fn loads_started(&self) -> usize {
        self.loads_started.load(Ordering::SeqCst)
    }

    async fn pause(&self, at: TestLoadPause) {
        let paused = *self.pause_at.lock().unwrap() == Some(at);
        if paused {
            self.reached_sender
                .send(at)
                .expect("test holds the receiver");
            self.release.notified().await;
        }
    }

    async fn load(
        &self,
        model: &EngineModelConfig,
        tracker: &LoadTracker,
    ) -> Result<EngineVariant> {
        self.loads_started.fetch_add(1, Ordering::SeqCst);
        tracker.enter_stage(LoadStage::ReadingWeights);
        tracker.set_component_estimate(WeightComponent::Main, 1024);
        if model.mtp.is_some() {
            tracker.set_component_estimate(WeightComponent::Draft, 128);
        }
        let observer = tracker.observer();
        observer.begin_weights(WeightComponent::Main, 1000);
        observer.add_weight_bytes(500);
        self.pause(TestLoadPause::ReadingWeights).await;
        let fail_with = *self.fail_with.lock().unwrap();
        if let Some(error) = fail_with {
            return Err(error());
        }
        // The loader checks for cancellation after every weight chunk.
        tracker.checkpoint()?;
        observer.add_weight_bytes(500);
        after_main_weights(tracker);
        if model.mtp.is_some() {
            self.pause(TestLoadPause::BeforeDraftWeights).await;
            before_draft_weights(tracker)?;
            observer.begin_weights(WeightComponent::Draft, 100);
            observer.add_weight_bytes(100);
            tracker.checkpoint()?;
        }
        self.pause(TestLoadPause::BeforeEngineStart).await;
        before_engine_start(tracker)?;
        self.pause(TestLoadPause::AfterEngineStart).await;
        Ok(EngineVariant::Test(TestEngine {
            model_weight_bytes: 1000,
            runtime_usage: Arc::default(),
            files_changed: Arc::default(),
        }))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn loaded_flash_reservation_uses_active_storage_contract() {
        use ironmlx_lm::core::{active_pages::ActivePagesStats, paging_stats::PagingTelemetry};
        let flash = ironmlx_lm::models::qwen4_exp::load_plan::flash_cache_cost;
        let qwen4 = ironmlx_lm::models::qwen4_moe::load_plan::model_cache_cost;
        let paging = PagingTelemetry::new(false);
        assert_eq!(
            super::flash_reserved_peak(4usize << 30, 2, 32768, Some(&paging), flash),
            (4usize << 30) + 2 * (32768 * 71_040 + (2usize << 30))
        );
        paging.attach_active_state(std::sync::Arc::new(ActivePagesStats::default()));
        assert_eq!(
            super::flash_reserved_peak(4usize << 30, 2, 32768, Some(&paging), flash),
            11usize << 30
        );
        assert_eq!(
            super::flash_reserved_peak(4usize << 30, 2, 32768, None, flash),
            (4usize << 30) + 2 * (32768 * 71_040 + (2usize << 30))
        );
        // Qwen4 charges its own attention-history cost.
        assert_eq!(
            super::flash_reserved_peak(4usize << 30, 1, 32768, None, qwen4),
            (4usize << 30) + 32768 * qwen4(false).0 as usize + (2usize << 30)
        );
    }

    use super::EngineModelCapabilities;
    use ironmlx_lm::models::ModelArchitecture;
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use crate::core::runtime_config::SamplingDefaults;
    use crate::core::scheduler_autotune::{
        SchedulerAutotuneProfileConfig, SchedulerAutotuneRuntimeProfile,
        SchedulerAutotuneRuntimeProfileMetadata, SCHEDULER_AUTOTUNE_SCHEMA_VERSION,
    };

    use super::{
        decide_engine_pool_capacity, estimated_engine_weight_bytes, estimated_model_weight_bytes,
        unix_time_ms, validate_engine_model_config, EngineLoadPolicy, EngineLoadTrigger,
        EngineModelConfig, EngineModelManifest, EngineMtpSettings, EnginePoolCapacityDecision,
        EnginePoolCapacityPolicy, EnginePoolConfig, EnginePoolManifest, EnginePoolMemoryLimits,
        EnginePoolState, EngineRegistry, EngineRegistryError, EngineRuntimeOptions,
        EngineRuntimeState, EngineSlot, EngineSlotState, ModelSnapshotUseLease, ModelTtlCandidate,
    };
    use tokio::sync::{Mutex, Notify};

    fn model(id: &str) -> EngineModelManifest {
        EngineModelManifest {
            audio: None,
            decision: None,
            id: id.to_string(),
            path: PathBuf::from(format!("/models/{id}")),
            load_policy: EngineLoadPolicy::Lazy,
            default: false,
            scheduler_profile: None,
            mtp_model_dir: None,
            mtp_draft_tokens: None,
            prompt_lookup: None,
            ngram_table: None,
            kv_precision: None,
        }
    }

    fn profile_config() -> SchedulerAutotuneProfileConfig {
        SchedulerAutotuneProfileConfig {
            b_max: 1,
            prefill_chunk_size: 512,
            admission_deadline_ms: 5,
            admission_queue_max: 4,
            max_cache_cap: 1024,
            decode_cadence_mid_chunk_cap: 128,
        }
    }

    fn runtime_profile() -> SchedulerAutotuneRuntimeProfile {
        SchedulerAutotuneRuntimeProfile {
            schema_version: SCHEDULER_AUTOTUNE_SCHEMA_VERSION,
            model_name: "test-model".to_string(),
            hardware_label: "test-host".to_string(),
            runtime_context:
                crate::core::scheduler_autotune::SchedulerAutotuneRuntimeContext::local_default(
                    1024,
                ),
            config: profile_config(),
            rules: Vec::new(),
            metadata: SchedulerAutotuneRuntimeProfileMetadata::synthetic(0),
        }
    }

    fn runtime_config() -> EngineRuntimeOptions {
        EngineRuntimeOptions {
            resident_weights: Default::default(),
            m1_profile: ironmlx_core::m1_profile::M1ProfileMode::Off,
            kv_cache_turboquant_bits: None,
            scheduler_autotune_report: false,
            paged_prefix_cache: None,
            prefix_lru_cache_max_bytes: None,
            max_image_pixels: None,
            model_ttl: None,
            memory_limits: EnginePoolMemoryLimits::default(),
            active_kv_offload: crate::core::cache::ActiveKvOffloadConfig::disabled(),
        }
    }

    fn model_config(id: &str, path: &Path, load_policy: EngineLoadPolicy) -> EngineModelConfig {
        EngineModelConfig {
            audio: None,
            decision: None,
            id: id.to_string(),
            path: path.to_path_buf(),
            load_policy,
            default: false,
            pinned: false,
            scheduler_runtime_profile: Some(runtime_profile()),
            scheduler_profile_kind: None,
            mtp: None,
            prompt_lookup: None,
            ngram_table: None,
            kv_precision: None,
            sampling_defaults: SamplingDefaults::default(),
            default_max_output_tokens: None,
            capabilities: EngineModelCapabilities::for_architecture(
                ModelArchitecture::Qwen35Dense,
                false,
            ),
        }
    }

    #[test]
    fn inkling_dspark_uses_the_pool_ssd_prefix_cache() {
        use super::inkling_dspark_prefix_disk;
        use crate::core::cache::{PagedPrefixCacheConfig, PrefixLruCacheConfig};
        let model = model_config(
            "inkling",
            Path::new("/models/inkling"),
            EngineLoadPolicy::Lazy,
        );
        let ssd = PagedPrefixCacheConfig::new_with_max_disk_bytes(
            "/cache",
            "inkling",
            256,
            64,
            Some(4 << 30),
        )
        .unwrap();
        let memory = PrefixLruCacheConfig::new(1 << 30).unwrap();
        assert_eq!(
            inkling_dspark_prefix_disk(Some(&ssd), Some(&memory), &model),
            Some(crate::core::cache::DFlash2PrefixDiskConfig {
                dir: PathBuf::from("/cache"),
                disk_quota: None,
                max_bytes: Some(4 << 30),
                model_dir: PathBuf::from("/models/inkling"),
            })
        );
        // The disk store sits behind the in-memory cache and needs a directory.
        assert_eq!(inkling_dspark_prefix_disk(Some(&ssd), None, &model), None);
        let memory_only = PagedPrefixCacheConfig::memory_only("inkling", 256, 64).unwrap();
        assert_eq!(
            inkling_dspark_prefix_disk(Some(&memory_only), Some(&memory), &model),
            None
        );
        assert_eq!(
            inkling_dspark_prefix_disk(None, Some(&memory), &model),
            None
        );
    }

    fn write_minimal_model_config(model_type: &str) -> PathBuf {
        // Wall-clock nanoseconds alone collide between parallel tests (macOS
        // reports microseconds), letting one test overwrite another's model.
        let dir = std::env::temp_dir().join(format!(
            "ironmlx-engine-pool-test-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp model dir");
        std::fs::write(
            dir.join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .expect("write config");
        dir
    }

    #[test]
    fn recovered_pressure_does_not_evict_but_unrecovered_pressure_does() {
        use crate::core::process_memory::{
            HostVmStatistics, MemoryGovernorConfig, MemoryTelemetry, PressureLevel,
            ProcessMemoryGovernor,
        };
        let gib = |x: usize| x * 1024 * 1024 * 1024;
        let config = MemoryGovernorConfig::default();
        let governor = ProcessMemoryGovernor::new(config).unwrap();
        let sample = |used| MemoryTelemetry {
            total_ram_bytes: gib(32),
            phys_footprint_bytes: Some(gib(used)),
            mlx_active_bytes: Some(gib(used)),
            mlx_cache_bytes: Some(0),
            metal_limit_bytes: Some(gib(24)),
            vm: Some(HostVmStatistics {
                free_bytes: gib(8),
                inactive_bytes: gib(2),
                active_bytes: gib(4),
                active_file_bytes: 0,
                wired_bytes: gib(6),
            }),
        };
        let peak = governor.update(sample(28));
        assert_eq!(peak.pressure_level, PressureLevel::Emergency);
        assert!(super::idle_eviction_needed(peak, config));
        let not_recovered = governor.update(sample(21));
        assert!(
            super::idle_eviction_needed(not_recovered, config),
            "hysteresis must still reclaim above recovery watermark"
        );
        let recovered = governor.update(sample(14));
        println!(
            "RECOVERY_TRACE peak={peak:?} unrecovered={not_recovered:?} recovered={recovered:?}"
        );
        assert_eq!(recovered.pressure_level, PressureLevel::Emergency);
        assert!(!super::idle_eviction_needed(recovered, config), "fresh usage below recovery watermark must not evict an idle model merely because the pressure grade is cooling down");
    }

    #[test]
    fn audio_load_estimate_covers_auxiliary_weights_and_frontend() {
        let root = write_minimal_model_config("unused_for_audio");
        let derived = root.join("derived");
        std::fs::create_dir_all(&derived).unwrap();
        std::fs::write(root.join("model.safetensors"), [0; 17]).unwrap();
        std::fs::write(derived.join("auxiliary.safetensors"), [0; 23]).unwrap();
        let mut config = model_config("tts", &root, EngineLoadPolicy::Lazy);
        config.audio = Some(super::super::audio_execution::AudioModelResources {
            derived_resources: derived,
            resource_lock: root.join("lock.json"),
            wetext_fsts: root.join("fsts"),
            unidic_dir: root.join("unidic"),
            execution: Default::default(),
        });
        config.scheduler_runtime_profile = None;
        config.capabilities = EngineModelCapabilities::audio();
        assert_eq!(
            estimated_engine_weight_bytes(&config).unwrap(),
            40 + 1024 * 1024 * 1024
        );
        assert!(validate_engine_model_config(&config).is_ok());
        config.sampling_defaults.temperature = Some(0.5);
        assert!(validate_engine_model_config(&config).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pressure_never_unloads_the_last_model_short_of_an_emergency() {
        use crate::core::process_memory::PressureLevel;
        // Several models: the least recently used idle one goes, as before.
        assert!(super::pressure_may_evict_idle_engine(
            PressureLevel::Hard,
            2
        ));
        assert!(super::pressure_may_evict_idle_engine(
            PressureLevel::Hard,
            3
        ));
        // The only model stays loaded between its requests.
        assert!(!super::pressure_may_evict_idle_engine(
            PressureLevel::Hard,
            1
        ));
        assert!(!super::pressure_may_evict_idle_engine(
            PressureLevel::Hard,
            0
        ));
        // Over the ceiling, everything idle may go.
        assert!(super::pressure_may_evict_idle_engine(
            PressureLevel::Emergency,
            1
        ));
    }

    #[test]
    fn idle_eviction_preserves_recovery_hysteresis_reservations_and_fail_closed() {
        use crate::core::process_memory::{
            MemoryGovernorConfig, MemoryGovernorSnapshot, PressureLevel,
        };
        let config = MemoryGovernorConfig::default();
        let gib = 1024 * 1024 * 1024;
        let base = MemoryGovernorSnapshot {
            pressure_level: PressureLevel::Hard,
            current_usage_bytes: 14 * gib,
            effective_ceiling_bytes: 24 * gib,
            telemetry_degraded: false,
            ..Default::default()
        };
        let watermark = (base.effective_ceiling_bytes as f64 * config.recovery_ratio) as usize;
        assert!(!super::idle_eviction_needed(base, config));
        assert!(!super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                current_usage_bytes: watermark,
                ..base
            },
            config
        ));
        assert!(super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                current_usage_bytes: watermark + 1,
                ..base
            },
            config
        ));
        assert!(super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                reserved_bytes: 8 * gib,
                ..base
            },
            config
        ));
        assert!(!super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                reserved_bytes: 8 * gib,
                model_load_reserved_bytes: 8 * gib,
                ..base
            },
            config
        ));
        assert!(super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                telemetry_degraded: true,
                ..base
            },
            config
        ));
        assert!(super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                effective_ceiling_bytes: 0,
                ..base
            },
            config
        ));
        assert!(!super::idle_eviction_needed(
            MemoryGovernorSnapshot {
                pressure_level: PressureLevel::Soft,
                current_usage_bytes: 23 * gib,
                ..base
            },
            config
        ));
        println!("EVICTION_BOUNDARIES recovery={watermark} equality=keep above=evict general_reservation=evict pending_load_subset=keep degraded=fail_closed");
    }

    #[test]
    fn snapshot_use_lease_blocks_exclusive_cleanup_until_released() {
        let root = write_minimal_model_config("qwen3_5");
        std::fs::remove_dir_all(&root).expect("reset temp root");
        let commit = "a".repeat(40);
        let snapshot = root
            .join("huggingface")
            .join("org--model")
            .join("snapshots")
            .join(&commit);
        std::fs::create_dir_all(&snapshot).expect("create snapshot");

        let lease = ModelSnapshotUseLease::acquire(&snapshot)
            .expect("acquire snapshot use lease")
            .expect("new layout must use a lease");
        let lock_path = snapshot
            .parent()
            .expect("snapshots")
            .parent()
            .expect("repository")
            .join(".locks")
            .join(format!("{commit}.use.lock"));
        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .expect("open contender");
        // SAFETY: `contender` owns a valid descriptor for the duration of this check.
        let blocked = unsafe { libc::flock(contender.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_ne!(blocked, 0);

        drop(lease);
        // SAFETY: `contender` remains open until the end of the test.
        let acquired = unsafe { libc::flock(contender.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(acquired, 0);
        // SAFETY: `contender` still owns the locked descriptor.
        unsafe {
            libc::flock(contender.as_raw_fd(), libc::LOCK_UN);
        }
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn engine_model_accepts_neural_and_prompt_lookup_sources_together() {
        let model_dir = write_minimal_model_config("qwen3_5");
        let mut config = model_config("dual-source", &model_dir, EngineLoadPolicy::Lazy);
        config.mtp = Some(EngineMtpSettings {
            model_dir: model_dir.clone(),
            draft_tokens: Some(2),
        });
        config.prompt_lookup = Some(crate::core::prompt_lookup::PromptLookupConfig::default());

        validate_engine_model_config(&config).expect("hybrid sources are valid");

        std::fs::remove_dir_all(model_dir).expect("cleanup");
    }

    #[test]
    #[cfg(unix)]
    fn model_weight_estimate_follows_hugging_face_snapshot_symlinks() {
        use std::os::unix::fs::symlink;

        let model_dir = write_minimal_model_config("qwen3_5");
        let blob = model_dir.join("weight-blob");
        std::fs::write(&blob, vec![0_u8; 4096]).expect("write weight blob");
        symlink(&blob, model_dir.join("model.safetensors")).expect("symlink weight shard");

        assert_eq!(estimated_model_weight_bytes(&model_dir).unwrap(), 4096);
    }

    #[test]
    fn engine_weight_estimate_includes_mtp_weights_without_double_counting_roots() {
        let base_dir = write_minimal_model_config("qwen3_5");
        let mtp_dir = write_minimal_model_config("qwen3_5_mtp");
        std::fs::write(base_dir.join("model.safetensors"), vec![0_u8; 4096])
            .expect("write base weights");
        std::fs::write(mtp_dir.join("model.safetensors"), vec![0_u8; 1024])
            .expect("write mtp weights");
        let mut config = model_config("qwen", &base_dir, EngineLoadPolicy::Lazy);
        config.mtp = Some(EngineMtpSettings {
            model_dir: mtp_dir.clone(),
            draft_tokens: Some(2),
        });

        assert_eq!(estimated_engine_weight_bytes(&config).unwrap(), 5120);

        config.mtp = Some(EngineMtpSettings {
            model_dir: base_dir.clone(),
            draft_tokens: Some(2),
        });
        assert_eq!(estimated_engine_weight_bytes(&config).unwrap(), 4096);

        std::fs::remove_dir_all(base_dir).ok();
        std::fs::remove_dir_all(mtp_dir).ok();
    }

    #[test]
    fn registry_rejects_duplicate_model_ids() {
        let manifest = EnginePoolManifest {
            default_model: None,
            max_loaded_models: None,
            models: vec![model("alpha"), model("alpha")],
        };

        let err = EngineRegistry::new(manifest).expect_err("duplicate ids must be rejected");

        assert!(matches!(
            err,
            EngineRegistryError::DuplicateModelId { id } if id == "alpha"
        ));
    }

    #[test]
    fn registry_uses_single_enabled_model_as_implicit_default() {
        let manifest = EnginePoolManifest {
            default_model: None,
            max_loaded_models: None,
            models: vec![model("alpha")],
        };
        let registry = EngineRegistry::new(manifest).expect("registry");

        assert_eq!(registry.resolve_model_id(None).expect("default"), "alpha");
        assert_eq!(
            registry.resolve_model_id(Some("alpha")).expect("explicit"),
            "alpha"
        );
    }

    #[test]
    fn registry_requires_default_when_multiple_models_are_enabled() {
        let manifest = EnginePoolManifest {
            default_model: None,
            max_loaded_models: None,
            models: vec![model("alpha"), model("beta")],
        };
        let registry = EngineRegistry::new(manifest).expect("registry");

        let err = registry
            .resolve_model_id(None)
            .expect_err("ambiguous default must fail");

        assert!(matches!(err, EngineRegistryError::AmbiguousDefault));
    }

    #[test]
    fn registry_routes_missing_request_to_declared_default_model() {
        let mut beta = model("beta");
        beta.default = true;
        let manifest = EnginePoolManifest {
            default_model: None,
            max_loaded_models: None,
            models: vec![model("alpha"), beta],
        };
        let registry = EngineRegistry::new(manifest).expect("registry");

        assert_eq!(registry.resolve_model_id(None).expect("default"), "beta");
    }

    #[test]
    fn registry_rejects_unknown_and_disabled_models() {
        let mut beta = model("beta");
        beta.load_policy = EngineLoadPolicy::Disabled;
        let manifest = EnginePoolManifest {
            default_model: Some("alpha".to_string()),
            max_loaded_models: None,
            models: vec![model("alpha"), beta],
        };
        let registry = EngineRegistry::new(manifest).expect("registry");

        let missing = registry
            .resolve_model_id(Some("missing"))
            .expect_err("unknown model");
        let disabled = registry
            .resolve_model_id(Some("beta"))
            .expect_err("disabled model");

        assert!(matches!(
            missing,
            EngineRegistryError::UnknownModel { id } if id == "missing"
        ));
        assert!(matches!(
            disabled,
            EngineRegistryError::ModelDisabled { id } if id == "beta"
        ));
    }

    #[test]
    fn registry_openai_model_list_excludes_disabled_models() {
        let mut beta = model("beta");
        beta.load_policy = EngineLoadPolicy::Disabled;
        let manifest = EnginePoolManifest {
            default_model: Some("alpha".to_string()),
            max_loaded_models: None,
            models: vec![model("alpha"), beta],
        };
        let registry = EngineRegistry::new(manifest).expect("registry");

        let ids: Vec<_> = registry
            .servable_models()
            .iter()
            .map(|model| model.id.as_str())
            .collect();

        assert_eq!(ids, vec!["alpha"]);
    }

    #[test]
    fn registry_rejects_manifest_with_no_enabled_models() {
        let mut alpha = model("alpha");
        alpha.load_policy = EngineLoadPolicy::Disabled;
        let manifest = EnginePoolManifest {
            default_model: None,
            max_loaded_models: None,
            models: vec![alpha],
        };

        let err = EngineRegistry::new(manifest).expect_err("no enabled models must fail");

        assert!(matches!(err, EngineRegistryError::NoEnabledModels));
    }

    #[test]
    fn registry_rejects_zero_engine_pool_capacity() {
        let manifest = EnginePoolManifest {
            default_model: None,
            max_loaded_models: Some(0),
            models: vec![model("alpha")],
        };

        let err = EngineRegistry::new(manifest).expect_err("zero capacity must fail");

        assert!(matches!(err, EngineRegistryError::InvalidMaxLoadedModels));
    }

    #[test]
    fn registry_rejects_preload_count_above_capacity() {
        let mut alpha = model("alpha");
        alpha.load_policy = EngineLoadPolicy::Preload;
        let mut beta = model("beta");
        beta.load_policy = EngineLoadPolicy::Preload;
        let manifest = EnginePoolManifest {
            default_model: Some("alpha".to_string()),
            max_loaded_models: Some(1),
            models: vec![alpha, beta],
        };

        let err = EngineRegistry::new(manifest).expect_err("preload capacity must fail");

        assert!(matches!(
            err,
            EngineRegistryError::PreloadCapacityExceeded {
                preload_count: 2,
                max_loaded_models: 1
            }
        ));
    }

    #[test]
    fn registry_dynamic_upsert_does_not_replace_existing_default_without_explicit_request() {
        let mut registry = EngineRegistry::empty(None).expect("registry");

        registry.upsert_model(model("alpha"), false).expect("alpha");
        registry.upsert_model(model("beta"), false).expect("beta");

        assert_eq!(registry.default_model(), Some("alpha"));
        assert!(registry.model("alpha").expect("alpha").default);
        assert!(!registry.model("beta").expect("beta").default);
    }

    #[test]
    fn registry_dynamic_upsert_preserves_current_default_when_replacing_same_model() {
        let mut registry = EngineRegistry::empty(None).expect("registry");

        registry.upsert_model(model("alpha"), false).expect("alpha");
        registry
            .upsert_model(model("alpha"), false)
            .expect("replace alpha");

        assert_eq!(registry.default_model(), Some("alpha"));
        assert!(registry.model("alpha").expect("alpha").default);
    }

    #[test]
    fn dynamic_engine_pool_rejects_capacity_instead_of_evicting_models() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");

        assert_eq!(pool.inner.capacity_policy, EnginePoolCapacityPolicy::Reject);
    }

    #[test]
    fn dynamic_engine_pool_capacity_decision_rejects_when_full() {
        assert_eq!(
            decide_engine_pool_capacity(EnginePoolCapacityPolicy::Reject, 3, 3),
            EnginePoolCapacityDecision::Reject
        );
    }

    #[test]
    fn manifest_engine_pool_capacity_decision_keeps_lru_eviction_when_full() {
        assert_eq!(
            decide_engine_pool_capacity(EnginePoolCapacityPolicy::EvictLruIdle, 3, 3),
            EnginePoolCapacityDecision::TryEvictLruIdle
        );
    }

    #[test]
    fn engine_pool_capacity_decision_continues_when_below_capacity() {
        assert_eq!(
            decide_engine_pool_capacity(EnginePoolCapacityPolicy::Reject, 3, 2),
            EnginePoolCapacityDecision::Continue
        );
    }

    fn demand(needed_bytes: usize, in_use_bytes: usize) -> super::MemoryDemand {
        super::MemoryDemand {
            needed_bytes,
            in_use_bytes,
            adaptive: false,
        }
    }

    #[test]
    fn a_refused_load_names_its_limit_the_amounts_and_what_helps() {
        use crate::core::load_error::classify_load_error;
        const G: usize = 1 << 30;
        let limits = EnginePoolMemoryLimits {
            total_memory_limit_bytes: Some(80 * G),
            model_memory_limit_bytes: Some(60 * G),
        };
        let total = |demand| {
            classify_load_error(&limits.check_total_memory_limit("m", demand).unwrap_err())
        };
        let model = |demand| {
            classify_load_error(&limits.check_model_memory_limit("m", demand).unwrap_err())
        };

        let refused = total(demand(16 * G, 65 * G + 1));
        assert_eq!(refused.code, Some("total_memory_limit_exceeded"));
        assert_eq!(
            refused.message,
            "Total memory limit reached: this model needs 16.0 GB, loaded models and the runtime take 65.1 GB, and the limit is 80.0 GB. It counts weights, KV cache and runtime overhead. Unload a loaded model, or raise the \"Total memory limit\" setting (or set it to Auto), then try again."
        );
        let refused = model(demand(20 * G, 41 * G));
        assert_eq!(refused.code, Some("model_memory_limit_exceeded"));
        assert_eq!(
            refused.message,
            "Model memory limit reached: this model's weights need 20.0 GB, the weights of loaded models take 41.0 GB, and the limit is 60.0 GB. It counts model weights only, not KV cache or runtime overhead. Unload a loaded model, or raise the \"Model memory limit\" setting (or set it to Auto), then try again."
        );
        // A model `serve` starts with is told the launch options instead.
        let error = limits
            .check_total_memory_limit("m", demand(81 * G, 0))
            .unwrap_err();
        let refused = error.downcast_ref::<super::MemoryLimitExceeded>().unwrap();
        assert_eq!(
            refused.startup_message(),
            "Total memory limit reached: this model needs 81.0 GB, and --memory-limit-total-gb allows 80.0 GB. It counts weights, KV cache and runtime overhead. Raise --memory-limit-total-gb (or leave it out), then try again."
        );
        let error = limits
            .check_total_memory_limit(
                "m",
                super::MemoryDemand {
                    adaptive: true,
                    ..demand(81 * G, 0)
                },
            )
            .unwrap_err();
        let refused = error.downcast_ref::<super::MemoryLimitExceeded>().unwrap();
        assert!(refused.startup_message().contains(
            "Lower --max-cache-cap or --max-sequences, or raise --memory-limit-total-gb"
        ));
        // A model over the limit by itself: nothing to unload, and no word on
        // what the others hold, whether or not that was counted.
        for in_use in [0, 5 * G] {
            assert_eq!(
                model(demand(61 * G, in_use)).message,
                "Model memory limit reached: this model's weights need 61.0 GB, and the limit is 60.0 GB. It counts model weights only, not KV cache or runtime overhead. Raise the \"Model memory limit\" setting (or set it to Auto), then try again."
            );
        }
        // A model that gives way says so, and what else makes it smaller.
        let flash = |needed, used| super::MemoryDemand {
            adaptive: true,
            ..demand(needed, used)
        };
        let refused = total(flash(70 * G, 20 * G)).message;
        assert!(refused.contains("needs up to 70.0 GB") && refused.contains("context"));
        assert!(!model(flash(70 * G, 20 * G)).message.contains("context or"));
        assert!(limits
            .check_total_memory_limit("m", demand(15 * G, 65 * G))
            .is_ok());
    }

    #[test]
    fn engine_pool_model_memory_limit_rejects_weight_sum_above_limit() {
        let limits = super::EnginePoolMemoryLimits {
            total_memory_limit_bytes: None,
            model_memory_limit_bytes: Some(10),
        };

        let error = limits
            .check_model_memory_limit("alpha", demand(6, 5))
            .expect_err("model bytes above limit must fail");

        assert!(format!("{error:#}").contains("engine pool model memory limit exceeded"));
    }

    #[test]
    fn engine_pool_total_memory_limit_rejects_active_bytes_above_limit() {
        let limits = super::EnginePoolMemoryLimits {
            total_memory_limit_bytes: Some(10),
            model_memory_limit_bytes: None,
        };

        let error = limits
            .check_total_memory_limit("alpha", demand(6, 5))
            .expect_err("active bytes above limit must fail");

        assert!(format!("{error:#}").contains("engine pool total memory limit exceeded"));
    }

    #[test]
    fn startup_memory_limits_count_the_model_and_its_draft() {
        let model_dir = write_minimal_model_config("qwen3_5");
        let draft_dir = write_minimal_model_config("qwen3_5_mtp");
        for dir in [&model_dir, &draft_dir] {
            std::fs::write(dir.join("model.safetensors"), vec![0_u8; 512])
                .expect("write weight size fixture");
        }
        let check = |model, total, draft| {
            super::check_startup_memory_limits(
                &EnginePoolMemoryLimits {
                    model_memory_limit_bytes: model,
                    total_memory_limit_bytes: total,
                },
                "alpha",
                &model_dir,
                draft,
            )
        };
        let draft = Some(draft_dir.as_path());
        for (model, total, draft) in [
            (None, None, draft),
            (Some(512), Some(512), None),
            (Some(1024), Some(1024), draft),
            // A draft embedded in the target counts once.
            (Some(512), None, Some(model_dir.as_path())),
        ] {
            check(model, total, draft).expect("within the limits");
        }
        for (model, total, draft, flag) in [
            (Some(511), None, None, "--memory-limit-model-gb"),
            (None, Some(511), None, "--memory-limit-total-gb"),
            (None, Some(1023), draft, "--memory-limit-total-gb"),
        ] {
            let error = check(model, total, draft).expect_err("over the limit");
            assert!(error.to_string().contains(flag), "{error:#}");
            assert!(crate::core::load_error::is_load_memory_shortfall(&error));
        }
        for dir in [model_dir, draft_dir] {
            std::fs::remove_dir_all(dir).expect("cleanup model fixture");
        }
    }

    #[tokio::test]
    async fn engine_pool_memory_limits_reject_before_materialization() {
        for (model_limit, total_limit, draft_bytes, expected_error) in [
            (
                Some(511),
                None,
                0,
                "engine pool model memory limit exceeded",
            ),
            (
                None,
                Some(511),
                0,
                "engine pool total memory limit exceeded",
            ),
            (
                Some(768),
                None,
                512,
                "engine pool model memory limit exceeded",
            ),
        ] {
            let mut runtime = runtime_config();
            runtime.memory_limits = EnginePoolMemoryLimits {
                model_memory_limit_bytes: model_limit,
                total_memory_limit_bytes: total_limit,
            };
            let pool = EnginePoolState::new_dynamic(runtime, None).expect("pool");
            let model_dir = write_minimal_model_config("qwen3_5");
            // Deliberately invalid weights: reaching the loader would produce
            // a format error instead of the expected admission rejection.
            std::fs::write(model_dir.join("model.safetensors"), vec![0_u8; 512])
                .expect("write weight size fixture");
            let mut config = model_config("alpha", &model_dir, EngineLoadPolicy::Lazy);
            let draft_dir = (draft_bytes > 0).then(|| {
                let dir = write_minimal_model_config("qwen3_5_mtp");
                std::fs::write(dir.join("model.safetensors"), vec![0_u8; draft_bytes])
                    .expect("write draft size fixture");
                config.mtp = Some(EngineMtpSettings {
                    model_dir: dir.clone(),
                    draft_tokens: Some(2),
                });
                dir
            });
            pool.register_dynamic_model(config, false, None)
                .await
                .expect("register model");

            let error = pool.load_model("alpha").await.expect_err("reject load");
            assert!(format!("{error:#}").contains(expected_error));
            let slot = pool.inner.slots.lock().await["alpha"].clone();
            let health = slot.health_snapshot().await;
            assert_eq!(health.state, EngineRuntimeState::Unloaded);
            assert_eq!(health.load_attempts, 0);
            assert!(pool.loaded_model_infos().await.is_empty());

            std::fs::remove_dir_all(model_dir).expect("cleanup model fixture");
            if let Some(dir) = draft_dir {
                std::fs::remove_dir_all(dir).expect("cleanup draft fixture");
            }
        }
    }

    #[tokio::test]
    async fn dynamic_register_adds_lazy_unloaded_model_without_loading() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        let config = model_config("alpha", &model_dir, EngineLoadPolicy::Lazy);

        let result = pool
            .register_dynamic_model(config, false, None)
            .await
            .expect("register dynamic model");

        assert_eq!(result.id, "alpha");
        assert_eq!(result.state, EngineRuntimeState::Unloaded);
        assert_eq!(result.load_attempts, 0);
        assert!(pool.loaded_model_infos().await.is_empty());
        assert_eq!(pool.inner.registry.lock().await.default_model(), None);
        assert!(
            !pool
                .inner
                .registry
                .lock()
                .await
                .model("alpha")
                .expect("registered model")
                .default
        );

        let list = pool.model_snapshots().await;
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, "alpha");
        assert_eq!(list[0].state, EngineRuntimeState::Unloaded);
    }

    #[tokio::test]
    async fn discovery_capacity_is_cached_and_refreshed_on_registration() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).unwrap();
        let model_dir = write_minimal_model_config("qwen3_5");
        std::fs::write(
            model_dir.join("config.json"),
            r#"{
            "model_type":"qwen3_5", "text_config":{"max_position_embeddings":8192}
        }"#,
        )
        .unwrap();
        let mut config = model_config("capacity", &model_dir, EngineLoadPolicy::Lazy);
        config.default_max_output_tokens = Some(256);
        pool.register_dynamic_model(config.clone(), false, None)
            .await
            .unwrap();
        let list = pool.model_snapshots().await;
        assert_eq!(list[0].context_window, Some(1024));
        assert_eq!(list[0].max_output_tokens, Some(256));
        assert_eq!(list[0].load_attempts, 0);

        // Discovery does not reread files or load weights on each request.
        std::fs::write(
            model_dir.join("config.json"),
            r#"{
            "model_type":"qwen3_5", "text_config":{"max_position_embeddings":4096}
        }"#,
        )
        .unwrap();
        assert_eq!(pool.model_snapshots().await[0].context_window, Some(1024));
        config
            .scheduler_runtime_profile
            .as_mut()
            .unwrap()
            .config
            .max_cache_cap = 16384;
        config.default_max_output_tokens = Some(1024);
        pool.register_dynamic_model(config, false, None)
            .await
            .unwrap();
        let list = pool.model_snapshots().await;
        assert_eq!(list[0].context_window, Some(4096));
        assert_eq!(list[0].max_output_tokens, Some(1024));
        assert_eq!(list[0].state, EngineRuntimeState::Unloaded);
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    #[test]
    fn discovery_capacity_requires_readable_metadata_and_a_causal_profile() {
        let model_dir = write_minimal_model_config("qwen3_5");
        let mut config = model_config("capacity", &model_dir, EngineLoadPolicy::Lazy);
        let capacity = crate::core::model_capacity::configured_context_window;
        assert_eq!(capacity(&config), None);
        std::fs::write(
            model_dir.join("config.json"),
            r#"{
            "model_type":"qwen3_5", "text_config":{"max_position_embeddings":8192}
        }"#,
        )
        .unwrap();
        assert_eq!(capacity(&config), Some(1024));
        config.capabilities = EngineModelCapabilities::audio();
        assert_eq!(capacity(&config), None);
        config.capabilities =
            EngineModelCapabilities::for_architecture(ModelArchitecture::DiffusionGemma, false);
        assert_eq!(capacity(&config), None);
        config.capabilities =
            EngineModelCapabilities::for_architecture(ModelArchitecture::Qwen35Dense, false);
        config.scheduler_runtime_profile = None;
        assert_eq!(capacity(&config), None);
        config.scheduler_runtime_profile = Some(runtime_profile());
        std::fs::write(model_dir.join("config.json"), "invalid json").unwrap();
        assert_eq!(capacity(&config), None);
        std::fs::remove_dir_all(model_dir).unwrap();
        assert_eq!(capacity(&config), None);
    }

    #[tokio::test]
    async fn discovery_registration_preserves_pins_during_restore() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        let config = model_config("alpha", &model_dir, EngineLoadPolicy::Lazy);
        pool.register_dynamic_model(config.clone(), false, Some(true))
            .await
            .expect("register pinned model for restore");

        // Discovery must preserve intent both before and during loading.
        pool.register_dynamic_model(config.clone(), false, None)
            .await
            .expect("discover unloaded model");
        let slot = pool.inner.slots.lock().await["alpha"].clone();
        assert!(slot.is_pinned());
        *slot.state.lock().await = EngineSlotState::Loading {
            started_unix_ms: unix_time_ms(),
            load_attempts: 1,
        };
        pool.register_dynamic_model(config.clone(), false, None)
            .await
            .expect("stale discovery during restore");
        assert!(slot.is_pinned());
        assert!(std::sync::Arc::ptr_eq(
            &slot,
            &pool.inner.slots.lock().await["alpha"]
        ));

        // Explicit changes still work, and a later discovery cannot undo them.
        pool.register_dynamic_model(config.clone(), false, Some(false))
            .await
            .expect("explicit unpin");
        assert!(!slot.is_pinned());
        pool.register_dynamic_model(config.clone(), false, None)
            .await
            .expect("discover unpinned model");
        assert!(!slot.is_pinned());
        pool.register_dynamic_model(config, false, Some(true))
            .await
            .expect("explicit pin");
        assert!(slot.is_pinned());
        std::fs::remove_dir_all(model_dir).expect("cleanup model fixture");
    }

    #[tokio::test]
    async fn dynamic_unload_keeps_model_registered_for_lazy_reload() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        let config = model_config("alpha", &model_dir, EngineLoadPolicy::Lazy);
        pool.register_dynamic_model(config, true, None)
            .await
            .expect("register dynamic model");

        let result = pool
            .unload_dynamic_model("alpha")
            .await
            .expect("unload dynamic model");

        assert_eq!(result.id, "alpha");
        assert_eq!(result.state, EngineRuntimeState::Unloaded);
        assert_eq!(
            pool.inner
                .registry
                .lock()
                .await
                .resolve_model_id(Some("alpha"))
                .expect("registered model"),
            "alpha"
        );
    }

    #[tokio::test]
    async fn flash_capacity_liability_survives_slot_draining_until_request_release() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        pool.register_dynamic_model(
            model_config("flash", &model_dir, EngineLoadPolicy::Lazy),
            false,
            None,
        )
        .await
        .unwrap();
        let slot = pool.inner.slots.lock().await["flash"].clone();
        slot.active_requests
            .store(1, std::sync::atomic::Ordering::SeqCst);
        *slot.state.lock().await = EngineSlotState::Draining {
            flash_peak_bytes: 24usize << 30,
            started_unix_ms: 0,
            load_attempts: 1,
            request_count: 1,
        };
        assert_eq!(
            pool.inner.planned_memory_envelope_excluding("other").await,
            (true, 24usize << 30)
        );
        assert_eq!(
            pool.inner.planned_memory_envelope_excluding("flash").await,
            (false, 0)
        );
        slot.active_requests
            .store(0, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(
            pool.inner.planned_memory_envelope_excluding("other").await,
            (false, 0)
        );
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    /// Blocks `load_engine_variant` for one model, as slow weight reads would.
    static LOAD_HOLD: std::sync::Mutex<Option<(PathBuf, std::sync::Arc<LoadHold>)>> =
        std::sync::Mutex::new(None);

    #[derive(Default)]
    struct LoadHold {
        released: std::sync::Mutex<bool>,
        changed: std::sync::Condvar,
    }

    impl LoadHold {
        fn release(&self) {
            *self.released.lock().unwrap() = true;
            self.changed.notify_all();
        }
    }

    pub(super) fn hold_load(path: &Path) {
        let hold = LOAD_HOLD
            .lock()
            .unwrap()
            .as_ref()
            .filter(|(held, _)| held == path)
            .map(|(_, hold)| std::sync::Arc::clone(hold));
        if let Some(hold) = hold {
            let mut released = hold.released.lock().unwrap();
            while !*released {
                released = hold.changed.wait(released).unwrap();
            }
        }
    }

    async fn wait_for_state(pool: &EnginePoolState, id: &str, state: EngineRuntimeState) {
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                let snapshots = pool.model_snapshots().await;
                if snapshots.iter().any(|m| m.id == id && m.state == state) {
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("model `{id}` never reached {state:?}"));
    }

    // One worker: a load blocking it would starve every other request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    // Holds a model-load reservation in the global governor.
    #[serial_test::serial(engine_pool_load_hold, model_load_governor)]
    async fn queries_do_not_wait_for_a_blocked_load_and_failure_is_reported() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), None).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        std::fs::write(model_dir.join("model.safetensors"), vec![0_u8; 512]).unwrap();
        let hold = std::sync::Arc::new(LoadHold::default());
        *LOAD_HOLD.lock().unwrap() = Some((model_dir.clone(), std::sync::Arc::clone(&hold)));
        pool.register_dynamic_model(
            model_config("alpha", &model_dir, EngineLoadPolicy::Lazy),
            true,
            None,
        )
        .await
        .unwrap();

        let loading = {
            let pool = pool.clone();
            tokio::spawn(async move { pool.load_model("alpha").await.map(|_| ()) })
        };
        wait_for_state(&pool, "alpha", EngineRuntimeState::Loading).await;

        // Concurrent state readers finish while the load stays blocked.
        let started = std::time::Instant::now();
        for _ in 0..32 {
            let readers = (0..8).map(|_| {
                let pool = pool.clone();
                tokio::spawn(async move {
                    let models = pool.model_snapshots().await;
                    let health = pool.health_snapshot().await;
                    let loaded = pool.loaded_model_infos().await;
                    (models, health, loaded)
                })
            });
            for reader in readers {
                let (models, health, loaded) = reader.await.unwrap();
                assert_eq!(models[0].state, EngineRuntimeState::Loading);
                assert_eq!(models[0].last_error, None);
                assert_eq!(health.models[0].state, EngineRuntimeState::Loading);
                assert_eq!(health.loaded_models, 0);
                assert!(loaded.is_empty(), "a loading model must not look ready");
            }
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "state queries waited for the load: {:?}",
            started.elapsed()
        );
        assert!(!loading.is_finished());

        hold.release();
        let error = loading
            .await
            .unwrap()
            .expect_err("invalid weights must fail");
        assert!(format!("{error:#}").contains("alpha"));
        let models = pool.model_snapshots().await;
        assert_eq!(models[0].state, EngineRuntimeState::Failed);
        assert!(models[0].last_error.is_some());
        assert!(pool.loaded_model_infos().await.is_empty());
        *LOAD_HOLD.lock().unwrap() = None;
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    // Holds a model-load reservation in the global governor.
    #[serial_test::serial(engine_pool_load_hold, model_load_governor)]
    async fn caller_disconnect_cannot_strand_a_load_in_loading() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), None).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        std::fs::write(model_dir.join("model.safetensors"), vec![0_u8; 512]).unwrap();
        let hold = std::sync::Arc::new(LoadHold::default());
        *LOAD_HOLD.lock().unwrap() = Some((model_dir.clone(), std::sync::Arc::clone(&hold)));
        pool.register_dynamic_model(
            model_config("alpha", &model_dir, EngineLoadPolicy::Lazy),
            true,
            None,
        )
        .await
        .unwrap();
        let caller = {
            let pool = pool.clone();
            tokio::spawn(async move { pool.load_model("alpha").await.map(|_| ()) })
        };
        wait_for_state(&pool, "alpha", EngineRuntimeState::Loading).await;
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
        // The load gate stays held by the running load, not by the dead caller.
        let second = {
            let pool = pool.clone();
            tokio::spawn(async move { pool.load_model("alpha").await.map(|_| ()) })
        };
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(!second.is_finished());
        hold.release();
        wait_for_state(&pool, "alpha", EngineRuntimeState::Failed).await;
        second
            .await
            .unwrap()
            .expect_err("invalid weights must fail");
        *LOAD_HOLD.lock().unwrap() = None;
        std::fs::remove_dir_all(model_dir).unwrap();
    }

    #[tokio::test]
    async fn draining_model_rejects_new_request_until_unload_finishes() {
        let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
        let model_dir = write_minimal_model_config("qwen3_5");
        let slot = std::sync::Arc::new(EngineSlot {
            ane_model: ironmlx_core::ane::Model::Other,
            configured_context_window: None,
            model: model_config("alpha", &model_dir, EngineLoadPolicy::Lazy),
            runtime: runtime_config(),
            active_requests: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(1)),
            last_released_unix_ms: std::sync::atomic::AtomicU64::new(0),
            pinned: std::sync::atomic::AtomicBool::new(false),
            state: Mutex::new(EngineSlotState::Draining {
                flash_peak_bytes: 0,
                started_unix_ms: unix_time_ms(),
                load_attempts: 1,
                request_count: 1,
            }),
            notify: Notify::new(),
            pending_load: std::sync::Mutex::new(None),
            metrics: pool.metrics_hub(),
            metrics_attached: std::sync::atomic::AtomicBool::new(true),
            ngram_table: std::sync::Mutex::new(None),
            kv_precision: std::sync::Mutex::new(None),
            sequence_limit: std::sync::Mutex::new(None),
            planned_memory: std::sync::Mutex::new(None),
            files_changed: Default::default(),
        });

        let error = slot
            .ensure_loaded(
                &pool.inner,
                EngineLoadTrigger::Request,
                super::EngineLoadOptions::new(super::LoadTriggerKind::Request),
            )
            .await
            .expect_err("draining model must reject new requests");

        assert!(format!("{error:#}").contains("currently unloading"));
    }

    #[test]
    fn registry_restore_default_model_preserves_previous_default_after_failed_dynamic_load() {
        let mut registry = EngineRegistry::empty(None).expect("registry");
        registry.upsert_model(model("alpha"), true).expect("alpha");
        let previous_default = registry.default_model().map(str::to_string);

        registry.upsert_model(model("beta"), true).expect("beta");
        assert_eq!(registry.default_model(), Some("beta"));

        registry.remove_model("beta");
        registry
            .restore_default_model(previous_default)
            .expect("restore default");

        assert_eq!(registry.default_model(), Some("alpha"));
    }

    #[test]
    fn registry_restore_default_model_can_restore_ambiguous_no_default_state() {
        let mut registry = EngineRegistry::empty(None).expect("registry");
        registry.upsert_model(model("alpha"), false).expect("alpha");
        registry.restore_default_model(None).expect("clear default");
        registry.upsert_model(model("beta"), true).expect("beta");
        assert_eq!(registry.default_model(), Some("beta"));

        registry.remove_model("beta");
        registry
            .restore_default_model(None)
            .expect("restore no default");

        assert_eq!(registry.default_model(), None);
        assert_eq!(
            registry.resolve_model_id(None).expect("single model"),
            "alpha"
        );
    }

    #[test]
    fn eviction_candidate_selection_uses_lru_order() {
        let chosen = super::select_lru_eviction_candidate(vec![
            super::EvictionCandidate {
                id: "recent".to_string(),
                last_used_unix_ms: 30,
            },
            super::EvictionCandidate {
                id: "oldest".to_string(),
                last_used_unix_ms: 10,
            },
            super::EvictionCandidate {
                id: "middle".to_string(),
                last_used_unix_ms: 20,
            },
        ]);

        assert_eq!(chosen.as_deref(), Some("oldest"));
    }

    #[test]
    fn model_ttl_candidates_require_loaded_idle_expired_models() {
        let candidates = super::select_model_ttl_unload_candidates(
            vec![
                ModelTtlCandidate {
                    id: "expired".to_string(),
                    state: EngineRuntimeState::Loaded,
                    active_requests: 0,
                    pinned: false,
                    last_used_unix_ms: Some(1_000),
                },
                ModelTtlCandidate {
                    id: "active".to_string(),
                    state: EngineRuntimeState::Loaded,
                    active_requests: 1,
                    pinned: false,
                    last_used_unix_ms: Some(1_000),
                },
                ModelTtlCandidate {
                    id: "pinned".to_string(),
                    state: EngineRuntimeState::Loaded,
                    active_requests: 0,
                    pinned: true,
                    last_used_unix_ms: Some(1_000),
                },
                ModelTtlCandidate {
                    id: "fresh".to_string(),
                    state: EngineRuntimeState::Loaded,
                    active_requests: 0,
                    pinned: false,
                    last_used_unix_ms: Some(9_000),
                },
                ModelTtlCandidate {
                    id: "unloaded".to_string(),
                    state: EngineRuntimeState::Unloaded,
                    active_requests: 0,
                    pinned: false,
                    last_used_unix_ms: Some(1_000),
                },
            ],
            10_000,
            Duration::from_secs(5),
        );

        assert_eq!(candidates, vec!["expired"]);
    }

    #[test]
    fn model_ttl_unload_reason_serializes_as_ttl() {
        let value = serde_json::to_value(super::EngineUnloadReason::Ttl).expect("ttl reason");

        assert_eq!(value, serde_json::json!("ttl"));
    }

    #[tokio::test]
    async fn engine_pool_state_accepts_gemma4_unified_model_type_before_lazy_load() {
        let model_dir = write_minimal_model_config("gemma4_unified");
        let config = EnginePoolConfig {
            default_model: Some("gemma4-unified".to_string()),
            max_loaded_models: Some(1),
            models: vec![model_config(
                "gemma4-unified",
                &model_dir,
                EngineLoadPolicy::Lazy,
            )],
        };

        EnginePoolState::new(config, runtime_config())
            .await
            .expect("gemma4_unified lazy model type should be accepted");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "requires QWEN35_MODEL pointing to a real checkpoint"]
    #[serial_test::serial(mlx_metal)]
    async fn real_engine_pool_pressure_path_evicts_idle_lru_before_second_model_load() {
        let model_dir = PathBuf::from(
            std::env::var("QWEN35_MODEL")
                .expect("QWEN35_MODEL must point to a real Qwen3.5 checkpoint"),
        );
        let config = EnginePoolConfig {
            default_model: Some("alpha".to_string()),
            max_loaded_models: Some(1),
            models: vec![
                model_config("alpha", &model_dir, EngineLoadPolicy::Lazy),
                model_config("beta", &model_dir, EngineLoadPolicy::Lazy),
            ],
        };
        let pool = EnginePoolState::new(config, runtime_config())
            .await
            .expect("engine pool");

        assert_eq!(
            pool.load_model("alpha").await.expect("load alpha").state,
            EngineRuntimeState::Loaded
        );
        assert_eq!(
            pool.load_model("beta").await.expect("load beta").state,
            EngineRuntimeState::Loaded
        );

        let models = pool.model_snapshots().await;
        let alpha = models
            .iter()
            .find(|model| model.id == "alpha")
            .expect("alpha state");
        let beta = models
            .iter()
            .find(|model| model.id == "beta")
            .expect("beta state");
        assert_eq!(alpha.state, EngineRuntimeState::Unloaded);
        assert_eq!(
            alpha.unload_reason,
            Some(super::EngineUnloadReason::Evicted)
        );
        assert_eq!(beta.state, EngineRuntimeState::Loaded);
    }

    mod load_lifecycle {
        use super::{model_config, runtime_config, write_minimal_model_config};
        use crate::core::engine_pool::{
            EngineLoadOptions, EngineLoadPolicy, EngineModelConfig, EngineMtpSettings,
            EnginePoolMemoryLimits, EnginePoolState, EngineRuntimeState, EngineSlotRuntimeSnapshot,
            EngineUnloadReason, EngineVariant, TestLoadHook, TestLoadPause,
        };
        use crate::core::load_registry::{
            LoadActivity, LoadCancelError, LoadCancelled, LoadInProgress, LoadKind, LoadStage,
            LoadState, LoadTriggerKind,
        };
        use crate::core::process_memory::global_process_memory_governor;
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::time::Duration;

        const WAIT: Duration = Duration::from_secs(10);

        struct Fixture {
            pool: EnginePoolState,
            hook: Arc<TestLoadHook>,
            config: EngineModelConfig,
            dirs: Vec<PathBuf>,
        }

        impl Drop for Fixture {
            fn drop(&mut self) {
                for dir in &self.dirs {
                    let _ = std::fs::remove_dir_all(dir);
                }
            }
        }

        async fn qwen4_fixture(budget_gib: usize) -> anyhow::Result<Fixture> {
            qwen4_fixture_under(budget_gib, Default::default()).await
        }

        async fn qwen4_fixture_under(
            budget_gib: usize,
            memory_limits: EnginePoolMemoryLimits,
        ) -> anyhow::Result<Fixture> {
            let mut runtime = runtime_config();
            runtime.memory_limits = memory_limits;
            let pool = EnginePoolState::new_dynamic(runtime, Some(1))?;
            let hook = pool.install_test_load_hook();
            hook.flash_budget_bytes.set(budget_gib << 30).unwrap();
            let path = write_minimal_model_config("qwen4_moe");
            std::fs::write(
                path.join("config.json"),
                include_bytes!("../../../ironmlx-lm/tests/fixtures/qwen4_moe/config.json"),
            )?;
            let mut header = serde_json::to_vec(&serde_json::json!({
                "model.embed_tokens.weight": {"dtype":"U8","shape":[8],"data_offsets":[0,8]},
                "model.layers.0.mlp.switch_mlp.gate_proj.weight": {"dtype":"U8","shape":[65536],"data_offsets":[8,65544]},
                "mtp.fc_hidden.weight": {"dtype":"U8","shape":[8],"data_offsets":[65544,65552]},
                "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": {"dtype":"U8","shape":[8],"data_offsets":[65552,65560]}
            }))?;
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.resize(bytes.len() + 65560, 0);
            std::fs::write(path.join("model.safetensors"), bytes)?;
            let mut config = model_config("alpha", &path, EngineLoadPolicy::Lazy);
            config.capabilities = super::EngineModelCapabilities::for_architecture(
                super::ModelArchitecture::Qwen4Moe,
                false,
            );
            config.mtp = Some(EngineMtpSettings {
                model_dir: path.clone(),
                draft_tokens: Some(2),
            });
            let fixture = Fixture {
                pool,
                hook,
                config,
                dirs: vec![path],
            };
            fixture
                .pool
                .register_dynamic_model(fixture.config.clone(), false, None)
                .await?;
            Ok(fixture)
        }

        async fn switch_fixture(budget_gib: usize) -> anyhow::Result<Fixture> {
            switch_fixture_under(budget_gib, Default::default()).await
        }

        async fn switch_fixture_under(
            budget_gib: usize,
            memory_limits: EnginePoolMemoryLimits,
        ) -> anyhow::Result<Fixture> {
            let mut fixture = qwen4_fixture_under(budget_gib, memory_limits).await?;
            let pool = &fixture.pool;
            let dir = write_minimal_model_config("qwen3_5");
            fixture.dirs.push(dir.clone());
            std::fs::write(dir.join("model.safetensors"), vec![0_u8; 1024])?;
            pool.register_dynamic_model(
                model_config("previous", &dir, EngineLoadPolicy::Lazy),
                false,
                None,
            )
            .await?;
            pool.load_model("previous").await?;
            let old = pool.inner.slots.lock().await["previous"].clone();
            *old.planned_memory.lock().unwrap() = Some(super::super::PlannedMemory {
                weight_bytes: 4 << 30,
                peak_bytes: 6 << 30,
            });
            Ok(fixture)
        }

        #[tokio::test]
        #[serial_test::serial(model_load_governor)]
        async fn impossible_flash_switch_does_not_evict() -> anyhow::Result<()> {
            let fixture = switch_fixture(0).await?;
            assert!(fixture.pool.load_model("alpha").await.is_err());
            assert!(fixture.pool.is_model_loaded("previous").await);
            Ok(())
        }

        #[tokio::test]
        #[serial_test::serial(model_load_governor)]
        async fn flash_switch_replans_only_after_an_idle_engine_is_released() -> anyhow::Result<()>
        {
            let fixture = switch_fixture(6).await?;
            let pool = &fixture.pool;
            let old = pool.inner.slots.lock().await["previous"].clone();
            pool.set_model_pinned("previous", true).await?;
            assert!(pool.load_model("alpha").await.is_err());
            assert!(old.is_loaded().await);
            pool.set_model_pinned("previous", false).await?;
            let lease = pool.resolve_engine(Some("previous")).await?;
            assert!(pool.load_model("alpha").await.is_err());
            assert!(old.is_loaded().await);
            drop(lease);
            pool.load_model("alpha").await?;
            assert_eq!(
                old.health_snapshot().await.unload_reason,
                Some(EngineUnloadReason::Evicted)
            );
            assert!(pool.is_model_loaded("alpha").await);
            // A fixed-size engine must also be able to return when the
            // Flash engine is idle but its planned cache occupies all RAM.
            let flash = pool.inner.slots.lock().await["alpha"].clone();
            flash
                .planned_memory
                .lock()
                .unwrap()
                .as_mut()
                .unwrap()
                .peak_bytes = usize::MAX;
            pool.load_model("previous").await?;
            assert!(old.is_loaded().await);
            assert!(!flash.is_loaded().await);
            Ok(())
        }

        #[tokio::test]
        #[serial_test::serial(model_load_governor)]
        async fn a_switch_back_from_flash_waits_for_the_released_memory() -> anyhow::Result<()> {
            let fixture = switch_fixture(6).await?;
            let pool = &fixture.pool;
            pool.load_model("alpha").await?;
            let flash = pool.inner.slots.lock().await["alpha"].clone();
            // Too little beside the Flash engine, and still too little in the
            // first samples after its release.
            *fixture.hook.machine_rooms.lock().unwrap() = [0, 0, 512, 1 << 30].into();
            pool.load_model("previous").await?;
            assert!(pool.is_model_loaded("previous").await);
            assert!(!flash.is_loaded().await);
            assert!(fixture.hook.machine_rooms.lock().unwrap().is_empty());
            Ok(())
        }

        #[tokio::test]
        #[serial_test::serial(model_load_governor)]
        async fn a_switch_back_from_flash_makes_room_under_the_limits() -> anyhow::Result<()> {
            const LIMIT: usize = 6 << 30;
            for memory_limits in [
                EnginePoolMemoryLimits {
                    total_memory_limit_bytes: Some(LIMIT),
                    model_memory_limit_bytes: None,
                },
                EnginePoolMemoryLimits {
                    total_memory_limit_bytes: None,
                    model_memory_limit_bytes: Some(LIMIT),
                },
            ] {
                let fixture = switch_fixture_under(6, memory_limits).await?;
                let pool = &fixture.pool;
                pool.load_model("alpha").await?;
                let flash = pool.inner.slots.lock().await["alpha"].clone();
                *flash.planned_memory.lock().unwrap() = Some(super::super::PlannedMemory {
                    weight_bytes: LIMIT,
                    peak_bytes: LIMIT,
                });
                pool.set_model_pinned("alpha", true).await?;
                assert!(pool.load_model("previous").await.is_err());
                assert!(flash.is_loaded().await);
                pool.set_model_pinned("alpha", false).await?;
                pool.load_model("previous").await?;
                assert!(pool.is_model_loaded("previous").await);
                assert!(!flash.is_loaded().await);
            }
            Ok(())
        }

        #[tokio::test]
        async fn qwen4_mtp_fallback_is_scoped_to_one_load() -> anyhow::Result<()> {
            // At this fixture's B1/1024 shape the ordinary plan needs <2 GiB,
            // while keeping the verification state needs >3 GiB.
            let fixture = qwen4_fixture(2).await?;
            let pool = &fixture.pool;
            pool.load_model("alpha").await?;
            let loaded = pool.loaded_model_infos().await;
            assert!(loaded[0].mtp_disabled_for_memory);
            assert_eq!(loaded[0].mtp_draft_tokens, Some(2));
            assert_eq!(fixture.hook.loads_started(), 1);
            let activity = pool.load_registry().list().pop().unwrap();
            assert_eq!(
                activity.variant,
                crate::core::load_registry::LoadVariant::Plain
            );
            assert_eq!(
                activity.warning_code.as_deref(),
                Some("mtp_disabled_for_memory")
            );
            assert_eq!(
                activity.config_fingerprint,
                super::super::engine_model_config_fingerprint(&fixture.config)
            );
            Ok(())
        }

        #[tokio::test]
        async fn a_loaded_flash_model_counts_as_its_plan_was_admitted() -> anyhow::Result<()> {
            let fixture = qwen4_fixture(6).await?;
            let inner = &fixture.pool.inner;
            fixture.pool.load_model("alpha").await?;
            let slot = inner.slots.lock().await.get("alpha").unwrap().clone();
            let planned = slot.planned_memory().expect("a Flash plan was admitted");
            // The model limit counts its weights; the total limit also the
            // request state and temporary work beside them.
            assert!(planned.weight_bytes > 0 && planned.weight_bytes < planned.peak_bytes);
            assert_eq!(
                inner.loaded_model_weight_bytes_excluding("beta").await,
                planned.weight_bytes
            );
            assert_eq!(
                inner.planned_memory_envelope_excluding("beta").await,
                (true, planned.peak_bytes)
            );
            fixture.pool.unload_model("alpha").await?;
            assert_eq!(inner.loaded_model_weight_bytes_excluding("beta").await, 0);
            assert_eq!(
                inner.planned_memory_envelope_excluding("beta").await,
                (false, 0)
            );
            Ok(())
        }

        #[tokio::test]
        async fn qwen4_mtp_only_retries_allocation_failure_once() -> anyhow::Result<()> {
            let fixture = qwen4_fixture(6).await?;
            fixture
                .hook
                .fail_with(Some(|| anyhow::anyhow!("bad weight shape")));
            let error = fixture
                .pool
                .load_model("alpha")
                .await
                .expect_err("corrupt weights");
            assert!(format!("{error:#}").contains("bad weight shape"));
            assert_eq!(fixture.hook.loads_started(), 1);
            fixture.hook.fail_with(Some(|| {
                mlx::Error::Mlx("Metal out of memory".into()).into()
            }));
            let error = fixture
                .pool
                .load_model("alpha")
                .await
                .expect_err("both attempts out of memory");
            assert!(format!("{error:#}").contains("Metal out of memory"));
            assert_eq!(fixture.hook.loads_started(), 3);
            assert!(fixture.pool.loaded_model_infos().await.is_empty());
            assert!(fixture
                .pool
                .load_registry()
                .list()
                .iter()
                .all(|load| load.warning_code.is_none()));

            fixture.hook.fail_with(None);
            fixture.pool.load_model("alpha").await?;
            let loaded = fixture.pool.loaded_model_infos().await;
            assert!(!loaded[0].mtp_disabled_for_memory);
            assert_eq!(loaded[0].mtp_draft_tokens, Some(2));
            Ok(())
        }

        /// A registered, unloaded model "alpha" whose loads run the test load
        /// hook instead of reading real weights.
        async fn fixture(mtp: bool) -> Fixture {
            let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
            let hook = pool.install_test_load_hook();
            let model_dir = write_minimal_model_config("qwen3_5");
            std::fs::write(model_dir.join("model.safetensors"), vec![0_u8; 1024])
                .expect("weight size fixture");
            let mut dirs = vec![model_dir.clone()];
            let mut config = model_config("alpha", &model_dir, EngineLoadPolicy::Lazy);
            if mtp {
                let draft_dir = write_minimal_model_config("qwen3_5_mtp");
                std::fs::write(draft_dir.join("model.safetensors"), vec![0_u8; 128])
                    .expect("draft size fixture");
                config.mtp = Some(EngineMtpSettings {
                    model_dir: draft_dir.clone(),
                    draft_tokens: Some(2),
                });
                dirs.push(draft_dir);
            }
            pool.register_dynamic_model(config.clone(), false, None)
                .await
                .expect("register alpha");
            Fixture {
                pool,
                hook,
                config,
                dirs,
            }
        }

        fn is_load_cancelled(error: &anyhow::Error) -> bool {
            error.downcast_ref::<LoadCancelled>().is_some()
        }

        async fn slot_snapshot(pool: &EnginePoolState, id: &str) -> EngineSlotRuntimeSnapshot {
            let slot = pool.inner.slots.lock().await[id].clone();
            slot.runtime_snapshot().await
        }

        async fn loaded_engine(pool: &EnginePoolState, id: &str) -> Arc<EngineVariant> {
            let slot = pool.inner.slots.lock().await[id].clone();
            let state = slot.state.lock().await;
            match &*state {
                super::EngineSlotState::Loaded { engine, .. } => engine.clone(),
                _ => panic!("`{id}` is not loaded"),
            }
        }

        async fn wait_for_load(pool: &EnginePoolState, model: &str) -> LoadActivity {
            tokio::time::timeout(WAIT, async {
                loop {
                    if let Some(load) = pool.load_registry().in_progress_for(model) {
                        return load;
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await
            .expect("load registered")
        }

        fn model_load_reserved_bytes() -> usize {
            global_process_memory_governor()
                .snapshot()
                .model_load_reserved_bytes
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn loaded_models_report_their_scheduler_configuration() {
            use crate::core::scheduler_resolution::SchedulerProfileKind;
            let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
            let _hook = pool.install_test_load_hook();
            let mut dirs = Vec::new();
            for (id, kind) in [
                ("tuned", Some(SchedulerProfileKind::Profile)),
                ("plain", Some(SchedulerProfileKind::Default)),
            ] {
                let model_dir = write_minimal_model_config("qwen3_5");
                std::fs::write(model_dir.join("model.safetensors"), vec![0_u8; 1024])
                    .expect("weight size fixture");
                let mut config = model_config(id, &model_dir, EngineLoadPolicy::Lazy);
                config.scheduler_profile_kind = kind;
                pool.register_dynamic_model(config, false, None)
                    .await
                    .expect("register model");
                pool.load_model(id).await.expect("load model");
                dirs.push(model_dir);
            }
            let infos = pool.loaded_model_infos().await;
            let kind_of = |id: &str| {
                infos
                    .iter()
                    .find(|info| info.id == id)
                    .expect("loaded model")
                    .scheduler_profile
            };
            assert_eq!(kind_of("tuned"), Some(SchedulerProfileKind::Profile));
            assert_eq!(kind_of("plain"), Some(SchedulerProfileKind::Default));
            for dir in dirs {
                let _ = std::fs::remove_dir_all(dir);
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn cancel_while_queued_never_takes_load_gate() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let gate = pool.inner.load_gate.lock().await;
            let load = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("alpha").await }
            });
            let queued = wait_for_load(&pool, "alpha").await;
            assert_eq!(queued.state, LoadState::Queued);
            assert_eq!(queued.trigger, LoadTriggerKind::OpenAiControl);

            pool.load_registry()
                .cancel(&queued.load_id)
                .expect("cancel queued");
            // The gate is still held here: the load must finish without it.
            let error = tokio::time::timeout(WAIT, load)
                .await
                .expect("queued load stops while the gate is held")
                .expect("join")
                .expect_err("cancelled load");
            assert!(is_load_cancelled(&error), "{error:#}");
            drop(gate);

            let finished = pool.load_registry().wait(&queued.load_id).await.unwrap();
            assert_eq!(finished.state, LoadState::Cancelled);
            assert_eq!(finished.completed_stages.len(), 1);
            assert_eq!(finished.completed_stages[0].stage, LoadStage::Queued);
            assert_eq!(fixture.hook.loads_started(), 0);
            let slot = slot_snapshot(&pool, "alpha").await;
            assert_eq!(slot.state, EngineRuntimeState::Unloaded);
            assert_eq!(slot.load_attempts, 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn reload_after_cancel_succeeds_at_every_checkpoint() {
            for checkpoint in [
                None,
                Some(TestLoadPause::AfterPreparingMemory),
                Some(TestLoadPause::ReadingWeights),
                Some(TestLoadPause::BeforeDraftWeights),
                Some(TestLoadPause::BeforeEngineStart),
            ] {
                let fixture = fixture(true).await;
                let pool = fixture.pool.clone();
                let reserved_before = model_load_reserved_bytes();
                let gate = match checkpoint {
                    None => Some(pool.inner.load_gate.lock().await),
                    Some(pause) => {
                        fixture.hook.pause_at(Some(pause));
                        None
                    }
                };
                let load = tokio::spawn({
                    let pool = pool.clone();
                    async move { pool.load_model("alpha").await }
                });
                if let Some(pause) = checkpoint {
                    assert_eq!(fixture.hook.wait_reached().await, pause);
                }
                let active = wait_for_load(&pool, "alpha").await;
                pool.load_registry()
                    .cancel(&active.load_id)
                    .unwrap_or_else(|error| panic!("{checkpoint:?}: cancel: {error}"));
                if checkpoint.is_some() {
                    fixture.hook.release();
                }
                let error = tokio::time::timeout(WAIT, load)
                    .await
                    .expect("cancelled load stops")
                    .expect("join")
                    .expect_err("cancelled load");
                assert!(is_load_cancelled(&error), "{checkpoint:?}: {error:#}");
                drop(gate);

                let slot = slot_snapshot(&pool, "alpha").await;
                assert_eq!(slot.state, EngineRuntimeState::Unloaded, "{checkpoint:?}");
                assert_eq!(slot.unload_reason, Some(EngineUnloadReason::Manual));
                assert_eq!(slot.last_error, None, "{checkpoint:?}");
                let finished = pool.load_registry().wait(&active.load_id).await.unwrap();
                assert_eq!(finished.state, LoadState::Cancelled, "{checkpoint:?}");
                assert_eq!(
                    model_load_reserved_bytes(),
                    reserved_before,
                    "{checkpoint:?}: reservation released"
                );

                fixture.hook.pause_at(None);
                let reloaded = tokio::time::timeout(WAIT, pool.load_model("alpha"))
                    .await
                    .expect("reload finishes")
                    .unwrap_or_else(|error| panic!("{checkpoint:?}: reload: {error:#}"));
                assert_eq!(reloaded.state, EngineRuntimeState::Loaded, "{checkpoint:?}");
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn cancel_after_engine_start_returns_finishing() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture.hook.pause_at(Some(TestLoadPause::AfterEngineStart));
            let load = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("alpha").await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::AfterEngineStart
            );
            let active = wait_for_load(&pool, "alpha").await;
            assert_eq!(active.stage, LoadStage::StartingEngine);
            assert_eq!(
                pool.load_registry().cancel(&active.load_id),
                Err(LoadCancelError::Finishing)
            );
            fixture.hook.release();

            let loaded = tokio::time::timeout(WAIT, load)
                .await
                .expect("load finishes")
                .expect("join")
                .expect("load is no longer cancellable");
            assert_eq!(loaded.state, EngineRuntimeState::Loaded);
            let finished = pool.load_registry().wait(&active.load_id).await.unwrap();
            assert_eq!(finished.state, LoadState::Loaded);
            assert_eq!(finished.bytes_done, finished.bytes_total);
            let stages: Vec<LoadStage> = finished
                .completed_stages
                .iter()
                .map(|stage| stage.stage)
                .collect();
            assert_eq!(
                stages,
                [
                    LoadStage::Queued,
                    LoadStage::PreparingMemory,
                    LoadStage::ReadingWeights,
                    LoadStage::BuildingModel,
                    LoadStage::StartingEngine,
                ]
            );
        }

        fn change_files(lease: &crate::core::engine_pool::EngineLease) {
            let EngineVariant::Test(engine) = lease.engine() else {
                panic!("test engine");
            };
            engine
                .files_changed
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn a_request_loads_a_model_again_once_its_files_changed() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let (_, first) = pool.resolve_engine(Some("alpha")).await.unwrap();
            assert_eq!(fixture.hook.loads_started(), 1);
            change_files(&first);
            // The engine is left to the request still running on it.
            let (_, second) = pool.resolve_engine(Some("alpha")).await.unwrap();
            assert_eq!(fixture.hook.loads_started(), 1);
            drop((first, second));

            let (a, b) = tokio::join!(
                pool.resolve_engine(Some("alpha")),
                pool.resolve_engine(Some("alpha"))
            );
            drop((a.unwrap(), b.unwrap()));
            assert_eq!(fixture.hook.loads_started(), 2);
            drop(pool.resolve_engine(Some("alpha")).await.unwrap());
            assert_eq!(fixture.hook.loads_started(), 2);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn changed_files_that_do_not_load_say_so_until_the_model_loads() {
            use crate::core::engine_pool::EngineLease;
            use crate::core::load_error::{classify_load_error, MODEL_FILES_UNUSABLE_CODE};
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let code = |result: anyhow::Result<(String, EngineLease)>| {
                classify_load_error(&result.err().expect("load fails")).code
            };
            let (_, lease) = pool.resolve_engine(Some("alpha")).await.unwrap();
            change_files(&lease);
            drop(lease);
            fixture
                .hook
                .fail_with(Some(|| anyhow::anyhow!("invalid tensor header")));
            for _ in 0..2 {
                let failed = pool.resolve_engine(Some("alpha")).await;
                assert_eq!(code(failed), Some(MODEL_FILES_UNUSABLE_CODE));
            }
            fixture.hook.fail_with(None);
            pool.load_model("alpha").await.expect("a load repairs it");
            let (_, lease) = pool.resolve_engine(Some("alpha")).await.unwrap();

            // A lack of memory keeps its own reason.
            change_files(&lease);
            drop(lease);
            fixture
                .hook
                .fail_with(Some(|| anyhow::anyhow!("failed to allocate")));
            let failed = pool.resolve_engine(Some("alpha")).await;
            assert_eq!(code(failed), Some("gpu_memory_insufficient"));
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn cancel_reload_restores_previous_engine() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            pool.load_model("alpha").await.expect("initial load");
            let old_slot = pool.inner.slots.lock().await["alpha"].clone();
            let old_engine = loaded_engine(&pool, "alpha").await;

            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let mut changed = fixture.config.clone();
            changed.default_max_output_tokens = Some(77);
            let reload = tokio::spawn({
                let pool = pool.clone();
                async move { pool.reload_dynamic_model(changed, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let active = wait_for_load(&pool, "alpha").await;
            assert_eq!(active.kind, LoadKind::Reload);
            assert_eq!(active.trigger, LoadTriggerKind::Admin);
            pool.load_registry()
                .cancel(&active.load_id)
                .expect("cancel reload");
            fixture.hook.release();

            let error = tokio::time::timeout(WAIT, reload)
                .await
                .expect("reload stops")
                .expect("join")
                .expect_err("cancelled reload");
            assert!(is_load_cancelled(&error), "{error:#}");
            assert!(Arc::ptr_eq(
                &pool.inner.slots.lock().await["alpha"],
                &old_slot
            ));
            assert!(pool
                .loaded_model_infos()
                .await
                .iter()
                .any(|model| model.id == "alpha"));
            let (_, lease) = pool.resolve_engine(Some("alpha")).await.expect("request");
            assert!(std::ptr::eq(lease.engine(), &*old_engine));
            let finished = pool.load_registry().wait(&active.load_id).await.unwrap();
            assert_eq!(finished.state, LoadState::Cancelled);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn request_during_cancelled_reload_is_served_by_restored_engine() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            pool.load_model("alpha").await.expect("initial load");
            let old_engine = loaded_engine(&pool, "alpha").await;

            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let mut changed = fixture.config.clone();
            changed.default_max_output_tokens = Some(77);
            let reload = tokio::spawn({
                let pool = pool.clone();
                async move { pool.reload_dynamic_model(changed, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            // The request finds the reload's new slot and waits for it.
            let request = tokio::spawn({
                let pool = pool.clone();
                async move {
                    pool.resolve_engine(Some("alpha"))
                        .await
                        .map(|(_, lease)| lease)
                }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!request.is_finished());

            let active = wait_for_load(&pool, "alpha").await;
            pool.load_registry()
                .cancel(&active.load_id)
                .expect("cancel reload");
            fixture.hook.pause_at(None);
            fixture.hook.release();
            let error = tokio::time::timeout(WAIT, reload)
                .await
                .expect("reload stops")
                .expect("join")
                .expect_err("cancelled reload");
            assert!(is_load_cancelled(&error), "{error:#}");

            let lease = tokio::time::timeout(WAIT, request)
                .await
                .expect("request finishes")
                .expect("join")
                .unwrap_or_else(|error| panic!("request is served: {error:#}"));
            assert!(std::ptr::eq(lease.engine(), &*old_engine));
            assert_eq!(fixture.hook.loads_started(), 2);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn replaced_slot_does_not_load_after_the_reload_succeeds() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let replaced = pool.inner.slots.lock().await["alpha"].clone();
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let reload = tokio::spawn({
                let pool = pool.clone();
                let config = fixture.config.clone();
                async move { pool.reload_dynamic_model(config, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let stale = tokio::spawn({
                let pool = pool.inner.clone();
                async move {
                    replaced
                        .ensure_loaded(
                            &pool,
                            super::EngineLoadTrigger::Request,
                            EngineLoadOptions::new(LoadTriggerKind::Request),
                        )
                        .await
                        .map(|_| ())
                }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!stale.is_finished());
            fixture.hook.pause_at(None);
            fixture.hook.release();
            tokio::time::timeout(WAIT, reload)
                .await
                .expect("reload finishes")
                .expect("join")
                .expect("reloaded");
            let error = tokio::time::timeout(WAIT, stale)
                .await
                .expect("stale request ends with the reload")
                .expect("join")
                .expect_err("the stale slot is no longer the model's");
            assert!(
                error
                    .downcast_ref::<crate::core::engine_pool::EngineSlotReplaced>()
                    .is_some(),
                "{error:#}"
            );
            // The request resolves again and is served by the reloaded engine.
            pool.resolve_engine(Some("alpha")).await.expect("request");
            assert_eq!(fixture.hook.loads_started(), 1);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn duplicate_load_same_config_joins() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let first = tokio::spawn({
                let pool = pool.clone();
                let config = fixture.config.clone();
                async move { pool.reload_dynamic_model(config, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            // `pinned` and `set_default` do not change what gets loaded.
            let mut same = fixture.config.clone();
            same.pinned = true;
            let second = tokio::spawn({
                let pool = pool.clone();
                async move { pool.reload_dynamic_model(same, true).await }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!second.is_finished());
            assert_eq!(pool.load_registry().list().len(), 1);
            fixture.hook.release();

            for load in [first, second] {
                let result = tokio::time::timeout(WAIT, load)
                    .await
                    .expect("load finishes")
                    .expect("join")
                    .expect("joined load succeeds");
                assert_eq!(result.state, EngineRuntimeState::Loaded);
            }
            assert_eq!(fixture.hook.loads_started(), 1);
            let loads = pool.load_registry().list();
            assert_eq!(loads.len(), 1);
            assert_eq!(loads[0].state, LoadState::Loaded);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn duplicate_load_different_config_conflicts() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let first = tokio::spawn({
                let pool = pool.clone();
                let config = fixture.config.clone();
                async move { pool.reload_dynamic_model(config, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let active = wait_for_load(&pool, "alpha").await;
            let mut other = fixture.config.clone();
            other.default_max_output_tokens = Some(99);
            let error = pool
                .reload_dynamic_model(other, false)
                .await
                .expect_err("different configuration conflicts");
            let conflict = error
                .downcast_ref::<LoadInProgress>()
                .unwrap_or_else(|| panic!("load_in_progress error: {error:#}"));
            assert_eq!(conflict.load_id, active.load_id);
            fixture.hook.release();

            let loaded = tokio::time::timeout(WAIT, first)
                .await
                .expect("first load finishes")
                .expect("join")
                .expect("first load is unaffected");
            assert_eq!(loaded.state, EngineRuntimeState::Loaded);
            assert_eq!(pool.load_registry().list().len(), 1);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn request_triggered_load_is_registered() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let (_, lease) = pool.resolve_engine(Some("alpha")).await.expect("request");
            drop(lease);
            let loads = pool.load_registry().list();
            assert_eq!(loads.len(), 1);
            assert_eq!(loads[0].model, "alpha");
            assert_eq!(loads[0].trigger, LoadTriggerKind::Request);
            assert_eq!(loads[0].kind, LoadKind::Load);
            assert_eq!(loads[0].state, LoadState::Loaded);
        }

        /// Single-threaded runtime: when the load finishes, the queued load
        /// woken by the released gate runs before the request that started
        /// the first load, exactly the order that let it evict an idle model.
        #[tokio::test(flavor = "current_thread")]
        #[serial_test::serial(model_load_governor)]
        async fn request_triggered_load_holds_its_lease_when_loaded() {
            let mut dirs = Vec::new();
            let mut models = Vec::new();
            for id in ["alpha", "beta"] {
                let dir = write_minimal_model_config("qwen3_5");
                std::fs::write(dir.join("model.safetensors"), vec![0_u8; 1024])
                    .expect("weight size fixture");
                models.push(model_config(id, &dir, EngineLoadPolicy::Lazy));
                dirs.push(dir);
            }
            let config = super::EnginePoolConfig {
                default_model: Some("alpha".to_string()),
                max_loaded_models: Some(1),
                models,
            };
            let pool = EnginePoolState::new(config, runtime_config())
                .await
                .expect("pool");
            let hook = pool.install_test_load_hook();
            hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let request = tokio::spawn({
                let pool = pool.clone();
                async move {
                    pool.resolve_engine(Some("alpha"))
                        .await
                        .map(|(_, lease)| lease)
                }
            });
            assert_eq!(hook.wait_reached().await, TestLoadPause::ReadingWeights);
            hook.pause_at(None);
            let control = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("beta").await }
            });
            assert_eq!(wait_for_load(&pool, "beta").await.state, LoadState::Queued);
            hook.release();

            let lease = tokio::time::timeout(WAIT, request)
                .await
                .expect("request finishes")
                .expect("join")
                .expect("request gets alpha");
            // The full pool cannot evict alpha while its request holds the
            // lease, so the queued load is refused instead of thrashing.
            let error = tokio::time::timeout(WAIT, control)
                .await
                .expect("queued load finishes")
                .expect("join")
                .expect_err("pool is full of busy models");
            assert!(
                format!("{error:#}").contains("engine pool capacity reached"),
                "{error:#}"
            );
            assert_eq!(hook.loads_started(), 1);
            let alpha = slot_snapshot(&pool, "alpha").await;
            assert_eq!(alpha.state, EngineRuntimeState::Loaded);
            assert_eq!(alpha.request_count, 1);
            drop(lease);
            for dir in dirs {
                let _ = std::fs::remove_dir_all(dir);
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn request_during_load_joins_it() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let control = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("alpha").await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let request = tokio::spawn({
                let pool = pool.clone();
                async move { pool.resolve_engine(Some("alpha")).await.map(|_| ()) }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!request.is_finished());
            fixture.hook.release();
            tokio::time::timeout(WAIT, control)
                .await
                .expect("control load")
                .expect("join")
                .expect("loaded");
            tokio::time::timeout(WAIT, request)
                .await
                .expect("request")
                .expect("join")
                .expect("request joins the load");
            assert_eq!(fixture.hook.loads_started(), 1);
            assert_eq!(pool.load_registry().list().len(), 1);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn replaced_slot_waits_for_the_registered_reload() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let replaced = pool.inner.slots.lock().await["alpha"].clone();
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let reload = tokio::spawn({
                let pool = pool.clone();
                let config = fixture.config.clone();
                async move { pool.reload_dynamic_model(config, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            // A request that resolved the slot before the swap must not start
            // a second load of the model.
            let stale = tokio::spawn({
                let pool = pool.inner.clone();
                async move {
                    replaced
                        .ensure_loaded(
                            &pool,
                            super::EngineLoadTrigger::Request,
                            EngineLoadOptions::new(LoadTriggerKind::Request),
                        )
                        .await
                        .map(|_| ())
                }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!stale.is_finished());
            assert_eq!(pool.load_registry().list().len(), 1);

            let active = wait_for_load(&pool, "alpha").await;
            pool.load_registry()
                .cancel(&active.load_id)
                .expect("cancel");
            fixture.hook.release();
            let error = tokio::time::timeout(WAIT, stale)
                .await
                .expect("stale request ends with the reload")
                .expect("join")
                .expect_err("reload was cancelled");
            assert!(is_load_cancelled(&error), "{error:#}");
            let error = reload.await.expect("join").expect_err("cancelled");
            assert!(is_load_cancelled(&error), "{error:#}");
            assert_eq!(fixture.hook.loads_started(), 1);
        }

        /// A caller that joined a load reports its failure with the code and
        /// message the load's own caller got.
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn joined_load_keeps_the_capability_error_code() {
            use crate::core::load_error::classify_load_error;
            use crate::core::model_management::{
                ModelCapabilityError, DIFFUSION_GEMMA_MTP_UNSUPPORTED_CODE,
                DIFFUSION_GEMMA_MTP_UNSUPPORTED_MESSAGE,
            };
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            fixture.hook.fail_with(Some(|| {
                ModelCapabilityError {
                    code: DIFFUSION_GEMMA_MTP_UNSUPPORTED_CODE,
                    message: DIFFUSION_GEMMA_MTP_UNSUPPORTED_MESSAGE.into(),
                }
                .into()
            }));
            let initiator = tokio::spawn({
                let pool = pool.clone();
                let config = fixture.config.clone();
                async move { pool.reload_dynamic_model(config, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let active = wait_for_load(&pool, "alpha").await;
            let joiner = tokio::spawn({
                let pool = pool.clone();
                let fingerprint =
                    crate::core::engine_pool::engine_model_config_fingerprint(&fixture.config);
                async move { pool.join_in_progress_load(&active, &fingerprint).await }
            });
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!joiner.is_finished());
            fixture.hook.release();

            let initiator = tokio::time::timeout(WAIT, initiator)
                .await
                .expect("load ends")
                .expect("join")
                .expect_err("load fails");
            let joiner = tokio::time::timeout(WAIT, joiner)
                .await
                .expect("joiner ends")
                .expect("join")
                .expect_err("joined load fails");
            let initiator = classify_load_error(&initiator);
            assert_eq!(initiator.code, Some(DIFFUSION_GEMMA_MTP_UNSUPPORTED_CODE));
            assert_eq!(classify_load_error(&joiner), initiator);
        }

        /// A cancelled first load answers the requests waiting on it with the
        /// cancel, whichever slot they found; only a later request loads.
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn request_waiting_on_cancelled_first_load_is_not_reloaded() {
            use crate::core::load_error::{classify_load_error, LOAD_CANCELLED_CODE};
            for via_reload in [false, true] {
                let fixture = fixture(false).await;
                let pool = fixture.pool.clone();
                let old_slot = pool.inner.slots.lock().await["alpha"].clone();
                fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
                let load = tokio::spawn({
                    let pool = pool.clone();
                    let config = fixture.config.clone();
                    async move {
                        if via_reload {
                            pool.reload_dynamic_model(config, false).await.map(|_| ())
                        } else {
                            pool.load_model("alpha").await.map(|_| ())
                        }
                    }
                });
                assert_eq!(
                    fixture.hook.wait_reached().await,
                    TestLoadPause::ReadingWeights
                );
                // One request finds the model's current slot, one the slot it
                // had when the load started.
                let current = tokio::spawn({
                    let pool = pool.clone();
                    async move { pool.resolve_engine(Some("alpha")).await.map(|_| ()) }
                });
                let stale = tokio::spawn({
                    let pool = pool.inner.clone();
                    async move {
                        old_slot
                            .ensure_loaded(
                                &pool,
                                super::EngineLoadTrigger::Request,
                                EngineLoadOptions::new(LoadTriggerKind::Request),
                            )
                            .await
                            .map(|_| ())
                    }
                });
                tokio::time::sleep(Duration::from_millis(50)).await;
                assert!(!current.is_finished());
                assert!(!stale.is_finished());

                let active = wait_for_load(&pool, "alpha").await;
                pool.load_registry()
                    .cancel(&active.load_id)
                    .expect("cancel first load");
                fixture.hook.pause_at(None);
                fixture.hook.release();
                let error = tokio::time::timeout(WAIT, load)
                    .await
                    .expect("load stops")
                    .expect("join")
                    .expect_err("cancelled load");
                assert!(is_load_cancelled(&error), "{error:#}");
                for (name, waiter) in [("current", current), ("stale", stale)] {
                    let error = tokio::time::timeout(WAIT, waiter)
                        .await
                        .unwrap_or_else(|_| panic!("{name} request ends with the cancel"))
                        .expect("join")
                        .expect_err("the waited load was cancelled");
                    assert!(is_load_cancelled(&error), "{name}: {error:#}");
                    assert_eq!(
                        classify_load_error(&error).code,
                        Some(LOAD_CANCELLED_CODE),
                        "{name}"
                    );
                }
                assert_eq!(fixture.hook.loads_started(), 1, "reload: {via_reload}");
                assert_eq!(
                    slot_snapshot(&pool, "alpha").await.state,
                    EngineRuntimeState::Unloaded
                );

                // A request made after the cancel loads the model.
                pool.resolve_engine(Some("alpha"))
                    .await
                    .expect("later request loads");
                assert_eq!(fixture.hook.loads_started(), 2, "reload: {via_reload}");
            }
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn dropped_caller_future_does_not_cancel_load() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();

            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            let caller = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("alpha").await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let active = wait_for_load(&pool, "alpha").await;
            caller.abort();
            assert!(caller.await.expect_err("aborted").is_cancelled());
            fixture.hook.release();
            let finished = tokio::time::timeout(WAIT, pool.load_registry().wait(&active.load_id))
                .await
                .expect("load continues")
                .expect("known load");
            assert_eq!(finished.state, LoadState::Loaded);
            assert_eq!(
                slot_snapshot(&pool, "alpha").await.state,
                EngineRuntimeState::Loaded
            );

            // A dropped reload caller still swaps in the new engine.
            let mut changed = fixture.config.clone();
            changed.default_max_output_tokens = Some(55);
            let caller = tokio::spawn({
                let pool = pool.clone();
                async move { pool.reload_dynamic_model(changed, false).await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let active = wait_for_load(&pool, "alpha").await;
            caller.abort();
            let _ = caller.await;
            fixture.hook.release();
            let finished = tokio::time::timeout(WAIT, pool.load_registry().wait(&active.load_id))
                .await
                .expect("reload continues")
                .expect("known load");
            assert_eq!(finished.state, LoadState::Loaded);
            let slot = pool.inner.slots.lock().await["alpha"].clone();
            assert_eq!(slot.model.default_max_output_tokens, Some(55));
            assert_eq!(
                slot.runtime_snapshot().await.state,
                EngineRuntimeState::Loaded
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[ignore = "requires QWEN35_MODEL pointing to a real checkpoint"]
        #[serial_test::serial(mlx_metal)]
        async fn real_model_cancel_during_weights_then_load_reports_progress() {
            let model_dir = PathBuf::from(
                std::env::var("QWEN35_MODEL")
                    .expect("QWEN35_MODEL must point to a real Qwen3.5 checkpoint"),
            );
            let pool = EnginePoolState::new_dynamic(runtime_config(), Some(3)).expect("pool");
            pool.register_dynamic_model(
                model_config("alpha", &model_dir, EngineLoadPolicy::Lazy),
                false,
                None,
            )
            .await
            .expect("register alpha");

            let load = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("alpha").await }
            });
            let reading = tokio::time::timeout(WAIT, async {
                loop {
                    if let Some(load) = pool.load_registry().in_progress_for("alpha") {
                        if matches!(
                            load.stage,
                            LoadStage::ReadingWeights | LoadStage::BuildingModel
                        ) {
                            return load;
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("load reaches its weights");
            pool.load_registry()
                .cancel(&reading.load_id)
                .expect("cancel while reading weights");
            let error = load.await.expect("join").expect_err("cancelled load");
            assert!(is_load_cancelled(&error), "{error:#}");
            assert_eq!(
                slot_snapshot(&pool, "alpha").await.state,
                EngineRuntimeState::Unloaded
            );

            let loaded = pool.load_model("alpha").await.expect("load after cancel");
            assert_eq!(loaded.state, EngineRuntimeState::Loaded);
            let finished = pool
                .load_registry()
                .list()
                .into_iter()
                .find(|load| load.state == LoadState::Loaded)
                .expect("finished load listed");
            assert!(finished.bytes_total > 0);
            assert_eq!(finished.bytes_done, finished.bytes_total);
            let stages: Vec<LoadStage> = finished
                .completed_stages
                .iter()
                .map(|stage| stage.stage)
                .collect();
            assert_eq!(
                stages,
                [
                    LoadStage::Queued,
                    LoadStage::PreparingMemory,
                    LoadStage::ReadingWeights,
                    LoadStage::BuildingModel,
                    LoadStage::StartingEngine,
                ]
            );
        }

        fn metrics_model(
            pool: &EnginePoolState,
            id: &str,
        ) -> Option<crate::core::runtime_metrics::ModelView> {
            pool.metrics_hub()
                .snapshot_now()
                .models
                .into_iter()
                .find(|model| model.id == id)
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_tracks_slot_lifecycle() {
            use crate::core::runtime_metrics::{ActivityState, ModelMode, ModelState};
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            // Registered but never loaded: not listed.
            assert!(metrics_model(&pool, "alpha").is_none());

            fixture
                .hook
                .pause_at(Some(TestLoadPause::AfterPreparingMemory));
            let load = tokio::spawn({
                let pool = pool.clone();
                async move { pool.load_model("alpha").await }
            });
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::AfterPreparingMemory
            );
            // The slot turns `Loading` only after memory preparation.
            fixture.hook.pause_at(Some(TestLoadPause::ReadingWeights));
            fixture.hook.release();
            assert_eq!(
                fixture.hook.wait_reached().await,
                TestLoadPause::ReadingWeights
            );
            let loading = metrics_model(&pool, "alpha").expect("loading model listed");
            assert_eq!(loading.state, ModelState::Loading);
            assert_eq!(loading.kind, "causal");
            assert_eq!(loading.mode, Some(ModelMode::Normal));
            assert_eq!(
                pool.metrics_hub().snapshot_now().activity.state,
                ActivityState::Loading
            );

            fixture.hook.release();
            tokio::time::timeout(WAIT, load)
                .await
                .expect("load finishes")
                .expect("join")
                .expect("load alpha");
            let loaded = metrics_model(&pool, "alpha").expect("loaded model listed");
            assert_eq!(loaded.state, ModelState::Loaded);
            assert!(!loaded.is_default);
            pool.set_default_model("alpha").await.expect("set default");
            assert!(metrics_model(&pool, "alpha").expect("listed").is_default);

            pool.unload_dynamic_model("alpha").await.expect("unload");
            assert!(metrics_model(&pool, "alpha").is_none());
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_idle_unload_follows_pinning() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            pool.metrics_hub()
                .set_model_ttl(Some(Duration::from_secs(60)));
            pool.load_model("alpha").await.expect("load alpha");
            let loaded = metrics_model(&pool, "alpha").expect("listed");
            assert!(loaded.weight_bytes.is_some());
            assert!(loaded.idle_unload_unix_ms.is_some());

            pool.set_model_pinned("alpha", true).await.expect("pin");
            let pinned = metrics_model(&pool, "alpha").expect("listed");
            assert_eq!(pinned.idle_unload_unix_ms, None);

            pool.set_model_pinned("alpha", false).await.expect("unpin");
            let unpinned = metrics_model(&pool, "alpha").expect("listed");
            assert!(unpinned.idle_unload_unix_ms.is_some());
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn idle_unload_counts_from_the_end_of_the_last_request() {
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            let ttl = Duration::from_millis(500);
            pool.metrics_hub().set_model_ttl(Some(ttl));
            let (_, lease) = pool.resolve_engine(Some("alpha")).await.expect("request");
            let slot = pool.inner.slots.lock().await["alpha"].clone();
            let at_start = metrics_model(&pool, "alpha")
                .expect("listed")
                .idle_unload_unix_ms
                .expect("idle unload time");

            // The request outlasts the idle limit and keeps its model.
            tokio::time::sleep(Duration::from_millis(600)).await;
            assert!(!slot.unload_if_ttl_expired(super::unix_time_ms(), ttl).await);

            // Once it ends, the idle time starts over.
            drop(lease);
            assert!(!slot.unload_if_ttl_expired(super::unix_time_ms(), ttl).await);
            let at_end = metrics_model(&pool, "alpha")
                .expect("listed")
                .idle_unload_unix_ms
                .expect("idle unload time");
            assert!(at_end >= at_start + 600, "{at_start} -> {at_end}");
            assert!(
                slot.unload_if_ttl_expired(super::unix_time_ms() + 1_000, ttl)
                    .await
            );
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_keeps_failed_load_with_error() {
            use crate::core::runtime_health::HealthDegradedReason;
            use crate::core::runtime_metrics::ModelState;
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture
                .hook
                .fail_with(Some(|| anyhow::anyhow!("weights are corrupted")));
            pool.load_model("alpha").await.expect_err("load fails");

            let failed = metrics_model(&pool, "alpha").expect("failed model listed");
            assert_eq!(failed.state, ModelState::Failed);
            let last_error = failed.last_error.expect("failed model keeps its error");
            assert!(last_error.contains("weights are corrupted"), "{last_error}");
            assert!(pool
                .metrics_hub()
                .snapshot_now()
                .health
                .degraded_reasons
                .contains(&HealthDegradedReason::ModelFailed));
        }

        async fn record_prefix_lookup(pool: &EnginePoolState, id: &str) {
            match &*loaded_engine(pool, id).await {
                EngineVariant::Test(engine) => {
                    engine.runtime_usage.record_prefix_cache_lookup(10, 4)
                }
                _ => panic!("`{id}` is not a test engine"),
            }
        }

        fn prefix_totals(pool: &EnginePoolState) -> (u64, u64) {
            let prefix = pool.metrics_hub().snapshot_now().prefix_cache;
            (prefix.hit_tokens, prefix.eligible_tokens)
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_reattach_keeps_prefix_totals() {
            use crate::core::runtime_metrics::ModelState;
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            pool.load_model("alpha").await.expect("load alpha");
            record_prefix_lookup(&pool, "alpha").await;
            assert_eq!(prefix_totals(&pool), (4, 10));

            // What a reload that fails before publishing anything does to the
            // slot it restores: the same engine is published again.
            let slot = pool.inner.slots.lock().await["alpha"].clone();
            slot.detach_metrics().await;
            slot.attach_metrics().await;
            assert_eq!(
                metrics_model(&pool, "alpha").expect("listed").state,
                ModelState::Loaded
            );
            assert_eq!(prefix_totals(&pool), (4, 10));
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_restores_loaded_entry_after_failed_reload() {
            use crate::core::runtime_metrics::ModelState;
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            pool.load_model("alpha").await.expect("load alpha");
            fixture
                .hook
                .fail_with(Some(|| anyhow::anyhow!("weights are corrupted")));
            pool.reload_dynamic_model(fixture.config.clone(), false)
                .await
                .expect_err("reload fails");
            // The previous engine still serves the model.
            let restored = metrics_model(&pool, "alpha").expect("listed");
            assert_eq!(restored.state, ModelState::Loaded);
            assert_eq!(restored.last_error, None);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_drops_failed_entry_when_the_model_is_registered_again() {
            use crate::core::runtime_metrics::ModelState;
            let fixture = fixture(false).await;
            let pool = fixture.pool.clone();
            fixture
                .hook
                .fail_with(Some(|| anyhow::anyhow!("weights are corrupted")));
            pool.load_model("alpha").await.expect_err("load fails");
            assert_eq!(
                metrics_model(&pool, "alpha").expect("listed").state,
                ModelState::Failed
            );
            pool.register_dynamic_model(fixture.config.clone(), false, None)
                .await
                .expect("register alpha again");
            assert!(metrics_model(&pool, "alpha").is_none());
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        #[serial_test::serial(model_load_governor)]
        async fn metrics_hub_keeps_capacity_rejection_as_failed() {
            use crate::core::runtime_metrics::ModelState;
            let pool = EnginePoolState::new_dynamic(runtime_config(), Some(1)).expect("pool");
            let _hook = pool.install_test_load_hook();
            let mut dirs = Vec::new();
            for id in ["alpha", "beta"] {
                let model_dir = write_minimal_model_config("qwen3_5");
                std::fs::write(model_dir.join("model.safetensors"), vec![0_u8; 1024])
                    .expect("weight size fixture");
                pool.register_dynamic_model(
                    model_config(id, &model_dir, EngineLoadPolicy::Lazy),
                    false,
                    None,
                )
                .await
                .expect("register model");
                dirs.push(model_dir);
            }
            pool.load_model("alpha").await.expect("load alpha");
            pool.load_model("beta").await.expect_err("pool is full");

            let rejected = metrics_model(&pool, "beta").expect("rejected model listed");
            assert_eq!(rejected.state, ModelState::Failed);
            let last_error = rejected.last_error.expect("rejection keeps its error");
            assert!(last_error.contains("capacity reached"), "{last_error}");
            assert_eq!(
                slot_snapshot(&pool, "beta").await.unload_reason,
                Some(EngineUnloadReason::CapacityRejected)
            );
            for dir in dirs {
                let _ = std::fs::remove_dir_all(dir);
            }
        }

        #[test]
        fn sampling_hot_update_requires_the_same_engine_configuration() {
            let config = model_config(
                "alpha",
                &PathBuf::from("/models/alpha"),
                EngineLoadPolicy::Lazy,
            );
            let mut updated = config.clone();
            updated.sampling_defaults.temperature = Some(0.0);
            assert!(super::super::only_sampling_changed(&config, &updated));
            let mut changed = updated.clone();
            changed
                .scheduler_runtime_profile
                .as_mut()
                .unwrap()
                .config
                .max_cache_cap = 1_048_576;
            assert!(!super::super::only_sampling_changed(&config, &changed));
            updated.path = PathBuf::from("/models/new-snapshot");
            assert!(!super::super::only_sampling_changed(&config, &updated));
        }

        #[test]
        fn config_fingerprint_ignores_pin_and_default_only() {
            let model_dir = PathBuf::from("/models/alpha");
            let config = model_config("alpha", &model_dir, EngineLoadPolicy::Lazy);
            let fingerprint = super::super::engine_model_config_fingerprint(&config);
            let mut same = config.clone();
            same.pinned = true;
            same.default = true;
            assert_eq!(
                super::super::engine_model_config_fingerprint(&same),
                fingerprint
            );
            let mut other = config;
            other.default_max_output_tokens = Some(1);
            assert_ne!(
                super::super::engine_model_config_fingerprint(&other),
                fingerprint
            );
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EngineModelSnapshot {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<usize>,
    pub load_policy: EngineLoadPolicy,
    pub state: EngineRuntimeState,
    pub unload_reason: Option<EngineUnloadReason>,
    pub last_error: Option<String>,
    pub changed_unix_ms: Option<u64>,
    pub load_started_unix_ms: Option<u64>,
    pub loaded_unix_ms: Option<u64>,
    pub last_used_unix_ms: Option<u64>,
    pub failed_unix_ms: Option<u64>,
    pub load_attempts: u64,
    pub request_count: u64,
}
