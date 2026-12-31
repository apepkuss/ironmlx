//! Isolated multi-sequence DFlash2 execution actor.
//!
//! The actor intentionally does not construct or drive [`crate::core::Scheduler`].
//! It owns the DFlash2 draft model and drives request-local DFlash2 streams on
//! one blocking worker so cache/PRNG state remains isolated and MLX stream
//! affinity is stable. Compatible rows execute in persistent B=N tensor groups;
//! unmatched or divergent rows retain the qualified B1 path. `b_max` controls
//! the number of concurrently active sequences.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::Context;
use tokio::sync::{mpsc, oneshot, Mutex};

use crate::core::dflash2::{
    DFlash2PrefixCache, DFlash2RaggedBatchCache, DFlash2TensorBatchCache,
    DFlash2TextGenerationStream,
};
use crate::core::dflash2_step_diagnostic::DFlash2StepDiagnostic;
use crate::core::generation_types::{GenerateEvent, GenerateRequest, RequestPriority};
use crate::core::memory_budget::BudgetState;
use crate::core::runtime_health::DFlash2RaggedLinearCounters;
use crate::core::scheduler::{GenerationError, RequestId, SchedulerError, StepEvent};
use crate::core::scheduler_actor::AdmitReply;
use crate::Result;
use ironmlx_lm::core::vision::DenseVlMethods;
use {ironmlx_lm::core::model::Model, ironmlx_lm::core::tokenizer::Tokenizer};
use {
    ironmlx_lm::models::dflash2::DFlash2DraftModel, ironmlx_lm::models::dflash2::DFlash2Target,
    ironmlx_lm::models::dflash2::DFlash2TargetCacheCost,
};

struct ActiveDFlash2Request<'m, M>
where
    M: DFlash2Target,
{
    request_id: RequestId,
    priority: RequestPriority,
    event_tx: mpsc::UnboundedSender<StepEvent>,
    stream: DFlash2TextGenerationStream<'m, M>,
    memory_charge: DFlash2MemoryCharge,
    /// Error from taking the first token for publication at admission. The
    /// token has left the stream, so the next step fails the request through
    /// the normal completion instead of decoding on without it.
    admission_failure: Option<GenerationError>,
}

/// Test fault injection: fail the next admission first-token publication
/// after the token has been taken, as a detokenizer error would.
#[cfg(test)]
pub(crate) static FAIL_NEXT_ADMISSION_FIRST_TOKEN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(any(test, feature = "test-support"))]
fn diagnostic_first_token_failure() -> bool {
    #[cfg(test)]
    if FAIL_NEXT_ADMISSION_FIRST_TOKEN.swap(false, Ordering::SeqCst) {
        return true;
    }
    static REMAINING: std::sync::OnceLock<AtomicUsize> = std::sync::OnceLock::new();
    REMAINING
        .get_or_init(|| {
            AtomicUsize::new(
                std::env::var("IRONMLX_DIAGNOSTIC_DFLASH2_PUBLICATION_FAILURES")
                    .ok()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(0),
            )
        })
        .try_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
            count.checked_sub(1)
        })
        .is_ok()
}

#[derive(Default)]
struct DFlash2StepOutcome {
    events: Vec<GenerateEvent>,
    cancelled: bool,
    finished: bool,
    failure: Option<GenerationError>,
}

struct DFlash2TensorGroup {
    request_ids: Vec<RequestId>,
    cache: DFlash2TensorBatchCache,
}

fn tensor_group_positions<'m, M>(
    active: &[ActiveDFlash2Request<'m, M>],
    request_ids: &[RequestId],
) -> Option<Vec<usize>>
where
    M: DFlash2Target,
{
    request_ids
        .iter()
        .map(|request_id| {
            active
                .iter()
                .position(|request| request.request_id == *request_id)
        })
        .collect()
}

fn tensor_group_streams_mut<'a, 'm, M>(
    active: &'a mut [ActiveDFlash2Request<'m, M>],
    indices: &[usize],
) -> Result<Vec<&'a mut DFlash2TextGenerationStream<'m, M>>>
where
    M: DFlash2Target,
{
    let mut streams = Vec::with_capacity(indices.len());
    let mut tail = active;
    let mut base = 0_usize;
    for &index in indices {
        anyhow::ensure!(
            index >= base && index < base + tail.len(),
            "DFlash2 tensor group indices must be strictly increasing and in range"
        );
        let offset = index - base;
        let (_, from_row) = tail.split_at_mut(offset);
        let (row, remaining) = from_row
            .split_first_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash2 tensor group row is missing"))?;
        streams.push(&mut row.stream);
        tail = remaining;
        base = index + 1;
    }
    Ok(streams)
}

/// Tree/linear switch setting (on with the M5 profile).
const RAGGED_LINEAR_ENV: &str = ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_LINEAR;
/// Ragged linear windows use verify width `draft_len + 1` for 2..=4 rows.
const RAGGED_LINEAR_MAX_WIDTH: usize = 4;
/// Diagnostic only: an extra limit (bytes) on the KV budget charge allowed
/// when reserving a ragged group cache, to exercise the budget fallback.
const RAGGED_BUDGET_LIMIT_ENV: &str = "IRONMLX_DIAGNOSTIC_DFLASH2_RAGGED_BUDGET_LIMIT_BYTES";

/// Rows sharing one batched target cache for ragged linear windows. Each
/// row's own target cache is stale while the group exists; the group cache
/// is scattered back before any member runs another window path or leaves.
struct DFlash2RaggedGroup {
    request_ids: Vec<RequestId>,
    cache: DFlash2RaggedBatchCache,
    /// KV budget charge of the batched cache; released when the group is
    /// dropped (scatter on membership change, finish, cancel, pause or
    /// failure).
    memory_charge: DFlash2MemoryCharge,
}

/// Charge the KV budget for a ragged group cache: `rows` sequences of
/// `cap_tokens` each, the same cost model as an admission. `limit` is the
/// diagnostic extra limit on the resulting active charge.
/// Process-memory headroom for a ragged group cache, mirroring admission:
/// refresh the governor sample first (decode does not sample, so a reserve
/// on stale telemetry would fail closed and force soft pressure for later
/// admissions), fall back without reserving unless pressure is normal, then
/// reserve. The caller commits the reservation once the cache exists.
fn reserve_ragged_group_headroom(
    governor: &crate::core::process_memory::SharedProcessMemoryGovernor,
    bytes: usize,
    refresh: impl FnOnce(
        &crate::core::process_memory::ProcessMemoryGovernor,
    ) -> crate::core::process_memory::MemoryGovernorSnapshot,
) -> Result<crate::core::process_memory::MemoryReservation> {
    let snapshot = refresh(governor);
    anyhow::ensure!(
        snapshot.pressure_level == crate::core::process_memory::PressureLevel::Normal
            && !snapshot.telemetry_degraded,
        "process memory pressure {:?} (telemetry degraded: {})",
        snapshot.pressure_level,
        snapshot.telemetry_degraded
    );
    governor
        .try_reserve(bytes, "dflash2_ragged_group")
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn reserve_ragged_group_memory(
    budget_state: &BudgetState,
    cache_cost: DFlash2TargetCacheCost,
    cap_tokens: usize,
    rows: usize,
    limit: Option<usize>,
) -> Result<DFlash2MemoryCharge> {
    let requested_bytes = cache_cost.request_bytes(cap_tokens).saturating_mul(rows);
    if let Some(limit) = limit {
        let active_bytes = budget_state.active_bytes();
        if active_bytes.saturating_add(requested_bytes) > limit {
            return Err(anyhow::Error::new(SchedulerError::MemoryBudgetExceeded {
                active_bytes,
                requested_bytes,
                soft_limit_bytes: limit,
            }));
        }
    }
    budget_state
        .try_admit_with_allowance(requested_bytes, 0)
        .map_err(|(active_bytes, requested_bytes, soft_limit_bytes)| {
            anyhow::Error::new(SchedulerError::MemoryBudgetExceeded {
                active_bytes,
                requested_bytes,
                soft_limit_bytes,
            })
        })?;
    Ok(DFlash2MemoryCharge {
        budget_state: budget_state.clone(),
        bytes: requested_bytes,
        tokens: cap_tokens,
    })
}

/// Rows for one ragged linear window. `candidates` are `(active index,
/// draft_len, supported batch-width mask)` of rows at a window boundary that
/// may batch; members of the current group come first so an unchanged
/// membership keeps its batched cache. Returns the chosen active indices in
/// increasing order, or nothing when fewer than two rows can batch.
fn select_ragged_linear_rows(
    candidates: &[(usize, usize, u64)],
    current_group: &[usize],
    max_width: usize,
) -> Vec<usize> {
    let mut ordered = candidates
        .iter()
        .filter(|candidate| current_group.contains(&candidate.0))
        .chain(
            candidates
                .iter()
                .filter(|candidate| !current_group.contains(&candidate.0)),
        )
        .copied()
        .collect::<Vec<_>>();
    let Some(&(_, draft_len, _)) = ordered.first() else {
        return Vec::new();
    };
    ordered.retain(|candidate| candidate.1 == draft_len);
    let mut width = max_width.min(ordered.len());
    while width >= 2 {
        let supported = width < u64::BITS as usize
            && ordered[..width]
                .iter()
                .all(|candidate| candidate.2 & (1_u64 << width) != 0);
        if supported {
            break;
        }
        width -= 1;
    }
    if width < 2 {
        return Vec::new();
    }
    let mut chosen = ordered[..width]
        .iter()
        .map(|candidate| candidate.0)
        .collect::<Vec<_>>();
    chosen.sort_unstable();
    chosen
}

/// Active indices of the ragged group's rows that are still present (used
/// to fail them if the group cannot be scattered back).
fn ragged_member_positions<'m, M>(
    active: &[ActiveDFlash2Request<'m, M>],
    group: Option<&DFlash2RaggedGroup>,
) -> Vec<usize>
where
    M: DFlash2Target,
{
    group
        .map(|group| {
            group
                .request_ids
                .iter()
                .filter_map(|request_id| {
                    active
                        .iter()
                        .position(|request| request.request_id == *request_id)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn scatter_ragged_group<'m, M>(
    active: &mut [ActiveDFlash2Request<'m, M>],
    group: &mut Option<DFlash2RaggedGroup>,
    counters: &DFlash2RaggedLinearCounters,
) -> Result<()>
where
    M: DFlash2Target,
{
    let Some(group) = group.take() else {
        return Ok(());
    };
    counters.active_groups.store(0, Ordering::Relaxed);
    counters.reserved_bytes.store(0, Ordering::Relaxed);
    counters.groups_scattered.fetch_add(1, Ordering::Relaxed);
    let started = std::time::Instant::now();
    let positions = tensor_group_positions(active, &group.request_ids)
        .ok_or_else(|| anyhow::anyhow!("DFlash2 ragged group lost a row"))?;
    let mut streams = tensor_group_streams_mut(active, &positions)?;
    group.cache.scatter_to_rows(&mut streams)?;
    drop(group.memory_charge);
    counters.scatter_us.fetch_add(
        u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
    Ok(())
}

fn scatter_all_tensor_groups<'m, M>(
    active: &mut [ActiveDFlash2Request<'m, M>],
    tensor_groups: &mut Vec<DFlash2TensorGroup>,
) -> Result<()>
where
    M: DFlash2Target,
{
    while let Some(group) = tensor_groups.pop() {
        let positions = tensor_group_positions(active, &group.request_ids)
            .ok_or_else(|| anyhow::anyhow!("DFlash2 priority pause lost a tensor-group row"))?;
        let mut streams = tensor_group_streams_mut(active, &positions)?;
        group.cache.scatter_to_rows(&mut streams)?;
    }
    Ok(())
}

#[derive(Debug)]
struct DFlash2MemoryCharge {
    budget_state: BudgetState,
    bytes: usize,
    /// Target-cache tokens per row these bytes pay for.
    tokens: usize,
}

impl DFlash2MemoryCharge {
    fn bytes(&self) -> usize {
        self.bytes
    }

    fn tokens(&self) -> usize {
        self.tokens
    }

    /// Charge `bytes` more for a row grown to `tokens`; false, with nothing
    /// charged, when the budget refuses.
    fn try_extend(&mut self, tokens: usize, bytes: usize) -> bool {
        if self.budget_state.try_admit(bytes).is_err() {
            return false;
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.tokens = tokens;
        true
    }

    /// Undo a [`Self::try_extend`] the process-memory governor refused.
    fn undo_extend(&mut self, tokens: usize, bytes: usize) {
        self.budget_state.release(bytes);
        self.bytes = self.bytes.saturating_sub(bytes);
        self.tokens = tokens;
    }
}

impl Drop for DFlash2MemoryCharge {
    fn drop(&mut self) {
        self.budget_state.release(self.bytes);
    }
}

fn reserve_dflash2_request_memory(
    budget_state: &BudgetState,
    cache_cost: DFlash2TargetCacheCost,
    token_cap: usize,
    background_priority_allowance: usize,
    memory_budget_exceeded_count: &AtomicU64,
) -> Result<DFlash2MemoryCharge> {
    let requested_bytes = cache_cost.request_bytes(token_cap);
    if let Err((active_bytes, requested_bytes, soft_limit_bytes)) =
        budget_state.try_admit_with_allowance(requested_bytes, background_priority_allowance)
    {
        memory_budget_exceeded_count.fetch_add(1, Ordering::Relaxed);
        return Err(anyhow::Error::new(SchedulerError::MemoryBudgetExceeded {
            active_bytes,
            requested_bytes,
            soft_limit_bytes,
        }));
    }
    Ok(DFlash2MemoryCharge {
        budget_state: budget_state.clone(),
        bytes: requested_bytes,
        tokens: token_cap,
    })
}

fn discard_abandoned_queued_request(
    reply_tx: &oneshot::Sender<Result<AdmitReply>>,
    in_flight: &AtomicUsize,
) -> bool {
    if !reply_tx.is_closed() {
        return false;
    }
    in_flight.fetch_sub(1, Ordering::Release);
    true
}

#[derive(Clone)]
struct DFlash2ActorCounters {
    windows: Arc<AtomicU64>,
    drafted_tokens: Arc<AtomicU64>,
    accepted_draft_tokens: Arc<AtomicU64>,
    rollback_count: Arc<AtomicU64>,
    ordinary_windows: Arc<AtomicU64>,
    tree_windows: Arc<AtomicU64>,
    tree_drafted_nodes: Arc<AtomicU64>,
    tree_fallback_linear_windows: Arc<AtomicU64>,
    draft_budget_changes: Arc<AtomicU64>,
    current_draft_budget: Arc<AtomicUsize>,
    latest_adaptive_acceptance_ewma_bits: Arc<AtomicU64>,
    sampled_requests: Arc<AtomicU64>,
    exact_sampling_windows: Arc<AtomicU64>,
    exact_acceptance_draws: Arc<AtomicU64>,
    exact_residual_corrections: Arc<AtomicU64>,
    exact_bonus_samples: Arc<AtomicU64>,
    sampling_us: Arc<AtomicU64>,
    draft_build_us: Arc<AtomicU64>,
    draft_schedule_us: Arc<AtomicU64>,
    verify_build_us: Arc<AtomicU64>,
    projection_build_us: Arc<AtomicU64>,
    verify_schedule_us: Arc<AtomicU64>,
    host_sync_us: Arc<AtomicU64>,
    rollback_us: Arc<AtomicU64>,
    window_us: Arc<AtomicU64>,
    prefill_us: Arc<AtomicU64>,
    generation_us: Arc<AtomicU64>,
    latest_generation_tps_bits: Arc<AtomicU64>,
    latest_acceptance_rate_bits: Arc<AtomicU64>,
    peak_memory_bytes: Arc<AtomicUsize>,
}

impl DFlash2ActorCounters {
    fn record(&self, metrics: &crate::core::dflash2::DFlash2Metrics) {
        self.windows
            .fetch_add(metrics.windows as u64, Ordering::Relaxed);
        self.drafted_tokens
            .fetch_add(metrics.drafted_tokens as u64, Ordering::Relaxed);
        self.accepted_draft_tokens
            .fetch_add(metrics.accepted_draft_tokens as u64, Ordering::Relaxed);
        self.rollback_count
            .fetch_add(metrics.rollback_count as u64, Ordering::Relaxed);
        self.ordinary_windows
            .fetch_add(metrics.ordinary_windows as u64, Ordering::Relaxed);
        self.tree_windows
            .fetch_add(metrics.tree_windows as u64, Ordering::Relaxed);
        self.tree_drafted_nodes
            .fetch_add(metrics.tree_drafted_nodes as u64, Ordering::Relaxed);
        self.tree_fallback_linear_windows.fetch_add(
            metrics.tree_fallback_linear_windows as u64,
            Ordering::Relaxed,
        );
        self.draft_budget_changes
            .fetch_add(metrics.draft_budget_changes as u64, Ordering::Relaxed);
        self.current_draft_budget
            .store(metrics.current_draft_budget, Ordering::Relaxed);
        self.latest_adaptive_acceptance_ewma_bits.store(
            metrics.adaptive_acceptance_ewma.unwrap_or(0.0).to_bits(),
            Ordering::Relaxed,
        );
        if metrics.sampled {
            self.sampled_requests.fetch_add(1, Ordering::Relaxed);
        }
        self.exact_sampling_windows
            .fetch_add(metrics.exact_sampling_windows as u64, Ordering::Relaxed);
        self.exact_acceptance_draws
            .fetch_add(metrics.exact_acceptance_draws as u64, Ordering::Relaxed);
        self.exact_residual_corrections
            .fetch_add(metrics.exact_residual_corrections as u64, Ordering::Relaxed);
        self.exact_bonus_samples
            .fetch_add(metrics.exact_bonus_samples as u64, Ordering::Relaxed);
        self.sampling_us
            .fetch_add(metrics.sampling_us, Ordering::Relaxed);
        for (counter, value) in [
            (&self.draft_build_us, metrics.draft_build_us),
            (&self.draft_schedule_us, metrics.draft_schedule_us),
            (&self.verify_build_us, metrics.verify_build_us),
            (&self.projection_build_us, metrics.projection_build_us),
            (&self.verify_schedule_us, metrics.verify_schedule_us),
            (&self.host_sync_us, metrics.host_sync_us),
            (&self.rollback_us, metrics.rollback_us),
            (&self.window_us, metrics.window_us),
            (&self.prefill_us, metrics.prefill_us),
            (&self.generation_us, metrics.generation_us),
        ] {
            counter.fetch_add(value, Ordering::Relaxed);
        }
        self.latest_generation_tps_bits
            .store(metrics.generation_tps.to_bits(), Ordering::Relaxed);
        self.latest_acceptance_rate_bits
            .store(metrics.acceptance_rate.to_bits(), Ordering::Relaxed);
        self.peak_memory_bytes
            .fetch_max(metrics.peak_memory_bytes, Ordering::Relaxed);
    }
}

pub(super) enum DFlash2Command {
    Admit {
        request: GenerateRequest,
        reply_tx: oneshot::Sender<Result<AdmitReply>>,
    },
}

impl DFlash2Command {
    fn reply_is_closed(&self) -> bool {
        match self {
            Self::Admit { reply_tx, .. } => reply_tx.is_closed(),
        }
    }

    fn priority(&self) -> RequestPriority {
        match self {
            Self::Admit { request, .. } => request.priority,
        }
    }
}

/// Decode time the generating requests get for each unit of time a prefill
/// beside them takes: a third of the GPU while both run.
const PREFILL_DECODE_SHARE: f64 = 0.5;
/// Longest run of decode steps between two prefill chunks.
const PREFILL_DECODE_MOST: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether a prompt prefills beside the requests already generating, which
/// decode between its chunks, instead of stalling them until it ends.
/// `IRONMLX_DFLASH2_PREFILL_BESIDE_DECODE=0` restores the stall.
fn prefill_beside_decode() -> bool {
    static BESIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BESIDE.get_or_init(|| {
        std::env::var("IRONMLX_DFLASH2_PREFILL_BESIDE_DECODE").as_deref() != Ok("0")
    })
}

/// Prompts of at least this many tokens wait for the decoding streams
/// (bounded by [`LONG_ADMISSION_MAX_DEFER`]) before their prefill.
const LONG_ADMISSION_PROMPT_TOKENS: usize = 8192;
/// Longest wait of a long prompt for the decoding streams.
const LONG_ADMISSION_MAX_DEFER: std::time::Duration = std::time::Duration::from_secs(3);
/// Most output a decoding stream may have left for a long prompt to wait for
/// it: about what [`LONG_ADMISSION_MAX_DEFER`] decodes.
const LONG_ADMISSION_WAIT_TOKENS: usize = 768;

/// M5 profile setting `DFLASH2_LONG_PREFILL_SINGLE`: long prompts of equal
/// length are prefilled one at a time instead of as one B=N graph, so each
/// request publishes its first token and decodes right after its own prefill.
fn long_prefill_single() -> bool {
    static SINGLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SINGLE.get_or_init(|| {
        ironmlx_core::m5_profile::flag(
            ironmlx_core::m5_profile::settings::DFLASH2_LONG_PREFILL_SINGLE,
        )
    })
}

/// Governor samples after a synchronous reclaim, until the pressure level
/// is back to normal or the released memory has left the footprint.
fn settle_after_reclaim(
    governor: &crate::core::process_memory::ProcessMemoryGovernor,
) -> crate::core::process_memory::MemoryGovernorSnapshot {
    governor.refresh_after_release(&mut |snapshot| {
        snapshot.pressure_level == crate::core::process_memory::PressureLevel::Normal
    })
}

/// Return MLX's idle buffers to the system and reserve `bytes`, waiting for
/// the release to show in the footprint while the reservation lacks headroom.
/// Target-cache tokens charged when a DFlash2 request is admitted: its
/// prompt and the growth lookahead (two verify windows), rounded up to a
/// growth step, never above the request's whole capacity.
fn dflash2_initial_charge_tokens(
    prompt_tokens: usize,
    max_new_tokens: usize,
    block_size: usize,
    tree_max_nodes: usize,
) -> usize {
    let scratch = crate::core::dflash2::dflash2_verify_scratch_tokens(block_size, tree_max_nodes);
    crate::core::kv_growth::initial_charge_tokens(
        prompt_tokens,
        crate::core::dflash2::dflash2_target_cache_tokens(
            prompt_tokens,
            max_new_tokens,
            block_size,
            tree_max_nodes,
        ),
        crate::core::kv_growth::kv_growth_lookahead(scratch),
    )
}

/// Extend a DFlash2 row's K/V charge one growth step ahead of its context
/// before its next window. The returned reservation covers the grow's
/// transient copy until the window is done. A refused extension makes the
/// prefix cache yield and retries once; if it is still refused, the row's
/// output budget shrinks to what its charge holds and it ends with
/// `length`.
fn extend_dflash2_kv_charge<M>(
    request: &mut ActiveDFlash2Request<'_, M>,
    cache_cost: DFlash2TargetCacheCost,
    governor: &crate::core::process_memory::SharedProcessMemoryGovernor,
    prefix_cache: Option<&mut DFlash2PrefixCache>,
) -> Option<crate::core::process_memory::MemoryReservation>
where
    M: DFlash2Target,
{
    let stream = &request.stream;
    let scratch = stream.verify_scratch_tokens();
    let context = stream.kv_context_tokens();
    let charged = request.memory_charge.tokens();
    let extended = crate::core::kv_growth::extended_charge_tokens(
        context,
        charged,
        stream.target_cache_tokens(),
        crate::core::kv_growth::kv_growth_lookahead(scratch),
    )?;
    let delta = cache_cost
        .request_bytes(extended)
        .saturating_sub(cache_cost.request_bytes(charged));
    // Growing the dense target cache copies what it holds once.
    let governor_bytes = delta.saturating_add(cache_cost.bytes_per_token.saturating_mul(context));
    let mut reservation = None;
    if request.memory_charge.try_extend(extended, delta) {
        // Decode does not sample process memory: reserving on stale
        // telemetry would fail closed, so sample first.
        governor.sample_process();
        let mut attempt = governor.try_reserve(governor_bytes, "dflash2_kv_growth");
        if let (
            Err(crate::core::process_memory::MemoryReservationError::InsufficientHeadroom {
                projected_bytes,
                target_bytes,
                ..
            }),
            Some(cache),
        ) = (&attempt, prefix_cache)
        {
            let needed_bytes = projected_bytes.saturating_sub(*target_bytes);
            let cache_bytes = cache.snapshot().bytes;
            let reclaimed_bytes = cache.shrink_to(cache_bytes.saturating_sub(needed_bytes));
            if reclaimed_bytes > 0 {
                tracing::info!(
                    needed_bytes,
                    reclaimed_bytes,
                    retained_bytes = cache.snapshot().bytes,
                    "DFlash2 prefix cache shrank for kv growth"
                );
            }
            attempt = reserve_after_release(governor, governor_bytes);
        }
        match attempt {
            Ok(granted) => reservation = Some(granted),
            Err(error) => {
                tracing::warn!(%error, "process memory governor refused DFlash2 kv growth");
                request.memory_charge.undo_extend(charged, delta);
            }
        }
    }
    if request.memory_charge.tokens() < extended {
        let stream = &mut request.stream;
        let clamped = crate::core::kv_growth::clamped_max_new_tokens(
            stream.prompt_tokens(),
            context.saturating_sub(stream.prompt_tokens()),
            request.memory_charge.tokens(),
            scratch,
            stream.max_new_tokens(),
        );
        if clamped < stream.max_new_tokens() {
            tracing::warn!(
                request_id = request.request_id.0,
                context_tokens = context,
                charged_tokens = request.memory_charge.tokens(),
                requested_max_new_tokens = stream.max_new_tokens(),
                max_new_tokens = clamped,
                "DFlash2 kv growth denied; output budget shrinks to the current charge"
            );
            stream.shrink_max_new_tokens(clamped);
            crate::core::kv_growth::record_kv_growth_denied();
        }
    }
    reservation
}

fn reserve_after_release(
    governor: &Arc<crate::core::process_memory::ProcessMemoryGovernor>,
    bytes: usize,
) -> Result<
    crate::core::process_memory::MemoryReservation,
    crate::core::process_memory::MemoryReservationError,
> {
    mlx::transforms::clear_cache();
    let mut reservation = None;
    governor.refresh_after_release(&mut |_| {
        let attempt = governor.try_reserve(bytes, "dflash2_admission");
        let settled = !matches!(
            attempt,
            Err(crate::core::process_memory::MemoryReservationError::InsufficientHeadroom { .. })
        );
        reservation = Some(attempt);
        settled
    });
    reservation.unwrap_or_else(|| governor.try_reserve(bytes, "dflash2_admission"))
}

/// M5 profile setting `DFLASH2_LONG_ADMISSION_LAST_DEFER_MS`.
fn long_admission_last_defer() -> Option<std::time::Duration> {
    static BOUND: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *BOUND.get_or_init(|| {
        ironmlx_core::m5_profile::setting(
            ironmlx_core::m5_profile::settings::DFLASH2_LONG_ADMISSION_LAST_DEFER_MS,
        )
        .and_then(|v| v.parse::<u64>().ok())
        .map(std::time::Duration::from_millis)
    })
}

/// M5 profile setting `DFLASH2_LONG_ADMISSION_DEFER_US_PER_TOKEN`.
fn long_admission_defer_per_token() -> Option<std::time::Duration> {
    static PER_TOKEN: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *PER_TOKEN.get_or_init(|| {
        ironmlx_core::m5_profile::setting(
            ironmlx_core::m5_profile::settings::DFLASH2_LONG_ADMISSION_DEFER_US_PER_TOKEN,
        )
        .and_then(|v| v.parse::<u64>().ok())
        .map(std::time::Duration::from_micros)
    })
}

/// Bounds of a long prompt's wait for the decoding streams.
#[derive(Clone, Copy, Default)]
struct LongAdmissionDefer {
    /// When no other request waits behind it.
    last: Option<std::time::Duration>,
    /// Per prompt token past [`LONG_ADMISSION_PROMPT_TOKENS`], when longer
    /// than [`LONG_ADMISSION_MAX_DEFER`].
    per_token: Option<std::time::Duration>,
}

/// Whether the front pending request is a long prompt that waits for the
/// streams decoding now. `deferred_since` tracks its wait; it resets when no
/// deferral applies. The wait is bounded by [`LONG_ADMISSION_MAX_DEFER`] or
/// the prompt's per-token bound, whichever is longer, and by at least
/// `defer.last` when no other request waits behind it.
fn defer_long_admission<T>(
    pending: &VecDeque<DFlash2Command>,
    active: &[T],
    deferred_since: &mut Option<std::time::Instant>,
    defer: LongAdmissionDefer,
) -> bool {
    let long_front = pending.front().and_then(|command| match command {
        DFlash2Command::Admit { request, .. } => (request.prompt_ids.len()
            >= LONG_ADMISSION_PROMPT_TOKENS)
            .then_some(request.prompt_ids.len()),
    });
    let Some(prompt_tokens) = long_front.filter(|_| !active.is_empty()) else {
        *deferred_since = None;
        return false;
    };
    let since = *deferred_since.get_or_insert_with(std::time::Instant::now);
    let scaled = defer
        .per_token
        .map(|per_token| {
            let past = prompt_tokens - LONG_ADMISSION_PROMPT_TOKENS;
            per_token * u32::try_from(past).unwrap_or(u32::MAX)
        })
        .unwrap_or_default();
    let mut bound = LONG_ADMISSION_MAX_DEFER.max(scaled);
    if let Some(last) = defer.last.filter(|_| pending.len() == 1) {
        bound = bound.max(last);
    }
    if since.elapsed() >= bound {
        *deferred_since = None;
        return false;
    }
    true
}

fn order_admissions_shortest_first(pending: &mut VecDeque<DFlash2Command>, slots: usize) {
    let Some(priority) = pending.front().map(DFlash2Command::priority) else {
        return;
    };
    let window = pending
        .iter()
        .take(slots)
        .take_while(|command| command.priority() == priority)
        .count();
    if window < 2 {
        return;
    }
    let front = pending.make_contiguous();
    front[..window].sort_by_key(|command| match command {
        DFlash2Command::Admit { request, .. } => request.prompt_ids.len(),
    });
}

fn push_pending_by_priority(pending: &mut VecDeque<DFlash2Command>, command: DFlash2Command) {
    if command.priority().is_background() {
        pending.push_back(command);
    } else {
        let foreground_end = pending
            .iter()
            .position(|queued| queued.priority().is_background())
            .unwrap_or(pending.len());
        pending.insert(foreground_end, command);
    }
}

fn prune_abandoned_pending_requests(
    pending: &mut VecDeque<DFlash2Command>,
    in_flight: &AtomicUsize,
    b_queued: &AtomicU64,
) -> usize {
    let mut removed = 0_usize;
    pending.retain(|command| {
        if !command.reply_is_closed() {
            return true;
        }
        in_flight.fetch_sub(1, Ordering::Release);
        b_queued.fetch_sub(1, Ordering::Relaxed);
        removed += 1;
        false
    });
    removed
}

pub(crate) struct DFlash2ActorConfig {
    pub(crate) block_size: usize,
    pub(crate) p2_options: crate::core::dflash2::DFlash2P2Options,
    pub(crate) b_max: usize,
    pub(crate) admission_deadline: std::time::Duration,
    pub(crate) tensor_batch_max_width: usize,
    pub(crate) admission_queue_max: usize,
    pub(crate) effective_cap_max: usize,
    pub(crate) budget_state: BudgetState,
    pub(crate) cache_cost: DFlash2TargetCacheCost,
    pub(crate) prefix_cache_max_bytes: Option<usize>,
    /// Where the prefix cache is also kept on disk, and the prefill chunk
    /// size its stored state was computed with.
    pub(crate) prefix_cache_disk: Option<(crate::core::cache::DFlash2PrefixDiskConfig, usize)>,
    pub(crate) initial_draft_budget: usize,
    pub(crate) target_execution_fingerprint: String,
    pub(crate) verify_profile: String,
    /// Whether the target certifies any B>1 execution. When false, every
    /// request keeps B1 prefill, proposal and verify graphs.
    pub(crate) batched_execution: bool,
    /// Whether equal-length batched prefill and equal-position tensor groups
    /// are certified (false for targets certified only for ragged rows).
    pub(crate) tensor_batching: bool,
}

#[derive(Clone)]
pub struct DFlash2ActorHandle {
    cmd_tx: mpsc::UnboundedSender<DFlash2Command>,
    in_flight: Arc<AtomicUsize>,
    capacity: usize,
    b_max: usize,
    pub(crate) runtime_usage: Arc<crate::core::runtime_usage::ModelRuntimeUsageCounters>,
    pub(crate) b_active: Arc<AtomicU64>,
    pub(crate) b_queued: Arc<AtomicU64>,
    pub(crate) background_paused: Arc<AtomicU64>,
    pub(crate) background_preemptions: Arc<AtomicU64>,
    pub(crate) background_resumes: Arc<AtomicU64>,
    pub(crate) admit_count: Arc<AtomicU64>,
    pub(crate) batch_count: Arc<AtomicU64>,
    pub(crate) admission_queue_full_count: Arc<AtomicU64>,
    pub(crate) memory_budget_exceeded_count: Arc<AtomicU64>,
    pub(crate) kv_cache_active_bytes: Arc<AtomicUsize>,
    pub(crate) kv_cache_soft_limit_bytes: usize,
    pub(crate) kv_cache_logical_cap_tokens: usize,
    pub(crate) kv_cache_resident_cap_tokens: usize,
    pub(crate) kv_cache_budget_policy: &'static str,
    pub(crate) windows: Arc<AtomicU64>,
    pub(crate) drafted_tokens: Arc<AtomicU64>,
    pub(crate) accepted_draft_tokens: Arc<AtomicU64>,
    pub(crate) rollback_count: Arc<AtomicU64>,
    pub(crate) ordinary_windows: Arc<AtomicU64>,
    pub(crate) tree_windows: Arc<AtomicU64>,
    pub(crate) tree_drafted_nodes: Arc<AtomicU64>,
    pub(crate) tree_fallback_linear_windows: Arc<AtomicU64>,
    pub(crate) draft_budget_changes: Arc<AtomicU64>,
    pub(crate) current_draft_budget: Arc<AtomicUsize>,
    pub(crate) latest_adaptive_acceptance_ewma_bits: Arc<AtomicU64>,
    pub(crate) tensor_batch_windows: Arc<AtomicU64>,
    pub(crate) tensor_batch_divergent_splits: Arc<AtomicU64>,
    pub(crate) tensor_batch_groups_created: Arc<AtomicU64>,
    pub(crate) tensor_batch_width_limit: usize,
    pub(crate) tensor_batch_max_width: Arc<AtomicUsize>,
    pub(crate) sampled_requests: Arc<AtomicU64>,
    pub(crate) exact_sampling_windows: Arc<AtomicU64>,
    pub(crate) exact_acceptance_draws: Arc<AtomicU64>,
    pub(crate) exact_residual_corrections: Arc<AtomicU64>,
    pub(crate) exact_bonus_samples: Arc<AtomicU64>,
    pub(crate) sampling_us: Arc<AtomicU64>,
    pub(crate) draft_build_us: Arc<AtomicU64>,
    pub(crate) draft_schedule_us: Arc<AtomicU64>,
    pub(crate) verify_build_us: Arc<AtomicU64>,
    pub(crate) projection_build_us: Arc<AtomicU64>,
    pub(crate) verify_schedule_us: Arc<AtomicU64>,
    pub(crate) host_sync_us: Arc<AtomicU64>,
    pub(crate) rollback_us: Arc<AtomicU64>,
    pub(crate) window_us: Arc<AtomicU64>,
    pub(crate) prefill_us: Arc<AtomicU64>,
    pub(crate) generation_us: Arc<AtomicU64>,
    pub(crate) verify_profile: String,
    pub(crate) prefix_fingerprint: String,
    pub(crate) latest_generation_tps_bits: Arc<AtomicU64>,
    pub(crate) latest_acceptance_rate_bits: Arc<AtomicU64>,
    pub(crate) peak_memory_bytes: Arc<AtomicUsize>,
    pub(crate) prefix_cache_enabled: bool,
    pub(crate) prefix_cache_max_bytes: Option<usize>,
    pub(crate) prefix_cache_entries: Arc<AtomicUsize>,
    pub(crate) prefix_cache_bytes: Arc<AtomicUsize>,
    pub(crate) prefix_cache_hits: Arc<AtomicU64>,
    pub(crate) prefix_cache_misses: Arc<AtomicU64>,
    pub(crate) prefix_cache_saves: Arc<AtomicU64>,
    pub(crate) prefix_cache_evictions: Arc<AtomicU64>,
    pub(crate) prefix_cache_hit_tokens: Arc<AtomicU64>,
    pub(crate) prefix_cache_disk: crate::core::runtime_health::DFlash2PrefixDiskCounters,
    pub(crate) ragged_linear: DFlash2RaggedLinearCounters,
}

#[derive(Clone)]
struct DFlash2PrefixCacheCounters {
    entries: Arc<AtomicUsize>,
    bytes: Arc<AtomicUsize>,
    hits: Arc<AtomicU64>,
    misses: Arc<AtomicU64>,
    saves: Arc<AtomicU64>,
    evictions: Arc<AtomicU64>,
    hit_tokens: Arc<AtomicU64>,
}

impl DFlash2PrefixCacheCounters {
    fn publish(&self, cache: Option<&DFlash2PrefixCache>) {
        let snapshot = cache.map(DFlash2PrefixCache::snapshot).unwrap_or_default();
        self.entries.store(snapshot.entries, Ordering::Relaxed);
        self.bytes.store(snapshot.bytes, Ordering::Relaxed);
        self.hits.store(snapshot.hits, Ordering::Relaxed);
        self.misses.store(snapshot.misses, Ordering::Relaxed);
        self.saves.store(snapshot.saves, Ordering::Relaxed);
        self.evictions.store(snapshot.evictions, Ordering::Relaxed);
    }
}

/// What stored target state depends on besides the model and the target's
/// own execution fingerprint: the build (version and executable), the
/// resolved profile settings with the Neural Engine mode, and every
/// experimental switch in the environment. State stored under another value
/// is never read; a rebuilt or updated backend therefore starts a new store.
fn store_execution_profile() -> String {
    let executable = std::env::current_exe()
        .and_then(std::fs::metadata)
        .map(|meta| {
            let modified = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_secs());
            (meta.len(), modified)
        })
        .unwrap_or_default();
    let mut switches: Vec<(String, String)> = std::env::vars_os()
        .map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                value.to_string_lossy().into_owned(),
            )
        })
        .filter(|(name, _)| name.starts_with("IRONMLX_EXPERIMENTAL_"))
        .collect();
    switches.sort();
    let profile = serde_json::to_string(&crate::core::runtime_health::M5ProfileHealth::current())
        .unwrap_or_default();
    format!(
        "ironmlx={};executable={executable:?};profile={profile};switches={switches:?}",
        env!("CARGO_PKG_VERSION")
    )
}

/// Open the prefix cache's disk store. A store that cannot be opened leaves
/// the cache in memory only; it never keeps the engine from starting.
fn open_prefix_disk_writer(
    config: &crate::core::cache::DFlash2PrefixDiskConfig,
    target_execution_fingerprint: &str,
    prefill_chunk_size: usize,
    draft: &DFlash2DraftModel,
) -> Option<crate::core::dflash2_prefix_writer::DFlash2PrefixWriter> {
    use crate::core::dflash2_prefix_store::{DFlash2DiskStore, DFlash2StoreIdentity};
    let draft_config = draft.config();
    let open = || -> Result<_> {
        let identity = DFlash2StoreIdentity::for_model_dir(
            &config.model_dir,
            target_execution_fingerprint,
            &store_execution_profile(),
            prefill_chunk_size,
            &draft_config.dflash_config.target_layer_ids,
            usize::try_from(draft_config.sliding_window - 1)?,
        )?;
        let limit = config
            .disk_quota
            .as_ref()
            .map(|q| q.limit() as u64)
            .or(config.max_bytes);
        let mut store = DFlash2DiskStore::open(&config.dir, &identity, limit)?;
        store.disk_quota = config.disk_quota.clone();
        let snapshot = store.snapshot();
        tracing::info!(
            dir = %config.dir.display(),
            identity = %identity.key(),
            max_bytes = ?limit,
            entries = snapshot.entries,
            bytes = snapshot.bytes,
            discarded = snapshot.invalid,
            "DFlash2 prefix cache disk store opened"
        );
        crate::core::dflash2_prefix_writer::DFlash2PrefixWriter::spawn(store)
    };
    match open() {
        Ok(writer) => Some(writer),
        Err(error) => {
            tracing::warn!(
                dir = %config.dir.display(),
                error = %error,
                "DFlash2 prefix cache disk store not opened; the cache stays in memory only"
            );
            None
        }
    }
}

pub(super) enum DFlash2EnqueueError {
    QueueFull(anyhow::Error),
    Unavailable,
}

impl DFlash2ActorHandle {
    pub(super) fn enqueue(
        &self,
        request: GenerateRequest,
        reply_tx: oneshot::Sender<Result<AdmitReply>>,
    ) -> std::result::Result<(), DFlash2EnqueueError> {
        let mut observed = self.in_flight.load(Ordering::Acquire);
        loop {
            if observed >= self.capacity {
                self.admission_queue_full_count
                    .fetch_add(1, Ordering::Relaxed);
                return Err(DFlash2EnqueueError::QueueFull(anyhow::Error::new(
                    SchedulerError::QueueFull {
                        capacity: self.capacity.saturating_sub(self.b_max),
                    },
                )));
            }
            match self.in_flight.compare_exchange_weak(
                observed,
                observed + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(current) => observed = current,
            }
        }

        self.b_queued.fetch_add(1, Ordering::Relaxed);
        if self
            .cmd_tx
            .send(DFlash2Command::Admit { request, reply_tx })
            .is_err()
        {
            self.b_queued.fetch_sub(1, Ordering::Relaxed);
            self.in_flight.fetch_sub(1, Ordering::Release);
            return Err(DFlash2EnqueueError::Unavailable);
        }
        Ok(())
    }
}

/// A request that ends during its prefill never reaches the completion log.
/// A client that went away is the usual cause, so that case is not an error.
fn log_prefill_ended_without_stream(
    error: &anyhow::Error,
    request_ids: &[RequestId],
    replies: &[oneshot::Sender<Result<AdmitReply>>],
    prompt_tokens: usize,
    elapsed: std::time::Duration,
) {
    let request_ids: Vec<u64> = request_ids.iter().map(|id| id.0).collect();
    let elapsed_ms = elapsed.as_millis() as u64;
    if replies.iter().all(|reply| reply.is_closed()) {
        tracing::info!(
            target: "ironmlx::dflash2",
            ?request_ids,
            prompt_tokens,
            elapsed_ms,
            detail = %format!("{error:#}"),
            "DFlash2 request cancelled during prefill"
        );
    } else {
        tracing::error!(
            target: "ironmlx::dflash2",
            ?request_ids,
            prompt_tokens,
            elapsed_ms,
            error = %format!("{error:#}"),
            "DFlash2 request failed during prefill"
        );
    }
}

fn reply_stream_construction_error(
    error: &anyhow::Error,
    replies: Vec<oneshot::Sender<Result<AdmitReply>>>,
    in_flight: &AtomicUsize,
) {
    // Request validation already ran before entering construction. Failures
    // from cache allocation / prefill are execution failures, even though
    // the admission reply has not been delivered yet.
    let failure = GenerationError::from_error(error);
    for reply in replies {
        let _ = reply.send(Err(anyhow::Error::new(failure.clone())));
        in_flight.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) fn spawn_dflash2_actor<M>(
    model: Arc<Mutex<M>>,
    draft: DFlash2DraftModel,
    tokenizer: Arc<Tokenizer>,
    config: DFlash2ActorConfig,
    cold_materialization_tracker: Arc<crate::core::process_memory::ColdMaterializationTracker>,
) -> DFlash2ActorHandle
where
    M: Model + DenseVlMethods + DFlash2Target + Send + 'static,
{
    let DFlash2ActorConfig {
        block_size,
        p2_options,
        b_max,
        admission_deadline,
        tensor_batch_max_width,
        admission_queue_max,
        effective_cap_max,
        budget_state,
        cache_cost,
        prefix_cache_max_bytes,
        prefix_cache_disk,
        initial_draft_budget,
        target_execution_fingerprint,
        verify_profile,
        batched_execution,
        tensor_batching,
    } = config;
    assert!(b_max > 0, "DFlash2 actor requires b_max > 0");
    assert!(
        (1..=b_max).contains(&tensor_batch_max_width),
        "DFlash2 tensor batch width limit must be in 1..=b_max"
    );
    let capacity = admission_queue_max.saturating_add(b_max);
    let ragged_linear_max_width = b_max.min(RAGGED_LINEAR_MAX_WIDTH);
    let ragged_linear_enabled = batched_execution
        && ragged_linear_max_width >= 2
        && ironmlx_core::m5_profile::flag(RAGGED_LINEAR_ENV);
    if ragged_linear_enabled {
        tracing::info!(
            target: "ironmlx::dflash2",
            max_width = ragged_linear_max_width,
            "DFlash2 tree/linear switch enabled"
        );
    }
    let ragged_linear = DFlash2RaggedLinearCounters {
        enabled: ragged_linear_enabled,
        max_width_limit: if ragged_linear_enabled {
            ragged_linear_max_width
        } else {
            0
        },
        ..Default::default()
    };
    let worker_ragged_linear = ragged_linear.clone();
    // Requests whose target verifies their draft trees in one shared window.
    let shared_windows = b_max >= 2;
    // Batched one-token windows: from this many ragged rows on, rows decode
    // one token each per window (every row's B1 ordinary decode arithmetic);
    // every `ragged_probe_interval` such windows the next one drafts.
    let ragged_ordinary_min_width = ironmlx_core::m5_profile::setting(
        ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_ORDINARY_MIN_WIDTH,
    )
    .and_then(|raw| raw.parse::<usize>().ok())
    .filter(|&width| width >= 2)
    .unwrap_or(usize::MAX);
    let ragged_probe_interval = ironmlx_core::m5_profile::setting(
        ironmlx_core::m5_profile::settings::DFLASH2_RAGGED_PROBE_INTERVAL,
    )
    .and_then(|raw| raw.parse::<usize>().ok())
    .unwrap_or(0);
    let mut ragged_ordinary_streak = 0_usize;
    let ragged_budget_limit = std::env::var(RAGGED_BUDGET_LIMIT_ENV)
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    if let Some(limit) = ragged_budget_limit {
        tracing::warn!(
            target: "ironmlx::dflash2",
            limit,
            "diagnostic DFlash2 ragged group budget limit enabled"
        );
    }
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let b_active = Arc::new(AtomicU64::new(0));
    let b_queued = Arc::new(AtomicU64::new(0));
    let background_paused = Arc::new(AtomicU64::new(0));
    let background_preemptions = Arc::new(AtomicU64::new(0));
    let background_resumes = Arc::new(AtomicU64::new(0));
    let admit_count = Arc::new(AtomicU64::new(0));
    let batch_count = Arc::new(AtomicU64::new(0));
    let admission_queue_full_count = Arc::new(AtomicU64::new(0));
    let memory_budget_exceeded_count = Arc::new(AtomicU64::new(0));
    let kv_cache_active_bytes = budget_state.shared_active();
    let kv_cache_soft_limit_bytes = budget_state.soft_limit();
    let kv_cache_logical_cap_tokens = budget_state.logical_cap();
    let kv_cache_resident_cap_tokens = budget_state.resident_cap();
    let kv_cache_budget_policy = budget_state.policy().name();
    let windows = Arc::new(AtomicU64::new(0));
    let drafted_tokens = Arc::new(AtomicU64::new(0));
    let accepted_draft_tokens = Arc::new(AtomicU64::new(0));
    let rollback_count = Arc::new(AtomicU64::new(0));
    let ordinary_windows = Arc::new(AtomicU64::new(0));
    let tree_windows = Arc::new(AtomicU64::new(0));
    let tree_drafted_nodes = Arc::new(AtomicU64::new(0));
    let tree_fallback_linear_windows = Arc::new(AtomicU64::new(0));
    let draft_budget_changes = Arc::new(AtomicU64::new(0));
    let current_draft_budget = Arc::new(AtomicUsize::new(initial_draft_budget));
    let latest_adaptive_acceptance_ewma_bits = Arc::new(AtomicU64::new(0_f64.to_bits()));
    let tensor_batch_windows = Arc::new(AtomicU64::new(0));
    let tensor_batch_divergent_splits = Arc::new(AtomicU64::new(0));
    let tensor_batch_groups_created = Arc::new(AtomicU64::new(0));
    let tensor_batch_observed_max_width = Arc::new(AtomicUsize::new(0));
    let sampled_requests = Arc::new(AtomicU64::new(0));
    let exact_sampling_windows = Arc::new(AtomicU64::new(0));
    let exact_acceptance_draws = Arc::new(AtomicU64::new(0));
    let exact_residual_corrections = Arc::new(AtomicU64::new(0));
    let exact_bonus_samples = Arc::new(AtomicU64::new(0));
    let sampling_us = Arc::new(AtomicU64::new(0));
    let draft_build_us = Arc::new(AtomicU64::new(0));
    let draft_schedule_us = Arc::new(AtomicU64::new(0));
    let verify_build_us = Arc::new(AtomicU64::new(0));
    let projection_build_us = Arc::new(AtomicU64::new(0));
    let verify_schedule_us = Arc::new(AtomicU64::new(0));
    let host_sync_us = Arc::new(AtomicU64::new(0));
    let rollback_us = Arc::new(AtomicU64::new(0));
    let window_us = Arc::new(AtomicU64::new(0));
    let prefill_us = Arc::new(AtomicU64::new(0));
    let generation_us = Arc::new(AtomicU64::new(0));
    let latest_generation_tps_bits = Arc::new(AtomicU64::new(0_f64.to_bits()));
    let latest_acceptance_rate_bits = Arc::new(AtomicU64::new(0_f64.to_bits()));
    let peak_memory_bytes = Arc::new(AtomicUsize::new(0));
    let prefix_cache_entries = Arc::new(AtomicUsize::new(0));
    let prefix_cache_bytes = Arc::new(AtomicUsize::new(0));
    let prefix_cache_hits = Arc::new(AtomicU64::new(0));
    let prefix_cache_misses = Arc::new(AtomicU64::new(0));
    let prefix_cache_saves = Arc::new(AtomicU64::new(0));
    let prefix_cache_evictions = Arc::new(AtomicU64::new(0));
    let prefix_cache_hit_tokens = Arc::new(AtomicU64::new(0));
    let worker_prefix_cache_counters = DFlash2PrefixCacheCounters {
        entries: Arc::clone(&prefix_cache_entries),
        bytes: Arc::clone(&prefix_cache_bytes),
        hits: Arc::clone(&prefix_cache_hits),
        misses: Arc::clone(&prefix_cache_misses),
        saves: Arc::clone(&prefix_cache_saves),
        evictions: Arc::clone(&prefix_cache_evictions),
        hit_tokens: Arc::clone(&prefix_cache_hit_tokens),
    };
    let prefix_cache_disk_counters = crate::core::runtime_health::DFlash2PrefixDiskCounters {
        disk_quota: prefix_cache_disk
            .as_ref()
            .and_then(|(config, _)| config.disk_quota.clone()),
        max_bytes: prefix_cache_disk
            .as_ref()
            .and_then(|(config, _)| config.max_bytes),
        ..Default::default()
    };
    let worker_prefix_cache_disk_counters = prefix_cache_disk_counters.clone();
    let runtime_usage = Arc::new(crate::core::runtime_usage::ModelRuntimeUsageCounters::default());
    let worker_runtime_usage = Arc::clone(&runtime_usage);
    let disk_target_execution_fingerprint = target_execution_fingerprint.clone();
    let prefix_fingerprint = format!(
        "dflash2-prefix-v2:ironmlx={};backend=mlx;kernel-contract=row-exact-v1;prefill=scheduler-b1-chunk-v2-cold-single;target={};draft-dtype={};draft-hidden={};draft-layer-count={};target-layers={:?};sliding-window={};block-size={};draft-artifact={}",
        env!("CARGO_PKG_VERSION"),
        target_execution_fingerprint,
        draft.config().dtype,
        draft.config().hidden_size,
        draft.config().num_hidden_layers,
        draft.config().dflash_config.target_layer_ids,
        draft.config().sliding_window,
        block_size,
        draft.artifact_identity(),
    );
    let health_prefix_fingerprint = prefix_fingerprint.clone();
    let prefix_cache_enabled = prefix_cache_max_bytes.is_some() || prefix_cache_disk.is_some();
    let worker_in_flight = Arc::clone(&in_flight);
    let worker_active = Arc::clone(&b_active);
    let worker_queued = Arc::clone(&b_queued);
    let worker_background_paused = Arc::clone(&background_paused);
    let worker_background_preemptions = Arc::clone(&background_preemptions);
    let worker_background_resumes = Arc::clone(&background_resumes);
    let worker_admit_count = Arc::clone(&admit_count);
    let worker_batch_count = Arc::clone(&batch_count);
    let worker_memory_budget_exceeded_count = Arc::clone(&memory_budget_exceeded_count);
    let worker_tensor_batch_windows = Arc::clone(&tensor_batch_windows);
    let worker_tensor_batch_divergent_splits = Arc::clone(&tensor_batch_divergent_splits);
    let worker_tensor_batch_groups_created = Arc::clone(&tensor_batch_groups_created);
    let worker_tensor_batch_max_width = Arc::clone(&tensor_batch_observed_max_width);
    let worker_counters = DFlash2ActorCounters {
        windows: Arc::clone(&windows),
        drafted_tokens: Arc::clone(&drafted_tokens),
        accepted_draft_tokens: Arc::clone(&accepted_draft_tokens),
        rollback_count: Arc::clone(&rollback_count),
        ordinary_windows: Arc::clone(&ordinary_windows),
        tree_windows: Arc::clone(&tree_windows),
        tree_drafted_nodes: Arc::clone(&tree_drafted_nodes),
        tree_fallback_linear_windows: Arc::clone(&tree_fallback_linear_windows),
        draft_budget_changes: Arc::clone(&draft_budget_changes),
        current_draft_budget: Arc::clone(&current_draft_budget),
        latest_adaptive_acceptance_ewma_bits: Arc::clone(&latest_adaptive_acceptance_ewma_bits),
        sampled_requests: Arc::clone(&sampled_requests),
        exact_sampling_windows: Arc::clone(&exact_sampling_windows),
        exact_acceptance_draws: Arc::clone(&exact_acceptance_draws),
        exact_residual_corrections: Arc::clone(&exact_residual_corrections),
        exact_bonus_samples: Arc::clone(&exact_bonus_samples),
        sampling_us: Arc::clone(&sampling_us),
        draft_build_us: Arc::clone(&draft_build_us),
        draft_schedule_us: Arc::clone(&draft_schedule_us),
        verify_build_us: Arc::clone(&verify_build_us),
        projection_build_us: Arc::clone(&projection_build_us),
        verify_schedule_us: Arc::clone(&verify_schedule_us),
        host_sync_us: Arc::clone(&host_sync_us),
        rollback_us: Arc::clone(&rollback_us),
        window_us: Arc::clone(&window_us),
        prefill_us: Arc::clone(&prefill_us),
        generation_us: Arc::clone(&generation_us),
        latest_generation_tps_bits: Arc::clone(&latest_generation_tps_bits),
        latest_acceptance_rate_bits: Arc::clone(&latest_acceptance_rate_bits),
        peak_memory_bytes: Arc::clone(&peak_memory_bytes),
    };

    tokio::task::spawn_blocking(move || {
        let model = model.blocking_lock();
        let group_cost_enabled =
            crate::core::dflash2_group_cost::enabled(model.dflash2_group_cost_policy())
                .unwrap_or(false);
        worker_ragged_linear
            .group_cost_enabled
            .store(u64::from(group_cost_enabled), Ordering::Relaxed);
        let mut group_cost = crate::core::dflash2_group_cost::GroupCostPolicy::default();
        let cost_epoch = std::time::Instant::now();
        let mut prefix_cache = prefix_cache_max_bytes
            .map(DFlash2PrefixCache::new)
            .transpose()
            .expect("validated DFlash2 prefix cache capacity")
            .map(|cache| {
                let turn_boundary = crate::core::chat_prefix::ChatTurnBoundary::probe(&tokenizer);
                let whole_prompt_boundary = turn_boundary.is_none()
                    && crate::core::chat_prefix::ChatTurnBoundary::whole_prompt_continues(
                        &tokenizer,
                    );
                tracing::info!(
                    generation_suffixes = ?turn_boundary.as_ref().map(|b| b.suffixes()),
                    whole_prompt_boundary,
                    "DFlash2 prefix cache chat turn boundary"
                );
                let disk = prefix_cache_disk.as_ref().and_then(|(config, chunk_size)| {
                    open_prefix_disk_writer(
                        config,
                        &disk_target_execution_fingerprint,
                        *chunk_size,
                        &draft,
                    )
                });
                if let Some(disk) = &disk {
                    let _ = worker_prefix_cache_disk_counters
                        .store
                        .set(disk.shared_store());
                }
                cache
                    .with_turn_boundary(turn_boundary)
                    .with_whole_prompt_boundary(whole_prompt_boundary)
                    .with_disk(disk)
            });
        let mut next_request_id = 1_u64;
        let mut active = Vec::<ActiveDFlash2Request<'_, M>>::with_capacity(b_max);
        let mut paused_background = VecDeque::<ActiveDFlash2Request<'_, M>>::with_capacity(b_max);
        let mut tensor_groups = Vec::<DFlash2TensorGroup>::with_capacity(b_max / 2);
        let mut shared_widths = super::dflash2_budget::SharedWidthPolicy::default();
        let mut ragged_group = None::<DFlash2RaggedGroup>;
        let mut token_id_diagnostic =
            crate::core::dflash2_token_diagnostic::DFlash2TokenIdDiagnostic::from_env();
        let mut step_diagnostic =
            crate::core::dflash2_step_diagnostic::DFlash2StepDiagnostic::from_env();
        let mut pending = VecDeque::<DFlash2Command>::new();
        let mut command_channel_open = true;
        // When the front long prompt's admission was first deferred.
        let mut long_deferred_since: Option<std::time::Instant> = None;

        // One decode step of every generating request: publish what each has
        // ready, run its next window, and complete the ones that ended. The
        // worker loop runs it, and so does a prefill between its chunks.
        let mut decode_step =
            |active: &mut Vec<ActiveDFlash2Request<'_, M>>,
             mut prefix_cache: Option<&mut DFlash2PrefixCache>,
             tensor_groups: &mut Vec<DFlash2TensorGroup>,
             ragged_group: &mut Option<DFlash2RaggedGroup>| {
                crate::core::playback_priority::before_decode_step(&|| {
                    active.iter().all(|request| request.event_tx.is_closed())
                });
                worker_batch_count.fetch_add(1, Ordering::Relaxed);
                let batch_width = active.len();
                DFlash2StepDiagnostic::begin(&mut step_diagnostic, batch_width);
                // With two or more active rows and the switch on, every row
                // publishes its whole committed window so rows reach window
                // boundaries together. A lone row keeps the original one token
                // per step.
                let publish_whole_windows =
                    (ragged_linear_enabled || shared_windows) && active.len() >= 2;
                let mut outcomes = (0..active.len())
                    .map(|_| DFlash2StepOutcome::default())
                    .collect::<Vec<_>>();

                for (index, request) in active.iter_mut().enumerate() {
                    if let Some(error) = request.admission_failure.take() {
                        outcomes[index].finished = true;
                        outcomes[index].failure = Some(error);
                        continue;
                    }
                    if request.event_tx.is_closed() {
                        outcomes[index].cancelled = true;
                        outcomes[index].finished = true;
                        continue;
                    }
                    // A first token published at admission leaves nothing
                    // pending; the row only needs its next window.
                    if request.stream.pending_token_count() == 0 && !request.stream.is_finished() {
                        continue;
                    }
                    loop {
                        match request.stream.next_token_id_deferred() {
                            Ok(Some(event)) => {
                                outcomes[index].finished = event.finish_reason.is_some();
                                outcomes[index].events.push(event);
                            }
                            Ok(None) => outcomes[index].finished = true,
                            Err(error) => {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(GenerationError::from_error(&error));
                            }
                        }
                        if !publish_whole_windows
                            || outcomes[index].finished
                            || request.stream.pending_token_count() == 0
                        {
                            break;
                        }
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "next_tokens");
                // Charge each row's K/V growth before its window runs; the
                // reservations cover the grows' transient copies for this step.
                let kv_growth_governor =
                    crate::core::process_memory::global_process_memory_governor();
                let _kv_growth_reservations = active
                    .iter_mut()
                    .zip(&outcomes)
                    .filter(|(_, outcome)| !outcome.finished && outcome.failure.is_none())
                    .filter_map(|(request, _)| {
                        extend_dflash2_kv_charge(
                            request,
                            cache_cost,
                            &kv_growth_governor,
                            prefix_cache.as_deref_mut(),
                        )
                    })
                    .collect::<Vec<_>>();
                // The stream already owns a materialized token before any draft
                // window is built. Publish it immediately so TTFT does not include
                // the following speculative draft/verify cycle.
                for (index, outcome) in outcomes.iter_mut().enumerate() {
                    if outcome.failure.is_some() {
                        continue;
                    }
                    for event in &outcome.events {
                        if active[index]
                            .event_tx
                            .send(StepEvent {
                                error: None,
                                id: active[index].request_id,
                                token: event.token,
                                finish_reason: event.finish_reason,
                            })
                            .is_err()
                        {
                            outcome.cancelled = true;
                            outcome.finished = true;
                            break;
                        }
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "publish");
                let mut keys = vec![None; active.len()];
                for (index, request) in active.iter().enumerate() {
                    if outcomes[index].finished || outcomes[index].failure.is_some() {
                        continue;
                    }
                    match request.stream.tensor_batch_key() {
                        Ok(key) => keys[index] = key,
                        Err(error) => {
                            outcomes[index].finished = true;
                            outcomes[index].failure = Some(GenerationError::from_error(&error));
                        }
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "keys");
                let mut claimed = vec![false; active.len()];
                let mut group_index = 0_usize;
                while group_index < tensor_groups.len() {
                    let group = tensor_groups.remove(group_index);
                    let Some(positions) = tensor_group_positions(active, &group.request_ids) else {
                        continue;
                    };
                    if positions.iter().any(|&index| outcomes[index].finished) {
                        let mut streams = match tensor_group_streams_mut(active, &positions) {
                            Ok(streams) => streams,
                            Err(error) => {
                                let error = GenerationError::from_error(&error);
                                for &index in &positions {
                                    outcomes[index].finished = true;
                                    outcomes[index].failure = Some(error.clone());
                                }
                                continue;
                            }
                        };
                        if let Err(error) = group.cache.scatter_to_rows(&mut streams) {
                            let error = GenerationError::from_error(&error);
                            for &index in &positions {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(error.clone());
                            }
                        }
                        continue;
                    }
                    let group_key = keys[positions[0]];
                    if group_key.is_some_and(|key| key.is_ordinary_decode()) {
                        let mut streams = match tensor_group_streams_mut(active, &positions) {
                            Ok(streams) => streams,
                            Err(error) => {
                                let error = GenerationError::from_error(&error);
                                for &index in &positions {
                                    outcomes[index].finished = true;
                                    outcomes[index].failure = Some(error.clone());
                                }
                                continue;
                            }
                        };
                        if let Err(error) = group.cache.scatter_to_rows(&mut streams) {
                            let error = GenerationError::from_error(&error);
                            for &index in &positions {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(error.clone());
                            }
                        }
                        continue;
                    }
                    if group_key.is_some_and(|key| key.supports_batch_width(positions.len()))
                        && positions.iter().all(|&index| keys[index] == group_key)
                    {
                        for &index in &positions {
                            claimed[index] = true;
                        }
                        let mut streams = match tensor_group_streams_mut(active, &positions) {
                            Ok(streams) => streams,
                            Err(error) => {
                                let error = GenerationError::from_error(&error);
                                for &index in &positions {
                                    outcomes[index].finished = true;
                                    outcomes[index].failure = Some(error.clone());
                                }
                                continue;
                            }
                        };
                        worker_tensor_batch_windows.fetch_add(1, Ordering::Relaxed);
                        worker_tensor_batch_max_width.fetch_max(positions.len(), Ordering::Relaxed);
                        match DFlash2TextGenerationStream::fill_deferred_window_bn(
                            &mut streams,
                            Some(group.cache),
                        ) {
                            Ok(Some(cache)) => {
                                tensor_groups.insert(
                                    group_index,
                                    DFlash2TensorGroup {
                                        request_ids: group.request_ids,
                                        cache,
                                    },
                                );
                                group_index += 1;
                            }
                            Ok(None) => {
                                worker_tensor_batch_divergent_splits
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                            Err(error) => {
                                let error = GenerationError::from_error(&error);
                                for &index in &positions {
                                    outcomes[index].finished = true;
                                    outcomes[index].failure = Some(error.clone());
                                }
                            }
                        }
                    } else if positions.iter().all(|&index| keys[index].is_some()) {
                        let mut streams = match tensor_group_streams_mut(active, &positions) {
                            Ok(streams) => streams,
                            Err(error) => {
                                let error = GenerationError::from_error(&error);
                                for &index in &positions {
                                    outcomes[index].finished = true;
                                    outcomes[index].failure = Some(error.clone());
                                }
                                continue;
                            }
                        };
                        if let Err(error) = group.cache.scatter_to_rows(&mut streams) {
                            let error = GenerationError::from_error(&error);
                            for &index in &positions {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(error.clone());
                            }
                        }
                    } else {
                        for &index in &positions {
                            claimed[index] = true;
                        }
                        tensor_groups.insert(group_index, group);
                        group_index += 1;
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "tensor_groups");
                if ragged_linear_enabled && (active.len() >= 2 || ragged_group.is_some()) {
                    let speculative_candidates = keys
                        .iter()
                        .enumerate()
                        .filter_map(|(index, key)| {
                            key.as_ref()?;
                            let stream = &active[index].stream;
                            (!claimed[index]
                                && !outcomes[index].finished
                                && stream.ragged_linear_eligible())
                            .then(|| {
                                (
                                    index,
                                    stream.ragged_draft_budget().unwrap_or(0),
                                    stream.ragged_supported_batch_widths(),
                                )
                            })
                        })
                        .collect::<Vec<_>>();
                    let ordinary_widths = (2..=ragged_linear_max_width)
                        .fold(0_u64, |mask, width| mask | (1_u64 << width));
                    let ordinary_candidates = keys
                        .iter()
                        .enumerate()
                        .filter_map(|(index, key)| {
                            key.as_ref()?;
                            (!claimed[index]
                                && !outcomes[index].finished
                                && active[index].stream.ragged_ordinary_eligible())
                            .then_some((index, 0, ordinary_widths))
                        })
                        .collect::<Vec<_>>();
                    let probe_due = ragged_probe_interval > 0
                        && ragged_ordinary_streak >= ragged_probe_interval
                        && speculative_candidates.len() == ordinary_candidates.len();
                    let mut ordinary_window =
                        ordinary_candidates.len() >= ragged_ordinary_min_width && !probe_due;
                    // Finish short tails as ordinary groups when drafting is no
                    // longer eligible; fixed/manual policies keep their old path.
                    if group_cost_enabled && speculative_candidates.len() < 2 {
                        ordinary_window = true;
                    }
                    let ordinary_fallback_candidates = if group_cost_enabled {
                        ordinary_candidates.clone()
                    } else {
                        Vec::new()
                    };
                    let candidates = if ordinary_window {
                        ordinary_candidates
                    } else {
                        speculative_candidates
                    };
                    if candidates.len() == 1 && active.len() > 1 {
                        worker_ragged_linear
                            .single_eligible_steps
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    let current_positions = ragged_group
                        .as_ref()
                        .and_then(|group| tensor_group_positions(active, &group.request_ids))
                        .unwrap_or_default();
                    let mut selected = select_ragged_linear_rows(
                        &candidates,
                        &current_positions,
                        ragged_linear_max_width,
                    );
                    let shape_fallback = if group_cost_enabled && !ordinary_window {
                        let full = select_ragged_linear_rows(
                            &ordinary_fallback_candidates,
                            &current_positions,
                            ragged_linear_max_width,
                        );
                        if full.len() > selected.len() && full.len() >= 2 {
                            selected = full;
                            ordinary_window = true;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let cost_choice =
                        if group_cost_enabled && !ordinary_window && selected.len() >= 2 {
                            let context = selected
                                .iter()
                                .map(|&i| active[i].stream.ragged_context_tokens())
                                .max()
                                .unwrap_or(0);
                            let draft = active[selected[0]]
                                .stream
                                .ragged_draft_budget()
                                .unwrap_or(0);
                            let regime = crate::core::dflash2_group_cost::Regime::new(
                                selected.len(),
                                context,
                                draft,
                            );
                            let now =
                                u64::try_from(cost_epoch.elapsed().as_micros()).unwrap_or(u64::MAX);
                            let remaining = selected
                                .iter()
                                .map(|&i| active[i].stream.ragged_remaining_tokens())
                                .min()
                                .unwrap_or(0);
                            let choice = group_cost.choose(regime, now, remaining);
                            ordinary_window = choice.ordinary;
                            Some((regime, choice))
                        } else {
                            None
                        };
                    let reuse = ragged_group.is_some() && selected == current_positions;
                    if !reuse {
                        let members = ragged_member_positions(active, ragged_group.as_ref());
                        if let Err(error) =
                            scatter_ragged_group(active, ragged_group, &worker_ragged_linear)
                        {
                            let error = GenerationError::from_error(&error);
                            for &index in &members {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(error.clone());
                            }
                        }
                    }
                    DFlash2StepDiagnostic::mark(&mut step_diagnostic, "ragged_select_scatter");
                    // A new group needs a KV budget charge (and process headroom)
                    // for its batched cache before it is built; otherwise the
                    // rows keep their original path this step.
                    let mut reservation = None;
                    if selected.len() >= 2
                        && selected.iter().all(|&index| !outcomes[index].finished)
                        && ragged_group.is_none()
                    {
                        // Charged like the rows' own caches: the tokens each row's
                        // charge already covers, not its whole output budget.
                        let cap_tokens = crate::core::dflash2::ragged_batch_cache_cap(
                            selected.iter().map(|&index| {
                                active[index]
                                    .memory_charge
                                    .tokens()
                                    .min(active[index].stream.ragged_cache_tokens())
                            }),
                        );
                        match reserve_ragged_group_memory(
                            &budget_state,
                            cache_cost,
                            cap_tokens,
                            selected.len(),
                            ragged_budget_limit,
                        ) {
                            Ok(charge) => {
                                match reserve_ragged_group_headroom(
                                &crate::core::process_memory::global_process_memory_governor(),
                                charge.bytes(),
                                crate::core::process_memory::ProcessMemoryGovernor::sample_process,
                            ) {
                                Ok(governor) => reservation = Some((charge, governor)),
                                Err(error) => {
                                    tracing::debug!(%error, "DFlash2 ragged group: governor fallback");
                                    worker_ragged_linear
                                        .governor_fallbacks
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            }
                            Err(error) => {
                                tracing::debug!(%error, "DFlash2 ragged group: budget fallback");
                                worker_ragged_linear
                                    .budget_fallbacks
                                    .fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    DFlash2StepDiagnostic::mark(&mut step_diagnostic, "ragged_reserve");
                    let runnable = ragged_group.is_some() || reservation.is_some();
                    if runnable
                        && selected.len() >= 2
                        && selected.iter().all(|&index| !outcomes[index].finished)
                    {
                        for &index in &selected {
                            claimed[index] = true;
                        }
                        let request_ids = selected
                            .iter()
                            .map(|&index| active[index].request_id)
                            .collect::<Vec<_>>();
                        let (cache, memory_charge, governor) = match ragged_group.take() {
                            Some(group) => (Some(group.cache), group.memory_charge, None),
                            None => {
                                let (charge, governor) =
                                    reservation.take().expect("new ragged group is reserved");
                                (None, charge, Some(governor))
                            }
                        };
                        let built = cache.is_none();
                        let result =
                            tensor_group_streams_mut(active, &selected).and_then(|mut streams| {
                                if ordinary_window {
                                    DFlash2TextGenerationStream::fill_ragged_ordinary_window_bn(
                                        &mut streams,
                                        cache,
                                    )
                                } else {
                                    DFlash2TextGenerationStream::fill_ragged_linear_window_bn(
                                        &mut streams,
                                        cache,
                                    )
                                }
                            });
                        match result {
                            Ok((cache, timing)) => {
                                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "ragged_window");
                                DFlash2StepDiagnostic::ragged(&mut step_diagnostic, built, &timing);
                                let width = selected.len();
                                let counters = &worker_ragged_linear;
                                if let Some((regime, choice)) = cost_choice {
                                    group_cost.observe(
                                        regime,
                                        choice,
                                        timing.window_us,
                                        timing.cache_build_us,
                                        timing.emitted.iter().sum(),
                                        u64::try_from(cost_epoch.elapsed().as_micros())
                                            .unwrap_or(u64::MAX),
                                    );
                                    counters.group_cost_windows.fetch_add(1, Ordering::Relaxed);
                                    counters
                                        .group_cost_ordinary_windows
                                        .fetch_add(u64::from(choice.ordinary), Ordering::Relaxed);
                                    counters
                                        .group_cost_probe_windows
                                        .fetch_add(u64::from(choice.probe), Ordering::Relaxed);
                                    counters
                                        .group_cost_resets
                                        .fetch_add(u64::from(choice.reset), Ordering::Relaxed);
                                    tracing::debug!(?regime, ?choice, window_us=timing.window_us,
                                    emitted=?timing.emitted, "DFlash2 measured group cost");
                                }
                                let counters = &worker_ragged_linear;
                                counters
                                    .group_cost_shape_fallback_windows
                                    .fetch_add(u64::from(shape_fallback), Ordering::Relaxed);
                                counters.windows.fetch_add(1, Ordering::Relaxed);
                                if ordinary_window {
                                    counters.ordinary_windows.fetch_add(1, Ordering::Relaxed);
                                    ragged_ordinary_streak += 1;
                                } else {
                                    ragged_ordinary_streak = 0;
                                }
                                counters.windows_by_width[width - 2]
                                    .fetch_add(1, Ordering::Relaxed);
                                counters
                                    .row_windows
                                    .fetch_add(width as u64, Ordering::Relaxed);
                                counters.emitted_tokens.fetch_add(
                                    timing.emitted.iter().sum::<usize>() as u64,
                                    Ordering::Relaxed,
                                );
                                counters.accepted_draft_tokens.fetch_add(
                                    timing.accepted.iter().sum::<usize>() as u64,
                                    Ordering::Relaxed,
                                );
                                counters
                                    .window_us
                                    .fetch_add(timing.window_us, Ordering::Relaxed);
                                counters.max_width.fetch_max(width, Ordering::Relaxed);
                                if built {
                                    counters.groups_built.fetch_add(1, Ordering::Relaxed);
                                    counters
                                        .cache_build_us
                                        .fetch_add(timing.cache_build_us, Ordering::Relaxed);
                                }
                                counters.active_groups.store(1, Ordering::Relaxed);
                                counters
                                    .reserved_bytes
                                    .store(memory_charge.bytes(), Ordering::Relaxed);
                                if let Some(governor) = governor {
                                    governor.commit();
                                }
                                *ragged_group = Some(DFlash2RaggedGroup {
                                    request_ids,
                                    cache,
                                    memory_charge,
                                });
                            }
                            Err(error) => {
                                drop(memory_charge);
                                worker_ragged_linear
                                    .active_groups
                                    .store(0, Ordering::Relaxed);
                                worker_ragged_linear
                                    .reserved_bytes
                                    .store(0, Ordering::Relaxed);
                                let error = GenerationError::from_error(&error);
                                for &index in &selected {
                                    outcomes[index].finished = true;
                                    outcomes[index].failure = Some(error.clone());
                                }
                            }
                        }
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "ragged");
                let shareable: Vec<usize> = (0..active.len())
                    .filter(|&index| {
                        !claimed[index]
                            && !outcomes[index].finished
                            && active[index].stream.shared_tree_rows() > 0
                    })
                    .collect();
                if shared_windows && shareable.len() >= 2 {
                    // Groups as even as the count allows: a request left alone
                    // would take a whole pass for its own rows.
                    let groups = shareable
                        .len()
                        .div_ceil(super::dflash2_budget::SharedWidthPolicy::MAX_REQUESTS);
                    let mut rest = &shareable[..];
                    for group in 0..groups {
                        let size = rest.len().div_ceil(groups - group);
                        let (indices, tail) = rest.split_at(size);
                        rest = tail;
                        let results =
                            tensor_group_streams_mut(active, indices).map(|mut streams| {
                                DFlash2TextGenerationStream::fill_shared_row_tree_windows(
                                    &mut streams,
                                    &mut shared_widths,
                                )
                            });
                        let results = results.unwrap_or_else(|error| {
                            let error = format!("{error:#}");
                            indices
                                .iter()
                                .map(|_| Err(anyhow::anyhow!("{error}")))
                                .collect()
                        });
                        DFlash2StepDiagnostic::note(
                            &mut step_diagnostic,
                            "shared_window_rows",
                            indices.len() as u64,
                        );
                        for (&index, result) in indices.iter().zip(results) {
                            claimed[index] = true;
                            if let Err(error) = result {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(GenerationError::from_error(&error));
                            }
                        }
                    }
                }
                let mut ready = BTreeMap::new();
                for (index, key) in keys.iter().enumerate() {
                    if !claimed[index] && !outcomes[index].finished {
                        if let Some(key) = key {
                            ready.entry(*key).or_insert_with(Vec::new).push(index);
                        }
                    }
                }
                for compatible_indices in ready.values() {
                    let mut offset = 0_usize;
                    while offset < compatible_indices.len() {
                        let first_index = compatible_indices[offset];
                        let key = keys[first_index].expect("ready DFlash2 row has a batch key");
                        let chunk_limit =
                            tensor_batch_max_width.min(compatible_indices.len() - offset);
                        let chunk_width = key.largest_supported_batch_width(chunk_limit);
                        let indices = &compatible_indices[offset..offset + chunk_width];
                        offset += chunk_width;
                        let ordinary_decode =
                            keys[indices[0]].is_some_and(|key| key.is_ordinary_decode());
                        DFlash2StepDiagnostic::note(
                            &mut step_diagnostic,
                            if ordinary_decode {
                                "ordinary_rows"
                            } else if indices.len() >= 2 {
                                "tensor_window_rows"
                            } else {
                                "tree_window_rows"
                            },
                            indices.len() as u64,
                        );
                        let result = if ordinary_decode {
                            indices.iter().copied().try_for_each(|index| {
                                active[index].stream.fill_deferred_window_b1()
                            })
                        } else if indices.len() >= 2 {
                            let request_ids = indices
                                .iter()
                                .map(|&index| active[index].request_id)
                                .collect::<Vec<_>>();
                            tensor_group_streams_mut(active, indices).and_then(|mut streams| {
                                worker_tensor_batch_windows.fetch_add(1, Ordering::Relaxed);
                                worker_tensor_batch_max_width
                                    .fetch_max(indices.len(), Ordering::Relaxed);
                                match DFlash2TextGenerationStream::fill_deferred_window_bn(
                                    &mut streams,
                                    None,
                                ) {
                                    Ok(Some(cache)) => {
                                        worker_tensor_batch_groups_created
                                            .fetch_add(1, Ordering::Relaxed);
                                        tensor_groups
                                            .push(DFlash2TensorGroup { request_ids, cache });
                                        Ok(())
                                    }
                                    Ok(None) => {
                                        worker_tensor_batch_divergent_splits
                                            .fetch_add(1, Ordering::Relaxed);
                                        Ok(())
                                    }
                                    Err(error) => Err(error),
                                }
                            })
                        } else {
                            active[indices[0]].stream.fill_deferred_window_b1()
                        };
                        if let Err(error) = result {
                            let error = GenerationError::from_error(&error);
                            for &index in indices {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(error.clone());
                            }
                        }
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "ready_windows");
                let mut group_index = 0_usize;
                while group_index < tensor_groups.len() {
                    let Some(positions) =
                        tensor_group_positions(active, &tensor_groups[group_index].request_ids)
                    else {
                        tensor_groups.remove(group_index);
                        continue;
                    };
                    if positions.iter().all(|&index| !outcomes[index].finished) {
                        group_index += 1;
                        continue;
                    }
                    let group = tensor_groups.remove(group_index);
                    let mut streams = match tensor_group_streams_mut(active, &positions) {
                        Ok(streams) => streams,
                        Err(error) => {
                            let error = GenerationError::from_error(&error);
                            for &index in &positions {
                                outcomes[index].finished = true;
                                outcomes[index].failure = Some(error.clone());
                            }
                            continue;
                        }
                    };
                    if let Err(error) = group.cache.scatter_to_rows(&mut streams) {
                        let error = GenerationError::from_error(&error);
                        for &index in &positions {
                            outcomes[index].finished = true;
                            outcomes[index].failure = Some(error.clone());
                        }
                    }
                }

                if ragged_group.as_ref().is_some_and(|group| {
                    tensor_group_positions(active, &group.request_ids).is_none_or(|positions| {
                        positions.iter().any(|&index| outcomes[index].finished)
                    })
                }) {
                    let members = ragged_member_positions(active, ragged_group.as_ref());
                    if let Err(error) =
                        scatter_ragged_group(active, ragged_group, &worker_ragged_linear)
                    {
                        let error = GenerationError::from_error(&error);
                        for &index in &members {
                            outcomes[index].finished = true;
                            outcomes[index].failure = Some(error.clone());
                        }
                    }
                }

                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "group_scatter");
                for index in (0..active.len()).rev() {
                    if !outcomes[index].finished {
                        continue;
                    }
                    let outcome = outcomes.remove(index);
                    let completed = active.remove(index);
                    let metrics = completed.stream.metrics();
                    if let Some(cache) = prefix_cache.as_deref() {
                        tracing::debug!(
                            prefix_cache = ?cache.snapshot(),
                            prefix_cache_hit_tokens = completed.stream.prefix_cache_hit_tokens(),
                            "DFlash2 prefix cache request summary"
                        );
                    }
                    worker_counters.record(&metrics);
                    if let Some(diagnostic) = token_id_diagnostic.as_mut() {
                        diagnostic.record(
                            completed.request_id.0,
                            completed.stream.prompt_token_ids(),
                            completed.stream.published_token_ids(),
                            outcome.cancelled,
                            outcome.failure.as_ref().map(|error| error.message.as_ref()),
                            serde_json::to_value(&metrics).unwrap_or_default(),
                        );
                    }
                    if metrics.ragged_linear_windows > 0 || metrics.ragged_ordinary_windows > 0 {
                        worker_ragged_linear
                            .requests_with_ragged_windows
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    worker_ragged_linear
                        .tree_to_ragged_switches
                        .fetch_add(metrics.tree_to_ragged_switches as u64, Ordering::Relaxed);
                    worker_ragged_linear
                        .ragged_to_tree_switches
                        .fetch_add(metrics.ragged_to_tree_switches as u64, Ordering::Relaxed);
                    if let Some(error) = outcome.failure {
                        let _ = completed.event_tx.send(StepEvent {
                            id: completed.request_id,
                            token: 0,
                            finish_reason: None,
                            error: Some(error.clone()),
                        });
                        tracing::error!(
                            target: "ironmlx::dflash2",
                            request_id = completed.request_id.0,
                            batch_width,
                            error = %error,
                            prefix_cache_hit_tokens = completed.stream.prefix_cache_hit_tokens(),
                            metrics = %serde_json::to_string(&metrics).unwrap_or_default(),
                            "DFlash2 request failed"
                        );
                    } else {
                        tracing::info!(
                            target: "ironmlx::dflash2",
                            request_id = completed.request_id.0,
                            batch_width,
                            cancelled = outcome.cancelled,
                            prefix_cache_hit_tokens = completed.stream.prefix_cache_hit_tokens(),
                            metrics = %serde_json::to_string(&metrics).unwrap_or_default(),
                            "DFlash2 request completed"
                        );
                    }
                    worker_in_flight.fetch_sub(1, Ordering::Release);
                    worker_active.store(active.len() as u64, Ordering::Relaxed);
                }
                DFlash2StepDiagnostic::mark(&mut step_diagnostic, "complete");
                DFlash2StepDiagnostic::finish(&mut step_diagnostic);
            };
        loop {
            let forming_empty_batch = active.is_empty();
            let mut admission_window_waited = false;
            while command_channel_open {
                match cmd_rx.try_recv() {
                    Ok(command) => push_pending_by_priority(&mut pending, command),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        command_channel_open = false;
                        break;
                    }
                }
            }
            prune_abandoned_pending_requests(&mut pending, &worker_in_flight, &worker_queued);

            let foreground_pressure = active
                .iter()
                .any(|request| !request.priority.is_background())
                || pending
                    .iter()
                    .any(|command| !command.priority().is_background());
            if foreground_pressure
                && active
                    .iter()
                    .any(|request| request.priority.is_background())
            {
                if let Err(error) = scatter_all_tensor_groups(&mut active, &mut tensor_groups)
                    .and_then(|()| {
                        scatter_ragged_group(&mut active, &mut ragged_group, &worker_ragged_linear)
                    })
                {
                    tracing::error!(%error, "DFlash2 background priority scatter failed");
                    for request in active.drain(..).chain(paused_background.drain(..)) {
                        drop(request);
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                    }
                    while let Some(DFlash2Command::Admit { reply_tx, .. }) = pending.pop_front() {
                        let _ = reply_tx.send(Err(anyhow::anyhow!(
                            "DFlash2 background priority scatter failed"
                        )));
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                    }
                    worker_active.store(0, Ordering::Relaxed);
                    worker_background_paused.store(0, Ordering::Relaxed);
                    return;
                }
                let mut foreground = Vec::with_capacity(active.len());
                for request in active.drain(..) {
                    if request.priority.is_background() {
                        paused_background.push_back(request);
                        worker_background_preemptions.fetch_add(1, Ordering::Relaxed);
                    } else {
                        foreground.push(request);
                    }
                }
                active = foreground;
            } else if !foreground_pressure {
                while active.len() < b_max {
                    let Some(request) = paused_background.pop_front() else {
                        break;
                    };
                    if request.event_tx.is_closed() {
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                    active.push(request);
                    worker_background_resumes.fetch_add(1, Ordering::Relaxed);
                }
            }
            paused_background.retain(|request| {
                if request.event_tx.is_closed() {
                    worker_in_flight.fetch_sub(1, Ordering::Release);
                    false
                } else {
                    true
                }
            });
            worker_active.store(active.len() as u64, Ordering::Relaxed);
            worker_background_paused.store(paused_background.len() as u64, Ordering::Relaxed);

            while active.len() < b_max {
                if pending.is_empty() && active.is_empty() && command_channel_open {
                    match cmd_rx.blocking_recv() {
                        Some(command) => push_pending_by_priority(&mut pending, command),
                        None => command_channel_open = false,
                    }
                    prune_abandoned_pending_requests(
                        &mut pending,
                        &worker_in_flight,
                        &worker_queued,
                    );
                }

                if pending.is_empty()
                    && forming_empty_batch
                    && !active.is_empty()
                    && !admission_window_waited
                    && !admission_deadline.is_zero()
                {
                    std::thread::sleep(admission_deadline);
                    admission_window_waited = true;
                    while command_channel_open {
                        match cmd_rx.try_recv() {
                            Ok(command) => push_pending_by_priority(&mut pending, command),
                            Err(mpsc::error::TryRecvError::Empty) => break,
                            Err(mpsc::error::TryRecvError::Disconnected) => {
                                command_channel_open = false;
                                break;
                            }
                        }
                    }
                    prune_abandoned_pending_requests(
                        &mut pending,
                        &worker_in_flight,
                        &worker_queued,
                    );
                }

                if active
                    .iter()
                    .any(|request| !request.priority.is_background())
                    && pending
                        .front()
                        .is_some_and(|command| command.priority().is_background())
                {
                    break;
                }

                // Requests that arrived meanwhile join this pass. Among the
                // requests the pass can admit (same priority as the front),
                // prefill the shortest prompt first: each first token is
                // published right after its prefill, so the shorter prefills
                // no longer wait behind longer ones. Every one of them is
                // admitted in this pass, so none is starved.
                while command_channel_open {
                    match cmd_rx.try_recv() {
                        Ok(command) => push_pending_by_priority(&mut pending, command),
                        Err(mpsc::error::TryRecvError::Empty) => break,
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            command_channel_open = false;
                            break;
                        }
                    }
                }
                order_admissions_shortest_first(&mut pending, b_max - active.len());
                // A long prompt's prefill slows every decoding stream for
                // seconds: it waits (bounded) until the streams decoding now
                // have finished, then prefills; those streams keep their
                // decode rate and their memory is released first. Beside
                // streams with more output left than that wait covers it
                // starts at once, and they decode between its chunks.
                let ends_soon = !prefill_beside_decode()
                    || active.iter().all(|request| {
                        request.stream.ragged_remaining_tokens() <= LONG_ADMISSION_WAIT_TOKENS
                    });
                if ends_soon
                    && defer_long_admission(
                        &pending,
                        &active,
                        &mut long_deferred_since,
                        LongAdmissionDefer {
                            last: long_admission_last_defer(),
                            per_token: long_admission_defer_per_token(),
                        },
                    )
                {
                    break;
                }
                let Some(DFlash2Command::Admit { request, reply_tx }) = pending.pop_front() else {
                    break;
                };
                worker_queued.fetch_sub(1, Ordering::Relaxed);
                if discard_abandoned_queued_request(&reply_tx, &worker_in_flight) {
                    continue;
                }

                let required_total_tokens = request
                    .prompt_ids
                    .len()
                    .saturating_add(request.max_new_tokens);
                if required_total_tokens > effective_cap_max {
                    let error = SchedulerError::RequestTooLarge {
                        required_total_tokens,
                        input_tokens: request.prompt_ids.len(),
                        requested_max_output_tokens: request.max_new_tokens,
                        server_max_context_tokens: effective_cap_max,
                        max_allowed_output_tokens: effective_cap_max
                            .saturating_sub(request.prompt_ids.len()),
                    };
                    let _ = reply_tx.send(Err(anyhow::Error::new(error)));
                    worker_in_flight.fetch_sub(1, Ordering::Release);
                    continue;
                }
                if let Err(error) = DFlash2TextGenerationStream::<M>::validate_request(
                    &*model, &draft, &request, block_size,
                ) {
                    let _ = reply_tx.send(Err(error));
                    worker_in_flight.fetch_sub(1, Ordering::Release);
                    continue;
                }
                // The vision encoder's working set for an image request's prefill.
                let vision_prefill_bytes = match (
                    request.pixel_values.as_deref(),
                    request.image_grid_thw.as_deref(),
                ) {
                    (Some(pixels), Some(grids)) => {
                        match model.estimate_vision_prefill_tensor_bytes(pixels, grids) {
                            Ok(bytes) => bytes,
                            Err(error) => {
                                let _ = reply_tx.send(Err(error));
                                worker_in_flight.fetch_sub(1, Ordering::Release);
                                continue;
                            }
                        }
                    }
                    _ => 0,
                };

                let memory_charge = match reserve_dflash2_request_memory(
                    &budget_state,
                    cache_cost,
                    dflash2_initial_charge_tokens(
                        request.prompt_ids.len(),
                        request.max_new_tokens,
                        block_size,
                        p2_options.tree_max_nodes,
                    ),
                    if request.priority.is_background() {
                        0
                    } else {
                        paused_background
                            .iter()
                            .map(|request| request.memory_charge.bytes())
                            .fold(0usize, usize::saturating_add)
                    },
                    &worker_memory_budget_exceeded_count,
                ) {
                    Ok(charge) => charge,
                    Err(error) => {
                        let _ = reply_tx.send(Err(error));
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                };
                let governor = crate::core::process_memory::global_process_memory_governor();
                let mut snapshot = governor.sample_process();
                if super::dflash2::prefill_phase_diagnostic_enabled() {
                    tracing::warn!(
                        diagnostic = "dflash2_admission_pressure",
                        level = ?snapshot.pressure_level,
                        current_bytes = snapshot.current_usage_bytes,
                        soft_watermark_bytes = snapshot.soft_watermark_bytes,
                        ceiling_bytes = snapshot.effective_ceiling_bytes,
                        "diagnostic admission memory pressure; not a formal measurement"
                    );
                }
                if snapshot.pressure_level != crate::core::process_memory::PressureLevel::Normal {
                    // Buffers the last request released stay in MLX's pool
                    // and count as usage: return them before anything the
                    // prefix cache holds is charged for the pressure.
                    mlx::transforms::clear_cache();
                    snapshot = settle_after_reclaim(&governor);
                }
                if snapshot.pressure_level != crate::core::process_memory::PressureLevel::Normal {
                    // Free what brings the process, with this request, back
                    // under the soft watermark, where the level returns to
                    // normal: least recently used artifacts go first, so the
                    // conversation being served keeps its prefix whenever
                    // older ones cover the need.
                    let recovery_bytes = snapshot.soft_watermark_bytes;
                    let needed_bytes = snapshot
                        .current_usage_bytes
                        .saturating_add(
                            snapshot
                                .reserved_bytes
                                .saturating_sub(snapshot.model_load_reserved_bytes),
                        )
                        .saturating_add(memory_charge.bytes())
                        .saturating_add(vision_prefill_bytes)
                        .saturating_sub(recovery_bytes);
                    if let Some(cache) = prefix_cache.as_mut() {
                        let cache_bytes = cache.snapshot().bytes;
                        let target_bytes = match snapshot.pressure_level {
                            crate::core::process_memory::PressureLevel::Emergency => 0,
                            _ => cache_bytes.saturating_sub(needed_bytes),
                        };
                        let spare = cache.restorable_for(&request, &prefix_fingerprint);
                        let reclaimed_bytes = cache.shrink_to_sparing(target_bytes, spare);
                        if reclaimed_bytes > 0 {
                            tracing::info!(
                                needed_bytes,
                                reclaimed_bytes,
                                retained_bytes = cache.snapshot().bytes,
                                ?snapshot.pressure_level,
                                "memory governor shrank DFlash2 prefix cache"
                            );
                        }
                    }
                    worker_prefix_cache_counters.publish(prefix_cache.as_ref());
                    mlx::transforms::clear_cache();
                    snapshot = settle_after_reclaim(&governor);
                }
                if snapshot.pressure_level != crate::core::process_memory::PressureLevel::Normal {
                    let error = SchedulerError::MemoryPressure {
                        level: snapshot.pressure_level,
                        current_bytes: snapshot.current_usage_bytes,
                        ceiling_bytes: snapshot.effective_ceiling_bytes,
                    };
                    let _ = reply_tx.send(Err(anyhow::Error::new(error)));
                    worker_in_flight.fetch_sub(1, Ordering::Release);
                    continue;
                }
                let governor_request_bytes =
                    memory_charge.bytes().saturating_add(vision_prefill_bytes);
                let mut governor_reservation =
                    governor.try_reserve(governor_request_bytes, "dflash2_admission");
                if governor_reservation.is_err() {
                    // Count the request against what the process really
                    // holds: MLX's pool of released buffers goes first.
                    governor_reservation = reserve_after_release(&governor, governor_request_bytes);
                }
                // The prefix cache yields to a request it leaves no room
                // for, oldest artifacts first. Evicting an artifact does not
                // always return its recorded size to the process, so the
                // cache keeps yielding until the request fits or there is
                // nothing left to evict. A cache smaller than the shortfall
                // stays: dropping it would not admit the request.
                while let Err(
                    crate::core::process_memory::MemoryReservationError::InsufficientHeadroom {
                        projected_bytes,
                        target_bytes,
                        ..
                    },
                ) = &governor_reservation
                {
                    let needed_bytes = projected_bytes.saturating_sub(*target_bytes);
                    let Some(cache) = prefix_cache.as_mut() else {
                        break;
                    };
                    let cache_bytes = cache.snapshot().bytes;
                    if cache_bytes < needed_bytes {
                        break;
                    }
                    // The artifact this request restores goes last.
                    let spare = cache.restorable_for(&request, &prefix_fingerprint);
                    let reclaimed_bytes =
                        cache.shrink_to_sparing(cache_bytes.saturating_sub(needed_bytes), spare);
                    if reclaimed_bytes == 0 {
                        break;
                    }
                    tracing::info!(
                        needed_bytes,
                        reclaimed_bytes,
                        retained_bytes = cache.snapshot().bytes,
                        "DFlash2 prefix cache shrank to admit a request"
                    );
                    worker_prefix_cache_counters.publish(prefix_cache.as_ref());
                    governor_reservation = reserve_after_release(&governor, governor_request_bytes);
                }
                let governor_reservation = match governor_reservation {
                    Ok(reservation) => reservation,
                    Err(error) => {
                        let snapshot = governor.snapshot();
                        tracing::warn!(
                            error = %error,
                            "process memory governor rejected DFlash2 admission"
                        );
                        let error = SchedulerError::MemoryPressure {
                            level: snapshot.pressure_level,
                            current_bytes: snapshot.current_usage_bytes,
                            ceiling_bytes: snapshot.effective_ceiling_bytes,
                        };
                        let _ = reply_tx.send(Err(anyhow::Error::new(error)));
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                };

                // An image request also materializes the vision encoder, which
                // DFlash2 serving loads on its first image request.
                let components =
                    crate::core::process_memory::MaterializationComponents::for_request(
                        request.pixel_values.is_some(),
                        true,
                    );
                let cold = match cold_materialization_tracker.begin(
                    components,
                    &crate::core::process_memory::global_process_memory_governor(),
                ) {
                    Ok(cold) => cold,
                    Err(_) => {
                        let snapshot = governor.snapshot();
                        let error = SchedulerError::ColdMaterializationUnsafe {
                            requested_bytes: components
                                .requested_bytes(cold_materialization_tracker.estimate()),
                            current_bytes: snapshot.current_usage_bytes,
                            target_bytes: governor.reservation_target_bytes(),
                        };
                        let _ = reply_tx.send(Err(anyhow::Error::new(error)));
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                };

                let request_id = RequestId(next_request_id);
                next_request_id = next_request_id.wrapping_add(1).max(1);
                let batch_prompt_len = request.prompt_ids.len();
                let batch_chunk_size = request.prefill_chunk_size;
                let batch_priority = request.priority;
                // An image request prefills alone (its rows join ragged
                // decoding afterwards).
                let batch_is_text = request.pixel_values.is_none();
                let mut admission_requests = vec![request];
                let mut admission_priorities = vec![batch_priority];
                let mut admission_replies = vec![reply_tx];
                let mut admission_request_ids = vec![request_id];
                let mut admission_memory_charges = vec![memory_charge];
                let mut admission_governor_reservations = vec![governor_reservation];

                // Prefix artifacts are request-local and may start at different
                // offsets. Cold misses without that feature can preserve the B1
                // prefill morphology in one equal-length B=N graph.
                while tensor_batching
                    && batch_is_text
                    && prefix_cache.is_none()
                    && !(long_prefill_single() && batch_prompt_len >= LONG_ADMISSION_PROMPT_TOKENS)
                    && active.len() + admission_requests.len() < b_max
                    && pending.front().is_some_and(|command| match command {
                        DFlash2Command::Admit { request, .. } => {
                            request.prompt_ids.len() == batch_prompt_len
                                && request.prefill_chunk_size == batch_chunk_size
                                && request.priority == batch_priority
                                && request.pixel_values.is_none()
                        }
                    })
                {
                    let Some(DFlash2Command::Admit {
                        request: candidate,
                        reply_tx: candidate_reply,
                    }) = pending.pop_front()
                    else {
                        break;
                    };
                    worker_queued.fetch_sub(1, Ordering::Relaxed);
                    if discard_abandoned_queued_request(&candidate_reply, &worker_in_flight) {
                        continue;
                    }
                    let required_total_tokens = candidate
                        .prompt_ids
                        .len()
                        .saturating_add(candidate.max_new_tokens);
                    if required_total_tokens > effective_cap_max {
                        let error = SchedulerError::RequestTooLarge {
                            required_total_tokens,
                            input_tokens: candidate.prompt_ids.len(),
                            requested_max_output_tokens: candidate.max_new_tokens,
                            server_max_context_tokens: effective_cap_max,
                            max_allowed_output_tokens: effective_cap_max
                                .saturating_sub(candidate.prompt_ids.len()),
                        };
                        let _ = candidate_reply.send(Err(anyhow::Error::new(error)));
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                    if let Err(error) = DFlash2TextGenerationStream::<M>::validate_request(
                        &*model, &draft, &candidate, block_size,
                    ) {
                        let _ = candidate_reply.send(Err(error));
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                    let candidate_charge = match reserve_dflash2_request_memory(
                        &budget_state,
                        cache_cost,
                        dflash2_initial_charge_tokens(
                            candidate.prompt_ids.len(),
                            candidate.max_new_tokens,
                            block_size,
                            p2_options.tree_max_nodes,
                        ),
                        if candidate.priority.is_background() {
                            0
                        } else {
                            paused_background
                                .iter()
                                .map(|request| request.memory_charge.bytes())
                                .fold(0usize, usize::saturating_add)
                        },
                        &worker_memory_budget_exceeded_count,
                    ) {
                        Ok(charge) => charge,
                        Err(error) => {
                            let _ = candidate_reply.send(Err(error));
                            worker_in_flight.fetch_sub(1, Ordering::Release);
                            continue;
                        }
                    };
                    let candidate_reservation =
                        match governor.try_reserve(candidate_charge.bytes(), "dflash2_admission") {
                            Ok(reservation) => reservation,
                            Err(error) => {
                                let snapshot = governor.snapshot();
                                tracing::warn!(
                                    error = %error,
                                    "process memory governor rejected batched DFlash2 admission"
                                );
                                let error = SchedulerError::MemoryPressure {
                                    level: snapshot.pressure_level,
                                    current_bytes: snapshot.current_usage_bytes,
                                    ceiling_bytes: snapshot.effective_ceiling_bytes,
                                };
                                let _ = candidate_reply.send(Err(anyhow::Error::new(error)));
                                worker_in_flight.fetch_sub(1, Ordering::Release);
                                continue;
                            }
                        };
                    let candidate_id = RequestId(next_request_id);
                    next_request_id = next_request_id.wrapping_add(1).max(1);
                    admission_requests.push(candidate);
                    admission_priorities.push(batch_priority);
                    admission_replies.push(candidate_reply);
                    admission_request_ids.push(candidate_id);
                    admission_memory_charges.push(candidate_charge);
                    admission_governor_reservations.push(candidate_reservation);
                }

                // A prefill runs to its end before its request joins
                // `active`; count it there meanwhile, so the model reads as
                // prefilling and not as idle.
                worker_active.store(
                    (active.len() + admission_requests.len()) as u64,
                    Ordering::Relaxed,
                );
                let prefill_started = std::time::Instant::now();
                let streams_result = if admission_requests.len() > 1 {
                    DFlash2TextGenerationStream::new_scheduler_bn_text_only_with_cancellation(
                        &*model,
                        &draft,
                        &tokenizer,
                        admission_requests,
                        block_size,
                        p2_options,
                        &|_| false,
                    )
                    .context("initializing batched DFlash2 actor streams")
                } else {
                    let request = admission_requests
                        .pop()
                        .expect("one DFlash2 admission request is present");
                    // The first image request loads the vision encoder here,
                    // on the thread that runs it (its bytes are part of the
                    // cold-materialization reservation above); it stays
                    // resident for later requests.
                    let vision_ready = if request.pixel_values.is_some() {
                        let started = std::time::Instant::now();
                        // Resident like the weights it joins.
                        let pin = |loader: &ironmlx_lm::core::Loader| {
                            crate::core::resident_weights::pin_later_weights(
                                "vision encoder",
                                loader.loaded_tensors(),
                                loader.loaded_tensor_bytes(),
                            );
                        };
                        model.dflash2_load_vision(&pin).map(|loaded| {
                            if loaded {
                                tracing::info!(
                                    target: "ironmlx::dflash2",
                                    elapsed_ms = started.elapsed().as_millis() as u64,
                                    "DFlash2 vision encoder loaded for the first image request"
                                );
                            }
                        })
                    } else {
                        Ok(())
                    };
                    // The requests already generating take their decode
                    // steps between this prompt's prefill chunks, for
                    // PREFILL_DECODE_SHARE of the time the chunks take.
                    // Nothing is owed before the first chunk, so a prompt of
                    // one chunk starts as soon as it would alone.
                    let mut chunk_started = None::<std::time::Instant>;
                    let mut between_chunks = |mut cache: Option<&mut DFlash2PrefixCache>| {
                        if let Some(started) = chunk_started.filter(|_| !active.is_empty()) {
                            let owed = started
                                .elapsed()
                                .mul_f64(PREFILL_DECODE_SHARE)
                                .min(PREFILL_DECODE_MOST);
                            let until = std::time::Instant::now() + owed;
                            loop {
                                decode_step(
                                    &mut active,
                                    cache.as_deref_mut(),
                                    &mut tensor_groups,
                                    &mut ragged_group,
                                );
                                // A step that ends a request counts the ones
                                // left; this prefill's is still running.
                                worker_active.store((active.len() + 1) as u64, Ordering::Relaxed);
                                if active.is_empty() || std::time::Instant::now() >= until {
                                    break;
                                }
                            }
                        }
                        chunk_started = Some(std::time::Instant::now());
                        Ok(!active.is_empty())
                    };
                    let is_cancelled = || admission_replies[0].is_closed();
                    vision_ready
                        .and_then(|()| {
                            DFlash2TextGenerationStream::new_scheduler_b1_text_only_beside(
                                &*model,
                                &draft,
                                &tokenizer,
                                request,
                                super::dflash2::DFlash2ExecutionOptions {
                                    block_size,
                                    p2: p2_options,
                                },
                                prefix_cache
                                    .as_mut()
                                    .map(|cache| (cache, prefix_fingerprint.as_str())),
                                &is_cancelled,
                                prefill_beside_decode().then_some(
                                    &mut between_chunks
                                        as &mut super::dflash2::DFlash2BetweenChunks<'_>,
                                ),
                            )
                        })
                        .map(|stream| vec![stream])
                        .context("initializing DFlash2 actor stream")
                };
                let streams = match streams_result {
                    Ok(streams) => streams,
                    Err(error) => {
                        log_prefill_ended_without_stream(
                            &error,
                            &admission_request_ids,
                            &admission_replies,
                            batch_prompt_len,
                            prefill_started.elapsed(),
                        );
                        reply_stream_construction_error(
                            &error,
                            admission_replies,
                            &worker_in_flight,
                        );
                        worker_active.store(active.len() as u64, Ordering::Relaxed);
                        continue;
                    }
                };
                if prefix_cache_enabled {
                    for stream in &streams {
                        worker_runtime_usage.record_prefix_cache_lookup(
                            stream.metrics().prompt_tokens as u64,
                            stream.prefix_cache_hit_tokens() as u64,
                        );
                        worker_prefix_cache_counters
                            .hit_tokens
                            .fetch_add(stream.prefix_cache_hit_tokens() as u64, Ordering::Relaxed);
                    }
                }
                worker_prefix_cache_counters.publish(prefix_cache.as_ref());
                // Prefill and first-token materialization completed while
                // constructing the stream. Mark the shared weights warm before
                // admitting another sequence; otherwise a second begin() would
                // wait on the same blocking worker.
                cold.commit();
                for reservation in admission_governor_reservations {
                    reservation.commit();
                }
                governor.refresh_process();

                for ((((request_id, reply_tx), stream), memory_charge), priority) in
                    admission_request_ids
                        .into_iter()
                        .zip(admission_replies)
                        .zip(streams)
                        .zip(admission_memory_charges)
                        .zip(admission_priorities)
                {
                    let (event_tx, event_rx) = mpsc::unbounded_channel();
                    if reply_tx
                        .send(Ok(AdmitReply {
                            request_id,
                            event_rx,
                            cached_prompt_tokens: stream.prefix_usage(),
                        }))
                        .is_err()
                    {
                        worker_in_flight.fetch_sub(1, Ordering::Release);
                        continue;
                    }
                    worker_admit_count.fetch_add(1, Ordering::Relaxed);
                    active.push(ActiveDFlash2Request {
                        request_id,
                        priority,
                        event_tx,
                        stream,
                        memory_charge,
                        admission_failure: None,
                    });
                }
                // Publish every materialized first token as soon as its
                // prefill is done, before the next queued prefill, so a
                // request's first token does not wait for later admissions.
                for request in active.iter_mut() {
                    if !request.stream.first_token_publishable() {
                        continue;
                    }
                    let published = request.stream.next_token_id_deferred();
                    #[cfg(any(test, feature = "test-support"))]
                    let published = published.and_then(|event| {
                        anyhow::ensure!(
                            !diagnostic_first_token_failure(),
                            "injected admission first-token failure"
                        );
                        Ok(event)
                    });
                    match published {
                        Ok(Some(event)) => {
                            let _ = request.event_tx.send(StepEvent {
                                error: None,
                                id: request.request_id,
                                token: event.token,
                                finish_reason: event.finish_reason,
                            });
                        }
                        Ok(None) => {}
                        Err(error) => {
                            request.admission_failure = Some(GenerationError::from_error(&error))
                        }
                    }
                }
                worker_active.store(active.len() as u64, Ordering::Relaxed);
            }

            if active.is_empty() {
                if command_channel_open {
                    continue;
                }
                break;
            }

            decode_step(
                &mut active,
                prefix_cache.as_mut(),
                &mut tensor_groups,
                &mut ragged_group,
            );
        }
    });

    DFlash2ActorHandle {
        cmd_tx,
        in_flight,
        capacity,
        b_max,
        runtime_usage,
        b_active,
        b_queued,
        background_paused,
        background_preemptions,
        background_resumes,
        admit_count,
        batch_count,
        admission_queue_full_count,
        memory_budget_exceeded_count,
        kv_cache_active_bytes,
        kv_cache_soft_limit_bytes,
        kv_cache_logical_cap_tokens,
        kv_cache_resident_cap_tokens,
        kv_cache_budget_policy,
        windows,
        drafted_tokens,
        accepted_draft_tokens,
        rollback_count,
        ordinary_windows,
        tree_windows,
        tree_drafted_nodes,
        tree_fallback_linear_windows,
        draft_budget_changes,
        current_draft_budget,
        latest_adaptive_acceptance_ewma_bits,
        tensor_batch_windows,
        tensor_batch_divergent_splits,
        tensor_batch_groups_created,
        tensor_batch_width_limit: tensor_batch_max_width,
        tensor_batch_max_width: tensor_batch_observed_max_width,
        sampled_requests,
        exact_sampling_windows,
        exact_acceptance_draws,
        exact_residual_corrections,
        exact_bonus_samples,
        sampling_us,
        draft_build_us,
        draft_schedule_us,
        verify_build_us,
        projection_build_us,
        verify_schedule_us,
        host_sync_us,
        rollback_us,
        window_us,
        prefill_us,
        generation_us,
        verify_profile,
        prefix_fingerprint: health_prefix_fingerprint,
        latest_generation_tps_bits,
        latest_acceptance_rate_bits,
        peak_memory_bytes,
        prefix_cache_enabled,
        prefix_cache_max_bytes,
        prefix_cache_entries,
        prefix_cache_bytes,
        prefix_cache_hits,
        prefix_cache_misses,
        prefix_cache_saves,
        prefix_cache_evictions,
        prefix_cache_hit_tokens,
        prefix_cache_disk: prefix_cache_disk_counters,
        ragged_linear,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::memory_budget::KvBudgetPolicy;
    use ironmlx_core::sampler::Sampler;

    fn test_request() -> GenerateRequest {
        GenerateRequest {
            priority: Default::default(),
            prompt_ids: vec![1],
            max_new_tokens: 1,
            sampler: Sampler::greedy(),
            stop_token_ids: Vec::new(),
            prefill_chunk_size: 0,
            decode_cadence_mid_chunk_cap: 1,
            kv_cache_turboquant_bits: None,
            pixel_values: None,
            image_grid_thw: None,
            image_spatial_merge_size: 2,
            image_token_id: 248_056,
            constraint: None,
        }
    }

    const WIDTHS_1_TO_8: u64 = 0b1_1111_1110;

    #[test]
    fn construction_failure_preserves_execution_classification_for_all_admission_replies() {
        for width in [1, 2] {
            let error = anyhow::anyhow!("native cache allocation failure")
                .context("constructing target cache");
            let mut replies = Vec::new();
            let mut receivers = Vec::new();
            for _ in 0..width {
                let (tx, rx) = oneshot::channel();
                replies.push(tx);
                receivers.push(rx);
            }
            let in_flight = AtomicUsize::new(width);
            reply_stream_construction_error(&error, replies, &in_flight);
            for mut rx in receivers {
                let error = rx.try_recv().expect("reply").err().expect("failure");
                println!(
                    "CONSTRUCTION_TRACE width={width} error={error:#} classified={}",
                    error.is::<GenerationError>()
                );
                assert!(
                    error.is::<GenerationError>(),
                    "native execution error must not become an untyped admission string"
                );
                assert_eq!(
                    format!("{error:#}"),
                    "constructing target cache: native cache allocation failure"
                );
            }
            assert_eq!(in_flight.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn ragged_linear_selection_needs_two_rows_and_never_waits() {
        assert!(select_ragged_linear_rows(&[], &[], 4).is_empty());
        // A single row at a window boundary keeps its own (tree) path.
        assert!(select_ragged_linear_rows(&[(3, 7, WIDTHS_1_TO_8)], &[], 4).is_empty());
        assert_eq!(
            select_ragged_linear_rows(&[(0, 7, WIDTHS_1_TO_8), (2, 7, WIDTHS_1_TO_8)], &[], 4),
            vec![0, 2]
        );
        // Width limit 1 (b_max 1) never batches.
        assert!(
            select_ragged_linear_rows(&[(0, 7, WIDTHS_1_TO_8), (1, 7, WIDTHS_1_TO_8)], &[], 1)
                .is_empty()
        );
    }

    #[test]
    fn ragged_linear_selection_caps_width_and_keeps_current_members() {
        let candidates = (0..6)
            .map(|index| (index, 7, WIDTHS_1_TO_8))
            .collect::<Vec<_>>();
        assert_eq!(
            select_ragged_linear_rows(&candidates, &[], 4),
            vec![0, 1, 2, 3]
        );
        // Members of the current group are kept first so the batched cache
        // can be reused; free slots go to the earliest other rows.
        assert_eq!(
            select_ragged_linear_rows(&candidates, &[2, 4, 5], 4),
            vec![0, 2, 4, 5]
        );
        assert_eq!(
            select_ragged_linear_rows(&candidates, &[1, 3], 2),
            vec![1, 3]
        );
    }

    #[test]
    fn ragged_linear_selection_respects_draft_len_and_qualified_widths() {
        // Rows with another draft length are not mixed into the batch.
        assert_eq!(
            select_ragged_linear_rows(
                &[
                    (0, 7, WIDTHS_1_TO_8),
                    (1, 3, WIDTHS_1_TO_8),
                    (2, 7, WIDTHS_1_TO_8)
                ],
                &[],
                4
            ),
            vec![0, 2]
        );
        // Width 3 unqualified: three candidates batch as two.
        let no_three = WIDTHS_1_TO_8 & !(1 << 3);
        assert_eq!(
            select_ragged_linear_rows(
                &[(0, 7, no_three), (1, 7, no_three), (2, 7, no_three)],
                &[],
                4
            ),
            vec![0, 1]
        );
        // No qualified batch width: every row keeps its own path.
        assert!(select_ragged_linear_rows(&[(0, 7, 1 << 1), (1, 7, 1 << 1)], &[], 4).is_empty());
    }

    #[test]
    fn ragged_group_charge_is_rows_times_cap_and_released_on_drop() {
        let budget = BudgetState::with_soft_limit(10_000, 100, 100, KvBudgetPolicy::FullResident);
        let cost = DFlash2TargetCacheCost {
            bytes_per_token: 10,
            fixed_bytes_per_sequence: 100,
        };
        let rows = reserve_dflash2_request_memory(&budget, cost, 40, 0, &AtomicU64::new(0))
            .expect("row admission fits");
        let group = reserve_ragged_group_memory(&budget, cost, 50, 4, None)
            .expect("group cache fits the budget");
        assert_eq!(group.bytes(), 4 * (50 * 10 + 100));
        assert_eq!(budget.active_bytes(), 500 + 2_400);
        drop(group);
        assert_eq!(budget.active_bytes(), 500);
        drop(rows);
        assert_eq!(budget.active_bytes(), 0);
    }

    #[test]
    fn ragged_group_reservation_fails_without_charging_when_budget_is_short() {
        let budget = BudgetState::with_soft_limit(2_500, 100, 100, KvBudgetPolicy::FullResident);
        let cost = DFlash2TargetCacheCost {
            bytes_per_token: 10,
            fixed_bytes_per_sequence: 100,
        };
        let rows = reserve_dflash2_request_memory(&budget, cost, 40, 0, &AtomicU64::new(0))
            .expect("row admission fits");
        let error = reserve_ragged_group_memory(&budget, cost, 50, 4, None)
            .expect_err("group cache exceeds the soft limit");
        assert!(matches!(
            error.downcast_ref::<SchedulerError>(),
            Some(SchedulerError::MemoryBudgetExceeded {
                active_bytes: 500,
                requested_bytes: 2_400,
                soft_limit_bytes: 2_500,
            })
        ));
        assert_eq!(budget.active_bytes(), 500);
        // The diagnostic limit rejects even when the budget itself has room.
        let roomy = BudgetState::with_soft_limit(1_000_000, 100, 100, KvBudgetPolicy::FullResident);
        assert!(reserve_ragged_group_memory(&roomy, cost, 50, 2, Some(1_000)).is_err());
        assert_eq!(roomy.active_bytes(), 0);
        assert!(reserve_ragged_group_memory(&roomy, cost, 50, 1, Some(1_000)).is_ok());
        assert_eq!(roomy.active_bytes(), 0);
        drop(rows);
    }

    fn governor_telemetry(usage: usize) -> crate::core::process_memory::MemoryTelemetry {
        const GIB: usize = 1 << 30;
        crate::core::process_memory::MemoryTelemetry {
            total_ram_bytes: 32 * GIB,
            phys_footprint_bytes: Some(usage),
            vm: Some(crate::core::process_memory::HostVmStatistics {
                free_bytes: 8 * GIB,
                inactive_bytes: 2 * GIB,
                active_bytes: 8 * GIB,
                active_file_bytes: 0,
                wired_bytes: 8 * GIB,
            }),
            mlx_active_bytes: Some(usage.saturating_sub(1)),
            mlx_cache_bytes: Some(0),
            metal_limit_bytes: Some(24 * GIB),
        }
    }

    #[test]
    fn ragged_group_headroom_refreshes_stale_telemetry_before_reserving() {
        use crate::core::process_memory::{
            MemoryGovernorConfig, PressureLevel, ProcessMemoryGovernor,
        };
        const GIB: usize = 1 << 30;
        let governor = Arc::new(
            ProcessMemoryGovernor::new(MemoryGovernorConfig {
                poll_interval: std::time::Duration::from_millis(1),
                telemetry_stale_after: std::time::Duration::from_millis(2),
                ..MemoryGovernorConfig::default()
            })
            .expect("valid governor config"),
        );
        governor.update(governor_telemetry(4 * GIB));
        std::thread::sleep(std::time::Duration::from_millis(5));
        // Stale telemetry: the refresh makes the reservation authoritative,
        // so it succeeds and leaves pressure normal for later admissions.
        let reservation = reserve_ragged_group_headroom(&governor, GIB, |g| {
            g.update(governor_telemetry(4 * GIB))
        })
        .expect("fresh sample with headroom reserves");
        assert_eq!(reservation.bytes(), GIB);
        reservation.commit();
        assert_eq!(governor.snapshot().pressure_level, PressureLevel::Normal);
        assert_eq!(governor.snapshot().reserved_bytes, 0);
        // Under pressure the group falls back without reserving anything.
        for _ in 0..3 {
            governor.update(governor_telemetry(23 * GIB));
        }
        assert!(reserve_ragged_group_headroom(&governor, GIB, |g| {
            g.update(governor_telemetry(23 * GIB))
        })
        .is_err());
        assert_eq!(governor.snapshot().reserved_bytes, 0);
    }

    #[test]
    fn abandoned_queued_request_releases_in_flight_capacity_once() {
        let in_flight = AtomicUsize::new(1);
        let (live_tx, _live_rx) = oneshot::channel::<Result<AdmitReply>>();
        assert!(!discard_abandoned_queued_request(&live_tx, &in_flight));
        assert_eq!(in_flight.load(Ordering::Acquire), 1);

        let (abandoned_tx, abandoned_rx) = oneshot::channel::<Result<AdmitReply>>();
        drop(abandoned_rx);
        assert!(discard_abandoned_queued_request(&abandoned_tx, &in_flight));
        assert_eq!(in_flight.load(Ordering::Acquire), 0);
    }

    #[test]
    fn pending_queue_prunes_abandoned_request_without_waiting_for_active_capacity() {
        let in_flight = AtomicUsize::new(2);
        let b_queued = AtomicU64::new(2);
        let (live_tx, _live_rx) = oneshot::channel::<Result<AdmitReply>>();
        let (abandoned_tx, abandoned_rx) = oneshot::channel::<Result<AdmitReply>>();
        drop(abandoned_rx);
        let mut pending = VecDeque::from([
            DFlash2Command::Admit {
                request: test_request(),
                reply_tx: live_tx,
            },
            DFlash2Command::Admit {
                request: test_request(),
                reply_tx: abandoned_tx,
            },
        ]);

        assert_eq!(
            prune_abandoned_pending_requests(&mut pending, &in_flight, &b_queued),
            1
        );
        assert_eq!(pending.len(), 1);
        assert!(!pending
            .front()
            .expect("live request remains")
            .reply_is_closed());
        assert_eq!(in_flight.load(Ordering::Acquire), 1);
        assert_eq!(b_queued.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn long_prompt_admission_waits_for_decoding_streams_up_to_its_bound() {
        let (reply_tx, _reply_rx) = oneshot::channel();
        let mut request = test_request();
        request.prompt_ids = vec![1; LONG_ADMISSION_PROMPT_TOKENS];
        let long = VecDeque::from([DFlash2Command::Admit { request, reply_tx }]);
        let (reply_tx, _reply_rx) = oneshot::channel();
        let mut request = test_request();
        request.prompt_ids = vec![1; LONG_ADMISSION_PROMPT_TOKENS - 1];
        let short = VecDeque::from([DFlash2Command::Admit { request, reply_tx }]);
        let mut since = None;

        // No decoding stream, or a shorter prompt: admitted at once.
        let none = LongAdmissionDefer::default();
        assert!(!defer_long_admission::<()>(&long, &[], &mut since, none));
        assert!(!defer_long_admission(&short, &[()], &mut since, none));
        assert!(since.is_none());
        // A long prompt waits while a stream decodes ...
        assert!(defer_long_admission(&long, &[()], &mut since, none));
        assert!(since.is_some());
        // ... until its wait reaches the bound.
        since = Some(std::time::Instant::now() - LONG_ADMISSION_MAX_DEFER);
        assert!(!defer_long_admission(&long, &[()], &mut since, none));
        assert!(since.is_none());

        // With a last-request bound, the only waiting long prompt waits past
        // the shared bound up to its own.
        let last = LongAdmissionDefer {
            last: Some(std::time::Duration::from_secs(10)),
            per_token: None,
        };
        since = Some(std::time::Instant::now() - LONG_ADMISSION_MAX_DEFER);
        assert!(defer_long_admission(&long, &[()], &mut since, last));
        since = Some(std::time::Instant::now() - std::time::Duration::from_secs(10));
        assert!(!defer_long_admission(&long, &[()], &mut since, last));
        // Another request behind it keeps the shared bound.
        let (reply_tx, _reply_rx) = oneshot::channel();
        let mut request = test_request();
        request.prompt_ids = vec![1; LONG_ADMISSION_PROMPT_TOKENS];
        let mut two = long;
        two.push_back(DFlash2Command::Admit { request, reply_tx });
        since = Some(std::time::Instant::now() - LONG_ADMISSION_MAX_DEFER);
        assert!(!defer_long_admission(&two, &[()], &mut since, last));

        // A per-token bound longer than the shared one: 131072 tokens at
        // 100 us past 8192 wait about 12.3 s, even with a request behind them.
        let (reply_tx, _reply_rx) = oneshot::channel();
        let mut request = test_request();
        request.prompt_ids = vec![1; 131_072];
        let mut huge = VecDeque::from([DFlash2Command::Admit { request, reply_tx }]);
        huge.extend(two.into_iter().skip(1));
        let scaled = LongAdmissionDefer {
            last: None,
            per_token: Some(std::time::Duration::from_micros(100)),
        };
        since = Some(std::time::Instant::now() - std::time::Duration::from_secs(12));
        assert!(defer_long_admission(&huge, &[()], &mut since, scaled));
        since = Some(std::time::Instant::now() - std::time::Duration::from_secs(14));
        assert!(!defer_long_admission(&huge, &[()], &mut since, scaled));
    }

    #[test]
    fn pending_queue_is_fifo_within_priority_and_foreground_first() {
        let mut pending = VecDeque::new();
        let mut receivers = Vec::new();
        for (token, priority) in [
            (10, RequestPriority::Background),
            (20, RequestPriority::Foreground),
            (30, RequestPriority::Background),
            (40, RequestPriority::Foreground),
        ] {
            let (reply_tx, reply_rx) = oneshot::channel();
            let mut request = test_request();
            request.prompt_ids[0] = token;
            request.priority = priority;
            push_pending_by_priority(&mut pending, DFlash2Command::Admit { request, reply_tx });
            receivers.push(reply_rx);
        }

        assert_eq!(
            pending
                .iter()
                .map(|command| match command {
                    DFlash2Command::Admit { request, .. } => request.prompt_ids[0],
                })
                .collect::<Vec<_>>(),
            vec![20, 40, 10, 30]
        );
        drop(receivers);
    }

    #[test]
    fn request_memory_charge_rejects_aggregate_overcommit_and_releases_on_drop() {
        let budget = BudgetState::with_soft_limit(1_000, 100, 100, KvBudgetPolicy::FullResident);
        let cost = DFlash2TargetCacheCost {
            bytes_per_token: 10,
            fixed_bytes_per_sequence: 100,
        };
        let rejected = AtomicU64::new(0);
        let first = reserve_dflash2_request_memory(&budget, cost, 40, 0, &rejected)
            .expect("first request fits");
        assert_eq!(first.bytes(), 500);
        assert_eq!(budget.active_bytes(), 500);

        let error = reserve_dflash2_request_memory(&budget, cost, 50, 0, &rejected)
            .expect_err("aggregate charge exceeds soft limit");
        assert!(matches!(
            error.downcast_ref::<SchedulerError>(),
            Some(SchedulerError::MemoryBudgetExceeded {
                active_bytes: 500,
                requested_bytes: 600,
                soft_limit_bytes: 1_000,
            })
        ));
        assert_eq!(rejected.load(Ordering::Relaxed), 1);
        assert_eq!(budget.active_bytes(), 500);

        drop(first);
        assert_eq!(budget.active_bytes(), 0);
        let second = reserve_dflash2_request_memory(&budget, cost, 50, 0, &rejected)
            .expect("released charge makes room");
        assert_eq!(budget.active_bytes(), 600);
        drop(second);
        assert_eq!(budget.active_bytes(), 0);
    }

    #[test]
    fn foreground_replacement_allowance_preserves_truthful_resident_charge() {
        let budget = BudgetState::with_soft_limit(1_000, 100, 100, KvBudgetPolicy::FullResident);
        let cost = DFlash2TargetCacheCost {
            bytes_per_token: 10,
            fixed_bytes_per_sequence: 100,
        };
        let rejected = AtomicU64::new(0);
        let paused_background = reserve_dflash2_request_memory(&budget, cost, 90, 0, &rejected)
            .expect("background request fills the logical budget");
        assert_eq!(paused_background.bytes(), 1_000);

        let foreground =
            reserve_dflash2_request_memory(&budget, cost, 90, paused_background.bytes(), &rejected)
                .expect("foreground may replace the paused logical working set");
        assert_eq!(budget.active_bytes(), 2_000);
        assert_eq!(rejected.load(Ordering::Relaxed), 0);

        drop(foreground);
        drop(paused_background);
        assert_eq!(budget.active_bytes(), 0);
    }
}
