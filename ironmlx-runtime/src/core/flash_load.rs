//! Flash load admission shared by the native App engine and CLI entrypoints.
use anyhow::Result;
use ironmlx_lm::core::active_pages::ActivePagesConfig;
use ironmlx_lm::core::loader::Loader;
use ironmlx_lm::core::residency::NgramTableMode;
use ironmlx_lm::models::{qwen4_exp, qwen4_moe};
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) fn read_model_type(path: &Path) -> Result<String> {
    let config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(path.join("config.json"))?)?;
    Ok(config["model_type"].as_str().unwrap_or_default().to_owned())
}

pub fn is_flash(path: &Path) -> Result<bool> {
    Ok(matches!(
        read_model_type(path)?.as_str(),
        "qwen4_exp" | "qwen4_moe"
    ))
}

/// The weights of the model at `path` its user may hold resident or stream,
/// from its config and checkpoint headers only.
pub fn resident_component_options(
    path: &Path,
) -> Result<Vec<ironmlx_lm::core::residency::ResidentComponentOption>> {
    if !path.join("config.json").is_file() {
        return Ok(Vec::new());
    }
    let physical = super::memory_budget::system_total_ram_bytes() as u64;
    Ok(match read_model_type(path)?.as_str() {
        "qwen4_moe" => qwen4_moe::load_plan::resident_component_options(path, physical)?,
        _ => Vec::new(),
    })
}

/// The admitted load plan of a model built on the shared Flash graph
/// components. Each model keeps its own planner; the runtime only needs the
/// weight-loading and admission figures they have in common.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(untagged)]
pub enum FlashPlan {
    FlashNext(qwen4_exp::load_plan::FlashLoadPlan),
    Qwen4(qwen4_moe::load_plan::Qwen4LoadPlan),
}

impl FlashPlan {
    #[allow(clippy::too_many_arguments)]
    fn inspect(
        path: &Path,
        available: usize,
        batch: usize,
        cap: usize,
        chunk: usize,
        draft_bytes: u64,
        active_pages: Option<ActivePagesConfig>,
        ngram_table: Option<NgramTableMode>,
    ) -> Result<Self> {
        let available = available as u64;
        Ok(match read_model_type(path)?.as_str() {
            "qwen4_moe" => {
                let mut request = qwen4_moe::load_plan::Qwen4LoadRequest::new(
                    available,
                    batch,
                    cap,
                    chunk,
                    draft_bytes,
                );
                request.active_pages = active_pages;
                request.ngram_table = ngram_table;
                request.physical_ram_bytes = super::memory_budget::system_total_ram_bytes() as u64;
                Self::Qwen4(qwen4_moe::load_plan::Qwen4LoadPlan::inspect(
                    path,
                    &request.with_environment()?,
                )?)
            }
            _ => {
                let mut request = qwen4_exp::load_plan::FlashLoadRequest::new(
                    available,
                    batch,
                    cap,
                    chunk,
                    draft_bytes,
                );
                request.active_pages = active_pages;
                Self::FlashNext(qwen4_exp::load_plan::FlashLoadPlan::inspect(
                    path,
                    &request.with_environment()?,
                )?)
            }
        })
    }

    pub fn open_loader(&self, path: &Path) -> Result<Loader> {
        match self {
            Self::FlashNext(plan) => plan.open_loader(path),
            Self::Qwen4(plan) => plan.open_loader(path),
        }
    }

    pub fn open_loader_with(
        &self,
        path: &Path,
        observer: &ironmlx_lm::core::LoadObserver,
    ) -> Result<Loader> {
        match self {
            Self::FlashNext(plan) => plan.open_loader_with(path, observer),
            Self::Qwen4(plan) => plan.open_loader_with(path, observer),
        }
    }

    pub fn peak_bytes(&self) -> u64 {
        self.residency().peak_bytes
    }

    fn residency(&self) -> &ironmlx_lm::core::residency::ResidencyPlan {
        match self {
            Self::FlashNext(plan) => &plan.residency,
            Self::Qwen4(plan) => &plan.residency,
        }
    }

    /// Concurrent sequences this plan reserves for: the requested count, or
    /// fewer when that keeps the experts resident.
    pub fn max_sequences(&self) -> usize {
        self.residency().sequences
    }

    /// Set when the plan lowered the requested concurrency.
    pub fn sequence_limit(&self) -> Option<ironmlx_lm::core::residency::SequenceLimitReport> {
        self.residency().sequence_limit()
    }

    pub fn vision_weight_bytes(&self) -> u64 {
        match self {
            Self::FlashNext(plan) => plan.vision_weight_bytes,
            Self::Qwen4(plan) => plan.vision_weight_bytes,
        }
    }

    /// What this plan decided for the model's n-gram table, if it has one.
    pub fn ngram_table(&self) -> Option<ironmlx_lm::core::residency::NgramTableReport> {
        match self {
            Self::FlashNext(_) => None,
            Self::Qwen4(plan) => plan.ngram_table,
        }
    }

    fn capability_rank(&self) -> u8 {
        match self {
            Self::FlashNext(plan) => plan.capability_rank(),
            Self::Qwen4(plan) => plan.capability_rank(),
        }
    }

    /// Whether this plan pages request KV to SSD.
    pub fn pages_request_kv(&self) -> bool {
        match self {
            Self::FlashNext(plan) => plan.active_pages.is_some(),
            Self::Qwen4(plan) => plan.active_pages.is_some(),
        }
    }

    /// What a plan keeps: its capability first, then its concurrency.
    fn strength(&self) -> (u8, usize) {
        (self.capability_rank(), self.max_sequences())
    }
}

/// KV offload is on demand. With offload enabled, a plan pages request KV to
/// SSD only when holding it in memory would cost the plan capability or
/// concurrency; otherwise prefill would read history pages back from disk
/// with nothing gained.
fn inspect_offload_on_demand<P>(
    enabled: bool,
    offload: impl FnOnce() -> ActivePagesConfig,
    inspect: impl Fn(Option<ActivePagesConfig>) -> Result<P>,
    strength: impl Fn(&P) -> (u8, usize),
) -> Result<P> {
    let resident = inspect(None);
    if !enabled {
        return resident;
    }
    match (resident, inspect(Some(offload()))) {
        (Ok(resident), Ok(paged)) if strength(&resident) >= strength(&paged) => Ok(resident),
        (_, Ok(paged)) => Ok(paged),
        (Ok(resident), Err(_)) => Ok(resident),
        (Err(_), Err(error)) => Err(error),
    }
}
pub fn plan(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft_bytes: u64,
    limit: Option<usize>,
) -> Result<FlashPlan> {
    plan_with_occupied(path, batch, cap, chunk, draft_bytes, limit, 0)
}

/// EnginePool's planned resident ceilings include bounded expert/PLE caches
/// which may not have materialized yet. The process sample remains a floor.
pub(crate) fn available_bytes(minimum_occupied: usize, limit: Option<usize>) -> Result<usize> {
    Ok(admission_budgets(minimum_occupied, limit, BudgetCeiling::HardWatermark)?.now)
}

/// What a Flash load plan's budget is measured up to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetCeiling {
    HardWatermark,
    /// The target the governor admits the load's reservation against, which
    /// every Flash plan is measured up to. Plans fill their headroom with
    /// resident experts, concurrency and optional weights: a plan between
    /// this target and the hard watermark would keep them, then fail
    /// admission instead of choosing what fits.
    ReservationTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdmissionBudgets {
    now: usize,
    /// The same budget once the host limit no longer binds. Never admitted
    /// directly; it only separates "not yet" from "never" on this machine.
    host_recovered: usize,
}

/// The most of this machine a Flash load may plan for: physical memory less
/// the host's reserve, within what Metal recommends.
fn device_ceiling(physical: usize, memory: &mlx::memory::MemorySnapshot) -> usize {
    physical.saturating_sub(8usize << 30).min(
        memory
            .max_recommended_bytes
            .unwrap_or(physical)
            .saturating_sub(2usize << 30),
    )
}

/// What this machine admits to a Flash load whatever else runs now: the
/// reservation target without the host's share and with nothing occupied.
/// A choice made against it is the same on every load.
fn machine_budget(limit: Option<usize>) -> usize {
    let physical = super::memory_budget::system_total_ram_bytes();
    let governor = super::process_memory::global_process_memory_governor();
    let telemetry = governor.refresh_process();
    device_ceiling(physical, &mlx::memory::snapshot())
        .min(governor.reservation_target_without_host_limit(&telemetry))
        .min(limit.unwrap_or(usize::MAX))
}

/// The context a load of the model at `path` serves when neither the load
/// nor the launch sets one, chosen by the model's own planner for this
/// machine from the load's scheduler default `cap`; `None` keeps `cap`.
pub fn default_context_cap(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    mtp: bool,
    limit: Option<usize>,
    ngram_table: Option<NgramTableMode>,
) -> Result<Option<usize>> {
    Ok(match read_model_type(path)?.as_str() {
        "qwen4_moe" => {
            let draft_bytes = if mtp {
                qwen4_moe::mtp::embedded_weight_bytes(path)?
            } else {
                0
            };
            let mut request = qwen4_moe::load_plan::Qwen4LoadRequest::new(
                machine_budget(limit) as u64,
                batch,
                cap,
                chunk,
                draft_bytes,
            );
            request.ngram_table = ngram_table;
            request.physical_ram_bytes = super::memory_budget::system_total_ram_bytes() as u64;
            Some(qwen4_moe::load_plan::default_context_cap(
                path,
                &request.with_environment()?,
            )?)
        }
        _ => None,
    })
}

fn admission_budgets(
    minimum_occupied: usize,
    limit: Option<usize>,
    ceiling: BudgetCeiling,
) -> Result<AdmissionBudgets> {
    let physical = super::memory_budget::system_total_ram_bytes();
    let memory = mlx::memory::snapshot();
    // A just-unloaded model may have released its buffers within the poll
    // interval. Admission must not reuse that model's cached footprint.
    let governor = super::process_memory::global_process_memory_governor();
    let telemetry = governor.refresh_process();
    anyhow::ensure!(
        !telemetry.telemetry_degraded
            && !matches!(
                telemetry.pressure_level,
                super::process_memory::PressureLevel::Hard
                    | super::process_memory::PressureLevel::Emergency
            ),
        "Flash loading requires available process and host memory telemetry without hard pressure"
    );
    // Both observed process use (other loaded models) and outstanding
    // reservations reduce this load's envelope. Never count reclaimable
    // filesystem pages as an additional copy of physical memory.
    let occupied = telemetry
        .current_usage_bytes
        .max(memory.active_bytes)
        .max(minimum_occupied)
        .saturating_add(telemetry.reserved_bytes);
    let device_ceiling = device_ceiling(physical, &memory);
    let budget = |watermark: usize| {
        device_ceiling
            .min(if watermark > 0 { watermark } else { physical })
            .saturating_sub(occupied)
            .min(limit.unwrap_or(usize::MAX))
    };
    Ok(match ceiling {
        BudgetCeiling::HardWatermark => AdmissionBudgets {
            now: budget(telemetry.hard_watermark_bytes),
            host_recovered: budget(governor.hard_watermark_without_host_limit(&telemetry)),
        },
        BudgetCeiling::ReservationTarget => AdmissionBudgets {
            now: budget(governor.reservation_target_for(&telemetry)),
            host_recovered: budget(governor.reservation_target_without_host_limit(&telemetry)),
        },
    })
}

/// One Flash load's admission inputs, re-planned against fresh telemetry.
pub(crate) struct FlashPlanRequest<'a> {
    pub path: &'a Path,
    pub batch: usize,
    pub cap: usize,
    pub chunk: usize,
    pub draft_bytes: u64,
    pub limit: Option<usize>,
    pub minimum_occupied: usize,
    pub active: &'a super::cache::ActiveKvOffloadConfig,
    pub ngram_table: Option<NgramTableMode>,
}

impl FlashPlanRequest<'_> {
    pub(super) fn inspect(&self, available: usize) -> Result<FlashPlan> {
        inspect_offload_on_demand(
            self.active.enabled,
            || ActivePagesConfig::for_memory(self.active.root.join("flash"), available as u64),
            |active_pages| {
                FlashPlan::inspect(
                    self.path,
                    available,
                    self.batch,
                    self.cap,
                    self.chunk,
                    self.draft_bytes,
                    active_pages,
                    self.ngram_table,
                )
            },
            FlashPlan::strength,
        )
    }

    pub(crate) fn admission(&self) -> FlashAdmission<'_> {
        FlashAdmission {
            request: self,
            wait: None,
        }
    }
}

/// A process that just exited keeps its pages until the kernel finishes tearing
/// it down: on M5 Max 128 GiB wired memory falls for 0.3-0.5 s after `waitpid`
/// returns, so an immediate successor sees a host that is only temporarily full.
pub(crate) const ADMISSION_POLL: Duration = Duration::from_millis(100);
const ADMISSION_DEADLINE: Duration = Duration::from_secs(30);
/// Reclaim that stops is no longer "temporary". A loadable, weaker plan
/// waits less than a load that would otherwise fail.
pub(crate) const ADMISSION_PATIENCE_REJECTED: Duration = Duration::from_secs(5);
const ADMISSION_PATIENCE_DEGRADED: Duration = Duration::from_millis(1500);
const ADMISSION_PROGRESS_BYTES: usize = 256 << 20;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WaitVerdict {
    Continue,
    Expired,
}

/// Bounded by a total deadline and by how long the budget may stop growing.
#[derive(Debug)]
pub(crate) struct RecoveryWait {
    started: Instant,
    last_progress: Instant,
    first_budget: usize,
    best_budget: usize,
}

impl RecoveryWait {
    pub(crate) fn new(budget: usize, now: Instant) -> Self {
        Self {
            started: now,
            last_progress: now,
            first_budget: budget,
            best_budget: budget,
        }
    }

    pub(crate) fn observe(
        &mut self,
        budget: usize,
        patience: Duration,
        now: Instant,
    ) -> WaitVerdict {
        if budget >= self.best_budget.saturating_add(ADMISSION_PROGRESS_BYTES) {
            self.best_budget = budget;
            self.last_progress = now;
        }
        if now - self.started >= ADMISSION_DEADLINE || now - self.last_progress >= patience {
            WaitVerdict::Expired
        } else {
            WaitVerdict::Continue
        }
    }
}

/// How one planning attempt relates to the budget after host recovery.
enum AdmissionAttempt<P> {
    Ready(P),
    /// Would fit once the host recovers. `degraded` is the weaker plan that
    /// fits right now, when Auto found one.
    HostShort {
        error: Option<anyhow::Error>,
        degraded: Option<P>,
    },
    Rejected(anyhow::Error),
}

fn classify_attempt<P>(
    budgets: AdmissionBudgets,
    inspect: impl Fn(usize) -> Result<P>,
    capability_rank: impl Fn(&P) -> u8,
) -> AdmissionAttempt<P> {
    match inspect(budgets.now) {
        Ok(plan) if budgets.host_recovered <= budgets.now => AdmissionAttempt::Ready(plan),
        Ok(plan) => match inspect(budgets.host_recovered) {
            // Auto would move experts to SSD, or Qwen4 would leave its M5
            // path, for this process's lifetime. A smaller SSD cache alone is
            // the normal state of a busy small Mac.
            Ok(better) if capability_rank(&better) > capability_rank(&plan) => {
                AdmissionAttempt::HostShort {
                    error: None,
                    degraded: Some(plan),
                }
            }
            _ => AdmissionAttempt::Ready(plan),
        },
        Err(error) => match inspect(budgets.host_recovered) {
            Ok(_) => AdmissionAttempt::HostShort {
                error: Some(error),
                degraded: None,
            },
            // Model errors and machines too small for this load do not recover.
            Err(_) => AdmissionAttempt::Rejected(error),
        },
    }
}

pub(crate) enum AdmissionStep {
    Done(Box<Result<FlashPlan>>),
    /// Temporarily short of host memory; poll again after this delay.
    Wait(Duration),
}

/// Admission that tolerates a host still reclaiming another process's memory.
/// Every poll re-plans against a fresh native sample, so nothing is admitted
/// beyond what the unchanged plan accepts. The caller owns sleeping, and thus
/// cancellation.
pub(crate) struct FlashAdmission<'a> {
    request: &'a FlashPlanRequest<'a>,
    wait: Option<RecoveryWait>,
}

impl FlashAdmission<'_> {
    pub(crate) fn poll(&mut self) -> AdmissionStep {
        let step = self.poll_plan();
        if let AdmissionStep::Done(result) = &step {
            if let Ok(plan) = result.as_ref() {
                if self.request.active.enabled {
                    tracing::info!(
                        pages_request_kv = plan.pages_request_kv(),
                        "KV offload enabled; paging request KV only when memory cannot hold it"
                    );
                }
            }
        }
        step
    }

    fn poll_plan(&mut self) -> AdmissionStep {
        let budgets = match admission_budgets(
            self.request.minimum_occupied,
            self.request.limit,
            BudgetCeiling::ReservationTarget,
        ) {
            Ok(budgets) => budgets,
            Err(error) => return AdmissionStep::Done(Box::new(Err(error))),
        };
        let attempt = classify_attempt(
            budgets,
            |available| self.request.inspect(available),
            |plan: &FlashPlan| plan.capability_rank(),
        );
        match attempt {
            AdmissionAttempt::Ready(plan) => {
                if let Some(wait) = &self.wait {
                    tracing::info!(
                        waited_ms = wait.started.elapsed().as_millis() as u64,
                        first_budget = wait.first_budget,
                        budget = budgets.now,
                        "Flash admission recovered with host memory"
                    );
                }
                AdmissionStep::Done(Box::new(Ok(plan)))
            }
            AdmissionAttempt::Rejected(error) => AdmissionStep::Done(Box::new(Err(error))),
            AdmissionAttempt::HostShort { error, degraded } => {
                let now = Instant::now();
                let patience = if degraded.is_some() {
                    ADMISSION_PATIENCE_DEGRADED
                } else {
                    ADMISSION_PATIENCE_REJECTED
                };
                let wait = self.wait.get_or_insert_with(|| {
                    tracing::info!(
                        budget = budgets.now,
                        budget_after_recovery = budgets.host_recovered,
                        "Flash admission waiting for host memory to recover"
                    );
                    RecoveryWait::new(budgets.now, now)
                });
                if wait.observe(budgets.now, patience, now) == WaitVerdict::Continue {
                    return AdmissionStep::Wait(ADMISSION_POLL);
                }
                let waited_ms = wait.started.elapsed().as_millis() as u64;
                match (degraded, error) {
                    (Some(plan), _) => {
                        tracing::warn!(
                            waited_ms,
                            budget = budgets.now,
                            budget_after_recovery = budgets.host_recovered,
                            "Flash host memory did not recover; using the plan that fits now"
                        );
                        AdmissionStep::Done(Box::new(Ok(plan)))
                    }
                    (None, Some(error)) => {
                        AdmissionStep::Done(Box::new(Err(error.context(format!(
                        "host memory did not recover within {waited_ms} ms (budget {} -> {} bytes)",
                        wait.first_budget, budgets.now
                    )))))
                    }
                    (None, None) => unreachable!("host-short attempts keep a plan or an error"),
                }
            }
        }
    }
}

/// Blocking admission for process startup, where SIGTERM is the cancellation.
pub fn plan_waiting_for_host_recovery(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft_bytes: u64,
    active: &super::cache::ActiveKvOffloadConfig,
    ngram_table: Option<NgramTableMode>,
) -> Result<FlashPlan> {
    let request = FlashPlanRequest {
        path,
        batch,
        cap,
        chunk,
        draft_bytes,
        limit: None,
        minimum_occupied: 0,
        active,
        ngram_table,
    };
    let mut admission = request.admission();
    loop {
        match admission.poll() {
            AdmissionStep::Done(result) => return *result,
            AdmissionStep::Wait(delay) => std::thread::sleep(delay),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_with_occupied(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft_bytes: u64,
    limit: Option<usize>,
    minimum_occupied: usize,
) -> Result<FlashPlan> {
    plan_with_active_occupied(
        path,
        batch,
        cap,
        chunk,
        draft_bytes,
        limit,
        minimum_occupied,
        &super::cache::ActiveKvOffloadConfig::disabled(),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_with_active_occupied(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft_bytes: u64,
    limit: Option<usize>,
    minimum_occupied: usize,
    active: &super::cache::ActiveKvOffloadConfig,
    ngram_table: Option<NgramTableMode>,
) -> Result<FlashPlan> {
    let available =
        admission_budgets(minimum_occupied, limit, BudgetCeiling::ReservationTarget)?.now;
    inspect_offload_on_demand(
        active.enabled,
        || ActivePagesConfig::for_memory(active.root.join("flash"), available as u64),
        |active_pages| {
            FlashPlan::inspect(
                path,
                available,
                batch,
                cap,
                chunk,
                draft_bytes,
                active_pages,
                ngram_table,
            )
        },
        FlashPlan::strength,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plan stands in as (paged, capability, sequences); it fits when its
    /// budget covers it.
    fn on_demand(
        enabled: bool,
        resident: Option<(u8, usize)>,
        paged: Option<(u8, usize)>,
    ) -> Result<(bool, u8, usize)> {
        inspect_offload_on_demand(
            enabled,
            || ActivePagesConfig::for_memory("unused".into(), 64 << 30),
            |active| {
                let fit = if active.is_some() { paged } else { resident };
                let (rank, sequences) = fit.ok_or_else(|| anyhow::anyhow!("does not fit"))?;
                Ok((active.is_some(), rank, sequences))
            },
            |&(_, rank, sequences)| (rank, sequences),
        )
    }

    #[test]
    fn kv_offload_pages_only_when_memory_cannot_hold_the_kv() {
        // Fits in memory as well as paged: no offload.
        assert_eq!(
            on_demand(true, Some((8, 4)), Some((8, 4))).unwrap(),
            (false, 8, 4)
        );
        // Holding KV would move experts to SSD or lower concurrency.
        assert_eq!(
            on_demand(true, Some((0, 4)), Some((8, 4))).unwrap(),
            (true, 8, 4)
        );
        assert_eq!(
            on_demand(true, Some((8, 2)), Some((8, 4))).unwrap(),
            (true, 8, 4)
        );
        // Only one of them fits.
        assert_eq!(on_demand(true, None, Some((8, 4))).unwrap(), (true, 8, 4));
        assert_eq!(on_demand(true, Some((8, 4)), None).unwrap(), (false, 8, 4));
        assert!(on_demand(true, None, None).is_err());
        // Offload disabled never pages.
        assert_eq!(
            on_demand(false, Some((0, 1)), Some((8, 4))).unwrap(),
            (false, 0, 1)
        );
        assert!(on_demand(false, None, Some((8, 4))).is_err());
    }

    fn budgets(now: usize, host_recovered: usize) -> AdmissionBudgets {
        AdmissionBudgets {
            now,
            host_recovered,
        }
    }

    // Plans are their residency rank: full needs 100 bytes, Auto falls back to SSD.
    fn strict(available: usize) -> Result<u8> {
        anyhow::ensure!(available >= 100, "needs 100, has {available}");
        Ok(1)
    }

    fn auto(available: usize) -> Result<u8> {
        Ok(u8::from(available >= 100))
    }

    fn state<P>(attempt: AdmissionAttempt<P>) -> &'static str {
        match attempt {
            AdmissionAttempt::Ready(_) => "ready",
            AdmissionAttempt::HostShort {
                degraded: Some(_), ..
            } => "degraded",
            AdmissionAttempt::HostShort { .. } => "short",
            AdmissionAttempt::Rejected(_) => "rejected",
        }
    }

    #[test]
    fn only_host_shortage_that_would_fit_after_recovery_can_wait() {
        let size = |p: &u8| *p;
        assert_eq!(
            state(classify_attempt(budgets(120, 120), strict, size)),
            "ready"
        );
        assert_eq!(
            state(classify_attempt(budgets(120, 200), strict, size)),
            "ready"
        );
        assert_eq!(
            state(classify_attempt(budgets(40, 120), strict, size)),
            "short"
        );
        // Too big for this machine: failing now must not turn into waiting.
        assert_eq!(
            state(classify_attempt(budgets(40, 80), strict, size)),
            "rejected"
        );
        // Model and config errors fail the same way under any budget.
        let broken = |_: usize| -> Result<u8> { anyhow::bail!("corrupt model") };
        assert_eq!(
            state(classify_attempt(budgets(40, 120), broken, size)),
            "rejected"
        );
    }

    #[test]
    fn auto_waits_before_settling_for_a_weaker_plan_but_never_for_a_small_machine() {
        let size = |p: &u8| *p;
        assert_eq!(
            state(classify_attempt(budgets(40, 120), auto, size)),
            "degraded"
        );
        assert_eq!(
            state(classify_attempt(budgets(120, 200), auto, size)),
            "ready"
        );
        // SSD either way once capacity itself is the limit.
        assert_eq!(
            state(classify_attempt(budgets(40, 80), auto, size)),
            "ready"
        );
    }

    #[test]
    fn recovery_wait_is_bounded_by_stalled_reclaim_and_by_the_deadline() {
        let start = Instant::now();
        let patience = ADMISSION_PATIENCE_REJECTED;
        let mut wait = RecoveryWait::new(1 << 30, start);
        assert_eq!(
            wait.observe(1 << 30, patience, start),
            WaitVerdict::Continue
        );
        assert_eq!(
            wait.observe(1 << 30, patience, start + patience),
            WaitVerdict::Expired,
            "a budget that stopped growing is not temporary"
        );

        // Growth below the progress threshold does not extend the wait.
        let mut wait = RecoveryWait::new(1 << 30, start);
        let noise = (1 << 30) + ADMISSION_PROGRESS_BYTES - 1;
        assert_eq!(
            wait.observe(noise, patience, start + patience),
            WaitVerdict::Expired
        );

        // Real progress extends it, but never past the deadline.
        let mut wait = RecoveryWait::new(1 << 30, start);
        let mut budget = 1usize << 30;
        let mut at = start;
        let step = Duration::from_secs(4);
        loop {
            at += step;
            budget += 1 << 30;
            if wait.observe(budget, patience, at) == WaitVerdict::Expired {
                break;
            }
        }
        assert!(at - start >= ADMISSION_DEADLINE);
        assert!(at - start < ADMISSION_DEADLINE + step);
    }
}
