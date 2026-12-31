//! Flash load admission shared by the native App engine and CLI entrypoints.
use super::runtime_config::{EnginePoolMemoryLimits, MemoryDemand, MemoryLimitExceeded};
use anyhow::Result;
use ironmlx_lm::core::active_pages::ActivePagesConfig;
use ironmlx_lm::core::loader::Loader;
use ironmlx_lm::core::residency::{
    KvPrecision, KvPrecisionOption, KvPrecisionReport, NgramTableMode,
};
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

/// The K/V precisions the model at `path` offers its user, if it has more
/// than one, from its config only.
pub fn kv_precision_option(path: &Path) -> Result<Option<KvPrecisionOption>> {
    if !path.join("config.json").is_file() {
        return Ok(None);
    }
    Ok(match read_model_type(path)?.as_str() {
        "qwen4_moe" => Some(qwen4_moe::load_plan::kv_precision_option()),
        _ => None,
    })
}

/// What the user chose for one load's storage; a field left `None` takes the
/// model's own default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageChoices {
    pub ngram_table: Option<NgramTableMode>,
    pub kv_precision: Option<KvPrecision>,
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
        storage: StorageChoices,
        weight_limit: Option<usize>,
    ) -> Result<Self> {
        let available = available as u64;
        let weight_limit = weight_limit.map(|bytes| bytes as u64);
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
                request.weight_limit_bytes = weight_limit;
                request.ngram_table = storage.ngram_table;
                request.kv_precision = storage.kv_precision;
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
                request.weight_limit_bytes = weight_limit;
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

    /// The weights of [`Self::peak_bytes`]: what the model limit counts.
    pub fn weight_bytes(&self) -> u64 {
        self.residency().weight_bytes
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

    /// What this plan decided for the K/V precision, if the model offers one.
    pub fn kv_precision(&self) -> Option<KvPrecisionReport> {
        match self {
            Self::FlashNext(_) => None,
            Self::Qwen4(plan) => Some(plan.kv_precision),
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

    /// Whether this plan differs from `other` at most in how much it caches.
    pub(super) fn keeps_capability_of(&self, other: &Self) -> bool {
        self.strength() >= other.strength()
            && (other.pages_request_kv() || !self.pages_request_kv())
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
    weight_limit: Option<usize>,
) -> Result<FlashPlan> {
    plan_with_occupied(path, batch, cap, chunk, draft_bytes, weight_limit, 0)
}

/// Memory next to loaded Flash engines, whose plans may not have
/// materialized yet: they count in full.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemoryBeside {
    pub occupied: usize,
    /// What the machine still admits, whatever limits the launch set.
    pub machine_room: usize,
}

pub(crate) fn memory_beside(planned_occupied: usize) -> Result<MemoryBeside> {
    let budgets = admission_budgets(planned_occupied, None, BudgetCeiling::HardWatermark)?;
    Ok(MemoryBeside {
        occupied: budgets.occupied,
        machine_room: budgets.now,
    })
}

/// What a load may plan for: `ceiling` and the launch's `total_limit` bound
/// everything in memory together, so what is already `occupied` comes off
/// them. The model limit bounds weights alone and goes to the planner.
fn budget_under(ceiling: usize, total_limit: Option<usize>, occupied: usize) -> usize {
    ceiling
        .min(total_limit.unwrap_or(usize::MAX))
        .saturating_sub(occupied)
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
    occupied: usize,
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
pub(super) fn machine_budget(total_limit: Option<usize>) -> usize {
    let physical = super::memory_budget::system_total_ram_bytes();
    let governor = super::process_memory::global_process_memory_governor();
    let telemetry = governor.refresh_process();
    device_ceiling(physical, &mlx::memory::snapshot())
        .min(governor.reservation_target_without_host_limit(&telemetry))
        .min(total_limit.unwrap_or(usize::MAX))
}

/// Bytes a load keeps free for a DFlash2 drafter beside a Flash target.
pub const DFLASH2_DRAFT_RESERVE_BYTES: u64 = 1536 << 20;

/// The draft weights a load holds beside its model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftWeights {
    None,
    /// The MTP head in the model's own checkpoint.
    EmbeddedMtp,
    /// A DFlash2 drafter, within [`DFLASH2_DRAFT_RESERVE_BYTES`].
    DFlash2,
}

/// The context a load of the model at `path` serves when neither the load
/// nor the launch sets one, chosen by the model's own planner for this
/// machine from the load's scheduler default `cap`; `None` keeps `cap`.
#[allow(clippy::too_many_arguments)]
pub fn default_context_cap(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft: DraftWeights,
    weight_limit: Option<usize>,
    total_limit: Option<usize>,
    storage: StorageChoices,
) -> Result<Option<usize>> {
    Ok(match read_model_type(path)?.as_str() {
        "qwen4_moe" => {
            let draft_bytes = match draft {
                DraftWeights::None => 0,
                DraftWeights::EmbeddedMtp => qwen4_moe::mtp::embedded_weight_bytes(path)?,
                DraftWeights::DFlash2 => DFLASH2_DRAFT_RESERVE_BYTES,
            };
            let mut request = qwen4_moe::load_plan::Qwen4LoadRequest::new(
                machine_budget(total_limit) as u64,
                batch,
                cap,
                chunk,
                draft_bytes,
            );
            request.ngram_table = storage.ngram_table;
            request.kv_precision = storage.kv_precision;
            request.weight_limit_bytes = weight_limit.map(|bytes| bytes as u64);
            request.physical_ram_bytes = super::memory_budget::system_total_ram_bytes() as u64;
            Some(qwen4_moe::load_plan::default_context_cap(
                path,
                &request.with_environment()?,
            )?)
        }
        _ => None,
    })
}

/// The admission window a load of the model at `path` serves with when
/// neither the launch nor a scheduler profile sets one; `None` keeps the
/// scheduler's default.
pub fn default_admission_deadline_ms(path: &Path) -> Result<Option<u64>> {
    Ok(match read_model_type(path)?.as_str() {
        // Its requests that arrive together prefill no slower one behind
        // another than in one batch, and a request alone otherwise waits the
        // window out before its prefill starts.
        "qwen4_moe" => Some(0),
        _ => None,
    })
}

fn admission_budgets(
    minimum_occupied: usize,
    total_limit: Option<usize>,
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
        budget_under(
            device_ceiling.min(if watermark > 0 { watermark } else { physical }),
            total_limit,
            occupied,
        )
    };
    Ok(match ceiling {
        BudgetCeiling::HardWatermark => AdmissionBudgets {
            occupied,
            now: budget(telemetry.hard_watermark_bytes),
            host_recovered: budget(governor.hard_watermark_without_host_limit(&telemetry)),
        },
        BudgetCeiling::ReservationTarget => AdmissionBudgets {
            occupied,
            now: budget(governor.reservation_target_for(&telemetry)),
            host_recovered: budget(governor.reservation_target_without_host_limit(&telemetry)),
        },
    })
}

/// `plan(total limit, weight limit)` with the refusing limit lifted.
fn past_refusing_limit<T>(
    total: Option<usize>,
    weights: Option<usize>,
    plan: impl Fn(Option<usize>, Option<usize>) -> Result<T>,
) -> Result<T> {
    if total.is_some() && weights.is_some() {
        if let Ok(found) = plan(None, weights).or_else(|_| plan(total, None)) {
            return Ok(found);
        }
    }
    plan(None, None)
}

/// One Flash load's admission inputs, re-planned against fresh telemetry.
pub(crate) struct FlashPlanRequest<'a> {
    pub path: &'a Path,
    pub batch: usize,
    pub cap: usize,
    pub chunk: usize,
    pub draft_bytes: u64,
    /// The most weights this load may hold.
    pub weight_limit: Option<usize>,
    /// The most everything in memory may take together with this load.
    pub total_limit: Option<usize>,
    pub minimum_occupied: usize,
    pub active: &'a super::cache::ActiveKvOffloadConfig,
    pub storage: StorageChoices,
}

impl FlashPlanRequest<'_> {
    pub(super) fn inspect(&self, available: usize) -> Result<FlashPlan> {
        self.inspect_under(available, self.weight_limit)
    }

    pub(super) fn inspect_under(
        &self,
        available: usize,
        weight_limit: Option<usize>,
    ) -> Result<FlashPlan> {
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
                    self.storage,
                    weight_limit,
                )
            },
            FlashPlan::strength,
        )
    }

    /// The plan a load that its launch's limits refuse would take without the
    /// limit that refuses it: one that exceeds that limit and keeps to the
    /// other, or, when both refuse it, one that keeps to neither.
    pub(crate) fn inspect_past_refusing_limit(&self) -> Result<FlashPlan> {
        past_refusing_limit(self.total_limit, self.weight_limit, |total, weights| {
            let budget = admission_budgets(
                self.minimum_occupied,
                total,
                BudgetCeiling::ReservationTarget,
            )?;
            self.inspect_under(budget.now, weights)
        })
    }

    /// Why a launch found no plan: the limit that refuses it, or `error` when
    /// the limits are not the reason.
    fn refusing_limit(&self, error: anyhow::Error) -> anyhow::Error {
        let limits = EnginePoolMemoryLimits {
            total_memory_limit_bytes: self.total_limit,
            model_memory_limit_bytes: self.weight_limit,
        };
        if limits == EnginePoolMemoryLimits::default() {
            return error;
        }
        let Ok(plan) = self.inspect_past_refusing_limit() else {
            return error;
        };
        let model_id = self.path.display().to_string();
        let demand = |bytes: u64| MemoryDemand {
            needed_bytes: bytes as usize,
            in_use_bytes: 0,
            adaptive: true,
        };
        let refused = limits
            .check_model_memory_limit(&model_id, demand(plan.weight_bytes()))
            .and_then(|()| limits.check_total_memory_limit(&model_id, demand(plan.peak_bytes())));
        match refused.map_err(anyhow::Error::downcast::<MemoryLimitExceeded>) {
            Err(Ok(refused)) => {
                let message = refused.startup_message();
                anyhow::Error::new(refused).context(message)
            }
            _ => error,
        }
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
            self.request.total_limit,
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
/// The plan stays under the launch's limits: `weight_limit` for the model's
/// weights, and `total_limit` for everything in memory.
#[allow(clippy::too_many_arguments)]
pub fn plan_waiting_for_host_recovery(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft_bytes: u64,
    weight_limit: Option<usize>,
    total_limit: Option<usize>,
    active: &super::cache::ActiveKvOffloadConfig,
    storage: StorageChoices,
) -> Result<FlashPlan> {
    let request = FlashPlanRequest {
        path,
        batch,
        cap,
        chunk,
        draft_bytes,
        weight_limit,
        total_limit,
        minimum_occupied: 0,
        active,
        storage,
    };
    let mut admission = request.admission();
    loop {
        match admission.poll() {
            AdmissionStep::Done(result) => {
                return result.map_err(|error| request.refusing_limit(error))
            }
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
    weight_limit: Option<usize>,
    minimum_occupied: usize,
) -> Result<FlashPlan> {
    plan_with_active_occupied(
        path,
        batch,
        cap,
        chunk,
        draft_bytes,
        weight_limit,
        None,
        minimum_occupied,
        &super::cache::ActiveKvOffloadConfig::disabled(),
        StorageChoices::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn plan_with_active_occupied(
    path: &Path,
    batch: usize,
    cap: usize,
    chunk: usize,
    draft_bytes: u64,
    weight_limit: Option<usize>,
    total_limit: Option<usize>,
    minimum_occupied: usize,
    active: &super::cache::ActiveKvOffloadConfig,
    storage: StorageChoices,
) -> Result<FlashPlan> {
    let available = admission_budgets(
        minimum_occupied,
        total_limit,
        BudgetCeiling::ReservationTarget,
    )?
    .now;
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
                storage,
                weight_limit,
            )
        },
        FlashPlan::strength,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kv_precision_choice_follows_the_architecture() {
        let root = std::env::temp_dir().join(format!("ironmlx-kv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let option = |model_type: &str| {
            let config = serde_json::json!({ "model_type": model_type });
            std::fs::write(root.join("config.json"), config.to_string()).unwrap();
            kv_precision_option(&root).unwrap()
        };
        let qwen4 = option("qwen4_moe").unwrap();
        assert_eq!(
            serde_json::to_value(qwen4).unwrap(),
            serde_json::json!({"options": ["bf16", "int8"], "default": "int8"})
        );
        assert!(option("qwen3_5").is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_total_limit_counts_what_is_occupied() {
        const G: usize = 1 << 30;
        // Nothing set: the machine less what is occupied.
        assert_eq!(budget_under(100 * G, None, 30 * G), 70 * G);
        // The total limit replaces the machine's ceiling where it is lower.
        assert_eq!(budget_under(100 * G, Some(60 * G), 30 * G), 30 * G);
        assert_eq!(budget_under(100 * G, Some(120 * G), 30 * G), 70 * G);
        // A limit already used up leaves nothing, not a wrapped budget.
        assert_eq!(budget_under(100 * G, Some(20 * G), 30 * G), 0);
    }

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
            occupied: 0,
            now,
            host_recovered,
        }
    }

    #[test]
    fn a_refused_load_is_measured_past_the_limit_that_refuses_it() {
        // Needs 50 in all, of which 10 are weights, and takes 90 and 40 if it may.
        let plan = |total: Option<usize>, weights: Option<usize>| {
            anyhow::ensure!(total.unwrap_or(100) >= 50 && weights.unwrap_or(100) >= 10);
            Ok((total.unwrap_or(100).min(90), weights.unwrap_or(100).min(40)))
        };
        // The total limit refuses it; the model limit, which also binds, does not.
        assert_eq!(
            past_refusing_limit(Some(45), Some(20), plan).unwrap(),
            (90, 20)
        );
        assert_eq!(
            past_refusing_limit(Some(60), Some(5), plan).unwrap(),
            (60, 40)
        );
        assert_eq!(
            past_refusing_limit(Some(45), Some(5), plan).unwrap(),
            (90, 40)
        );
        assert_eq!(past_refusing_limit(Some(45), None, plan).unwrap(), (90, 40));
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
