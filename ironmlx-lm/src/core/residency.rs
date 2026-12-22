//! Weight residency: planning it before a load, and keeping it for weights a
//! model rebuilds after loading.
//!
//! Planning. Capacity planning before weights are materialized. The caller supplies
//! usable physical/process memory after system and other-model reservations.
//! A plan is not admission to an unadapted loader: the model must implement
//! bounded paging and provide its minimum complete expert working set.
//!
//! Rebuilt weights. The server pins a model's checkpoint tensors resident when its load
//! decides so (`ironmlx_runtime::core::resident_weights`). A layer that
//! later replaces some of them with a layout of its own (a fused gate/up
//! built on the first forward) frees the originals, and their pins end with
//! them; [`carry_pin`] moves the pin to the replacement.
use anyhow::{anyhow, ensure, Result};
use mlx::Array;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertResidency {
    Auto,
    Full,
    Ssd,
}

/// A valid load cannot fit in the available RAM. Invalid geometry, cache
/// configuration, disk quota and arithmetic errors must not trigger a retry.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct InsufficientMemory(pub String);

#[derive(Clone, Debug)]
pub struct ResidencyRequest {
    pub mode: ExpertResidency,
    pub usable_bytes: u64,
    /// The most weights the plan may hold: fixed and expert weights, their
    /// caches and the draft. Request state and temporary work are bounded by
    /// `usable_bytes` alone.
    pub weight_limit_bytes: Option<u64>,
    /// Non-expert resident weights, excluding optional unloaded vision weights.
    pub fixed_weight_bytes: u64,
    pub expert_weight_bytes: u64,
    /// Zero means expert paging is not implemented/qualified for this model.
    pub minimum_expert_bytes: u64,
    /// Bounds the SSD-mode hot cache; None uses the remaining model budget.
    pub expert_cache_limit_bytes: Option<u64>,
    pub ple_cache_bytes: u64,
    pub draft_bytes: u64,
    /// Concurrent sequences the user asked for.
    pub sequences: usize,
    /// KV, recurrent and other request state each sequence reserves.
    pub sequence_bytes: u64,
    /// Includes prefill activations, packed-layout padding, staging buffers,
    /// simultaneous GPU/ANE buffers and in-flight loads retained by execution.
    pub temporary_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ResidencyPlan {
    pub mode: ExpertResidency,
    pub non_expert_bytes: u64,
    pub resident_expert_bytes: u64,
    pub peak_bytes: u64,
    pub usable_bytes: u64,
    /// The part of `peak_bytes` that is weights, and what the plan was
    /// allowed of it.
    pub weight_bytes: u64,
    pub weight_limit_bytes: Option<u64>,
    /// Concurrent sequences the plan reserves for: the requested count, or
    /// fewer when that is what keeps the experts resident.
    pub sequences: usize,
    pub requested_sequences: usize,
}

/// A load that runs fewer concurrent sequences than asked so its experts stay
/// resident instead of moving to SSD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SequenceLimitReport {
    pub requested: usize,
    pub effective: usize,
}

impl ResidencyPlan {
    /// Room the plan leaves for more weights.
    pub fn weight_headroom_bytes(&self) -> u64 {
        let weights = self
            .weight_limit_bytes
            .unwrap_or(u64::MAX)
            .saturating_sub(self.weight_bytes);
        self.usable_bytes
            .saturating_sub(self.peak_bytes)
            .min(weights)
    }

    /// Logs a lowered concurrency once, when the model is built from this plan.
    pub fn warn_sequence_limit(&self) {
        if let Some(limit) = self.sequence_limit() {
            tracing::warn!(
                requested = limit.requested,
                effective = limit.effective,
                "Concurrent requests lowered so the experts stay in memory instead of on SSD"
            );
        }
    }

    /// The report when this plan lowered the requested concurrency.
    pub fn sequence_limit(&self) -> Option<SequenceLimitReport> {
        (self.sequences < self.requested_sequences).then_some(SequenceLimitReport {
            requested: self.requested_sequences,
            effective: self.sequences,
        })
    }
}

impl ResidencyRequest {
    /// Plans expert residency. Full residency keeps every expert in memory; when
    /// the requested concurrency's request state would push the experts out,
    /// it lowers concurrency to the most sequences that still fit beside them.
    /// SSD paging serves the requested concurrency, and Auto takes it only when
    /// even one sequence cannot run beside resident experts.
    pub fn plan(&self) -> Result<ResidencyPlan> {
        ensure!(
            self.sequences > 0,
            "residency plan needs at least one sequence"
        );
        let non_expert_weights = [
            self.fixed_weight_bytes,
            self.ple_cache_bytes,
            self.draft_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |n, bytes| n.checked_add(bytes))
        .ok_or_else(|| anyhow!("non-expert memory budget overflow"))?;
        let shared = non_expert_weights
            .checked_add(self.temporary_bytes)
            .ok_or_else(|| anyhow!("non-expert memory budget overflow"))?;
        let weight_limit = self.weight_limit_bytes.unwrap_or(u64::MAX);
        ensure!(
            non_expert_weights <= weight_limit,
            InsufficientMemory(format!(
                "non-expert weights require {non_expert_weights} bytes, the weight limit leaves {weight_limit}"
            ))
        );
        let expert_weight_room = weight_limit - non_expert_weights;
        let non_expert_for = |sequences: usize| {
            (sequences as u64)
                .checked_mul(self.sequence_bytes)
                .and_then(|state| shared.checked_add(state))
                .ok_or_else(|| anyhow!("non-expert memory budget overflow"))
        };
        let non_expert = non_expert_for(self.sequences)?;
        let room = self
            .usable_bytes
            .checked_sub(shared.saturating_add(self.expert_weight_bytes))
            .filter(|_| self.expert_weight_bytes <= expert_weight_room);
        let full_sequences = match (self.mode, room) {
            (ExpertResidency::Ssd, _) | (_, None) => 0,
            (_, Some(_)) if self.sequence_bytes == 0 => self.sequences,
            (_, Some(room)) => usize::try_from(room / self.sequence_bytes)
                .unwrap_or(usize::MAX)
                .min(self.sequences),
        };
        if full_sequences > 0 {
            let non_expert = non_expert_for(full_sequences)?;
            return Ok(ResidencyPlan {
                mode: ExpertResidency::Full,
                non_expert_bytes: non_expert,
                resident_expert_bytes: self.expert_weight_bytes,
                peak_bytes: non_expert + self.expert_weight_bytes,
                usable_bytes: self.usable_bytes,
                weight_bytes: non_expert_weights + self.expert_weight_bytes,
                weight_limit_bytes: self.weight_limit_bytes,
                sequences: full_sequences,
                requested_sequences: self.sequences,
            });
        }
        if self.mode == ExpertResidency::Full {
            let available = self
                .usable_bytes
                .saturating_sub(non_expert_for(1)?)
                .min(expert_weight_room);
            return Err(InsufficientMemory(format!(
                "full expert residency requires {} bytes, remaining budget with one sequence is {available}",
                self.expert_weight_bytes
            )).into());
        }
        ensure!(
            non_expert <= self.usable_bytes,
            InsufficientMemory(format!(
                "non-expert working set requires {non_expert} bytes, usable budget is {}",
                self.usable_bytes
            ))
        );
        let available = (self.usable_bytes - non_expert).min(expert_weight_room);
        ensure!(
            self.expert_weight_bytes > 0 && self.minimum_expert_bytes > 0,
            "SSD expert residency requires an adapted MoE model and a known minimum working set"
        );
        ensure!(
            self.minimum_expert_bytes <= self.expert_weight_bytes,
            "minimum expert working set exceeds all expert weights"
        );
        let cache = self
            .expert_cache_limit_bytes
            .unwrap_or(available)
            .min(available)
            .min(self.expert_weight_bytes);
        if cache < self.minimum_expert_bytes {
            let message = format!(
                "expert cache budget {cache} is below the minimum working set {}",
                self.minimum_expert_bytes
            );
            ensure!(
                self.expert_cache_limit_bytes
                    .is_none_or(|limit| limit >= self.minimum_expert_bytes),
                message
            );
            return Err(InsufficientMemory(message).into());
        }
        Ok(ResidencyPlan {
            mode: ExpertResidency::Ssd,
            non_expert_bytes: non_expert,
            resident_expert_bytes: cache,
            peak_bytes: non_expert + cache,
            usable_bytes: self.usable_bytes,
            weight_bytes: non_expert_weights + cache,
            weight_limit_bytes: self.weight_limit_bytes,
            sequences: self.sequences,
            requested_sequences: self.sequences,
        })
    }
}

/// `--resident-weights`: the user's switch, which every model's residency
/// follows, whatever mechanism the model keeps its weights resident with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidentWeightsMode {
    /// Resident when the model's own rule finds the weights fit.
    #[default]
    Auto,
    /// Resident whatever their size.
    On,
    Off,
}

impl std::str::FromStr for ResidentWeightsMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            other => Err(format!("invalid value {other:?}: expected auto, on or off")),
        }
    }
}

/// How a model holds its n-gram embedding table: in memory, or read from the
/// checkpoint on demand. The user chooses; a resident request that does not
/// fit falls back to streaming for that load and says why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NgramTableMode {
    Resident,
    Stream,
}

/// The id under which a model reports its n-gram table as a
/// [`ResidentComponentOption`].
pub const NGRAM_TABLE_COMPONENT_ID: &str = "ngram_table";

impl NgramTableMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Stream => "stream",
        }
    }

    /// The choice offered before the user picks one: resident when the table
    /// is at most a fifth of the machine's memory. 0 RAM means unknown.
    pub fn default_for(table_bytes: u64, physical_ram_bytes: u64) -> Self {
        if table_bytes.saturating_mul(5) <= physical_ram_bytes {
            Self::Resident
        } else {
            Self::Stream
        }
    }
}

impl std::str::FromStr for NgramTableMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "resident" => Ok(Self::Resident),
            "stream" => Ok(Self::Stream),
            other => Err(format!(
                "invalid value {other:?}: expected resident or stream"
            )),
        }
    }
}

/// A part of a model's weights the user may keep in memory or read on
/// demand, as the model reports it before a load: `id` names the load
/// option (`ngram_table`), `bytes` its size and `default` the mode a load
/// uses when the user has not chosen one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ResidentComponentOption {
    pub id: &'static str,
    pub bytes: u64,
    pub default: NgramTableMode,
}

/// What one load decided for the n-gram table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct NgramTableReport {
    pub requested: NgramTableMode,
    pub mode: NgramTableMode,
    pub table_bytes: u64,
    /// Set when a resident request did not fit: the memory left for the
    /// table after everything this load keeps ahead of it.
    pub available_bytes: Option<u64>,
}

impl NgramTableReport {
    /// A resident request this load had to stream instead.
    pub fn fell_back(&self) -> bool {
        self.requested == NgramTableMode::Resident && self.mode == NgramTableMode::Stream
    }
}

/// How a model stores its attention keys and values while serving. The user
/// chooses for a model that offers more than BF16.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KvPrecision {
    Bf16,
    /// Packed 8-bit rows, about half the memory.
    Int8,
}

impl KvPrecision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        }
    }
}

impl std::str::FromStr for KvPrecision {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "bf16" => Ok(Self::Bf16),
            "int8" => Ok(Self::Int8),
            other => Err(format!("invalid value {other:?}: expected bf16 or int8")),
        }
    }
}

/// The K/V precisions a model offers before a load, and the one a load uses
/// when the user has not chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct KvPrecisionOption {
    pub options: &'static [KvPrecision],
    pub default: KvPrecision,
}

/// What one load decided for the K/V precision: histories paged to the SSD
/// keep BF16 whatever was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct KvPrecisionReport {
    pub requested: KvPrecision,
    pub mode: KvPrecision,
}

/// What was decided for one model's weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidentDecision {
    Resident,
    /// `--resident-weights off`.
    Off,
    /// `auto`, and the weights do not fit beside what is already resident.
    TooLarge,
    /// The request to MLX failed; the weights are not resident.
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ResidentModel {
    pub decision: ResidentDecision,
    pub weight_bytes: usize,
    /// Bytes this load made resident. Smaller than `weight_bytes` when the
    /// model keeps part of its weights in buffers of its own.
    pub resident_bytes: usize,
}

/// Everything the process keeps resident, the one ledger every model's
/// decision counts against: weights pinned
/// ([`mlx::memory::pin_resident`]) plus weight leases
/// ([`mlx::memory::WeightResidency`]).
pub fn resident_ledger_bytes() -> usize {
    mlx::memory::pinned_bytes().saturating_add(mlx::memory::weight_residency_stats().reserved_bytes)
}

/// Unpin `replaced`, which the caller is about to drop, and pin
/// `replacement` when any of `replaced` was pinned: the replacement keeps
/// the residency the load decided for the originals. Returns the bytes newly
/// pinned. Best effort: an MLX error leaves the replacement unpinned.
pub fn carry_pin(replaced: &[&Array], replacement: &[&Array]) -> usize {
    let was_pinned = match mlx::memory::unpin_resident(replaced) {
        Ok(bytes) => bytes > 0,
        Err(error) => {
            tracing::warn!(%error, "weight residency not carried to rebuilt layout");
            return 0;
        }
    };
    if !was_pinned {
        return 0;
    }
    match mlx::memory::pin_resident(replacement) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!(%error, "rebuilt weight layout not made resident");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;
    fn request() -> ResidencyRequest {
        ResidencyRequest {
            mode: ExpertResidency::Auto,
            usable_bytes: 56 * GIB,
            weight_limit_bytes: None,
            fixed_weight_bytes: 4 * GIB,
            expert_weight_bytes: 70 * GIB,
            minimum_expert_bytes: 2 * GIB,
            expert_cache_limit_bytes: Some(24 * GIB),
            ple_cache_bytes: GIB,
            draft_bytes: 2 * GIB,
            sequences: 4,
            sequence_bytes: 2 * GIB,
            temporary_bytes: 3 * GIB,
        }
    }
    #[test]
    fn a_weight_limit_bounds_weights_and_not_request_state() {
        // 7 GiB of other weights, 70 of experts, 3 temporary, 4 x 2 of state.
        let mut r = request();
        r.usable_bytes = 100 * GIB;
        r.weight_limit_bytes = Some(77 * GIB);
        let p = r.plan().unwrap();
        assert_eq!(p.mode, ExpertResidency::Full);
        assert_eq!((p.weight_bytes, p.peak_bytes), (77 * GIB, 88 * GIB));
        // Room in memory, none for weights.
        assert_eq!(p.weight_headroom_bytes(), 0);
        // One GiB less pages the experts, within the limit.
        r.weight_limit_bytes = Some(76 * GIB);
        r.expert_cache_limit_bytes = None;
        let p = r.plan().unwrap();
        assert_eq!(p.mode, ExpertResidency::Ssd);
        assert_eq!(p.weight_bytes, 76 * GIB);
        r.weight_limit_bytes = Some(6 * GIB);
        assert!(r.plan().unwrap_err().is::<InsufficientMemory>());
    }
    #[test]
    fn full_residency_lowers_concurrency_before_auto_moves_experts_to_ssd() {
        // 10 GiB shared and 70 GiB of experts leave 5 GiB: two 2 GiB sequences.
        let mut r = request();
        r.usable_bytes = 85 * GIB;
        let p = r.plan().unwrap();
        assert_eq!(p.mode, ExpertResidency::Full);
        assert_eq!((p.sequences, p.requested_sequences), (2, 4));
        assert_eq!(p.peak_bytes, 84 * GIB);
        assert_eq!(
            p.sequence_limit(),
            Some(SequenceLimitReport {
                requested: 4,
                effective: 2
            })
        );
        r.mode = ExpertResidency::Full;
        assert_eq!(r.plan().unwrap().sequences, 2);
        // SSD paging keeps the requested concurrency.
        r.mode = ExpertResidency::Ssd;
        let p = r.plan().unwrap();
        assert_eq!(
            (p.mode, p.sequences, p.sequence_limit()),
            (ExpertResidency::Ssd, 4, None)
        );
        // Not even one sequence beside resident experts: Auto pages them.
        r.mode = ExpertResidency::Auto;
        r.usable_bytes = 81 * GIB;
        let p = r.plan().unwrap();
        assert_eq!((p.mode, p.sequences), (ExpertResidency::Ssd, 4));
        r.mode = ExpertResidency::Full;
        assert!(r.plan().is_err());
        // Room for all of them reports no limit.
        r.mode = ExpertResidency::Auto;
        r.usable_bytes = 100 * GIB;
        assert_eq!(r.plan().unwrap().sequence_limit(), None);
    }
    #[test]
    fn auto_uses_a_bounded_expert_cache_when_all_weights_do_not_fit() {
        let plan = request().plan().unwrap();
        assert_eq!(plan.mode, ExpertResidency::Ssd);
        assert_eq!(plan.non_expert_bytes, 18 * GIB);
        assert_eq!(plan.resident_expert_bytes, 24 * GIB);
        assert_eq!(plan.peak_bytes, 42 * GIB);
    }
    #[test]
    fn auto_prefers_full_residency_when_the_complete_plan_fits() {
        let mut r = request();
        r.usable_bytes = 100 * GIB;
        let p = r.plan().unwrap();
        assert_eq!(p.mode, ExpertResidency::Full);
        assert_eq!(p.peak_bytes, 88 * GIB);
        r.mode = ExpertResidency::Ssd;
        assert_eq!(r.plan().unwrap().resident_expert_bytes, 24 * GIB);
    }
    #[test]
    fn rejects_an_unadapted_dense_or_moe_paging_fallback() {
        let mut r = request();
        r.minimum_expert_bytes = 0;
        assert!(r.plan().is_err());
        r.expert_weight_bytes = 0;
        r.mode = ExpertResidency::Ssd;
        assert!(r.plan().is_err());
        r.mode = ExpertResidency::Auto;
        r.fixed_weight_bytes = 100 * GIB;
        assert!(r.plan().is_err());
    }
    #[test]
    fn rejects_insufficient_fixed_minimum_and_full_resident_budgets() {
        let mut r = request();
        r.mode = ExpertResidency::Full;
        assert!(r.plan().is_err());
        r.mode = ExpertResidency::Ssd;
        r.expert_cache_limit_bytes = Some(GIB);
        assert!(r.plan().is_err());
        r.expert_cache_limit_bytes = None;
        r.usable_bytes = 19 * GIB;
        assert!(r.plan().is_err());
        r.usable_bytes = 17 * GIB;
        assert!(r.plan().is_err());
    }
    #[test]
    fn rejects_overflow_and_clamps_cache_to_real_weights_and_available_memory() {
        let mut r = request();
        r.fixed_weight_bytes = u64::MAX;
        assert!(r.plan().is_err());
        let mut r = request();
        r.expert_cache_limit_bytes = None;
        assert_eq!(r.plan().unwrap().peak_bytes, r.usable_bytes);
        r.mode = ExpertResidency::Ssd;
        r.usable_bytes = 100 * GIB;
        assert_eq!(
            r.plan().unwrap().resident_expert_bytes,
            r.expert_weight_bytes
        );
    }
}
