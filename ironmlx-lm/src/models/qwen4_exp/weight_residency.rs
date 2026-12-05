//! Explicit residency of full Flash text weights, independent of process KV.
use crate::core::residency::{
    resident_ledger_bytes, ResidentDecision, ResidentModel, ResidentWeightsMode,
};
use crate::core::Loader;
use anyhow::{Context, Result};

/// The rule `auto` follows for the text-weight lease. A lease is withdrawn
/// under memory pressure (by the system's pressure events and by the
/// process memory governor), so unlike a hard pin it cannot starve the rest
/// of the machine: the only bound is that everything resident must fit the
/// device's recommended working set. Whether the weights fit in memory at
/// all the load plan has already decided: `full` means it kept every expert
/// resident.
fn decide(
    mode: ResidentWeightsMode,
    weight_bytes: usize,
    already_resident_bytes: usize,
    max_recommended_bytes: usize,
) -> ResidentDecision {
    match mode {
        ResidentWeightsMode::Off => ResidentDecision::Off,
        ResidentWeightsMode::On => ResidentDecision::Resident,
        ResidentWeightsMode::Auto
            if max_recommended_bytes > 0
                && already_resident_bytes.saturating_add(weight_bytes) <= max_recommended_bytes =>
        {
            ResidentDecision::Resident
        }
        ResidentWeightsMode::Auto => ResidentDecision::TooLarge,
    }
}

fn text_weight(key: &str) -> bool {
    [
        "model.layers.",
        "model.embed_tokens.",
        "model.hyper_connection_mixer.",
        "lm_head.",
    ]
    .iter()
    .any(|prefix| key.starts_with(prefix))
        && !key.contains(".ngram_embedding.")
        && !key.contains(".mtp.")
}

/// The lease for the text weights, and what was decided for them; neither
/// while experts are paged from SSD (`full` false): the paged buffers are
/// swapped under the paging budget, which a lease would contend with.
pub(super) fn prepare(
    loader: &Loader,
    full: bool,
    mode: ResidentWeightsMode,
) -> Result<(Option<mlx::memory::WeightResidency>, Option<ResidentModel>)> {
    if !full {
        return Ok((None, None));
    }
    // Allow allocator/page alignment, while bounding
    // the request to the loaded text inventory, not process active memory.
    let weights: Vec<_> = loader
        .keys()
        .filter(|key| text_weight(key))
        .filter_map(|key| loader.tensor_opt(key))
        .collect();
    let budget = weights
        .iter()
        .try_fold(64usize << 20, |bytes, a| {
            a.size()
                .checked_mul(a.dtype().byte_size())
                .and_then(|n| bytes.checked_add(n))
        })
        .context("Flash weight residency size overflow")?;
    let max_recommended_bytes = mlx::memory::snapshot().max_recommended_bytes.unwrap_or(0);
    let already_resident_bytes = resident_ledger_bytes();
    let decision = decide(mode, budget, already_resident_bytes, max_recommended_bytes);
    let report = |decision, resident_bytes| ResidentModel {
        decision,
        weight_bytes: budget,
        resident_bytes,
    };
    if decision != ResidentDecision::Resident {
        tracing::info!(
            ?mode,
            ?decision,
            weight_bytes = budget,
            already_resident_bytes,
            max_recommended_bytes,
            "Flash text weights not kept GPU-resident"
        );
        return Ok((None, Some(report(decision, 0))));
    }
    let started = std::time::Instant::now();
    match mlx::memory::WeightResidency::new(&weights, budget) {
        Ok(lease) => {
            let request_ms = started.elapsed().as_millis() as u64;
            let started = std::time::Instant::now();
            // Later queues then bind in milliseconds, so neither the rest of
            // the load nor the first request pays to re-establish the pages.
            let activated = lease.activate_on_current_queue().unwrap_or_else(|error| {
                tracing::warn!(%error, "Flash GPU residency activation failed; first use pays for it");
                false
            });
            tracing::info!(
                bytes = lease.bytes(),
                already_resident_bytes,
                max_recommended_bytes,
                request_ms,
                activate_ms = started.elapsed().as_millis() as u64,
                activated,
                "Flash text weight GPU residency prepared"
            );
            let resident_bytes = lease.bytes();
            Ok((Some(lease), Some(report(decision, resident_bytes))))
        }
        Err(error) => {
            tracing::warn!(%error, "Flash GPU residency unavailable; using automatic Metal residency");
            Ok((None, Some(report(ResidentDecision::Failed, 0))))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: usize = 1 << 30;
    #[test]
    fn auto_follows_working_set_headroom_not_the_device() {
        use ResidentDecision::{Off, Resident, TooLarge};
        use ResidentWeightsMode as Mode;
        // M5 Max 128 GB: the Flash-Next text lease (78.6 GB) fits the
        // recommended working set (115.4 GB), though not two thirds of it.
        let max = 115_448_725_504;
        assert_eq!(decide(Mode::Auto, 78_631_380_504, 0, max), Resident);
        assert_eq!(decide(Mode::Auto, max, 0, max), Resident);
        assert_eq!(decide(Mode::Auto, max + 1, 0, max), TooLarge);
        // What other models keep resident counts against the same bound.
        assert_eq!(decide(Mode::Auto, 78 * GIB, 30 * GIB, max), TooLarge);
        assert_eq!(decide(Mode::Auto, 20 * GIB, 30 * GIB, max), Resident);
        // Unknown working set: nothing is assumed to fit.
        assert_eq!(decide(Mode::Auto, GIB, 0, 0), TooLarge);
        assert_eq!(decide(Mode::On, 2 * max, 0, max), Resident);
        assert_eq!(decide(Mode::Off, GIB, 0, max), Off);
    }
    #[test]
    fn residency_excludes_paged_tables_vision_and_auxiliary_models() {
        assert!(text_weight(
            "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        ));
        assert!(text_weight("lm_head.scales"));
        assert!(text_weight("model.embed_tokens.weight"));
        assert!(!text_weight(
            "model.layers.0.ple.ple_embedding.ngram_embedding.weight"
        ));
        assert!(!text_weight("vision_tower.blocks.0.weight"));
        assert!(!text_weight("model.mtp.layers.0.weight"));
        assert!(!text_weight("draft.layers.0.weight"));
    }
}
