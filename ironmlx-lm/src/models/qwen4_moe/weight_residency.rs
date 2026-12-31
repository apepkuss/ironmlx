//! Explicit residency of full Qwen4 text weights, independent of process KV.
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

/// Whether `key` is a routed expert of layer `first` or a later one, which
/// `expert_loan` leases.
fn lendable_expert(key: &str, first: usize) -> bool {
    key.contains(".mlp.switch_mlp.")
        && key
            .strip_prefix("model.layers.")
            .and_then(|rest| rest.split('.').next()?.parse::<usize>().ok())
            .is_some_and(|layer| layer >= first)
}

/// Whether `key` is a weight of a layer's routed or shared experts.
fn expert_weight(key: &str) -> bool {
    key.contains(".mlp.switch_mlp.") || key.contains(".mlp.shared_expert.")
}

/// Projections the layers fused into joint buffers at load. The model no
/// longer reads the checkpoint tensors they were built from, so the lease
/// holds the joint buffers instead: leasing the originals would keep
/// unused copies alive and leave the buffers every token reads unprotected.
#[derive(Default)]
pub(super) struct FusedProjections {
    /// The joint buffers.
    pub(super) arrays: Vec<mlx::Array>,
    /// Every linear-attention layer fused its four input projections.
    pub(super) linear_inputs: bool,
    /// Every sparse-attention layer fused its query, key, value and index
    /// projections.
    pub(super) sparse_inputs: bool,
    /// Every layer fused the down and injection projection of both of its
    /// hyper connections.
    pub(super) hyper_down: bool,
    /// Every layer rearranges its experts once the loader is gone, which
    /// [`lease_experts`] then leases.
    pub(super) experts: bool,
}

impl FusedProjections {
    /// Whether `key` names a checkpoint tensor a joint buffer replaced.
    fn replaced(&self, key: &str) -> bool {
        let any = |parts: &[&str]| parts.iter().any(|part| key.contains(part));
        key.starts_with("model.layers.")
            && ((self.linear_inputs
                && any(&[".in_proj_qkv.", ".in_proj_z.", ".in_proj_b.", ".in_proj_a."]))
                || (self.sparse_inputs
                    && any(&[".q_proj.", ".k_proj.", ".v_proj.", ".index_qk_proj."]))
                || (self.hyper_down && any(&[".input_mix_weight_down.", ".block_inject_weight."])))
    }
}

/// The lease for the text weights, and what was decided for them; neither
/// while experts are paged from SSD (`full` false): the paged buffers are
/// swapped under the paging budget, which a lease would contend with.
pub(super) fn prepare(
    loader: &Loader,
    fused: &FusedProjections,
    full: bool,
    mode: ResidentWeightsMode,
    first_lendable: usize,
) -> Result<(Option<mlx::memory::WeightResidency>, Option<ResidentModel>)> {
    if !full {
        return Ok((None, None));
    }
    // Allow allocator/page alignment, while bounding
    // the request to the loaded text inventory, not process active memory.
    let weights: Vec<_> = loader
        .keys()
        .filter(|key| text_weight(key) && !fused.replaced(key))
        .collect();
    let (lendable, weights): (Vec<_>, Vec<_>) = weights.into_iter().partition(|key| {
        lendable_expert(key, first_lendable) || (fused.experts && expert_weight(key))
    });
    let weights: Vec<_> = weights
        .into_iter()
        .filter_map(|key| loader.tensor_opt(key))
        .chain(fused.arrays.iter())
        .collect();
    let bytes_of = |weights: &[&mlx::Array]| {
        weights.iter().try_fold(0usize, |bytes, a| {
            a.size()
                .checked_mul(a.dtype().byte_size())
                .and_then(|n| bytes.checked_add(n))
        })
    };
    let lendable: Vec<_> = lendable
        .into_iter()
        .filter_map(|key| loader.tensor_opt(key))
        .collect();
    let lease_budget = bytes_of(&weights)
        .and_then(|bytes| bytes.checked_add(64 << 20))
        .context("Qwen4 weight residency size overflow")?;
    // The decision covers the experts' own leases too.
    let budget = bytes_of(&lendable)
        .and_then(|bytes| bytes.checked_add(lease_budget))
        .context("Qwen4 weight residency size overflow")?;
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
            "Qwen4 text weights not kept GPU-resident"
        );
        return Ok((None, Some(report(decision, 0))));
    }
    let started = std::time::Instant::now();
    match mlx::memory::WeightResidency::new(&weights, lease_budget) {
        Ok(lease) => {
            let request_ms = started.elapsed().as_millis() as u64;
            let started = std::time::Instant::now();
            // Later queues then bind in milliseconds, so neither the rest of
            // the load nor the first request pays to re-establish the pages.
            let activated = lease.activate_on_current_queue().unwrap_or_else(|error| {
                tracing::warn!(%error, "Qwen4 GPU residency activation failed; first use pays for it");
                false
            });
            tracing::info!(
                bytes = lease.bytes(),
                already_resident_bytes,
                max_recommended_bytes,
                request_ms,
                activate_ms = started.elapsed().as_millis() as u64,
                activated,
                "Qwen4 text weight GPU residency prepared"
            );
            let resident_bytes = lease.bytes();
            Ok((Some(lease), Some(report(decision, resident_bytes))))
        }
        Err(error) => {
            tracing::warn!(%error, "Qwen4 GPU residency unavailable; using automatic Metal residency");
            Ok((None, Some(report(ResidentDecision::Failed, 0))))
        }
    }
}

/// The lease for the experts' rearranged weights, beside the text weights'.
pub(super) fn lease_experts(weights: &[&mlx::Array]) -> Option<mlx::memory::WeightResidency> {
    let bytes: usize = weights
        .iter()
        .map(|a| a.size() * a.dtype().byte_size())
        .sum();
    let lease = mlx::memory::WeightResidency::new(weights, bytes + (64 << 20)).and_then(|lease| {
        lease.activate_on_current_queue()?;
        Ok(lease)
    });
    match lease {
        Ok(lease) => Some(lease),
        Err(error) => {
            tracing::warn!(%error, "Qwen4 expert GPU residency unavailable; using automatic Metal residency");
            None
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
        // M5 Max 128 GB: recommended working set 115.4 GB.
        let max = 115_448_725_504;
        assert_eq!(decide(Mode::Auto, 20 * GIB, 0, max), Resident);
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
    #[test]
    fn rearranged_experts_leave_only_their_gates_to_the_text_lease() {
        assert!(expert_weight(
            "model.layers.3.mlp.switch_mlp.down_proj.biases"
        ));
        assert!(expert_weight(
            "model.layers.3.mlp.shared_expert.up_proj.weight"
        ));
        assert!(!expert_weight(
            "model.layers.3.mlp.shared_expert_gate.weight"
        ));
        assert!(!expert_weight("model.layers.3.mlp.gate.weight"));
    }
    #[test]
    fn only_the_last_layers_experts_have_leases_of_their_own() {
        let experts = |layer| format!("model.layers.{layer}.mlp.switch_mlp.up_proj.scales");
        assert!(!lendable_expert(&experts(23), 24));
        assert!(lendable_expert(&experts(24), 24));
        assert!(lendable_expert(&experts(39), 24));
        assert!(!lendable_expert(&experts(39), 40));
        assert!(!lendable_expert("model.layers.39.mlp.gate.weight", 24));
        assert!(!lendable_expert("lm_head.weight", 0));
    }
    #[test]
    fn fused_projections_leave_the_lease_only_where_every_layer_fused_them() {
        let all = FusedProjections {
            arrays: Vec::new(),
            linear_inputs: true,
            sparse_inputs: true,
            hyper_down: true,
            experts: false,
        };
        for key in [
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_a.scales",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.indexer.index_qk_proj.biases",
            "model.layers.5.attn_hc.input_mix_weight_down.weight",
            "model.layers.5.mlp_hc.block_inject_weight.scales",
        ] {
            assert!(all.replaced(key), "{key}");
            assert!(!FusedProjections::default().replaced(key), "{key}");
        }
        // The output mixer has no injection projection and is never joined;
        // projections nobody fuses stay leased.
        for key in [
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.5.attn_hc.input_mix_weight_up.weight",
            "model.layers.0.mlp.switch_mlp.gate_proj.weight",
        ] {
            assert!(!all.replaced(key), "{key}");
        }
        let linear_only = FusedProjections {
            linear_inputs: true,
            ..FusedProjections::default()
        };
        assert!(linear_only.replaced("model.layers.0.linear_attn.in_proj_z.weight"));
        assert!(!linear_only.replaced("model.layers.3.self_attn.k_proj.weight"));
    }
}
