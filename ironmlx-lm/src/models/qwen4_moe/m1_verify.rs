//! Opt-in, model-local verification of one qualified paged pair. Never infer
//! an M1 from a disabled M5 profile (M5 also pages under memory pressure).
use super::text_model::Qwen4TextModel;
use crate::core::cache::layer::LayerCache;
use crate::models::dflash2::{
    DFlash2DraftModel, DFlash2Target, DFlash2TargetForwardMode, DFlash2TargetOutput, M1PagedVerify,
};
use anyhow::{ensure, Result};
use ironmlx_core::m1_profile::M1Device;
use mlx::{Array, StreamOrDevice};
use std::path::Path;

const TARGET: (&str, &str) = (
    "mlx-community/Qwen4-35B-A3B-4bit",
    "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
);
const DRAFT: (&str, &str) = (
    "incoai/Qwen4-35B-A3B-DFlash2",
    "c5a9152602aa9af9165e518f1df3aa09688217fe",
);

#[cfg(test)]
thread_local! {
    pub(super) static RECURRENT_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The paged path must read expert routes on the host, so it cannot use
/// the resident layer graph. Reuse its one-token recurrence up to the
/// router, keeping the mutable state visible for each verifier snapshot.
pub(super) fn recurrent_step(
    delta: &super::qwen4_m5::Delta,
    input: &Array,
    state: &mut crate::core::cache::GatedDeltaCache,
    target: StreamOrDevice,
    layer: i32,
) -> Result<Array> {
    let fast = if let Some(weights) = delta.plain_weights() {
        let weights = weights
            .lock()
            .map_err(|_| anyhow::anyhow!("GDN poisoned"))?;
        weights.qwen4_single_token(input, state.conv_state(), state.recurrent_state(), target)?
    } else {
        None
    };
    let Some(outputs) = fast else {
        return delta.forward_on(input, state, target, layer);
    };
    let [output, conv, recurrent]: [Array; 3] = outputs
        .try_into()
        .map_err(|_| anyhow::anyhow!("unexpected M1 recurrence output count"))?;
    #[cfg(test)]
    RECURRENT_STEPS.set(RECURRENT_STEPS.get() + 1);
    state.advance(&[1])?;
    state.update_conv(conv);
    state.update_recurrent(recurrent);
    Ok(output)
}

fn qualified_device(name: &str, arch: &str, bytes: Option<usize>) -> bool {
    M1Device::detect(name, arch) == Some(M1Device::Pro) && bytes == Some(32 << 30)
}

fn names_release(meta: &serde_json::Value, (repo, rev): (&str, &str)) -> bool {
    meta["provider"] == "huggingface"
        // Hugging Face takes a repository name in any case.
        && meta["repo_id"].as_str().is_some_and(|id| id.eq_ignore_ascii_case(repo))
        && meta["commit_sha"] == rev
}

// Use the library's verified identity and the loader's own file identity.
// Moving, replacing or modifying the artifacts invalidates a prior binding.
fn verified(dir: &Path, release: (&str, &str), identity: &str) -> bool {
    let read = |file: &str| -> Option<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(dir.join(file)).ok()?).ok()
    };
    let (Some(snapshot), Some(integrity)) = (
        read(".ironmlx-snapshot.json"),
        read(".ironmlx-integrity.json"),
    ) else {
        return false;
    };
    integrity["state"] == "verified"
        && [&snapshot, &integrity]
            .iter()
            .all(|meta| names_release(meta, release))
        && crate::core::artifact_identity::artifact_identity(dir).is_ok_and(|id| id == identity)
}

impl M1PagedVerify for Qwen4TextModel {
    fn bind(&self, target: &Path, draft_dir: &Path, draft: &DFlash2DraftModel) -> Result<()> {
        let memory = mlx::memory::snapshot();
        let arch = mlx::metal::architecture().unwrap_or_default();
        let reason = if !qualified_device(
            memory.device_name.as_deref().unwrap_or_default(),
            &arch,
            memory.total_bytes,
        ) || std::env::var_os("IRONMLX_TOTAL_RAM_BYTES").is_some()
        {
            "device"
        } else if self.qwen4_m5.is_enabled()
            || !self.layer_major_verify
            || !self.expert_paging_enabled()
            || self.active_pages.is_some()
        {
            "execution"
        } else if self.dflash2_validate_draft_config(draft.config()).is_err()
            || draft.projection_precision()?.bits != Some(4)
        {
            "pair"
        } else if !verified(target, TARGET, &self.artifact_identity)
            || !verified(draft_dir, DRAFT, draft.artifact_identity())
        {
            "snapshot"
        } else {
            ensure!(
                self.m1_draft.set(draft.instance().downgrade()).is_ok(),
                "Qwen4 M1 pair already bound"
            );
            "active"
        };
        tracing::info!(reason, arch, "Qwen4 M1 paged DFlash2");
        Ok(())
    }

    fn bound_to(&self, draft: &DFlash2DraftModel) -> bool {
        self.m1_draft
            .get()
            .is_some_and(|d| d.ptr_eq(&draft.instance().downgrade()))
    }

    fn forward_m1(
        &self,
        mode: DFlash2TargetForwardMode,
        ids: &Array,
        positions: &Array,
        cache: &mut [LayerCache],
        captures: &[usize],
    ) -> Result<DFlash2TargetOutput> {
        ensure!(
            self.m1_draft.get().and_then(|d| d.upgrade()).is_some()
                && matches!(ids.shape().as_slice(), [1, n] if *n > 0)
                && (captures == [19, 23, 27, 31, 35] || captures.is_empty())
                && match mode {
                    DFlash2TargetForwardMode::Prefill => true,
                    DFlash2TargetForwardMode::OrdinaryDecode => ids.shape_at(1) == 1,
                    DFlash2TargetForwardMode::GreedyVerify =>
                        !captures.is_empty() && (2..=4).contains(&ids.shape_at(1)),
                    DFlash2TargetForwardMode::SampledVerify => false,
                },
            "unqualified M1 verification window"
        );
        self.runtime_inputs_inner::<true>(
            ids,
            Some(positions),
            None,
            None,
            None,
            Some(cache),
            captures,
            mode,
            StreamOrDevice::default(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_measured_m1_pro_can_opt_in() {
        assert!(qualified_device(
            "Apple M1 Pro",
            "applegpu_g13s",
            Some(32 << 30)
        ));
        for (name, arch, gib) in [
            ("Apple M1 Pro", "applegpu_g13s", 16),
            ("Apple M1 Max", "applegpu_g13s", 32),
            ("Apple M1 Pro", "applegpu_g17s", 32),
            ("Apple M5", "applegpu_g13s", 32),
            ("Apple M2 Pro", "applegpu_g14s", 32),
            ("Apple M3", "applegpu_g15g", 32),
            ("Apple M4", "applegpu_g16g", 32),
            ("Apple M5 Max", "applegpu_g17s", 32),
            ("Apple M1", "applegpu_g13g", 32),
            ("Apple M1 Ultra", "applegpu_g13s", 32),
            ("", "", 32),
        ] {
            assert!(!qualified_device(name, arch, Some(gib << 30)));
        }
    }

    /// The names are the ones a download from the model catalogue records.
    #[test]
    fn a_downloaded_pair_is_the_qualified_release() {
        let meta = |repo: &str, rev: &str| {
            serde_json::json!({
                "provider": "huggingface",
                "repo_id": repo,
                "commit_sha": rev,
            })
        };
        let target = "mlx-community/Qwen4-35B-A3B-4bit";
        let draft = "incoai/Qwen4-35B-A3B-DFlash2";
        assert!(names_release(&meta(target, TARGET.1), TARGET));
        assert!(names_release(&meta(draft, DRAFT.1), DRAFT));
        assert!(names_release(&meta(&draft.to_lowercase(), DRAFT.1), DRAFT));
        assert!(!names_release(&meta(target, DRAFT.1), DRAFT));
        assert!(!names_release(&meta(draft, TARGET.1), DRAFT));
        let mut other = meta(draft, DRAFT.1);
        other["provider"] = "modelscope".into();
        assert!(!names_release(&other, DRAFT));
    }
}
