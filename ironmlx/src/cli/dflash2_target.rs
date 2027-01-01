//! DFlash2 target admission shared by `generate` and `serve`.
//!
//! The draft loop is target-agnostic; what a target may execute is not. This
//! module turns a target checkpoint into the execution scope it is qualified
//! for, so both entry points enforce the same limits.

use std::path::Path;

use anyhow::{anyhow, Result};
use ironmlx_core::m5_profile::M5ProfileTarget;
use ironmlx_lm::models::dflash2::{DFlash2DraftModel, DFlash2DraftPrecision, DFlash2Target};
use ironmlx_lm::models::ModelArchitecture;
use ironmlx_runtime::core::dflash2::DFlash2BlockSizeResolution;

/// Default runtime quantization of the BF16 draft for dense targets.
const DENSE_DEFAULT_DRAFT_BITS: i32 = 4;
/// Default runtime quantization of the BF16 draft for Qwen3.6 MoE targets.
const MOE_DEFAULT_DRAFT_BITS: i32 = 4;
/// Default runtime quantization of the BF16 draft for the Qwen4 affine4 target.
const QWEN4_DEFAULT_DRAFT_BITS: i32 = 4;
/// Precision of the published Muse Glimmer draft checkpoint.
const MUSE_GLIMMER_DRAFT_BITS: i32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DFlash2TargetFamily {
    /// Dense Qwen3.5-family targets (the Qwen3.8 lane and its qualification).
    Qwen35Dense,
    Qwen38FlashNext,
    Qwen4Affine4,
    /// Muse Glimmer affine4 with its author's 4-bit draft, which proposes
    /// blocks of 16.
    MuseGlimmerAffine4,
    /// Qwen3.6-35B-A3B MoE with an exactly qualified affine recipe. Requests
    /// verify one at a time, or as ragged rows of up to four requests when
    /// the M5 profile enables ragged linear batching (never as tensor groups);
    /// windows are linear unless the flat tree is opted into. The BF16 draft
    /// runs either quantized at load to affine 4-bit (default) or kept in BF16.
    Qwen36Moe {
        bits: i32,
    },
}

impl DFlash2TargetFamily {
    pub(crate) fn detect(
        architecture: ModelArchitecture,
        config_raw: &serde_json::Value,
    ) -> Result<Self> {
        match architecture {
            ModelArchitecture::Qwen35Dense => Ok(Self::Qwen35Dense),
            ModelArchitecture::Qwen38FlashNext => {ironmlx_lm::models::qwen4_exp::config::from_root(config_raw)?; Ok(Self::Qwen38FlashNext)},
            ModelArchitecture::Qwen4Moe => {
                ironmlx_lm::models::qwen4_moe::config::from_root(config_raw)?;
                anyhow::ensure!(ironmlx_lm::models::qwen4_moe::config::uniform_affine4(config_raw),
                    "Qwen4 DFlash2 requires the uniform affine 4-bit checkpoint");
                Ok(Self::Qwen4Affine4)
            }
            ModelArchitecture::Qwen35Moe => {
                ironmlx_lm::models::qwen36_moe_dflash2_target_bits(config_raw)
                    .map(|bits| Self::Qwen36Moe { bits })
                    .map_err(|error| {
                        anyhow!(
                            "--dflash2-model-dir supports MoE targets only for qualified Qwen3.6-35B-A3B affine 4/5/6/8-bit checkpoints: {error:#}"
                        )
                    })
            }
            ModelArchitecture::MuseGlimmer => {
                ironmlx_lm::models::muse_glimmer::ensure_dflash2_target(config_raw)?;
                Ok(Self::MuseGlimmerAffine4)
            }
            _ => Err(anyhow!(
                "--dflash2-model-dir does not support this target model"
            )),
        }
    }

    /// M5 DFlash2 profile family of this target. Each family installs only
    /// its own qualified settings.
    pub(crate) fn m5_profile_target(self) -> M5ProfileTarget {
        match self {
            Self::Qwen35Dense => M5ProfileTarget::Qwen35Dense,
            Self::Qwen38FlashNext => M5ProfileTarget::Qwen38FlashNext,
            Self::Qwen4Affine4 => M5ProfileTarget::Qwen4Affine4,
            Self::MuseGlimmerAffine4 => M5ProfileTarget::MuseGlimmerAffine4,
            Self::Qwen36Moe { .. } => M5ProfileTarget::Qwen36Moe,
        }
    }

    /// Default flat-tree size when the option is omitted.
    pub(crate) fn default_tree_max_nodes(self, profile_active: bool) -> usize {
        match (self, profile_active) {
            (Self::Qwen35Dense, true) => ironmlx_core::m5_profile::DFLASH2_TREE_MAX_NODES,
            (Self::Qwen36Moe { .. }, true) => ironmlx_core::m5_profile::MOE_DFLASH2_TREE_MAX_NODES,
            (Self::Qwen38FlashNext | Self::Qwen4Affine4 | Self::MuseGlimmerAffine4, _)
            | (_, false) => 0,
        }
    }

    /// Default admission window in milliseconds when the option is omitted,
    /// for the families that set one. A Qwen4 or Muse Glimmer request that
    /// arrives while others decode joins between their steps, so the first request of a
    /// batch does not wait for more before its second token.
    pub(crate) fn default_admission_deadline_ms(self, profile_active: bool) -> Option<u64> {
        match (self, profile_active) {
            (Self::Qwen35Dense, true) => {
                Some(ironmlx_core::m5_profile::DFLASH2_ADMISSION_DEADLINE_MS)
            }
            (Self::Qwen4Affine4 | Self::MuseGlimmerAffine4, _) => Some(0),
            _ => None,
        }
    }

    /// Resolve the draft quantization. Both families default to the runtime
    /// 4-bit draft. Dense targets also accept 8 and 0; MoE targets are
    /// qualified with 4 and 0 (BF16) only.
    pub(crate) fn resolve_draft_bits(self, requested: Option<i32>) -> Result<i32> {
        if let Some(bits) = requested {
            anyhow::ensure!(
                matches!(bits, 0 | 4 | 8),
                "--dflash2-draft-bits must be one of 0, 4, or 8"
            );
        }
        match self {
            Self::Qwen35Dense => Ok(requested.unwrap_or(DENSE_DEFAULT_DRAFT_BITS)),
            Self::Qwen4Affine4 => match requested.unwrap_or(QWEN4_DEFAULT_DRAFT_BITS) {
                bits @ (0 | 4) => Ok(bits),
                bits => Err(anyhow!(
                    "Qwen4 DFlash2 is qualified with the 4-bit (default) and BF16 drafts only; --dflash2-draft-bits {bits} is not supported (use 4 or 0)"
                )),
            },
            Self::MuseGlimmerAffine4 => {
                anyhow::ensure!(
                    requested.unwrap_or(MUSE_GLIMMER_DRAFT_BITS) == MUSE_GLIMMER_DRAFT_BITS,
                    "the Muse Glimmer DFlash2 draft is published in 4-bit only (--dflash2-draft-bits 4)"
                );
                Ok(MUSE_GLIMMER_DRAFT_BITS)
            }
            Self::Qwen38FlashNext => {anyhow::ensure!(requested.unwrap_or(0)==0,"Flash-Next currently requires its BF16 DFlash2 draft (--dflash2-draft-bits 0)");Ok(0)},
            Self::Qwen36Moe { .. } => match requested.unwrap_or(MOE_DEFAULT_DRAFT_BITS) {
                bits @ (0 | 4) => Ok(bits),
                bits => Err(anyhow!(
                    "Qwen3.6 MoE DFlash2 is qualified with the 4-bit (default) and BF16 drafts only; --dflash2-draft-bits {bits} is not supported (use 4 or 0)"
                )),
            },
        }
    }

    /// Reject execution shapes outside the target's qualification.
    pub(crate) fn ensure_execution_scope(
        self,
        tree_max_nodes: Option<usize>,
        position_keyed_sampling: bool,
    ) -> Result<()> {
        if self == Self::Qwen4Affine4 {
            anyhow::ensure!(
                tree_max_nodes.unwrap_or(0) == 0 && !position_keyed_sampling,
                "Qwen4 DFlash2 requires linear verification without position-keyed sampling"
            );
        }
        if self == Self::MuseGlimmerAffine4 {
            anyhow::ensure!(
                tree_max_nodes.unwrap_or(0) == 0 && !position_keyed_sampling,
                "Muse Glimmer DFlash2 picks its own proposal trees and takes neither --dflash2-tree-max-nodes nor position-keyed sampling"
            );
        }
        if self == Self::Qwen38FlashNext {
            anyhow::ensure!(
                tree_max_nodes.unwrap_or(0) == 0 && !position_keyed_sampling,
                "Flash-Next DFlash2 requires linear verification without position-keyed sampling"
            );
        }
        if let Self::Qwen36Moe { .. } = self {
            anyhow::ensure!(
                tree_max_nodes.unwrap_or(0)
                    <= ironmlx_lm::models::dflash2::DFlash2DraftTree::MAX_NODES,
                "--dflash2-tree-max-nodes must be at most {}",
                ironmlx_lm::models::dflash2::DFlash2DraftTree::MAX_NODES
            );
            anyhow::ensure!(
                !position_keyed_sampling,
                "Qwen3.6 MoE DFlash2 has not qualified --dflash2-position-keyed-sampling"
            );
        }
        Ok(())
    }

    /// Check a requested flat-tree size against the target's own tree
    /// certification. Dense targets keep their lane-pack rules.
    pub(crate) fn ensure_tree_supported<M: DFlash2Target>(
        self,
        model: &M,
        tree_max_nodes: usize,
    ) -> Result<()> {
        if !matches!(self, Self::Qwen35Dense) {
            let target = match self {
                Self::Qwen36Moe { bits } => format!("Qwen3.6 MoE affine{bits}"),
                Self::Qwen38FlashNext => "Qwen3.8 Flash-Next affine4g32".to_owned(),
                Self::Qwen4Affine4 => "Qwen4 affine4g64".to_owned(),
                Self::MuseGlimmerAffine4 => "Muse Glimmer affine4g64".to_owned(),
                Self::Qwen35Dense => unreachable!(),
            };
            let certified = model.dflash2_verify_capabilities().flat_tree_max_nodes;
            anyhow::ensure!(
                tree_max_nodes <= certified,
                "--dflash2-tree-max-nodes {tree_max_nodes} exceeds the {certified}-node flat tree certified for this {target} target"
            );
        }
        Ok(())
    }

    /// Bound the proposal block by the widest verify the target certifies.
    /// The draft checkpoint width and the target verify width are separate
    /// limits: an automatic block is narrowed to the target, while an
    /// explicit wider block is rejected for qualified-scope targets.
    pub(crate) fn resolve_block_size<M: DFlash2Target>(
        self,
        model: &M,
        requested: Option<usize>,
        checkpoint_block_size: usize,
    ) -> Result<DFlash2BlockSizeResolution> {
        let mut resolution = ironmlx_runtime::core::dflash2::resolve_dflash2_block_size(
            requested,
            checkpoint_block_size,
            match self {
                Self::MuseGlimmerAffine4 => 16,
                _ => ironmlx_runtime::core::dflash2::DEFAULT_DFLASH2_BLOCK_SIZE_CAP,
            },
        )?;
        if !matches!(self, Self::Qwen35Dense) {
            let target = match self {
                Self::Qwen36Moe { bits } => format!("Qwen3.6 MoE affine{bits}"),
                Self::Qwen38FlashNext => "Qwen3.8 Flash-Next affine4g32".to_owned(),
                Self::Qwen4Affine4 => "Qwen4 affine4g64".to_owned(),
                Self::MuseGlimmerAffine4 => "Muse Glimmer affine4g64".to_owned(),
                Self::Qwen35Dense => unreachable!(),
            };
            let capabilities = model.dflash2_verify_capabilities();
            let max_verify_width = capabilities
                .max_draft_tokens(1)
                .map(|drafts| drafts + 1)
                .unwrap_or(0);
            anyhow::ensure!(
                max_verify_width >= 2,
                "{target} target certifies no DFlash2 verify width"
            );
            if resolution.explicit {
                anyhow::ensure!(
                    resolution.block_size <= max_verify_width,
                    "--dflash2-block-size {} exceeds the Q{max_verify_width} verify width certified for this {target} target ({})",
                    resolution.block_size,
                    capabilities.profile
                );
            } else {
                resolution.block_size = resolution.block_size.min(max_verify_width);
            }
        }
        Ok(resolution)
    }
}

/// Check that the loaded draft projections carry the resolved precision, so a
/// silent fallback to BF16 (or the reverse) cannot pass as the requested
/// configuration. Returns the inspected precision for the startup log.
pub(crate) fn ensure_loaded_draft_precision(
    draft: &DFlash2DraftModel,
    draft_bits: i32,
) -> Result<DFlash2DraftPrecision> {
    let precision = draft.projection_precision()?;
    let expected = (draft_bits != 0).then_some(draft_bits);
    anyhow::ensure!(
        precision.bits == expected,
        "DFlash2 draft projections loaded with bits {:?}, expected {:?}",
        precision.bits,
        expected
    );
    Ok(precision)
}

/// Log label of a loaded draft precision.
pub(crate) fn draft_precision_label(precision: DFlash2DraftPrecision) -> String {
    match precision.bits {
        Some(bits) => format!("affine{bits}"),
        None => "bf16".to_owned(),
    }
}

/// DFlash2 target family of `model_dir`, read before any model is loaded
/// because the M5 profile must be installed first. Unreadable or unsupported
/// targets return `None`; their admission error is reported once the model
/// directory is opened.
pub(crate) fn model_dir_dflash2_family(model_dir: &Path) -> Option<DFlash2TargetFamily> {
    std::fs::File::open(model_dir.join("config.json"))
        .ok()
        .and_then(|file| serde_json::from_reader::<_, serde_json::Value>(file).ok())
        .and_then(|raw| {
            let architecture = ModelArchitecture::from_config_value(&raw).ok()?;
            DFlash2TargetFamily::detect(architecture, &raw).ok()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_dflash2_excludes_mixed_mtp_and_unqualified_drafts() {
        let mut raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../ironmlx-lm/tests/fixtures/qwen4_moe/config.json"
        ))
        .unwrap();
        let family = DFlash2TargetFamily::detect(ModelArchitecture::Qwen4Moe, &raw).unwrap();
        assert_eq!(family, DFlash2TargetFamily::Qwen4Affine4);
        assert_eq!(family.resolve_draft_bits(None).unwrap(), 4);
        assert_eq!(family.resolve_draft_bits(Some(0)).unwrap(), 0);
        assert!(family.resolve_draft_bits(Some(8)).is_err());
        assert!(family.ensure_execution_scope(Some(8), false).is_err());
        raw["quantization"]["language_model.lm_head"] =
            serde_json::json!({"bits":6,"group_size":64,"mode":"affine"});
        assert!(DFlash2TargetFamily::detect(ModelArchitecture::Qwen4Moe, &raw).is_err());
    }

    #[test]
    fn muse_glimmer_scope_keeps_its_published_draft_and_block() {
        let mut config: serde_json::Value = serde_json::from_str(include_str!(
            "../../../ironmlx-lm/tests/fixtures/muse_glimmer/config.json"
        ))
        .unwrap();
        config["quantization"] = serde_json::json!({"bits": 4, "group_size": 64, "mode": "affine"});
        for (key, value) in [
            ("num_attention_heads", 32),
            ("num_key_value_heads", 2),
            ("head_dim", 128),
        ] {
            config["text_config"][key] = value.into();
        }
        let detect = |raw: &serde_json::Value| {
            DFlash2TargetFamily::detect(ModelArchitecture::MuseGlimmer, raw)
        };
        let family = detect(&config).unwrap();
        assert_eq!(family, DFlash2TargetFamily::MuseGlimmerAffine4);
        assert_eq!(
            family.m5_profile_target(),
            M5ProfileTarget::MuseGlimmerAffine4
        );
        assert_eq!(family.resolve_draft_bits(None).unwrap(), 4);
        assert!(family.resolve_draft_bits(Some(0)).is_err());
        assert!(family.resolve_draft_bits(Some(8)).is_err());
        assert!(family.ensure_execution_scope(None, false).is_ok());
        assert!(family.ensure_execution_scope(Some(8), false).is_err());
        assert!(family.ensure_execution_scope(None, true).is_err());
        assert_eq!(family.default_tree_max_nodes(true), 0);
        for (key, value) in [("bits", 8), ("group_size", 32)] {
            let mut raw = config.clone();
            raw["quantization"][key] = value.into();
            assert!(detect(&raw).is_err(), "{key}={value}");
        }
    }

    #[test]
    fn flash_scope_keeps_author_bf16_draft_and_linear_verification() {
        let family = DFlash2TargetFamily::Qwen38FlashNext;
        assert_eq!(family.resolve_draft_bits(None).unwrap(), 0);
        assert!(family.resolve_draft_bits(Some(4)).is_err());
        assert!(family.resolve_draft_bits(Some(8)).is_err());
        assert!(family.ensure_execution_scope(None, false).is_ok());
        assert!(family.ensure_execution_scope(Some(2), false).is_err());
        assert!(family.ensure_execution_scope(None, true).is_err());
        assert_eq!(family.default_tree_max_nodes(true), 0);
    }

    #[test]
    fn moe_scope_defaults_to_q4_draft_and_keeps_linear_stateful_sampling() {
        let moe = DFlash2TargetFamily::Qwen36Moe { bits: 6 };
        assert_eq!(moe.resolve_draft_bits(None).unwrap(), 4);
        assert_eq!(moe.resolve_draft_bits(Some(4)).unwrap(), 4);
        assert_eq!(moe.resolve_draft_bits(Some(0)).unwrap(), 0);
        let q8 = moe.resolve_draft_bits(Some(8)).unwrap_err().to_string();
        assert!(
            q8.contains("--dflash2-draft-bits 8 is not supported"),
            "{q8}"
        );
        assert!(moe.resolve_draft_bits(Some(5)).is_err());
        assert!(moe.ensure_execution_scope(None, false).is_ok());
        assert!(moe.ensure_execution_scope(Some(0), false).is_ok());
        assert!(moe.ensure_execution_scope(Some(15), false).is_ok());
        assert!(moe.ensure_execution_scope(Some(16), false).is_err());
        assert!(moe.ensure_execution_scope(None, true).is_err());
        assert_eq!(moe.m5_profile_target(), M5ProfileTarget::Qwen36Moe);
        assert_eq!(moe.default_tree_max_nodes(false), 0);

        let dense = DFlash2TargetFamily::Qwen35Dense;
        assert_eq!(dense.resolve_draft_bits(None).unwrap(), 4);
        assert_eq!(dense.resolve_draft_bits(Some(0)).unwrap(), 0);
        assert_eq!(dense.resolve_draft_bits(Some(8)).unwrap(), 8);
        assert!(dense.resolve_draft_bits(Some(5)).is_err());
        assert!(dense.ensure_execution_scope(Some(15), true).is_ok());
        assert_eq!(dense.m5_profile_target(), M5ProfileTarget::Qwen35Dense);
        assert_eq!(dense.default_tree_max_nodes(true), 15);
    }
}
