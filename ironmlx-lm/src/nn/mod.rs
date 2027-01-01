//! Neural-network primitives shared across model architectures.
//!
//! Each layer exposes a `from_loader(&impl WeightSource, prefix)` static constructor
//! that reads its weights directly. Forward methods are inherent (per-layer);
//! there is no `Module` trait — see P1 spec § 3 for rationale.

pub(crate) mod activations;
pub(crate) use activations::gelu_tanh;
pub(crate) mod ane_ffn;
pub mod attention;
pub(crate) mod batch_stable_qmm;
pub mod concat_last;
pub mod conv;
pub mod decoder_layer;
pub(crate) mod dense_fast_path;
pub(crate) mod dense_prefill_kernels;
pub(crate) mod dflash2_drafter_fusion;
pub(crate) mod dflash_tree;
pub mod embedding;
pub mod fast_argmax;
pub mod fused_norm;
pub mod gated_attention;
pub mod gated_delta_net;
pub mod gdn_prep;
pub(crate) mod gdn_scan;
pub(crate) mod gemma4_verify_attention;
pub(crate) mod int8_prefill;
pub mod linear;
pub(crate) mod m1_gpu;
pub(crate) mod m5_affine4;
pub(crate) mod m5_attention;
pub(crate) mod m5_tree_attention;
pub(crate) mod m5_window;
pub(crate) mod m5_window_gdn;
pub mod mlp;
pub(crate) mod moe_fast_path;
pub mod moe_m5_experts;
pub(crate) mod moe_tile_experts;
pub mod mrope;
pub mod mtp;
pub mod norm;
pub(crate) mod position_stable_linear;
pub(crate) mod position_stable_qmm;
pub(crate) mod product_stable_qmm;
pub(crate) mod rs4_qmm;
pub(crate) mod sequence_stable_gated_delta;
pub(crate) mod shared_weight_layout;
pub(crate) mod sorted_moe_weighted_sum;
pub(crate) mod tree_split_k;
pub(crate) mod verify_qmm;

pub use attention::{Attention, AttentionConfig};
pub use conv::{Conv1d, Conv1dConfig};
pub use decoder_layer::{
    enable_paged_hot_cold_tiering_caches, enable_paged_kv_caches, enable_turboquant_kv_caches,
    paged_prefix_key_spec_for_full_caches, paged_prefix_layers_for_row, prefix_entry_for_row,
    prefix_key_spec_for_caches, restore_paged_prefix_layers_for_row, restore_prefix_entry_for_row,
    restore_prefix_entry_for_rows, AttnKind, AttnPath, DecoderLayer, DecoderLayerConfig,
    LayerCache, LayerCacheSnapshot,
};
pub use embedding::Embedding;
pub use gated_attention::{GatedAttention, GatedAttentionConfig};
pub use gated_delta_net::{GatedDeltaNet, GatedDeltaNetConfig};
pub use linear::Linear;
pub use mlp::Mlp;
pub use mrope::Mrope;
pub use mtp::{Mtp, MtpConfig, MtpStepOutput};
pub use norm::{LayerNorm, RmsNorm, RmsNormGated};

/// Enter the same scoped verify route used by the production scheduler.
///
/// This is exposed for real-model qualification tests that must exercise the
/// exact Q>1 execution path rather than an ordinary multi-token prefill.
#[doc(hidden)]
pub fn verify_qmm_scope() -> impl Drop {
    verify_qmm::armed_scope()
}

/// Preserve independent Q=1 numerical behavior for quantized projections.
///
/// This is exposed only for qualification benchmarks that compare the current
/// exact speculative route with the ordinary multi-token execution path.
#[doc(hidden)]
pub fn position_stable_qmm_scope() -> impl Drop {
    position_stable_qmm::scope()
}

/// Preserve repeated Q=1 state transitions in GatedDeltaNet layers.
///
/// This is exposed only for qualification benchmarks that compare the current
/// exact speculative route with the ordinary multi-token execution path.
#[doc(hidden)]
pub fn sequence_stable_gated_delta_scope() -> impl Drop {
    sequence_stable_gated_delta::scope()
}

/// Enter model execution routing; drop this guard on the same thread.
#[doc(hidden)]
pub fn position_stable_linear_scope() -> impl Drop {
    position_stable_linear::scope()
}

/// Enter model execution routing; drop this guard on the same thread.
#[doc(hidden)]
pub fn batch_stable_qmm_context_scope() -> impl Drop {
    batch_stable_qmm::context_scope()
}

/// Enter model execution routing; drop this guard on the same thread.
#[doc(hidden)]
pub fn gemma4_verify_attention_scope() -> impl Drop {
    gemma4_verify_attention::scope()
}

/// Enter model execution routing; drop this guard on the same thread.
#[doc(hidden)]
pub fn exact_affine8_b4_q2_scope() -> impl Drop {
    position_stable_qmm::exact_affine8_b4_q2_scope()
}

/// Whether the current backend supports the exact affine8 verify route.
#[doc(hidden)]
pub fn affine8_b4_q2_exact_supported() -> bool {
    verify_qmm::affine8_b4_q2_exact_supported()
}

/// `Err` when the Neural Engine share of a Dense prefill MLP evaluated since
/// the last call failed (its outputs are NaN); call after evaluating a
/// prefill's results, before using them.
pub fn dense_ane_ffn_check() -> crate::Result<()> {
    ane_ffn::check()
}

/// Diagnostic accounting of persistent M5 decode-layout weight copies.
pub fn m5_prepared_totals() -> (usize, usize) {
    m5_affine4::prepared_totals()
}

/// Diagnostic counters of the experimental shared weight layout:
/// (stores, conversions to tiled, conversions to native).
pub fn shared_weight_layout_totals() -> (usize, usize, usize) {
    shared_weight_layout::conversion_totals()
}

#[cfg(test)]
mod flash_m5_qmm;
