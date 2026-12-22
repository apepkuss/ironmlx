//! Qwen4 MoE checkpoint configuration.
pub use crate::models::flash_core::config::{FlashRope, FlashTextConfig};
use anyhow::Result;

/// MLX-LM's uniform affine conversion. Mixed oQ checkpoints carry
/// per-module overrides and keep their own tensor and tokenizer layout.
pub fn uniform_affine4(root: &serde_json::Value) -> bool {
    root["model_type"] == "qwen4_moe"
        && root["quantization"] == serde_json::json!({"group_size":64,"bits":4,"mode":"affine"})
        && root
            .get("quantization_config")
            .is_none_or(|q| q == &root["quantization"])
}

/// Parse a Qwen4 MoE `config.json`; any other checkpoint is an error.
pub fn from_root(root: &serde_json::Value) -> Result<FlashTextConfig> {
    FlashTextConfig::parse(root, "qwen4_moe", "qwen4_moe_text")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_snapshot_contract_reads_its_own_geometry() {
        let root: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen4_moe/config.json"
        ))
        .unwrap();
        let cfg = from_root(&root).unwrap();
        assert_eq!(cfg.model_type, "qwen4_moe_text");
        assert_eq!(cfg.eos_token_id, 248044);
        assert_eq!(cfg.seed, 1234);
        assert_eq!(
            (
                cfg.hidden_size,
                cfg.num_hidden_layers,
                cfg.num_attention_heads
            ),
            (2048, 40, 16)
        );
        assert_eq!((cfg.num_experts, cfg.num_experts_per_tok), (256, 8));
        assert_eq!((cfg.indexer_budget, cfg.indexer_compress_ratio), (2048, 4));
        assert_eq!(cfg.ple_layer_ids, [2]);
        assert_eq!(cfg.ple_embed_dim, 2048);
        assert_eq!(
            cfg.layer_types
                .iter()
                .filter(|kind| *kind == "full_attention")
                .count(),
            10
        );
        assert_eq!(cfg.ple_index(0).unwrap().row_count(), 160_003_584);
    }

    #[test]
    fn rejects_a_flash_next_checkpoint() {
        let root: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen38_flash_next/config.json"
        ))
        .unwrap();
        assert!(from_root(&root).is_err());
    }
}
