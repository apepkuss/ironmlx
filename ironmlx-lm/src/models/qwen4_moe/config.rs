//! Qwen4 MoE checkpoint configuration.
use crate::core::tensor_file::TensorInfo;
pub use crate::models::flash_core::config::{FlashRope, FlashTextConfig};
use anyhow::Result;
use std::collections::BTreeMap;

/// MLX-LM's uniform affine conversion. Mixed oQ checkpoints carry
/// per-module overrides and keep their own tensor and tokenizer layout.
pub fn uniform_affine4(root: &serde_json::Value) -> bool {
    root["model_type"] == "qwen4_moe"
        && root["quantization"] == serde_json::json!({"group_size":64,"bits":4,"mode":"affine"})
        && root
            .get("quantization_config")
            .is_none_or(|q| q == &root["quantization"])
}

/// Whether `name`, a tensor or module of the text model, belongs to a dense
/// projection that a verification window reads from a tiled copy.
pub(super) fn is_window_projection(name: &str) -> bool {
    [
        ".linear_attn.in_proj_",
        ".linear_attn.out_proj",
        "_proj",
        ".input_mix_weight_",
        ".block_inject_weight",
    ]
    .iter()
    .any(|part| name.contains(part))
        && ![".mlp.", "mtp.", "vision", "visual"]
            .iter()
            .any(|part| name.contains(part))
}

/// Whether the window kernels take every [`is_window_projection`] as the
/// checkpoint stores it: affine in groups of 64, of 4 bits in a uniform
/// affine4 checkpoint and of 8 in any other, whose layers join their
/// projections at that precision alone.
pub(super) fn window_projections<'a>(
    root: &serde_json::Value,
    tensors: impl Iterator<Item = (&'a str, &'a TensorInfo)>,
) -> bool {
    let bits = if uniform_affine4(root) { 4 } else { 8 };
    let affine64 = |q: &serde_json::Value| {
        q["mode"].as_str().unwrap_or("affine") == "affine" && q["group_size"] == 64
    };
    let quant = &root["quantization"];
    let configured = root["model_type"] == "qwen4_moe"
        && affine64(quant)
        && quant.as_object().is_some_and(|modules| {
            modules
                .iter()
                .filter(|(name, _)| is_window_projection(name))
                .all(|(_, q)| affine64(q) && q["bits"] == bits)
        });
    if !configured {
        return false;
    }
    // A module without an entry of its own takes the default, unless it was
    // left unquantized: what is stored tells.
    let stored: BTreeMap<&str, &TensorInfo> = tensors
        .filter(|(name, _)| is_window_projection(name))
        .collect();
    let mut weights = stored
        .iter()
        .filter_map(|(name, info)| Some((name.strip_suffix(".weight")?, info)))
        .peekable();
    weights.peek().is_some()
        && weights.all(|(module, weight)| {
            let part = |kind: &str| stored.get(format!("{module}.{kind}").as_str());
            let (Some(scales), Some(biases)) = (part("scales"), part("biases")) else {
                return false;
            };
            weight.dtype == "U32"
                && scales.dtype == "BF16"
                && biases.dtype == "BF16"
                && weight
                    .shape
                    .last()
                    .zip(scales.shape.last())
                    .is_some_and(|(words, groups)| words * 32 == groups * 64 * bits)
        })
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
    fn a_window_takes_projections_the_layers_join() {
        let modules = ["q_proj", "o_proj"].map(|m| format!("model.layers.0.self_attn.{m}"));
        let takes = |root: serde_json::Value, bits: u64, quantized: bool| {
            let info = |dtype: &str, width: u64| -> TensorInfo {
                serde_json::from_value(serde_json::json!({
                    "dtype": dtype, "shape": [32, width], "data_offsets": [0, 0]
                }))
                .unwrap()
            };
            let mut tensors = BTreeMap::new();
            for module in &modules {
                if quantized {
                    tensors.insert(format!("{module}.weight"), info("U32", 2048 * bits / 32));
                    tensors.insert(format!("{module}.scales"), info("BF16", 32));
                    tensors.insert(format!("{module}.biases"), info("BF16", 32));
                } else {
                    tensors.insert(format!("{module}.weight"), info("BF16", 2048));
                }
            }
            window_projections(&root, tensors.iter().map(|(name, i)| (name.as_str(), i)))
        };
        let affine =
            |bits: u64| serde_json::json!({"group_size": 64, "bits": bits, "mode": "affine"});
        let root = |own: &[(usize, u64)]| {
            let mut quant = affine(4);
            for &(module, bits) in own {
                quant[modules[module].as_str()] = affine(bits);
            }
            serde_json::json!({"model_type": "qwen4_moe", "quantization": quant})
        };
        assert!(takes(root(&[]), 4, true), "uniform affine4");
        assert!(
            takes(root(&[(0, 8), (1, 8)]), 8, true),
            "affine8 projections"
        );
        // Loads without the window: a four-bit projection among others, by
        // its own entry or by the default, and unquantized ones.
        assert!(!takes(root(&[(0, 8), (1, 4)]), 8, true));
        assert!(!takes(root(&[(0, 8)]), 4, true));
        assert!(!takes(root(&[]), 4, false));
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
