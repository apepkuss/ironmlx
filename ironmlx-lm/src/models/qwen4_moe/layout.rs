//! Convert the packed MLX-LM layout in memory only. The quantized rows
//! are already independent. Never dequantize or requantize to split them.
use anyhow::{ensure, Context, Result};
use mlx::Array;
use std::collections::HashMap;

pub(crate) fn normalize_text(weights: &mut HashMap<String, Array>) -> Result<()> {
    ensure!(
        weights.contains_key("model.embed_tokens.weight") && weights.contains_key("lm_head.weight"),
        "missing uniform Qwen4 embedding or head"
    );
    for layer in 0..40 {
        for branch in ["attn", "mlp"] {
            let prefix = format!("model.layers.{layer}.{branch}_hyper_connection");
            for (part, cols) in [("weight", 1024), ("scales", 128), ("biases", 128)] {
                let key = format!("{prefix}.input_mix_weight_down.{part}");
                let merged = weights
                    .remove(&key)
                    .with_context(|| format!("missing {key}"))?;
                let dtype = if part == "weight" {
                    mlx::Dtype::Uint32
                } else {
                    mlx::Dtype::Bfloat16
                };
                ensure!(
                    merged.dtype() == dtype && merged.shape().as_slice() == [260, cols],
                    "invalid packed Qwen4 HC {key}"
                );
                let down = merged.slice(&[0, 0][..], &[256, cols][..])?;
                let inject = merged.slice(&[256, 0][..], &[260, cols][..])?;
                weights.insert(key, down);
                ensure!(
                    weights
                        .insert(format!("{prefix}.block_inject_weight.{part}"), inject)
                        .is_none(),
                    "ambiguous HC projection at {prefix}"
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn normalize_vision(weights: &mut HashMap<String, Array>) -> Result<()> {
    for (key, mut tensor) in std::mem::take(weights) {
        let name = key.strip_prefix("model.").unwrap_or(&key);
        if name == "vision_tower.patch_embed.proj.weight"
            && tensor.shape().as_slice() == [1152, 1536]
        {
            tensor = tensor.reshape([1152, 3, 2, 16, 16])?;
        }
        ensure!(
            weights.insert(name.to_owned(), tensor).is_none(),
            "duplicate Qwen4 vision tensor {name}"
        );
    }
    Ok(())
}
