//! Checkpoints in the `fractional_q4` packed format: 4-bit codes, two a
//! byte with the even column in the low nibble, and for each 256 columns of a
//! row an F16 scale `s` and an F16 fractional zero point `o`, a weight being
//! `(code + o) s`.
//!
//! They load as affine storage with the same values: the bytes are MLX's
//! packing of 4-bit codes as they stand, and `scale = s`, `bias = s o` in
//! FP32, where the product of two F16 values is exact. The parameters repeat
//! over the two groups of 128 columns that a group of 256 holds, 128 being the
//! widest group affine storage takes.
use super::weights::{QuantMeta, QuantMode};
use anyhow::{anyhow, ensure, Result};
use mlx::{Array, Dtype};
use std::collections::HashMap;

/// Columns that share a scale and a zero point in the checkpoint.
pub(crate) const GROUP: i32 = 256;
/// Columns of a group of the affine storage its tensors load as.
const AFFINE_GROUP: i32 = 128;

const PACKED: &str = ".weight_packed";
const SCALE: &str = ".weight_scale";
const OFFSET: &str = ".weight_offset";

/// Whether `config` states this format; an error for a variant of it with
/// another bit width, group or packing.
pub(crate) fn declared(config: &serde_json::Value) -> Result<bool> {
    let Some(q) = config.get("quantization_config") else {
        return Ok(false);
    };
    if q.get("quant_method").and_then(serde_json::Value::as_str) != Some("fractional_q4") {
        return Ok(false);
    }
    ensure!(
        q.get("bits").and_then(serde_json::Value::as_i64) == Some(4)
            && q.get("group_size").and_then(serde_json::Value::as_i64) == Some(i64::from(GROUP))
            && q.get("format").and_then(serde_json::Value::as_str) == Some("packed"),
        "unsupported quantization: fractional_q4 loads as packed 4-bit codes in groups of {GROUP}"
    );
    Ok(true)
}

/// What the tensors of such a checkpoint are once [`into_affine`] has run.
pub(crate) fn affine_meta() -> QuantMeta {
    QuantMeta {
        group_size: AFFINE_GROUP,
        bits: 4,
        mode: QuantMode::Affine,
    }
}

/// Replaces every packed matrix of `tensors` with its affine storage:
/// `NAME.weight` (uint32), `NAME.scales` and `NAME.biases` (FP32).
pub(crate) fn into_affine(tensors: &mut HashMap<String, Array>) -> Result<()> {
    let prefixes: Vec<String> = tensors
        .keys()
        .filter_map(|key| key.strip_suffix(PACKED))
        .map(str::to_owned)
        .collect();
    ensure!(
        !prefixes.is_empty(),
        "fractional_q4 checkpoint has no packed weights"
    );
    for prefix in prefixes {
        let mut take = |suffix: &str| {
            tensors
                .remove(&format!("{prefix}{suffix}"))
                .ok_or_else(|| anyhow!("{prefix}: fractional_q4 storage is missing `{suffix}`"))
        };
        let (packed, scale, offset) = (take(PACKED)?, take(SCALE)?, take(OFFSET)?);
        let &[rows, bytes] = packed.shape().as_slice() else {
            return Err(anyhow!("{prefix}: packed weight is not a matrix"));
        };
        let columns = 2 * bytes;
        ensure!(
            packed.dtype() == Dtype::Uint8
                && columns % GROUP == 0
                && scale.dtype() == Dtype::Float16
                && offset.dtype() == Dtype::Float16
                && scale.shape().as_slice() == [rows, columns / GROUP]
                && offset.shape() == scale.shape(),
            "{prefix}: fractional_q4 storage of {:?} with {:?} {:?} and {:?} {:?}",
            packed.shape().as_slice(),
            scale.dtype(),
            scale.shape().as_slice(),
            offset.dtype(),
            offset.shape().as_slice()
        );
        // Four bytes are one little-endian word of eight codes.
        let place: Array = (&[1_u32, 1 << 8, 1 << 16, 1 << 24][..], &[4][..]).try_into()?;
        let words = packed
            .reshape([rows, bytes / 4, 4])?
            .astype(Dtype::Uint32)?
            .try_mul(&place)?
            .sum(&[-1][..], false)?;
        let scale = scale.astype(Dtype::Float32)?;
        let bias = scale.try_mul(&offset.astype(Dtype::Float32)?)?;
        let repeats = GROUP / AFFINE_GROUP;
        tensors.insert(format!("{prefix}.weight"), words);
        tensors.insert(format!("{prefix}.scales"), scale.repeat(repeats, -1)?);
        tensors.insert(format!("{prefix}.biases"), bias.repeat(repeats, -1)?);
    }
    let stray = tensors
        .keys()
        .find(|key| key.ends_with(SCALE) || key.ends_with(OFFSET));
    ensure!(
        stray.is_none(),
        "fractional_q4 parameters without packed weights: {stray:?}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The affine storage dequantizes to the checkpoint's own formula, bit
    /// for bit in FP32.
    #[test]
    fn affine_storage_holds_the_checkpoints_values() -> Result<()> {
        let (rows, columns) = (3, 512);
        let codes: Vec<u8> = (0..rows * columns)
            .map(|i| ((i * 7 + i / 5) % 16) as u8)
            .collect();
        let packed: Vec<u8> = codes
            .chunks(2)
            .map(|pair| pair[0] | (pair[1] << 4))
            .collect();
        let scale: Vec<f32> = (0..rows * 2)
            .map(|i| 0.0078125 + i as f32 / 1024.0)
            .collect();
        let offset: Vec<f32> = (0..rows * 2).map(|i| -7.0 - i as f32 / 128.0).collect();
        let half = |values: &[f32]| -> Result<Array> {
            Ok(Array::try_from((values, &[rows as i32, 2][..]))?.astype(Dtype::Float16)?)
        };
        let mut tensors = HashMap::from([
            (
                "p.weight_packed".to_owned(),
                Array::try_from((packed.as_slice(), &[rows as i32, columns as i32 / 2][..]))?,
            ),
            ("p.weight_scale".to_owned(), half(&scale)?),
            ("p.weight_offset".to_owned(), half(&offset)?),
            (
                "norm.weight".to_owned(),
                Array::zeros([4], Dtype::Bfloat16)?,
            ),
        ]);
        into_affine(&mut tensors)?;
        let mut keys: Vec<&str> = tensors.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["norm.weight", "p.biases", "p.scales", "p.weight"]);
        assert_eq!(tensors["p.weight"].dtype(), Dtype::Uint32);
        assert_eq!(tensors["p.scales"].shape().as_slice(), &[3, 4]);
        let dense = mlx::quantization::dequantize(
            &tensors["p.weight"],
            &tensors["p.scales"],
            Some(&tensors["p.biases"]),
            Some(AFFINE_GROUP),
            Some(4),
            "affine",
            None,
            Some(Dtype::Float32),
        )?
        .to_vec::<f32>()?;
        for (i, value) in dense.iter().enumerate() {
            let group = i / columns * 2 + i % columns / 256;
            let expected = (f32::from(codes[i]) + offset[group]) * scale[group];
            assert_eq!(value.to_bits(), expected.to_bits(), "weight {i}");
        }
        Ok(())
    }

    #[test]
    fn other_variants_of_the_format_are_refused() {
        let config = |group: i64| {
            serde_json::json!({"quantization_config": {
                "quant_method": "fractional_q4", "bits": 4, "group_size": group, "format": "packed"
            }})
        };
        assert!(declared(&config(256)).unwrap());
        assert!(declared(&config(128)).is_err());
        assert!(!declared(&serde_json::json!({"quantization": {"bits": 4}})).unwrap());
    }
}
