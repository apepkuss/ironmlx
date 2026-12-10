//! Indexed prefill attention in which the query heads of one GQA group share
//! each K/V load. The caller passes four-token pages, 512 per query, and a
//! 256-wide head; the group size comes from its own head counts.
use anyhow::Result;
use mlx::{Array, Dtype, MetalKernel, StreamOrDevice};
use std::sync::OnceLock;

/// Query heads one threadgroup serves, all within one GQA group.
const HEADS: i32 = 4;

/// SIMD groups per threadgroup on this GPU. The kernel's registers allow
/// 1024-thread groups on M5; M1 Pro and the CI GPU report a 512-thread
/// pipeline limit, so every other GPU runs 16 groups.
fn simd_groups() -> i32 {
    static GROUPS: OnceLock<i32> = OnceLock::new();
    *GROUPS.get_or_init(|| {
        if crate::nn::m5_affine4::tensor_unit_available()
            && mlx::metal::nax_available().unwrap_or(false)
        {
            32
        } else {
            16
        }
    })
}

/// Attention of `q` `[1, H, S, 256]` over `k`/`v` `[1, KV, L, 256]` at the
/// pages `selected` `[1, S, 512]` before each query's `ends` `[1, S]`.
/// `None` when the layout is not one this kernel serves.
pub(crate) fn prefill_on(
    q: &Array,
    k: &Array,
    v: &Array,
    selected: &Array,
    ends: &Array,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    prefill_with_groups_on(q, k, v, selected, ends, ratio, simd_groups(), target)
}

#[allow(clippy::too_many_arguments)]
fn prefill_with_groups_on(
    q: &Array,
    k: &Array,
    v: &Array,
    selected: &Array,
    ends: &Array,
    ratio: i32,
    groups: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    debug_assert!(groups == 16 || groups == 32);
    let shape = q.shape();
    let &[1, heads, seq, 256] = shape.as_slice() else {
        return Ok(None);
    };
    let ks = k.shape();
    let &[1, kv, len, 256] = ks.as_slice() else {
        return Ok(None);
    };
    if ratio != 4
        || seq <= 1
        || kv <= 0
        || heads % kv != 0
        || (heads / kv) % HEADS != 0
        || q.dtype() != Dtype::Bfloat16
        || v.shape() != ks
        || k.dtype() != q.dtype()
        || v.dtype() != q.dtype()
        || selected.shape().as_slice() != [1, seq, 512]
        || ends.shape().as_slice() != [1, seq]
    {
        return Ok(None);
    }
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qsa_grouped_prefill")
            .inputs(&[
                "queries", "keys", "values", "blocks", "ends", "scale", "ksize", "qlen",
            ])
            .outputs(&["out"])
            // The chunk length arrives as data, so one compiled kernel serves
            // every chunk length.
            .source(
                [
                    "const int Q_LEN = qlen[0];\n",
                    include_str!("qsa_grouped_prefill.metal"),
                ]
                .concat(),
            )
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let pages = selected.astype_on(Dtype::Int32, target)?;
    let ends = ends.astype_on(Dtype::Int32, target)?;
    let scale = Array::try_from((&[1.0f32 / 16.0][..], [1]))?;
    let size = Array::try_from((&[len][..], [1]))?;
    let qlen = Array::try_from((&[seq][..], [1]))?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[q, k, v, &pages, &ends, &scale, &size, &qlen])
        .output_shapes(&[shape])
        .output_dtypes(&[q.dtype()])
        .template_int("HEADS", HEADS)
        .template_int("GROUP", heads / kv)
        .template_int("SG", groups)
        .grid(32 * groups, heads / HEADS * seq, 1)
        .threadgroup(32 * groups, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(Some(out.take_at(0)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
            })
            .collect()
    }

    fn bf16(values: Vec<f32>, shape: &[i32]) -> Array {
        Array::try_from((values.as_slice(), shape))
            .unwrap()
            .astype(Dtype::Bfloat16)
            .unwrap()
    }

    /// Both group sizes the hybrid checkpoints use match the reference kernel
    /// within its summation-order rounding, including rows whose selection is
    /// padded because fewer than 512 pages precede them. Every GPU runs its
    /// own threadgroup width; one that runs 32 SIMD groups also checks 16.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn grouped_prefill_matches_reference() -> Result<()> {
        let widths: &[i32] = if simd_groups() == 32 {
            &[32, 16]
        } else {
            &[16]
        };
        for &groups in widths {
            grouped_prefill_case(groups)?;
        }
        Ok(())
    }

    fn grouped_prefill_case(groups: i32) -> Result<()> {
        let target = StreamOrDevice::default();
        for (heads, len, seq) in [(16, 1300, 96), (24, 1301, 95), (24, 6000, 64)] {
            let offset = len - seq;
            let q = bf16(
                noise((heads * seq * 256) as usize, 1),
                &[1, heads, seq, 256],
            );
            let k = bf16(noise(2 * len as usize * 256, 2), &[1, 2, len, 256]);
            let v = bf16(noise(2 * len as usize * 256, 3), &[1, 2, len, 256]);
            let mut pages = Vec::with_capacity(seq as usize * 512);
            let mut ends = Vec::with_capacity(seq as usize);
            for t in 0..seq {
                let end = offset + t + 1;
                ends.push(end);
                let complete = end / 4;
                let step = (complete as f32 / 512.0).max(1.0);
                let mut row: Vec<i32> = (0..512)
                    .map(|i| (i as f32 * step) as i32)
                    .filter(|&p| p < complete)
                    .collect();
                row.dedup();
                row.resize(512, -1);
                pages.extend(row);
            }
            let pages = Array::try_from((pages.as_slice(), [1, seq, 512]))?;
            let ends = Array::try_from((ends.as_slice(), [1, seq]))?;
            let grouped = prefill_with_groups_on(&q, &k, &v, &pages, &ends, 4, groups, target)?
                .expect("grouped layout")
                .astype(Dtype::Float32)?
                .to_vec::<f32>()?;
            let reference = super::super::qsa_kernel::prefill_on(
                &q,
                &k,
                &v,
                &pages,
                &ends,
                1.0 / 16.0,
                4,
                target,
            )?
            .astype(Dtype::Float32)?
            .to_vec::<f32>()?;
            assert!(grouped.iter().all(|x| x.is_finite()));
            let (mut worst, mut total) = (0f32, 0f64);
            for (a, b) in grouped.iter().zip(&reference) {
                let d = (a - b).abs();
                worst = worst.max(d);
                total += f64::from(d);
            }
            let mean = total / grouped.len() as f64;
            assert!(
                worst <= 4e-3 && mean <= 5e-5,
                "{groups} SIMD groups, heads {heads}, len {len}: max {worst}, mean {mean}"
            );
        }
        Ok(())
    }
}
