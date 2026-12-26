//! Correctness-first text QSA. Completed blocks pool raw indexer keys before
//! normalization and RoPE; incomplete tails remain visible causally. State
//! snapshots clone handles and include every auxiliary indexer tensor.
//!
//! Keys, values and raw indexer keys are append-only [`History`] buffers, so
//! a decode token is written in place. A forward's own rollback point keeps
//! no handle of them (see [`QsaState::rollback_point`]); a snapshot does, and
//! the next write then copies.
use super::{
    config::FlashTextConfig,
    history::{self, History},
    math::{grouped_residual_rms_on, GroupedRms},
};
use crate::models::flash_core::index_scores;
use crate::models::flash_core::qsa_state::append;
pub use crate::models::flash_core::qsa_state::{QsaRollback, QsaState};
use crate::{
    core::weights::WeightSource,
    nn::{Linear, Mrope},
};
use anyhow::{ensure, Context, Result};
use mlx::ops::{
    binary::{divide_on, maximum_on, multiply_on},
    shape::{concatenate_on, transpose_axes_on},
};
use mlx::{Array, Dtype, StreamOrDevice};

pub struct QsaAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    index: Linear,
    q_norm: GroupedRms,
    k_norm: GroupedRms,
    index_q_norm: GroupedRms,
    index_k_norm: GroupedRms,
    rope: Mrope,
    index_rope: Mrope,
    cfg: FlashTextConfig,
    /// Dense fallback mask/scores are allowed only inside this reservation.
    scratch_bytes: usize,
    /// Prefill with the M5 kernels: the tensor-unit kernel, and the grouped
    /// kernel whose 1024-thread groups are qualified on M5 GPUs only.
    grouped_prefill: bool,
}

/// Whether prefill scores index blocks on the GPU tensor units, which the
/// shared scoring kernel needs.
fn tensor_index_prefill() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        index_scores::tensor_prefill()
            && crate::nn::m5_affine4::tensor_unit_available()
            && mlx::metal::nax_available().unwrap_or(false)
    })
}

/// Whether single-token decode reads only the selected pages.
/// `IRONMLX_FLASH_SPARSE_DECODE=dense` keeps the masked native attention.
fn sparse_decode() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE
        .get_or_init(|| std::env::var("IRONMLX_FLASH_SPARSE_DECODE").map_or(true, |m| m != "dense"))
}

/// Indexed prefill attention on an M5 GPU: the tensor-unit kernel, or with
/// `IRONMLX_FLASH_QSA_PREFILL=grouped` the SIMD grouped kernel.
fn m5_prefill_on(
    q: &Array,
    k: &Array,
    v: &Array,
    selected: &Array,
    ends: &Array,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Option<Array>> {
    static TENSOR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let tensor = *TENSOR.get_or_init(|| {
        std::env::var("IRONMLX_FLASH_QSA_PREFILL").map_or(true, |m| m != "grouped")
    });
    if tensor {
        if let Some(out) = crate::models::flash_core::qsa_tensor_prefill::prefill_on(
            q, k, v, selected, ends, ratio, target,
        )? {
            return Ok(Some(out));
        }
    }
    crate::models::flash_core::qsa_grouped_prefill::prefill_on(
        q, k, v, selected, ends, ratio, target,
    )
}

/// Whether this GPU runs the M5 prefill kernels. `IRONMLX_FLASH_QSA_PREFILL
/// =generic` keeps the reference kernel.
fn grouped_prefill() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("IRONMLX_FLASH_QSA_PREFILL").map_or(true, |m| m != "generic")
            && crate::nn::m5_affine4::tensor_unit_available()
            && mlx::metal::nax_available().unwrap_or(false)
    })
}

fn positions(start: i32, length: i32, stride: i32) -> Result<Array> {
    let one: Vec<i32> = (0..length).map(|i| start + i * stride).collect();
    let mut all = Vec::with_capacity(one.len() * 3);
    for _ in 0..3 {
        all.extend_from_slice(&one);
    }
    Ok(Array::try_from((all.as_slice(), [3, 1, length]))?)
}

/// Flag slot written by every pick of one decode row: its block index, or the
/// spare slot `blocks` for a sentinel or an index past the completed blocks.
/// The scatter that consumes these slots has no bounds check.
fn decode_slots_on(selected: &Array, blocks: i32, target: StreamOrDevice) -> Result<Array> {
    // As u32 a negative index is larger than any block index, so one
    // `minimum` sends both out-of-range sides to the spare slot.
    let spare = Array::try_from((&[blocks as u32][..], ()))?;
    Ok(selected
        .astype_on(Dtype::Uint32, target)?
        .minimum_on(&spare, target)?
        .reshape_on([selected.size() as i32], target)?)
}

/// Bool `[1,1,1,total]` mask for one decode row: every selected completed
/// block plus the incomplete tail, built without reading `selected` back to
/// the host. `selected` holds `picks` Int32 block indices with `-1` sentinels.
fn decode_mask_on(
    selected: &Array,
    total: i32,
    ratio: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    let blocks = total / ratio;
    let index = decode_slots_on(selected, blocks, target)?;
    let flags = mlx::ops::indexing::put_along_axis_on(
        &Array::zeros_on([blocks + 1], Dtype::Bool, target)?,
        &index,
        &Array::try_from((&[true][..], ()))?,
        0,
        target,
    )?;
    let mut row =
        mlx::ops::shape::repeat_on(&flags.slice_on([0], [blocks], target)?, ratio, 0, target)?;
    let tail = total - blocks * ratio;
    if tail > 0 {
        let visible = Array::try_from((vec![true; tail as usize].as_slice(), [tail]))?;
        row = concatenate_on(&[&row, &visible], 0, target)?;
    }
    Ok(row.reshape_on([1, 1, 1, total], target)?)
}

impl QsaAttention {
    pub fn from_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        scratch_bytes: usize,
    ) -> Result<Self> {
        let linear = |name| Linear::from_loader(source, &format!("{prefix}.{name}"));
        let norm = |name, group| {
            GroupedRms::new(
                source.tensor(&format!("{prefix}.{name}.weight"))?,
                group,
                cfg.rms_norm_eps,
            )
        };
        let rope = &cfg.rope_parameters;
        let rotary = cfg.head_dim as f32 * rope.partial_rotary_factor;
        let projections = [
            linear("q_proj")?,
            linear("k_proj")?,
            linear("v_proj")?,
            linear("indexer.index_qk_proj")?,
        ];
        let [q, k, v, index] = projections;
        Ok(Self {
            q,
            k,
            v,
            out: linear("o_proj")?,
            index,
            q_norm: norm("q_norm", cfg.head_dim)?,
            k_norm: norm("k_norm", cfg.head_dim)?,
            index_q_norm: norm("indexer.q_layernorm", cfg.indexer_head_dim)?,
            index_k_norm: norm("indexer.k_layernorm", cfg.indexer_head_dim)?,
            rope: Mrope::new_reference_power(
                cfg.head_dim,
                rope.rope_theta,
                rope.partial_rotary_factor,
                &rope.mrope_section,
                true,
            )?,
            index_rope: Mrope::new_reference_power(
                cfg.indexer_head_dim,
                rope.rope_theta,
                rotary / cfg.indexer_head_dim as f32,
                &rope.mrope_section,
                true,
            )?,
            cfg: cfg.clone(),
            scratch_bytes,
            grouped_prefill: grouped_prefill(),
        })
    }

    /// Whether this decode step attends through the sparse decode kernel,
    /// which reads only the selected pages of a resident history.
    fn indexed_decode(&self, state: &QsaState, seq: i32, verify: bool, dtype: Dtype) -> bool {
        let cfg = &self.cfg;
        seq == 1
            && !verify
            && sparse_decode()
            // Two-pass decode lengths, with the page bitmap within the
            // threadgroup memory budget.
            && (4095..512 * 1024).contains(&state.offset)
            && cfg.indexer_compress_ratio == 4
            && cfg.head_dim == 256
            && cfg.num_key_value_heads == 2
            && dtype == Dtype::Bfloat16
            && !state.uses_paged_at(state.offset + seq, cfg.num_key_value_heads, cfg.head_dim)
    }

    /// Block selection of this chunk, and for an indexed decode step the
    /// page bitmap when the selection produced one.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn sparse_mask_on(
        &self,
        projected: &Array,
        state: &mut QsaState,
        seq: i32,
        chunk_positions: &Array,
        verify: bool,
        indexed: bool,
        target: StreamOrDevice,
    ) -> Result<(Option<Array>, Option<Array>, Option<Array>)> {
        let cfg = &self.cfg;
        let hd = cfg.indexer_head_dim;
        let heads = cfg.indexer_n_heads;
        let projected = projected.reshape_on([1, seq, heads + 1, hd], target)?;
        let raw = projected
            .slice(&[0, 0, heads, 0][..], &[1, seq, heads + 1, hd][..])?
            .reshape_on([1, seq, hd], target)?;
        let frozen = state
            .raw_prefix
            .as_ref()
            .map_or(0, |a| a.shape().as_slice()[1]);
        history::append_on(
            &mut state.raw_index_keys,
            &raw,
            1,
            state.cap - frozen,
            target,
        )?;
        // Read by position below the history length, so spare rows are fine.
        let raw = state.raw_index_keys.as_ref().unwrap().buffer().clone();
        let total = state.offset + seq;
        let ratio = cfg.indexer_compress_ratio;
        let blocks = total / ratio;
        let picks = cfg.indexer_budget / ratio;
        if blocks <= picks {
            if seq == 1 {
                return Ok((None, None, None));
            }
            let mut selected = Vec::with_capacity(seq as usize * picks as usize);
            for t in 0..seq {
                let complete = (state.offset + t + 1) / ratio;
                selected.extend(std::iter::repeat_n(-1_i32, (picks - complete) as usize));
                selected.extend(0..complete);
            }
            return Ok((
                None,
                Some(Array::try_from((selected.as_slice(), [1, seq, picks]))?),
                None,
            ));
        }
        // Block scores take `seq * total * 4` bytes. An image keeps its whole
        // placeholder run in one prefill chunk, which can exceed the reserved
        // scratch; such chunks score and select their query rows in tiles.
        // Every row's selection depends only on its own position, so tiling
        // returns the same blocks.
        let row_bytes = (total as usize)
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("QSA scratch overflow"))?;
        let tile_rows = (self.scratch_bytes / row_bytes)
            .min(i32::MAX as usize / total as usize)
            .min(seq as usize) as i32;
        ensure!(tile_rows > 0, "QSA mask exceeds scratch reservation");
        let query = projected.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let query = {
            let query = grouped_residual_rms_on(&query, &self.index_q_norm, target)?;
            let query = transpose_axes_on(&query, [0, 2, 1, 3], target)?;
            let (cos, sin) = self.index_rope.cos_sin(chunk_positions)?;
            self.index_rope.apply(&query, &query, &cos, &sin)?.0
        };
        let count = |a: &Option<Array>| a.as_ref().map_or(0, |v| v.shape().as_slice()[2]);
        let previous = count(&state.block_keys) + count(&state.block_tail);
        ensure!(previous <= blocks, "QSA block cache exceeds raw history");
        if previous < blocks {
            let raw = raw.slice_on(
                [0, previous * ratio - frozen, 0],
                [1, blocks * ratio - frozen, hd],
                target,
            )?;
            let start = previous * ratio;
            let frozen_positions = state
                .position_prefix
                .as_ref()
                .map_or(0, |p| p.shape().as_slice()[2]);
            // A restored prefix can lack a pooled index. Reconstruct only when
            // the requested interval crosses the frozen position boundary.
            let complete;
            let (history, origin) = if start < frozen_positions {
                complete = state.position_history_on(target)?;
                (complete.as_ref().context("QSA position history")?, 0)
            } else {
                (
                    state.positions.as_ref().context("QSA position tail")?,
                    frozen_positions,
                )
            };
            let block_positions = mlx::ops::indexing::slice_strided_on(
                history,
                &[0, 0, start - origin][..],
                &[3, 1, blocks * ratio - origin][..],
                &[1, 1, ratio][..],
                target,
            )?;
            let pooled = raw
                .reshape_on([1, blocks - previous, ratio, hd], target)?
                .astype_on(Dtype::Float32, target)?
                .mean_on(2, false, target)?
                .astype_on(raw.dtype(), target)?;
            let pooled = grouped_residual_rms_on(&pooled, &self.index_k_norm, target)?
                .reshape_on([1, 1, blocks - previous, hd], target)?;
            let (cos, sin) = self.index_rope.cos_sin(&block_positions)?;
            let (pooled, _) = self.index_rope.apply(&pooled, &pooled, &cos, &sin)?;
            if state.raw_prefix.is_some() && state.block_keys.is_some() {
                state.block_tail = Some(append(&state.block_tail, &pooled, 2, target)?);
            } else {
                state.block_keys = Some(append(&state.block_keys, &pooled, 2, target)?);
            }
        }
        state.retained_block_ratio = None;
        ensure!(state.block_keys.is_some(), "missing pooled QSA keys");
        // Selects blocks for `rows` query rows whose first row sits at
        // `offset`; `query` holds exactly those rows on axis 2. Prefill rows
        // score on the shared fused kernels and select with the shared page
        // selection, which keeps the same pages as the partition below in
        // logical page order. Decode and verification windows keep the
        // partition.
        let select_rows = |query: &Array, offset: i32, rows: i32| -> Result<_> {
            let prefill = !verify && rows > 4;
            let pooled = state
                .pooled_keys_on(target)?
                .context("missing pooled QSA keys")?;
            // The decode score kernel rounds as MLX's FP32 matmul does.
            let fused = if prefill && tensor_index_prefill() {
                index_scores::prefill_on(query, &pooled, target)?
                    .map(|(scores, peaks)| (scores, Some(peaks)))
            } else if indexed {
                let prefix = state
                    .block_keys
                    .as_ref()
                    .context("missing pooled QSA keys")?;
                index_scores::compute(query, prefix, state.block_tail.as_ref(), target)?
                    .map(|scores| (scores, None))
            } else {
                None
            };
            let (scores, peaks) = if let Some(scored) = fused {
                scored
            } else {
                let keys_t = transpose_axes_on(
                    &pooled.astype_on(Dtype::Float32, target)?,
                    [0, 1, 3, 2],
                    target,
                )?;
                let scores = mlx::ops::matmul::matmul_on(
                    &query.astype_on(Dtype::Float32, target)?,
                    &keys_t,
                    target,
                )?;
                let reduced = if prefill {
                    index_scores::reduce_heads(&scores, hd, target)?
                } else {
                    None
                };
                let scores = if let Some(scores) = reduced {
                    scores
                } else {
                    let zero = Array::try_from((&[0f32][..], ()))?;
                    let scores = maximum_on(&scores, &zero, target)?.sum_on(1, false, target)?;
                    let scale = Array::try_from((&[(hd as f32).sqrt()][..], ()))?;
                    divide_on(&scores, &scale, target)?
                };
                (scores, None)
            };
            if prefill || indexed {
                let start = Array::try_from((&[offset][..], [1]))?;
                return index_scores::select_blocks_on(
                    &scores,
                    peaks.as_ref(),
                    offset,
                    rows,
                    ratio,
                    picks,
                    &start,
                    target,
                );
            }
            let mut valid = Vec::with_capacity((rows * blocks) as usize);
            for t in 0..rows {
                for block in 0..blocks {
                    valid.push(block < (offset + t + 1) / ratio);
                }
            }
            let valid = Array::try_from((valid.as_slice(), [1, rows, blocks]))?;
            let neginf = Array::try_from((&[f32::NEG_INFINITY][..], ()))?;
            let scores = mlx::ops::indexing::where_on(&valid, &scores, &neginf, target)?;
            let selected = mlx::ops::sort::argpartition_on(&scores, -picks, -1, target)?
                .slice(&[0, 0, blocks - picks][..], &[1, rows, blocks][..])?
                .astype_on(Dtype::Int32, target)?;
            // Sentinels must precede real blocks after sorting, including future
            // blocks invalidated independently for every causal query position.
            let counts: Vec<i32> = (0..rows).map(|t| (offset + t + 1) / ratio).collect();
            let counts = Array::try_from((counts.as_slice(), [1, rows, 1]))?;
            let valid = selected.less_on(&counts, target)?;
            let sentinel = Array::try_from((&[-1_i32][..], ()))?;
            Ok((
                mlx::ops::indexing::where_on(&valid, &selected, &sentinel, target)?,
                None,
            ))
        };
        let (selected, flags) = if tile_rows >= seq {
            select_rows(&query, state.offset, seq)?
        } else {
            // Even tiles keep every tile a multi-row prefill selection, which
            // has no decode flags. Each tile is evaluated before the next is
            // scored so only one tile's scores are alive.
            let tiles = (seq + tile_rows - 1) / tile_rows;
            let step = (seq + tiles - 1) / tiles;
            let dims = query.shape().as_slice().to_vec();
            ensure!(dims.len() == 4 && dims[2] == seq, "QSA index query layout");
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut start = 0;
            while start < seq {
                let rows = step.min(seq - start);
                let rows_query = query.slice_on(
                    [0, 0, start, 0],
                    [dims[0], dims[1], start + rows, dims[3]],
                    target,
                )?;
                let (part, _) = select_rows(&rows_query, state.offset + start, rows)?;
                mlx::transforms::eval(&[&part])?;
                parts.push(part);
                start += rows;
            }
            let parts = parts.iter().collect::<Vec<_>>();
            (mlx::ops::shape::concatenate_on(&parts, 1, target)?, None)
        };
        if seq > 1 || indexed || state.uses_paged_at(total, cfg.num_key_value_heads, cfg.head_dim) {
            return Ok((None, Some(selected), flags));
        }
        Ok((
            Some(decode_mask_on(&selected, total, ratio, target)?),
            Some(selected),
            None,
        ))
    }

    pub fn forward_on(
        &self,
        input: &Array,
        cache: &mut QsaState,
        target: StreamOrDevice,
    ) -> Result<Array> {
        self.forward_positions_on(input, cache, None, target)
    }

    pub fn forward_positions_on(
        &self,
        input: &Array,
        cache: &mut QsaState,
        position_ids: Option<&Array>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        self.forward_window_on(input, cache, position_ids, false, target)
    }

    pub(super) fn forward_window_on(
        &self,
        input: &Array,
        cache: &mut QsaState,
        position_ids: Option<&Array>,
        verify: bool,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let shape = input.shape();
        let dims = shape.as_slice();
        ensure!(
            dims.len() == 3 && dims[0] == 1 && dims[1] > 0 && dims[2] == self.cfg.hidden_size,
            "initial text QSA qualification path requires B1 [1,S,hidden]"
        );
        let seq = dims[1];
        ensure!(
            cache
                .offset
                .checked_add(seq)
                .is_some_and(|n| n <= cache.cap),
            "QSA context capacity exceeded"
        );
        let chunk_positions = match position_ids {
            Some(ids) => {
                ensure!(
                    ids.shape().as_slice() == [3, 1, seq],
                    "QSA positions must be [3,1,S]"
                );
                ids.clone()
            }
            None => positions(cache.offset, seq, 1)?,
        };
        let mut state = cache.clone();
        state.append_positions_on(
            &chunk_positions,
            false,
            self.cfg.indexer_compress_ratio,
            target,
        )?;
        let cfg = &self.cfg;
        let heads = cfg.num_attention_heads;
        let kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let query = self.q.forward_on(input, target)?;
        let key = self.k.forward_on(input, target)?;
        let value = self.v.forward_on(input, target)?;
        let index = self.index.forward_on(input, target)?;

        let q_gate = query.reshape_on([1, seq, heads, 2 * hd], target)?;
        let q = q_gate.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let gate = q_gate.slice(&[0, 0, 0, hd][..], &[1, seq, heads, 2 * hd][..])?;
        let k = key.reshape_on([1, seq, kv, hd], target)?;
        let indexed = self.indexed_decode(&state, seq, verify, q.dtype());
        let (mask, selected, flags) = self.sparse_mask_on(
            &index,
            &mut state,
            seq,
            &chunk_positions,
            verify,
            indexed,
            target,
        )?;
        let (q, k) = {
            let q = transpose_axes_on(
                &grouped_residual_rms_on(&q, &self.q_norm, target)?,
                [0, 2, 1, 3],
                target,
            )?;
            let k = transpose_axes_on(
                &grouped_residual_rms_on(&k, &self.k_norm, target)?,
                [0, 2, 1, 3],
                target,
            )?;
            let (cos, sin) = self.rope.cos_sin(&chunk_positions)?;
            self.rope.apply(&q, &k, &cos, &sin)?
        };
        let v = value.reshape_on([1, seq, kv, hd], target)?;
        let v = transpose_axes_on(&v, [0, 2, 1, 3], target)?;
        // Only the segmented layout keeps a resident prefix; Flash-Next
        // attends over one contiguous history.
        if state.resident_prefix.is_some() {
            let (pk, pv) = state.resident_kv_on(target)?;
            state.keys = Some(History::exact(pk, 2)?);
            state.values = Some(History::exact(pv, 2)?);
            state.resident_prefix = None;
        }
        let attended = if state.uses_paged_at(state.offset + seq, kv, hd) {
            #[cfg(unix)]
            {
                let mut history = if let Some(history) = state.paged.take() {
                    history
                } else {
                    let mut history = super::paged_qsa::PagedQsa::new(
                        state.active.clone().expect("active QSA policy"),
                        kv,
                        hd,
                        cfg.indexer_compress_ratio,
                        false,
                    )?;
                    if let (Some(k), Some(v)) = (&state.keys, &state.values) {
                        history.append(&k.exact_on(target)?, &v.exact_on(target)?, target)?;
                    }
                    history
                };
                history.append(&k, &v, target)?;
                let prefill = GroupedPrefill {
                    ratio: cfg.indexer_compress_ratio,
                    target,
                };
                let output = history.attention(
                    &q,
                    selected.as_ref(),
                    state.offset,
                    (hd as f32).powf(-0.5),
                    (self.grouped_prefill && !verify)
                        .then_some(&prefill as &dyn super::paged_qsa::PagedPrefill),
                    target,
                )?;
                state.paged = Some(history);
                state.keys = None;
                state.values = None;
                output
            }
            #[cfg(not(unix))]
            {
                unreachable!()
            }
        } else {
            let tail_cap = state.cap
                - state
                    .resident_prefix
                    .as_ref()
                    .map_or(0, |(pk, _)| pk.shape().as_slice()[2]);
            // Prefill chunks write into spare rows instead of copying the
            // whole history at every chunk; the prefill kernels read the
            // buffer itself. Verification and decode keep their appends.
            let prefill = !verify && seq > 1;
            let append = if prefill {
                history::append_reserving_on
            } else {
                history::append_on
            };
            append(&mut state.keys, &k, 2, tail_cap, target)?;
            append(&mut state.values, &v, 2, tail_cap, target)?;
            // These may be strided views, which the single-query attention
            // kernels read in place.
            let k = state.keys.as_ref().unwrap().view_on(target)?;
            let v = state.values.as_ref().unwrap().view_on(target)?;
            let mode = if mask.is_some() || seq == 1 {
                ""
            } else {
                "causal"
            };
            let attended = if let (true, Some(selected)) = (indexed, selected.as_ref()) {
                // Gated in the kernel. The buffer's spare rows lie past the
                // history, which the kernel never reads.
                let k = state.keys.as_ref().unwrap().buffer().clone();
                let v = state.values.as_ref().unwrap().buffer().clone();
                let gated = crate::models::flash_core::ordinary_sdpa::decode(
                    &q,
                    &gate,
                    &(k.clone(), v.clone()),
                    (&k, &v),
                    selected,
                    flags.as_ref(),
                    state.offset + 1,
                    cfg.indexer_compress_ratio,
                    target,
                )?;
                let gated = transpose_axes_on(&gated, [0, 2, 1, 3], target)?
                    .reshape_on([1, seq, heads * hd], target)?;
                let output = self.out.forward_on(&gated, target)?;
                state.offset += seq;
                *cache = state;
                return Ok(output);
            } else if verify && seq > 1 {
                let selected = selected.as_ref().expect("verify block selection");
                let picks = selected.shape().as_slice()[2];
                let total = state.offset + seq;
                let mut masks = Vec::with_capacity(seq as usize);
                for pos in 0..seq {
                    let end = state.offset + pos + 1;
                    let row = selected.slice(&[0, pos, 0][..], &[1, pos + 1, picks][..])?;
                    let mask = if end / cfg.indexer_compress_ratio <= picks {
                        mlx::ops::constructors::ones_on([1, 1, 1, end], Dtype::Bool, target)?
                    } else {
                        decode_mask_on(&row, end, cfg.indexer_compress_ratio, target)?
                    };
                    masks.push(if end == total {
                        mask
                    } else {
                        let padding = Array::zeros_on([1, 1, 1, total - end], Dtype::Bool, target)?;
                        concatenate_on(&[&mask, &padding], 3, target)?
                    });
                }
                let mask = concatenate_on(&masks.iter().collect::<Vec<_>>(), 2, target)?;
                mlx::fast::scaled_dot_product_attention_on(
                    &q,
                    &k,
                    &v,
                    (hd as f32).powf(-0.5),
                    "",
                    Some(&mask),
                    None,
                    target,
                )?
            } else if seq > 1 {
                let ends: Vec<i32> = (0..seq).map(|t| state.offset + t + 1).collect();
                let ends = Array::try_from((ends.as_slice(), [1, seq]))?;
                let pages = selected.as_ref().expect("prefill selection");
                // Both prefill kernels read only selected positions before
                // each query's end, so they take the buffer with its spare
                // rows as it is.
                let k = state.keys.as_ref().unwrap().buffer();
                let v = state.values.as_ref().unwrap().buffer();
                let grouped = if self.grouped_prefill {
                    m5_prefill_on(&q, k, v, pages, &ends, cfg.indexer_compress_ratio, target)?
                } else {
                    None
                };
                match grouped {
                    Some(attended) => attended,
                    None => super::qsa_kernel::prefill_on(
                        &q,
                        k,
                        v,
                        pages,
                        &ends,
                        (hd as f32).powf(-0.5),
                        cfg.indexer_compress_ratio,
                        target,
                    )?,
                }
            } else {
                mlx::fast::scaled_dot_product_attention_on(
                    &q,
                    &k,
                    &v,
                    (hd as f32).powf(-0.5),
                    mode,
                    mask.as_ref(),
                    None,
                    target,
                )?
            };
            attended
        };
        let attended = transpose_axes_on(&attended, [0, 2, 1, 3], target)?
            .reshape_on([1, seq, heads * hd], target)?;
        let gate = gate.reshape_on([1, seq, heads * hd], target)?;
        let gated = multiply_on(&attended, &gate.sigmoid_on(target)?, target)?;
        let output = self.out.forward_on(&gated, target)?;
        state.offset += seq;
        *cache = state;
        Ok(output)
    }
}

/// The M5 prefill kernels over a paged history that one gather holds;
/// longer histories keep the span fold.
#[cfg(unix)]
struct GroupedPrefill {
    ratio: i32,
    target: StreamOrDevice,
}
#[cfg(unix)]
impl super::paged_qsa::PagedPrefill for GroupedPrefill {
    fn whole(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        selected: &Array,
        ends: &Array,
    ) -> Result<Option<Array>> {
        m5_prefill_on(q, k, v, selected, ends, self.ratio, self.target)
    }
    fn spans<'a>(
        &'a self,
        _q: &'a Array,
        _selected: &Array,
        _ends: &Array,
    ) -> Result<Option<Box<dyn super::paged_qsa::SpanFold + 'a>>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(value: f32, shape: &[i32]) -> Array {
        let count = shape.iter().product::<i32>() as usize;
        Array::try_from((vec![value; count].as_slice(), shape)).unwrap()
    }

    fn read(history: &Option<History>) -> Vec<f32> {
        history
            .as_ref()
            .unwrap()
            .exact_on(().into())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    /// A resident state with two positions, and the three appends one decode
    /// forward makes.
    fn two_positions() -> QsaState {
        let mut state = QsaState::new(4096).unwrap();
        state.keys = Some(History::exact(filled(1.0, &[1, 2, 2, 4]), 2).unwrap());
        state.values = Some(History::exact(filled(2.0, &[1, 2, 2, 4]), 2).unwrap());
        state.raw_index_keys = Some(History::exact(filled(3.0, &[1, 2, 4]), 1).unwrap());
        state.block_keys = Some(filled(4.0, &[1, 1, 1, 4]));
        state.positions = Some(filled(5.0, &[3, 1, 2]));
        state.offset = 2;
        state
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn segmented_qsa_trims_on_both_sides_of_the_prefill_boundary() {
        let target = StreamOrDevice::default();
        let mut state = QsaState::new(4096).unwrap();
        let keys = filled(1.0, &[1, 2, 2048, 1]);
        let values = filled(2.0, &[1, 2, 2048, 1]);
        state.resident_prefix = Some((keys, values));
        state.keys = Some(History::exact(filled(5.0, &[1, 2, 3, 1]), 2).unwrap());
        state.values = Some(History::exact(filled(6.0, &[1, 2, 3, 1]), 2).unwrap());
        state.raw_index_keys = Some(History::exact(filled(3.0, &[1, 2051, 1]), 1).unwrap());
        state.block_keys = Some(filled(4.0, &[1, 1, 512, 1]));
        state.retained_block_ratio = Some(4);
        state.offset = 2051;
        state.freeze_raw_on(4, target).unwrap();
        for offset in [2050, 2048, 2047, 0] {
            state.trim_on(offset, target).unwrap();
            let (k, v) = state.resident_kv_on(target).unwrap();
            assert_eq!(k.shape().as_slice(), [1, 2, offset, 1]);
            assert_eq!(v.shape(), k.shape());
            let got = k.to_vec::<f32>().unwrap();
            for (i, &x) in got.iter().enumerate() {
                assert_eq!(
                    x,
                    if i % (offset as usize) >= 2048 {
                        5.0
                    } else {
                        1.0
                    }
                );
            }
            let raw = state.raw_keys_on(target).unwrap();
            assert_eq!(raw.shape().as_slice(), [1, offset, 1]);
            assert!(raw.to_vec::<f32>().unwrap().iter().all(|&x| x == 3.0));
            assert_eq!(state.resident_prefix.is_some(), offset >= 2048);
            assert_eq!(state.raw_prefix.is_some(), offset >= 2048);
        }
    }

    fn append_one_position(state: &mut QsaState) {
        let target = StreamOrDevice::default();
        history::append_on(
            &mut state.keys,
            &filled(7.0, &[1, 2, 1, 4]),
            2,
            4096,
            target,
        )
        .unwrap();
        history::append_on(
            &mut state.values,
            &filled(8.0, &[1, 2, 1, 4]),
            2,
            4096,
            target,
        )
        .unwrap();
        history::append_on(
            &mut state.raw_index_keys,
            &filled(9.0, &[1, 1, 4]),
            1,
            4096,
            target,
        )
        .unwrap();
        state.block_keys = None;
        state.positions = Some(filled(6.0, &[3, 1, 3]));
        state.offset = 3;
    }

    fn assert_two_positions(state: &QsaState) {
        assert_eq!(state.offset, 2);
        assert_eq!(read(&state.keys), vec![1.0; 16]);
        assert_eq!(read(&state.values), vec![2.0; 16]);
        assert_eq!(read(&state.raw_index_keys), vec![3.0; 8]);
        assert_eq!(
            state.block_keys.as_ref().unwrap().shape().as_slice(),
            [1, 1, 1, 4]
        );
        assert_eq!(
            state.positions.as_ref().unwrap().shape().as_slice(),
            [3, 1, 2]
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn pooled_keys_and_rope_positions_survive_a_segmented_rollback() -> Result<()> {
        let t = StreamOrDevice::default();
        let mut state = QsaState::new(4096)?;
        state.offset = 2048;
        state.block_keys = Some(filled(1., &[1, 1, 512, 1]));
        state.block_tail = Some(filled(2., &[1, 1, 2, 1]));
        state.retained_block_ratio = Some(4);
        state.positions = Some(positions(0, 2048, 1)?);
        state.append_positions_on(&positions(2048, 8, 1)?, true, 4, t)?;
        state.offset += 8;
        for end in [2056, 2052, 2048, 2044] {
            state.trim_on(end, t)?;
            let rope = state.position_history_on(t)?.unwrap().to_vec::<i32>()?;
            assert_eq!(rope, (0..3).flat_map(|_| 0..end).collect::<Vec<_>>());
            let blocks = state.pooled_keys_on(t)?.unwrap().to_vec::<f32>()?;
            assert_eq!(blocks.len(), (end / 4) as usize);
            assert!(blocks
                .iter()
                .enumerate()
                .all(|(i, x)| *x == if i < 512 { 1. } else { 2. }));
        }
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rollback_point_restores_a_forward_that_failed_before_evaluation() {
        let mut state = two_positions();
        let point = state.rollback_point();
        append_one_position(&mut state);
        state.roll_back(&point).unwrap();
        assert_two_positions(&state);
        // The abandoned appends are no longer referenced.
        for history in state.histories() {
            assert!(history
                .as_ref()
                .unwrap()
                .buffer()
                .pending_first_input()
                .is_none());
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rollback_point_restores_a_forward_that_failed_after_evaluation() {
        let mut state = two_positions();
        // Decode has already reserved rows, so this forward writes in place.
        append_one_position(&mut state);
        for history in state.histories() {
            history.as_ref().unwrap().buffer().eval().unwrap();
        }
        state.trim_on(2, ().into()).unwrap();
        state.block_keys = Some(filled(4.0, &[1, 1, 1, 4]));
        let point = state.rollback_point();
        append_one_position(&mut state);
        for history in state.histories() {
            history.as_ref().unwrap().buffer().eval().unwrap();
        }
        state.roll_back(&point).unwrap();
        assert_two_positions(&state);
        // Rolling back again, as nested forwards do, changes nothing.
        state.roll_back(&point).unwrap();
        assert_two_positions(&state);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rollback_point_of_an_empty_state_clears_what_the_forward_added() {
        let mut state = QsaState::new(4096).unwrap();
        let point = state.rollback_point();
        append_one_position(&mut state);
        state.roll_back(&point).unwrap();
        assert_eq!(state.offset, 0);
        assert!(state.histories().into_iter().all(Option::is_none));
        assert!(state.positions.is_none());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rollback_point_holds_no_history_buffer() {
        let state = two_positions();
        let point = state.rollback_point();
        assert!(point.lengths.is_some());
        assert!(point.rest.histories().into_iter().all(Option::is_none));
    }

    /// The host loop the GPU mask replaced, for one decode row.
    fn host_decode_mask(selected: &[i32], total: i32, ratio: i32) -> Vec<bool> {
        let complete = total / ratio;
        let mut row = vec![false; total as usize];
        for &block in selected {
            if block >= 0 && block < complete {
                row[(block * ratio) as usize..((block + 1) * ratio) as usize].fill(true);
            }
        }
        row[(complete * ratio) as usize..].fill(true);
        row
    }

    fn mask(selected: &[i32], total: i32, ratio: i32) -> Vec<bool> {
        let picks = selected.len() as i32;
        let array = Array::try_from((selected, [1, 1, picks])).unwrap();
        let mask = decode_mask_on(&array, total, ratio, ().into()).unwrap();
        assert_eq!(mask.shape().as_slice(), [1, 1, 1, total]);
        assert_eq!(mask.dtype(), Dtype::Bool);
        mask.to_vec::<bool>().unwrap()
    }

    #[test]
    fn decode_mask_matches_host_reference() {
        let spread = |count: i32, last: i32| -> Vec<i32> {
            (0..count).rev().map(|i| i * last / (count - 1)).collect()
        };
        let mut with_sentinels = vec![-1, -1, -1];
        with_sentinels.extend(spread(509, 824));
        // Indices past the completed blocks select nothing, like sentinels.
        let mut past_the_end = vec![825, 830, i32::MAX];
        past_the_end.extend(spread(509, 824));
        let cases: [(Vec<i32>, i32); 6] = [
            (past_the_end, 3301),
            ((1..=512).collect(), 2052),
            ((1..=512).collect(), 2053),
            ((0..=511).collect(), 2055),
            (spread(512, 824), 3301),
            (with_sentinels, 3301),
        ];
        for (selected, total) in cases {
            assert_eq!(selected.len(), 512);
            assert_eq!(
                mask(&selected, total, 4),
                host_decode_mask(&selected, total, 4),
                "total={total}"
            );
        }
        let small = mask(&[2, 0], 14, 4);
        let expected: Vec<bool> = (0..14).map(|column| !(4..8).contains(&column)).collect();
        assert_eq!(small, expected);
    }

    #[test]
    fn decode_slots_stay_inside_the_flag_buffer() {
        let selected = [-1, i32::MIN, 0, 512, 513, 520, i32::MAX];
        let array = Array::try_from((&selected[..], [1, 1, 7])).unwrap();
        let slots = decode_slots_on(&array, 513, ().into()).unwrap();
        assert_eq!(
            slots.astype(Dtype::Int32).unwrap().to_vec::<i32>().unwrap(),
            [513, 513, 0, 512, 513, 513, 513]
        );
    }
}
