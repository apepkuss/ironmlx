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
use crate::{
    core::weights::WeightSource,
    nn::{Linear, Mrope},
};
use anyhow::{ensure, Result};
use mlx::ops::{
    binary::{divide_on, maximum_on, multiply_on},
    shape::{concatenate_on, transpose_axes_on},
};
use mlx::{Array, Dtype, StreamOrDevice};

#[derive(Clone)]
pub struct QsaState {
    /// `[1, kv_heads, positions, head_dim]`.
    pub keys: Option<History>,
    /// `[1, kv_heads, positions, head_dim]`.
    pub values: Option<History>,
    /// `[1, positions, indexer_head_dim]`.
    pub raw_index_keys: Option<History>,
    pub block_keys: Option<Array>,
    pub positions: Option<Array>,
    pub offset: i32,
    #[cfg(unix)]
    pub(crate) active: Option<std::sync::Arc<crate::core::active_pages::ActivePagesPool>>,
    #[cfg(unix)]
    pub(crate) paged: Option<super::paged_qsa::PagedQsa>,
    cap: i32,
}

impl std::fmt::Debug for QsaState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("QsaState")
            .field("offset", &self.offset)
            .field("cap", &self.cap)
            .finish_non_exhaustive()
    }
}

impl QsaState {
    pub fn reset(&mut self) {
        self.keys = None;
        self.values = None;
        self.raw_index_keys = None;
        self.block_keys = None;
        self.positions = None;
        self.offset = 0;
        #[cfg(unix)]
        {
            self.paged = None;
        }
    }
    pub(crate) fn set_cap(&mut self, cap: i32) -> Result<()> {
        ensure!(
            cap > 0 && (0..=cap).contains(&self.offset),
            "QSA snapshot exceeds destination capacity"
        );
        self.cap = cap;
        Ok(())
    }
    pub fn new(cap: i32) -> Result<Self> {
        ensure!(cap > 0, "QSA cache capacity must be positive");
        Ok(Self {
            keys: None,
            values: None,
            raw_index_keys: None,
            block_keys: None,
            positions: None,
            offset: 0,
            #[cfg(unix)]
            active: None,
            #[cfg(unix)]
            paged: None,
            cap,
        })
    }
    #[cfg(unix)]
    pub fn with_active_pages(
        mut self,
        pool: std::sync::Arc<crate::core::active_pages::ActivePagesPool>,
    ) -> Self {
        self.active = Some(pool);
        self
    }
    fn uses_paged_at(&self, end: i32, heads: i32, dim: i32) -> bool {
        #[cfg(unix)]
        {
            self.paged.is_some()
                || self.active.as_ref().is_some_and(|pool| {
                    (end as usize)
                        .saturating_mul(heads as usize)
                        .saturating_mul(dim as usize)
                        .saturating_mul(4)
                        > pool
                            .config
                            .cache_bytes
                            .max(4096 * heads as usize * dim as usize * 4)
                })
        }
        #[cfg(not(unix))]
        {
            let _ = (end, heads, dim);
            false
        }
    }
    /// Rollback trims all token histories and invalidates pooled blocks.
    pub fn trim_on(&mut self, offset: i32, target: StreamOrDevice) -> Result<()> {
        ensure!(
            (0..=self.offset).contains(&offset),
            "invalid QSA rollback offset"
        );
        let positions = self
            .positions
            .as_ref()
            .map(|x| {
                mlx::ops::indexing::slice_strided_on(
                    x,
                    &[0, 0, 0][..],
                    &[3, 1, offset][..],
                    &[1, 1, 1][..],
                    target,
                )
            })
            .transpose()?;
        let mut histories = [
            self.keys.clone(),
            self.values.clone(),
            self.raw_index_keys.clone(),
        ];
        for history in histories.iter_mut().flatten() {
            history.truncate(offset)?;
        }
        #[cfg(unix)]
        if let Some(history) = self.paged.as_mut() {
            history.trim(offset as usize)?;
        }
        let [keys, values, index] = histories;
        self.keys = keys;
        self.values = values;
        self.raw_index_keys = index;
        self.positions = positions;
        self.block_keys = None;
        self.offset = offset;
        Ok(())
    }

    fn histories(&self) -> [&Option<History>; 3] {
        [&self.keys, &self.values, &self.raw_index_keys]
    }

    /// What one forward needs to put this state back if it fails. A resident
    /// state gives up its history handles here: a forward only appends to
    /// them, so their lengths are enough, and a handle kept across the
    /// forward would force every append to copy the whole history. A state
    /// that can move its history to pages keeps a full copy of the handles.
    pub(crate) fn rollback_point(&self) -> QsaRollback {
        #[cfg(unix)]
        if self.active.is_some() || self.paged.is_some() {
            return QsaRollback {
                rest: self.clone(),
                lengths: None,
            };
        }
        let lengths = self.histories().map(|h| h.as_ref().map(History::len));
        let mut rest = self.clone();
        rest.keys = None;
        rest.values = None;
        rest.raw_index_keys = None;
        QsaRollback {
            rest,
            lengths: Some(lengths),
        }
    }

    /// Restores the state `point` was taken from. Only valid for a point of
    /// this state, with at most one forward in between.
    pub(crate) fn roll_back(&mut self, point: &QsaRollback) -> Result<()> {
        let Some(lengths) = point.lengths else {
            *self = point.rest.clone();
            return Ok(());
        };
        ensure!(
            self.histories()
                .into_iter()
                .zip(lengths)
                .all(|(history, len)| history.is_some() || len.is_none()),
            "QSA history vanished during a forward"
        );
        let current = [
            self.keys.take(),
            self.values.take(),
            self.raw_index_keys.take(),
        ];
        let mut restored = Vec::with_capacity(3);
        for (history, len) in current.into_iter().zip(lengths) {
            restored.push(match (history, len) {
                (_, None) => None,
                (Some(mut history), Some(len)) => {
                    history.undo_append(len)?;
                    Some(history)
                }
                (None, Some(_)) => unreachable!("checked above"),
            });
        }
        *self = point.rest.clone();
        self.raw_index_keys = restored.pop().unwrap();
        self.values = restored.pop().unwrap();
        self.keys = restored.pop().unwrap();
        Ok(())
    }
}

/// See [`QsaState::rollback_point`].
#[derive(Clone)]
pub struct QsaRollback {
    /// The state, without its histories when `lengths` is set.
    rest: QsaState,
    /// Lengths of keys, values and raw indexer keys; `None` for an absent one.
    lengths: Option<[Option<i32>; 3]>,
}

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

fn append(old: &Option<Array>, new: &Array, axis: i32, target: StreamOrDevice) -> Result<Array> {
    Ok(match old {
        Some(old) => concatenate_on(&[old, new], axis, target)?,
        None => new.clone(),
    })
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
        Ok(Self {
            q: linear("q_proj")?,
            k: linear("k_proj")?,
            v: linear("v_proj")?,
            out: linear("o_proj")?,
            index: linear("indexer.index_qk_proj")?,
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
        })
    }

    fn sparse_mask_on(
        &self,
        projected: &Array,
        state: &mut QsaState,
        seq: i32,
        chunk_positions: &Array,
        target: StreamOrDevice,
    ) -> Result<(Option<Array>, Option<Array>)> {
        let cfg = &self.cfg;
        let hd = cfg.indexer_head_dim;
        let heads = cfg.indexer_n_heads;
        let projected = projected.reshape_on([1, seq, heads + 1, hd], target)?;
        let raw = projected
            .slice(&[0, 0, heads, 0][..], &[1, seq, heads + 1, hd][..])?
            .reshape_on([1, seq, hd], target)?;
        history::append_on(&mut state.raw_index_keys, &raw, 1, state.cap, target)?;
        // Read by position below the history length, so spare rows are fine.
        let raw = state.raw_index_keys.as_ref().unwrap().buffer().clone();
        let total = state.offset + seq;
        let ratio = cfg.indexer_compress_ratio;
        let blocks = total / ratio;
        let picks = cfg.indexer_budget / ratio;
        if blocks <= picks {
            if seq == 1 {
                return Ok((None, None));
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
            ));
        }
        let required = (seq as usize)
            .checked_mul(total as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("QSA scratch overflow"))?;
        ensure!(
            required <= self.scratch_bytes && required / 4 <= i32::MAX as usize,
            "QSA mask exceeds scratch reservation; chunk prefill"
        );
        let query = projected.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let query = grouped_residual_rms_on(&query, &self.index_q_norm, target)?;
        let query = transpose_axes_on(&query, [0, 2, 1, 3], target)?;
        let (cos, sin) = self.index_rope.cos_sin(chunk_positions)?;
        let (query, _) = self.index_rope.apply(&query, &query, &cos, &sin)?;
        let previous = state
            .block_keys
            .as_ref()
            .map_or(0, |x| x.shape().as_slice()[2]);
        ensure!(previous <= blocks, "QSA block cache exceeds raw history");
        let pooled = if previous < blocks {
            let pooled = raw
                .slice(&[0, previous * ratio, 0][..], &[1, blocks * ratio, hd][..])?
                .reshape_on([1, blocks - previous, ratio, hd], target)?
                .astype_on(Dtype::Float32, target)?
                .mean_on(2, false, target)?
                .astype_on(raw.dtype(), target)?;
            let pooled = grouped_residual_rms_on(&pooled, &self.index_k_norm, target)?
                .reshape_on([1, 1, blocks - previous, hd], target)?;
            let block_positions = mlx::ops::indexing::slice_strided_on(
                state.positions.as_ref().expect("QSA position history"),
                &[0, 0, previous * ratio][..],
                &[3, 1, blocks * ratio][..],
                &[1, 1, ratio][..],
                target,
            )?;
            let (cos, sin) = self.index_rope.cos_sin(&block_positions)?;
            let (pooled, _) = self.index_rope.apply(&pooled, &pooled, &cos, &sin)?;
            append(&state.block_keys, &pooled, 2, target)?
        } else {
            state.block_keys.as_ref().unwrap().clone()
        };
        state.block_keys = Some(pooled.clone());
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
        let zero = Array::try_from((&[0f32][..], ()))?;
        let scores = maximum_on(&scores, &zero, target)?.sum_on(1, false, target)?;
        let scale = Array::try_from((&[(hd as f32).sqrt()][..], ()))?;
        let scores = divide_on(&scores, &scale, target)?;
        let mut valid = Vec::with_capacity((seq * blocks) as usize);
        for t in 0..seq {
            for block in 0..blocks {
                valid.push(block < (state.offset + t + 1) / ratio);
            }
        }
        let valid = Array::try_from((valid.as_slice(), [1, seq, blocks]))?;
        let neginf = Array::try_from((&[f32::NEG_INFINITY][..], ()))?;
        let scores = mlx::ops::indexing::where_on(&valid, &scores, &neginf, target)?;
        let selected = mlx::ops::sort::argpartition_on(&scores, -picks, -1, target)?
            .slice(&[0, 0, blocks - picks][..], &[1, seq, blocks][..])?
            .astype_on(Dtype::Int32, target)?;
        // Sentinels must precede real blocks after sorting, including future
        // blocks invalidated independently for every causal query position.
        let counts: Vec<i32> = (0..seq).map(|t| (state.offset + t + 1) / ratio).collect();
        let counts = Array::try_from((counts.as_slice(), [1, seq, 1]))?;
        let valid = selected.less_on(&counts, target)?;
        let sentinel = Array::try_from((&[-1_i32][..], ()))?;
        let selected = mlx::ops::indexing::where_on(&valid, &selected, &sentinel, target)?;
        if seq > 1 || state.uses_paged_at(total, cfg.num_key_value_heads, cfg.head_dim) {
            return Ok((None, Some(selected)));
        }
        Ok((
            Some(decode_mask_on(&selected, total, ratio, target)?),
            Some(selected),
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
        state.positions = Some(append(&state.positions, &chunk_positions, 2, target)?);
        let (mask, selected) = self.sparse_mask_on(
            &self.index.forward_on(input, target)?,
            &mut state,
            seq,
            &chunk_positions,
            target,
        )?;
        let cfg = &self.cfg;
        let heads = cfg.num_attention_heads;
        let kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let q_gate = self
            .q
            .forward_on(input, target)?
            .reshape_on([1, seq, heads, 2 * hd], target)?;
        let q = q_gate.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let gate = q_gate
            .slice(&[0, 0, 0, hd][..], &[1, seq, heads, 2 * hd][..])?
            .reshape_on([1, seq, heads * hd], target)?;
        let q = grouped_residual_rms_on(&q, &self.q_norm, target)?;
        let k = self
            .k
            .forward_on(input, target)?
            .reshape_on([1, seq, kv, hd], target)?;
        let k = grouped_residual_rms_on(&k, &self.k_norm, target)?;
        let q = transpose_axes_on(&q, [0, 2, 1, 3], target)?;
        let k = transpose_axes_on(&k, [0, 2, 1, 3], target)?;
        let v = self
            .v
            .forward_on(input, target)?
            .reshape_on([1, seq, kv, hd], target)?;
        let v = transpose_axes_on(&v, [0, 2, 1, 3], target)?;
        let (cos, sin) = self.rope.cos_sin(&chunk_positions)?;
        let (q, k) = self.rope.apply(&q, &k, &cos, &sin)?;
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
                    )?;
                    if let (Some(k), Some(v)) = (&state.keys, &state.values) {
                        history.append(&k.exact_on(target)?, &v.exact_on(target)?, target)?;
                    }
                    history
                };
                history.append(&k, &v, target)?;
                let output = history.attention(
                    &q,
                    selected.as_ref(),
                    state.offset,
                    (hd as f32).powf(-0.5),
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
            history::append_on(&mut state.keys, &k, 2, state.cap, target)?;
            history::append_on(&mut state.values, &v, 2, state.cap, target)?;
            // A multi-token append leaves exact arrays for the prefill
            // kernel. After a single token these may be strided views, which
            // the single-query attention kernels read in place.
            let k = state.keys.as_ref().unwrap().view_on(target)?;
            let v = state.values.as_ref().unwrap().view_on(target)?;
            let mode = if mask.is_some() || seq == 1 {
                ""
            } else {
                "causal"
            };
            let attended = if seq > 1 {
                let ends: Vec<i32> = (0..seq).map(|t| state.offset + t + 1).collect();
                let ends = Array::try_from((ends.as_slice(), [1, seq]))?;
                super::qsa_kernel::prefill_on(
                    &q,
                    &k,
                    &v,
                    selected.as_ref().expect("prefill selection"),
                    &ends,
                    (hd as f32).powf(-0.5),
                    cfg.indexer_compress_ratio,
                    target,
                )?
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
        let output = self.out.forward_on(
            &multiply_on(&attended, &gate.sigmoid_on(target)?, target)?,
            target,
        )?;
        state.offset += seq;
        *cache = state;
        Ok(output)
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
