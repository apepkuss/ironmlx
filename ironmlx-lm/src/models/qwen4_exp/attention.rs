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
use anyhow::{ensure, Context, Result};
use mlx::ops::{
    binary::{divide_on, maximum_on, multiply_on},
    shape::{concatenate_on, transpose_axes_on},
};
use mlx::{Array, Dtype, StreamOrDevice};

#[derive(Clone)]
pub struct QsaState {
    draft: Option<Box<DraftContext>>,
    /// `[1, kv_heads, positions, head_dim]`.
    pub keys: Option<History>,
    /// `[1, kv_heads, positions, head_dim]`.
    pub values: Option<History>,
    /// `[1, positions, indexer_head_dim]`.
    pub raw_index_keys: Option<History>,
    pub(super) raw_prefix: Option<Array>,
    pub block_keys: Option<Array>,
    pub(super) block_tail: Option<Array>,
    retained_block_ratio: Option<i32>,
    pub(super) resident_prefix: Option<(Array, Array)>,
    pub(super) position_prefix: Option<Array>,
    pub positions: Option<Array>,
    pub offset: i32,
    #[cfg(unix)]
    pub(crate) active: Option<std::sync::Arc<crate::core::active_pages::ActivePagesPool>>,
    #[cfg(unix)]
    pub(crate) paged: Option<super::paged_qsa::PagedQsa>,
    cap: i32,
}

#[derive(Clone, Default)]
pub(super) struct DraftContext {
    pub(super) origin_consumed: bool,
    pub(super) vocabulary: super::qwen4_m5_draft::ContextVocabulary,
    pub(super) alignment: super::draft_alignment::DraftAlignment,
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
    pub(super) fn draft_context(&mut self) -> &mut DraftContext {
        self.draft.get_or_insert_with(Default::default)
    }

    pub(super) fn position_history_on(&self, target: StreamOrDevice) -> Result<Option<Array>> {
        match (&self.position_prefix, &self.positions) {
            (Some(prefix), Some(tail)) => Ok(Some(concatenate_on(&[prefix, tail], 2, target)?)),
            (Some(prefix), None) => Ok(Some(prefix.clone())),
            (_, tail) => Ok(tail.clone()),
        }
    }

    fn append_positions_on(
        &mut self,
        chunk: &Array,
        freeze: bool,
        ratio: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        if freeze && self.position_prefix.is_none() && self.offset >= 2048 {
            if let Some(full) = &self.positions {
                let n = self.offset / ratio * ratio;
                self.position_prefix = Some(full.slice_on([0, 0, 0], [3, 1, n], target)?);
                self.positions = Some(full.slice_on([0, 0, n], [3, 1, self.offset], target)?);
            }
        }
        self.positions = Some(append(&self.positions, chunk, 2, target)?);
        Ok(())
    }
    pub(super) fn pooled_keys_on(&self, target: StreamOrDevice) -> Result<Option<Array>> {
        Ok(match (&self.block_keys, &self.block_tail) {
            (Some(prefix), Some(tail)) => Some(concatenate_on(&[prefix, tail], 2, target)?),
            (prefix, _) => prefix.clone(),
        })
    }
    pub(super) fn eval_resident(&self, asynchronous: bool) -> Result<()> {
        let mut arrays = Vec::new();
        for history in self.histories().into_iter().flatten() {
            arrays.push(history.buffer());
        }
        arrays.extend(self.position_prefix.iter());
        arrays.extend(self.positions.iter());
        arrays.extend(self.block_keys.iter());
        arrays.extend(self.block_tail.iter());
        arrays.extend(self.raw_prefix.iter());
        if let Some((keys, values)) = &self.resident_prefix {
            arrays.extend([keys, values]);
        }
        if asynchronous {
            mlx::transforms::async_eval(&arrays)?;
        } else {
            mlx::transforms::eval(&arrays)?;
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.draft = None;
        self.keys = None;
        self.values = None;
        self.raw_index_keys = None;
        self.raw_prefix = None;
        self.block_keys = None;
        self.block_tail = None;
        self.position_prefix = None;
        self.positions = None;
        self.retained_block_ratio = None;
        self.resident_prefix = None;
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
            draft: None,
            keys: None,
            values: None,
            raw_index_keys: None,
            raw_prefix: None,
            block_keys: None,
            block_tail: None,
            retained_block_ratio: None,
            resident_prefix: None,
            position_prefix: None,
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
    fn allows_resident_prefix(&self) -> bool {
        #[cfg(unix)]
        {
            self.active.is_none() && self.paged.is_none()
        }
        #[cfg(not(unix))]
        {
            true
        }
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
        let frozen = self
            .position_prefix
            .as_ref()
            .map_or(0, |p| p.shape().as_slice()[2]);
        let (prefix, positions) = if offset < frozen {
            let prefix = self.position_prefix.as_ref().unwrap();
            (
                None,
                Some(prefix.slice_on([0, 0, 0], [3, 1, offset], target)?),
            )
        } else {
            let tail = self
                .positions
                .as_ref()
                .map(|tail| tail.slice_on([0, 0, 0], [3, 1, offset - frozen], target))
                .transpose()?;
            (self.position_prefix.clone(), tail)
        };
        // Completed blocks contain no contribution from later tokens. An M5
        // verification rejection only discards the suffix of the index.
        let block_keys = match (&self.block_keys, self.retained_block_ratio) {
            (Some(keys), Some(ratio)) if offset >= ratio => {
                let dims = keys.shape();
                let keep = dims.as_slice()[2].min(offset / ratio);
                Some(keys.slice_on([0, 0, 0, 0], [1, 1, keep, dims.as_slice()[3]], target)?)
            }
            _ => None,
        };
        let block_tail = match (
            &self.block_tail,
            &self.block_keys,
            self.retained_block_ratio,
        ) {
            (Some(tail), Some(prefix), Some(ratio))
                if offset / ratio > prefix.shape().as_slice()[2] =>
            {
                let dims = tail.shape();
                let keep = (offset / ratio - prefix.shape().as_slice()[2]).min(dims.as_slice()[2]);
                Some(tail.slice_on([0, 0, 0, 0], [1, 1, keep, dims.as_slice()[3]], target)?)
            }
            _ => None,
        };
        let mut histories = [
            self.keys.clone(),
            self.values.clone(),
            self.raw_index_keys.clone(),
        ];
        let prefix_len = self
            .resident_prefix
            .as_ref()
            .map_or(0, |(k, _)| k.shape().as_slice()[2]);
        if offset < prefix_len {
            let (pk, pv) = self.resident_prefix.as_ref().unwrap();
            for (history, prefix) in histories[..2].iter_mut().zip([pk, pv]) {
                let mut restored = History::exact(prefix.clone(), 2)?;
                restored.truncate(offset)?;
                *history = Some(restored);
            }
        } else {
            for history in histories[..2].iter_mut().flatten() {
                history.truncate(offset - prefix_len)?;
            }
        }
        let frozen = self
            .raw_prefix
            .as_ref()
            .map_or(0, |a| a.shape().as_slice()[1]);
        if offset < frozen {
            let mut restored = History::exact(self.raw_prefix.as_ref().unwrap().clone(), 1)?;
            restored.truncate(offset)?;
            histories[2] = Some(restored);
        } else if let Some(index) = &mut histories[2] {
            index.truncate(offset - frozen)?;
        }
        #[cfg(unix)]
        if let Some(history) = self.paged.as_mut() {
            history.trim(offset as usize)?;
        }
        let [keys, values, index] = histories;
        self.keys = keys;
        self.values = values;
        self.raw_index_keys = index;
        if offset < frozen {
            self.raw_prefix = None;
        }
        if offset < prefix_len {
            self.resident_prefix = None;
        }
        self.position_prefix = prefix;
        self.positions = positions;
        self.block_keys = block_keys;
        self.block_tail = block_tail;
        self.offset = offset;
        Ok(())
    }

    pub(super) fn raw_keys_on(&self, target: StreamOrDevice) -> Result<Array> {
        let tail = self
            .raw_index_keys
            .as_ref()
            .context("missing QSA raw index")?
            .exact_on(target)?;
        Ok(match &self.raw_prefix {
            Some(prefix) => concatenate_on(&[prefix, &tail], 1, target)?,
            None => tail,
        })
    }

    fn freeze_raw_on(&mut self, ratio: i32, target: StreamOrDevice) -> Result<()> {
        let Some(pooled) = &self.block_keys else {
            return Ok(());
        };
        let frozen = pooled.shape().as_slice()[2] * ratio;
        if self.raw_prefix.is_some() || frozen < 2048 || frozen > self.offset {
            return Ok(());
        }
        let raw = self
            .raw_index_keys
            .as_ref()
            .context("missing QSA index for pooled blocks")?
            .view_on(target)?;
        let dim = raw.shape().as_slice()[2];
        let prefix = raw.slice_on([0, 0, 0], [1, frozen, dim], target)?;
        let tail = raw.slice_on([0, frozen, 0], [1, self.offset, dim], target)?;
        self.raw_index_keys = Some(History::exact(tail, 1)?);
        self.raw_prefix = Some(prefix);
        Ok(())
    }

    pub(super) fn resident_kv_on(&self, target: StreamOrDevice) -> Result<(Array, Array)> {
        let key = self
            .keys
            .as_ref()
            .context("missing QSA keys")?
            .view_on(target)?;
        let value = self
            .values
            .as_ref()
            .context("missing QSA values")?
            .view_on(target)?;
        Ok(match &self.resident_prefix {
            Some((pk, pv)) => (
                concatenate_on(&[pk, &key], 2, target)?,
                concatenate_on(&[pv, &value], 2, target)?,
            ),
            None => (key, value),
        })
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
        if self.active.is_some()
            || self.paged.is_some()
            || self.raw_prefix.is_some()
            || self.resident_prefix.is_some()
            || self.retained_block_ratio.is_some()
        {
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
    joint_projection: Option<Linear>,
    q_norm: GroupedRms,
    k_norm: GroupedRms,
    index_q_norm: GroupedRms,
    index_k_norm: GroupedRms,
    rope: Mrope,
    index_rope: Mrope,
    cfg: FlashTextConfig,
    /// Dense fallback mask/scores are allowed only inside this reservation.
    scratch_bytes: usize,
    m5: super::qwen4_m5::Qwen4M5Profile,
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
    /// The layer on the ordinary arithmetic path, M5 kernels off: what
    /// non-Qwen4 checkpoints always run and the reference oracles pin.
    pub fn from_weights_ordinary(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        scratch_bytes: usize,
    ) -> Result<Self> {
        Self::from_weights(
            source,
            prefix,
            cfg,
            scratch_bytes,
            super::qwen4_m5::Qwen4M5Profile::default(),
        )
    }

    pub(super) fn from_weights(
        source: &(impl WeightSource + ?Sized),
        prefix: &str,
        cfg: &FlashTextConfig,
        scratch_bytes: usize,
        m5: super::qwen4_m5::Qwen4M5Profile,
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
        let mut projections = [
            linear("q_proj")?,
            linear("k_proj")?,
            linear("v_proj")?,
            linear("indexer.index_qk_proj")?,
        ];
        let joint_projection = if cfg.model_type == "qwen4_moe_text"
            && projections.iter().all(|linear| {
                linear.quantized_parts().is_some_and(|parts| {
                    parts.bits == 8
                        && parts.group_size == 64
                        && parts.mode == crate::core::weights::QuantMode::Affine
                        && parts.weight.dtype() == Dtype::Uint32
                        && parts.scales.dtype() == Dtype::Bfloat16
                        && parts.bias.is_none()
                        && parts.biases.is_some()
                })
            }) {
            let sizes = projections.each_ref().map(|p| p.out_features());
            let combined =
                Linear::fuse_quantized_outputs(&projections.each_ref(), "Qwen4 attention inputs")?;
            for (projection, view) in projections
                .iter_mut()
                .zip(combined.split_quantized_outputs(&sizes, "Qwen4 attention views")?)
            {
                *projection = view;
            }
            Some(combined)
        } else {
            None
        };
        let [q, k, v, index] = projections;
        Ok(Self {
            q,
            k,
            v,
            joint_projection,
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
            m5,
        })
    }

    fn ordinary_sparse_decode(&self, state: &QsaState, seq: i32, dtype: Dtype) -> bool {
        let cfg = &self.cfg;
        seq == 1
            && !self.m5.is_enabled()
            && cfg.model_type == "qwen4_moe_text"
            // Include decode after a 256K prompt while keeping the page
            // bitmap within the threadgroup memory budget.
            && (4095..512 * 1024).contains(&state.offset)
            && cfg.indexer_compress_ratio == 4
            && cfg.num_attention_heads == 16
            && cfg.head_dim == 256
            && cfg.num_key_value_heads == 2
            && dtype == Dtype::Bfloat16
            && state.allows_resident_prefix()
    }

    fn sparse_mask_on(
        &self,
        projected: &Array,
        index_query: Option<Array>,
        state: &mut QsaState,
        seq: i32,
        chunk_positions: &Array,
        target: StreamOrDevice,
    ) -> Result<(Option<Array>, Option<Array>, Option<Array>)> {
        let cfg = &self.cfg;
        let hd = cfg.indexer_head_dim;
        let heads = cfg.indexer_n_heads;
        let projected = projected.reshape_on([1, seq, heads + 1, hd], target)?;
        let raw = projected
            .slice(&[0, 0, heads, 0][..], &[1, seq, heads + 1, hd][..])?
            .reshape_on([1, seq, hd], target)?;
        if ((self.m5.is_enabled() && seq <= 4) || (cfg.model_type == "qwen4_moe_text" && seq == 1))
            && state.allows_resident_prefix()
        {
            state.freeze_raw_on(cfg.indexer_compress_ratio, target)?;
        }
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
        let fused = if index_query.is_some() {
            index_query
        } else if self.m5.is_enabled() {
            super::math::norm_rope_on(
                &query,
                &self.index_q_norm,
                &self.index_rope,
                chunk_positions,
                target,
            )?
        } else {
            None
        };
        let query = if let Some(q) = fused {
            q
        } else {
            let query = grouped_residual_rms_on(&query, &self.index_q_norm, target)?;
            let query = transpose_axes_on(&query, [0, 2, 1, 3], target)?;
            let (cos, sin) = self
                .m5
                .cos_sin_on(&self.index_rope, chunk_positions, target)?;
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
            let fast = if self.m5.is_enabled() && seq <= 4 && blocks - previous <= 4 && ratio == 4 {
                super::math::pool_norm_rope_on(
                    &raw.reshape_on([1, (blocks - previous) * ratio, 1, hd], target)?,
                    &self.index_k_norm,
                    &self.index_rope,
                    &block_positions,
                    ratio,
                    target,
                )?
            } else {
                None
            };
            let pooled = if let Some(pooled) = fast {
                pooled
            } else {
                let pooled = raw
                    .reshape_on([1, blocks - previous, ratio, hd], target)?
                    .astype_on(Dtype::Float32, target)?
                    .mean_on(2, false, target)?
                    .astype_on(raw.dtype(), target)?;
                let pooled = grouped_residual_rms_on(&pooled, &self.index_k_norm, target)?
                    .reshape_on([1, 1, blocks - previous, hd], target)?;
                let (cos, sin) = self
                    .m5
                    .cos_sin_on(&self.index_rope, &block_positions, target)?;
                let (pooled, _) = self.index_rope.apply(&pooled, &pooled, &cos, &sin)?;
                pooled
            };
            if state.raw_prefix.is_some() && state.block_keys.is_some() {
                state.block_tail = Some(append(&state.block_tail, &pooled, 2, target)?);
            } else {
                state.block_keys = Some(append(&state.block_keys, &pooled, 2, target)?);
            }
        }
        state.retained_block_ratio =
            (self.m5.is_enabled() || cfg.model_type == "qwen4_moe_text").then_some(ratio);
        let prefix = state
            .block_keys
            .as_ref()
            .context("missing pooled QSA keys")?;
        // Selects blocks for `rows` query rows whose first row sits at
        // `offset`; `query` holds exactly those rows on axis 2.
        let select_rows = |query: &Array, offset: i32, rows: i32| -> Result<_> {
            let accelerated =
                if self.m5.is_enabled() || (cfg.model_type == "qwen4_moe_text" && rows == 1) {
                    super::index_scores::compute(query, prefix, state.block_tail.as_ref(), target)?
                } else {
                    None
                };
            let scores = if let Some(scores) = accelerated {
                scores
            } else {
                let pooled = state
                    .pooled_keys_on(target)?
                    .context("missing pooled QSA keys")?;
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
                divide_on(&scores, &scale, target)?
            };
            Ok(
                if self.m5.is_enabled() || cfg.model_type == "qwen4_moe_text" {
                    super::index_scores::select_blocks_on(
                        &scores, offset, rows, ratio, picks, target,
                    )?
                } else {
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
                    (
                        mlx::ops::indexing::where_on(&valid, &selected, &sentinel, target)?,
                        None,
                    )
                },
            )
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
        if seq > 1
            || self.ordinary_sparse_decode(state, seq, projected.dtype())
            || state.uses_paged_at(total, cfg.num_key_value_heads, cfg.head_dim)
        {
            return Ok((None, Some(selected), flags));
        }
        Ok((
            Some(decode_mask_on(&selected, total, ratio, target)?),
            Some(selected),
            flags,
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
            ((self.m5.is_enabled() && seq <= 4)
                || (self.cfg.model_type == "qwen4_moe_text" && seq == 1))
                && state.allows_resident_prefix()
                && state.block_keys.is_some(),
            self.cfg.indexer_compress_ratio,
            target,
        )?;
        let cfg = &self.cfg;
        let heads = cfg.num_attention_heads;
        let kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let [query, key, value, index] =
            if let Some(combined) = self.joint_projection.as_ref().filter(|_| seq <= 4) {
                let q_end = heads * hd * 2;
                let k_end = q_end + kv * hd;
                let v_end = k_end + kv * hd;
                let projected = combined.forward_on(input, target)?;
                mlx::ops::shape::split_at_on(&projected, &[q_end, k_end, v_end], -1, target)?
                    .try_into()
                    .map_err(|_| {
                        anyhow::anyhow!("Qwen4 joint attention projection requires four outputs")
                    })?
            } else {
                [
                    self.q.forward_on(input, target)?,
                    self.k.forward_on(input, target)?,
                    self.v.forward_on(input, target)?,
                    self.index.forward_on(input, target)?,
                ]
            };

        let q_gate = query.reshape_on([1, seq, heads, 2 * hd], target)?;
        let q = q_gate.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let gate = q_gate.slice(&[0, 0, 0, hd][..], &[1, seq, heads, 2 * hd][..])?;
        let k = key.reshape_on([1, seq, kv, hd], target)?;
        let joint = if self.m5.is_enabled() || (cfg.model_type == "qwen4_moe_text" && seq == 1) {
            super::math::qsa_rotary_on(
                [&q, &k, &index],
                [&self.q_norm, &self.k_norm, &self.index_q_norm],
                [&self.rope, &self.index_rope],
                &chunk_positions,
                target,
            )?
        } else {
            None
        };
        let (fused, index_query) = if let Some([q, k, i]) = joint {
            (Some((q, k)), Some(i))
        } else {
            (None, None)
        };
        let (mask, selected, flags) = self.sparse_mask_on(
            &index,
            index_query,
            &mut state,
            seq,
            &chunk_positions,
            target,
        )?;
        let fused = if fused.is_some() {
            fused
        } else if self.m5.is_enabled() {
            super::math::norm_rope_on(&q, &self.q_norm, &self.rope, &chunk_positions, target)?.zip(
                super::math::norm_rope_on(&k, &self.k_norm, &self.rope, &chunk_positions, target)?,
            )
        } else {
            None
        };
        let (q, k) = if let Some(pair) = fused {
            pair
        } else {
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
            let (cos, sin) = self.m5.cos_sin_on(&self.rope, &chunk_positions, target)?;
            self.rope.apply(&q, &k, &cos, &sin)?
        };
        let v = value.reshape_on([1, seq, kv, hd], target)?;
        let v = transpose_axes_on(&v, [0, 2, 1, 3], target)?;
        let ordinary_indexed =
            selected.is_some() && self.ordinary_sparse_decode(&state, seq, q.dtype());
        let segmented = ordinary_indexed
            || (self.m5.is_enabled()
                && (verify || seq == 1)
                && state.offset >= 2048
                && heads == 16
                && kv == 2
                && hd == 256
                && state.allows_resident_prefix()
                && q.dtype() == Dtype::Bfloat16);
        if segmented && state.resident_prefix.is_none() {
            let (pk, pv) = state.resident_kv_on(target)?;
            state.resident_prefix = Some(if ordinary_indexed {
                (
                    pk.contiguous_on(false, target)?,
                    pv.contiguous_on(false, target)?,
                )
            } else {
                (pk, pv)
            });
            state.keys = None;
            state.values = None;
        } else if !segmented && state.resident_prefix.is_some() {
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
            let tail_cap = state.cap
                - state
                    .resident_prefix
                    .as_ref()
                    .map_or(0, |(pk, _)| pk.shape().as_slice()[2]);
            history::append_on(&mut state.keys, &k, 2, tail_cap, target)?;
            history::append_on(&mut state.values, &v, 2, tail_cap, target)?;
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
            #[cfg(unix)]
            let resident = if let (Some(prefix), Some(blocks)) = (
                state
                    .resident_prefix
                    .as_ref()
                    .filter(|_| self.m5.is_enabled()),
                &selected,
            ) {
                super::qwen4_m5_sdpa::resident_on(
                    &q,
                    &gate,
                    prefix,
                    &k,
                    &v,
                    blocks,
                    flags.as_ref(),
                    state.offset,
                    cfg.indexer_compress_ratio,
                    target,
                )?
            } else {
                None
            };
            #[cfg(not(unix))]
            let resident: Option<Array> = None;
            if let Some(gated) = resident {
                let output = self.out.forward_on(&gated, target)?;
                state.offset += seq;
                *cache = state;
                return Ok(output);
            }
            let (k, v) = if state.resident_prefix.is_some() && !ordinary_indexed {
                state.resident_kv_on(target)?
            } else {
                (k, v)
            };
            let attended = if ordinary_indexed {
                super::ordinary_sdpa::decode(
                    &q,
                    &gate,
                    state
                        .resident_prefix
                        .as_ref()
                        .context("missing resident QSA prefix")?,
                    (
                        state.keys.as_ref().unwrap().buffer(),
                        state.values.as_ref().unwrap().buffer(),
                    ),
                    selected.as_ref().unwrap(),
                    flags.as_ref(),
                    state.offset + 1,
                    cfg.indexer_compress_ratio,
                    target,
                )?
            } else if verify && seq > 1 {
                let selected = selected.as_ref().expect("Qwen4 verify block selection");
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
                // Qwen4's generic sparse kernel can produce non-finite values
                // beyond 32K. The grouped implementation uses standard Metal SIMD.
                #[cfg(unix)]
                let grouped = if self.m5.is_enabled()
                    || (cfg.model_type == "qwen4_moe_text" && state.offset + seq > 32 * 1024)
                {
                    super::qwen4_m5_sdpa::prefill_on(
                        &q,
                        &k,
                        &v,
                        pages,
                        &ends,
                        cfg.indexer_compress_ratio,
                        target,
                    )?
                } else {
                    None
                };
                #[cfg(not(unix))]
                let grouped: Option<Array> = None;
                match grouped {
                    Some(output) => output,
                    None => super::qsa_kernel::prefill_on(
                        &q,
                        &k,
                        &v,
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
        let gated = if ordinary_indexed {
            attended
        } else {
            multiply_on(&attended, &gate.sigmoid_on(target)?, target)?
        };
        let output = self.out.forward_on(&gated, target)?;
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
