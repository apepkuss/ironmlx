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
use crate::models::flash_core::kv_pack;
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

#[derive(Clone, Default)]
pub(crate) struct DraftContext {
    pub(super) origin_consumed: bool,
    pub(super) vocabulary: super::qwen4_m5_draft::ContextVocabulary,
    pub(super) alignment: super::draft_alignment::DraftAlignment,
}

/// The MTP draft context kept in each row's QSA state.
pub(crate) trait DraftContextAccess {
    fn draft_context(&mut self) -> &mut DraftContext;
}

impl DraftContextAccess for QsaState {
    fn draft_context(&mut self) -> &mut DraftContext {
        self.draft_slot()
    }
}

#[path = "window_attention.rs"]
mod window;
pub(super) use window::WindowLane;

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
    /// Drop the raw indexer keys of pooled blocks during prefill
    /// ([`QsaState::drop_pooled_raw_on`]).
    bounded_raw: bool,
}

/// Widest window outside verification that may restructure a QSA history:
/// freeze the raw index or move keys and values into a resident prefix.
/// Those happen only on M5 windows this wide or on a single decode token.
/// Four, or the whole verification window under its scope.
fn restructure_max_width() -> i32 {
    crate::nn::product_stable_qmm::stable_rows()
}

/// Whether a forward of `width` tokens outside verification only appends to
/// every QSA history, so its rollback point needs no history handle (see
/// [`QsaState::rollback_point_for`]).
pub(super) fn forward_appends_only(width: usize) -> bool {
    width > restructure_max_width() as usize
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
/// Key counts where the pinned MLX single-query SDPA switches between its
/// one- and two-pass kernels or changes the two-pass block count, on any
/// device class. MLX routes a masked verifier window by its total key count,
/// so a row on the other side of one of these from the total would reduce in
/// a different order than its own Q1 decode did.
const MLX_VECTOR_ROUTE_EDGES: [i32; 6] = [1024, 4096, 8192, 16384, 32768, 65536];

/// Whether rows ending at `first_end..=total` may straddle an MLX route edge,
/// on either side of it.
fn crosses_vector_route_edge(first_end: i32, total: i32) -> bool {
    MLX_VECTOR_ROUTE_EDGES
        .iter()
        .any(|&edge| first_end <= edge && edge <= total)
}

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

/// Largest block-score matrix a chunk takes in one piece on the M5 path.
const SCORE_WHOLE_BYTES: usize = 512 << 20;
/// Block scores of one tile of a chunk whose matrix is larger.
const SCORE_TILE_BYTES: usize = 128 << 20;
/// Rows the tensor-unit index scores take in one group. Tiles of a multiple
/// of it score each row in the group it has in an untiled chunk.
const SCORE_GROUP_ROWS: i32 = 64;
/// Fewest rows a tile is left with: the multi-row selection takes more than
/// four.
const SCORE_TAIL_ROWS: i32 = 4;

impl QsaAttention {
    pub(super) fn config(&self) -> &FlashTextConfig {
        &self.cfg
    }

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

    /// Let this layer's states drop the raw indexer keys of pooled blocks.
    /// Their durable layout must record where the raw keys start.
    pub(super) fn with_bounded_raw_index(mut self) -> Self {
        self.bounded_raw = true;
        self
    }

    /// Tile the projections of the verification window; `None` without them.
    pub(super) fn prepare_window_tiles(&self) -> Result<Option<Vec<Array>>> {
        let Some(joint) = &self.joint_projection else {
            return Ok(None);
        };
        for linear in [joint, &self.out] {
            if !linear.prepare_window_tiles(StreamOrDevice::Default)? {
                return Ok(None);
            }
        }
        Ok(Some(
            [joint, &self.out]
                .into_iter()
                .filter_map(Linear::window_tiles)
                .flat_map(|tiles| tiles.arrays())
                .collect(),
        ))
    }

    /// The buffers of the joint input projection, when the checkpoint's
    /// projections were replaced by one.
    pub(super) fn joint_projection_arrays(&self) -> Option<Vec<Array>> {
        self.joint_projection.as_ref().map(Linear::quantized_arrays)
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
            GroupedRms::from_checkpoint(
                source.tensor(&format!("{prefix}.{name}.weight"))?,
                group,
                cfg.rms_norm_eps,
                cfg.folded_norms,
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
        let joint_projection = if projections.iter().all(|linear| {
            linear.quantized_parts().is_some_and(|parts| {
                (parts.bits == 8 || (cfg.folded_norms && parts.bits == 4))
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
            bounded_raw: false,
        })
    }

    fn ordinary_sparse_decode(&self, state: &QsaState, seq: i32, dtype: Dtype) -> bool {
        let cfg = &self.cfg;
        seq == 1
            && !self.m5.is_enabled()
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

    /// Pooled keys of the `count` blocks whose raw keys are `raw`, by MLX's
    /// own operators: the path of a run of blocks outside a prefill chunk.
    fn pool_blocks_plain_on(
        &self,
        raw: &Array,
        count: i32,
        block_positions: &Array,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let ratio = self.cfg.indexer_compress_ratio;
        let hd = self.cfg.indexer_head_dim;
        let pooled = raw
            .reshape_on([1, count, ratio, hd], target)?
            .astype_on(Dtype::Float32, target)?
            .mean_on(2, false, target)?
            .astype_on(raw.dtype(), target)?;
        let pooled = grouped_residual_rms_on(&pooled, &self.index_k_norm, target)?
            .reshape_on([1, 1, count, hd], target)?;
        let (cos, sin) = self
            .m5
            .cos_sin_on(&self.index_rope, block_positions, target)?;
        let (pooled, _) = self.index_rope.apply(&pooled, &pooled, &cos, &sin)?;
        Ok(pooled)
    }

    /// The pooling a request does once while it decodes: when its history
    /// first passes the index budget, every block it has completed is pooled
    /// in one run. Run at load, a request does not wait for these kernels to
    /// compile at that token.
    pub(super) fn prewarm_block_pooling_on(&self, target: StreamOrDevice) -> Result<Array> {
        let ratio = self.cfg.indexer_compress_ratio;
        let blocks = self.cfg.indexer_budget / ratio;
        let raw = Array::zeros_on(
            [1, blocks * ratio, self.cfg.indexer_head_dim],
            Dtype::Bfloat16,
            target,
        )?;
        self.pool_blocks_plain_on(&raw, blocks, &positions(0, blocks, ratio)?, target)
    }

    /// Pool the completed blocks `state` has no key for yet, up to `blocks`.
    fn extend_blocks_on(
        &self,
        state: &mut QsaState,
        blocks: i32,
        seq: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        let ratio = self.cfg.indexer_compress_ratio;
        let hd = self.cfg.indexer_head_dim;
        let frozen = state.raw_start();
        // Read by position below the history length, so spare rows are fine.
        let raw = state
            .raw_index_keys
            .as_ref()
            .context("missing QSA raw index")?
            .buffer()
            .clone();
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
            let fast = if self.m5.is_enabled()
                && (seq <= restructure_max_width() && blocks - previous <= 4
                    || crate::nn::product_stable_qmm::chunk_armed())
                && ratio == 4
            {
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
            let pooled = match fast {
                Some(pooled) => pooled,
                None => {
                    self.pool_blocks_plain_on(&raw, blocks - previous, &block_positions, target)?
                }
            };
            if state.raw_prefix.is_some() && state.block_keys.is_some() {
                state.block_tail = Some(append(&state.block_tail, &pooled, 2, target)?);
            } else {
                state.block_keys = Some(append(&state.block_keys, &pooled, 2, target)?);
            }
        }
        state.retained_block_ratio = Some(ratio);
        Ok(())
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
        if ((self.m5.is_enabled() && seq <= restructure_max_width()) || seq == 1)
            && state.allows_resident_prefix()
        {
            state.freeze_raw_on(cfg.indexer_compress_ratio, target)?;
        } else if self.bounded_raw && self.m5.is_enabled() && state.allows_resident_prefix() {
            // A prefill chunk: the blocks earlier chunks pooled need their
            // raw keys no longer.
            state.drop_pooled_raw_on(cfg.indexer_compress_ratio, target)?;
        }
        let frozen = state.raw_start();
        history::append_on(
            &mut state.raw_index_keys,
            &raw,
            1,
            state.cap - frozen,
            target,
        )?;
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
        // On the M5 path a chunk's scores past [`SCORE_WHOLE_BYTES`] are
        // taken in tiles too: MLX's buffer cache does not keep a matrix that
        // large, so every layer of every chunk would allocate and release it.
        let score_row_bytes = blocks as usize * 4;
        let group_tile_rows = (self.m5.is_enabled()
            && seq as usize * score_row_bytes > SCORE_WHOLE_BYTES)
            .then(|| {
                let groups = (SCORE_TILE_BYTES / score_row_bytes) as i32 / SCORE_GROUP_ROWS;
                groups.max(1) * SCORE_GROUP_ROWS
            })
            .filter(|&rows| rows < tile_rows);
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
        self.extend_blocks_on(state, blocks, seq, target)?;
        let prefix = state
            .block_keys
            .as_ref()
            .context("missing pooled QSA keys")?;
        // Selects blocks for `rows` query rows whose first row sits at
        // `offset`; `query` holds exactly those rows on axis 2.
        let select_rows = |query: &Array, offset: i32, rows: i32| -> Result<_> {
            let accelerated = if self.m5.is_enabled() || rows == 1 {
                super::index_scores::compute(query, prefix, state.block_tail.as_ref(), target)?
            } else {
                None
            };
            let accelerated = match accelerated {
                None if self.m5.is_enabled() && super::index_scores::tensor_prefill() => {
                    let pooled = state
                        .pooled_keys_on(target)?
                        .context("missing pooled QSA keys")?;
                    super::index_scores::prefill_on(query, &pooled, target)?
                        .map(|(scores, peaks)| (scores, Some(peaks)))
                }
                accelerated => accelerated.map(|scores| (scores, None)),
            };
            let (scores, peaks) = if let Some(scored) = accelerated {
                scored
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
                let scores = if let Some(scores) =
                    super::index_scores::reduce_heads(&scores, hd, target)?
                {
                    scores
                } else {
                    let zero = Array::try_from((&[0f32][..], ()))?;
                    let scores = maximum_on(&scores, &zero, target)?.sum_on(1, false, target)?;
                    let scale = Array::try_from((&[(hd as f32).sqrt()][..], ()))?;
                    divide_on(&scores, &scale, target)?
                };
                (scores, None)
            };
            let start = Array::try_from((&[offset][..], [1]))?;
            super::index_scores::select_blocks_on(
                &scores,
                peaks.as_ref(),
                offset,
                rows,
                ratio,
                picks,
                &start,
                target,
            )
        };
        let tile_rows = group_tile_rows.unwrap_or(tile_rows);
        let (selected, flags) = if tile_rows >= seq {
            select_rows(&query, state.offset, seq)?
        } else {
            // Even tiles keep every tile a multi-row prefill selection, which
            // has no decode flags; whole groups do so by taking a tail of a
            // few rows with the tile before it. Each tile is evaluated before
            // the next is scored so only one tile's scores are alive.
            let tiles = (seq + tile_rows - 1) / tile_rows;
            let step = if group_tile_rows.is_some() {
                tile_rows
            } else {
                (seq + tiles - 1) / tiles
            };
            let dims = query.shape().as_slice().to_vec();
            ensure!(dims.len() == 4 && dims[2] == seq, "QSA index query layout");
            let mut parts = Vec::with_capacity(tiles as usize);
            let mut start = 0;
            while start < seq {
                let left = seq - start;
                let rows = if group_tile_rows.is_some() && left - step <= SCORE_TAIL_ROWS {
                    left
                } else {
                    step.min(left)
                };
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
        self.forward_rows_inner::<false>(input, cache, position_ids, verify, target)
    }

    pub(super) fn forward_rows_inner<const M1: bool>(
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
        let projected = self.project_on(input, target)?;
        let gated = self.attend_on::<M1>(projected, cache, position_ids, verify, target)?;
        self.out.forward_on(&gated, target)
    }

    /// One decode token for each of several requests, `input` `[1, B, hidden]`.
    /// The projections take the rows as one position-stable width; attention
    /// runs per row on that row's state. Each row's output is that of
    /// [`Self::forward_positions_on`] on its own token.
    pub(super) fn forward_rows_on(
        &self,
        input: &Array,
        caches: &mut [&mut QsaState],
        position_ids: &[Option<Array>],
        target: StreamOrDevice,
    ) -> Result<Array> {
        let rows = caches.len() as i32;
        ensure!(
            input.shape().as_slice() == [1, rows, self.cfg.hidden_size]
                && (2..=4).contains(&rows)
                && position_ids.len() == caches.len(),
            "invalid Qwen4 QSA decode rows"
        );
        let projected = position_stable(|| self.project_on(input, target))?;
        let mut gated = Vec::with_capacity(caches.len());
        for (r, cache) in caches.iter_mut().enumerate() {
            let r = r as i32;
            let row = projected
                .iter()
                .map(|a| {
                    let width = a.shape().as_slice()[2];
                    a.slice(&[0, r, 0][..], &[1, r + 1, width][..])
                })
                .collect::<std::result::Result<Vec<_>, _>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Qwen4 QSA projection arity"))?;
            gated.push(self.attend_on::<false>(
                row,
                cache,
                position_ids[r as usize].as_ref(),
                false,
                target,
            )?);
        }
        let gated = concatenate_on(&gated.iter().collect::<Vec<_>>(), 1, target)?;
        position_stable(|| self.out.forward_on(&gated, target))
    }

    /// Verification windows of several requests, `input` holding each one's
    /// rows in turn as `positions` does. The projections and attention take all
    /// rows as one window, each request's on its own tree and state. Each
    /// row's output is that of its own window.
    pub(super) fn forward_shared_window_on(
        &self,
        input: &Array,
        lanes: &mut [WindowLane<'_>],
        positions: &Array,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let projected = self.project_on(input, target)?;
        let gated = self
            .attend_windows_on(projected.each_ref(), lanes, positions, target)?
            .context("a shared Qwen4 window needs the one-pass attention")?;
        self.out.forward_on(&gated, target)
    }

    /// Query (with gate), key, value and index projections of `[1, S, hidden]`.
    fn project_on(&self, input: &Array, target: StreamOrDevice) -> Result<[Array; 4]> {
        let seq = input.shape().as_slice()[1];
        let cfg = &self.cfg;
        let (heads, kv, hd) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        if let Some(combined) = self
            .joint_projection
            .as_ref()
            .filter(|_| seq <= restructure_max_width())
        {
            let q_end = heads * hd * 2;
            let k_end = q_end + kv * hd;
            let v_end = k_end + kv * hd;
            let projected = combined.forward_on(input, target)?;
            mlx::ops::shape::split_at_on(&projected, &[q_end, k_end, v_end], -1, target)?
                .try_into()
                .map_err(|_| {
                    anyhow::anyhow!("Qwen4 joint attention projection requires four outputs")
                })
        } else {
            Ok([
                self.q.forward_on(input, target)?,
                self.k.forward_on(input, target)?,
                self.v.forward_on(input, target)?,
                self.index.forward_on(input, target)?,
            ])
        }
    }

    /// Attention of one window from its projections; returns the gated
    /// output before the output projection and commits the window to `cache`.
    fn attend_on<const M1: bool>(
        &self,
        [query, key, value, index]: [Array; 4],
        cache: &mut QsaState,
        position_ids: Option<&Array>,
        verify: bool,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let seq = query.shape().as_slice()[1];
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
        if let Some(gated) = self.attend_window_on(
            [&query, &key, &value, &index],
            cache,
            &chunk_positions,
            target,
        )? {
            return Ok(gated);
        }
        let mut state = cache.clone();
        state.append_positions_on(
            &chunk_positions,
            ((self.m5.is_enabled() && seq <= restructure_max_width()) || seq == 1)
                && state.allows_resident_prefix()
                && state.block_keys.is_some(),
            self.cfg.indexer_compress_ratio,
            target,
        )?;
        let cfg = &self.cfg;
        let heads = cfg.num_attention_heads;
        let kv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;

        let q_gate = query.reshape_on([1, seq, heads, 2 * hd], target)?;
        let q = q_gate.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let gate = q_gate.slice(&[0, 0, 0, hd][..], &[1, seq, heads, 2 * hd][..])?;
        let k = key.reshape_on([1, seq, kv, hd], target)?;
        let joint = if self.m5.is_enabled() || seq == 1 {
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
        // Keep the same byte layout and Q1 attention. Both projections have
        // contiguous head lanes, even when sequence and head axes are swapped.
        let paired = M1 && state.packed_kv();
        let (k, v) = if paired {
            kv_pack::pack_pair_on(&k, &v, false, target)?.packed
        } else if state.packed_kv() {
            (kv_pack::pack_on(&k, target)?, kv_pack::pack_on(&v, target)?)
        } else {
            (k, v)
        };
        // Readers without a kernel for packed rows take them unpacked.
        let read = |a: &Array| kv_pack::values_on(a, target);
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
            state.freeze_resident_on(ordinary_indexed, target)?;
        } else if !segmented && state.resident_prefix.is_some() {
            state.thaw_resident_on(target)?;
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
                        state.packed_kv(),
                    )?;
                    if let (Some(k), Some(v)) = (&state.keys, &state.values) {
                        history.append(&k.exact_on(target)?, &v.exact_on(target)?, target)?;
                    }
                    history
                };
                history.append(&k, &v, target)?;
                // The resident prefill kernels, over the paged history.
                let prefill = PagedKernels {
                    m5: self.m5.is_enabled(),
                    grouped: self.m5.is_enabled() || state.offset + seq > 32 * 1024,
                    ratio: cfg.indexer_compress_ratio,
                    target,
                };
                let output = history.attention(
                    &q,
                    selected.as_ref(),
                    state.offset,
                    (hd as f32).powf(-0.5),
                    (!verify).then_some(&prefill as &dyn super::paged_qsa::PagedPrefill),
                    target,
                )?;
                state.paged = Some(history);
                state.drop_unpacked();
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
            let prefill = !verify && seq > restructure_max_width();
            let append = if prefill {
                history::append_reserving_on
            } else {
                history::append_on
            };
            append(&mut state.keys, &k, 2, tail_cap, target)?;
            append(&mut state.values, &v, 2, tail_cap, target)?;
            let unpacked = if !prefill && state.keeps_unpacked() {
                Some(state.unpacked_on(&k, &v, target)?)
            } else {
                state.drop_unpacked();
                None
            };
            // After a single token or a prefill chunk these may be strided
            // views, which the single-query attention kernels read in place.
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
                state.offset += seq;
                *cache = state;
                return Ok(gated);
            }
            // The remaining readers take packed rows unpacked.
            let read_pair = |k: &Array, v: &Array| -> Result<(Array, Array)> {
                if paired {
                    kv_pack::unpack_pair_on(k, v, target)
                } else {
                    Ok((read(k)?, read(v)?))
                }
            };
            let (k, v) = if let Some(values) = unpacked {
                values
            } else if state.resident_prefix.is_some() && !ordinary_indexed {
                let (k, v) = state.resident_kv_on(target)?;
                read_pair(&k, &v)?
            } else {
                read_pair(&k, &v)?
            };
            let attended = if ordinary_indexed {
                let tail = read_pair(
                    state.keys.as_ref().unwrap().buffer(),
                    state.values.as_ref().unwrap().buffer(),
                )?;
                super::ordinary_sdpa::decode(
                    &q,
                    &gate,
                    &{
                        let prefix = state
                            .resident_prefix
                            .as_ref()
                            .context("missing resident QSA prefix")?;
                        read_pair(&prefix.0, &prefix.1)?
                    },
                    (&tail.0, &tail.1),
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
                let scale = (hd as f32).powf(-0.5);
                let row_mask = |pos: i32| -> Result<Array> {
                    let end = state.offset + pos + 1;
                    let row = selected.slice(&[0, pos, 0][..], &[1, pos + 1, picks][..])?;
                    if end / cfg.indexer_compress_ratio <= picks {
                        Ok(mlx::ops::constructors::ones_on(
                            [1, 1, 1, end],
                            Dtype::Bool,
                            target,
                        )?)
                    } else {
                        decode_mask_on(&row, end, cfg.indexer_compress_ratio, target)
                    }
                };
                if crosses_vector_route_edge(state.offset + 1, total) {
                    // Each row sees exactly its own keys, so MLX routes it
                    // as it routed that position's Q1 decode.
                    let mut rows = Vec::with_capacity(seq as usize);
                    for pos in 0..seq {
                        let end = state.offset + pos + 1;
                        let q = q.slice(&[0, 0, pos, 0][..], &[1, heads, pos + 1, hd][..])?;
                        let k = k.slice(&[0, 0, 0, 0][..], &[1, kv, end, hd][..])?;
                        let v = v.slice(&[0, 0, 0, 0][..], &[1, kv, end, hd][..])?;
                        rows.push(mlx::fast::scaled_dot_product_attention_on(
                            &q,
                            &k,
                            &v,
                            scale,
                            "",
                            Some(&row_mask(pos)?),
                            None,
                            target,
                        )?);
                    }
                    concatenate_on(&rows.iter().collect::<Vec<_>>(), 2, target)?
                } else {
                    let mut masks = Vec::with_capacity(seq as usize);
                    for pos in 0..seq {
                        let end = state.offset + pos + 1;
                        let mask = row_mask(pos)?;
                        masks.push(if end == total {
                            mask
                        } else {
                            let padding =
                                Array::zeros_on([1, 1, 1, total - end], Dtype::Bool, target)?;
                            concatenate_on(&[&mask, &padding], 3, target)?
                        });
                    }
                    let mask = concatenate_on(&masks.iter().collect::<Vec<_>>(), 2, target)?;
                    mlx::fast::scaled_dot_product_attention_on(
                        &q,
                        &k,
                        &v,
                        scale,
                        "",
                        Some(&mask),
                        None,
                        target,
                    )?
                }
            } else if seq > 1 {
                let ends: Vec<i32> = (0..seq).map(|t| state.offset + t + 1).collect();
                let ends = Array::try_from((ends.as_slice(), [1, seq]))?;
                let pages = selected.as_ref().expect("prefill selection");
                // Qwen4's generic sparse kernel can produce non-finite values
                // beyond 32K. The grouped implementation uses standard Metal SIMD.
                #[cfg(unix)]
                let grouped = if self.m5.is_enabled() || state.offset + seq > 32 * 1024 {
                    super::qwen4_m5_sdpa::prefill_on(
                        &q,
                        state.keys.as_ref().unwrap().buffer(),
                        state.values.as_ref().unwrap().buffer(),
                        state.offset + seq,
                        pages,
                        &ends,
                        cfg.indexer_compress_ratio,
                        self.m5.is_enabled(),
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
        state.offset += seq;
        *cache = state;
        Ok(gated)
    }
}

/// Run `f` with the position-stable product scopes of Qwen4's verifier: each
/// row of a width of at most four reduces as a lone token would.
pub(super) fn position_stable<T>(f: impl FnOnce() -> T) -> T {
    let _batch = crate::nn::product_stable_qmm::q1_batch_scope();
    let _stable = crate::nn::product_stable_qmm::scope();
    f()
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

    /// A state of 2051 positions whose raw key at position `p` is `p`, with
    /// the 512 blocks they complete pooled and retained.
    fn pooled_positions() -> QsaState {
        let mut state = QsaState::new(8192).unwrap();
        state.keys = Some(History::exact(filled(1.0, &[1, 2, 2051, 1]), 2).unwrap());
        state.values = Some(History::exact(filled(2.0, &[1, 2, 2051, 1]), 2).unwrap());
        state.raw_index_keys = Some(History::exact(raw_ramp(0, 2051), 1).unwrap());
        state.block_keys = Some(filled(4.0, &[1, 1, 512, 1]));
        state.positions = Some(filled(5.0, &[3, 1, 2051]));
        state.retained_block_ratio = Some(4);
        state.offset = 2051;
        state
    }

    fn raw_ramp(from: i32, to: i32) -> Array {
        let values: Vec<f32> = (from..to).map(|p| p as f32).collect();
        Array::try_from((values.as_slice(), [1, to - from, 1])).unwrap()
    }

    /// Appends positions `state.offset..to` as a prefill chunk does, pooling
    /// the blocks they complete.
    fn append_pooled_positions(state: &mut QsaState, to: i32) {
        let target = StreamOrDevice::default();
        let rows = to - state.offset;
        let cap = 8192;
        let start = state.raw_start();
        history::append_on(
            &mut state.raw_index_keys,
            &raw_ramp(state.offset, to),
            1,
            cap - start,
            target,
        )
        .unwrap();
        for (history, value) in [(&mut state.keys, 1.0), (&mut state.values, 2.0)] {
            history::append_on(history, &filled(value, &[1, 2, rows, 1]), 2, cap, target).unwrap();
        }
        state.positions = Some(filled(5.0, &[3, 1, to]));
        state.block_keys = Some(filled(4.0, &[1, 1, to / 4, 1]));
        state.offset = to;
    }

    fn held_raw(state: &QsaState) -> Vec<f32> {
        state
            .raw_keys_on(().into())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn dropped_raw_keys_leave_the_open_block_for_every_later_step() {
        let target = StreamOrDevice::default();
        // Blocks a trim would pool again keep their raw keys.
        let mut state = pooled_positions();
        state.retained_block_ratio = None;
        state.drop_pooled_raw_on(4, target).unwrap();
        assert_eq!((state.raw_base, held_raw(&state).len()), (0, 2051));

        let mut state = pooled_positions();
        state.drop_pooled_raw_on(4, target).unwrap();
        assert_eq!(state.raw_base, 2048);
        assert_eq!(held_raw(&state), [2048.0, 2049.0, 2050.0]);
        // The next chunk appends behind the open block and drops again.
        append_pooled_positions(&mut state, 2059);
        assert_eq!(
            held_raw(&state),
            (2048..2059).map(|p| p as f32).collect::<Vec<_>>()
        );
        state.drop_pooled_raw_on(4, target).unwrap();
        assert_eq!((state.raw_base, state.raw_start()), (2056, 2056));
        assert_eq!(held_raw(&state), [2056.0, 2057.0, 2058.0]);
        // Decoding freezes a prefix that has no raw row left.
        state.freeze_raw_on(4, target).unwrap();
        assert!(state.raw_prefix.is_some());
        assert_eq!((state.raw_base, state.raw_start()), (2056, 2056));
        assert_eq!(held_raw(&state), [2056.0, 2057.0, 2058.0]);
        // A drop of a frozen prefix moves the base and keeps the tail.
        append_pooled_positions(&mut state, 2060);
        state.drop_pooled_raw_on(4, target).unwrap();
        assert_eq!((state.raw_base, state.raw_start()), (2056, 2056));
        assert_eq!(held_raw(&state), [2056.0, 2057.0, 2058.0, 2059.0]);
        // Trims: inside the tail, to a block boundary before it, and not
        // into a block whose raw keys are gone.
        state.trim_on(2057, target).unwrap();
        assert_eq!(held_raw(&state), [2056.0]);
        assert!(state.trim_on(2050, target).is_err());
        state.trim_on(2052, target).unwrap();
        assert_eq!(
            (state.raw_base, state.raw_start(), state.offset),
            (2052, 2052, 2052)
        );
        assert!(held_raw(&state).is_empty() && state.raw_prefix.is_none());
        assert_eq!(
            state.block_keys.as_ref().unwrap().shape().as_slice(),
            [1, 1, 513, 1]
        );
        append_pooled_positions(&mut state, 2055);
        assert_eq!(held_raw(&state), [2052.0, 2053.0, 2054.0]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rollback_point_restores_a_forward_that_dropped_raw_keys() {
        let target = StreamOrDevice::default();
        for frozen in [false, true] {
            let mut state = pooled_positions();
            if frozen {
                state.freeze_raw_on(4, target).unwrap();
            }
            let point = state.rollback_point_for(true);
            assert!(point.lengths.is_some());
            state.drop_pooled_raw_on(4, target).unwrap();
            append_pooled_positions(&mut state, 2059);
            state.roll_back(&point).unwrap();
            assert_eq!(state.offset, 2051);
            assert_eq!(state.raw_start(), 2048);
            assert_eq!(held_raw(&state).last(), Some(&2050.0));
            assert_eq!(
                state.raw_keys_on(target).unwrap().shape().as_slice()[1],
                2051 - state.raw_base
            );
            // The retried forward drops and appends the same way.
            state.drop_pooled_raw_on(4, target).unwrap();
            append_pooled_positions(&mut state, 2059);
            assert_eq!(
                held_raw(&state),
                (2048..2059).map(|p| p as f32).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn thawed_resident_prefix_keeps_its_rows_and_those_stored_since() {
        let target = StreamOrDevice::default();
        // Keys count positions up, values down; four spare rows behind them.
        let rows = |from: i32, to: i32, sign: f32| {
            let values: Vec<f32> = (from..to).flat_map(|p| [sign * p as f32; 2]).collect();
            let one = Array::try_from((values.as_slice(), [1, 1, to - from, 2])).unwrap();
            concatenate_on(&[&one, &one], 1, target).unwrap()
        };
        // Every row the state holds; a prefix nothing was stored behind has
        // no histories.
        let read = |state: &QsaState| {
            let (k, v) = match (&state.keys, &state.resident_prefix) {
                (None, Some(prefix)) => prefix.clone(),
                _ => state.resident_kv_on(target).unwrap(),
            };
            (k.to_vec::<f32>().unwrap(), v.to_vec::<f32>().unwrap())
        };
        let expected = |to: i32, sign: f32| rows(0, to, sign).to_vec::<f32>().unwrap();
        for spare in [0, 4] {
            let mut state = QsaState::new(64).unwrap();
            for (history, sign) in [(&mut state.keys, 1.0), (&mut state.values, -1.0)] {
                let held = rows(0, 6, sign);
                let buffer = if spare > 0 {
                    concatenate_on(&[&held, &rows(0, spare, 0.0)], 2, target).unwrap()
                } else {
                    held
                };
                let mut whole = History::exact(buffer, 2).unwrap();
                whole.truncate(6).unwrap();
                *history = Some(whole);
            }
            state.offset = 6;
            state.freeze_resident_on(false, target).unwrap();
            assert!(state.keys.is_none() && state.resident_source.is_some());
            assert_eq!(read(&state), (expected(6, 1.0), expected(6, -1.0)));
            // Rows stored behind the prefix join it when it thaws.
            history::append_on(&mut state.keys, &rows(6, 7, 1.0), 2, 64, target).unwrap();
            history::append_on(&mut state.values, &rows(6, 7, -1.0), 2, 64, target).unwrap();
            state.offset = 7;
            state.thaw_resident_on(target).unwrap();
            assert!(state.resident_prefix.is_none() && state.resident_source.is_none());
            assert_eq!(state.keys.as_ref().unwrap().len(), 7);
            assert_eq!(read(&state), (expected(7, 1.0), expected(7, -1.0)));
            // A prefill chunk appends behind them, and the next freeze views all.
            history::append_reserving_on(&mut state.keys, &rows(7, 12, 1.0), 2, 64, target)
                .unwrap();
            history::append_reserving_on(&mut state.values, &rows(7, 12, -1.0), 2, 64, target)
                .unwrap();
            state.offset = 12;
            state.freeze_resident_on(false, target).unwrap();
            assert_eq!(read(&state), (expected(12, 1.0), expected(12, -1.0)));
            // Thawing with nothing stored since gives the histories back.
            state.thaw_resident_on(target).unwrap();
            assert_eq!(read(&state), (expected(12, 1.0), expected(12, -1.0)));
            // A trim into the prefix drops the histories it viewed.
            state.freeze_resident_on(false, target).unwrap();
            state.positions = Some(filled(5.0, &[3, 1, 12]));
            state.raw_index_keys = Some(History::exact(filled(3.0, &[1, 12, 1]), 1).unwrap());
            state.trim_on(5, target).unwrap();
            assert!(state.resident_prefix.is_none() && state.resident_source.is_none());
            assert_eq!(read(&state), (expected(5, 1.0), expected(5, -1.0)));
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

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefill_rollback_point_with_retained_blocks_holds_no_history_buffer() {
        let target = StreamOrDevice::default();
        let mut state = two_positions();
        state.retained_block_ratio = Some(4);
        // A window that may freeze the raw index keeps every handle.
        assert!(state
            .rollback_point_for(forward_appends_only(restructure_max_width() as usize))
            .lengths
            .is_none());
        let point = state.rollback_point_for(forward_appends_only(8));
        assert!(point.lengths.is_some());
        assert!(point.rest.histories().into_iter().all(Option::is_none));
        for (history, axis, width) in [
            (&mut state.keys, 2, [1, 2, 8, 4]),
            (&mut state.values, 2, [1, 2, 8, 4]),
        ] {
            history::append_on(history, &filled(7.0, &width), axis, 4096, target).unwrap();
        }
        history::append_on(
            &mut state.raw_index_keys,
            &filled(9.0, &[1, 8, 4]),
            1,
            4096,
            target,
        )
        .unwrap();
        for history in state.histories() {
            history.as_ref().unwrap().buffer().eval().unwrap();
        }
        state.positions = Some(filled(6.0, &[3, 1, 10]));
        state.offset = 10;
        state.roll_back(&point).unwrap();
        assert_two_positions(&state);
        assert_eq!(state.retained_block_ratio, Some(4));
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefill_after_decode_rolls_back_a_frozen_raw_index_by_length() {
        let target = StreamOrDevice::default();
        let mut state = QsaState::new(4096).unwrap();
        state.keys = Some(History::exact(filled(1.0, &[1, 2, 2050, 1]), 2).unwrap());
        state.values = Some(History::exact(filled(2.0, &[1, 2, 2050, 1]), 2).unwrap());
        state.raw_index_keys = Some(History::exact(filled(3.0, &[1, 2050, 1]), 1).unwrap());
        state.block_keys = Some(filled(4.0, &[1, 1, 512, 1]));
        state.retained_block_ratio = Some(4);
        state.offset = 2050;
        state.freeze_raw_on(4, target).unwrap();
        assert!(state.raw_prefix.is_some());
        // A window that may move keys into a resident prefix keeps every handle.
        assert!(state
            .rollback_point_for(forward_appends_only(restructure_max_width() as usize))
            .lengths
            .is_none());
        let point = state.rollback_point_for(forward_appends_only(8));
        assert!(point.lengths.is_some());
        assert!(point.rest.histories().into_iter().all(Option::is_none));
        for (history, value) in [(&mut state.keys, 7.0), (&mut state.values, 8.0)] {
            history::append_on(history, &filled(value, &[1, 2, 8, 1]), 2, 4096, target).unwrap();
        }
        history::append_on(
            &mut state.raw_index_keys,
            &filled(9.0, &[1, 8, 1]),
            1,
            4096 - 2048,
            target,
        )
        .unwrap();
        state.block_tail = Some(filled(5.0, &[1, 1, 2, 1]));
        state.offset = 2058;
        state.roll_back(&point).unwrap();
        assert_eq!(state.offset, 2050);
        assert!(state.block_tail.is_none());
        let (k, v) = state.resident_kv_on(target).unwrap();
        assert_eq!(k.shape().as_slice(), [1, 2, 2050, 1]);
        assert!(k.to_vec::<f32>().unwrap().iter().all(|&x| x == 1.0));
        assert!(v.to_vec::<f32>().unwrap().iter().all(|&x| x == 2.0));
        let raw = state.raw_keys_on(target).unwrap();
        assert_eq!(raw.shape().as_slice(), [1, 2050, 1]);
        assert!(raw.to_vec::<f32>().unwrap().iter().all(|&x| x == 3.0));
        // A resident prefix may be moved back into the histories by any forward.
        state.resident_prefix = Some(state.resident_kv_on(target).unwrap());
        assert!(state
            .rollback_point_for(forward_appends_only(8))
            .lengths
            .is_none());
    }

    /// At exactly 2048 positions no pooled blocks are retained yet, so a
    /// decode step takes a length rollback point, while the same step on M5
    /// freezes the raw index and moves keys and values into a resident
    /// prefix. A failed step must still roll back to the same rows.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn decode_rollback_at_the_budget_restores_histories_moved_into_prefixes() {
        let target = StreamOrDevice::default();
        let mut state = QsaState::new(4096).unwrap();
        state.keys = Some(History::exact(filled(1.0, &[1, 2, 2048, 1]), 2).unwrap());
        state.values = Some(History::exact(filled(2.0, &[1, 2, 2048, 1]), 2).unwrap());
        state.raw_index_keys = Some(History::exact(filled(3.0, &[1, 2048, 1]), 1).unwrap());
        state.block_keys = Some(filled(4.0, &[1, 1, 512, 1]));
        state.offset = 2048;
        let point = state.rollback_point_for(forward_appends_only(1));
        assert!(point.lengths.is_some());
        state.freeze_raw_on(4, target).unwrap();
        assert!(state.raw_prefix.is_some());
        state.resident_prefix = Some(state.resident_kv_on(target).unwrap());
        state.keys = None;
        state.values = None;
        for (history, value) in [(&mut state.keys, 7.0), (&mut state.values, 8.0)] {
            history::append_on(history, &filled(value, &[1, 2, 1, 1]), 2, 4096, target).unwrap();
        }
        history::append_on(
            &mut state.raw_index_keys,
            &filled(9.0, &[1, 1, 1]),
            1,
            4096 - 2048,
            target,
        )
        .unwrap();
        state.offset = 2049;
        state.roll_back(&point).unwrap();
        assert_eq!(state.offset, 2048);
        let (k, v) = state.resident_kv_on(target).unwrap();
        assert_eq!(k.shape().as_slice(), [1, 2, 2048, 1]);
        assert!(k.to_vec::<f32>().unwrap().iter().all(|&x| x == 1.0));
        assert!(v.to_vec::<f32>().unwrap().iter().all(|&x| x == 2.0));
        let raw = state.raw_keys_on(target).unwrap();
        assert_eq!(raw.shape().as_slice(), [1, 2048, 1]);
        assert!(raw.to_vec::<f32>().unwrap().iter().all(|&x| x == 3.0));
        // The retried step appends after the same rows.
        history::append_on(
            &mut state.keys,
            &filled(7.0, &[1, 2, 1, 1]),
            2,
            4096,
            target,
        )
        .unwrap();
        let (k, _) = state.resident_kv_on(target).unwrap();
        assert_eq!(k.shape().as_slice(), [1, 2, 2049, 1]);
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

    /// The verifier's masked window must reduce every row exactly as the Q1
    /// decode of that row did, unless the window is split at a route edge.
    /// Guards the edge list against the pinned MLX routing on this device.
    #[test]
    fn verifier_window_rows_match_q1_attention_away_from_route_edges() {
        let (heads, kv, hd, seq) = (16, 2, 256, 4);
        let longest = MLX_VECTOR_ROUTE_EDGES[MLX_VECTOR_ROUTE_EDGES.len() - 1] + seq + 2;
        let sample = |seed: u64, shape: &[i32]| {
            let key = mlx::random::key(seed).unwrap();
            mlx::random::normal()
                .shape(shape)
                .dtype(Dtype::Bfloat16)
                .key(&key)
                .sample()
                .unwrap()
        };
        let q = sample(41, &[1, heads, seq, hd]);
        let k = sample(42, &[1, kv, longest, hd]);
        let v = sample(43, &[1, kv, longest, hd]);
        let scale = (hd as f32).powf(-0.5);
        let target: StreamOrDevice = ().into();
        let bits = |a: &Array| a.astype(Dtype::Float32).unwrap().to_vec::<f32>().unwrap();
        let prefix =
            |a: &Array, end: i32| a.slice(&[0, 0, 0, 0][..], &[1, kv, end, hd][..]).unwrap();
        let sdpa = |q: &Array, k: &Array, v: &Array, mask: Option<&Array>| {
            mlx::fast::scaled_dot_product_attention_on(q, k, v, scale, "", mask, None, target)
                .unwrap()
        };
        let mut offsets = vec![600, 1500, 3000, 12000];
        for edge in MLX_VECTOR_ROUTE_EDGES {
            offsets.extend(edge - seq - 1..=edge + 1);
        }
        for offset in offsets {
            let total = offset + seq;
            let mut visible = Vec::with_capacity((seq * total) as usize);
            for pos in 0..seq {
                visible.extend((0..total).map(|key| key <= offset + pos));
            }
            let mask = Array::try_from((visible.as_slice(), [1, 1, seq, total])).unwrap();
            let window = sdpa(&q, &prefix(&k, total), &prefix(&v, total), Some(&mask));
            let mut matches = true;
            for pos in 0..seq {
                let end = offset + pos + 1;
                let row_q = q
                    .slice(&[0, 0, pos, 0][..], &[1, heads, pos + 1, hd][..])
                    .unwrap();
                let (row_k, row_v) = (prefix(&k, end), prefix(&v, end));
                let q1 = bits(&sdpa(&row_q, &row_k, &row_v, None));
                let ones =
                    Array::try_from((vec![true; end as usize].as_slice(), [1, 1, 1, end])).unwrap();
                assert_eq!(
                    bits(&sdpa(&row_q, &row_k, &row_v, Some(&ones))),
                    q1,
                    "a split row with an all-visible mask must equal Q1 at {end}"
                );
                let row = window
                    .slice(&[0, 0, pos, 0][..], &[1, heads, pos + 1, hd][..])
                    .unwrap();
                matches &= bits(&row) == q1;
            }
            assert!(
                matches || crosses_vector_route_edge(offset + 1, total),
                "window ending at {total} differs from Q1 without crossing a listed MLX route edge"
            );
        }
    }
}

/// Qwen4 MoE's resident prefill kernels for a paged history: the grouped
/// kernel the resident route takes, and its pair kernel folded over spans.
#[cfg(unix)]
struct PagedKernels {
    m5: bool,
    grouped: bool,
    ratio: i32,
    target: StreamOrDevice,
}
#[cfg(unix)]
impl super::paged_qsa::PagedPrefill for PagedKernels {
    fn whole(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        selected: &Array,
        ends: &Array,
    ) -> Result<Option<Array>> {
        if !self.grouped {
            return Ok(None);
        }
        let len = k.shape().as_slice()[2];
        super::qwen4_m5_sdpa::prefill_on(
            q,
            k,
            v,
            len,
            selected,
            ends,
            self.ratio,
            self.m5,
            self.target,
        )
    }
    fn spans<'a>(
        &'a self,
        q: &'a Array,
        selected: &Array,
        ends: &Array,
    ) -> Result<Option<Box<dyn super::paged_qsa::SpanFold + 'a>>> {
        Ok(super::qwen4_m5_sdpa::PairSpans::begin_on(
            q,
            selected,
            ends,
            self.ratio,
            self.m5,
            self.target,
        )?
        .map(|spans| Box::new(spans) as Box<dyn super::paged_qsa::SpanFold>))
    }
}
#[cfg(unix)]
impl super::paged_qsa::SpanFold for super::qwen4_m5_sdpa::PairSpans {
    fn fold(&mut self, k: &Array, v: &Array, span: (i32, i32)) -> Result<()> {
        super::qwen4_m5_sdpa::PairSpans::fold(self, k, v, span)
    }
    fn state(&self) -> Vec<&Array> {
        super::qwen4_m5_sdpa::PairSpans::state(self).to_vec()
    }
    fn finish(self: Box<Self>) -> Result<Array> {
        super::qwen4_m5_sdpa::PairSpans::finish(*self)
    }
}
