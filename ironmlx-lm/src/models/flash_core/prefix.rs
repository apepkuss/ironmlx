//! Versioned, row-local durable Flash state. Unlike rollback snapshots this
//! codec binds validated state to the destination model, never a saved Arc.
use super::{
    cache::FlashLayerCache,
    config::FlashTextConfig,
    history::History,
    kv_pack::{self, PACKED_ROW},
    layer_state::LayerState,
    qsa_state::QsaState,
};
use crate::core::cache::{
    prefix_payload::{PrefixLayerKind, PrefixLayerSpec, PrefixTensorSpec},
    GatedDeltaCache,
};
use anyhow::{ensure, Context, Result};
use mlx::ops::{indexing::slice_strided, shape::concatenate};
use mlx::{Array, Dtype, StreamOrDevice};

const VERSION: i32 = 1;
fn spec(dtype: Dtype, shape: impl Into<Vec<i32>>) -> PrefixTensorSpec {
    PrefixTensorSpec {
        dtype,
        shape: shape.into(),
    }
}

/// The packed 8-bit rows ([`kv_pack`]) that hold a recurrent state of shape
/// `dims`; `None` when it does not divide into whole rows.
fn packed_recurrent_dims(dims: &[i32]) -> Option<[i32; 4]> {
    let &[batch, heads, values, keys] = dims else {
        return None;
    };
    let size = values * keys;
    (size > 0 && size % kv_pack::ROW == 0).then_some([
        batch,
        heads,
        size / kv_pack::ROW,
        PACKED_ROW,
    ])
}

fn pack_recurrent(state: &Array) -> Result<Array> {
    let shape = state.shape();
    let [batch, heads, rows, _] =
        packed_recurrent_dims(shape.as_slice()).context("recurrent state does not pack")?;
    let rows = state
        .astype(Dtype::Bfloat16)?
        .reshape([batch, heads, rows, kv_pack::ROW])?;
    kv_pack::pack_on(&rows, StreamOrDevice::default())
}

fn unpack_recurrent(packed: &Array, dims: &[i32]) -> Result<Array> {
    Ok(kv_pack::unpack_on(packed, StreamOrDevice::default())?
        .reshape(dims)?
        .astype(Dtype::Float32)?)
}

/// Tensor layout of one durable QSA row of `len` positions: keys, values,
/// raw indexer keys, MRoPE positions and the completed block keys, padded to
/// the most blocks `len` positions can complete. The keys and values are the
/// rows the state holds: 8-bit ones when `packed`, else BF16.
pub(crate) fn qsa_durable_specs(
    cfg: &FlashTextConfig,
    len: i32,
    packed: bool,
) -> Vec<PrefixTensorSpec> {
    let (dtype, width) = if packed {
        (Dtype::Uint8, PACKED_ROW)
    } else {
        (Dtype::Bfloat16, cfg.head_dim)
    };
    let rows = spec(dtype, vec![1, cfg.num_key_value_heads, len, width]);
    vec![
        rows.clone(),
        rows,
        spec(Dtype::Bfloat16, vec![1, len, cfg.indexer_head_dim]),
        spec(Dtype::Int32, vec![3, 1, len]),
        spec(
            Dtype::Bfloat16,
            vec![
                1,
                1,
                (len / cfg.indexer_compress_ratio).max(1),
                cfg.indexer_head_dim,
            ],
        ),
    ]
}

/// One QSA row as [`qsa_durable_specs`] lays it out, and how many completed
/// blocks the padded block keys hold. The raw indexer keys before
/// [`QsaState::raw_base`], which the state dropped, are zeros: the caller
/// records that position beside the payload.
pub(crate) fn qsa_durable_tensors(
    qsa: &QsaState,
    cfg: &FlashTextConfig,
) -> Result<(Vec<Array>, i32)> {
    let expected = qsa_durable_specs(cfg, qsa.offset, qsa.packed_kv());
    let (keys, values) = if let Some(history) = &qsa.paged {
        history.materialize(().into())?
    } else {
        let (keys, values) = qsa.resident_kv_on(().into())?;
        (
            keys.contiguous_on(false, ())?,
            values.contiguous_on(false, ())?,
        )
    };
    let mut arrays = vec![
        keys,
        values,
        if qsa.raw_base > 0 {
            concatenate(
                &[
                    &Array::zeros([1, qsa.raw_base, cfg.indexer_head_dim], Dtype::Bfloat16)?,
                    &qsa.raw_keys_on(().into())?,
                ],
                1,
            )?
        } else {
            qsa.raw_keys_on(().into())?
        },
        qsa.position_history_on(().into())?
            .context("incomplete Flash sparse positions")?,
    ];
    let mut blocks = 0;
    let block = if let Some(block) = &qsa.pooled_keys_on(().into())? {
        blocks = block.shape().as_slice()[2];
        let capacity = expected[4].shape[2];
        ensure!(
            (1..=capacity).contains(&blocks),
            "invalid Flash block count"
        );
        if blocks < capacity {
            concatenate(
                &[
                    block,
                    &Array::zeros(
                        [1, 1, capacity - blocks, expected[4].shape[3]],
                        block.dtype(),
                    )?,
                ],
                2,
            )?
        } else {
            block.clone()
        }
    } else {
        Array::zeros(expected[4].shape.as_slice(), expected[4].dtype)?
    };
    arrays.push(block);
    Ok((arrays, blocks))
}

/// Checks durable QSA tensors against [`qsa_durable_specs`] without reading
/// any history back. `raw_base` is where their raw indexer keys start
/// ([`QsaState::raw_base`]).
pub(crate) fn validate_qsa_durable(
    tensors: &[Array],
    cfg: &FlashTextConfig,
    len: i32,
    blocks: i32,
    raw_base: i32,
    packed: bool,
) -> Result<()> {
    let expected = qsa_durable_specs(cfg, len, packed);
    ensure!(
        tensors.len() == expected.len(),
        "QSA prefix tensor count mismatch"
    );
    for (tensor, spec) in tensors.iter().zip(&expected) {
        ensure!(
            tensor.dtype() == spec.dtype && tensor.shape().as_slice() == spec.shape,
            "QSA prefix tensor layout mismatch"
        );
    }
    ensure!(
        (0..=len / cfg.indexer_compress_ratio).contains(&blocks),
        "QSA prefix block count mismatch"
    );
    ensure!(
        raw_base % cfg.indexer_compress_ratio == 0
            && (0..=blocks * cfg.indexer_compress_ratio).contains(&raw_base),
        "QSA prefix raw index does not start within its pooled blocks"
    );
    ensure!(
        tensors[3].to_vec::<i32>()?.iter().all(|&p| p >= 0),
        "negative Flash MRoPE position"
    );
    Ok(())
}

/// `template` holding the validated durable row instead of its own history.
/// The template keeps its capacity and the drafting context slot is empty.
/// A row whose raw indexer keys start at `raw_base > 0` retains its pooled
/// blocks at `ratio` tokens each, as the state that dropped the rest did.
pub(crate) fn qsa_from_durable(
    template: &QsaState,
    tensors: &[Array],
    len: i32,
    blocks: i32,
    raw_base: i32,
    ratio: i32,
) -> Result<QsaState> {
    let mut qsa = template.clone();
    // Import a bounded durable prefix into a fresh logical history;
    // the next append may convert it to SSD under this model's policy.
    qsa.reset();
    qsa.keys = Some(History::exact(tensors[0].clone(), 2)?);
    qsa.values = Some(History::exact(tensors[1].clone(), 2)?);
    qsa.raw_index_keys = Some(History::exact(
        if raw_base > 0 {
            let width = tensors[2].shape().as_slice()[2];
            slice_strided(&tensors[2], [0, raw_base, 0], [1, len, width], [1, 1, 1])?
        } else {
            tensors[2].clone()
        },
        1,
    )?);
    if raw_base > 0 {
        qsa.raw_base = raw_base;
        qsa.retained_block_ratio = Some(ratio);
    }
    qsa.positions = Some(tensors[3].clone());
    qsa.block_keys = if blocks > 0 {
        Some(slice_strided(
            &tensors[4],
            [0, 0, 0, 0],
            [1, 1, blocks, tensors[4].shape().as_slice()[3]],
            [1, 1, 1, 1],
        )?)
    } else {
        None
    };
    qsa.offset = len;
    Ok(qsa)
}

impl FlashLayerCache {
    pub(crate) fn active_prefix_budget(
        &self,
    ) -> Option<(
        usize,
        std::sync::Arc<crate::core::active_pages::ActivePagesStats>,
    )> {
        self.rows.iter().find_map(|row| match row {
            LayerState::Sparse(qsa) => qsa
                .active
                .as_ref()
                .map(|pool| (pool.config.pack_bytes, std::sync::Arc::clone(&pool.stats))),
            _ => None,
        })
    }
    pub fn durable_prefix_contract(&self) -> Result<String> {
        self.prefix_contract
            .clone()
            .context("Flash prefix execution identity unavailable")
    }
    pub fn durable_prefix_spec(&self, len: i32) -> Result<PrefixLayerSpec> {
        ensure!(
            len > 0 && len <= self.cap(),
            "Flash prefix exceeds capacity"
        );
        let cfg = self
            .prefix_config
            .as_ref()
            .context("Flash durable layout unavailable")?;
        let mut tensors = vec![spec(Dtype::Int32, vec![6])];
        match &self.rows[0] {
            LayerState::Linear { gdn, ple } => {
                tensors.push(PrefixTensorSpec::from_array(gdn.conv_state()));
                let recurrent = PrefixTensorSpec::from_array(gdn.recurrent_state());
                tensors.push(match packed_recurrent_dims(&recurrent.shape) {
                    Some(dims) if self.packs_recurrent => spec(Dtype::Uint8, dims),
                    _ => recurrent,
                });
                tensors.push(spec(
                    Dtype::Uint32,
                    vec![if ple.is_some() {
                        (cfg.ngram_size - 1) as i32
                    } else {
                        1
                    }],
                ));
                tensors.push(spec(
                    Dtype::Bfloat16,
                    if ple.is_some() {
                        vec![
                            1,
                            (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size as i32,
                            cfg.hidden_size * cfg.hc_count,
                        ]
                    } else {
                        vec![1]
                    },
                ));
            }
            LayerState::Sparse(qsa) => {
                tensors.extend(qsa_durable_specs(cfg, len, qsa.packed_kv()));
            }
        }
        Ok(PrefixLayerSpec {
            kind: PrefixLayerKind::Flash,
            tensors,
        })
    }

    pub fn durable_prefix_for_row(&self, row: usize) -> Result<(Vec<Array>, i32)> {
        let state = self
            .rows
            .get(row)
            .context("Flash prefix row out of range")?;
        let len = state.position();
        let expected = self.durable_prefix_spec(len)?;
        let zero = |i: usize| -> Result<Array> {
            Ok(Array::zeros(
                expected.tensors[i].shape.as_slice(),
                expected.tensors[i].dtype,
            )?)
        };
        let mut meta = [VERSION, i32::try_from(self.layer)?, 0, len, 0, 0];
        let mut tensors = match state {
            LayerState::Linear { gdn, ple } => {
                let (history, convolution) = if let Some(ple) = ple {
                    ensure!(
                        ple.history.position == len as u64,
                        "Flash PLE position mismatch"
                    );
                    meta[4] = 1 | if ple.convolution.is_some() { 2 } else { 0 };
                    (
                        Array::try_from((
                            ple.history.tokens(),
                            [ple.history.tokens().len() as i32],
                        ))?,
                        ple.convolution.clone().unwrap_or(zero(4)?),
                    )
                } else {
                    (zero(3)?, zero(4)?)
                };
                vec![
                    gdn.conv_state().clone(),
                    if expected.tensors[2].dtype == Dtype::Uint8 {
                        pack_recurrent(gdn.recurrent_state())?
                    } else {
                        gdn.recurrent_state().clone()
                    },
                    history,
                    convolution,
                ]
            }
            LayerState::Sparse(qsa) => {
                meta[2] = 1;
                let cfg = self
                    .prefix_config
                    .as_ref()
                    .context("Flash durable layout unavailable")?;
                let (arrays, blocks) = qsa_durable_tensors(qsa, cfg)?;
                meta[4] = qsa.raw_base;
                meta[5] = blocks;
                arrays
            }
        };
        tensors.insert(0, Array::try_from((meta.as_slice(), [6]))?);
        self.validate_durable_prefix(&tensors, row, len)?;
        Ok((tensors, len))
    }

    /// All metadata and shapes are checked before any destination row changes.
    pub fn validate_durable_prefix(&self, tensors: &[Array], row: usize, len: i32) -> Result<()> {
        let template = self
            .rows
            .get(row)
            .context("Flash prefix row out of range")?;
        let expected = self.durable_prefix_spec(len)?;
        ensure!(
            tensors.len() == expected.tensors.len(),
            "Flash prefix tensor count mismatch"
        );
        for (tensor, spec) in tensors.iter().zip(&expected.tensors) {
            ensure!(
                tensor.dtype() == spec.dtype && tensor.shape().as_slice() == spec.shape,
                "Flash prefix tensor layout mismatch"
            );
        }
        let meta = tensors[0].to_vec::<i32>()?;
        ensure!(
            meta[0] == VERSION && meta[1] == i32::try_from(self.layer)? && meta[3] == len,
            "Flash prefix format/layer/position mismatch"
        );
        match template {
            LayerState::Linear { ple, .. } => {
                ensure!(
                    meta[2] == 0
                        && meta[5] == 0
                        && meta[4] & !3 == 0
                        && (meta[4] & 1 != 0) == ple.is_some()
                        && (meta[4] & 2 == 0 || ple.is_some()),
                    "Flash prefix linear flags mismatch"
                );
                if let Some(ple) = ple {
                    let mut history = ple.history.clone();
                    history.restore(
                        tensors[3].to_vec::<u32>()?,
                        len as u64,
                        self.prefix_config.as_ref().unwrap().vocab_size,
                    )?;
                }
            }
            LayerState::Sparse(_) => {
                let ratio = self.prefix_config.as_ref().unwrap().indexer_compress_ratio;
                // meta[4] is where the raw indexer keys start; builds
                // before it existed took only 0 there and refuse the rest.
                ensure!(
                    meta[2] == 1
                        && (0..=len / ratio).contains(&meta[5])
                        && meta[4] % ratio == 0
                        && (0..=meta[5] * ratio).contains(&meta[4]),
                    "Flash prefix sparse metadata mismatch"
                );
                ensure!(
                    tensors[4].to_vec::<i32>()?.iter().all(|&p| p >= 0),
                    "negative Flash MRoPE position"
                );
            }
        }
        Ok(())
    }

    pub fn restore_durable_prefix(
        &mut self,
        tensors: &[Array],
        row: usize,
        len: i32,
    ) -> Result<()> {
        self.validate_durable_prefix(tensors, row, len)?;
        let meta = tensors[0].to_vec::<i32>()?;
        let restored = match &self.rows[row] {
            LayerState::Linear { gdn, ple } => {
                let mut gdn = GatedDeltaCache::from_snapshot(&gdn.snapshot(), self.cap())?;
                let recurrent = if tensors[2].dtype() == Dtype::Uint8 {
                    unpack_recurrent(&tensors[2], gdn.recurrent_state().shape().as_slice())?
                } else {
                    tensors[2].clone()
                };
                gdn.restore_prefix_state_for_row_on(&tensors[1], &recurrent, 0, len, ())?;
                let mut ple = ple.clone();
                if let Some(ple) = &mut ple {
                    ple.history.restore(
                        tensors[3].to_vec::<u32>()?,
                        len as u64,
                        self.prefix_config.as_ref().unwrap().vocab_size,
                    )?;
                    ple.convolution = (meta[4] & 2 != 0).then(|| tensors[4].clone());
                }
                LayerState::Linear {
                    gdn: Box::new(gdn),
                    ple,
                }
            }
            LayerState::Sparse(qsa) => {
                let ratio = self.prefix_config.as_ref().unwrap().indexer_compress_ratio;
                LayerState::Sparse(qsa_from_durable(
                    qsa,
                    &tensors[1..],
                    len,
                    meta[5],
                    meta[4],
                    ratio,
                )?)
            }
        };
        self.rows[row] = restored;
        self.prefixes.clear();
        self.refresh_offsets();
        Ok(())
    }
}

/// A tensor of a durable payload that only gains rows as its prefix grows:
/// the first `rows` along `axis` are final, whatever follows is padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrowingRows {
    /// Which tensor of the payload.
    pub tensor: usize,
    pub axis: usize,
    pub rows: i32,
}

/// The growing tensors among `tensors`, which [`qsa_durable_specs`] lays out
/// after one metadata tensor. `None` when they are something else.
fn growing_qsa_rows(tensors: &[Array], len: i32, blocks: i32) -> Option<Vec<GrowingRows>> {
    const AXES: [usize; 5] = [2, 2, 1, 2, 2];
    if tensors.len() <= AXES.len() {
        return None;
    }
    AXES.iter()
        .enumerate()
        .map(|(i, &axis)| {
            let rows = if i + 1 == AXES.len() { blocks } else { len };
            let held = *tensors[i + 1].shape().as_slice().get(axis)?;
            let whole = i + 1 == AXES.len() || held == len;
            (whole && (0..=held).contains(&rows)).then_some(GrowingRows {
                tensor: i + 1,
                axis,
                rows,
            })
        })
        .collect()
}

/// The growing tensors of a Flash layer's durable payload; none for a layer
/// whose whole state has a fixed size.
pub fn growing_layer_rows(tensors: &[Array]) -> Result<Vec<GrowingRows>> {
    if tensors.len() != SPARSE_TENSORS {
        return Ok(Vec::new());
    }
    let meta = tensors[META].to_vec::<i32>()?;
    Ok(match meta[..] {
        [_, _, 1, len, _, blocks] => growing_qsa_rows(tensors, len, blocks).unwrap_or_default(),
        _ => Vec::new(),
    })
}

/// Names an MTP prefix state that is `[_, _, positions, blocks, ..]`, then
/// one QSA row in the shared durable layout, then fixed-size tensors.
pub(crate) const MTP_QSA_STATE_FORMAT: &str = "mtp-qsa-v1";

/// The growing tensors of an MTP prefix state saved as `format`; none when
/// the format is not known to have any.
pub fn growing_mtp_rows(format: &str, state: &[Array]) -> Result<Vec<GrowingRows>> {
    if state.is_empty() || !format.contains(MTP_QSA_STATE_FORMAT) {
        return Ok(Vec::new());
    }
    let meta = state[0].to_vec::<i32>()?;
    Ok(match meta[..] {
        [_, _, len, blocks, _, _] => growing_qsa_rows(state, len, blocks).unwrap_or_default(),
        _ => Vec::new(),
    })
}

/// Index of each tensor of a sparse row's durable payload.
const META: usize = 0;
const KEYS: usize = 1;
const VALUES: usize = 2;
const RAW_KEYS: usize = 3;
const POSITIONS: usize = 4;
const BLOCKS: usize = 5;
const SPARSE_TENSORS: usize = 6;
/// Where [`FlashLayerCache::split_durable_prefix`] puts the completed blocks.
const RUN_ROWS: usize = 4;

fn slice_axis(array: &Array, axis: usize, start: i32, stop: i32) -> Result<Array> {
    let shape = array.shape();
    let dims = shape.as_slice();
    let mut begin = vec![0; dims.len()];
    let mut end = dims.to_vec();
    begin[axis] = start;
    end[axis] = stop;
    Ok(slice_strided(
        array,
        begin.as_slice(),
        end.as_slice(),
        vec![1; dims.len()].as_slice(),
    )?)
}

/// Joins consecutive runs of [`FlashLayerCache::split_durable_prefix`] into
/// the run they cover together.
pub fn join_durable_runs(runs: &[Vec<Array>]) -> Result<Vec<Array>> {
    ensure!(
        !runs.is_empty()
            && runs
                .iter()
                .all(|run| run.len() == RUN_ROWS || run.len() == RUN_ROWS + 2),
        "Flash prefix run layout mismatch"
    );
    if let [only] = runs {
        return Ok(only.clone());
    }
    let mut joined = Vec::with_capacity(RUN_ROWS + 2);
    for slot in 0..RUN_ROWS {
        joined.push(concatenate(
            &runs.iter().map(|run| &run[slot]).collect::<Vec<_>>(),
            2,
        )?);
    }
    // Block keys continue each other from the first run that has any; a run
    // may repeat blocks an earlier one holds.
    let mut origin = 0;
    let mut end = 0;
    let mut parts: Vec<Array> = Vec::new();
    for run in runs.iter().filter(|run| run.len() > RUN_ROWS) {
        let blocks = &run[RUN_ROWS];
        let first = run[RUN_ROWS + 1].to_vec::<i32>()?[0];
        let count = blocks.shape().as_slice()[2];
        if parts.is_empty() || first <= origin {
            parts.clear();
            origin = first;
            end = first;
        }
        ensure!(
            first <= end && first + count >= end,
            "Flash prefix blocks are not consecutive at {end}"
        );
        if first + count > end {
            parts.push(slice_axis(blocks, 2, end - first, count)?);
            end = first + count;
        }
    }
    if !parts.is_empty() {
        joined.push(match parts.as_slice() {
            [only] => only.clone(),
            _ => concatenate(&parts.iter().collect::<Vec<_>>(), 2)?,
        });
        joined.push(Array::try_from(([origin].as_slice(), [1]))?);
    }
    Ok(joined)
}

impl FlashLayerCache {
    /// Splits a sparse layer's durable payload into its fixed-size metadata
    /// and the run of positions `[from, len)`, so payloads that extend each
    /// other can share what comes before `from`. `None` for a layer whose
    /// whole state has a fixed size.
    ///
    /// A run holds the keys, values, raw indexer keys and MRoPE positions as
    /// 4-D arrays with the position on axis 2, then, when it completes any
    /// blocks, their keys and the index of the first one.
    pub fn split_durable_prefix(
        &self,
        tensors: &[Array],
        from: i32,
    ) -> Result<Option<(Array, Vec<Array>)>> {
        if !matches!(self.rows.first(), Some(LayerState::Sparse(_))) {
            return Ok(None);
        }
        ensure!(
            tensors.len() == SPARSE_TENSORS,
            "Flash prefix tensor count mismatch"
        );
        let cfg = self
            .prefix_config
            .as_ref()
            .context("Flash durable layout unavailable")?;
        let meta = tensors[META].to_vec::<i32>()?;
        ensure!(meta.len() == 6, "Flash prefix metadata mismatch");
        let (len, blocks) = (meta[3], meta[5]);
        ensure!(
            0 <= from && from < len,
            "Flash prefix run {from}..{len} is empty"
        );
        let raw = &tensors[RAW_KEYS];
        let mut run = vec![
            slice_axis(&tensors[KEYS], 2, from, len)?,
            slice_axis(&tensors[VALUES], 2, from, len)?,
            slice_axis(raw, 1, from, len)?.reshape([1, 1, len - from, cfg.indexer_head_dim])?,
            slice_axis(&tensors[POSITIONS], 2, from, len)?.reshape([3, 1, len - from, 1])?,
        ];
        // A prefix within the index budget attends to every block and has
        // no block keys yet, so a run that starts there brings all of them.
        let first = if from <= cfg.indexer_budget {
            0
        } else {
            from / cfg.indexer_compress_ratio
        };
        if blocks > first {
            run.push(slice_axis(&tensors[BLOCKS], 2, first, blocks)?);
            run.push(Array::try_from(([first].as_slice(), [1]))?);
        }
        Ok(Some((tensors[META].clone(), run)))
    }

    /// The payload [`Self::split_durable_prefix`] took apart, from its
    /// metadata and the consecutive runs that cover it from position 0.
    pub fn join_durable_prefix(&self, meta: &Array, runs: &[Vec<Array>]) -> Result<Vec<Array>> {
        let cfg = self
            .prefix_config
            .as_ref()
            .context("Flash durable layout unavailable")?;
        let fields = meta.to_vec::<i32>()?;
        ensure!(fields.len() == 6, "Flash prefix metadata mismatch");
        let (len, blocks) = (fields[3], fields[5]);
        let mut run = join_durable_runs(runs)?;
        for rows in &run[..RUN_ROWS] {
            let shape = rows.shape();
            ensure!(
                shape.as_slice().len() == 4 && shape.as_slice()[2] == len,
                "Flash prefix runs do not cover {len} positions"
            );
        }
        let capacity = (len / cfg.indexer_compress_ratio).max(1);
        let dim = cfg.indexer_head_dim;
        let held = if run.len() > RUN_ROWS {
            ensure!(
                run[RUN_ROWS + 1].to_vec::<i32>()? == [0],
                "Flash prefix lacks its first blocks"
            );
            run.truncate(RUN_ROWS + 1);
            run.pop()
        } else {
            None
        };
        let count = held.as_ref().map_or(0, |keys| keys.shape().as_slice()[2]);
        ensure!(
            count == blocks && blocks <= capacity,
            "Flash prefix holds {count} of {blocks} blocks"
        );
        let padding = |count: i32| Array::zeros([1, 1, count, dim], Dtype::Bfloat16);
        let block_keys = match held {
            Some(keys) if blocks < capacity => {
                concatenate(&[&keys, &padding(capacity - blocks)?], 2)?
            }
            Some(keys) => keys,
            None => padding(capacity)?,
        };
        let positions = run.pop().context("Flash prefix positions")?;
        let raw = run.pop().context("Flash prefix raw keys")?;
        let values = run.pop().context("Flash prefix values")?;
        let keys = run.pop().context("Flash prefix keys")?;
        Ok(vec![
            meta.clone(),
            keys,
            values,
            raw.reshape([1, len, dim])?,
            positions.reshape([3, 1, len])?,
            block_keys,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::flash_core::{
        config::FlashTextConfig, layer_state::PleState, qsa_state::QsaState,
    };
    use std::sync::Arc;
    fn cfg() -> FlashTextConfig {
        FlashTextConfig::parse(
            &serde_json::from_str(include_str!(
                "../../../tests/fixtures/qwen38_flash_next/config.json"
            ))
            .unwrap(),
            "qwen4_exp",
            "qwen4_exp_text",
        )
        .unwrap()
    }
    fn linear() -> FlashLayerCache {
        let cfg = cfg();
        let mut cache = FlashLayerCache::new(
            vec![LayerState::Linear {
                gdn: Box::new(
                    GatedDeltaCache::new_with_cap(1, 4, 8, 1, 2, 32, Dtype::Bfloat16, 64).unwrap(),
                ),
                ple: Some(PleState::from_history(cfg.ple_index(0).unwrap().history())),
            }],
            Arc::new(()),
            0,
            64,
        )
        .unwrap();
        cache.prefix_config = Some(Arc::new(cfg));
        cache
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn durable_linear_preserves_eos_history_state_and_reset_template() {
        let mut source = linear();
        let cfg = source.prefix_config.clone().unwrap();
        let LayerState::Linear {
            gdn,
            ple: Some(ple),
        } = &mut source.rows[0]
        else {
            unreachable!()
        };
        let tokens = [17, cfg.eos_token_id, 21];
        gdn.advance(&[3]).unwrap();
        cfg.ple_index(0)
            .unwrap()
            .indices(&tokens, &mut ple.history)
            .unwrap();
        ple.convolution = Some(
            Array::zeros(
                [
                    1,
                    (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size as i32,
                    cfg.hidden_size * cfg.hc_count,
                ],
                Dtype::Bfloat16,
            )
            .unwrap(),
        );
        source.refresh_offsets();
        let (payload, len) = source.durable_prefix_for_row(0).unwrap();
        let mut destination = linear();
        assert!(!Arc::ptr_eq(&source.instance, &destination.instance));
        destination
            .restore_durable_prefix(&payload, 0, len)
            .unwrap();
        assert_eq!(destination.offsets(), [3]);
        let LayerState::Linear {
            ple: Some(restored),
            ..
        } = &destination.rows[0]
        else {
            unreachable!()
        };
        assert_eq!(restored.history.tokens(), [cfg.eos_token_id, 21]);
        assert_eq!(restored.history.position, 3);
        assert!(restored.convolution.is_some());
        destination.reset().unwrap();
        let LayerState::Linear {
            ple: Some(restored),
            ..
        } = &destination.rows[0]
        else {
            unreachable!()
        };
        assert_eq!(restored.history.position, 0);
        assert_eq!(restored.history.tokens(), [cfg.eos_token_id; 2]);
        assert!(restored.convolution.is_none());
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn malformed_history_or_metadata_never_mutates_destination() {
        let mut source = linear();
        let LayerState::Linear {
            gdn,
            ple: Some(ple),
        } = &mut source.rows[0]
        else {
            unreachable!()
        };
        gdn.advance(&[3]).unwrap();
        ple.history.position = 3;
        let (mut payload, _) = source.durable_prefix_for_row(0).unwrap();
        let mut destination = linear();
        payload[3] = Array::try_from(([u32::MAX; 2].as_slice(), [2])).unwrap();
        assert!(destination.restore_durable_prefix(&payload, 0, 3).is_err());
        assert_eq!(destination.offsets(), [0]);
        payload[0] = Array::try_from(([2, 0, 0, 3, 1, 0].as_slice(), [6])).unwrap();
        assert!(destination.restore_durable_prefix(&payload, 0, 3).is_err());
        assert_eq!(destination.offsets(), [0]);
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn sparse_roundtrip_preserves_missing_or_completed_blocks_and_isolates_rows() {
        let cfg = cfg();
        let len = cfg.indexer_compress_ratio * 2;
        let mut cache = FlashLayerCache::new(
            vec![
                LayerState::Sparse(QsaState::new(len + 8).unwrap()),
                LayerState::Sparse(QsaState::new(len + 8).unwrap()),
            ],
            Arc::new(()),
            3,
            len + 8,
        )
        .unwrap();
        cache.prefix_config = Some(Arc::new(cfg.clone()));
        let spec = cache.durable_prefix_spec(len).unwrap();
        let mut payload = spec
            .tensors
            .iter()
            .map(|s| Array::zeros(s.shape.as_slice(), s.dtype).unwrap())
            .collect::<Vec<_>>();
        payload[0] = Array::try_from(([1, 3, 1, len, 0, 1].as_slice(), [6])).unwrap();
        cache.restore_durable_prefix(&payload, 1, len).unwrap();
        assert_eq!(cache.offsets(), [0, len]);
        let (encoded, _) = cache.durable_prefix_for_row(1).unwrap();
        assert_eq!(encoded[0].to_vec::<i32>().unwrap()[5], 1);
        payload[0] = Array::try_from(([1, 3, 1, len, 0, 0].as_slice(), [6])).unwrap();
        cache.restore_durable_prefix(&payload, 0, len).unwrap();
        let LayerState::Sparse(qsa) = &cache.rows[0] else {
            unreachable!()
        };
        assert!(qsa.block_keys.is_none());
        assert_eq!(
            cache.durable_prefix_for_row(0).unwrap().0[0]
                .to_vec::<i32>()
                .unwrap()[5],
            0
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn a_packed_recurrent_state_reads_back_within_half_a_step() {
        // [heads 2, values 16, keys 32]: two rows of 256 a head.
        let make = |packs| {
            let gdn = GatedDeltaCache::new_with_cap(1, 4, 8, 2, 32, 16, Dtype::Bfloat16, 64);
            let mut cache = FlashLayerCache::new(
                vec![LayerState::Linear {
                    gdn: Box::new(gdn.unwrap()),
                    ple: None,
                }],
                Arc::new(()),
                0,
                64,
            )
            .unwrap();
            cache.prefix_config = Some(Arc::new(cfg()));
            cache.packs_recurrent = packs;
            cache
        };
        let state = |cache: &FlashLayerCache| {
            let LayerState::Linear { gdn, .. } = &cache.rows[0] else {
                unreachable!()
            };
            (
                gdn.recurrent_state().shape().as_slice().to_vec(),
                gdn.recurrent_state().to_vec::<f32>().unwrap(),
            )
        };
        let mut source = make(true);
        let (dims, zeros) = state(&source);
        let values: Vec<f32> = (0..zeros.len())
            .map(|i| ((i * 37 % 256) as f32 - 128.0) * if i < 256 { 0.5 } else { 0.001 })
            .collect();
        let LayerState::Linear { gdn, .. } = &mut source.rows[0] else {
            unreachable!()
        };
        let recurrent = Array::try_from((values.as_slice(), dims.as_slice())).unwrap();
        let conv = gdn.conv_state().clone();
        gdn.restore_prefix_state_for_row_on(&conv, &recurrent, 0, 3, ())
            .unwrap();
        source.refresh_offsets();

        let (payload, len) = source.durable_prefix_for_row(0).unwrap();
        assert_eq!(payload[2].shape().as_slice(), [1, 2, 2, PACKED_ROW]);
        assert_eq!(
            source.durable_prefix_spec(len).unwrap().tensors[2],
            PrefixTensorSpec::from_array(&payload[2])
        );
        let mut destination = make(true);
        destination
            .restore_durable_prefix(&payload, 0, len)
            .unwrap();
        for (row, (got, want)) in state(&destination)
            .1
            .chunks(256)
            .zip(values.chunks(256))
            .enumerate()
        {
            let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in got.iter().zip(want) {
                // Half a step, and the two roundings to BF16.
                assert!(
                    (a - b).abs() <= largest * (0.5 / 127.0 + 1.0 / 128.0),
                    "row {row}"
                );
            }
        }
        // A cache that keeps exact states takes no packed one.
        assert!(make(false)
            .restore_durable_prefix(&payload, 0, len)
            .is_err());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn packed_rows_are_stored_and_restored_byte_for_byte() {
        let cfg = cfg();
        let (len, cap) = (5, 16);
        let sparse = |packed: bool| {
            let state = QsaState::new(cap).unwrap().with_packed_kv(packed);
            let mut cache =
                FlashLayerCache::new(vec![LayerState::Sparse(state)], Arc::new(()), 3, cap)
                    .unwrap();
            cache.prefix_config = Some(Arc::new(cfg.clone()));
            cache
        };
        let mut source = sparse(true);
        let shape = [1, cfg.num_key_value_heads, len, cfg.head_dim];
        let rows = |seed: i32| {
            let n: i32 = shape.iter().product();
            let x: Vec<f32> = (0..n)
                .map(|i| ((i * 37 + seed * 11) % 509 - 254) as f32 * 0.013 * (1 + i / 256) as f32)
                .collect();
            let x = Array::try_from((x.as_slice(), shape))
                .unwrap()
                .astype(Dtype::Bfloat16)
                .unwrap();
            super::super::kv_pack::pack_on(&x, ().into()).unwrap()
        };
        let (keys, values) = (rows(1), rows(2));
        let mut payload = source
            .durable_prefix_spec(len)
            .unwrap()
            .tensors
            .iter()
            .map(|s| Array::zeros(s.shape.as_slice(), s.dtype).unwrap())
            .collect::<Vec<_>>();
        payload[0] = Array::try_from(([VERSION, 3, 1, len, 0, 0].as_slice(), [6])).unwrap();
        payload[1] = keys.clone();
        payload[2] = values.clone();
        source.restore_durable_prefix(&payload, 0, len).unwrap();
        let (stored, _) = source.durable_prefix_for_row(0).unwrap();
        for (stored, held) in stored[1..3].iter().zip([&keys, &values]) {
            assert_eq!(stored.dtype(), Dtype::Uint8);
            assert_eq!(
                stored.shape().as_slice(),
                [1, cfg.num_key_value_heads, len, PACKED_ROW]
            );
            assert_eq!(stored.to_vec::<u8>().unwrap(), held.to_vec::<u8>().unwrap());
        }
        // A state of the other precision refuses the rows and stays empty.
        let mut wide = sparse(false);
        assert!(wide.restore_durable_prefix(&stored, 0, len).is_err());
        assert_eq!(wide.offsets(), [0]);
        let wide_spec = wide.durable_prefix_spec(len).unwrap();
        assert_eq!(wide_spec.tensors[1].dtype, Dtype::Bfloat16);
    }

    /// Payloads of one conversation split at each other's ends and joined
    /// again are the payloads byte for byte, whether or not the first ones
    /// were short enough to have no block keys.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn sparse_payloads_split_into_runs_and_join_unchanged() {
        let cfg = cfg();
        let (ratio, budget) = (cfg.indexer_compress_ratio, cfg.indexer_budget);
        let cap = budget * 3;
        let mut cache = FlashLayerCache::new(
            vec![LayerState::Sparse(QsaState::new(cap).unwrap())],
            Arc::new(()),
            3,
            cap,
        )
        .unwrap();
        cache.prefix_config = Some(Arc::new(cfg.clone()));
        // Position-dependent rows; a longer payload repeats a shorter one's.
        let rows = |spec: &PrefixTensorSpec, axis: usize| {
            let count: i32 = spec.shape.iter().product();
            let inner: i32 = spec.shape[axis + 1..].iter().product();
            let values: Vec<i32> = (0..count)
                .map(|i| (i / inner % spec.shape[axis]) * 7 % 251 + i % inner % 5)
                .collect();
            Array::try_from((values.as_slice(), spec.shape.as_slice()))
                .unwrap()
                .astype(spec.dtype)
                .unwrap()
        };
        let payload = |cache: &FlashLayerCache, len: i32| {
            let specs = cache.durable_prefix_spec(len).unwrap().tensors;
            let blocks = if len <= budget { 0 } else { len / ratio };
            let meta = [VERSION, 3, 1, len, 0, blocks];
            let mut tensors = vec![Array::try_from((meta.as_slice(), [6])).unwrap()];
            for (spec, axis) in specs[1..5].iter().zip([2, 2, 1, 2]) {
                tensors.push(rows(spec, axis));
            }
            tensors.push(if blocks > 0 {
                rows(&specs[5], 2)
            } else {
                Array::zeros(specs[5].shape.as_slice(), specs[5].dtype).unwrap()
            });
            tensors
        };
        let lens = [2, budget - 3, budget + 1, budget + 6, budget * 2 + 3];
        let mut runs = Vec::new();
        let mut from = 0;
        for len in lens {
            let whole = payload(&cache, len);
            let (meta, run) = cache.split_durable_prefix(&whole, from).unwrap().unwrap();
            assert_eq!(run[0].shape().as_slice()[2], len - from);
            runs.push(run);
            let joined = cache.join_durable_prefix(&meta, &runs).unwrap();
            let bits = |a: &Array| a.astype(Dtype::Float32).unwrap().to_vec::<f32>().unwrap();
            for (joined, whole) in joined.iter().zip(&whole) {
                assert_eq!(joined.dtype(), whole.dtype());
                assert_eq!(joined.shape(), whole.shape());
                assert_eq!(bits(joined), bits(whole), "at {len}");
            }
            cache.restore_durable_prefix(&joined, 0, len).unwrap();
            assert_eq!(cache.offsets(), [len]);
            from = len;
        }
        // Fewer positions than the metadata says is an error, not a restore.
        let (meta, _) = cache
            .split_durable_prefix(&payload(&cache, cap - 1), 0)
            .unwrap()
            .unwrap();
        assert!(cache.join_durable_prefix(&meta, &runs).is_err());
    }

    /// A row that dropped the raw keys of its pooled blocks is saved with
    /// where the rest start, and restored it holds the same rows.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn sparse_payload_keeps_where_dropped_raw_keys_start() {
        let cfg = cfg();
        let (ratio, budget) = (cfg.indexer_compress_ratio, cfg.indexer_budget);
        let cap = budget * 3;
        let fresh = || {
            let mut cache = FlashLayerCache::new(
                vec![LayerState::Sparse(QsaState::new(cap).unwrap())],
                Arc::new(()),
                3,
                cap,
            )
            .unwrap();
            cache.prefix_config = Some(Arc::new(cfg.clone()));
            cache
        };
        let len = budget + 6;
        let (blocks, base) = (len / ratio, len / ratio * ratio);
        let mut cache = fresh();
        let specs = cache.durable_prefix_spec(len).unwrap().tensors;
        let ramp = |spec: &PrefixTensorSpec| {
            let count: i32 = spec.shape.iter().product();
            let values: Vec<i32> = (0..count).map(|i| i % 97 + 1).collect();
            Array::try_from((values.as_slice(), spec.shape.as_slice()))
                .unwrap()
                .astype(spec.dtype)
                .unwrap()
        };
        let meta = [VERSION, 3, 1, len, 0, blocks];
        let mut whole = vec![Array::try_from((meta.as_slice(), [6])).unwrap()];
        whole.extend(specs[1..].iter().map(ramp));
        cache.restore_durable_prefix(&whole, 0, len).unwrap();
        let LayerState::Sparse(qsa) = &mut cache.rows[0] else {
            unreachable!()
        };
        qsa.retained_block_ratio = Some(ratio);
        qsa.drop_pooled_raw_on(ratio, ().into()).unwrap();
        assert_eq!(qsa.raw_base, base);
        let (stored, _) = cache.durable_prefix_for_row(0).unwrap();
        assert_eq!(stored[META].to_vec::<i32>().unwrap()[4], base);
        let bits = |a: &Array| a.astype(Dtype::Float32).unwrap().to_vec::<f32>().unwrap();
        let width = cfg.indexer_head_dim as usize;
        let (raw, original) = (bits(&stored[RAW_KEYS]), bits(&whole[RAW_KEYS]));
        assert!(raw[..base as usize * width].iter().all(|&x| x == 0.0));
        assert_eq!(
            raw[base as usize * width..],
            original[base as usize * width..]
        );
        for i in [KEYS, VALUES, POSITIONS, BLOCKS] {
            assert_eq!(bits(&stored[i]), bits(&whole[i]));
        }
        let mut restored = fresh();
        restored.restore_durable_prefix(&stored, 0, len).unwrap();
        let LayerState::Sparse(qsa) = &restored.rows[0] else {
            unreachable!()
        };
        assert_eq!(
            (qsa.raw_base, qsa.retained_block_ratio),
            (base, Some(ratio))
        );
        assert_eq!(
            bits(&qsa.raw_keys_on(().into()).unwrap()),
            original[base as usize * width..]
        );
        // A start inside a block, or past the pooled ones, is refused.
        for bad in [base - 1, base + ratio] {
            let mut meta = stored[META].to_vec::<i32>().unwrap();
            meta[4] = bad;
            let mut broken = stored.clone();
            broken[META] = Array::try_from((meta.as_slice(), [6])).unwrap();
            assert!(fresh().restore_durable_prefix(&broken, 0, len).is_err());
        }
    }
}
