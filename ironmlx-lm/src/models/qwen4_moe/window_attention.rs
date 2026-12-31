//! Attention of one verification window whose rows form a tree. The rows'
//! keys and values stay apart from the committed history until a path of
//! them is kept, so rows at the same position do not collide and every row
//! reads exactly its own path.
use super::super::window_tree;
use super::*;
use crate::models::flash_core::kv_pack;
use crate::models::flash_core::qsa_state::WindowRows;

const RATIO: i32 = 4;

/// One request's part of a window: its state, its rows as a tree and their
/// positions `[3, 1, rows]`.
pub(in super::super) struct WindowLane<'a> {
    pub state: &'a mut QsaState,
    pub tree: std::rc::Rc<window_tree::WindowTree>,
    pub positions: &'a Array,
}

/// What a window's rows read of the history before it.
enum Pages {
    /// Every page up to a row's own position, the bitmap being this wide.
    All(i32),
    Of(Array),
}

impl QsaAttention {
    /// Add positions whose attention output nothing reads: their keys,
    /// values and index keys join the history and no query runs.
    pub(in super::super) fn append_on(
        &self,
        input: &Array,
        cache: &mut QsaState,
        positions: &Array,
        target: StreamOrDevice,
    ) -> Result<()> {
        let cfg = &self.cfg;
        let seq = input.shape().as_slice()[1];
        let (kv, hd) = (cfg.num_key_value_heads, cfg.head_dim);
        let (heads, width) = (cfg.indexer_n_heads, cfg.indexer_head_dim);
        ensure!(
            cache.allows_resident_prefix()
                && positions.shape().as_slice() == [3, 1, seq]
                && cache
                    .offset
                    .checked_add(seq)
                    .is_some_and(|end| end <= cache.cap),
            "invalid QSA history append"
        );
        // The prefill moves a frozen prefix back into its history.
        if cache.packed_kv() {
            super::super::qwen4_m5_sdpa::drop_unpacked_prefixes();
        }
        let k = self
            .k
            .forward_on(input, target)?
            .reshape_on([1, seq, kv, hd], target)?;
        let k = super::super::math::norm_rope_on(&k, &self.k_norm, &self.rope, positions, target)?
            .context("QSA history keys")?;
        let v = self
            .v
            .forward_on(input, target)?
            .reshape_on([1, seq, kv, hd], target)?;
        let v = transpose_axes_on(&v, [0, 2, 1, 3], target)?;
        let (k, v) = if cache.packed_kv() {
            (kv_pack::pack_on(&k, target)?, kv_pack::pack_on(&v, target)?)
        } else {
            (k, v)
        };
        let raw = self
            .index
            .forward_on(input, target)?
            .reshape_on([1, seq, heads + 1, width], target)?
            .slice(&[0, 0, heads, 0][..], &[1, seq, heads + 1, width][..])?
            .reshape_on([1, seq, width], target)?;
        let mut state = cache.clone();
        state.window = None;
        state.thaw_resident_on(target)?;
        // The chunk's last row froze this layer's index at the first chunk.
        if state.allows_resident_prefix() {
            state.extend_frozen_raw_on(RATIO, target)?;
        }
        state.append_positions_on(positions, false, RATIO, target)?;
        let frozen = state.raw_start();
        let cap = state.cap;
        history::append_on(&mut state.raw_index_keys, &raw, 1, cap - frozen, target)?;
        history::append_reserving_on(&mut state.keys, &k, 2, cap, target)?;
        history::append_reserving_on(&mut state.values, &v, 2, cap, target)?;
        state.offset += seq;
        if state.offset / RATIO > cfg.indexer_budget / RATIO {
            let blocks = state.offset / RATIO;
            self.extend_blocks_on(&mut state, blocks, seq, target)?;
        }
        *cache = state;
        Ok(())
    }

    /// The gated output of a window's projections, before the output
    /// projection; `None` outside the one-pass window profile. Under an
    /// armed tree the rows stay pending in `cache`, otherwise the window is a
    /// chain and all of it is committed.
    pub(super) fn attend_window_on(
        &self,
        projected: [&Array; 4],
        cache: &mut QsaState,
        positions: &Array,
        target: StreamOrDevice,
    ) -> Result<Option<Array>> {
        let rows = projected[0].shape().as_slice()[1] as usize;
        if rows > window_tree::MAX_ROWS {
            return Ok(None);
        }
        let mut lanes = [WindowLane {
            state: cache,
            tree: window_tree::current(rows)?,
            positions,
        }];
        let gated = self.attend_windows_on(projected, &mut lanes, positions, target)?;
        if gated.is_some() && window_tree::armed().is_none() {
            let all: Vec<i32> = (0..rows as i32).collect();
            cache.commit_window_on(&all, RATIO, target)?;
        }
        Ok(gated)
    }

    /// [`Self::attend_window_on`] for the windows of one or more requests,
    /// whose rows the projections and `positions` hold in turn. Each row's
    /// output is that of its own request's window. The rows stay pending.
    pub(super) fn attend_windows_on(
        &self,
        [query, key, value, index]: [&Array; 4],
        lanes: &mut [WindowLane<'_>],
        positions: &Array,
        target: StreamOrDevice,
    ) -> Result<Option<Array>> {
        let cfg = &self.cfg;
        let seq = query.shape().as_slice()[1];
        let (heads, kv, hd) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let picks = cfg.indexer_budget / RATIO;
        if !crate::nn::product_stable_qmm::window_armed()
            || !self.m5.window()
            || lanes.iter().any(|lane| {
                lane.state.offset == 0
                    || !lane.state.allows_resident_prefix()
                    || lane.state.packed_kv() != lanes[0].state.packed_kv()
            })
            || (heads, kv, hd) != (16, 2, 256)
            || (cfg.indexer_n_heads, cfg.indexer_head_dim, picks) != (4, 128, 512)
            || cfg.indexer_compress_ratio != RATIO
            || query.dtype() != Dtype::Bfloat16
        {
            return Ok(None);
        }
        let q_gate = query.reshape_on([1, seq, heads, 2 * hd], target)?;
        let q = q_gate.slice(&[0, 0, 0, 0][..], &[1, seq, heads, hd][..])?;
        let gate = q_gate.slice(&[0, 0, 0, hd][..], &[1, seq, heads, 2 * hd][..])?;
        let Some([q, k, index_query]) = super::super::math::qsa_rotary_on(
            [&q, &key.reshape_on([1, seq, kv, hd], target)?, index],
            [&self.q_norm, &self.k_norm, &self.index_q_norm],
            [&self.rope, &self.index_rope],
            positions,
            target,
        )?
        else {
            return Ok(None);
        };
        let v = transpose_axes_on(
            &value.reshape_on([1, seq, kv, hd], target)?,
            [0, 2, 1, 3],
            target,
        )?;
        let (k, v, read) = if lanes[0].state.packed_kv() {
            // The history a window reads from: frozen rows, or all there
            // is. Only the route that reads values unpacked needs the
            // window's own read back.
            let unpacks = lanes.iter().any(|lane| {
                let state = &lane.state;
                let history = state
                    .resident_prefix
                    .as_ref()
                    .map_or(state.offset, |(keys, _)| keys.shape_at(2));
                !super::super::qwen4_m5_sdpa::reads_packed_in_place(history)
            });
            let pair = kv_pack::pack_pair_on(&k, &v, unpacks, target)?;
            (pair.packed.0, pair.packed.1, pair.read)
        } else {
            (k, v, None)
        };
        let raw = index
            .reshape_on([1, seq, cfg.indexer_n_heads + 1, 128], target)?
            .slice(
                &[0, 0, cfg.indexer_n_heads, 0][..],
                &[1, seq, cfg.indexer_n_heads + 1, 128][..],
            )?
            .reshape_on([1, seq, 128], target)?;
        // The rows of one request along `axis`.
        let own = |a: &Array, axis: usize, (first, end): (i32, i32)| -> Result<Array> {
            if (first, end) == (0, seq) {
                return Ok(a.clone());
            }
            let (mut start, mut stop) = (vec![0; a.ndim()], a.shape().as_slice().to_vec());
            (start[axis], stop[axis]) = (first, end);
            Ok(a.slice_on(start.as_slice(), stop.as_slice(), target)?)
        };
        let mut spans = Vec::with_capacity(lanes.len());
        let mut states = Vec::with_capacity(lanes.len());
        let mut pages = Vec::with_capacity(lanes.len());
        let mut histories = Vec::with_capacity(lanes.len());
        let mut end = 0;
        for lane in lanes.iter() {
            let tree = &*lane.tree;
            let count = tree.rows() as i32;
            let span = (end, end + count);
            end += count;
            ensure!(end <= seq, "QSA window rows");
            let mut rows = WindowRows {
                keys: own(&k, 2, span)?,
                values: own(&v, 2, span)?,
                raw: own(&raw, 1, span)?,
                positions: lane.positions.clone(),
                blocks: None,
                completes: Vec::new(),
            };
            let mut state = lane.state.clone();
            state.window = None;
            if state.block_keys.is_some() {
                state.freeze_positions_on(RATIO, target)?;
            }
            state.freeze_raw_on(RATIO, target)?;
            let base = state.offset;
            if state.resident_prefix.is_none() && base >= 2048 {
                state.freeze_resident_on(false, target)?;
            }
            let ends: Vec<i32> = tree.depths().iter().map(|d| base + d + 1).collect();
            let last = ends.iter().copied().max().unwrap_or(base);
            pages.push(if last / RATIO <= picks {
                Pages::All(super::super::qwen4_m5_sdpa::WINDOW_PARTIALS / RATIO)
            } else {
                // One position, or each row's own where they do not follow in
                // order.
                let starts = if tree.is_chain() {
                    vec![base]
                } else {
                    ends.iter().map(|end| end - 1).collect()
                };
                let starts = Array::try_from((starts.as_slice(), [starts.len() as i32]))?;
                self.extend_blocks_on(&mut state, base / RATIO, count, target)?;
                Pages::Of(self.window_flags_on(
                    &own(&index_query, 2, span)?,
                    &state,
                    tree,
                    &starts,
                    &ends,
                    &mut rows,
                    target,
                )?)
            });
            let view = |history: &Option<History>| -> Result<Option<Array>> {
                history
                    .as_ref()
                    .filter(|h| !h.is_empty())
                    .map(|h| h.view_on(target))
                    .transpose()
            };
            let tail = view(&state.keys)?.zip(view(&state.values)?);
            histories.push(match &state.resident_prefix {
                Some(prefix) => (prefix.clone(), tail),
                None => (tail.context("missing QSA history")?, None),
            });
            spans.push(span);
            states.push((state, rows));
        }
        ensure!(end == seq, "QSA window rows");
        let shared: Vec<_> = lanes
            .iter()
            .zip(&histories)
            .map(
                |(lane, (prefix, tail))| super::super::qwen4_m5_sdpa::SharedLane {
                    prefix: prefix.clone(),
                    tail: tail.clone(),
                    base: lane.state.offset,
                    tree: &lane.tree,
                },
            )
            .collect();
        let gated = match &read {
            Some((read_k, read_v)) if super::super::qwen4_m5_sdpa::shares_windows(&shared) => {
                super::super::qwen4_m5_sdpa::shared_windows_on(
                    &q,
                    &gate,
                    (read_k, read_v),
                    &window_pages(&pages, &spans, target)?,
                    &shared,
                    target,
                )?
            }
            _ => {
                let mut gated = Vec::with_capacity(lanes.len());
                for ((((lane, span), (prefix, tail)), (_, rows)), pages) in lanes
                    .iter()
                    .zip(&spans)
                    .zip(&histories)
                    .zip(&states)
                    .zip(&pages)
                {
                    let read = match &read {
                        Some((k, v)) => Some((own(k, 2, *span)?, own(v, 2, *span)?)),
                        None => None,
                    };
                    gated.push(super::super::qwen4_m5_sdpa::window_on(
                        &own(&q, 2, *span)?,
                        &own(&gate, 1, *span)?,
                        prefix,
                        tail.as_ref(),
                        (&rows.keys, &rows.values),
                        read.as_ref().map(|(k, v)| (k, v)),
                        &window_pages(std::slice::from_ref(pages), &[*span], target)?,
                        &lane.tree,
                        lane.state.offset,
                        target,
                    )?);
                }
                match gated.as_slice() {
                    [gated] => gated.clone(),
                    all => concatenate_on(&all.iter().collect::<Vec<_>>(), 1, target)?,
                }
            }
        };
        for (lane, (mut state, rows)) in lanes.iter_mut().zip(states) {
            state.window = Some(rows);
            *lane.state = state;
        }
        Ok(Some(gated))
    }

    /// Bitmaps of the pages each row of a window attends. A block that a row
    /// completes is pooled from that row's own path, and the rows after it on
    /// the path score that one.
    #[allow(clippy::too_many_arguments)]
    fn window_flags_on(
        &self,
        query: &Array,
        state: &QsaState,
        tree: &window_tree::WindowTree,
        starts: &Array,
        ends: &[i32],
        rows: &mut WindowRows,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let base = state.offset;
        let blocks = base / RATIO;
        let mut completes: Vec<i32> = (0..tree.rows() as i32)
            .filter(|&r| ends[r as usize] % RATIO == 0)
            .collect();
        completes.sort_by_key(|&r| (ends[r as usize], r));
        let mut tail = state.block_tail.clone();
        if !completes.is_empty() {
            // The open block's committed rows, then the window's.
            let pending = base - blocks * RATIO;
            let with_pending = |history: Option<Array>, window: &Array, axis| -> Result<Array> {
                Ok(match history {
                    Some(history) => concatenate_on(&[&history, window], axis, target)?,
                    None => window.clone(),
                })
            };
            let frozen = state.raw_start();
            let raw = (pending > 0)
                .then(|| {
                    state
                        .raw_index_keys
                        .as_ref()
                        .context("missing QSA raw index")?
                        .buffer()
                        .slice_on(
                            [0, blocks * RATIO - frozen, 0],
                            [1, base - frozen, 128],
                            target,
                        )
                        .map_err(anyhow::Error::from)
                })
                .transpose()?;
            let raw = with_pending(raw, &rows.raw, 1)?;
            let frozen = state
                .position_prefix
                .as_ref()
                .map_or(0, |p| p.shape().as_slice()[2]);
            let positions = (pending > 0)
                .then(|| {
                    state
                        .positions
                        .as_ref()
                        .context("missing QSA positions")?
                        .slice_on(
                            [0, 0, blocks * RATIO - frozen],
                            [3, 1, base - frozen],
                            target,
                        )
                        .map_err(anyhow::Error::from)
                })
                .transpose()?;
            let positions = with_pending(positions, &rows.positions, 2)?;
            let mut index = Vec::with_capacity(completes.len() * RATIO as usize);
            for &row in &completes {
                let (path, end) = (tree.path(row as usize), ends[row as usize]);
                index.extend((end - RATIO..end).map(|p| {
                    if p < base {
                        p - blocks * RATIO
                    } else {
                        pending + path[(p - base) as usize]
                    }
                }));
            }
            let count = completes.len() as i32;
            let firsts: Vec<i32> = index.iter().copied().step_by(RATIO as usize).collect();
            let index = Array::try_from((index.as_slice(), [count * RATIO]))?;
            let firsts = Array::try_from((firsts.as_slice(), [count]))?;
            let pooled = super::super::math::pool_norm_rope_on(
                &mlx::ops::indexing::take_on(&raw, &index, 1, target)?
                    .reshape_on([1, count * RATIO, 1, 128], target)?,
                &self.index_k_norm,
                &self.index_rope,
                &mlx::ops::indexing::take_on(&positions, &firsts, 2, target)?,
                RATIO,
                target,
            )?
            .context("Qwen4 window block pooling")?;
            tail = Some(append(&tail, &pooled, 2, target)?);
            rows.blocks = Some(pooled);
        }
        let keys = state
            .block_keys
            .as_ref()
            .context("missing pooled QSA keys")?;
        // The two round differently. The frozen blocks, whose number stays
        // while a request decodes, pick one for all of its windows.
        let (scores, peaks) = if keys.shape_at(2) > 4096 {
            let (scores, peaks) =
                super::super::index_scores::window_scores_on(query, keys, tail.as_ref(), target)?;
            (scores, Some(peaks))
        } else {
            let scores = super::super::index_scores::compute(query, keys, tail.as_ref(), target)?
                .context("Qwen4 window block scores")?;
            (scores, None)
        };
        // Which pooled block each row reads for every block past the
        // committed ones.
        let extra = ends.iter().max().map_or(0, |end| end / RATIO) - blocks;
        let mut map = Vec::with_capacity(tree.rows() * extra as usize);
        for (row, end) in ends.iter().enumerate() {
            let path = tree.path(row);
            for block in blocks..blocks + extra {
                map.push(if (block + 1) * RATIO <= *end {
                    let owner = path[((block + 1) * RATIO - 1 - base) as usize];
                    completes.iter().position(|&r| r == owner).unwrap_or(0) as i32
                } else {
                    -1
                });
            }
        }
        rows.completes = completes;
        let direct = extra == rows.completes.len() as i32
            && map
                .iter()
                .enumerate()
                .all(|(i, &m)| m < 0 || m == i as i32 % extra);
        let seq = tree.rows() as i32;
        if blocks + extra > super::super::index_scores::RADIX_BLOCK_LIMIT {
            if map.is_empty() {
                map.resize(tree.rows(), 0);
            }
            let map = Array::try_from((map.as_slice(), [seq, extra.max(1)]))?;
            let peaks = peaks.as_ref().map(|peaks| (peaks, keys.shape_at(2)));
            return super::super::index_scores::window_pages_on(
                &scores, peaks, ends, &map, blocks, target,
            );
        }
        let scores = if direct {
            scores
        } else {
            let map = Array::try_from((map.as_slice(), [seq, extra]))?;
            super::super::index_scores::remap_on(&scores, &map, blocks, target)?
        };
        let (selected, flags) = super::super::index_scores::select_blocks_on(
            &scores,
            None,
            base,
            seq,
            RATIO,
            self.cfg.indexer_budget / RATIO,
            starts,
            target,
        )?;
        match flags {
            Some(flags) => Ok(flags),
            // The window starts below the selection kernel's own flags.
            None => super::super::qwen4_m5_sdpa::page_flags_on(
                &selected,
                starts,
                seq,
                super::super::qwen4_m5_sdpa::WINDOW_PARTIALS,
                RATIO,
                ends.iter().copied().max().unwrap_or(base),
                target,
            ),
        }
    }
}

/// The page bitmaps `[rows, words, 32]` of requests that hold the rows
/// `spans` in turn.
fn window_pages(pages: &[Pages], spans: &[(i32, i32)], target: StreamOrDevice) -> Result<Array> {
    let words = pages
        .iter()
        .map(|p| match p {
            Pages::All(_) => 1,
            Pages::Of(flags) => flags.shape_at(1),
        })
        .max()
        .context("empty QSA window")?;
    let all = |rows: i32, width: i32| -> Result<Array> {
        Ok(Array::try_from((
            vec![u32::MAX; (rows * words * width) as usize].as_slice(),
            [rows, words, width],
        ))?)
    };
    if let [Pages::All(width), rest @ ..] = pages {
        if rest.iter().all(|p| matches!(p, Pages::All(_))) {
            let rows = spans.iter().map(|(first, end)| end - first).sum();
            return all(rows, *width);
        }
    }
    let mut parts = Vec::with_capacity(pages.len());
    for (p, (first, end)) in pages.iter().zip(spans) {
        parts.push(match p {
            Pages::All(width) => all(end - first, *width)?,
            Pages::Of(flags) if flags.shape_at(1) == words => flags.clone(),
            Pages::Of(flags) => {
                let missing = [end - first, words - flags.shape_at(1), flags.shape_at(2)];
                concatenate_on(
                    &[flags, &Array::zeros_on(missing, flags.dtype(), target)?],
                    1,
                    target,
                )?
            }
        });
    }
    match parts.as_slice() {
        [one] => Ok(one.clone()),
        all => Ok(concatenate_on(&all.iter().collect::<Vec<_>>(), 0, target)?),
    }
}
