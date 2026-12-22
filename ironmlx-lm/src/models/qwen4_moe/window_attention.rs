//! Attention of one verification window whose rows form a tree. The rows'
//! keys and values stay apart from the committed history until a path of
//! them is kept, so rows at the same position do not collide and every row
//! reads exactly its own path.
use super::super::window_tree;
use super::*;
use crate::models::flash_core::kv_pack;
use crate::models::flash_core::qsa_state::WindowRows;

const RATIO: i32 = 4;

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
        if state.resident_prefix.is_some() {
            let (keys, values) = state.resident_kv_on(target)?;
            state.keys = Some(History::exact(keys, 2)?);
            state.values = Some(History::exact(values, 2)?);
            state.resident_prefix = None;
        }
        // The chunk's last row froze this layer's index at the first chunk.
        if state.allows_resident_prefix() {
            state.extend_frozen_raw_on(RATIO, target)?;
        }
        state.append_positions_on(positions, false, RATIO, target)?;
        let frozen = state
            .raw_prefix
            .as_ref()
            .map_or(0, |a| a.shape().as_slice()[1]);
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
        [query, key, value, index]: [&Array; 4],
        cache: &mut QsaState,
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
            || seq > window_tree::MAX_ROWS as i32
            || cache.offset == 0
            || !cache.allows_resident_prefix()
            || (heads, kv, hd) != (16, 2, 256)
            || (cfg.indexer_n_heads, cfg.indexer_head_dim, picks) != (4, 128, 512)
            || cfg.indexer_compress_ratio != RATIO
            || query.dtype() != Dtype::Bfloat16
        {
            return Ok(None);
        }
        let tree = window_tree::current(seq as usize)?;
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
        let (k, v, read) = if cache.packed_kv() {
            // The history this window reads from: frozen rows, or all there
            // is. Only the route that reads values unpacked needs the
            // window's own read back.
            let history = cache
                .resident_prefix
                .as_ref()
                .map_or(cache.offset, |(keys, _)| keys.shape_at(2));
            let unpacks = !super::super::qwen4_m5_sdpa::reads_packed_in_place(history);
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

        let mut state = cache.clone();
        state.window = None;
        if state.block_keys.is_some() {
            state.freeze_positions_on(RATIO, target)?;
        }
        state.freeze_raw_on(RATIO, target)?;
        let base = state.offset;
        if state.resident_prefix.is_none() && base >= 2048 {
            state.resident_prefix = Some(state.resident_kv_on(target)?);
            state.keys = None;
            state.values = None;
        }
        let ends: Vec<i32> = tree.depths().iter().map(|d| base + d + 1).collect();
        let last = ends.iter().copied().max().unwrap_or(base);
        // One position, or each row's own where they do not follow in order.
        let starts = if tree.is_chain() {
            vec![base]
        } else {
            ends.iter().map(|end| end - 1).collect()
        };
        let starts = Array::try_from((starts.as_slice(), [starts.len() as i32]))?;
        let mut rows = WindowRows {
            keys: k,
            values: v,
            raw,
            positions: positions.clone(),
            blocks: None,
            completes: Vec::new(),
        };
        let flags = if last / RATIO <= picks {
            // Every page up to the row's own position, all in one word.
            let pages = super::super::qwen4_m5_sdpa::WINDOW_PARTIALS / RATIO;
            Array::try_from((
                vec![u32::MAX; (seq * pages) as usize].as_slice(),
                [seq, 1, pages],
            ))?
        } else {
            self.extend_blocks_on(&mut state, base / RATIO, seq, target)?;
            self.window_flags_on(
                &index_query,
                &state,
                &tree,
                &starts,
                &ends,
                &mut rows,
                target,
            )?
        };
        let view = |history: &Option<History>| -> Result<Option<Array>> {
            history
                .as_ref()
                .filter(|h| !h.is_empty())
                .map(|h| h.view_on(target))
                .transpose()
        };
        let tail = view(&state.keys)?.zip(view(&state.values)?);
        let (prefix, tail) = match &state.resident_prefix {
            Some(prefix) => (prefix.clone(), tail),
            None => (tail.context("missing QSA history")?, None),
        };
        let gated = super::super::qwen4_m5_sdpa::window_on(
            &q,
            &gate,
            &prefix,
            tail.as_ref(),
            (&rows.keys, &rows.values),
            read.as_ref().map(|(k, v)| (k, v)),
            &flags,
            &tree,
            base,
            target,
        )?;
        state.window = Some(rows);
        if window_tree::armed().is_none() {
            let all: Vec<i32> = (0..seq).collect();
            state.commit_window_on(&all, RATIO, target)?;
        }
        *cache = state;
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
            let frozen = state
                .raw_prefix
                .as_ref()
                .map_or(0, |a| a.shape().as_slice()[1]);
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
