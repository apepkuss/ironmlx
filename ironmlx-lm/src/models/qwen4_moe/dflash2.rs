//! Qwen4 uniform affine-4 target with next-layer HC captures.
use super::{text_model::Qwen4TextModel, window_tree};
use crate::{
    core::{
        cache::layer::{LayerCache, LayerCacheSnapshot},
        Model,
    },
    models::dflash2::*,
};
use anyhow::{Context, Result};
use mlx::{Array, StreamOrDevice};

/// Requests that may decode together in shared verification windows.
pub(super) const SHARED_WINDOW_REQUESTS: usize = 4;
/// A prompt's length picks among MLX's product and sort kernels: one per row
/// count up to eight, as a turn after a cached prefix has, and each built
/// once more for a row count that divides its blocks, as a long prompt's
/// whole chunks do.
pub(super) const PREWARM_PROMPT_LENGTHS: [i32; 16] =
    [2, 3, 4, 5, 6, 7, 8, 9, 12, 24, 64, 84, 200, 700, 704, 1024];

impl Qwen4TextModel {
    /// The kernels a prompt or a window takes over a history of each size
    /// class, on empty inputs: the results wait to be evaluated.
    pub(super) fn prewarm_history_on(&self, t: StreamOrDevice) -> Result<Vec<Array>> {
        // Page selection specializes on the context's size class, and the
        // acceptance on the window: build the rest here, not in a request.
        let mut rest = Vec::new();
        for blocks in [1024, 2048, 4096, 8192, 8200] {
            // MLX builds a kernel once more for an input of eight elements
            // or more, as an eight-row window's starts are.
            for rows in [2, 8, 16] {
                let scores = Array::zeros([1, rows, blocks], mlx::Dtype::Float32)?;
                let _window = (rows <= 8).then(|| self.qwen4_m5.window_scope());
                let starts = if rows == 8 { rows } else { 1 };
                let (pages, flags) = crate::models::flash_core::index_scores::select_blocks_on(
                    &scores,
                    None,
                    blocks * 4 - rows,
                    rows,
                    4,
                    512,
                    &Array::try_from((
                        vec![blocks * 4 - rows; starts as usize].as_slice(),
                        [starts],
                    ))?,
                    t,
                )?;
                rest.push(pages);
                rest.extend(flags);
                // Past the radix selection a prompt chunk passes the peaks of
                // its scores.
                if blocks > 8192 {
                    let peaks = Array::zeros([rows, (blocks + 31) / 32], mlx::Dtype::Uint32)?;
                    let (pages, flags) = crate::models::flash_core::index_scores::select_blocks_on(
                        &scores,
                        Some(&peaks),
                        blocks * 4 - rows,
                        rows,
                        4,
                        512,
                        &Array::try_from((
                            vec![blocks * 4 - rows; starts as usize].as_slice(),
                            [starts],
                        ))?,
                        t,
                    )?;
                    rest.push(pages);
                    rest.extend(flags);
                }
            }
        }
        let first = Array::try_from((&[4096i32][..], [1]))?;
        let pages = Array::zeros([1, 2, 512], mlx::Dtype::Int32)?;
        rest.push(super::qwen4_m5_sdpa::page_flags_on(
            &pages, &first, 2, 128, 4, 4098, t,
        )?);
        // The windows above attend a short history; a long one has its own
        // kernels.
        let zeros = |shape: &[i32]| Array::zeros(shape, mlx::Dtype::Bfloat16);
        // Keys and values as the caches of this process hold them.
        let rows = |count: i32| {
            if self.packs_kv() {
                let width = crate::models::flash_core::kv_pack::PACKED_ROW;
                Array::zeros([1, 2, count, width], mlx::Dtype::Uint8)
            } else {
                zeros(&[1, 2, count, 256])
            }
        };
        let long = (rows(8200)?, rows(8200)?);
        let own = rows(2)?;
        rest.push(super::qwen4_m5_sdpa::window_on(
            &zeros(&[1, 16, 2, 256])?,
            &zeros(&[1, 2, 16, 256])?,
            &long,
            None,
            (&own, &own),
            None,
            &Array::zeros([2, 3, 32], mlx::Dtype::Uint32)?,
            &window_tree::WindowTree::new(&[-1, 0])?,
            8200,
            t,
        )?);
        // A prompt chunk over a history past the radix selection sorts its
        // pages.
        let chunk = Array::zeros([1, 16, 512], mlx::Dtype::Uint32)?;
        rest.push(mlx::ops::sort::sort_on(
            &chunk.astype_on(mlx::Dtype::Int32, t)?,
            -1,
            t,
        )?);
        // Part of a packed history copied out of its reserve.
        if self.packs_kv() {
            // A window over a long history packs its rows without reading
            // them back.
            let fresh = zeros(&[1, 2, 2, 256])?;
            let pair = crate::models::flash_core::kv_pack::pack_pair_on(&fresh, &fresh, false, t)?;
            rest.extend([pair.packed.0, pair.packed.1]);
            let reserve = rows(4)?;
            let width = crate::models::flash_core::kv_pack::PACKED_ROW;
            rest.push(mlx::ops::shape::contiguous_on(
                &reserve.slice(&[0, 0, 0, 0][..], &[1, 2, 2, width][..])?,
                false,
                t,
            )?);
        }
        // A write into a buffer something else still holds copies it whole.
        let held = zeros(&[8])?;
        rest.push(mlx::ops::indexing::slice_update_on(
            &held,
            &zeros(&[1])?,
            &[0][..],
            &[1][..],
            &[1][..],
            t,
        )?);
        // Each with the peaks of its scores and, for a layer whose frozen
        // blocks are few, without: two, four and eight rows differ in which
        // inputs have eight elements or more.
        let peaks = Array::zeros([8, 258], mlx::Dtype::Uint32)?;
        for with in [true, false] {
            for (rows, extra) in [(2, 1), (4, 2), (8, 1)] {
                let ends: Vec<i32> = (0..rows).map(|row| 32_801 - rows + row).collect();
                rest.push(crate::models::flash_core::index_scores::window_pages_on(
                    &Array::zeros([1, rows, 8200], mlx::Dtype::Float32)?,
                    with.then_some((&peaks, 8200)),
                    &ends,
                    &Array::zeros([rows, extra], mlx::Dtype::Int32)?,
                    8200,
                    t,
                )?);
            }
        }
        let (scores, peaks) = crate::models::flash_core::index_scores::window_scores_on(
            &Array::zeros([1, 4, 2, 128], mlx::Dtype::Bfloat16)?,
            &Array::zeros([1, 1, 64, 128], mlx::Dtype::Bfloat16)?,
            None,
            t,
        )?;
        rest.extend([scores, peaks]);
        let scores = Array::zeros([1, 2, 8], mlx::Dtype::Float32)?;
        let map = Array::try_from((&[0, 1][..], [2, 1]))?;
        rest.push(crate::models::flash_core::index_scores::remap_on(
            &scores, &map, 6, t,
        )?);
        rest.push(crate::models::flash_core::index_scores::remap_on(
            &Array::zeros([1, 8, 8], mlx::Dtype::Float32)?,
            &Array::zeros([8, 1], mlx::Dtype::Int32)?,
            6,
            t,
        )?);
        rest.extend(self.prewarm_block_pooling_on(t)?);
        Ok(rest)
    }

    /// Shared windows of every row count, each followed by a window that
    /// replays the kept rows. Requests attend on their own, with the kernels
    /// of their own windows, so one context is enough.
    fn prewarm_shared_windows(&self, captures: &[usize], target: StreamOrDevice) -> Result<()> {
        let started = std::time::Instant::now();
        let ids = |n: usize| Array::try_from((vec![1000u32; n].as_slice(), [1, n as i32]));
        let rows = self.dflash2_shared_window_rows();
        let context = 16usize;
        let mut caches = Vec::new();
        for _ in 0..rows.div_ceil(window_tree::MAX_ROWS).max(2) {
            let mut cache = self.make_cache(1, 4096, mlx::Dtype::Bfloat16)?;
            self.dflash2_forward_target_on(
                &ids(context)?,
                &self.dflash2_prefill_positions(0, context as i32)?,
                Some(&mut cache),
                captures,
                DFlash2TargetForwardMode::Prefill,
                target,
            )?;
            caches.push(cache);
        }
        let parents = [-1, 0, 0, 1, 2, 3, 4, 5];
        for total in 4..=rows {
            let count = total.div_ceil(window_tree::MAX_ROWS).max(2);
            let caches = &mut caches[..count];
            let widths = (0..count).map(|lane| (total + lane) / count);
            let mut first = Vec::new();
            // The second window of a request replays what its first kept.
            for (round, start) in [context, context + 2].into_iter().enumerate() {
                let mut lanes = Vec::new();
                let mut bases = Vec::new();
                for (cache, width) in caches.iter_mut().zip(widths.clone()) {
                    bases.push(
                        cache
                            .iter()
                            .map(LayerCache::dflash2_transaction_snapshot)
                            .collect::<Result<Vec<_>>>()?,
                    );
                    for layer in cache.iter_mut() {
                        layer.begin_speculative_prefix_capture()?;
                    }
                    lanes.push(DFlash2WindowLane {
                        started: None,
                        ids: ids(width)?,
                        parents: &parents[..width],
                        start: start as i32,
                        cache,
                    });
                }
                let out = self.dflash2_forward_shared_window_on(&mut lanes, captures, target)?;
                drop(lanes);
                let logits = self.dflash2_project_hidden_on(&out.hidden, target)?;
                mlx::transforms::eval(&[&logits, &out.context_hidden])?;
                let kept: &[i32] = if round == 0 { &[0, 1] } else { &[0] };
                for (cache, base) in caches.iter_mut().zip(&bases) {
                    self.dflash2_commit_tree_on(cache, base, kept, target)?;
                }
                if round == 0 {
                    first = bases;
                }
            }
            for (cache, base) in caches.iter_mut().zip(&first) {
                for (layer, base) in cache.iter_mut().zip(base) {
                    layer.restore(base)?;
                }
            }
        }
        // Windows across a run of 64 positions take attention kernels of
        // their own, one set for each number of requests.
        let across = 63usize;
        for cache in &mut caches {
            *cache = self.make_cache(1, 4096, mlx::Dtype::Bfloat16)?;
            self.dflash2_forward_target_on(
                &ids(across)?,
                &self.dflash2_prefill_positions(0, across as i32)?,
                Some(cache),
                captures,
                DFlash2TargetForwardMode::Prefill,
                target,
            )?;
        }
        for count in 2..=caches.len() {
            let caches = &mut caches[..count];
            let mut lanes = Vec::new();
            let mut bases = Vec::new();
            for cache in caches.iter_mut() {
                bases.push(
                    cache
                        .iter()
                        .map(LayerCache::dflash2_transaction_snapshot)
                        .collect::<Result<Vec<_>>>()?,
                );
                for layer in cache.iter_mut() {
                    layer.begin_speculative_prefix_capture()?;
                }
                lanes.push(DFlash2WindowLane {
                    started: None,
                    ids: ids(2)?,
                    parents: &parents[..2],
                    start: across as i32,
                    cache,
                });
            }
            let out = self.dflash2_forward_shared_window_on(&mut lanes, captures, target)?;
            drop(lanes);
            mlx::transforms::eval(&[&out.hidden, &out.context_hidden])?;
            for (cache, base) in caches.iter_mut().zip(&bases) {
                for (layer, base) in cache.iter_mut().zip(base) {
                    layer.restore(base)?;
                }
            }
        }
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Qwen4 shared verification windows prewarmed"
        );
        Ok(())
    }
}

impl DFlash2Target for Qwen4TextModel {
    fn dflash2_m1_paged(&self) -> Option<&dyn M1PagedVerify> {
        Some(self)
    }

    fn dflash2_verify_positions(&self, start: i32, len: i32) -> Result<Array> {
        if !self.layer_major_verify || !self.qwen4_m5.is_enabled() || self.dflash_instance.is_none()
        {
            return crate::core::model_input::build_position_ids(start, len);
        }
        // runtime_inputs_on checks the positions on the host. A lazy arange
        // followed by that read would wait for the draft on the same stream.
        anyhow::ensure!((1..=8).contains(&len), "invalid Qwen4 verify width");
        anyhow::ensure!(
            start.checked_add(len - 1).is_some(),
            "Qwen4 position overflow"
        );
        let mut ids = [0i32; 3 * 8];
        let ids = &mut ids[..3 * len as usize];
        for stream in ids.chunks_exact_mut(len as usize) {
            for (i, id) in stream.iter_mut().enumerate() {
                *id = start + i as i32;
            }
        }
        Ok(Array::try_from((&*ids, [3, 1, len]))?)
    }

    /// One verification window of every width on a context that attends
    /// densely and on one that selects pages, so their kernels and traced
    /// graphs exist before the first request.
    fn dflash2_prewarm(&self) -> Result<()> {
        if !self.qwen4_m5.window() || !self.layer_major_verify {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let t = StreamOrDevice::Default;
        let captures = [19, 23, 27, 31, 35];
        let mut cache = Vec::new();
        let tokens = |n: i32| -> Result<Array> {
            Ok(Array::try_from((
                vec![1000u32; n as usize].as_slice(),
                [1, n],
            ))?)
        };
        // 63 puts every window of two rows or more across a run of 64
        // positions, which the short-history kernels specialize on.
        for (context, width) in [16, 63, 2064]
            .into_iter()
            .flat_map(|context| (1..=8).map(move |width| (context, width)))
        {
            if width == 1 {
                cache = self.make_cache(1, 4096, mlx::Dtype::Bfloat16)?;
                self.dflash2_forward_target_on(
                    &tokens(context)?,
                    &self.dflash2_prefill_positions(0, context)?,
                    Some(&mut cache),
                    &captures,
                    DFlash2TargetForwardMode::Prefill,
                    t,
                )?;
            }
            let base = cache
                .iter()
                .map(LayerCache::dflash2_transaction_snapshot)
                .collect::<Result<Vec<_>>>()?;
            for layer in &mut cache {
                layer.begin_speculative_prefix_capture()?;
            }
            // Two branches from the second row on.
            let parents = &[-1, 0, 0, 1, 2, 3, 4, 5][..width as usize];
            let out = if self.dflash2_window_tree_rows() > 0 {
                self.dflash2_forward_window_on(
                    None,
                    &tokens(width)?,
                    parents,
                    context,
                    &mut cache,
                    &captures,
                    t,
                )?
            } else {
                self.dflash2_forward_target_on(
                    &tokens(width)?,
                    &self.dflash2_verify_positions(context, width)?,
                    Some(&mut cache),
                    &captures,
                    DFlash2TargetForwardMode::GreedyVerify,
                    t,
                )?
            };
            let logits = self.dflash2_project_hidden_on(&out.hidden, t)?;
            let uniforms = Array::try_from((vec![0.5f32; width as usize].as_slice(), [width]))?;
            let sampled = chain::sample_window_on(
                &logits.reshape([width, self.config.vocab_size as i32])?,
                &uniforms,
                chain::WindowSampling {
                    temperature: 1.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                },
                t,
            )?
            .context("Qwen4 window sampling layout")?;
            mlx::transforms::eval(&[&logits, &out.context_hidden, &sampled.0])?;
            // The same rows by rejection sampling, as a request with no seed
            // takes them.
            let nodes = self.dflash2_window_tree_rows().saturating_sub(1).max(1) as i32;
            let draws = Array::zeros([nodes, 48], mlx::Dtype::Uint32)?;
            let seeds = Array::zeros([width, 2], mlx::Dtype::Uint32)?;
            let rejected = chain::reject_window_on(
                &logits.reshape([width, self.config.vocab_size as i32])?,
                &seeds,
                chain::WindowSampling {
                    temperature: 1.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                },
                &draws,
                width,
                t,
            )?
            .context("Qwen4 window rejection sampling layout")?;
            mlx::transforms::eval(&[&rejected.0])?;
            // The candidates a constrained request checks against its grammar.
            let candidates = chain::window_candidates_on(
                &logits.reshape([width, self.config.vocab_size as i32])?,
                20,
                t,
            )?
            .context("Qwen4 window candidates layout")?;
            mlx::transforms::eval(&[&candidates.0, &candidates.1])?;
            if let Some(greedy) = crate::nn::fast_argmax::argmax_last_on(&logits, t)? {
                mlx::transforms::eval(&[&greedy])?;
            }
            if self.dflash2_window_tree_rows() > 0 {
                // Keep the second branch, then go back.
                let path = [0, 2, 4, 6];
                let path = &path[..(width as usize).div_ceil(2)];
                self.dflash2_commit_tree_on(&mut cache, &base, path, t)?;
                // The window after a kept path replays its recurrent rows.
                let after = cache
                    .iter()
                    .map(LayerCache::dflash2_transaction_snapshot)
                    .collect::<Result<Vec<_>>>()?;
                for layer in &mut cache {
                    layer.begin_speculative_prefix_capture()?;
                }
                let next = self.dflash2_forward_window_on(
                    None,
                    &tokens(width)?,
                    parents,
                    context + path.len() as i32,
                    &mut cache,
                    &captures,
                    t,
                )?;
                mlx::transforms::eval(&[&next.hidden, &next.context_hidden])?;
                self.dflash2_commit_tree_on(&mut cache, &after, path, t)?;
                let kept: Vec<&Array> = cache
                    .iter()
                    .flat_map(LayerCache::diagnostic_buffers)
                    .collect();
                mlx::transforms::eval(&kept)?;
                for (layer, base) in cache.iter_mut().zip(&base) {
                    layer.restore(base)?;
                }
            } else {
                self.dflash2_restore_target_prefix_on(&mut cache, &base, 0, t)?;
            }
        }
        if self.dflash2_shared_window_rows() > 0 {
            self.prewarm_shared_windows(&captures, t)?;
        }
        for length in PREWARM_PROMPT_LENGTHS {
            let mut cache = self.make_cache(1, 4096, mlx::Dtype::Bfloat16)?;
            let out = self.dflash2_forward_target_on(
                &tokens(length)?,
                &self.dflash2_prefill_positions(0, length)?,
                Some(&mut cache),
                &captures,
                DFlash2TargetForwardMode::Prefill,
                t,
            )?;
            mlx::transforms::eval(&[&out.hidden, &out.context_hidden])?;
        }
        let mut rest = self.prewarm_history_on(t)?;
        for width in 1..=7 {
            let (kept, anchor) = chain::resolve_on(&tokens(width)?, &tokens(width + 1)?, t)?;
            rest.extend([kept, anchor]);
            let parents = Array::try_from((
                &[-1, 0, 0, 1, 2, 3, 4, 5][..width as usize + 1],
                [width + 1],
            ))?;
            let (kept, anchor, path) =
                chain::resolve_tree_on(&tokens(width)?, &parents, &tokens(width + 1)?, t)?;
            let context = Array::zeros(
                [1, width + 1, 5 * self.config.hidden_size],
                mlx::Dtype::Bfloat16,
            )?;
            rest.push(mlx::ops::indexing::take_on(&context, &path, 1, t)?);
            rest.extend([kept, anchor]);
        }
        mlx::transforms::eval(&rest.iter().collect::<Vec<_>>())?;
        tracing::info!(
            elapsed_ms = started.elapsed().as_millis() as u64,
            "Qwen4 verification window prewarmed"
        );
        Ok(())
    }

    fn dflash2_draft_fast_paths(&self) -> bool {
        self.qwen4_m5.window()
    }

    fn dflash2_draft_window_kernels(&self) -> bool {
        self.qwen4_m5.window()
    }

    fn dflash2_prefill_chunk_tokens(&self, configured: usize, prompt_len: usize) -> usize {
        // Twice the rows share each layer's fixed work. The QSA scores of a
        // chunk grow with the context, so a long prompt keeps the size the
        // load planned for its whole capacity.
        match self.prefill_peak {
            Some(peak)
                if self.qwen4_m5.window()
                    && configured == 2048
                    && peak.transient_bytes(2 * configured, prompt_len)
                        + 2 * configured * peak.kv_bytes_per_token
                        <= self.prefill_room_bytes =>
            {
                2 * configured
            }
            _ => configured,
        }
    }

    fn dflash2_prefill_positions(&self, start: i32, len: i32) -> Result<Array> {
        if !self.qwen4_m5.window() {
            return crate::core::model_input::build_position_ids(start, len);
        }
        // The forward checks positions on the host: hand it host values
        // instead of waking the GPU for them before the prefill.
        let end = start
            .checked_add(len)
            .filter(|_| len > 0)
            .context("invalid Qwen4 prefill positions")?;
        let ids: Vec<i32> = (0..3).flat_map(|_| start..end).collect();
        Ok(Array::try_from((ids.as_slice(), [3, 1, len]))?)
    }

    fn dflash2_start_verify_on(
        &self,
        ids: &Array,
        parents: &Array,
        cache: &[LayerCache],
        target: StreamOrDevice,
    ) -> Result<Option<DFlash2VerifyStart>> {
        Ok(self
            .dflash2_start_shared_verify_on(&[(ids, parents, cache)], target)?
            .pop()
            .flatten())
    }

    fn dflash2_start_shared_verify_on(
        &self,
        windows: &[(&Array, &Array, &[LayerCache])],
        target: StreamOrDevice,
    ) -> Result<Vec<Option<DFlash2VerifyStart>>> {
        if self.layer_major_verify && self.qwen4_m5.window() {
            if let Some(started) = self.start_windows_on(windows, target)? {
                return Ok(started
                    .into_iter()
                    .map(|start| Some(DFlash2VerifyStart(start)))
                    .collect());
            }
        }
        Ok(windows.iter().map(|_| None).collect())
    }

    fn dflash2_forward_started_on(
        &self,
        start: DFlash2VerifyStart,
        ids: &Array,
        positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let _start = super::text_model::WindowStart::arm(start.0);
        self.dflash2_forward_target_on(ids, positions, cache, captures, mode, target)
    }

    fn dflash2_rejection_sampling(&self) -> bool {
        true
    }
    fn dflash2_unsplit_cold_prefill(&self) -> bool {
        // The window profile's chunks and steps already differ in their
        // kernels, and a step for the last token alone costs a whole pass.
        self.qwen4_m5.window()
    }
    fn dflash2_tree_chances(&self) -> Option<[i32; 4]> {
        // Fitted on windows of every proposal verified (12 prompts of 4K
        // tokens, greedy and sampled): a proposal the draft gives 0.95 is
        // taken 0.83 of the time after the anchor and 0.68 deeper.
        Some([-680, 770, -1150, 650])
    }

    fn dflash2_request_ended(&self) {
        super::qwen4_m5_sdpa::drop_unpacked_prefixes();
    }

    fn dflash2_window_tree_rows(&self) -> usize {
        if self.layer_major_verify && self.qwen4_m5.window() && self.active_pages.is_none() {
            window_tree::MAX_ROWS
        } else {
            0
        }
    }

    fn dflash2_forward_window_on(
        &self,
        started: Option<DFlash2VerifyStart>,
        ids: &Array,
        parents: &[i32],
        start: i32,
        cache: &mut [LayerCache],
        captures: &[usize],
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        anyhow::ensure!(
            parents.len() <= self.dflash2_window_tree_rows(),
            "Qwen4 window tree of {} rows",
            parents.len()
        );
        let tree = window_tree::WindowTree::new(parents)?;
        let positions: Vec<i32> = (0..3)
            .flat_map(|_| tree.depths().iter().map(|depth| start + depth))
            .collect();
        let positions = Array::try_from((positions.as_slice(), [3, 1, parents.len() as i32]))?;
        let _tree = window_tree::arm(tree);
        let _start = started.map(|start| super::text_model::WindowStart::arm(start.0));
        self.dflash2_forward_target_on(
            ids,
            &positions,
            Some(cache),
            captures,
            DFlash2TargetForwardMode::GreedyVerify,
            target,
        )
    }

    fn dflash2_shared_window_rows(&self) -> usize {
        if self.dflash2_window_tree_rows() > 0 {
            Self::SHARED_WINDOW_ROWS
        } else {
            0
        }
    }

    fn dflash2_forward_shared_window_on(
        &self,
        lanes: &mut [DFlash2WindowLane<'_>],
        captures: &[usize],
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let output = self.forward_shared_window_on(lanes, captures, target)?;
        let context_hidden = mlx::ops::shape::concatenate_on(
            &output.captures.iter().collect::<Vec<_>>(),
            -1,
            target,
        )?;
        Ok(DFlash2TargetOutput {
            hidden: output.hidden,
            context_hidden,
        })
    }

    fn dflash2_commit_tree_on(
        &self,
        cache: &mut [LayerCache],
        snapshots: &[LayerCacheSnapshot],
        rows: &[i32],
        target: StreamOrDevice,
    ) -> Result<()> {
        self.commit_tree_path_on(cache, snapshots, rows, target)
    }

    fn dflash2_path_width_policy(&self) -> bool {
        self.layer_major_verify && self.qwen4_m5.window()
    }

    fn dflash2_sequential_verify_cost(&self) -> bool {
        !self.qwen4_m5.is_enabled()
    }

    fn dflash2_verify_tile_width(&self) -> Option<usize> {
        (self.layer_major_verify && self.qwen4_m5.is_enabled() && self.dflash_instance.is_some())
            .then_some(if self.qwen4_m5.window() { 8 } else { 4 })
    }

    fn dflash2_window_cost_budget_policy(&self) -> bool {
        true
    }

    fn dflash2_validate_draft_config(&self, draft: &DFlash2Config) -> Result<()> {
        anyhow::ensure!(
            self.dflash_instance.is_some() && !self.use_mtp_hidden() && draft.is_qwen4_draft(),
            "DFlash2 requires the uniform Qwen4 4-bit target and matching causal draft"
        );
        draft.validate()?;
        draft.ensure_target_compatible(&self.dflash2_target_spec())
    }
    fn dflash2_supports_images(&self) -> bool {
        self.vision.available()
    }
    fn dflash2_load_vision(&self, on_loaded: &dyn Fn(&crate::core::Loader)) -> Result<bool> {
        self.vision.load_deferred(on_loaded)
    }
    fn dflash2_vision_embeds_on(
        &self,
        pixels: &[Array],
        grids: &[(i32, i32, i32)],
        target: StreamOrDevice,
    ) -> Result<Array> {
        crate::core::vision::DenseVlMethods::compute_vision_embeds(self, pixels, grids, target)
    }
    fn dflash2_forward_target_vl_on(
        &self,
        ids: &Array,
        embeds: &Array,
        image_id: i32,
        positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        let embeddings = self.image_inputs_on(ids, Some(embeds), image_id, target)?;
        self.runtime_inputs_on(
            ids,
            Some(positions),
            Some(&embeddings),
            None,
            None,
            cache,
            captures,
            DFlash2TargetForwardMode::Prefill,
            target,
        )
    }
    fn dflash2_target_spec(&self) -> DFlash2TargetSpec {
        (&self.config).into()
    }
    fn dflash2_target_cache_cost(&self) -> DFlash2TargetCacheCost {
        DFlash2TargetCacheCost {
            bytes_per_token: self.active_cache_cost().0,
            fixed_bytes_per_sequence: self.active_cache_cost().1,
        }
    }
    fn dflash2_verify_capabilities(&self) -> DFlash2VerifyCapabilities {
        DFlash2VerifyCapabilities {
            profile: if self.layer_major_verify {
                "qwen4-affine4-next-mix-layer-v1"
            } else {
                "qwen4-affine4-next-mix-chain-v1"
            }
            .into(),
            row_bit_exact_qmm: true,
            row_bit_exact_attention: true,
            transactional_state_restore: true,
            supported_shapes: (2..=8)
                .map(|verify_width| DFlash2VerifyShape {
                    batch_width: 1,
                    verify_width,
                })
                .collect(),
            lane_kernel_pack: None,
            flat_tree_max_nodes: 0,
            ragged_rows_only: true,
        }
    }
    fn dflash2_supports_durable_prefix(&self) -> bool {
        true
    }

    fn dflash2_execution_fingerprint(&self) -> String {
        format!(
            "qwen4-affine4-dflash2-next-mix-v1;{}{}",
            if self.m1_draft.get().is_some() {
                "m1-paged-v2;"
            } else {
                ""
            },
            self.execution_fingerprint()
        )
    }
    fn dflash2_instance(&self) -> Option<&DFlash2Instance> {
        self.dflash_instance.as_ref()
    }
    fn dflash2_embed_on(&self, ids: &Array, target: StreamOrDevice) -> Result<Array> {
        self.embed_on(ids, target)
    }
    fn dflash2_forward_target_on(
        &self,
        ids: &Array,
        positions: &Array,
        cache: Option<&mut [LayerCache]>,
        captures: &[usize],
        mode: DFlash2TargetForwardMode,
        target: StreamOrDevice,
    ) -> Result<DFlash2TargetOutput> {
        self.runtime_inputs_on(
            ids,
            Some(positions),
            None,
            None,
            None,
            cache,
            captures,
            mode,
            target,
        )
    }
    fn dflash2_restore_target_prefix_on(
        &self,
        cache: &mut [LayerCache],
        base: &[LayerCacheSnapshot],
        accepted: usize,
        target: StreamOrDevice,
    ) -> Result<()> {
        let rows = match cache.first() {
            Some(LayerCache::Flash(layer)) => layer.offsets().len(),
            _ => anyhow::bail!("expected Flash cache"),
        };
        self.dflash2_restore_target_prefix_rows_on(cache, base, &vec![accepted; rows], target)
    }
    fn dflash2_restore_target_prefix_rows_on(
        &self,
        cache: &mut [LayerCache],
        base: &[LayerCacheSnapshot],
        accepted: &[usize],
        target: StreamOrDevice,
    ) -> Result<()> {
        self.restore_prefix_rows_on(cache, base, accepted, target)
    }
    fn dflash2_common_vocab(&self) -> Option<(u32, u32)> {
        // The tokenizer's base vocabulary; the ids from there up to the
        // control tokens spell scripts outside Latin and Chinese text.
        const FIRST: u32 = 151_936;
        const SPECIALS: u32 = 248_044;
        (self.qwen4_m5.window()
            && self.config.vocab_size == 248_320
            && self.head.window_tiles().is_some())
        .then_some((FIRST, SPECIALS))
    }
    fn dflash2_project_common_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        if let (Some((first, _)), Some(tiles)) =
            (self.dflash2_common_vocab(), self.head.window_tiles())
        {
            let first = i32::try_from(first)?;
            if let Some(y) = crate::nn::m5_window::project_first_on(hidden, tiles, first, target)? {
                return Ok(y);
            }
        }
        self.dflash2_project_hidden_on(hidden, target)
    }
    fn dflash2_project_hidden_on(&self, hidden: &Array, target: StreamOrDevice) -> Result<Array> {
        let _window = self.qwen4_m5.window_scope();
        // Only a pass that requests share gives more rows than one window's.
        let _shared = (hidden.shape_at(1) <= 4 * crate::nn::m5_window::ROWS)
            .then(crate::nn::product_stable_qmm::proposals_scope);
        if self.qwen4_m5.is_enabled() && self.dflash_instance.is_some() {
            if let Some(tiles) = self.head.window_tiles() {
                if let Some(y) = crate::nn::m5_window::project_on(hidden, tiles, target)? {
                    return Ok(y);
                }
            }
            if let Some(p) = self.head.quantized_parts() {
                if let Some(y) = super::qwen4_m5::tiled_q4_on(hidden, &p, target)? {
                    return Ok(y);
                }
            }
        }
        let _stable = crate::nn::position_stable_qmm::scope();
        self.project_hidden_on(hidden, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4_moe::load_plan::{Qwen4LoadPlan, Qwen4LoadRequest};
    use mlx::Dtype;
    use DFlash2TargetForwardMode::*;

    fn bits(a: &Array) -> Result<Vec<u32>> {
        Ok(a.astype(Dtype::Float32)?
            .to_vec::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    #[test]
    #[ignore = "requires the qualified M1 Pro, IRONMLX_QWEN4_AFFINE4 and IRONMLX_QWEN4_DRAFT"]
    fn m1_paged_windows_and_retained_prefixes() -> Result<()> {
        use crate::core::residency::{ExpertResidency, KvPrecision, ResidentWeightsMode};
        let root = std::path::PathBuf::from(std::env::var("IRONMLX_QWEN4_AFFINE4")?);
        let draft_dir = std::path::PathBuf::from(std::env::var("IRONMLX_QWEN4_DRAFT")?);
        let taps = [19, 23, 27, 31, 35];
        let t = StreamOrDevice::Default;
        mlx::memory::set_cache_limit(512 << 20);
        for kv in [KvPrecision::Bf16, KvPrecision::Int8] {
            let mut req = Qwen4LoadRequest::new(18 << 30, 1, 32768, 2048, 1536 << 20);
            req.expert_residency = ExpertResidency::Ssd;
            req.physical_ram_bytes = 32 << 30;
            req.kv_precision = Some(kv);
            let plan = Qwen4LoadPlan::inspect(&root, &req)?;
            let model = plan.build_model(&plan.open_loader(&root)?, ResidentWeightsMode::Auto)?;
            let draft = DFlash2DraftModel::from_loader_for_target(
                &crate::core::Loader::open_dflash2(&draft_dir)?,
                &model,
                Some(4),
            )?;
            let before = model.dflash2_execution_fingerprint();
            assert!(!model.bound_to(&draft));
            model.bind(&root, &draft_dir, &draft)?;
            assert!(model.bound_to(&draft));
            assert_ne!(before, model.dflash2_execution_fingerprint());
            let step = |cache: &mut [LayerCache], start: i32, tokens: &[u32], mode| {
                let n = tokens.len() as i32;
                model.dflash2_forward_target_on(
                    &Array::try_from((tokens, [1, n]))?,
                    &model.dflash2_verify_positions(start, n)?,
                    Some(cache),
                    &taps,
                    mode,
                    t,
                )
            };
            let mut cache = model.make_cache(1, 32768, Dtype::Bfloat16)?;
            let mut offset = 0;
            {
                let mut reference = model.make_cache(1, 32768, Dtype::Bfloat16)?;
                for n in [31_i32, 1, 8] {
                    let ids: Vec<u32> = (0..n).map(|i| ((i + offset) * 113 + 20) as u32).collect();
                    let old = step(&mut reference, offset, &ids, Prefill)?;
                    let fast = model.forward_m1(
                        Prefill,
                        &Array::try_from((ids.as_slice(), [1, n]))?,
                        &model.dflash2_prefill_positions(offset, n)?,
                        &mut cache,
                        &taps,
                    )?;
                    anyhow::ensure!(
                        bits(&old.hidden)? == bits(&fast.hidden)?
                            && bits(&old.context_hidden)? == bits(&fast.context_hidden)?,
                        "M1 prefill mismatch {kv:?} at {offset} length {n}"
                    );
                    eprintln!("M1 exact prefill {kv:?} length={n}");
                    offset += n;
                }
                // A paused draft still needs its taps. Once stopped, the
                // same single-position path must work without collecting them.
                for capture in [true, false] {
                    crate::models::qwen4_moe::m1_verify::RECURRENT_STEPS.set(0);
                    crate::models::qwen4_moe::ordinary_hc::AFFINE4_MIXES.set(0);
                    let id = [offset as u32 * 113 + 20];
                    let old = step(&mut reference, offset, &id, OrdinaryDecode)?;
                    let fast = model.forward_m1(
                        OrdinaryDecode,
                        &Array::try_from((&id[..], [1, 1]))?,
                        &model.dflash2_verify_positions(offset, 1)?,
                        &mut cache,
                        if capture { &taps } else { &[] },
                    )?;
                    anyhow::ensure!(
                        bits(&old.hidden)? == bits(&fast.hidden)?
                            && (!capture
                                || bits(&old.context_hidden)? == bits(&fast.context_hidden)?),
                        "M1 single-step mismatch {kv:?} at {offset} capture={capture}"
                    );
                    let steps = crate::models::qwen4_moe::m1_verify::RECURRENT_STEPS.get();
                    anyhow::ensure!(steps > 0, "M1 recurrence was not exercised");
                    // One attention and one MLP mixer in each of the 40 layers.
                    let mixes = crate::models::qwen4_moe::ordinary_hc::AFFINE4_MIXES.get();
                    anyhow::ensure!(mixes == 80, "{mixes} of 80 M1 mixers were fused");
                    eprintln!(
                        "M1 exact step {kv:?} capture={capture} fused_layers={steps} mixes={mixes}"
                    );
                    offset += 1;
                }
            }
            for width in 2..=4 {
                for keep in 0..=width {
                    let ids: Vec<u32> = (0..=width)
                        .map(|i| (offset as u32 * 113 + i as u32 * 37) % 20000)
                        .collect();
                    let base = cache
                        .iter()
                        .map(LayerCache::dflash2_transaction_snapshot)
                        .collect::<Result<Vec<_>>>()?;
                    for layer in &mut cache {
                        layer.begin_speculative_prefix_capture()?;
                    }
                    let old = step(&mut cache, offset, &ids[..width], GreedyVerify)?;
                    let original = bits(&old.hidden)?;
                    let features = bits(&old.context_hidden)?;
                    let logits = bits(&model.dflash2_project_hidden_on(&old.hidden, t)?)?;
                    model.dflash2_restore_target_prefix_on(&mut cache, &base, 0, t)?;
                    for layer in &mut cache {
                        layer.begin_speculative_prefix_capture()?;
                    }
                    let n = width as i32;
                    let merged = model.forward_m1(
                        GreedyVerify,
                        &Array::try_from((&ids[..width], [1, n]))?,
                        &model.dflash2_verify_positions(offset, n)?,
                        &mut cache,
                        &taps,
                    )?;
                    anyhow::ensure!(
                        bits(&merged.hidden)? == original
                            && bits(&merged.context_hidden)? == features
                            && bits(&model.dflash2_project_hidden_on(&merged.hidden, t)?)?
                                == logits,
                        "M1 verify differs at {offset} width {width}"
                    );
                    model.dflash2_restore_target_prefix_on(&mut cache, &base, keep, t)?;
                    let after = model.forward_m1(
                        OrdinaryDecode,
                        &Array::try_from((&ids[keep..=keep], [1, 1]))?,
                        &model.dflash2_verify_positions(offset + keep as i32, 1)?,
                        &mut cache,
                        &[],
                    )?;
                    let actual = bits(&after.hidden)?;
                    model.dflash2_restore_target_prefix_on(&mut cache, &base, 0, t)?;
                    for (i, id) in ids.iter().take(keep + 1).enumerate() {
                        let reference =
                            step(&mut cache, offset + i as i32, &[*id], OrdinaryDecode)?;
                        if i == keep {
                            anyhow::ensure!(
                                bits(&reference.hidden)? == actual,
                                "M1 rollback mismatch at {offset} width {width} keep {keep}"
                            );
                        }
                    }
                    offset += keep as i32 + 1;
                    eprintln!("M1 exact {kv:?} width={width} retained={keep}");
                }
            }
        }
        Ok(())
    }

    fn test_model() -> Result<crate::models::qwen4_moe::text_model::Qwen4TextModel> {
        let path = std::path::PathBuf::from(std::env::var("IRONMLX_QWEN4_AFFINE4")?);
        mlx::memory::set_cache_limit(512 << 20);
        let req = Qwen4LoadRequest::new(92 << 30, 1, 4096, 2048, 1536 << 20).with_environment()?;
        let plan = Qwen4LoadPlan::inspect(&path, &req)?;
        let loader = plan.open_loader(&path)?;
        plan.build_model(&loader, crate::core::residency::ResidentWeightsMode::Auto)
    }

    /// Every row of a window tree has the hidden state, draft features and
    /// logits of decoding its path alone, and the window after a kept path
    /// those of one after that text.
    #[test]
    #[ignore = "requires IRONMLX_QWEN4_AFFINE4 and an Apple GPU"]
    fn qwen4_window_tree_matches_its_paths() -> Result<()> {
        let model = test_model()?;
        anyhow::ensure!(model.dflash2_window_tree_rows() == 8);
        let t = StreamOrDevice::Default;
        let captures = [19, 23, 27, 31, 35];
        let run = |cache: &mut [LayerCache], start: i32, ids: &[u32], parents: &[i32], head| {
            let base = cache
                .iter()
                .map(LayerCache::dflash2_transaction_snapshot)
                .collect::<Result<Vec<_>>>()?;
            for layer in cache.iter_mut() {
                layer.begin_speculative_prefix_capture()?;
            }
            let ids = Array::try_from((ids, [1, ids.len() as i32]))?;
            let started = if head {
                let parents = Array::try_from((parents, [parents.len() as i32]))?;
                model.dflash2_start_verify_on(&ids, &parents, cache, t)?
            } else {
                None
            };
            let out = model
                .dflash2_forward_window_on(started, &ids, parents, start, cache, &captures, t)?;
            let rows = parents.len();
            let logits = bits(&model.dflash2_project_hidden_on(&out.hidden, t)?)?;
            let (hidden, context) = (bits(&out.hidden)?, bits(&out.context_hidden)?);
            let row =
                |a: &[u32], r: usize| a[a.len() / rows * r..a.len() / rows * (r + 1)].to_vec();
            let rows: Vec<_> = (0..rows)
                .map(|r| [row(&hidden, r), row(&context, r), row(&logits, r)])
                .collect();
            anyhow::Ok((base, rows))
        };
        let ids = [10562u32, 1330, 10300, 10278, 11140, 13, 361, 26003];
        // Blocks end at every fourth position: the contexts put the window
        // on each side of one and of the dense limit, and past the radix
        // selection's range.
        for context in [5, 8, 2041, 2046, 2101, 2102, 2103, 33_001] {
            let context_ids: Vec<u32> = (0..context as u32).map(|i| 1000 + i * 37 % 5000).collect();
            let setup = || -> Result<_> {
                let mut cache = model.make_cache(1, 34_816, Dtype::Bfloat16)?;
                for (i, chunk) in context_ids.chunks(2048).enumerate() {
                    let start = i as i32 * 2048;
                    model.dflash2_forward_target_on(
                        &Array::try_from((chunk, [1, chunk.len() as i32]))?,
                        &model.dflash2_prefill_positions(start, chunk.len() as i32)?,
                        Some(&mut cache),
                        &captures,
                        Prefill,
                        t,
                    )?;
                }
                Ok(cache)
            };
            let trees: &[&[i32]] = &[
                &[-1, 0, 0, 1, 1, 2, 3, 5],
                &[-1, 0, 1, 2, 3, 0, 5, 6],
                &[-1, 0, 0, 0, 2, 4],
                &[-1, 0, 1],
            ];
            for (which, parents) in trees.iter().enumerate() {
                if context > 4096 && which > 1 {
                    continue;
                }
                let tree = window_tree::WindowTree::new(parents)?;
                let mut cache = setup()?;
                let (base, rows) = run(
                    &mut cache,
                    context,
                    &ids[..parents.len()],
                    parents,
                    which < 2,
                )?;
                let last = parents.len() - 1 - which % 2;
                for row in
                    std::collections::BTreeSet::from([last, parents.len() / 2, 1 + which % 2])
                {
                    let path = tree.path(row);
                    let mut alone = setup()?;
                    for (depth, &r) in path.iter().enumerate() {
                        let (base, one) = run(
                            &mut alone,
                            context + depth as i32,
                            &ids[r as usize..r as usize + 1],
                            &[-1],
                            false,
                        )?;
                        for (part, name) in
                            ["hidden", "draft features", "logits"].iter().enumerate()
                        {
                            let differing = one[0][part]
                                .iter()
                                .zip(&rows[r as usize][part])
                                .filter(|(a, b)| a != b)
                                .count();
                            anyhow::ensure!(
                                differing == 0,
                                "context {context} tree {which} row {r} {name}: {differing} differ"
                            );
                        }
                        model.dflash2_commit_tree_on(&mut alone, &base, &[0], t)?;
                    }
                    if row != last {
                        continue;
                    }
                    model.dflash2_commit_tree_on(&mut cache, &base, &path, t)?;
                    let next = context + path.len() as i32;
                    let tail: Vec<u32> = ids.iter().rev().copied().collect();
                    let (_, kept) = run(&mut cache, next, &tail, trees[0], true)?;
                    let (_, reference) = run(&mut alone, next, &tail, trees[0], false)?;
                    anyhow::ensure!(
                        kept == reference,
                        "context {context} tree {which}: the window after path {path:?} differs"
                    );
                }
            }
        }
        Ok(())
    }

    /// Every request's rows of a shared window have the bits of its own
    /// window, and so has the next shared window after each kept a path.
    #[test]
    #[ignore = "requires IRONMLX_QWEN4_AFFINE4 and an Apple GPU"]
    fn qwen4_shared_window_matches_each_requests_own() -> Result<()> {
        type Trees = &'static [&'static [i32]];
        let model = test_model()?;
        let t = StreamOrDevice::Default;
        let captures = [19, 23, 27, 31, 35];
        let snapshots = |cache: &[LayerCache]| {
            cache
                .iter()
                .map(LayerCache::dflash2_transaction_snapshot)
                .collect::<Result<Vec<_>>>()
        };
        let prefill = |lane: usize, context: i32| -> Result<Vec<LayerCache>> {
            let ids: Vec<u32> = (0..context as u32)
                .map(|i| 1000 + (i + 7 * lane as u32) * 37 % 5000)
                .collect();
            let mut cache = model.make_cache(1, 34_816, Dtype::Bfloat16)?;
            for (i, chunk) in ids.chunks(2048).enumerate() {
                let out = model.dflash2_forward_target_on(
                    &Array::try_from((chunk, [1, chunk.len() as i32]))?,
                    &model.dflash2_prefill_positions(i as i32 * 2048, chunk.len() as i32)?,
                    Some(&mut cache),
                    &captures,
                    Prefill,
                    t,
                )?;
                mlx::transforms::eval(&[&out.hidden])?;
            }
            Ok(cache)
        };
        let ids = |lane: usize, round: usize, rows: usize| -> Result<Array> {
            let ids: Vec<u32> = (0..rows)
                .map(|row| (10562 + 977 * lane + 389 * round + 61 * row) as u32)
                .collect();
            Ok(Array::try_from((ids.as_slice(), [1, rows as i32]))?)
        };
        let start = |cache: &mut [LayerCache]| -> Result<()> {
            cache
                .iter_mut()
                .try_for_each(|layer| layer.begin_speculative_prefix_capture())
        };
        let parents =
            |tree: &[i32]| -> Result<Array> { Ok(Array::try_from((tree, [tree.len() as i32]))?) };
        // Lengths on both sides of the frozen history, the dense limit and
        // the radix selection's range.
        let contexts = [63, 2047, 2101, 33_001];
        let groups: [Trees; 7] = [
            &[&[-1, 0, 0, 1, 2, 3, 4, 5], &[-1, 0, 1, 2, 3, 4, 5, 6]],
            &[&[-1, 0, 0, 1, 2], &[-1, 0, 1, 2, 3, 1, 2]],
            &[
                &[-1, 0, 0, 1],
                &[-1, 0, 1, 2],
                &[-1, 0, 0, 0],
                &[-1, 0, 1, 1],
            ],
            &[&[-1, 0, 0, 1], &[-1, 0, 1, 2]],
            &[&[-1, 0, 0, 1, 2, 4], &[-1, 0]],
            &[&[-1, 0], &[-1, 0, 0], &[-1, 0, 1]],
            &[&[-1, 0], &[-1, 0], &[-1, 0], &[-1, 0]],
        ];
        for (which, trees) in groups.iter().enumerate() {
            let mut own = Vec::new();
            let mut shared = Vec::new();
            let mut offsets = Vec::new();
            for lane in 0..trees.len() {
                let context = contexts[(lane + which) % contexts.len()];
                let cache = prefill(lane, context)?;
                shared.push(prefill(lane, context)?);
                own.push(cache);
                offsets.push(context);
            }
            for round in 0..3 {
                let mut expected = [Vec::new(), Vec::new(), Vec::new()];
                for (lane, tree) in trees.iter().enumerate() {
                    let cache = &mut own[lane];
                    let base = snapshots(cache)?;
                    start(cache)?;
                    let ids = ids(lane, round, tree.len())?;
                    let started = model.dflash2_start_verify_on(&ids, &parents(tree)?, cache, t)?;
                    let out = model.dflash2_forward_window_on(
                        started,
                        &ids,
                        tree,
                        offsets[lane],
                        cache,
                        &captures,
                        t,
                    )?;
                    let logits = model.dflash2_project_hidden_on(&out.hidden, t)?;
                    for (all, part) in
                        expected
                            .iter_mut()
                            .zip([&out.hidden, &out.context_hidden, &logits])
                    {
                        all.extend(bits(part)?);
                    }
                    let path = window_tree::WindowTree::new(tree)?.path(tree.len() - 1 - round % 2);
                    model.dflash2_commit_tree_on(cache, &base, &path, t)?;
                }
                let bases = shared
                    .iter()
                    .map(|cache| snapshots(cache))
                    .collect::<Result<Vec<_>>>()?;
                let mut lanes = Vec::new();
                for (lane, cache) in shared.iter_mut().enumerate() {
                    start(cache)?;
                    let ids = ids(lane, round, trees[lane].len())?;
                    let started = if round == 1 {
                        model.dflash2_start_verify_on(&ids, &parents(trees[lane])?, cache, t)?
                    } else {
                        None
                    };
                    lanes.push(DFlash2WindowLane {
                        started,
                        ids,
                        parents: trees[lane],
                        start: offsets[lane],
                        cache,
                    });
                }
                let out = model.dflash2_forward_shared_window_on(&mut lanes, &captures, t)?;
                drop(lanes);
                let logits = model.dflash2_project_hidden_on(&out.hidden, t)?;
                for ((part, expected), name) in [&out.hidden, &out.context_hidden, &logits]
                    .into_iter()
                    .zip(&expected)
                    .zip(["hidden", "draft features", "logits"])
                {
                    let differing = bits(part)?
                        .iter()
                        .zip(expected)
                        .filter(|(a, b)| a != b)
                        .count();
                    anyhow::ensure!(
                        differing == 0,
                        "group {which} round {round} {name}: {differing} differ"
                    );
                }
                for (lane, tree) in trees.iter().enumerate() {
                    let path = window_tree::WindowTree::new(tree)?.path(tree.len() - 1 - round % 2);
                    model.dflash2_commit_tree_on(&mut shared[lane], &bases[lane], &path, t)?;
                    offsets[lane] += path.len() as i32;
                }
            }
        }
        Ok(())
    }

    /// The first layer runs ahead over every proposal of a draft, and the
    /// verify then takes the first few: those rows have the bits of a window
    /// of them alone, for one request and for requests that share the pass.
    #[test]
    #[ignore = "requires IRONMLX_QWEN4_AFFINE4 and an Apple GPU"]
    fn qwen4_window_started_over_more_rows_matches_its_own() -> Result<()> {
        let model = test_model()?;
        let t = StreamOrDevice::Default;
        let captures = [19, 23, 27, 31, 35];
        let snapshots = |cache: &[LayerCache]| {
            cache
                .iter()
                .map(LayerCache::dflash2_transaction_snapshot)
                .collect::<Result<Vec<_>>>()
        };
        let prefill = |lane: usize, context: i32| -> Result<Vec<LayerCache>> {
            let ids: Vec<u32> = (0..context as u32)
                .map(|i| 1000 + (i + 7 * lane as u32) * 37 % 5000)
                .collect();
            let mut cache = model.make_cache(1, 34_816, Dtype::Bfloat16)?;
            for (i, chunk) in ids.chunks(2048).enumerate() {
                let out = model.dflash2_forward_target_on(
                    &Array::try_from((chunk, [1, chunk.len() as i32]))?,
                    &model.dflash2_prefill_positions(i as i32 * 2048, chunk.len() as i32)?,
                    Some(&mut cache),
                    &captures,
                    Prefill,
                    t,
                )?;
                mlx::transforms::eval(&[&out.hidden])?;
            }
            Ok(cache)
        };
        let ids = |lane: usize, round: usize, rows: usize| -> Result<Array> {
            let ids: Vec<u32> = (0..rows)
                .map(|row| (10562 + 977 * lane + 389 * round + 61 * row) as u32)
                .collect();
            Ok(Array::try_from((ids.as_slice(), [1, rows as i32]))?)
        };
        let start = |cache: &mut [LayerCache]| -> Result<()> {
            cache
                .iter_mut()
                .try_for_each(|layer| layer.begin_speculative_prefix_capture())
        };
        let parents =
            |tree: &[i32]| -> Result<Array> { Ok(Array::try_from((tree, [tree.len() as i32]))?) };
        let drafts: [&[i32]; 2] = [&[-1, 0, 0, 1, 2, 3, 4, 5], &[-1, 0, 1, 2, 0, 4, 1, 6]];
        // The rows each request verifies of its draft, round by round.
        for (which, taken) in [[[3, 2], [7, 8], [2, 5]], [[8, 3], [2, 2], [6, 4]]]
            .iter()
            .enumerate()
        {
            for lanes in [1, 2] {
                let contexts = [[2101, 63], [33_001, 2047]][which];
                let mut own = Vec::new();
                let mut ahead = Vec::new();
                let mut offsets = Vec::new();
                for lane in 0..lanes {
                    own.push(prefill(lane, contexts[lane])?);
                    ahead.push(prefill(lane, contexts[lane])?);
                    offsets.push(contexts[lane]);
                }
                for (round, rows) in taken.iter().enumerate() {
                    let mut expected = [Vec::new(), Vec::new(), Vec::new()];
                    let mut paths = Vec::new();
                    for lane in 0..lanes {
                        let tree = &drafts[lane][..rows[lane]];
                        let cache = &mut own[lane];
                        let base = snapshots(cache)?;
                        start(cache)?;
                        let out = model.dflash2_forward_window_on(
                            None,
                            &ids(lane, round, tree.len())?,
                            tree,
                            offsets[lane],
                            cache,
                            &captures,
                            t,
                        )?;
                        let logits = model.dflash2_project_hidden_on(&out.hidden, t)?;
                        for (all, part) in
                            expected
                                .iter_mut()
                                .zip([&out.hidden, &out.context_hidden, &logits])
                        {
                            all.extend(bits(part)?);
                        }
                        let path =
                            window_tree::WindowTree::new(tree)?.path(tree.len() - 1 - round % 2);
                        model.dflash2_commit_tree_on(cache, &base, &path, t)?;
                        paths.push(path);
                    }
                    let bases = ahead
                        .iter()
                        .map(|cache| snapshots(cache))
                        .collect::<Result<Vec<_>>>()?;
                    // The first layer over each whole draft, as one pass when shared.
                    let whole: Vec<Array> = (0..lanes)
                        .map(|lane| ids(lane, round, drafts[lane].len()))
                        .collect::<Result<_>>()?;
                    let trees: Vec<Array> = (0..lanes)
                        .map(|lane| parents(drafts[lane]))
                        .collect::<Result<_>>()?;
                    let windows: Vec<(&Array, &Array, &[LayerCache])> = (0..lanes)
                        .map(|lane| (&whole[lane], &trees[lane], ahead[lane].as_slice()))
                        .collect();
                    let mut started = model.dflash2_start_shared_verify_on(&windows, t)?;
                    anyhow::ensure!(started.iter().all(Option::is_some), "no window start");
                    let got = if lanes == 1 {
                        start(&mut ahead[0])?;
                        let tree = &drafts[0][..rows[0]];
                        model.dflash2_forward_window_on(
                            started.pop().flatten(),
                            &ids(0, round, tree.len())?,
                            tree,
                            offsets[0],
                            &mut ahead[0],
                            &captures,
                            t,
                        )?
                    } else {
                        let mut shared = Vec::new();
                        for ((lane, cache), started) in
                            ahead.iter_mut().enumerate().zip(started.drain(..))
                        {
                            start(cache)?;
                            shared.push(DFlash2WindowLane {
                                started,
                                ids: ids(lane, round, rows[lane])?,
                                parents: &drafts[lane][..rows[lane]],
                                start: offsets[lane],
                                cache,
                            });
                        }
                        model.dflash2_forward_shared_window_on(&mut shared, &captures, t)?
                    };
                    let logits = model.dflash2_project_hidden_on(&got.hidden, t)?;
                    for ((part, expected), name) in [&got.hidden, &got.context_hidden, &logits]
                        .into_iter()
                        .zip(&expected)
                        .zip(["hidden", "draft features", "logits"])
                    {
                        let differing = bits(part)?
                            .iter()
                            .zip(expected)
                            .filter(|(a, b)| a != b)
                            .count();
                        anyhow::ensure!(
                            differing == 0,
                            "case {which} lanes {lanes} round {round} {name}: {differing} differ"
                        );
                    }
                    for lane in 0..lanes {
                        model.dflash2_commit_tree_on(
                            &mut ahead[lane],
                            &bases[lane],
                            &paths[lane],
                            t,
                        )?;
                        offsets[lane] += paths[lane].len() as i32;
                    }
                }
            }
        }
        Ok(())
    }

    /// Compare all five draft features and the target hidden state at every
    /// position, including the first decode after a partially retained window.
    #[test]
    #[ignore = "requires IRONMLX_QWEN4_AFFINE4 and an Apple GPU"]
    fn qwen4_dflash2_verify_and_rollback_match_single_steps() -> Result<()> {
        let model = test_model()?;
        anyhow::ensure!(model.dflash2_instance().is_some());
        for width in 1..=8 {
            let offset = 131_072 - width;
            let pos = model.dflash2_verify_positions(offset, width)?;
            assert_eq!(pos.shape().as_slice(), [3, 1, width]);
            let expected = crate::core::model_input::build_position_ids(offset, width)?;
            assert_eq!(pos.to_vec::<i32>()?, expected.to_vec::<i32>()?);
        }
        let step = |cache: &mut [LayerCache],
                    offset: i32,
                    ids: &[u32],
                    mode|
         -> Result<DFlash2TargetOutput> {
            let n = ids.len() as i32;
            let pos: Vec<_> = (offset..offset + n).cycle().take(3 * ids.len()).collect();
            model.dflash2_forward_target_on(
                &Array::try_from((ids, [1, n]))?,
                &Array::try_from((pos.as_slice(), [3, 1, n]))?,
                Some(cache),
                &[19, 23, 27, 31, 35],
                mode,
                StreamOrDevice::Default,
            )
        };
        // The first context attends densely, the others over selected pages,
        // the last past the radix selection's window.
        for context in [8, 2101, 33_001] {
            let context_ids: Vec<u32> = [248045, 846, 198, 7734, 264, 12654, 709, 310]
                .into_iter()
                .chain((8..context as u32).map(|i| 1000 + i * 37 % 5000))
                .collect();
            let setup = || -> Result<_> {
                let mut cache = model.make_cache(1, 34_816, Dtype::Bfloat16)?;
                for (i, chunk) in context_ids.chunks(2048).enumerate() {
                    step(&mut cache, i as i32 * 2048, chunk, Prefill)?;
                }
                Ok(cache)
            };
            let ids = [10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29];
            let mut reference = setup()?;
            let mut expected = Vec::new();
            let mut features = Vec::new();
            let mut logits = Vec::new();
            for (i, id) in ids.iter().enumerate() {
                let result = step(&mut reference, context + i as i32, &[*id], OrdinaryDecode)?;
                expected.extend(bits(&result.hidden)?);
                features.extend(bits(&result.context_hidden)?);
                logits.extend(bits(&model.dflash2_project_hidden_on(
                    &result.hidden,
                    StreamOrDevice::Default,
                )?)?);
            }
            for width in 2..=8 {
                for retained in 0..=width {
                    // A long prefill per case: keep the edges.
                    if context > 4096 && !(matches!(width, 2 | 5 | 8) && retained % width == 1) {
                        continue;
                    }
                    let mut cache = setup()?;
                    let base = cache
                        .iter()
                        .map(LayerCache::dflash2_transaction_snapshot)
                        .collect::<Result<Vec<_>>>()?;
                    for layer in &mut cache {
                        layer.begin_speculative_prefix_capture()?;
                    }
                    let out = step(&mut cache, context, &ids[..width], GreedyVerify)?;
                    anyhow::ensure!(
                        bits(&out.hidden)? == expected[..width * 2048],
                        "context {context} Q{width} target mismatch"
                    );
                    anyhow::ensure!(
                        bits(&out.context_hidden)? == features[..width * 10240],
                        "context {context} Q{width} draft capture mismatch"
                    );
                    if retained == width || context > 4096 {
                        let scores = model
                            .dflash2_project_hidden_on(&out.hidden, StreamOrDevice::Default)?;
                        anyhow::ensure!(
                            bits(&scores)? == logits[..width * model.config.vocab_size as usize],
                            "Q{width} target logits mismatch"
                        );
                    }
                    model.dflash2_restore_target_prefix_on(
                        &mut cache,
                        &base,
                        retained,
                        StreamOrDevice::Default,
                    )?;
                    let next = step(
                        &mut cache,
                        context + retained as i32,
                        &[ids[retained]],
                        OrdinaryDecode,
                    )?;
                    anyhow::ensure!(
                        bits(&next.hidden)? == expected[retained * 2048..(retained + 1) * 2048],
                        "context {context} Q{width} retained {retained} mismatch"
                    );
                }
            }
        }
        Ok(())
    }
}
