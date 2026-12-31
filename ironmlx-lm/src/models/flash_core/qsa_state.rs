//! Request state of one QSA layer, shared by the hybrid QSA models. Keys,
//! values and raw indexer keys are append-only [`History`] buffers, so a
//! decode token is written in place. A forward's own rollback point keeps no
//! handle of them (see [`QsaState::rollback_point`]); a snapshot does, and
//! the next write then copies.
use super::history::History;
use anyhow::{ensure, Context, Result};
use mlx::ops::shape::concatenate_on;
use mlx::{Array, StreamOrDevice};

/// A drafting model's context, cloned with the state that owns it.
pub(crate) struct DraftSlot(Box<dyn DraftValue>);

pub(crate) trait DraftValue: Send {
    fn clone_value(&self) -> Box<dyn DraftValue>;
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

impl<T: Clone + Send + 'static> DraftValue for T {
    fn clone_value(&self) -> Box<dyn DraftValue> {
        Box::new(self.clone())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl Clone for DraftSlot {
    fn clone(&self) -> Self {
        Self(self.0.clone_value())
    }
}

/// A verification window's rows before a path of them is kept.
#[derive(Clone)]
pub(crate) struct WindowRows {
    /// `[1, kv_heads, rows, head_dim]`.
    pub keys: Array,
    pub values: Array,
    /// `[1, rows, indexer_head_dim]`.
    pub raw: Array,
    /// `[3, 1, rows]`.
    pub positions: Array,
    /// Pooled keys of the blocks the rows in `completes` complete, in order.
    pub blocks: Option<Array>,
    pub completes: Vec<i32>,
}

#[derive(Clone)]
pub struct QsaState {
    draft: Option<DraftSlot>,
    /// `[1, kv_heads, positions, head_dim]`.
    pub keys: Option<History>,
    /// `[1, kv_heads, positions, head_dim]`.
    pub values: Option<History>,
    /// `[1, positions, indexer_head_dim]`.
    pub raw_index_keys: Option<History>,
    pub(crate) raw_prefix: Option<Array>,
    /// Position of the first raw indexer key this state holds, in
    /// [`Self::raw_prefix`] or else in [`Self::raw_index_keys`]. The keys
    /// before it belonged to blocks whose pooled key is retained and were
    /// dropped ([`Self::drop_pooled_raw_on`]).
    pub(crate) raw_base: i32,
    pub block_keys: Option<Array>,
    pub(crate) block_tail: Option<Array>,
    pub(crate) retained_block_ratio: Option<i32>,
    pub(crate) resident_prefix: Option<(Array, Array)>,
    /// The histories [`Self::resident_prefix`] views the rows of, kept so
    /// that thawing it appends to them in place ([`Self::thaw_resident_on`]).
    pub(crate) resident_source: Option<(History, History)>,
    pub(crate) position_prefix: Option<Array>,
    pub positions: Option<Array>,
    pub(crate) window: Option<WindowRows>,
    /// Keys and values are packed 8-bit rows ([`super::kv_pack`]).
    pub(crate) packed: bool,
    /// The BF16 values of the packed rows a state that may page still holds
    /// in memory, kept from one token to the next: at most the hot window.
    unpacked: Option<[History; 2]>,
    pub offset: i32,
    #[cfg(unix)]
    pub(crate) active: Option<std::sync::Arc<crate::core::active_pages::ActivePagesPool>>,
    #[cfg(unix)]
    pub(crate) paged: Option<super::paged_qsa::PagedQsa>,
    pub(crate) cap: i32,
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
    /// The drafting model's per-request context, created on first use. The
    /// storage does not know its type; each model keeps one type here.
    pub(crate) fn draft_slot<T: Clone + Default + Send + 'static>(&mut self) -> &mut T {
        if !self
            .draft
            .as_ref()
            .is_some_and(|slot| slot.0.as_any().is::<T>())
        {
            self.draft = Some(DraftSlot(Box::new(T::default())));
        }
        self.draft
            .as_mut()
            .and_then(|slot| slot.0.as_any_mut().downcast_mut::<T>())
            .expect("draft slot holds the requested type")
    }

    pub(crate) fn position_history_on(&self, target: StreamOrDevice) -> Result<Option<Array>> {
        match (&self.position_prefix, &self.positions) {
            (Some(prefix), Some(tail)) => Ok(Some(concatenate_on(&[prefix, tail], 2, target)?)),
            (Some(prefix), None) => Ok(Some(prefix.clone())),
            (_, tail) => Ok(tail.clone()),
        }
    }

    pub(crate) fn append_positions_on(
        &mut self,
        chunk: &Array,
        freeze: bool,
        ratio: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        if freeze {
            self.freeze_positions_on(ratio, target)?;
        }
        self.positions = Some(append(&self.positions, chunk, 2, target)?);
        Ok(())
    }

    pub(crate) fn freeze_positions_on(&mut self, ratio: i32, target: StreamOrDevice) -> Result<()> {
        if self.position_prefix.is_none() && self.offset >= 2048 {
            if let Some(full) = &self.positions {
                let n = self.offset / ratio * ratio;
                self.position_prefix = Some(full.slice_on([0, 0, 0], [3, 1, n], target)?);
                self.positions = Some(full.slice_on([0, 0, n], [3, 1, self.offset], target)?);
            }
        }
        Ok(())
    }

    /// Append `path`, rows of the pending window from its first row on, to
    /// every history and drop the others.
    pub(crate) fn commit_window_on(
        &mut self,
        path: &[i32],
        ratio: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        let window = self.window.take().context("no pending QSA window")?;
        let rows = window.positions.shape().as_slice()[2];
        let count = i32::try_from(path.len())?;
        ensure!(
            path.first() == Some(&0)
                && path.windows(2).all(|r| r[0] < r[1])
                && path.last().is_some_and(|&r| r < rows)
                && self
                    .offset
                    .checked_add(count)
                    .is_some_and(|end| end <= self.cap),
            "invalid QSA window path"
        );
        let indices = Array::try_from((path, [count]))?;
        let keep = |a: &Array, axis: usize| -> Result<Array> {
            if count == rows {
                return Ok(a.clone());
            }
            if path.last() == Some(&(count - 1)) {
                let (start, mut stop) = (vec![0; a.ndim()], a.shape().as_slice().to_vec());
                stop[axis] = count;
                return Ok(a.slice_on(start.as_slice(), stop.as_slice(), target)?);
            }
            Ok(mlx::ops::indexing::take_on(
                a,
                &indices,
                axis as i32,
                target,
            )?)
        };
        self.positions = Some(append(
            &self.positions,
            &keep(&window.positions, 2)?,
            2,
            target,
        )?);
        let length = |a: Option<&Array>, axis: usize| a.map_or(0, |a| a.shape().as_slice()[axis]);
        let limit = self.cap - self.raw_start();
        super::history::append_reserving_on(
            &mut self.raw_index_keys,
            &keep(&window.raw, 1)?,
            1,
            limit,
            target,
        )?;
        let limit = self.cap - length(self.resident_prefix.as_ref().map(|(k, _)| k), 2);
        for (history, rows) in [
            (&mut self.keys, &window.keys),
            (&mut self.values, &window.values),
        ] {
            super::history::append_reserving_on(history, &keep(rows, 2)?, 2, limit, target)?;
        }
        if let Some(blocks) = &window.blocks {
            let width = blocks.shape().as_slice()[3];
            for (i, row) in (0..).zip(&window.completes) {
                if !path.contains(row) {
                    continue;
                }
                let block = blocks.slice_on([0, 0, i, 0], [1, 1, i + 1, width], target)?;
                let keys = if self.raw_prefix.is_some() && self.block_keys.is_some() {
                    &mut self.block_tail
                } else {
                    &mut self.block_keys
                };
                *keys = Some(append(keys, &block, 2, target)?);
            }
            self.retained_block_ratio = Some(ratio);
        }
        self.offset += count;
        Ok(())
    }
    pub(crate) fn pooled_keys_on(&self, target: StreamOrDevice) -> Result<Option<Array>> {
        Ok(match (&self.block_keys, &self.block_tail) {
            (Some(prefix), Some(tail)) => Some(concatenate_on(&[prefix, tail], 2, target)?),
            (prefix, _) => prefix.clone(),
        })
    }
    pub(crate) fn eval_resident(&self, asynchronous: bool) -> Result<()> {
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
        self.raw_base = 0;
        self.block_keys = None;
        self.block_tail = None;
        self.position_prefix = None;
        self.positions = None;
        self.retained_block_ratio = None;
        self.resident_prefix = None;
        self.resident_source = None;
        self.window = None;
        self.unpacked = None;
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
    /// Keep this state's keys and values as packed 8-bit rows. Set before
    /// anything is stored.
    pub fn with_packed_kv(mut self, packed: bool) -> Self {
        debug_assert!(self.keys.is_none() && self.resident_prefix.is_none());
        self.packed = packed;
        self
    }

    /// Whether keys and values are packed 8-bit rows.
    pub fn packed_kv(&self) -> bool {
        self.packed
    }

    /// Whether [`Self::unpacked_on`] serves this state's packed rows: those of
    /// a state that may page have no kernel that reads them in place.
    pub(crate) fn keeps_unpacked(&self) -> bool {
        self.packed && !self.allows_resident_prefix()
    }

    pub(crate) fn drop_unpacked(&mut self) {
        self.unpacked = None;
    }

    /// The BF16 values of the whole history, `k`/`v` being the packed rows
    /// just appended at `offset`. Only those are unpacked when the values
    /// before them are at hand.
    pub(crate) fn unpacked_on(
        &mut self,
        k: &Array,
        v: &Array,
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        let kept = self
            .unpacked
            .take()
            .filter(|[keys, _]| keys.len() == self.offset);
        let values = if let Some(mut values) = kept {
            for (history, rows) in values.iter_mut().zip([k, v]) {
                let fresh = super::kv_pack::unpack_on(rows, target)?;
                history.append_on(&fresh, self.cap, target)?;
            }
            values
        } else {
            let unpack = |history: &Option<History>| {
                let rows = history.as_ref().context("missing QSA history")?;
                History::exact(
                    super::kv_pack::unpack_on(&rows.view_on(target)?, target)?,
                    2,
                )
            };
            [unpack(&self.keys)?, unpack(&self.values)?]
        };
        let views = (values[0].view_on(target)?, values[1].view_on(target)?);
        self.unpacked = Some(values);
        Ok(views)
    }

    pub fn new(cap: i32) -> Result<Self> {
        ensure!(cap > 0, "QSA cache capacity must be positive");
        Ok(Self {
            draft: None,
            keys: None,
            values: None,
            raw_index_keys: None,
            raw_prefix: None,
            raw_base: 0,
            block_keys: None,
            block_tail: None,
            retained_block_ratio: None,
            resident_prefix: None,
            resident_source: None,
            position_prefix: None,
            positions: None,
            window: None,
            packed: false,
            unpacked: None,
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
    pub(crate) fn allows_resident_prefix(&self) -> bool {
        #[cfg(unix)]
        {
            self.active.is_none() && self.paged.is_none()
        }
        #[cfg(not(unix))]
        {
            true
        }
    }
    pub(crate) fn uses_paged_at(&self, end: i32, heads: i32, dim: i32) -> bool {
        #[cfg(unix)]
        {
            let token = 2 * heads as usize * super::kv_pack::row_bytes(dim, self.packed);
            self.paged.is_some()
                || self.active.as_ref().is_some_and(|pool| {
                    (end as usize).saturating_mul(token) > pool.config.cache_bytes.max(4096 * token)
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
        self.window = None;
        if let Some(values) = &mut self.unpacked {
            for history in values.iter_mut() {
                history.truncate(offset.min(history.len()))?;
            }
        }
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
        let frozen = self.raw_start();
        let mut raw_base = self.raw_base;
        if offset < raw_base {
            // Only the pooled keys of whole blocks are left of these rows.
            ensure!(
                self.retained_block_ratio
                    .is_some_and(|ratio| offset % ratio == 0),
                "QSA rollback splits a block whose raw index was dropped"
            );
            // An empty history that starts at `offset`.
            histories[2] = match (&self.raw_prefix, histories[2].take()) {
                (_, Some(mut index)) => {
                    index.truncate(0)?;
                    Some(index)
                }
                (Some(prefix), None) => {
                    let dim = prefix.shape().as_slice()[2];
                    Some(History::exact(
                        prefix.slice_on([0, 0, 0], [1, 0, dim], target)?,
                        1,
                    )?)
                }
                (None, None) => None,
            };
            raw_base = offset;
        } else if offset < frozen {
            let mut restored = History::exact(self.raw_prefix.as_ref().unwrap().clone(), 1)?;
            restored.truncate(offset - raw_base)?;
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
        self.raw_base = raw_base;
        if offset < prefix_len {
            self.resident_prefix = None;
            self.resident_source = None;
        }
        self.position_prefix = prefix;
        self.positions = positions;
        self.block_keys = block_keys;
        self.block_tail = block_tail;
        self.offset = offset;
        Ok(())
    }

    /// Position of the first row of [`Self::raw_index_keys`].
    pub(crate) fn raw_start(&self) -> i32 {
        self.raw_base
            + self
                .raw_prefix
                .as_ref()
                .map_or(0, |a| a.shape().as_slice()[1])
    }

    /// Forgets the raw indexer keys of the blocks whose pooled key this state
    /// retains: nothing reads them again, and they are a fifth of a long
    /// history's memory. A frozen prefix goes whole; without one, every raw
    /// key before the open block does.
    pub(crate) fn drop_pooled_raw_on(&mut self, ratio: i32, target: StreamOrDevice) -> Result<()> {
        if self.retained_block_ratio != Some(ratio) {
            return Ok(());
        }
        if let Some(prefix) = &self.raw_prefix {
            let dims = prefix.shape();
            let (rows, dim) = (dims.as_slice()[1], dims.as_slice()[2]);
            if rows > 0 {
                self.raw_prefix = Some(prefix.slice_on([0, rows, 0], [1, rows, dim], target)?);
                self.raw_base += rows;
            }
            return Ok(());
        }
        let count = |a: &Option<Array>| a.as_ref().map_or(0, |v| v.shape().as_slice()[2]);
        let pooled = ((count(&self.block_keys) + count(&self.block_tail)) * ratio).min(self.offset);
        let Some(history) = self
            .raw_index_keys
            .as_ref()
            .filter(|_| pooled > self.raw_base)
        else {
            return Ok(());
        };
        let raw = history.view_on(target)?;
        let dim = raw.shape().as_slice()[2];
        let tail = raw.slice_on(
            [0, pooled - self.raw_base, 0],
            [1, self.offset - self.raw_base, dim],
            target,
        )?;
        self.raw_index_keys = Some(History::exact(tail, 1)?);
        self.raw_base = pooled;
        Ok(())
    }

    /// The raw indexer keys this state holds, from [`Self::raw_base`] on.
    pub(crate) fn raw_keys_on(&self, target: StreamOrDevice) -> Result<Array> {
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

    pub(crate) fn freeze_raw_on(&mut self, ratio: i32, target: StreamOrDevice) -> Result<()> {
        let Some(pooled) = &self.block_keys else {
            return Ok(());
        };
        let frozen = pooled.shape().as_slice()[2] * ratio;
        if self.raw_prefix.is_some()
            || frozen < 2048
            || frozen > self.offset
            || frozen < self.raw_base
        {
            return Ok(());
        }
        let raw = self
            .raw_index_keys
            .as_ref()
            .context("missing QSA index for pooled blocks")?
            .view_on(target)?;
        let dim = raw.shape().as_slice()[2];
        let base = self.raw_base;
        let prefix = raw.slice_on([0, 0, 0], [1, frozen - base, dim], target)?;
        let tail = raw.slice_on([0, frozen - base, 0], [1, self.offset - base, dim], target)?;
        self.raw_index_keys = Some(History::exact(tail, 1)?);
        self.raw_prefix = Some(prefix);
        Ok(())
    }

    /// Moves a long pooled tail behind the frozen blocks, with its raw rows.
    /// A window scores the frozen blocks in tiles and the tail one by one,
    /// and a layer frozen early in a prompt would keep the rest in the tail.
    pub(crate) fn extend_frozen_raw_on(
        &mut self,
        ratio: i32,
        target: StreamOrDevice,
    ) -> Result<()> {
        let (Some(prefix), Some(keys), Some(tail)) =
            (&self.raw_prefix, &self.block_keys, &self.block_tail)
        else {
            return Ok(());
        };
        let (held, more) = (keys.shape().as_slice()[2], tail.shape().as_slice()[2]);
        let frozen = self.raw_start();
        let grown = (held + more) * ratio;
        if more < (held / 8).max(4096) || frozen != held * ratio || grown > self.offset {
            return Ok(());
        }
        let raw = self
            .raw_index_keys
            .as_ref()
            .context("missing QSA index for pooled blocks")?
            .view_on(target)?;
        let dim = raw.shape().as_slice()[2];
        let head = raw.slice_on([0, 0, 0], [1, grown - frozen, dim], target)?;
        let rest = raw.slice_on(
            [0, grown - frozen, 0],
            [1, self.offset - frozen, dim],
            target,
        )?;
        self.raw_prefix = Some(concatenate_on(&[prefix, &head], 1, target)?);
        self.raw_index_keys = Some(History::exact(rest, 1)?);
        self.block_keys = Some(concatenate_on(&[keys, tail], 2, target)?);
        self.block_tail = None;
        Ok(())
    }

    /// Moves keys and values into a resident prefix, which later rows are
    /// stored behind instead of in. A `contiguous` prefix is a copy of the
    /// rows; otherwise it views the histories, which stay with the state so
    /// that [`Self::thaw_resident_on`] need not copy them back.
    pub(crate) fn freeze_resident_on(
        &mut self,
        contiguous: bool,
        target: StreamOrDevice,
    ) -> Result<()> {
        debug_assert!(self.resident_prefix.is_none());
        let (keys, values) = self.resident_kv_on(target)?;
        let source = (self.keys.take(), self.values.take());
        if contiguous {
            self.resident_prefix = Some((
                keys.contiguous_on(false, target)?,
                values.contiguous_on(false, target)?,
            ));
            self.resident_source = None;
        } else {
            self.resident_prefix = Some((keys, values));
            self.resident_source = match source {
                (Some(keys), Some(values)) => Some((keys, values)),
                _ => None,
            };
        }
        Ok(())
    }

    /// Moves a resident prefix back into the histories. The histories it
    /// views take the rows stored since in place, which a prefill would
    /// otherwise pay with a copy of the whole prefix at every chunk; a
    /// prefix without them is concatenated with those rows.
    pub(crate) fn thaw_resident_on(&mut self, target: StreamOrDevice) -> Result<()> {
        if self.resident_prefix.is_none() {
            return Ok(());
        }
        let Some((mut keys, mut values)) = self.resident_source.take() else {
            let (keys, values) = self.resident_kv_on(target)?;
            self.keys = Some(History::exact(keys, 2)?);
            self.values = Some(History::exact(values, 2)?);
            self.resident_prefix = None;
            return Ok(());
        };
        // The views go first: a history another array shares is copied.
        self.resident_prefix = None;
        let limit = self.cap;
        for (history, tail) in [
            (&mut keys, self.keys.take()),
            (&mut values, self.values.take()),
        ] {
            if let Some(tail) = tail.filter(|tail| !tail.is_empty()) {
                history.append_reserving_on(&tail.exact_on(target)?, limit, target)?;
            }
        }
        self.keys = Some(keys);
        self.values = Some(values);
        Ok(())
    }

    pub(crate) fn resident_kv_on(&self, target: StreamOrDevice) -> Result<(Array, Array)> {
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

    pub(crate) fn histories(&self) -> [&Option<History>; 3] {
        [&self.keys, &self.values, &self.raw_index_keys]
    }

    /// What one forward needs to put this state back if it fails. A resident
    /// state gives up its history handles here: a forward only appends to
    /// them, so their lengths are enough, and a handle kept across the
    /// forward would force every append to copy the whole history. A state
    /// that can move its history to pages keeps a full copy of the handles.
    #[cfg(test)]
    pub(crate) fn rollback_point(&self) -> QsaRollback {
        self.rollback_point_for(false)
    }

    /// The rollback point of one forward, as described above. A forward the
    /// caller knows `appends_only` neither freezes the raw index nor moves
    /// keys and values into a resident prefix. Retained pooled blocks and an
    /// already frozen raw index then need no history handle, so a long
    /// prefill, including one that follows decoding, does not keep every
    /// layer's previous history alive until the forward ends. A resident
    /// prefix still keeps every handle: a forward may move it back into the
    /// histories.
    pub(crate) fn rollback_point_for(&self, appends_only: bool) -> QsaRollback {
        #[cfg(unix)]
        if self.active.is_some()
            || self.paged.is_some()
            || self.resident_prefix.is_some()
            || (!appends_only && (self.raw_prefix.is_some() || self.retained_block_ratio.is_some()))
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
    /// this state, with at most one forward in between. A forward that split
    /// a history into a frozen prefix and a tail, which a length point does
    /// not expect at the first position where it can happen, keeps that
    /// prefix: the restored state holds the same rows, and the retried
    /// forward would split them the same way.
    pub(crate) fn roll_back(&mut self, point: &QsaRollback) -> Result<()> {
        let Some(lengths) = point.lengths else {
            *self = point.rest.clone();
            return Ok(());
        };
        let resident = match (&self.resident_prefix, &point.rest.resident_prefix) {
            (Some(prefix), None) => Some((prefix.clone(), self.resident_source.take())),
            _ => None,
        };
        let raw = match (&self.raw_prefix, &point.rest.raw_prefix) {
            (Some(prefix), None) => Some(prefix.clone()),
            _ => None,
        };
        let kv_split = resident
            .as_ref()
            .map_or(0, |((k, _), _)| k.shape().as_slice()[2]);
        // The raw history starts later than at the point when the forward
        // froze a prefix or dropped pooled rows, all before the open block.
        let raw_start = self.raw_start();
        let raw_split = raw_start - point.rest.raw_start();
        let current = [
            self.keys.take(),
            self.values.take(),
            self.raw_index_keys.take(),
        ];
        let mut restored = Vec::with_capacity(3);
        for ((history, len), split) in current
            .into_iter()
            .zip(lengths)
            .zip([kv_split, kv_split, raw_split])
        {
            restored.push(match (history, len) {
                (_, None) => None,
                (history, Some(len)) => {
                    let keep = len - split;
                    ensure!(keep >= 0, "QSA prefix outgrew its rollback point");
                    match history {
                        Some(mut history) => {
                            history.undo_append(keep)?;
                            Some(history)
                        }
                        None => {
                            ensure!(keep == 0, "QSA history vanished during a forward");
                            None
                        }
                    }
                }
            });
        }
        *self = point.rest.clone();
        self.raw_index_keys = restored.pop().unwrap();
        self.values = restored.pop().unwrap();
        self.keys = restored.pop().unwrap();
        if let Some((prefix, source)) = resident {
            self.resident_prefix = Some(prefix);
            self.resident_source = source;
        }
        if raw.is_some() {
            self.raw_prefix = raw;
        }
        self.raw_base = raw_start - (self.raw_start() - self.raw_base);
        Ok(())
    }
}

/// See [`QsaState::rollback_point`].
#[derive(Clone)]
pub struct QsaRollback {
    /// The state, without its histories when `lengths` is set.
    pub(crate) rest: QsaState,
    /// Lengths of keys, values and raw indexer keys; `None` for an absent one.
    pub(crate) lengths: Option<[Option<i32>; 3]>,
}

pub(crate) fn append(
    old: &Option<Array>,
    new: &Array,
    axis: i32,
    target: StreamOrDevice,
) -> Result<Array> {
    Ok(match old {
        Some(old) => concatenate_on(&[old, new], axis, target)?,
        None => new.clone(),
    })
}
