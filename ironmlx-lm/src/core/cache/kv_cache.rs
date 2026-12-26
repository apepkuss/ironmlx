//! Per-layer KV cache for full-attention layers. See P2 spec § 3 for design.
//!
//! Implementation strategy: lazy alloc + step-rounded grow via concatenate;
//! per-update writes use Strategy A: a B-loop of `slice_update_on` calls
//! (one per row with `per_row_lens[i] > 0`). The public API (`new`, `with_step`,
//! `update_and_fetch`, `offsets`, `cap`, `reset`) is stable across strategies.

use mlx::ops::indexing::{slice_strided_on, slice_update_on};
use mlx::ops::shape::concatenate_on;
use mlx::{Array, Dtype, StreamOrDevice};

use super::{
    PagedDecodeView, PagedKVCache, PagedKvBlockOwner, PagedKvHotColdConfig, PagedKvHotColdSummary,
    PagedKvImmutableBlockHandle, PagedKvPhysicalStats, PagedPrefixLayer, TurboQuantKVBits,
    TurboQuantKVCache, TurboQuantPrefixLayer,
};
use crate::core::cache::prefix_segments::PrefixLineage;
use crate::Result;

/// Per-layer KV cache for full-attention layers.
///
/// Holds keys + values pre-allocated up to `cap` tokens; grows in
/// `step`-size chunks via `concatenate`. `update_and_fetch` takes a
/// per-row lens slice and returns slices covering [0..max(offsets_after)].
///
/// The cache is dense `[batch, n_kv_heads, cap, head_dim]` — NOT paged.
/// Rows with smaller per-row offsets have stale data above `offsets[i]`;
/// the caller masks those via per-row decode mask helpers (Task 3+).
pub struct KVCache {
    keys: Option<Array>,
    values: Option<Array>,
    offsets: Vec<i32>,
    cap: i32,
    step: i32,
    batch: i32,
    n_kv_heads: i32,
    head_dim: i32,
    v_head_dim: i32,
    dtype: Dtype,
    turboquant: Option<Box<TurboQuantKVCache>>,
    paged: Option<Box<PagedKVCache>>,
    /// 8-bit affine storage of the whole history (one row, no window).
    int8: Option<Box<super::int8_kv::Int8KvStorage>>,
    /// Per row (length == batch): the shared prefix segments this row's K/V
    /// at positions `[0, covered_len)` came from. `None` means unknown.
    /// Every path that changes a row's K/V below the recorded length must
    /// cut or clear the record; a stale record would let a later save
    /// reference K/V that differs from the row's.
    prefix_lineage: Vec<Option<PrefixLineage>>,
    /// How many positions a query attends back over, itself included; 0
    /// keeps the whole history. When set, dense storage holds only a
    /// trailing run of each row, in order, and `bases` says where it starts.
    window: i32,
    /// Extra positions kept behind the window so that appends made one at a
    /// time can still be rolled back together.
    rollback: i32,
    /// Per row (length == batch): the absolute position held at physical
    /// index 0. Offsets stay absolute. All zero unless `window > 0`.
    bases: Vec<i32>,
}

/// Checkpoint for [`KVCache`] rollback.
///
/// Dense storage keeps the pre-verify Array handles so rollback restores the
/// actual K/V data graph as well as logical offsets. Paged and TurboQuant
/// storage retain their backend-owned data and restore through offsets.
#[derive(Debug, Clone)]
pub struct KVCacheSnapshot {
    offsets: Vec<i32>,
    bases: Vec<i32>,
    dense_keys: Option<Array>,
    dense_values: Option<Array>,
    restores_dense_storage: bool,
}

impl KVCacheSnapshot {
    pub fn offsets(&self) -> &[i32] {
        &self.offsets
    }

    #[doc(hidden)]
    pub fn restores_dense_storage(&self) -> bool {
        self.restores_dense_storage
    }
}

impl KVCache {
    /// Diagnostic-only: the dense key/value buffers, used as evaluation
    /// barriers by `IRONMLX_DIAGNOSTIC_DFLASH2_WINDOW_STAGES`.
    #[doc(hidden)]
    pub fn diagnostic_buffers(&self) -> Vec<&Array> {
        let mut out: Vec<&Array> = self.keys.iter().chain(self.values.iter()).collect();
        if let Some(int8) = &self.int8 {
            out.extend(int8.arrays());
        }
        out
    }

    /// Construct a fresh cache. Keys/values are allocated lazily on first
    /// `update_and_fetch`.
    ///
    /// `cap` is the hard maximum sequence length; callers compute it as
    /// `prompt_tokens + max_new_tokens`.
    pub fn new(
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
        v_head_dim: i32,
        dtype: Dtype,
        cap: i32,
    ) -> Self {
        Self {
            keys: None,
            values: None,
            offsets: vec![0; batch as usize],
            cap,
            step: 256,
            batch,
            n_kv_heads,
            head_dim,
            v_head_dim,
            dtype,
            turboquant: None,
            paged: None,
            int8: None,
            prefix_lineage: vec![None; batch as usize],
            window: 0,
            rollback: 0,
            bases: vec![0; batch as usize],
        }
    }

    /// Keep only the keys a sliding-window layer can still attend to: the
    /// `window - 1` positions before each row's write position, plus what
    /// is being written. Offsets stay absolute; [`Self::bases`] gives the
    /// position of the first key that `update_and_fetch` returns. Older
    /// keys are dropped as the row grows, so a rollback may go back at most
    /// `rollback` positions before the start of the latest append;
    /// [`Self::restore_offsets`] refuses anything further.
    ///
    /// Dense storage only: enabling paged or TurboQuant storage turns it off.
    pub fn with_window(mut self, window: i32, rollback: i32) -> Self {
        assert!(window >= 0, "KVCache window must be >= 0 (got {window})");
        assert!(
            rollback >= 0,
            "KVCache rollback must be >= 0 (got {rollback})"
        );
        assert!(
            self.turboquant.is_none() && self.paged.is_none(),
            "KVCache window requires dense storage"
        );
        self.window = window;
        self.rollback = if window > 0 { rollback } else { 0 };
        self
    }

    /// The window set by [`Self::with_window`]; 0 keeps the whole history.
    pub fn window(&self) -> i32 {
        self.window
    }

    /// Per row: the absolute position of the first key held. A row's keys
    /// cover `[bases[row], offsets[row])`.
    pub fn bases(&self) -> &[i32] {
        &self.bases
    }

    /// Keep the whole history from now on. Fails once a row has dropped keys.
    pub fn keep_full_history(&mut self) -> Result<()> {
        if self.bases.iter().any(|&base| base > 0) {
            anyhow::bail!("KVCache::keep_full_history: a row has already dropped keys");
        }
        self.window = 0;
        self.rollback = 0;
        Ok(())
    }

    /// Positions a windowed row keeps before its write position.
    fn kept_before_write(&self) -> i32 {
        self.window - 1 + self.rollback
    }

    /// Per row: keys held, which is also where the next write lands.
    fn held(&self, row: usize) -> i32 {
        self.offsets[row] - self.bases[row]
    }

    /// Row `row`'s prefix segment record, if known.
    pub fn prefix_lineage(&self, row: usize) -> Option<&PrefixLineage> {
        self.prefix_lineage.get(row).and_then(Option::as_ref)
    }

    /// Record (or clear) which prefix segments row `row`'s K/V came from.
    /// The record is cut to the row's current offset; out-of-range rows are
    /// ignored (no record is the safe answer).
    pub fn set_prefix_lineage(&mut self, row: usize, lineage: Option<PrefixLineage>) {
        let Some(&offset) = self.offsets.get(row) else {
            return;
        };
        if self.prefix_lineage.len() != self.offsets.len() {
            self.prefix_lineage.resize(self.offsets.len(), None);
        }
        self.prefix_lineage[row] = lineage.map(|lineage| self.truncate_lineage(&lineage, offset));
    }

    /// Block size the record is cut at: the page size for paged storage,
    /// otherwise the greatest common divisor of the record's boundaries.
    /// Segment boundaries are multiples of the prefix block size, so the
    /// divisor is too; cutting at it stays block aligned and never keeps a
    /// reference past `len` (it may drop a little more than necessary).
    fn lineage_granularity(&self, lineage: &PrefixLineage) -> i32 {
        if let Some(paged) = &self.paged {
            return paged.block_size();
        }
        fn gcd(a: i32, b: i32) -> i32 {
            if b == 0 {
                a
            } else {
                gcd(b, a % b)
            }
        }
        lineage
            .refs
            .iter()
            .flat_map(|r| [r.start, r.stop])
            .fold(0, |acc, boundary| gcd(acc, boundary.abs()))
    }

    fn truncate_lineage(&self, lineage: &PrefixLineage, len: i32) -> PrefixLineage {
        lineage.truncated(len, self.lineage_granularity(lineage))
    }

    /// Forget every row's record and match the record vector to the batch.
    fn clear_prefix_lineage(&mut self) {
        self.prefix_lineage.clear();
        self.prefix_lineage.resize(self.offsets.len(), None);
    }

    fn clear_row_prefix_lineage(&mut self, row: usize) {
        if let Some(slot) = self.prefix_lineage.get_mut(row) {
            *slot = None;
        }
    }

    /// Rows bound to `owner` in paged storage.
    fn paged_rows_of(&self, owner: PagedKvBlockOwner) -> Vec<usize> {
        self.paged.as_ref().map_or_else(Vec::new, |paged| {
            paged
                .execution_owners()
                .iter()
                .enumerate()
                .filter_map(|(row, &bound)| (bound == owner).then_some(row))
                .collect()
        })
    }

    /// Cut each row's record to its current offset (after a rollback that
    /// keeps the K/V below the new offset).
    fn truncate_prefix_lineage_to_offsets(&mut self) {
        if self.prefix_lineage.len() != self.offsets.len() {
            self.clear_prefix_lineage();
            return;
        }
        for row in 0..self.offsets.len() {
            let offset = self.offsets[row];
            let cut = match &self.prefix_lineage[row] {
                Some(lineage) if lineage.covered_len() > offset => {
                    Some(self.truncate_lineage(lineage, offset))
                }
                _ => None,
            };
            if let Some(cut) = cut {
                self.prefix_lineage[row] = Some(cut);
            }
        }
    }

    /// Override grow step (default 256). `step >= cap` triggers one-shot
    /// preallocation. Panics if `step <= 0`.
    pub fn with_step(mut self, step: i32) -> Self {
        assert!(step > 0, "KVCache step must be positive (got {step})");
        self.step = step;
        if let Some(tq) = &mut self.turboquant {
            tq.set_step(step);
        }
        self
    }

    /// Enable TurboQuant packed storage for this cache.
    ///
    /// Once enabled, long-lived full-attention K/V history is stored in the
    /// packed TurboQuant buffers. Dense K/V buffers are released after any
    /// existing prefix has been copied into the packed representation.
    pub fn with_turboquant(mut self, bits: TurboQuantKVBits) -> Result<Self> {
        self.enable_turboquant(bits)?;
        Ok(self)
    }

    pub fn enable_turboquant(&mut self, bits: TurboQuantKVBits) -> Result<()> {
        self.keep_full_history()?;
        if self.paged.is_some() {
            anyhow::bail!("KVCache::enable_turboquant: paged KV cache is already enabled");
        }
        let mut turboquant = TurboQuantKVCache::new(
            self.batch,
            self.n_kv_heads,
            self.head_dim,
            self.v_head_dim,
            self.cap,
            self.step,
            bits,
        )?;
        let max_off = self.offsets.iter().copied().max().unwrap_or(0);
        if max_off > 0 {
            let keys_full = self.keys.as_ref().ok_or_else(|| {
                anyhow::anyhow!("KVCache::enable_turboquant: keys are unallocated")
            })?;
            let values_full = self.values.as_ref().ok_or_else(|| {
                anyhow::anyhow!("KVCache::enable_turboquant: values are unallocated")
            })?;
            let k_slice = slice_strided_on(
                keys_full,
                [0_i32, 0, 0, 0],
                [self.batch, self.n_kv_heads, max_off, self.head_dim],
                [1_i32, 1, 1, 1],
                (),
            )?;
            let v_slice = slice_strided_on(
                values_full,
                [0_i32, 0, 0, 0],
                [self.batch, self.n_kv_heads, max_off, self.v_head_dim],
                [1_i32, 1, 1, 1],
                (),
            )?;
            turboquant.update_from_dense_on(&k_slice, &v_slice, ())?;
        }
        self.turboquant = Some(Box::new(turboquant));
        self.keys = None;
        self.values = None;
        self.clear_prefix_lineage();
        Ok(())
    }

    /// Enable paged K/V storage for full-attention layers.
    ///
    /// Paged mode is mutually exclusive with TurboQuant. Existing dense
    /// prefix data, if any, is copied into pages and dense buffers are then
    /// released; future prefill reads materialize dense K/V on demand while
    /// decode uses the paged attention kernel directly.
    pub fn with_paged(mut self, block_size: i32, max_pages: i32) -> Result<Self> {
        self.enable_paged(block_size, max_pages)?;
        Ok(self)
    }

    pub fn enable_paged(&mut self, block_size: i32, max_pages: i32) -> Result<()> {
        self.keep_full_history()?;
        if self.turboquant.is_some() {
            anyhow::bail!("KVCache::enable_paged: TurboQuant KV cache is already enabled");
        }
        let mut paged = PagedKVCache::new(
            self.batch,
            self.n_kv_heads,
            self.head_dim,
            self.v_head_dim,
            self.dtype,
            self.cap,
            block_size,
            max_pages,
        )?;
        let max_off = self.offsets.iter().copied().max().unwrap_or(0);
        if max_off > 0 {
            let keys_full = self
                .keys
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("KVCache::enable_paged: keys are unallocated"))?;
            let values_full = self
                .values
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("KVCache::enable_paged: values are unallocated"))?;
            let k_slice = slice_strided_on(
                keys_full,
                [0_i32, 0, 0, 0],
                [self.batch, self.n_kv_heads, max_off, self.head_dim],
                [1_i32, 1, 1, 1],
                (),
            )?;
            let v_slice = slice_strided_on(
                values_full,
                [0_i32, 0, 0, 0],
                [self.batch, self.n_kv_heads, max_off, self.v_head_dim],
                [1_i32, 1, 1, 1],
                (),
            )?;
            let mut paged_offsets = vec![0_i32; self.batch as usize];
            paged.update_and_fetch_on(&k_slice, &v_slice, &mut paged_offsets, &self.offsets, ())?;
        }
        self.paged = Some(Box::new(paged));
        self.keys = None;
        self.values = None;
        self.clear_prefix_lineage();
        Ok(())
    }

    pub fn enable_paged_hot_cold_tiering(&mut self, config: PagedKvHotColdConfig) -> Result<()> {
        let paged = self.paged.as_mut().ok_or_else(|| {
            anyhow::anyhow!("KVCache::enable_paged_hot_cold_tiering: paged KV is not enabled")
        })?;
        paged.enable_hot_cold_tiering(config)
    }

    pub fn turboquant(&self) -> Option<&TurboQuantKVCache> {
        self.turboquant.as_deref()
    }

    /// Store this cache's K/V as 8-bit affine groups of 64 along the head
    /// dimension ([`super::int8_kv`]). One row holding its whole history,
    /// before anything is written; returns whether it took effect.
    pub fn enable_int8(&mut self) -> bool {
        let eligible = self.batch == 1
            && self.window == 0
            && self.turboquant.is_none()
            && self.paged.is_none()
            && self.keys.is_none()
            && self.values.is_none()
            && super::int8_kv::Int8KvStorage::supports(self.head_dim, self.v_head_dim);
        if eligible && self.int8.is_none() {
            self.int8 = Some(Box::new(super::int8_kv::Int8KvStorage::new(
                self.n_kv_heads,
                self.head_dim,
                self.v_head_dim,
            )));
        }
        self.int8.is_some()
    }

    pub fn int8(&self) -> Option<&super::int8_kv::Int8KvStorage> {
        self.int8.as_deref()
    }

    pub fn prefix_cache_profile(&self) -> Option<String> {
        if self.int8.is_some() {
            return Some("int8-affine-g64".to_owned());
        }
        self.turboquant.as_ref().map(|tq| tq.bits().cache_profile())
    }

    pub fn paged(&self) -> Option<&PagedKVCache> {
        self.paged.as_deref()
    }

    /// Rows keep the record of the owner they are bound to when that owner
    /// was bound before; owners that were not bound start with no record.
    pub fn bind_paged_execution_rows(&mut self, owners: &[PagedKvBlockOwner]) -> Result<bool> {
        let Some(paged) = self.paged.as_mut() else {
            return Ok(false);
        };
        self.batch = i32::try_from(owners.len())
            .map_err(|_| anyhow::anyhow!("KVCache::bind_paged_execution_rows: batch overflow"))?;
        let previous: Vec<(PagedKvBlockOwner, Option<PrefixLineage>)> = paged
            .execution_owners()
            .iter()
            .copied()
            .zip(std::mem::take(&mut self.prefix_lineage))
            .collect();
        if let Err(error) = paged.bind_execution_rows(owners, &mut self.offsets) {
            self.clear_prefix_lineage();
            return Err(error);
        }
        self.assign_prefix_lineage_by_owner(&previous, owners);
        Ok(true)
    }

    /// Run `f` with this paged cache narrowed to `row`, as a one-row cache
    /// over the same pages: nothing is copied, and what `f` appends lands in
    /// the row. Every row is bound again afterwards, also when `f` fails.
    pub fn with_paged_row<R>(
        &mut self,
        row: usize,
        f: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        let owners = self
            .paged
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("KVCache::with_paged_row: storage is not paged"))?
            .execution_owners()
            .to_vec();
        let owner = *owners.get(row).ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::with_paged_row: row {row} >= batch {}",
                owners.len()
            )
        })?;
        // A rebind keeps the records of bound owners only.
        let mut lineage = self.prefix_lineage.clone();
        self.bind_paged_execution_rows(&[owner])?;
        let result = f(self);
        if let Some(slot) = lineage.get_mut(row) {
            *slot = self.prefix_lineage(0).cloned();
        }
        self.bind_paged_execution_rows(&owners)?;
        self.prefix_lineage = lineage;
        self.truncate_prefix_lineage_to_offsets();
        result
    }

    /// Give each row the record its owner carried before a rebind (`None`
    /// for owners that had no bound row), then cut each record to the row's
    /// committed offset.
    fn assign_prefix_lineage_by_owner(
        &mut self,
        previous: &[(PagedKvBlockOwner, Option<PrefixLineage>)],
        owners: &[PagedKvBlockOwner],
    ) {
        self.prefix_lineage = owners
            .iter()
            .map(|owner| {
                previous
                    .iter()
                    .find(|(bound, _)| bound == owner)
                    .and_then(|(_, lineage)| lineage.clone())
            })
            .collect();
        self.truncate_prefix_lineage_to_offsets();
    }

    pub fn reuse_paged_storage_from(
        &mut self,
        src: &mut KVCache,
        owners: &[PagedKvBlockOwner],
    ) -> Result<bool> {
        self.validate_paged_storage_reuse_from(src, owners)?;
        let Some(src_paged) = src.paged.as_ref() else {
            return Ok(false);
        };
        // Pages move with their owner, so a row bound to an owner that was
        // bound in `src` keeps that owner's record; other rows start empty.
        // `src` is left with this cache's old pool, so its records are void.
        let previous: Vec<(PagedKvBlockOwner, Option<PrefixLineage>)> = src_paged
            .execution_owners()
            .iter()
            .copied()
            .zip(std::mem::take(&mut src.prefix_lineage))
            .collect();
        src.clear_prefix_lineage();
        match self.reuse_paged_storage_from_inner(src, owners) {
            Ok(reused) => {
                self.assign_prefix_lineage_by_owner(&previous, owners);
                Ok(reused)
            }
            Err(error) => {
                self.clear_prefix_lineage();
                Err(error)
            }
        }
    }

    fn reuse_paged_storage_from_inner(
        &mut self,
        src: &mut KVCache,
        owners: &[PagedKvBlockOwner],
    ) -> Result<bool> {
        match (&mut self.paged, &mut src.paged) {
            (Some(dst_paged), Some(src_paged)) => {
                src_paged.commit_execution_rows(&src.offsets)?;
                std::mem::swap(dst_paged, src_paged);
                dst_paged.grow_cap(self.cap);
                let mut transferred_offsets = src.offsets.clone();
                dst_paged.bind_execution_rows(owners, &mut transferred_offsets)?;
                self.batch = i32::try_from(owners.len()).map_err(|_| {
                    anyhow::anyhow!("KVCache::reuse_paged_storage_from: batch overflow")
                })?;
                self.offsets = transferred_offsets;
                Ok(true)
            }
            (None, None) => Ok(false),
            _ => unreachable!("paged cache kind preflight must match"),
        }
    }

    pub fn validate_paged_storage_reuse_from(
        &self,
        src: &KVCache,
        owners: &[PagedKvBlockOwner],
    ) -> Result<()> {
        anyhow::ensure!(
            self.n_kv_heads == src.n_kv_heads
                && self.head_dim == src.head_dim
                && self.v_head_dim == src.v_head_dim
                && self.dtype == src.dtype,
            "KVCache::reuse_paged_storage_from: layout mismatch"
        );
        match (&self.paged, &src.paged) {
            (Some(dst_paged), Some(src_paged)) => {
                dst_paged.validate_storage_reuse_from(src_paged, owners)
            }
            (None, None) => Ok(()),
            _ => anyhow::bail!("KVCache::reuse_paged_storage_from: paged cache kind mismatch"),
        }
    }

    pub fn release_paged_owner(&mut self, owner: PagedKvBlockOwner) -> Result<bool> {
        for row in self.paged_rows_of(owner) {
            self.clear_row_prefix_lineage(row);
        }
        let Some(paged) = self.paged.as_mut() else {
            return Ok(false);
        };
        paged.release_owner(owner, &mut self.offsets)
    }

    pub fn paged_owner_offset(&self, owner: PagedKvBlockOwner) -> Option<i32> {
        self.paged
            .as_ref()
            .and_then(|paged| paged.owner_offset(owner))
    }

    pub fn validate_paged_owner_fork(
        &mut self,
        source: PagedKvBlockOwner,
        destination: PagedKvBlockOwner,
    ) -> Result<bool> {
        let Some(paged) = self.paged.as_mut() else {
            return Ok(false);
        };
        paged.validate_owner_fork(source, destination, &self.offsets)?;
        Ok(true)
    }

    pub fn fork_paged_owner_prevalidated(
        &mut self,
        source: PagedKvBlockOwner,
        destination: PagedKvBlockOwner,
    ) -> bool {
        let source_lineage = self
            .paged_rows_of(source)
            .first()
            .and_then(|&row| self.prefix_lineage(row).cloned());
        let destination_rows = self.paged_rows_of(destination);
        let Some(paged) = self.paged.as_mut() else {
            return false;
        };
        paged.fork_owner_prevalidated(source, destination, &mut self.offsets);
        for row in destination_rows {
            self.set_prefix_lineage(row, source_lineage.clone());
        }
        true
    }

    pub fn validate_paged_immutable_block_pin(
        &mut self,
        source: PagedKvBlockOwner,
        block_index: i32,
        pin: PagedKvBlockOwner,
    ) -> Result<Option<PagedKvImmutableBlockHandle>> {
        let Some(paged) = self.paged.as_mut() else {
            return Ok(None);
        };
        paged
            .validate_immutable_block_pin(source, block_index, pin)
            .map(Some)
    }

    pub fn pin_paged_immutable_block_prevalidated(
        &mut self,
        pin: PagedKvBlockOwner,
        handle: PagedKvImmutableBlockHandle,
    ) -> bool {
        let Some(paged) = self.paged.as_mut() else {
            return false;
        };
        paged.pin_immutable_block_prevalidated(pin, handle);
        true
    }

    pub fn validate_paged_immutable_prefix_install(
        &mut self,
        destination: PagedKvBlockOwner,
        handles: &[PagedKvImmutableBlockHandle],
    ) -> Result<bool> {
        let Some(paged) = self.paged.as_mut() else {
            return Ok(false);
        };
        paged.validate_immutable_prefix_install(destination, handles, &self.offsets)?;
        Ok(true)
    }

    pub fn install_paged_immutable_prefix_prevalidated(
        &mut self,
        destination: PagedKvBlockOwner,
        handles: &[PagedKvImmutableBlockHandle],
    ) -> bool {
        for row in self.paged_rows_of(destination) {
            self.clear_row_prefix_lineage(row);
        }
        let Some(paged) = self.paged.as_mut() else {
            return false;
        };
        paged.install_immutable_prefix_prevalidated(destination, handles, &mut self.offsets);
        true
    }

    pub fn paged_immutable_handle_has_request_refs(
        &self,
        handle: PagedKvImmutableBlockHandle,
    ) -> Result<Option<bool>> {
        let Some(paged) = self.paged.as_ref() else {
            return Ok(None);
        };
        paged.immutable_handle_has_request_refs(handle).map(Some)
    }

    pub fn validate_paged_immutable_pin_handle(
        &self,
        pin: PagedKvBlockOwner,
        handle: PagedKvImmutableBlockHandle,
    ) -> Result<bool> {
        let Some(paged) = self.paged.as_ref() else {
            return Ok(false);
        };
        paged.validate_immutable_pin_handle(pin, handle)?;
        Ok(true)
    }

    pub fn paged_immutable_block_prefix_on(
        &self,
        pin: PagedKvBlockOwner,
        handle: PagedKvImmutableBlockHandle,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<PagedPrefixLayer>> {
        let Some(paged) = self.paged.as_ref() else {
            return Ok(None);
        };
        let (k_pages, v_pages) = paged.immutable_block_prefix_on(pin, handle, target)?;
        Ok(Some(PagedPrefixLayer { k_pages, v_pages }))
    }

    pub fn install_paged_immutable_block_from_prefix_on(
        &mut self,
        pin: PagedKvBlockOwner,
        block_index: i32,
        layer: &PagedPrefixLayer,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<PagedKvImmutableBlockHandle>> {
        let Some(paged) = self.paged.as_mut() else {
            return Ok(None);
        };
        paged
            .install_immutable_block_from_prefix_on(
                pin,
                block_index,
                &layer.k_pages,
                &layer.v_pages,
                target,
            )
            .map(Some)
    }

    pub fn paged_available_unique_pages(&self) -> Option<usize> {
        self.paged
            .as_ref()
            .map(|paged| paged.available_unique_pages())
    }

    pub fn paged_physical_stats(&self) -> Option<PagedKvPhysicalStats> {
        self.paged.as_ref().map(|paged| paged.physical_stats())
    }

    pub fn paged_page_bytes(&self) -> Option<usize> {
        self.paged.as_ref().map(|paged| paged.page_bytes())
    }

    pub fn validate_paged_owner_invariants(&self) -> Result<()> {
        if let Some(paged) = self.paged.as_ref() {
            paged.validate_owner_invariants()?;
        }
        Ok(())
    }

    pub fn paged_hot_cold_summary(&self) -> Option<PagedKvHotColdSummary> {
        self.paged
            .as_ref()
            .and_then(|paged| paged.hot_cold_summary())
    }

    pub fn shrink_paged_hot_window(&mut self, hot_window_pages: i32) -> Result<usize> {
        let Some(paged) = self.paged.as_mut() else {
            return Ok(0);
        };
        paged.shrink_hot_window_on(&self.offsets, hot_window_pages, ())
    }

    pub fn restore_configured_paged_hot_window(&mut self) -> bool {
        self.paged
            .as_mut()
            .is_some_and(|paged| paged.restore_configured_hot_window())
    }

    pub fn batch(&self) -> i32 {
        self.batch
    }

    pub fn n_kv_heads(&self) -> i32 {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> i32 {
        self.head_dim
    }

    pub fn v_head_dim(&self) -> i32 {
        self.v_head_dim
    }

    pub fn paged_prefix_layer_for_row_on(
        &self,
        row: usize,
        target: impl Into<StreamOrDevice>,
    ) -> Result<PagedPrefixLayer> {
        let paged = self.paged.as_ref().ok_or_else(|| {
            anyhow::anyhow!("KVCache::paged_prefix_layer_for_row_on: paged KV is not enabled")
        })?;
        let (k_pages, v_pages) = paged.prefix_pages_for_row_on(&self.offsets, row, target)?;
        Ok(PagedPrefixLayer { k_pages, v_pages })
    }

    pub fn materialize_current_paged_prefix_on(
        &self,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Array, Array)> {
        let paged = self.paged.as_ref().ok_or_else(|| {
            anyhow::anyhow!("KVCache::materialize_current_paged_prefix_on: paged KV is not enabled")
        })?;
        let max_off = self.offsets.iter().copied().max().unwrap_or(0);
        paged.materialize_prefix_on(&self.offsets, max_off, target)
    }

    pub fn restore_paged_prefix_layer_for_row_on(
        &mut self,
        layer: &PagedPrefixLayer,
        row: usize,
        prefix_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        self.clear_row_prefix_lineage(row);
        let paged = self.paged.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::restore_paged_prefix_layer_for_row_on: paged KV is not enabled"
            )
        })?;
        paged.restore_prefix_pages_for_row_on(
            &layer.k_pages,
            &layer.v_pages,
            &mut self.offsets,
            row,
            prefix_len,
            target,
        )
    }

    pub fn restore_paged_prefix_layer_for_rows_on(
        &mut self,
        layer: &PagedPrefixLayer,
        rows: &[usize],
        prefix_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        for &row in rows {
            self.clear_row_prefix_lineage(row);
        }
        let paged = self.paged.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::restore_paged_prefix_layer_for_rows_on: paged KV is not enabled"
            )
        })?;
        paged.restore_prefix_pages_for_rows_on(
            &layer.k_pages,
            &layer.v_pages,
            &mut self.offsets,
            rows,
            prefix_len,
            target,
        )
    }

    /// [`Self::restore_paged_prefix_layer_for_rows_on`] from K/V pages held
    /// as consecutive parts (shared segments, then a private tail).
    pub fn restore_paged_prefix_layer_parts_for_rows_on(
        &mut self,
        k_parts: &[Array],
        v_parts: &[Array],
        rows: &[usize],
        prefix_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        for &row in rows {
            self.clear_row_prefix_lineage(row);
        }
        let paged = self.paged.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::restore_paged_prefix_layer_parts_for_rows_on: paged KV is not enabled"
            )
        })?;
        paged.restore_prefix_page_parts_for_rows_on(
            k_parts,
            v_parts,
            &mut self.offsets,
            rows,
            prefix_len,
            target,
        )
    }

    pub fn dense_prefix_layer_for_row_on(
        &self,
        row: usize,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Array, Array, i32)> {
        anyhow::ensure!(
            self.int8.is_none(),
            "dense K/V access is not available for 8-bit storage"
        );
        let target = target.into();
        if row >= self.batch as usize {
            anyhow::bail!(
                "KVCache::dense_prefix_layer_for_row_on: row {} >= batch {}",
                row,
                self.batch
            );
        }
        if self.paged.is_some() {
            anyhow::bail!(
                "KVCache::dense_prefix_layer_for_row_on: dense prefix export requires dense KV storage"
            );
        }
        let cached_len = self.offsets[row];
        if cached_len == 0 {
            let k = Array::zeros_on(
                (1_i32, self.n_kv_heads, 0_i32, self.head_dim),
                self.dtype,
                target,
            )?;
            let v = Array::zeros_on(
                (1_i32, self.n_kv_heads, 0_i32, self.v_head_dim),
                self.dtype,
                target,
            )?;
            return Ok((k, v, 0));
        }
        if let Some(tq) = &self.turboquant {
            let (keys_full, values_full) =
                tq.materialize_prefix_on(cached_len, self.dtype, target)?;
            let k = slice_strided_on(
                &keys_full,
                [row as i32, 0, 0, 0],
                [row as i32 + 1, self.n_kv_heads, cached_len, self.head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            let v = slice_strided_on(
                &values_full,
                [row as i32, 0, 0, 0],
                [row as i32 + 1, self.n_kv_heads, cached_len, self.v_head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            return Ok((k, v, cached_len));
        }
        let keys_full = self.keys.as_ref().ok_or_else(|| {
            anyhow::anyhow!("KVCache::dense_prefix_layer_for_row_on: keys are unallocated")
        })?;
        let values_full = self.values.as_ref().ok_or_else(|| {
            anyhow::anyhow!("KVCache::dense_prefix_layer_for_row_on: values are unallocated")
        })?;
        // A windowed row exports the keys it still holds: the trailing
        // `held` positions of the `cached_len` it stands for.
        let held = self.held(row);
        let k = slice_strided_on(
            keys_full,
            [row as i32, 0, 0, 0],
            [row as i32 + 1, self.n_kv_heads, held, self.head_dim],
            [1_i32, 1, 1, 1],
            target,
        )?;
        let v = slice_strided_on(
            values_full,
            [row as i32, 0, 0, 0],
            [row as i32 + 1, self.n_kv_heads, held, self.v_head_dim],
            [1_i32, 1, 1, 1],
            target,
        )?;
        Ok((k, v, cached_len))
    }

    /// Whether this cache stores plain dense K/V of its whole history: no
    /// paged or TurboQuant storage and no attention window.
    pub fn is_plain_dense(&self) -> bool {
        self.paged.is_none() && self.turboquant.is_none() && self.int8.is_none() && self.window == 0
    }

    /// Whether this cache stores dense K/V of only what its attention
    /// window reaches ([`Self::with_window`]).
    pub fn is_windowed_dense(&self) -> bool {
        self.paged.is_none() && self.turboquant.is_none() && self.window > 0
    }

    /// K and V of `row` over `[start, stop)` as `[1, heads, stop - start,
    /// dim]` arrays that own their buffers. Dense storage only; a windowed
    /// row must still hold `start`.
    pub fn owned_dense_range_for_row_on(
        &self,
        row: usize,
        start: i32,
        stop: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Array, Array)> {
        anyhow::ensure!(
            self.int8.is_none(),
            "dense K/V access is not available for 8-bit storage"
        );
        let target = target.into();
        if self.paged.is_some() || self.turboquant.is_some() {
            anyhow::bail!("KVCache::owned_dense_range_for_row_on: requires dense K/V");
        }
        if row >= self.batch as usize {
            anyhow::bail!(
                "KVCache::owned_dense_range_for_row_on: row {row} >= batch {}",
                self.batch
            );
        }
        let (base, cached_len) = (self.bases[row], self.offsets[row]);
        if start < base || start > stop || stop > cached_len {
            anyhow::bail!(
                "KVCache::owned_dense_range_for_row_on: [{start}, {stop}) outside row {row}'s [{base}, {cached_len})"
            );
        }
        if start == stop {
            return Ok((
                Array::zeros_on(
                    (1_i32, self.n_kv_heads, 0_i32, self.head_dim),
                    self.dtype,
                    target,
                )?,
                Array::zeros_on(
                    (1_i32, self.n_kv_heads, 0_i32, self.v_head_dim),
                    self.dtype,
                    target,
                )?,
            ));
        }
        let missing = || anyhow::anyhow!("KVCache::owned_dense_range_for_row_on: unallocated");
        let copy = |full: &Array, dim: i32| -> Result<Array> {
            let view = slice_strided_on(
                full,
                [row as i32, 0, start - base, 0],
                [row as i32 + 1, self.n_kv_heads, stop - base, dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            super::paged_kv::owned_copy_on(&view, target)
        };
        Ok((
            copy(self.keys.as_ref().ok_or_else(missing)?, self.head_dim)?,
            copy(self.values.as_ref().ok_or_else(missing)?, self.v_head_dim)?,
        ))
    }

    /// Whether this cache saves and restores prefixes in the packed
    /// four-tensor form: TurboQuant codes and norms, or 8-bit affine words
    /// with scales and biases.
    pub fn has_packed_prefix(&self) -> bool {
        self.turboquant.is_some() || self.int8.is_some()
    }

    /// Tensor specs of a packed prefix of `cached_len` positions, in the
    /// order of [`TurboQuantPrefixLayer`]'s fields. `None` when
    /// [`Self::has_packed_prefix`] is false.
    pub fn packed_prefix_tensor_specs(
        &self,
        cached_len: i32,
    ) -> Option<Vec<super::prefix_payload::PrefixTensorSpec>> {
        use super::prefix_payload::PrefixTensorSpec;
        let heads = self.n_kv_heads;
        if let Some(int8) = &self.int8 {
            let [kw, ksb, vw, vsb] = int8.packed_prefix_dims();
            return Some(
                [
                    (kw, Dtype::Uint32),
                    (ksb, Dtype::Bfloat16),
                    (vw, Dtype::Uint32),
                    (vsb, Dtype::Bfloat16),
                ]
                .into_iter()
                .map(|(dim, dtype)| PrefixTensorSpec {
                    dtype,
                    shape: vec![1, heads, cached_len, dim],
                })
                .collect(),
            );
        }
        let tq = self.turboquant.as_ref()?;
        Some(vec![
            PrefixTensorSpec {
                dtype: Dtype::Uint32,
                shape: vec![1, heads, cached_len, tq.packed_head_dim()],
            },
            PrefixTensorSpec {
                dtype: Dtype::Float32,
                shape: vec![1, heads, cached_len],
            },
            PrefixTensorSpec {
                dtype: Dtype::Uint32,
                shape: vec![1, heads, cached_len, tq.packed_v_head_dim()],
            },
            PrefixTensorSpec {
                dtype: Dtype::Float32,
                shape: vec![1, heads, cached_len],
            },
        ])
    }

    /// `[start, stop)` of `row` in the packed prefix form, owning its
    /// buffers.
    pub fn owned_packed_range_for_row_on(
        &self,
        row: usize,
        start: i32,
        stop: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<TurboQuantPrefixLayer> {
        let target = target.into();
        if let Some(int8) = &self.int8 {
            anyhow::ensure!(
                row == 0,
                "KVCache::owned_packed_range_for_row_on: 8-bit storage holds one row"
            );
            return int8.owned_packed_range_on(self.offsets[0], start, stop, target);
        }
        let tq = self.turboquant.as_ref().ok_or_else(|| {
            anyhow::anyhow!("KVCache::owned_packed_range_for_row_on: no packed storage")
        })?;
        tq.owned_packed_range_for_row_on(&self.offsets, row, start, stop, target)
    }

    pub fn turboquant_prefix_layer_for_row_on(
        &self,
        row: usize,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(TurboQuantPrefixLayer, i32)> {
        if let Some(int8) = &self.int8 {
            anyhow::ensure!(
                row == 0,
                "KVCache::turboquant_prefix_layer_for_row_on: 8-bit storage holds one row"
            );
            let len = self.offsets[0];
            return Ok((int8.packed_prefix_view_on(len, target.into())?, len));
        }
        let tq = self.turboquant.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::turboquant_prefix_layer_for_row_on: TurboQuant is not enabled"
            )
        })?;
        if self.paged.is_some() {
            anyhow::bail!(
                "KVCache::turboquant_prefix_layer_for_row_on: paged KV storage is not compatible with TurboQuant packed prefixes"
            );
        }
        tq.prefix_layer_for_row_on(&self.offsets, row, target)
    }

    pub fn restore_turboquant_prefix_layer_for_row_on(
        &mut self,
        layer: &TurboQuantPrefixLayer,
        row: usize,
        cached_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        if self.int8.is_some() {
            return self.restore_turboquant_prefix_layer_parts_for_row_on(
                std::slice::from_ref(layer),
                row,
                cached_len,
                target,
            );
        }
        self.clear_row_prefix_lineage(row);
        let tq = self.turboquant.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::restore_turboquant_prefix_layer_for_row_on: TurboQuant is not enabled"
            )
        })?;
        if self.paged.is_some() {
            anyhow::bail!(
                "KVCache::restore_turboquant_prefix_layer_for_row_on: paged KV storage is not compatible with TurboQuant packed prefixes"
            );
        }
        tq.restore_packed_prefix_for_row_on(layer, &mut self.offsets, row, cached_len, target)
    }

    /// [`Self::restore_turboquant_prefix_layer_for_row_on`] from consecutive
    /// parts along the token axis (shared segments, then a private tail).
    pub fn restore_turboquant_prefix_layer_parts_for_row_on(
        &mut self,
        parts: &[TurboQuantPrefixLayer],
        row: usize,
        cached_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        self.clear_row_prefix_lineage(row);
        if let Some(int8) = &mut self.int8 {
            anyhow::ensure!(
                row == 0 && self.offsets[0] == 0,
                "KVCache::restore_turboquant_prefix_layer_parts_for_row_on: 8-bit storage restores into its one empty row"
            );
            int8.restore_packed_parts_on(parts, cached_len, self.step, self.cap, target.into())?;
            self.offsets[0] = cached_len;
            return Ok(());
        }
        let tq = self.turboquant.as_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "KVCache::restore_turboquant_prefix_layer_parts_for_row_on: TurboQuant is not enabled"
            )
        })?;
        if self.paged.is_some() {
            anyhow::bail!(
                "KVCache::restore_turboquant_prefix_layer_parts_for_row_on: paged KV storage is not compatible with TurboQuant packed prefixes"
            );
        }
        tq.restore_packed_prefix_parts_for_row_on(parts, &mut self.offsets, row, cached_len, target)
    }

    pub fn restore_dense_prefix_layer_for_row_on(
        &mut self,
        k: &Array,
        v: &Array,
        row: usize,
        cached_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.int8.is_none(),
            "dense K/V access is not available for 8-bit storage"
        );
        self.restore_dense_prefix_segments_for_row_on(&[(k, v)], row, cached_len, target)
    }

    /// Restore a dense prefix stored as consecutive `[1, heads, len, dim]`
    /// K/V segments whose lengths sum to `cached_len`. Each segment is
    /// written at its own offset, so the prefix is never concatenated into a
    /// second full-length array first.
    pub fn restore_dense_prefix_segments_for_row_on(
        &mut self,
        segments: &[(&Array, &Array)],
        row: usize,
        cached_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.int8.is_none(),
            "dense K/V access is not available for 8-bit storage"
        );
        let target = target.into();
        self.clear_row_prefix_lineage(row);
        if row >= self.batch as usize {
            anyhow::bail!(
                "KVCache::restore_dense_prefix_segments_for_row_on: row {} >= batch {}",
                row,
                self.batch
            );
        }
        if self.paged.is_some() {
            anyhow::bail!(
                "KVCache::restore_dense_prefix_segments_for_row_on: dense prefix restore requires dense KV storage"
            );
        }
        if cached_len < 0 || cached_len > self.cap {
            anyhow::bail!(
                "KVCache::restore_dense_prefix_segments_for_row_on: cached_len {cached_len} outside [0, {}]",
                self.cap
            );
        }
        let mut segment_lens = Vec::with_capacity(segments.len());
        let mut total_len = 0_i32;
        for (k, v) in segments {
            let k_shape = k.shape();
            let k_shape = k_shape.as_slice();
            let v_shape = v.shape();
            let v_shape = v_shape.as_slice();
            let len = k_shape.get(2).copied().unwrap_or(-1);
            if len < 0 || k_shape != [1_i32, self.n_kv_heads, len, self.head_dim] {
                anyhow::bail!(
                    "KVCache::restore_dense_prefix_segments_for_row_on: K shape {:?} incompatible with [1,{},len,{}]",
                    k_shape,
                    self.n_kv_heads,
                    self.head_dim
                );
            }
            if v_shape != [1_i32, self.n_kv_heads, len, self.v_head_dim] {
                anyhow::bail!(
                    "KVCache::restore_dense_prefix_segments_for_row_on: V shape {:?} incompatible with [1,{},{len},{}]",
                    v_shape,
                    self.n_kv_heads,
                    self.v_head_dim
                );
            }
            if k.dtype() != self.dtype || v.dtype() != self.dtype {
                anyhow::bail!(
                    "KVCache::restore_dense_prefix_segments_for_row_on: dtype mismatch K={} V={} expected {}",
                    k.dtype(),
                    v.dtype(),
                    self.dtype
                );
            }
            total_len = total_len.checked_add(len).ok_or_else(|| {
                anyhow::anyhow!(
                    "KVCache::restore_dense_prefix_segments_for_row_on: segment lengths overflow"
                )
            })?;
            segment_lens.push(len);
        }
        // A windowed cache also takes a trailing run of the prefix, as a
        // windowed row exports it, and keeps all of that run: it starts at
        // the block boundary the next export of this row starts at or after,
        // which can lie before what the window alone needs. Of a whole
        // history it keeps no more than its window needs.
        let keep = (self.window > 0 && self.turboquant.is_none()).then(|| self.kept_before_write());
        let stored_from = cached_len - total_len;
        let complete =
            stored_from == 0 || (keep.is_some() && stored_from > 0 && total_len >= self.window - 1);
        if !complete {
            anyhow::bail!(
                "KVCache::restore_dense_prefix_segments_for_row_on: segment lengths sum to {total_len}, expected {cached_len}"
            );
        }
        let new_base = match keep {
            Some(_) if stored_from > 0 => stored_from,
            Some(keep) => (cached_len - keep).max(0),
            None => 0,
        };
        if let Some(tq) = &mut self.turboquant {
            let (k, v) = match segments {
                [(k, v)] => ((*k).clone(), (*v).clone()),
                _ => {
                    let keys: Vec<&Array> = segments.iter().map(|(k, _)| *k).collect();
                    let values: Vec<&Array> = segments.iter().map(|(_, v)| *v).collect();
                    (
                        concatenate_on(&keys, 2, target)?,
                        concatenate_on(&values, 2, target)?,
                    )
                }
            };
            tq.restore_dense_prefix_for_row_on(&k, &v, &mut self.offsets, row, cached_len, target)?;
            return Ok(());
        }
        let held = cached_len - new_base;
        if held > 0 {
            let current_capacity = self
                .keys
                .as_ref()
                .map(|a| a.shape().as_slice()[2])
                .unwrap_or(0);
            if held > current_capacity {
                let target_capacity =
                    ((held + self.step - 1) / self.step * self.step).min(self.cap);
                self.grow_to(target_capacity, target)?;
            }
            let mut keys_full = self.keys.take().expect("grow_to allocated keys");
            let mut values_full = self.values.take().expect("grow_to allocated values");
            // Absolute position of the next segment's first key.
            let mut position = stored_from;
            let mut written: Result<()> = Ok(());
            for ((k, v), len) in segments.iter().zip(segment_lens) {
                let skip = (new_base - position).clamp(0, len);
                let start = position + skip - new_base;
                let stop = position + len - new_base;
                position += len;
                if skip == len {
                    continue;
                }
                let trimmed = (skip > 0)
                    .then(|| -> Result<(Array, Array)> {
                        Ok((
                            slice_strided_on(
                                k,
                                [0_i32, 0, skip, 0],
                                [1_i32, self.n_kv_heads, len, self.head_dim],
                                [1_i32, 1, 1, 1],
                                target,
                            )?,
                            slice_strided_on(
                                v,
                                [0_i32, 0, skip, 0],
                                [1_i32, self.n_kv_heads, len, self.v_head_dim],
                                [1_i32, 1, 1, 1],
                                target,
                            )?,
                        ))
                    })
                    .transpose();
                let trimmed = match trimmed {
                    Ok(trimmed) => trimmed,
                    Err(error) => {
                        written = Err(error);
                        break;
                    }
                };
                let (k, v) = match &trimmed {
                    Some((k, v)) => (k, v),
                    None => (*k, *v),
                };
                let updated = slice_update_on(
                    &keys_full,
                    k,
                    [row as i32, 0, start, 0],
                    [row as i32 + 1, self.n_kv_heads, stop, self.head_dim],
                    [1_i32, 1, 1, 1],
                    target,
                )
                .and_then(|keys| {
                    slice_update_on(
                        &values_full,
                        v,
                        [row as i32, 0, start, 0],
                        [row as i32 + 1, self.n_kv_heads, stop, self.v_head_dim],
                        [1_i32, 1, 1, 1],
                        target,
                    )
                    .map(|values| (keys, values))
                });
                match updated {
                    Ok((keys, values)) => {
                        keys_full = keys;
                        values_full = values;
                    }
                    Err(error) => {
                        written = Err(error.into());
                        break;
                    }
                }
            }
            self.keys = Some(keys_full);
            self.values = Some(values_full);
            written?;
        }
        self.offsets[row] = cached_len;
        self.bases[row] = new_base;
        Ok(())
    }

    pub(crate) fn turboquant_pre_rotated_decode_query_signs(
        &self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
    ) -> Option<&Array> {
        let tq = self.turboquant.as_ref()?;
        if self.supports_turboquant_pre_rotated_decode_attention(
            queries,
            k,
            v,
            per_row_lens,
            mask_arr,
        ) {
            Some(tq.key_signs())
        } else {
            None
        }
    }

    /// Per-row write offsets (length == batch). Row `i`'s next K/V write
    /// lands at sequence position `offsets[i]`.
    pub fn offsets(&self) -> &[i32] {
        &self.offsets
    }

    pub fn cap(&self) -> i32 {
        self.cap
    }

    /// Raise `self.cap` to `new_cap` if larger; no-op otherwise. The
    /// physical K/V buffers are not reallocated here — they remain at
    /// their current capacity until the next `update_and_fetch` or
    /// `adopt_row_from` triggers `grow_to` against the new cap.
    ///
    /// B1-p2.3f: enables `Scheduler::admit_mid` to extend the main
    /// cache when a new row's `prompt_len + max_new_tokens` exceeds
    /// the initial batch's cap. Shrinking is intentionally not
    /// supported — existing rows may rely on the current cap.
    pub fn grow_cap(&mut self, new_cap: i32) {
        if new_cap > self.cap {
            self.cap = new_cap;
            if let Some(tq) = &mut self.turboquant {
                tq.grow_cap(new_cap);
            }
            if let Some(paged) = &mut self.paged {
                paged.grow_cap(new_cap);
            }
        }
    }

    /// Dtype used for the K/V buffer. Exposed so `adopt_row_from` can
    /// validate that `src` and `self` agree before slicing.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Reset every row's offset to 0; retains allocated buffers for reuse.
    pub fn reset(&mut self) {
        self.offsets.fill(0);
        self.bases.fill(0);
        self.clear_prefix_lineage();
        if let Some(tq) = &mut self.turboquant {
            tq.clear();
        }
        if let Some(paged) = &mut self.paged {
            paged.clear();
        }
    }

    /// Capture the current logical cache position. No K/V buffers are copied.
    pub fn snapshot(&self) -> KVCacheSnapshot {
        let restores_dense_storage =
            self.turboquant.is_none() && self.paged.is_none() && self.int8.is_none();
        KVCacheSnapshot {
            offsets: self.offsets.clone(),
            bases: self.bases.clone(),
            dense_keys: if restores_dense_storage {
                self.keys.clone()
            } else {
                None
            },
            dense_values: if restores_dense_storage {
                self.values.clone()
            } else {
                None
            },
            restores_dense_storage,
        }
    }

    /// Capture only logical offsets for an append-only transaction.
    ///
    /// Callers may use this checkpoint only when rollback truncates the
    /// newly appended suffix and never overwrites an existing prefix. A
    /// windowed cache ([`Self::with_window`]) can only go back to positions
    /// written since the checkpoint's last append. Unlike
    /// [`Self::snapshot`], this deliberately does not retain dense Array
    /// handles, allowing MLX to donate cache buffers during long-context
    /// speculative verification instead of copy-on-write duplicating them.
    pub fn append_snapshot(&self) -> KVCacheSnapshot {
        KVCacheSnapshot {
            offsets: self.offsets.clone(),
            bases: self.bases.clone(),
            dense_keys: None,
            dense_values: None,
            restores_dense_storage: false,
        }
    }

    pub(crate) fn commit_tree_rows(
        &mut self,
        base: i32,
        rows: &[i32],
        target: StreamOrDevice,
    ) -> Result<()> {
        let (keys, values) = self.gather_tree_rows(base, rows, target)?;
        // Encode the gathers now: they no longer reference the cache buffers,
        // so the write below updates them in place instead of copying both.
        mlx::transforms::async_eval(&[&keys, &values])?;
        self.write_tree_rows(base, &keys, &values, target)
    }

    /// The accepted path's K/V rows (`base + rows[i]`), for
    /// [`Self::write_tree_rows`] once they are encoded.
    pub(crate) fn gather_tree_rows(
        &self,
        base: i32,
        rows: &[i32],
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        anyhow::ensure!(
            self.batch == 1
                && self.turboquant.is_none()
                && self.paged.is_none()
                && self.int8.is_none()
                && self.window == 0,
            "flat tree requires dense B1 KV holding its whole history"
        );
        anyhow::ensure!(
            !rows.is_empty()
                && base >= 0
                && rows.iter().all(|&r| r >= 0 && base + r < self.offsets[0]),
            "invalid tree KV commit"
        );
        let indices = rows.iter().map(|&r| base + r).collect::<Vec<_>>();
        let indices: Array = (indices.as_slice(), &[indices.len() as i32][..]).try_into()?;
        let keys = mlx::ops::indexing::take_on(
            self.keys
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing tree keys"))?,
            &indices,
            2,
            target,
        )?;
        let values = mlx::ops::indexing::take_on(
            self.values
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing tree values"))?,
            &indices,
            2,
            target,
        )?;
        Ok((keys, values))
    }

    /// Keep only the accepted path: its gathered rows become positions
    /// `base..base + rows`.
    pub(crate) fn write_tree_rows(
        &mut self,
        base: i32,
        keys: &Array,
        values: &Array,
        target: StreamOrDevice,
    ) -> Result<()> {
        let rows = keys.shape().as_slice()[2];
        self.restore_offsets(&[base])?;
        self.update_and_fetch_on(keys, values, &[rows], target)?;
        Ok(())
    }

    /// Restore offsets and, for dense storage, the exact pre-verify K/V graph.
    ///
    /// Paged and TurboQuant backends retain their backend-owned data and use
    /// their offset rollback path.
    ///
    /// Each row's prefix record is cut to its restored offset. A dense
    /// snapshot also reverts K/V below that offset, so the records (which may
    /// have been set after the snapshot) are cleared instead.
    pub fn restore(&mut self, snapshot: &KVCacheSnapshot) -> Result<()> {
        if !snapshot.restores_dense_storage {
            return self.restore_offsets(snapshot.offsets());
        }
        anyhow::ensure!(
            self.turboquant.is_none() && self.paged.is_none() && self.int8.is_none(),
            "KVCache::restore: dense snapshot cannot restore into Paged, TurboQuant or 8-bit storage"
        );
        anyhow::ensure!(
            snapshot.bases.len() == self.bases.len(),
            "KVCache::restore: snapshot has {} rows, cache has {}",
            snapshot.bases.len(),
            self.bases.len()
        );
        // The snapshot's buffers go with the snapshot's bases; offsets are
        // checked against that pair.
        let keys = std::mem::replace(&mut self.keys, snapshot.dense_keys.clone());
        let values = std::mem::replace(&mut self.values, snapshot.dense_values.clone());
        let bases = std::mem::replace(&mut self.bases, snapshot.bases.clone());
        if let Err(error) = self.restore_offsets(snapshot.offsets()) {
            self.keys = keys;
            self.values = values;
            self.bases = bases;
            return Err(error);
        }
        self.clear_prefix_lineage();
        Ok(())
    }

    /// Set logical offsets directly. Intended for rollback/truncation to an
    /// accepted prefix. Does not clear or copy K/V buffers.
    pub fn restore_offsets(&mut self, offsets: &[i32]) -> Result<()> {
        if offsets.len() != self.batch as usize {
            anyhow::bail!(
                "KVCache::restore_offsets: offsets.len()={} != batch={}",
                offsets.len(),
                self.batch,
            );
        }
        for (i, &off) in offsets.iter().enumerate() {
            if off < 0 {
                anyhow::bail!("KVCache::restore_offsets: offsets[{i}] = {off} must be >= 0");
            }
            if off > self.cap {
                anyhow::bail!(
                    "KVCache::restore_offsets: offsets[{i}] = {off} > cap {}",
                    self.cap,
                );
            }
        }
        if let Some(paged) = &mut self.paged {
            let restored = paged.restore_offsets(&mut self.offsets, offsets);
            match &restored {
                Ok(()) => self.truncate_prefix_lineage_to_offsets(),
                Err(_) => self.clear_prefix_lineage(),
            }
            return restored;
        }
        // Storage holds each row from its base on. A windowed row that has
        // dropped keys can only go back to where its window is still whole.
        let mut max_off = 0_i32;
        for (i, &off) in offsets.iter().enumerate() {
            let base = if off == 0 { 0 } else { self.bases[i] };
            if base > 0 && off - (self.window - 1) < base {
                anyhow::bail!(
                    "KVCache::restore_offsets: offsets[{i}] = {off} needs keys before {base}, which the window of {} no longer holds",
                    self.window,
                );
            }
            max_off = max_off.max(off - base);
        }
        if max_off > 0 {
            let (key_cap, value_cap) = if let Some(tq) = &self.turboquant {
                let cap = tq.capacity();
                (cap, cap)
            } else if let Some(int8) = &self.int8 {
                let cap = int8.capacity();
                (cap, cap)
            } else {
                let key_cap = self
                    .keys
                    .as_ref()
                    .map(|a| a.shape().as_slice()[2])
                    .unwrap_or(0);
                let value_cap = self
                    .values
                    .as_ref()
                    .map(|a| a.shape().as_slice()[2])
                    .unwrap_or(0);
                (key_cap, value_cap)
            };
            if max_off > key_cap || max_off > value_cap {
                anyhow::bail!(
                    "KVCache::restore_offsets: max offset {max_off} exceeds allocated key/value capacity {key_cap}/{value_cap}",
                );
            }
        }
        self.offsets.clone_from_slice(offsets);
        for (base, &off) in self.bases.iter_mut().zip(offsets) {
            if off == 0 {
                *base = 0;
            }
        }
        self.truncate_prefix_lineage_to_offsets();
        Ok(())
    }

    /// Append `(k, v)` and return slices covering all cached tokens.
    pub fn update_and_fetch(
        &mut self,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
    ) -> Result<(Array, Array)> {
        self.update_and_fetch_on(k, v, per_row_lens, ())
    }

    pub fn update_and_fetch_for_attention(
        &mut self,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
    ) -> Result<(Array, Array)> {
        self.update_and_fetch_for_attention_on(k, v, per_row_lens, ())
    }

    pub fn update_and_fetch_for_attention_on(
        &mut self,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Array, Array)> {
        let target: StreamOrDevice = target.into();
        self.update_and_fetch_on(k, v, per_row_lens, target)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_on(
        &mut self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<Array>> {
        let target = target.into();
        if let Some(out) = self.try_update_and_attend_decode_on(
            queries,
            k,
            v,
            per_row_lens,
            scale,
            mask_arr,
            target,
        )? {
            return Ok(Some(out));
        }
        if let Some(out) = self.try_update_and_attend_multirow_on(
            queries,
            k,
            v,
            per_row_lens,
            scale,
            mask_arr,
            target,
        )? {
            return Ok(Some(out));
        }
        if self.paged.is_some()
            && self.supports_paged_prefill_attention(queries, k, v, per_row_lens, mask_arr)
        {
            let paged = match self.paged.as_mut() {
                Some(paged) => paged,
                None => unreachable!("paged cache presence checked before prefill dispatch"),
            };
            return Ok(Some(paged.update_and_attend_prefill_on(
                queries,
                k,
                v,
                &mut self.offsets,
                per_row_lens,
                scale,
                mask_arr,
                target,
            )?));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_decode(
        &mut self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
    ) -> Result<Option<Array>> {
        self.try_update_and_attend_decode_on(queries, k, v, per_row_lens, scale, mask_arr, ())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_decode_on(
        &mut self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<Array>> {
        self.try_update_and_attend_decode_window_on(
            queries,
            k,
            v,
            per_row_lens,
            scale,
            mask_arr,
            None,
            target,
        )
    }

    /// [`Self::try_update_and_attend_decode_on`] for a layer that attends to
    /// its last `window` positions only (`None`: to everything cached).
    ///
    /// The paged kernel reads the pages itself and never sees `mask_arr`, so
    /// a sliding-window layer has to state its window here: without it the
    /// layer would attend to the whole cache once that outgrows the window.
    /// Returns `None`, leaving the caller to its masked path, when the paged
    /// kernel cannot honour the window (hot/cold tiering).
    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_decode_window_on(
        &mut self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
        window: Option<i32>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<Array>> {
        Ok(self
            .try_update_and_attend_decode_with_view_on(
                queries,
                k,
                v,
                per_row_lens,
                scale,
                mask_arr,
                window,
                target,
            )?
            .map(|(out, _)| out))
    }

    /// [`Self::try_update_and_attend_decode_window_on`] that also returns,
    /// for the paged kernel, the view of the pages it read (see
    /// [`PagedKVCache::update_and_attend_decode_with_view_on`]).
    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_decode_with_view_on(
        &mut self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
        window: Option<i32>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<(Array, Option<PagedDecodeView>)>> {
        if self.paged.is_some()
            && self.supports_paged_decode_attention(queries, k, v, per_row_lens, mask_arr)
        {
            let paged = match self.paged.as_mut() {
                Some(paged) => paged,
                None => unreachable!("paged cache presence checked before decode dispatch"),
            };
            if window.is_some() && paged.has_hot_cold_tiering() {
                return Ok(None);
            }
            return Ok(Some(paged.update_and_attend_decode_with_view_on(
                queries,
                k,
                v,
                &mut self.offsets,
                per_row_lens,
                window,
                scale,
                target,
            )?));
        }

        if self.turboquant.is_none()
            || !self.supports_turboquant_decode_attention(queries, k, v, per_row_lens, mask_arr)
        {
            return Ok(None);
        }

        let target = target.into();
        let output_dtype = queries.dtype();
        let tq = self
            .turboquant
            .as_mut()
            .expect("checked turboquant is some");
        let out = tq.update_and_attend_decode_on(
            queries,
            k,
            v,
            &mut self.offsets,
            per_row_lens,
            scale,
            mask_arr,
            output_dtype,
            target,
        )?;
        Ok(Some((out, None)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_multirow_on(
        &mut self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<Array>> {
        if self.turboquant.is_none()
            || !self.supports_turboquant_multirow_attention(queries, k, v, per_row_lens, mask_arr)
        {
            return Ok(None);
        }

        let target = target.into();
        let output_dtype = queries.dtype();
        let tq = self
            .turboquant
            .as_mut()
            .expect("checked turboquant is some");
        Ok(Some(tq.update_and_attend_multirow_on(
            queries,
            k,
            v,
            &mut self.offsets,
            per_row_lens,
            scale,
            mask_arr,
            output_dtype,
            target,
        )?))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_update_and_attend_decode_pre_rotated_on(
        &mut self,
        q_rot: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        scale: f32,
        mask_arr: Option<&Array>,
        output_dtype: Dtype,
        target: impl Into<StreamOrDevice>,
    ) -> Result<Option<Array>> {
        if self.turboquant.is_none()
            || !self.supports_turboquant_pre_rotated_decode_attention_rotated(
                q_rot,
                k,
                v,
                per_row_lens,
                mask_arr,
                output_dtype,
            )
        {
            return Ok(None);
        }

        let target = target.into();
        let tq = self
            .turboquant
            .as_mut()
            .expect("checked turboquant is some");
        Ok(Some(tq.update_and_attend_decode_pre_rotated_on(
            q_rot,
            k,
            v,
            &mut self.offsets,
            per_row_lens,
            scale,
            mask_arr,
            output_dtype,
            target,
        )?))
    }

    /// Stream-targeted variant.
    pub fn update_and_fetch_on(
        &mut self,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Array, Array)> {
        let target: StreamOrDevice = target.into();
        if let Some(paged) = &mut self.paged {
            return paged.update_and_fetch_on(k, v, &mut self.offsets, per_row_lens, target);
        }
        if let Some(tq) = &mut self.turboquant {
            return tq.update_and_fetch_on(
                k,
                v,
                &mut self.offsets,
                per_row_lens,
                self.dtype,
                target,
            );
        }
        if let Some(int8) = &mut self.int8 {
            anyhow::ensure!(
                per_row_lens.len() == 1,
                "KVCache::update_and_fetch_on: 8-bit storage holds one row"
            );
            let len = per_row_lens[0];
            anyhow::ensure!(
                len >= 0 && len <= k.shape_at(2),
                "KVCache::update_and_fetch_on: per_row_lens[0] = {len} out of range"
            );
            let fetched = int8.update_and_fetch_on(
                k,
                v,
                self.offsets[0],
                len,
                self.step,
                self.cap,
                self.dtype,
                target,
            )?;
            self.offsets[0] += len;
            return Ok(fetched);
        }

        // Validate per_row_lens. (Spec §4.7 invariants 3-5.)
        if per_row_lens.len() != self.batch as usize {
            anyhow::bail!(
                "KVCache::update_and_fetch_on: per_row_lens.len()={} != batch={}",
                per_row_lens.len(),
                self.batch,
            );
        }
        let k_seq = k.shape().as_slice()[2];
        for (i, &n) in per_row_lens.iter().enumerate() {
            if n < 0 {
                anyhow::bail!("KVCache::update_and_fetch_on: per_row_lens[{i}] = {n} must be >= 0",);
            }
            if n > k_seq {
                anyhow::bail!(
                    "KVCache::update_and_fetch_on: per_row_lens[{i}] = {n} > k.shape()[2] = {k_seq}",
                );
            }
            let new_off = self.offsets[i] + n;
            if new_off > self.cap {
                anyhow::bail!(
                    "KVCache cap {} exceeded on row {i}: offset {} + new {} = {}",
                    self.cap,
                    self.offsets[i],
                    n,
                    new_off,
                );
            }
        }

        // All-zero fast path: every row skips its write. Return empty slices
        // along axis 2 without touching backing buffers (avoids a panic when
        // keys/values are not yet allocated).
        if per_row_lens.iter().all(|&n| n == 0) {
            let empty_k = Array::zeros_on(
                (self.batch, self.n_kv_heads, 0_i32, self.head_dim),
                self.dtype,
                target,
            )?;
            let empty_v = Array::zeros_on(
                (self.batch, self.n_kv_heads, 0_i32, self.v_head_dim),
                self.dtype,
                target,
            )?;
            return Ok((empty_k, empty_v));
        }

        // Compute the post-write extent across rows (the K dim of the
        // returned fetched slice), counted from each row's base.
        let extent_after = |cache: &Self| -> i32 {
            (0..cache.batch as usize)
                .map(|row| cache.held(row) + per_row_lens[row])
                .max()
                .unwrap_or(0)
        };
        let mut max_off_after = extent_after(self);

        // Ensure backing buffers reach max_off_after along axis 2.
        let current_capacity = self
            .keys
            .as_ref()
            .map(|a| a.shape().as_slice()[2])
            .unwrap_or(0);
        if max_off_after > current_capacity {
            if self.window > 0 {
                // Room for the window plus this write, and for at least a
                // window of single-token writes between two compactions.
                let widest = per_row_lens.iter().copied().max().unwrap_or(0);
                let limit = (self.kept_before_write() + widest.max(self.window) + 255) / 256 * 256;
                let limit = limit.min(self.cap);
                if max_off_after > limit {
                    self.drop_keys_before_window(target)?;
                    max_off_after = extent_after(self);
                }
                if max_off_after > current_capacity {
                    self.grow_to(limit.max(max_off_after), target)?;
                }
            } else {
                let target_capacity =
                    ((max_off_after + self.step - 1) / self.step * self.step).min(self.cap);
                self.grow_to(target_capacity, target)?;
            }
        }

        // Strategy A: per-row slice_update_on loop. Each row writes its own
        // [offsets[i]..offsets[i]+per_row_lens[i]] slab. Rows with
        // per_row_lens[i] == 0 skip the write entirely.
        self.write_per_row(k, v, per_row_lens, target)?;

        // Bump per-row offsets after the writes complete.
        for (o, &n) in self.offsets.iter_mut().zip(per_row_lens.iter()) {
            *o += n;
        }

        // Return slices covering [0..max_off_after] along axis 2, which for
        // a windowed cache starts at each row's base. Rows with
        // smaller per-row offsets have stale data at positions
        // [offsets[i]..max_off_after] — the caller is responsible for
        // masking those out (via build_per_row_decode_mask for decode, via
        // build_batch_attention_mask for prefill).
        let keys_full = self.keys.as_ref().expect("keys allocated");
        let values_full = self.values.as_ref().expect("values allocated");
        let k_slice = slice_strided_on(
            keys_full,
            [0_i32, 0, 0, 0],
            [self.batch, self.n_kv_heads, max_off_after, self.head_dim],
            [1_i32, 1, 1, 1],
            target,
        )?;
        let v_slice = slice_strided_on(
            values_full,
            [0_i32, 0, 0, 0],
            [self.batch, self.n_kv_heads, max_off_after, self.v_head_dim],
            [1_i32, 1, 1, 1],
            target,
        )?;
        Ok((k_slice, v_slice))
    }

    fn supports_paged_decode_attention(
        &self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        _mask_arr: Option<&Array>,
    ) -> bool {
        if self.v_head_dim != self.head_dim
            || per_row_lens.len() != self.batch as usize
            || !matches!(
                queries.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return false;
        }
        let q_shape = queries.shape();
        let q_dims = q_shape.as_slice();
        let k_shape = k.shape();
        let k_dims = k_shape.as_slice();
        let v_shape = v.shape();
        let v_dims = v_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            return false;
        }
        if q_dims[0] != self.batch
            || q_dims[2] != 1
            || q_dims[3] != self.head_dim
            || q_dims[1] % self.n_kv_heads != 0
        {
            return false;
        }
        if k_dims != [self.batch, self.n_kv_heads, 1, self.head_dim]
            || v_dims != [self.batch, self.n_kv_heads, 1, self.v_head_dim]
        {
            return false;
        }
        if per_row_lens.iter().any(|&n| n != 1) {
            return false;
        }
        let max_off_after = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .max()
            .unwrap_or(0);
        max_off_after <= self.cap
    }

    fn supports_paged_prefill_attention(
        &self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
    ) -> bool {
        if self.v_head_dim != self.head_dim
            || per_row_lens.len() != self.batch as usize
            || !matches!(
                queries.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return false;
        }
        let Some(paged) = self.paged.as_ref() else {
            return false;
        };
        let q_shape = queries.shape();
        let q_dims = q_shape.as_slice();
        let k_shape = k.shape();
        let k_dims = k_shape.as_slice();
        let v_shape = v.shape();
        let v_dims = v_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            return false;
        }
        if q_dims[0] != self.batch
            || q_dims[2] <= 1
            || q_dims[2] != k_dims[2]
            || q_dims[3] != self.head_dim
            || q_dims[1] % self.n_kv_heads != 0
        {
            return false;
        }
        if k_dims != [self.batch, self.n_kv_heads, q_dims[2], self.head_dim]
            || v_dims != [self.batch, self.n_kv_heads, q_dims[2], self.v_head_dim]
        {
            return false;
        }
        if per_row_lens.iter().any(|&n| n <= 0 || n > q_dims[2]) {
            return false;
        }
        let max_off_after = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .max()
            .unwrap_or(0);
        if max_off_after > self.cap
            || !paged.hot_cold_needs_streaming_after(&self.offsets, per_row_lens)
        {
            return false;
        }
        match mask_arr {
            Some(mask) => {
                let mask_shape = mask.shape();
                let mask_dims = mask_shape.as_slice();
                if mask_dims.len() != 4
                    || !(mask_dims[0] == 1 || mask_dims[0] == self.batch)
                    || !(mask_dims[1] == 1 || mask_dims[1] == q_dims[1])
                    || mask_dims[2] != q_dims[2]
                    || mask_dims[3] != max_off_after
                {
                    return false;
                }
            }
            None => {
                if per_row_lens.iter().any(|&n| n != q_dims[2]) {
                    return false;
                }
            }
        }
        true
    }

    fn supports_turboquant_decode_attention(
        &self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
    ) -> bool {
        if self.v_head_dim != self.head_dim
            || per_row_lens.len() != self.batch as usize
            || !matches!(
                queries.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return false;
        }
        let q_shape = queries.shape();
        let q_dims = q_shape.as_slice();
        let k_shape = k.shape();
        let k_dims = k_shape.as_slice();
        let v_shape = v.shape();
        let v_dims = v_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            return false;
        }
        if q_dims[0] != self.batch
            || q_dims[2] != 1
            || q_dims[3] != self.head_dim
            || q_dims[1] % self.n_kv_heads != 0
        {
            return false;
        }
        if k_dims != [self.batch, self.n_kv_heads, 1, self.head_dim]
            || v_dims != [self.batch, self.n_kv_heads, 1, self.v_head_dim]
        {
            return false;
        }
        if per_row_lens.iter().any(|&n| n != 1) {
            return false;
        }
        let max_off_after = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .max()
            .unwrap_or(0);
        if max_off_after > self.cap {
            return false;
        }
        let ragged = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .any(|off| off != max_off_after);
        if ragged && mask_arr.is_none() {
            return false;
        }
        if let Some(mask) = mask_arr {
            let mask_shape = mask.shape();
            let mask_dims = mask_shape.as_slice();
            if mask_dims.len() != 4
                || mask_dims[0] != self.batch
                || mask_dims[2] != 1
                || mask_dims[3] != max_off_after
                || !(mask_dims[1] == 1 || mask_dims[1] == q_dims[1])
            {
                return false;
            }
        }
        true
    }

    fn supports_turboquant_multirow_attention(
        &self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
    ) -> bool {
        if self.v_head_dim != self.head_dim
            || self.head_dim < 32
            || self.head_dim % 32 != 0
            || per_row_lens.len() != self.batch as usize
            || !matches!(
                queries.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return false;
        }
        let q_shape = queries.shape();
        let q_dims = q_shape.as_slice();
        let k_shape = k.shape();
        let k_dims = k_shape.as_slice();
        let v_shape = v.shape();
        let v_dims = v_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            return false;
        }
        let q_rows = q_dims[2];
        if q_dims[0] != self.batch
            || !(2..=mlx::fast::TURBOQUANT_MULTIROW_MAX_QUERY_ROWS).contains(&q_rows)
            || q_dims[3] != self.head_dim
            || q_dims[1] % self.n_kv_heads != 0
            || q_dims[1] / self.n_kv_heads > 32
        {
            return false;
        }
        if k_dims != [self.batch, self.n_kv_heads, q_rows, self.head_dim]
            || v_dims != [self.batch, self.n_kv_heads, q_rows, self.v_head_dim]
            || per_row_lens.iter().any(|&n| n <= 0 || n > q_rows)
        {
            return false;
        }
        let max_off_after = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .max()
            .unwrap_or(0);
        if max_off_after > self.cap || max_off_after <= mlx::fast::TURBOQUANT_MULTIROW_MIN_SEQ_LEN {
            return false;
        }
        if let Some(mask) = mask_arr {
            let mask_shape = mask.shape();
            let mask_dims = mask_shape.as_slice();
            if mask_dims.len() != 4
                || mask_dims[0] != self.batch
                || !(mask_dims[2] == 1 || mask_dims[2] == q_rows)
                || mask_dims[3] != max_off_after
                || !(mask_dims[1] == 1 || mask_dims[1] == q_dims[1])
            {
                return false;
            }
        }
        true
    }

    fn supports_turboquant_pre_rotated_decode_attention(
        &self,
        queries: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
    ) -> bool {
        if self.v_head_dim != self.head_dim
            || per_row_lens.len() != self.batch as usize
            || !matches!(
                queries.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return false;
        }
        let q_shape = queries.shape();
        let q_dims = q_shape.as_slice();
        let k_shape = k.shape();
        let k_dims = k_shape.as_slice();
        let v_shape = v.shape();
        let v_dims = v_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
            return false;
        }
        if q_dims[0] != self.batch
            || q_dims[2] != 1
            || q_dims[3] != self.head_dim
            || q_dims[1] % self.n_kv_heads != 0
        {
            return false;
        }
        self.supports_turboquant_pre_rotated_decode_common(
            q_dims[1],
            k_dims,
            v_dims,
            per_row_lens,
            mask_arr,
        )
    }

    fn supports_turboquant_pre_rotated_decode_attention_rotated(
        &self,
        q_rot: &Array,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
        output_dtype: Dtype,
    ) -> bool {
        if self.v_head_dim != self.head_dim
            || per_row_lens.len() != self.batch as usize
            || q_rot.dtype() != Dtype::Float32
            || !matches!(
                output_dtype,
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            )
        {
            return false;
        }
        let q_shape = q_rot.shape();
        let q_dims = q_shape.as_slice();
        let k_shape = k.shape();
        let k_dims = k_shape.as_slice();
        let v_shape = v.shape();
        let v_dims = v_shape.as_slice();
        if q_dims.len() != 3 || k_dims.len() != 4 || v_dims.len() != 4 {
            return false;
        }
        if q_dims[0] != self.batch || q_dims[2] != self.head_dim || q_dims[1] % self.n_kv_heads != 0
        {
            return false;
        }
        self.supports_turboquant_pre_rotated_decode_common(
            q_dims[1],
            k_dims,
            v_dims,
            per_row_lens,
            mask_arr,
        )
    }

    fn supports_turboquant_pre_rotated_decode_common(
        &self,
        q_heads: i32,
        k_dims: &[i32],
        v_dims: &[i32],
        per_row_lens: &[i32],
        mask_arr: Option<&Array>,
    ) -> bool {
        if k_dims != [self.batch, self.n_kv_heads, 1, self.head_dim]
            || v_dims != [self.batch, self.n_kv_heads, 1, self.v_head_dim]
        {
            return false;
        }
        if per_row_lens.iter().any(|&n| n != 1) {
            return false;
        }
        let max_off_after = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .max()
            .unwrap_or(0);
        if max_off_after > self.cap
            || max_off_after < mlx::fast::TURBOQUANT_PARALLEL_DECODE_SEQ_THRESHOLD
        {
            return false;
        }
        let ragged = self
            .offsets
            .iter()
            .zip(per_row_lens.iter())
            .map(|(o, n)| o + n)
            .any(|off| off != max_off_after);
        if ragged && mask_arr.is_none() {
            return false;
        }
        if let Some(mask) = mask_arr {
            let mask_shape = mask.shape();
            let mask_dims = mask_shape.as_slice();
            if mask_dims.len() != 4
                || mask_dims[0] != self.batch
                || mask_dims[2] != 1
                || mask_dims[3] != max_off_after
                || !(mask_dims[1] == 1 || mask_dims[1] == q_heads)
            {
                return false;
            }
        }
        true
    }

    /// Copy a single row's cache state from `src` into `self` at
    /// `dst_row`. The destination slot's K/V at positions
    /// `[0..src.offsets[src_row]]` is overwritten; positions beyond
    /// (stale or unallocated) are not touched. `self.offsets[dst_row]`
    /// is set to `src.offsets[src_row]`.
    ///
    /// Requires matching n_kv_heads / head_dim / v_head_dim / dtype.
    /// src and self may have different batch sizes (typical usage:
    /// src.batch = 1, self.batch = b_max).
    ///
    /// Errors on shape/dtype mismatch, dst_row >= self.batch,
    /// `src_row >= src.batch`, or `src.offsets[src_row] > self.cap`.
    ///
    /// On success `dst_row` takes `src_row`'s prefix record; on failure its
    /// record is cleared (the row may be partly overwritten).
    pub fn adopt_row_from(&mut self, src: &KVCache, dst_row: usize, src_row: usize) -> Result<()> {
        self.clear_row_prefix_lineage(dst_row);
        self.adopt_row_from_inner(src, dst_row, src_row)?;
        if let Some(slot) = self.prefix_lineage.get_mut(dst_row) {
            *slot = src.prefix_lineage(src_row).cloned();
        }
        Ok(())
    }

    fn adopt_row_from_inner(
        &mut self,
        src: &KVCache,
        dst_row: usize,
        src_row: usize,
    ) -> Result<()> {
        if let (None, Some(packed)) = (&self.int8, &src.int8) {
            // A dense batch adopts a one-row 8-bit cache's history dequantized.
            let mut dense = KVCache::new(
                1,
                src.n_kv_heads,
                src.head_dim,
                src.v_head_dim,
                src.dtype,
                src.cap,
            );
            let len = src.offsets[0];
            if len > 0 {
                let (k, v) = packed.dequantized_on(len, src.dtype, StreamOrDevice::default())?;
                dense.update_and_fetch(&k, &v, &[len])?;
            }
            return self.adopt_row_from_inner(&dense, dst_row, 0);
        }
        if let (Some(_), None) = (&self.int8, &src.int8) {
            // A one-row 8-bit cache takes a dense row's history quantized, as
            // if that history had been written to it (a batch shrinking to
            // one row hands its survivor over this way).
            anyhow::ensure!(
                self.batch == 1 && dst_row == 0,
                "KVCache::adopt_row_from: 8-bit storage holds one row"
            );
            let mut dense = KVCache::new(
                1,
                self.n_kv_heads,
                self.head_dim,
                self.v_head_dim,
                self.dtype,
                self.cap,
            )
            .with_step(self.step);
            dense.adopt_row_from_inner(src, 0, src_row)?;
            let len = dense.offsets[0];
            let mut packed =
                super::int8_kv::Int8KvStorage::new(self.n_kv_heads, self.head_dim, self.v_head_dim);
            if len > 0 {
                let (keys, values) = dense
                    .keys
                    .as_ref()
                    .zip(dense.values.as_ref())
                    .expect("a dense row with history has keys and values");
                let k = slice_strided_on(
                    keys,
                    [0, 0, 0, 0],
                    [1, self.n_kv_heads, len, self.head_dim],
                    [1_i32, 1, 1, 1],
                    (),
                )?;
                let v = slice_strided_on(
                    values,
                    [0, 0, 0, 0],
                    [1, self.n_kv_heads, len, self.v_head_dim],
                    [1_i32, 1, 1, 1],
                    (),
                )?;
                packed.update_and_fetch_on(
                    &k,
                    &v,
                    0,
                    len,
                    self.step,
                    self.cap,
                    self.dtype,
                    StreamOrDevice::default(),
                )?;
            }
            self.int8 = Some(Box::new(packed));
            self.offsets[0] = len;
            return Ok(());
        }
        if self.int8.is_some() || src.int8.is_some() {
            // One-row 8-bit caches hand over their buffers whole.
            anyhow::ensure!(
                self.int8.is_some()
                    && src.int8.is_some()
                    && self.batch == 1
                    && src.batch == 1
                    && dst_row == 0
                    && src_row == 0
                    && self.n_kv_heads == src.n_kv_heads
                    && self.head_dim == src.head_dim
                    && self.v_head_dim == src.v_head_dim
                    && src.offsets[0] <= self.cap,
                "KVCache::adopt_row_from: 8-bit storage adopts only a matching one-row 8-bit cache"
            );
            self.int8 = src.int8.clone();
            self.offsets[0] = src.offsets[0];
            return Ok(());
        }
        if self.n_kv_heads != src.n_kv_heads
            || self.head_dim != src.head_dim
            || self.v_head_dim != src.v_head_dim
            || self.dtype != src.dtype
        {
            anyhow::bail!(
                "KVCache::adopt_row_from: shape/dtype mismatch (self={}/{}/{}/{:?}, src={}/{}/{}/{:?})",
                self.n_kv_heads, self.head_dim, self.v_head_dim, self.dtype,
                src.n_kv_heads, src.head_dim, src.v_head_dim, src.dtype,
            );
        }
        if dst_row >= self.batch as usize {
            anyhow::bail!(
                "KVCache::adopt_row_from: dst_row {} >= self.batch {}",
                dst_row,
                self.batch,
            );
        }
        if src_row >= src.batch as usize {
            anyhow::bail!(
                "KVCache::adopt_row_from: src_row {} >= src.batch {}",
                src_row,
                src.batch,
            );
        }
        let src_off = src.offsets[src_row];
        if src_off > self.cap {
            anyhow::bail!(
                "KVCache::adopt_row_from: src.offsets[{}] = {} > self.cap {}",
                src_row,
                src_off,
                self.cap,
            );
        }

        match (&mut self.paged, &src.paged) {
            (Some(dst_paged), Some(src_paged)) => {
                dst_paged.adopt_row_from_on(
                    src_paged,
                    &mut self.offsets,
                    &src.offsets,
                    dst_row,
                    src_row,
                    (),
                )?;
                return Ok(());
            }
            (Some(_), None) | (None, Some(_)) => {
                anyhow::bail!("KVCache::adopt_row_from: paged cache kind mismatch");
            }
            (None, None) => {}
        }

        let dst_offsets = self.offsets.clone();
        match (&mut self.turboquant, &src.turboquant) {
            (Some(dst_tq), Some(src_tq)) => {
                dst_tq.adopt_row_from(src_tq, &dst_offsets, dst_row, src_row, src_off)?;
                self.offsets[dst_row] = src_off;
                return Ok(());
            }
            (Some(_), None) | (None, Some(_)) => {
                anyhow::bail!("KVCache::adopt_row_from: TurboQuant cache kind mismatch");
            }
            (None, None) => {}
        }

        // A windowed destination takes only what its window needs; a full
        // one needs the source's whole history.
        let src_base = src.bases[src_row];
        let dst_base = if self.window > 0 {
            src_base.max(src_off - self.kept_before_write())
        } else if src_base > 0 {
            anyhow::bail!(
                "KVCache::adopt_row_from: src row {src_row} holds keys from {src_base} on, but the destination keeps the whole history"
            );
        } else {
            0
        };
        let held = src_off - dst_base;
        let skip = dst_base - src_base;
        if held > 0 {
            // Ensure self.keys / values are allocated up to `held`.
            let current_capacity = self
                .keys
                .as_ref()
                .map(|a| a.shape().as_slice()[2])
                .unwrap_or(0);
            if held > current_capacity {
                let target_capacity =
                    ((held + self.step - 1) / self.step * self.step).min(self.cap);
                self.grow_to(target_capacity, ().into())?;
            }

            let src_keys = src.keys.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "KVCache::adopt_row_from: src has offset {} but keys are unallocated",
                    src_off
                )
            })?;
            let src_values = src.values.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "KVCache::adopt_row_from: src has offset {} but values are unallocated",
                    src_off
                )
            })?;

            // Slice src[src_row, :, skip..skip + held, :].
            let k_slice = slice_strided_on(
                src_keys,
                [src_row as i32, 0, skip, 0],
                [
                    src_row as i32 + 1,
                    self.n_kv_heads,
                    skip + held,
                    self.head_dim,
                ],
                [1_i32, 1, 1, 1],
                (),
            )?;
            let v_slice = slice_strided_on(
                src_values,
                [src_row as i32, 0, skip, 0],
                [
                    src_row as i32 + 1,
                    self.n_kv_heads,
                    skip + held,
                    self.v_head_dim,
                ],
                [1_i32, 1, 1, 1],
                (),
            )?;

            // Write into self[dst_row, :, 0..held, :].
            let keys_full = self.keys.as_ref().expect("grow_to allocated keys");
            let values_full = self.values.as_ref().expect("grow_to allocated values");
            let new_keys = slice_update_on(
                keys_full,
                &k_slice,
                [dst_row as i32, 0, 0, 0],
                [dst_row as i32 + 1, self.n_kv_heads, held, self.head_dim],
                [1_i32, 1, 1, 1],
                (),
            )?;
            let new_values = slice_update_on(
                values_full,
                &v_slice,
                [dst_row as i32, 0, 0, 0],
                [dst_row as i32 + 1, self.n_kv_heads, held, self.v_head_dim],
                [1_i32, 1, 1, 1],
                (),
            )?;
            self.keys = Some(new_keys);
            self.values = Some(new_values);
        }

        self.offsets[dst_row] = src_off;
        self.bases[dst_row] = dst_base;
        Ok(())
    }

    /// Move every row's base up to the oldest key its window still reaches
    /// and shift what remains to the front, in order.
    fn drop_keys_before_window(&mut self, target: StreamOrDevice) -> Result<()> {
        let keep = self.kept_before_write();
        let new_bases: Vec<i32> = self
            .offsets
            .iter()
            .zip(&self.bases)
            .map(|(&off, &base)| base.max(off - keep))
            .collect();
        if new_bases == self.bases {
            return Ok(());
        }
        let (Some(keys), Some(values)) = (&self.keys, &self.values) else {
            return Ok(());
        };
        let shift = |old: &Array, dim: i32| -> Result<Array> {
            let capacity = old.shape().as_slice()[2];
            let mut rows = Vec::with_capacity(self.batch as usize);
            for (row, &new_base) in new_bases.iter().enumerate() {
                let skip = new_base - self.bases[row];
                let held = self.offsets[row] - new_base;
                let kept = slice_strided_on(
                    old,
                    [row as i32, 0, skip, 0],
                    [row as i32 + 1, self.n_kv_heads, skip + held, dim],
                    [1_i32, 1, 1, 1],
                    target,
                )?;
                let tail = Array::zeros_on(
                    (1_i32, self.n_kv_heads, capacity - held, dim),
                    self.dtype,
                    target,
                )?;
                rows.push(concatenate_on(&[&kept, &tail], 2, target)?);
            }
            match rows.as_slice() {
                [row] => Ok(row.clone()),
                rows => Ok(concatenate_on(&rows.iter().collect::<Vec<_>>(), 0, target)?),
            }
        };
        let new_keys = shift(keys, self.head_dim)?;
        let new_values = shift(values, self.v_head_dim)?;
        self.keys = Some(new_keys);
        self.values = Some(new_values);
        // A row's prefix record stays: what the row still holds came from
        // the segments it names, and a save checks the row holds a range
        // before copying it again.
        self.bases = new_bases;
        Ok(())
    }

    /// Grow underlying K/V buffers to `new_capacity` along axis 2 (sequence
    /// dimension). Old contents are preserved at `[..., 0..max_offset, ...]`.
    fn grow_to(&mut self, new_capacity: i32, target: StreamOrDevice) -> Result<()> {
        // Preservation watermark: keep [..max_offset] of existing data so
        // every row's previously-written content survives the grow. Rows
        // with smaller offsets still have valid data in their slab below
        // their offset; rows above their offset are zero (post-allocation)
        // or stale (post-shrink) — caller-mask handles both.
        let max_off: i32 = (0..self.batch as usize)
            .map(|row| self.held(row))
            .max()
            .unwrap_or(0);

        let new_k = match (&self.keys, max_off) {
            (None, _) | (Some(_), 0) => Array::zeros_on(
                (self.batch, self.n_kv_heads, new_capacity, self.head_dim),
                self.dtype,
                target,
            )?,
            (Some(old), _) => {
                let old_kept = slice_strided_on(
                    old,
                    [0_i32, 0, 0, 0],
                    [self.batch, self.n_kv_heads, max_off, self.head_dim],
                    [1_i32, 1, 1, 1],
                    target,
                )?;
                let tail = Array::zeros_on(
                    (
                        self.batch,
                        self.n_kv_heads,
                        new_capacity - max_off,
                        self.head_dim,
                    ),
                    self.dtype,
                    target,
                )?;
                concatenate_on(&[&old_kept, &tail], 2, target)?
            }
        };
        let new_v = match (&self.values, max_off) {
            (None, _) | (Some(_), 0) => Array::zeros_on(
                (self.batch, self.n_kv_heads, new_capacity, self.v_head_dim),
                self.dtype,
                target,
            )?,
            (Some(old), _) => {
                let old_kept = slice_strided_on(
                    old,
                    [0_i32, 0, 0, 0],
                    [self.batch, self.n_kv_heads, max_off, self.v_head_dim],
                    [1_i32, 1, 1, 1],
                    target,
                )?;
                let tail = Array::zeros_on(
                    (
                        self.batch,
                        self.n_kv_heads,
                        new_capacity - max_off,
                        self.v_head_dim,
                    ),
                    self.dtype,
                    target,
                )?;
                concatenate_on(&[&old_kept, &tail], 2, target)?
            }
        };
        self.keys = Some(new_k);
        self.values = Some(new_v);
        Ok(())
    }

    /// Strategy A: per-row K/V write via a B-loop of `slice_update_on`
    /// calls. Each row `i` writes the leading `per_row_lens[i]` columns of
    /// `k[i, :, :, :]` to `keys[i, :, offsets[i]..offsets[i]+per_row_lens[i], :]`.
    /// Rows with `per_row_lens[i] == 0` skip the call (no GPU dispatch).
    fn write_per_row(
        &mut self,
        k: &Array,
        v: &Array,
        per_row_lens: &[i32],
        target: StreamOrDevice,
    ) -> Result<()> {
        let k_seq = k.shape().as_slice()[2];
        if self.batch == 1 && per_row_lens.len() == 1 && per_row_lens[0] == k_seq {
            let n = per_row_lens[0];
            if n == 0 {
                return Ok(());
            }
            let off = self.held(0);
            let end = off + n;
            let keys_full = self.keys.as_ref().expect("keys allocated by grow_to");
            let values_full = self.values.as_ref().expect("values allocated by grow_to");
            let new_keys = slice_update_on(
                keys_full,
                k,
                [0_i32, 0, off, 0],
                [1_i32, self.n_kv_heads, end, self.head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            let new_values = slice_update_on(
                values_full,
                v,
                [0_i32, 0, off, 0],
                [1_i32, self.n_kv_heads, end, self.v_head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            self.keys = Some(new_keys);
            self.values = Some(new_values);
            return Ok(());
        }

        for (i_usize, &n) in per_row_lens.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let i = i_usize as i32;
            let off_i = self.held(i_usize);
            let end_i = off_i + n;

            // Slice the row's K/V leading-n along axis 2 (the K shape is
            // [batch, n_kv_heads, S_max, head_dim], so we take rows i:i+1
            // and seq 0:n).
            let k_row = slice_strided_on(
                k,
                [i, 0, 0, 0],
                [i + 1, self.n_kv_heads, n, self.head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            let v_row = slice_strided_on(
                v,
                [i, 0, 0, 0],
                [i + 1, self.n_kv_heads, n, self.v_head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;

            // Write the row's leading-n slab at [i, :, off_i..end_i, :] in
            // the full keys/values buffer.
            let keys_full = self.keys.as_ref().expect("keys allocated by grow_to");
            let values_full = self.values.as_ref().expect("values allocated by grow_to");
            let new_keys = slice_update_on(
                keys_full,
                &k_row,
                [i, 0, off_i, 0],
                [i + 1, self.n_kv_heads, end_i, self.head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            let new_values = slice_update_on(
                values_full,
                &v_row,
                [i, 0, off_i, 0],
                [i + 1, self.n_kv_heads, end_i, self.v_head_dim],
                [1_i32, 1, 1, 1],
                target,
            )?;
            self.keys = Some(new_keys);
            self.values = Some(new_values);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wht_inplace(x: &mut [f32]) {
        let n = x.len();
        let mut h = 1;
        while h < n {
            let mut i = 0;
            while i < n {
                for j in i..i + h {
                    let a = x[j];
                    let b = x[j + h];
                    x[j] = a + b;
                    x[j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }

        let scale = 1.0 / (n as f32).sqrt();
        for value in x {
            *value *= scale;
        }
    }

    fn reference_query_turbo_rotate(input: &[f32], head_dim: usize, signs: &[f32]) -> Vec<f32> {
        let vector_count = input.len() / head_dim;
        let mut out = vec![0.0_f32; input.len()];
        for vec_idx in 0..vector_count {
            let start = vec_idx * head_dim;
            let mut values: Vec<f32> = input[start..start + head_dim]
                .iter()
                .zip(signs.iter())
                .map(|(&x, &sign)| x * sign)
                .collect();
            wht_inplace(&mut values);
            out[start..start + head_dim].copy_from_slice(&values);
        }
        out
    }

    fn make_cache_b(batch: i32, cap: i32) -> KVCache {
        KVCache::new(batch, 4, 256, 256, Dtype::Float32, cap)
    }

    fn make_kv_b(batch: i32, seq: i32) -> (Array, Array) {
        let total = (batch * 4 * seq * 256) as usize;
        let k_data: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let v_data: Vec<f32> = (0..total).map(|i| (i as f32) * 10.0).collect();
        let k: Array = (&k_data[..], (batch, 4, seq, 256)).try_into().unwrap();
        let v: Array = (&v_data[..], (batch, 4, seq, 256)).try_into().unwrap();
        (k, v)
    }

    #[test]
    fn kvcache_per_row_offsets_initial_zero() {
        let c = make_cache_b(2, 1024);
        assert_eq!(c.offsets(), &[0, 0]);
        assert_eq!(c.cap(), 1024);
    }

    #[test]
    fn kvcache_per_row_write_uniform_lens() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        let (kf, vf) = c.update_and_fetch(&k, &v, &[8, 8]).expect("update uniform");
        assert_eq!(c.offsets(), &[8, 8]);
        assert_eq!(kf.shape().as_slice(), &[2, 4, 8, 256]);
        assert_eq!(vf.shape().as_slice(), &[2, 4, 8, 256]);
    }

    #[test]
    fn kvcache_per_row_write_mixed_lens() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        // Row 0 writes 4 tokens, row 1 writes 8 tokens. Returned slices have
        // K dim = max(offsets_after) = 8; row 0 positions 4..8 are stale.
        let (kf, _vf) = c.update_and_fetch(&k, &v, &[4, 8]).expect("update mixed");
        assert_eq!(c.offsets(), &[4, 8]);
        assert_eq!(kf.shape().as_slice(), &[2, 4, 8, 256]);
    }

    #[test]
    fn kvcache_per_row_zero_len_skips_row() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        let (_kf, _vf) = c.update_and_fetch(&k, &v, &[0, 8]).expect("update zero");
        assert_eq!(c.offsets(), &[0, 8], "row 0 unchanged, row 1 advanced");
    }

    #[test]
    fn kvcache_all_zero_lens_on_fresh_cache_returns_empty_slices() {
        // Regression: previously panicked with "keys allocated" because the
        // grow check skipped allocation when max_off_after == 0 and the
        // post-write fetch unwrapped a None keys buffer.
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        let (kf, vf) = c
            .update_and_fetch(&k, &v, &[0, 0])
            .expect("all-zero update should not panic");
        assert_eq!(c.offsets(), &[0, 0]);
        assert_eq!(kf.shape().as_slice(), &[2, 4, 0, 256]);
        assert_eq!(vf.shape().as_slice(), &[2, 4, 0, 256]);
    }

    #[test]
    fn kvcache_reset_clears_all_offsets() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        c.update_and_fetch(&k, &v, &[8, 8]).unwrap();
        assert_eq!(c.offsets(), &[8, 8]);
        c.reset();
        assert_eq!(c.offsets(), &[0, 0]);
    }

    #[test]
    fn kvcache_snapshot_restores_dense_storage_and_offsets() {
        let mut c = make_cache_b(2, 1024);
        let (k1, v1) = make_kv_b(2, 8);
        c.update_and_fetch(&k1, &v1, &[4, 8]).unwrap();
        let snapshot = c.snapshot();
        assert_eq!(snapshot.offsets(), &[4, 8]);
        let before = c
            .dense_prefix_layer_for_row_on(0, ())
            .expect("snapshot prefix")
            .0
            .to_vec::<f32>()
            .expect("snapshot prefix values");

        c.restore_offsets(&[0, 0]).expect("rewind for overwrite");
        let total = 2 * 4 * 8 * 256;
        let overwrite_k = vec![-1.0_f32; total];
        let overwrite_v = vec![-2.0_f32; total];
        let overwrite_k: Array = (&overwrite_k[..], (2_i32, 4_i32, 8_i32, 256_i32))
            .try_into()
            .unwrap();
        let overwrite_v: Array = (&overwrite_v[..], (2_i32, 4_i32, 8_i32, 256_i32))
            .try_into()
            .unwrap();
        c.update_and_fetch(&overwrite_k, &overwrite_v, &[4, 8])
            .expect("overwrite cached prefix");

        c.restore(&snapshot).expect("restore snapshot");
        assert_eq!(c.offsets(), &[4, 8]);
        let restored = c
            .dense_prefix_layer_for_row_on(0, ())
            .expect("restored prefix")
            .0
            .to_vec::<f32>()
            .expect("restored prefix values");
        assert_eq!(restored, before);

        c.restore_offsets(&[5, 9]).expect("restore accepted prefix");
        assert_eq!(c.offsets(), &[5, 9]);
    }

    #[test]
    fn kvcache_append_snapshot_restores_only_offsets() {
        let mut c = make_cache_b(2, 16);
        let (initial_k, initial_v) = make_kv_b(2, 4);
        c.update_and_fetch(&initial_k, &initial_v, &[4, 4])
            .expect("initial append");
        let snapshot = c.append_snapshot();

        let total = 2 * 4 * 2 * 256;
        let appended_k = vec![7.0_f32; total];
        let appended_v = vec![8.0_f32; total];
        let appended_k: Array = (&appended_k[..], (2_i32, 4_i32, 2_i32, 256_i32))
            .try_into()
            .unwrap();
        let appended_v: Array = (&appended_v[..], (2_i32, 4_i32, 2_i32, 256_i32))
            .try_into()
            .unwrap();
        c.update_and_fetch(&appended_k, &appended_v, &[2, 2])
            .expect("speculative append");
        assert_eq!(c.offsets(), &[6, 6]);

        c.restore(&snapshot).expect("restore append snapshot");
        assert_eq!(c.offsets(), &[4, 4]);
        c.restore_offsets(&[6, 6])
            .expect("re-expose accepted append");
        let appended = c
            .dense_prefix_layer_for_row_on(0, ())
            .expect("accepted append prefix")
            .0
            .to_vec::<f32>()
            .expect("accepted append values");
        for head in 0..4 {
            let start = (head * 6 + 4) * 256;
            assert!(appended[start..start + 2 * 256]
                .iter()
                .all(|&value| value == 7.0));
        }
    }

    #[test]
    fn kvcache_restore_offsets_validates_shape_and_capacity() {
        let mut c = make_cache_b(2, 16);
        let (k, v) = make_kv_b(2, 4);
        c.update_and_fetch(&k, &v, &[4, 4]).unwrap();

        let bad_len = c.restore_offsets(&[1, 1, 1]);
        assert!(bad_len.is_err());

        let beyond_cap = c.restore_offsets(&[17, 0]);
        assert!(beyond_cap.is_err());

        let mut c_large = make_cache_b(2, 1024);
        let (k2, v2) = make_kv_b(2, 4);
        c_large.update_and_fetch(&k2, &v2, &[4, 4]).unwrap();
        let beyond_allocated = c_large.restore_offsets(&[300, 0]);
        assert!(beyond_allocated.is_err());
    }

    #[test]
    fn kvcache_per_row_lens_len_mismatch_returns_err() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        let r = c.update_and_fetch(&k, &v, &[8, 8, 8]);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(
            msg.contains("per_row_lens.len()"),
            "msg should mention per_row_lens.len(); got: {msg}"
        );
    }

    #[test]
    fn kvcache_per_row_lens_negative_returns_err() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        let r = c.update_and_fetch(&k, &v, &[-1, 8]);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains(">= 0"), "msg should mention >= 0; got: {msg}");
    }

    #[test]
    fn kvcache_per_row_lens_exceeds_k_returns_err() {
        let mut c = make_cache_b(2, 1024);
        let (k, v) = make_kv_b(2, 8);
        let r = c.update_and_fetch(&k, &v, &[9, 8]); // 9 > k.shape()[2] == 8
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(
            msg.contains("k.shape()") || msg.contains("seq"),
            "msg should mention k seq dim; got: {msg}"
        );
    }

    #[test]
    fn kvcache_per_row_cap_exceeded_returns_err() {
        let mut c = make_cache_b(2, 10);
        let (k1, v1) = make_kv_b(2, 8);
        c.update_and_fetch(&k1, &v1, &[8, 8]).unwrap();
        let (k2, v2) = make_kv_b(2, 5);
        let r = c.update_and_fetch(&k2, &v2, &[5, 5]); // 8+5=13 > cap=10
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains("cap"), "msg should mention cap; got: {msg}");
    }

    #[test]
    fn with_step_overrides_default() {
        let _ = KVCache::new(1, 4, 256, 256, Dtype::Float32, 4096).with_step(512);
    }

    #[test]
    fn kvcache_grow_cap_extends_and_allows_writes_beyond_initial_cap() {
        // Initial cap=8 — after writing 4 tokens, a second 6-token write
        // would exceed cap. grow_cap(64) lifts the limit so the second
        // write succeeds + post-grow capacity reflects the new cap.
        let mut c = make_cache_b(2, 8);
        let (k1, v1) = make_kv_b(2, 4);
        c.update_and_fetch(&k1, &v1, &[4, 4]).expect("write 1");
        assert_eq!(c.cap(), 8);

        c.grow_cap(64);
        assert_eq!(c.cap(), 64);

        let (k2, v2) = make_kv_b(2, 6);
        // 4+6=10 > old cap=8; passes against new cap=64.
        let (kf, _vf) = c.update_and_fetch(&k2, &v2, &[6, 6]).expect("write 2");
        assert_eq!(c.offsets(), &[10, 10]);
        assert_eq!(kf.shape().as_slice(), &[2, 4, 10, 256]);
    }

    #[test]
    fn kvcache_grow_cap_is_monotonic_noop_on_shrink() {
        let mut c = make_cache_b(2, 100);
        c.grow_cap(50); // smaller than current — no-op
        assert_eq!(c.cap(), 100);
        c.grow_cap(100); // equal — no-op
        assert_eq!(c.cap(), 100);
        c.grow_cap(200); // larger — grows
        assert_eq!(c.cap(), 200);
    }

    #[test]
    #[should_panic(expected = "step must be positive")]
    fn with_step_panics_on_zero() {
        let _ = KVCache::new(1, 4, 256, 256, Dtype::Float32, 1024).with_step(0);
    }

    #[test]
    fn with_step_eq_cap_preallocates() {
        let mut c = KVCache::new(1, 4, 256, 256, Dtype::Float32, 64).with_step(64);
        let (k, v) = make_kv_b(1, 8);
        let (kf, _vf) = c.update_and_fetch(&k, &v, &[8]).unwrap();
        assert_eq!(kf.shape().as_slice(), &[1, 4, 8, 256]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_disabled_by_default() {
        let c = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16);
        assert!(c.turboquant().is_none());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_write_records_packed_shapes() {
        let mut c = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(16)
            .with_turboquant(TurboQuantKVBits::K3V3)
            .expect("enable turboquant");
        let k_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.031).sin())
            .collect();
        let v_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.047).cos())
            .collect();
        let k: Array = (k_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();

        let (kf, vf) = c.update_and_fetch(&k, &v, &[4]).expect("update");

        assert_eq!(c.offsets(), &[4]);
        assert_eq!(kf.shape().as_slice(), &[1, 2, 4, 8]);
        assert_eq!(vf.shape().as_slice(), &[1, 2, 4, 8]);
        let tq = c.turboquant().expect("turboquant cache");
        assert_eq!(tq.bits(), TurboQuantKVBits::K3V3);
        assert_eq!(tq.head_dim(), 8);
        assert_eq!(tq.v_head_dim(), 8);
        assert_eq!(
            tq.k_packed().expect("k packed").shape().as_slice(),
            &[1, 2, 16, 1]
        );
        assert_eq!(
            tq.v_packed().expect("v packed").shape().as_slice(),
            &[1, 2, 16, 1]
        );
        assert_eq!(
            tq.k_norms().expect("k norms").shape().as_slice(),
            &[1, 2, 16]
        );
        assert_eq!(
            tq.v_norms().expect("v norms").shape().as_slice(),
            &[1, 2, 16]
        );
        assert_eq!(tq.k_packed().expect("k packed").dtype(), Dtype::Uint32);
        assert_eq!(tq.k_norms().expect("k norms").dtype(), Dtype::Float32);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_update_does_not_retain_dense_buffers() {
        let mut c = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(16)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable turboquant");
        let k_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.071).sin())
            .collect();
        let v_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.083).cos())
            .collect();
        let k: Array = (k_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();

        let (kf, vf) = c
            .update_and_fetch_for_attention(&k, &v, &[4])
            .expect("turboquant attention update");

        assert_eq!(c.offsets(), &[4]);
        assert_eq!(kf.shape().as_slice(), &[1, 2, 4, 8]);
        assert_eq!(vf.shape().as_slice(), &[1, 2, 4, 8]);
        assert!(c.keys.is_none(), "TurboQuant cache must not retain dense K");
        assert!(
            c.values.is_none(),
            "TurboQuant cache must not retain dense V"
        );
        let tq = c.turboquant().expect("turboquant cache");
        assert_eq!(
            tq.k_packed().expect("k packed").shape().as_slice(),
            &[1, 2, 16, 1]
        );
        assert_eq!(
            tq.v_packed().expect("v packed").shape().as_slice(),
            &[1, 2, 16, 1]
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_exports_and_restores_packed_prefix() {
        let mut source = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(16)
            .with_turboquant(TurboQuantKVBits::K3V4)
            .expect("enable turboquant");
        let k_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.037).sin())
            .collect();
        let v_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.041).cos())
            .collect();
        let k: Array = (k_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();

        source
            .update_and_fetch(&k, &v, &[4])
            .expect("turboquant source update");
        let (prefix, cached_len) = source
            .turboquant_prefix_layer_for_row_on(0, ())
            .expect("export packed prefix from TurboQuant");

        assert_eq!(cached_len, 4);
        assert_eq!(prefix.k_packed.shape().as_slice(), &[1, 2, 4, 1]);
        assert_eq!(prefix.k_norms.shape().as_slice(), &[1, 2, 4]);
        assert_eq!(prefix.v_packed.shape().as_slice(), &[1, 2, 4, 1]);
        assert_eq!(prefix.v_norms.shape().as_slice(), &[1, 2, 4]);
        assert_eq!(prefix.k_packed.dtype(), Dtype::Uint32);
        assert_eq!(prefix.k_norms.dtype(), Dtype::Float32);

        let mut restored = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(16)
            .with_turboquant(TurboQuantKVBits::K3V4)
            .expect("enable restore turboquant");
        restored
            .restore_turboquant_prefix_layer_for_row_on(&prefix, 0, cached_len, ())
            .expect("restore packed prefix into TurboQuant");

        assert_eq!(restored.offsets(), &[4]);
        assert!(restored.keys.is_none());
        assert!(restored.values.is_none());
        let tq = restored.turboquant().expect("restored turboquant");
        assert_eq!(tq.bits(), TurboQuantKVBits::K3V4);
        assert_eq!(
            tq.k_packed().expect("restored K packed").shape().as_slice(),
            &[1, 2, 16, 1]
        );
        let (roundtrip, roundtrip_len) = restored
            .turboquant_prefix_layer_for_row_on(0, ())
            .expect("re-export restored prefix");
        assert_eq!(roundtrip_len, 4);
        assert_eq!(roundtrip.k_packed.shape().as_slice(), &[1, 2, 4, 1]);
        assert_eq!(roundtrip.v_packed.shape().as_slice(), &[1, 2, 4, 1]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_restore_offsets_uses_packed_capacity() {
        let mut c = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(16)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable turboquant");
        let k_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.091).sin())
            .collect();
        let v_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| ((i as f32) * 0.103).cos())
            .collect();
        let k: Array = (k_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();

        c.update_and_fetch(&k, &v, &[4]).expect("turboquant update");
        c.restore_offsets(&[2]).expect("restore packed prefix");

        assert_eq!(c.offsets(), &[2]);
        assert!(
            c.keys.is_none(),
            "TurboQuant restore must not allocate dense K"
        );
        assert!(
            c.values.is_none(),
            "TurboQuant restore must not allocate dense V"
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_pre_rotated_decode_matches_regular_decode() {
        let mut regular = KVCache::new(1, 1, 8, 8, Dtype::Float32, 256)
            .with_step(128)
            .with_turboquant(TurboQuantKVBits::K3V4)
            .expect("enable regular turboquant");
        let mut pre_rotated = KVCache::new(1, 1, 8, 8, Dtype::Float32, 256)
            .with_step(128)
            .with_turboquant(TurboQuantKVBits::K3V4)
            .expect("enable pre-rotated turboquant");

        let prefix_k_data: Vec<f32> = (0..(127 * 8)).map(|i| ((i as f32) * 0.017).sin()).collect();
        let prefix_v_data: Vec<f32> = (0..(127 * 8)).map(|i| ((i as f32) * 0.019).cos()).collect();
        let prefix_k: Array = (prefix_k_data.as_slice(), (1_i32, 1_i32, 127_i32, 8_i32))
            .try_into()
            .unwrap();
        let prefix_v: Array = (prefix_v_data.as_slice(), (1_i32, 1_i32, 127_i32, 8_i32))
            .try_into()
            .unwrap();
        regular
            .update_and_fetch(&prefix_k, &prefix_v, &[127])
            .expect("regular prefix");
        pre_rotated
            .update_and_fetch(&prefix_k, &prefix_v, &[127])
            .expect("pre-rotated prefix");

        let q_data: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.029).sin()).collect();
        let q: Array = (q_data.as_slice(), (1_i32, 2_i32, 1_i32, 8_i32))
            .try_into()
            .unwrap();
        let k_step_data: Vec<f32> = (0..8).map(|i| ((i as f32) * 0.031).cos()).collect();
        let v_step_data: Vec<f32> = (0..8).map(|i| ((i as f32) * 0.037).sin()).collect();
        let k_step: Array = (k_step_data.as_slice(), (1_i32, 1_i32, 1_i32, 8_i32))
            .try_into()
            .unwrap();
        let v_step: Array = (v_step_data.as_slice(), (1_i32, 1_i32, 1_i32, 8_i32))
            .try_into()
            .unwrap();

        let signs = pre_rotated
            .turboquant_pre_rotated_decode_query_signs(&q, &k_step, &v_step, &[1], None)
            .expect("threshold reached at 128");
        let signs_data = signs.to_vec::<f32>().expect("signs to_vec");
        let q_rot_data = reference_query_turbo_rotate(&q_data, 8, &signs_data);
        let q_rot: Array = (q_rot_data.as_slice(), (1_i32, 2_i32, 8_i32))
            .try_into()
            .unwrap();

        let expected = regular
            .try_update_and_attend_decode_on(&q, &k_step, &v_step, &[1], 0.25, None, ())
            .expect("regular decode")
            .expect("regular turboquant decode");
        let actual = pre_rotated
            .try_update_and_attend_decode_pre_rotated_on(
                &q_rot,
                &k_step,
                &v_step,
                &[1],
                0.25,
                None,
                Dtype::Float32,
                (),
            )
            .expect("pre-rotated decode")
            .expect("pre-rotated turboquant decode");

        assert_eq!(regular.offsets(), &[128]);
        assert_eq!(pre_rotated.offsets(), &[128]);
        assert_eq!(actual.shape().as_slice(), expected.shape().as_slice());
        let expected = expected.to_vec::<f32>().expect("expected to_vec");
        let actual = actual.to_vec::<f32>().expect("actual to_vec");
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1.0e-5,
                "attn[{idx}] mismatch: actual={a} expected={e}"
            );
        }
    }

    /// A sliding-window layer on a paged cache: the decode step attends to
    /// the last `window` positions, whatever the cache holds and wherever
    /// the window starts inside a page.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn paged_decode_attention_honours_a_sliding_window() {
        const HEADS: i32 = 2;
        const DIM: i32 = 8;
        const WINDOW: i32 = 6;
        let step = |seed: usize, phase: f32| -> Array {
            let data: Vec<f32> = (0..(HEADS * DIM) as usize)
                .map(|i| ((seed * 31 + i) as f32 * 0.137 + phase).sin())
                .collect();
            (data.as_slice(), (1_i32, HEADS, 1_i32, DIM))
                .try_into()
                .unwrap()
        };
        let mut paged = KVCache::new(1, HEADS, DIM, DIM, Dtype::Float32, 64);
        // Pages of 4: a window of 6 starts inside a page most of the time.
        paged.enable_paged(4, 16).expect("enable paged");
        let mut dense = KVCache::new(1, HEADS, DIM, DIM, Dtype::Float32, 64);

        for t in 0..23_usize {
            let (q, k, v) = (step(t, 0.3), step(t, 1.1), step(t, 2.3));
            let got = paged
                .try_update_and_attend_decode_window_on(
                    &q,
                    &k,
                    &v,
                    &[1],
                    0.25,
                    None,
                    Some(WINDOW),
                    (),
                )
                .expect("paged decode")
                .expect("paged kernel used");

            let (keys, values) = dense
                .update_and_fetch_for_attention_on(&k, &v, &[1], ())
                .expect("dense update");
            let len = t as i32 + 1;
            let from = (len - WINDOW).max(0);
            let tail = |a: &Array| {
                mlx::ops::indexing::slice_strided(
                    a,
                    &[0_i32, 0, from, 0][..],
                    &[1_i32, HEADS, len, DIM][..],
                    &[1_i32, 1, 1, 1][..],
                )
                .expect("tail")
            };
            let expected = mlx::fast::scaled_dot_product_attention_on(
                &q,
                &tail(&keys),
                &tail(&values),
                0.25,
                "",
                None,
                None,
                (),
            )
            .expect("dense attention");

            let got = got.to_vec::<f32>().expect("got");
            let expected = expected.to_vec::<f32>().expect("expected");
            for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() <= 1.0e-5,
                    "step {t} attn[{idx}]: paged={g} dense={e}"
                );
            }
        }
        assert_eq!(paged.offsets(), &[23]);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_adopt_row_from_preserves_existing_packed_rows_when_growing() {
        let mut src_short = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(4)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable short src turboquant");
        let short_k_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| 0.5 + ((i as f32) * 0.071).sin())
            .collect();
        let short_v_data: Vec<f32> = (0..(2 * 4 * 8))
            .map(|i| 0.25 + ((i as f32) * 0.083).cos())
            .collect();
        let short_k: Array = (short_k_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();
        let short_v: Array = (short_v_data.as_slice(), (1_i32, 2_i32, 4_i32, 8_i32))
            .try_into()
            .unwrap();
        src_short
            .update_and_fetch(&short_k, &short_v, &[4])
            .expect("short src update");

        let mut src_long = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
            .with_step(4)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable long src turboquant");
        let long_k_data: Vec<f32> = (0..(2 * 8 * 8))
            .map(|i| 1.0 + ((i as f32) * 0.097).sin())
            .collect();
        let long_v_data: Vec<f32> = (0..(2 * 8 * 8))
            .map(|i| 1.0 + ((i as f32) * 0.109).cos())
            .collect();
        let long_k: Array = (long_k_data.as_slice(), (1_i32, 2_i32, 8_i32, 8_i32))
            .try_into()
            .unwrap();
        let long_v: Array = (long_v_data.as_slice(), (1_i32, 2_i32, 8_i32, 8_i32))
            .try_into()
            .unwrap();
        src_long
            .update_and_fetch(&long_k, &long_v, &[8])
            .expect("long src update");

        let mut dst = KVCache::new(2, 2, 8, 8, Dtype::Float32, 16)
            .with_step(4)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable dst turboquant");
        dst.adopt_row_from(&src_short, 0, 0)
            .expect("adopt short row");
        let (row0_before, _) = dst
            .turboquant()
            .expect("dst turboquant")
            .materialize_prefix_on(4, Dtype::Float32, ())
            .expect("materialize row0 before grow");

        dst.adopt_row_from(&src_long, 1, 0).expect("adopt long row");

        assert_eq!(dst.offsets(), &[4, 8]);
        assert!(
            dst.keys.is_none(),
            "TurboQuant adopt must not allocate dense K"
        );
        assert!(
            dst.values.is_none(),
            "TurboQuant adopt must not allocate dense V"
        );
        let (rows_after, _) = dst
            .turboquant()
            .expect("dst turboquant")
            .materialize_prefix_on(8, Dtype::Float32, ())
            .expect("materialize rows after grow");
        let before = row0_before.to_vec::<f32>().expect("row0 before to_vec");
        let after = rows_after.to_vec::<f32>().expect("rows after to_vec");
        let before_row_stride = 2 * 4 * 8;
        let after_row_stride = 2 * 8 * 8;
        for head in 0..2 {
            for seq in 0..4 {
                for dim in 0..8 {
                    let before_idx = head * 4 * 8 + seq * 8 + dim;
                    let after_idx = head * 8 * 8 + seq * 8 + dim;
                    assert_eq!(
                        before[before_idx], after[after_idx],
                        "row 0 packed payload changed at h={head} seq={seq} dim={dim}"
                    );
                }
            }
        }
        assert_eq!(before.len(), 2 * before_row_stride);
        assert_eq!(after.len(), 2 * after_row_stride);
    }

    #[test]
    fn kvcache_turboquant_rejects_invalid_configuration() {
        let bad_bits = TurboQuantKVBits::new(2, 4);
        assert!(bad_bits.is_err());

        let bad_k_dim =
            KVCache::new(1, 2, 7, 8, Dtype::Float32, 16).with_turboquant(TurboQuantKVBits::K3V3);
        assert!(bad_k_dim.is_err());

        let bad_v_dim =
            KVCache::new(1, 2, 8, 7, Dtype::Float32, 16).with_turboquant(TurboQuantKVBits::K3V3);
        assert!(bad_v_dim.is_err());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_paged_rejects_turboquant_coexistence() {
        let mut turbo = KVCache::new(1, 1, 8, 8, Dtype::Float32, 16)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable turboquant");
        assert!(turbo.enable_paged(4, 4).is_err());

        let mut paged = KVCache::new(1, 1, 8, 8, Dtype::Float32, 16);
        paged.enable_paged(4, 4).expect("enable paged");
        assert!(paged.enable_turboquant(TurboQuantKVBits::K4V4).is_err());
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_paged_prefill_materializes_dense_without_retaining_dense_buffers() {
        let mut c = KVCache::new(1, 1, 2, 2, Dtype::Float32, 8);
        c.enable_paged(2, 4).expect("enable paged");
        let k_data: Vec<f32> = (0..10).map(|i| i as f32 + 1.0).collect();
        let v_data: Vec<f32> = k_data.iter().map(|x| x * 10.0).collect();
        let k: Array = (k_data.as_slice(), (1_i32, 1_i32, 5_i32, 2_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 1_i32, 5_i32, 2_i32))
            .try_into()
            .unwrap();

        let (k_read, v_read) = c
            .update_and_fetch_for_attention(&k, &v, &[5])
            .expect("paged prefill");

        assert_eq!(c.offsets(), &[5]);
        assert!(c.keys.is_none());
        assert!(c.values.is_none());
        assert_eq!(c.paged().expect("paged").allocated_pages(), 3);
        assert_eq!(k_read.to_vec::<f32>().unwrap(), k_data);
        assert_eq!(v_read.to_vec::<f32>().unwrap(), v_data);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_paged_decode_attention_matches_dense_sdpa() {
        let mut dense = KVCache::new(2, 1, 4, 4, Dtype::Float32, 8).with_step(8);
        let mut paged = KVCache::new(2, 1, 4, 4, Dtype::Float32, 8).with_step(8);
        paged.enable_paged(2, 8).expect("enable paged");

        let prefix_k_data: Vec<f32> = (0..(2 * 4 * 4))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let prefix_v_data: Vec<f32> = (0..(2 * 4 * 4))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.025)
            .collect();
        let prefix_k: Array = (prefix_k_data.as_slice(), (2_i32, 1_i32, 4_i32, 4_i32))
            .try_into()
            .unwrap();
        let prefix_v: Array = (prefix_v_data.as_slice(), (2_i32, 1_i32, 4_i32, 4_i32))
            .try_into()
            .unwrap();
        dense
            .update_and_fetch_for_attention(&prefix_k, &prefix_v, &[4, 2])
            .expect("dense prefix");
        paged
            .update_and_fetch_for_attention(&prefix_k, &prefix_v, &[4, 2])
            .expect("paged prefix");

        let q_data: Vec<f32> = (0..(2 * 2 * 4))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect();
        let step_k_data: Vec<f32> = (0..(2 * 4))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
            .collect();
        let step_v_data: Vec<f32> = (0..(2 * 4))
            .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
            .collect();
        let q: Array = (q_data.as_slice(), (2_i32, 2_i32, 1_i32, 4_i32))
            .try_into()
            .unwrap();
        let step_k: Array = (step_k_data.as_slice(), (2_i32, 1_i32, 1_i32, 4_i32))
            .try_into()
            .unwrap();
        let step_v: Array = (step_v_data.as_slice(), (2_i32, 1_i32, 1_i32, 4_i32))
            .try_into()
            .unwrap();
        let scale = 0.5_f32;

        let actual = paged
            .try_update_and_attend_decode(&q, &step_k, &step_v, &[1, 1], scale, None)
            .expect("paged decode")
            .expect("paged path");
        let (k_ref, v_ref) = dense
            .update_and_fetch_for_attention(&step_k, &step_v, &[1, 1])
            .expect("dense decode write");
        let mask =
            crate::core::model_input::build_per_row_decode_mask(dense.offsets(), 5, Dtype::Float32)
                .expect("mask");
        let expected = mlx::fast::scaled_dot_product_attention(
            &q,
            &k_ref,
            &v_ref,
            scale,
            "",
            Some(&mask),
            None,
        )
        .expect("dense sdpa");

        assert_eq!(paged.offsets(), dense.offsets());
        assert!(paged.keys.is_none());
        assert!(paged.values.is_none());
        let actual = actual.to_vec::<f32>().unwrap();
        let expected = expected.to_vec::<f32>().unwrap();
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1.0e-4, "idx={idx} actual={a} expected={e}");
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_paged_decode_attention_accepts_scheduler_decode_mask() {
        let mut dense = KVCache::new(2, 1, 4, 4, Dtype::Float32, 8).with_step(8);
        let mut paged = KVCache::new(2, 1, 4, 4, Dtype::Float32, 8).with_step(8);
        paged.enable_paged(2, 8).expect("enable paged");

        let prefix_k_data: Vec<f32> = (0..(2 * 4 * 4))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.03)
            .collect();
        let prefix_v_data: Vec<f32> = (0..(2 * 4 * 4))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.025)
            .collect();
        let prefix_k: Array = (prefix_k_data.as_slice(), (2_i32, 1_i32, 4_i32, 4_i32))
            .try_into()
            .unwrap();
        let prefix_v: Array = (prefix_v_data.as_slice(), (2_i32, 1_i32, 4_i32, 4_i32))
            .try_into()
            .unwrap();
        dense
            .update_and_fetch_for_attention(&prefix_k, &prefix_v, &[4, 2])
            .expect("dense prefix");
        paged
            .update_and_fetch_for_attention(&prefix_k, &prefix_v, &[4, 2])
            .expect("paged prefix");

        let q_data: Vec<f32> = (0..(2 * 2 * 4))
            .map(|i| ((i % 17) as f32 - 8.0) * 0.02)
            .collect();
        let step_k_data: Vec<f32> = (0..(2 * 4))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.04)
            .collect();
        let step_v_data: Vec<f32> = (0..(2 * 4))
            .map(|i| ((i % 11) as f32 - 5.0) * 0.05)
            .collect();
        let q: Array = (q_data.as_slice(), (2_i32, 2_i32, 1_i32, 4_i32))
            .try_into()
            .unwrap();
        let step_k: Array = (step_k_data.as_slice(), (2_i32, 1_i32, 1_i32, 4_i32))
            .try_into()
            .unwrap();
        let step_v: Array = (step_v_data.as_slice(), (2_i32, 1_i32, 1_i32, 4_i32))
            .try_into()
            .unwrap();
        let scale = 0.5_f32;
        let mask = crate::core::model_input::build_per_row_decode_mask(&[5, 3], 5, Dtype::Float32)
            .expect("scheduler decode mask");

        let actual = paged
            .try_update_and_attend_decode(&q, &step_k, &step_v, &[1, 1], scale, Some(&mask))
            .expect("masked paged decode dispatch")
            .expect("paged path with scheduler decode mask");
        let (k_ref, v_ref) = dense
            .update_and_fetch_for_attention(&step_k, &step_v, &[1, 1])
            .expect("dense decode write");
        let expected = mlx::fast::scaled_dot_product_attention(
            &q,
            &k_ref,
            &v_ref,
            scale,
            "",
            Some(&mask),
            None,
        )
        .expect("dense sdpa");

        assert_eq!(paged.offsets(), dense.offsets());
        assert!(
            paged.keys.is_none(),
            "paged decode must not allocate dense K"
        );
        assert!(
            paged.values.is_none(),
            "paged decode must not allocate dense V"
        );
        let actual = actual.to_vec::<f32>().unwrap();
        let expected = expected.to_vec::<f32>().unwrap();
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() <= 1.0e-4, "idx={idx} actual={a} expected={e}");
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_attention_read_returns_dense_when_turboquant_disabled() {
        let mut c = KVCache::new(1, 1, 8, 8, Dtype::Float32, 16).with_step(16);
        let k_data: Vec<f32> = (0..16).map(|i| (i as f32) * 0.125 - 1.0).collect();
        let v_data: Vec<f32> = (0..16).map(|i| 1.0 - (i as f32) * 0.0625).collect();
        let k: Array = (k_data.as_slice(), (1_i32, 1_i32, 2_i32, 8_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 1_i32, 2_i32, 8_i32))
            .try_into()
            .unwrap();

        let (k_read, v_read) = c
            .update_and_fetch_for_attention(&k, &v, &[2])
            .expect("attention read");

        assert_eq!(k_read.to_vec::<f32>().unwrap(), k_data);
        assert_eq!(v_read.to_vec::<f32>().unwrap(), v_data);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_attention_read_materializes_turboquant_packed_cache_when_enabled() {
        let mut c = KVCache::new(1, 1, 8, 8, Dtype::Float32, 16)
            .with_step(16)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable turboquant");
        let k_data: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.173).sin() * 1.7).collect();
        let v_data: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.219).cos() * 1.3).collect();
        let k: Array = (k_data.as_slice(), (1_i32, 1_i32, 2_i32, 8_i32))
            .try_into()
            .unwrap();
        let v: Array = (v_data.as_slice(), (1_i32, 1_i32, 2_i32, 8_i32))
            .try_into()
            .unwrap();

        let (k_read, v_read) = c
            .update_and_fetch_for_attention(&k, &v, &[2])
            .expect("attention read");
        let (k_mat, v_mat) = c
            .turboquant()
            .expect("turboquant cache")
            .materialize_prefix_on(2, Dtype::Float32, ())
            .expect("materialize");

        assert_eq!(k_read.shape().as_slice(), &[1, 1, 2, 8]);
        assert_eq!(v_read.shape().as_slice(), &[1, 1, 2, 8]);
        assert_eq!(k_read.dtype(), Dtype::Float32);
        assert_eq!(v_read.dtype(), Dtype::Float32);
        assert_eq!(
            k_read.to_vec::<f32>().unwrap(),
            k_mat.to_vec::<f32>().unwrap()
        );
        assert_eq!(
            v_read.to_vec::<f32>().unwrap(),
            v_mat.to_vec::<f32>().unwrap()
        );

        let max_dense_diff = k_read
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(k_data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_dense_diff > 1.0e-4,
            "TurboQuant read should consume quantized packed cache, not exact dense K"
        );
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_decode_attention_uses_packed_path() {
        let mut c = KVCache::new(1, 1, 64, 64, Dtype::Float32, 8)
            .with_step(8)
            .with_turboquant(TurboQuantKVBits::K3V4)
            .expect("enable turboquant");
        let prefix_k_data: Vec<f32> = (0..(4 * 64))
            .map(|i| ((i as f32) * 0.031).sin() * 0.9)
            .collect();
        let prefix_v_data: Vec<f32> = (0..(4 * 64))
            .map(|i| ((i as f32) * 0.047).cos() * 1.1)
            .collect();
        let prefix_k: Array = (prefix_k_data.as_slice(), (1_i32, 1_i32, 4_i32, 64_i32))
            .try_into()
            .unwrap();
        let prefix_v: Array = (prefix_v_data.as_slice(), (1_i32, 1_i32, 4_i32, 64_i32))
            .try_into()
            .unwrap();
        c.update_and_fetch(&prefix_k, &prefix_v, &[4])
            .expect("prefix update");

        let q_data: Vec<f32> = (0..(2 * 64))
            .map(|i| ((i as f32) * 0.053).sin() * 0.7)
            .collect();
        let decode_k_data: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.071).cos() * 0.8).collect();
        let decode_v_data: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.083).sin() * 1.2).collect();
        let q: Array = (q_data.as_slice(), (1_i32, 2_i32, 1_i32, 64_i32))
            .try_into()
            .unwrap();
        let decode_k: Array = (decode_k_data.as_slice(), (1_i32, 1_i32, 1_i32, 64_i32))
            .try_into()
            .unwrap();
        let decode_v: Array = (decode_v_data.as_slice(), (1_i32, 1_i32, 1_i32, 64_i32))
            .try_into()
            .unwrap();
        let scale = (64_f32).sqrt().recip();

        let actual = c
            .try_update_and_attend_decode(&q, &decode_k, &decode_v, &[1], scale, None)
            .expect("decode attention")
            .expect("turboquant packed path");

        assert_eq!(c.offsets(), &[5]);
        assert!(c.keys.is_none(), "packed decode must not allocate dense K");
        assert!(
            c.values.is_none(),
            "packed decode must not allocate dense V"
        );

        let (k_ref, v_ref) = c
            .turboquant()
            .expect("turboquant cache")
            .materialize_prefix_on(5, Dtype::Float32, ())
            .expect("materialize reference");
        let expected =
            mlx::fast::scaled_dot_product_attention(&q, &k_ref, &v_ref, scale, "", None, None)
                .expect("dense reference");

        assert_eq!(actual.shape().as_slice(), &[1, 2, 1, 64]);
        let actual = actual.to_vec::<f32>().unwrap();
        let expected = expected.to_vec::<f32>().unwrap();
        for (idx, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1.0e-3,
                "idx={idx} actual={actual} expected={expected}"
            );
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_multirow_attention_uses_packed_path() {
        let prefix_len = mlx::fast::TURBOQUANT_MULTIROW_MIN_SEQ_LEN;
        let q_rows = 3_i32;
        let total_len = prefix_len + q_rows;
        let head_dim = 64_i32;
        let mut cache = KVCache::new(1, 1, head_dim, head_dim, Dtype::Float32, total_len)
            .with_step(total_len)
            .with_turboquant(TurboQuantKVBits::K3V4)
            .expect("enable turboquant");
        let prefix_k_data: Vec<f32> = (0..(prefix_len * head_dim))
            .map(|i| ((i as f32) * 0.0031).sin() * 0.9)
            .collect();
        let prefix_v_data: Vec<f32> = (0..(prefix_len * head_dim))
            .map(|i| ((i as f32) * 0.0047).cos() * 1.1)
            .collect();
        let prefix_k: Array = (
            prefix_k_data.as_slice(),
            (1_i32, 1_i32, prefix_len, head_dim),
        )
            .try_into()
            .unwrap();
        let prefix_v: Array = (
            prefix_v_data.as_slice(),
            (1_i32, 1_i32, prefix_len, head_dim),
        )
            .try_into()
            .unwrap();
        cache
            .update_and_fetch(&prefix_k, &prefix_v, &[prefix_len])
            .expect("prefix update");

        let q_data: Vec<f32> = (0..(4 * q_rows * head_dim))
            .map(|i| ((i as f32) * 0.0053).sin() * 0.7)
            .collect();
        let step_k_data: Vec<f32> = (0..(q_rows * head_dim))
            .map(|i| ((i as f32) * 0.0071).cos() * 0.8)
            .collect();
        let step_v_data: Vec<f32> = (0..(q_rows * head_dim))
            .map(|i| ((i as f32) * 0.0083).sin() * 1.2)
            .collect();
        let q: Array = (q_data.as_slice(), (1_i32, 4_i32, q_rows, head_dim))
            .try_into()
            .unwrap();
        let step_k: Array = (step_k_data.as_slice(), (1_i32, 1_i32, q_rows, head_dim))
            .try_into()
            .unwrap();
        let step_v: Array = (step_v_data.as_slice(), (1_i32, 1_i32, q_rows, head_dim))
            .try_into()
            .unwrap();
        let scale = (head_dim as f32).sqrt().recip();

        let actual = cache
            .try_update_and_attend_on(&q, &step_k, &step_v, &[q_rows], scale, None, ())
            .expect("multi-row attention")
            .expect("turboquant multi-row packed path");

        assert_eq!(cache.offsets(), &[total_len]);
        assert!(
            cache.keys.is_none(),
            "packed path must not allocate dense K"
        );
        assert!(
            cache.values.is_none(),
            "packed path must not allocate dense V"
        );
        let (k_ref, v_ref) = cache
            .turboquant()
            .expect("turboquant cache")
            .materialize_prefix_on(total_len, Dtype::Float32, ())
            .expect("materialize reference");
        let expected = mlx::fast::scaled_dot_product_attention(
            &q, &k_ref, &v_ref, scale, "causal", None, None,
        )
        .expect("dense causal reference");

        assert_eq!(actual.shape().as_slice(), &[1, 4, q_rows, head_dim]);
        let actual = actual.to_vec::<f32>().unwrap();
        let expected = expected.to_vec::<f32>().unwrap();
        for (idx, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (actual - expected).abs();
            assert!(
                diff < 2.5e-2,
                "idx={idx} actual={actual} expected={expected} diff={diff}"
            );
        }
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn kvcache_turboquant_multirow_attention_handles_ragged_batch() {
        let prefix_rows = [2048_i32, 2040_i32];
        let query_rows = 4_i32;
        let query_lens = [4_i32, 2_i32];
        let kv_lens = [2052_i32, 2042_i32];
        let max_len = kv_lens[0];
        let head_dim = 64_i32;
        let mut cache = KVCache::new(2, 1, head_dim, head_dim, Dtype::Float32, max_len)
            .with_step(max_len)
            .with_turboquant(TurboQuantKVBits::K4V4)
            .expect("enable turboquant");

        let prefix_values = (2 * prefix_rows[0] * head_dim) as usize;
        let prefix_k_data = (0..prefix_values)
            .map(|i| ((i as f32) * 0.0029).sin() * 0.8)
            .collect::<Vec<_>>();
        let prefix_v_data = (0..prefix_values)
            .map(|i| ((i as f32) * 0.0041).cos())
            .collect::<Vec<_>>();
        let prefix_k: Array = (
            prefix_k_data.as_slice(),
            (2_i32, 1_i32, prefix_rows[0], head_dim),
        )
            .try_into()
            .unwrap();
        let prefix_v: Array = (
            prefix_v_data.as_slice(),
            (2_i32, 1_i32, prefix_rows[0], head_dim),
        )
            .try_into()
            .unwrap();
        cache
            .update_and_fetch(&prefix_k, &prefix_v, &prefix_rows)
            .expect("ragged prefix update");

        let q_values = (2 * 4 * query_rows * head_dim) as usize;
        let kv_values = (2 * query_rows * head_dim) as usize;
        let q_data = (0..q_values)
            .map(|i| ((i as f32) * 0.0059).sin() * 0.7)
            .collect::<Vec<_>>();
        let step_k_data = (0..kv_values)
            .map(|i| ((i as f32) * 0.0073).cos() * 0.9)
            .collect::<Vec<_>>();
        let step_v_data = (0..kv_values)
            .map(|i| ((i as f32) * 0.0089).sin() * 1.1)
            .collect::<Vec<_>>();
        let q: Array = (q_data.as_slice(), (2_i32, 4_i32, query_rows, head_dim))
            .try_into()
            .unwrap();
        let step_k: Array = (step_k_data.as_slice(), (2_i32, 1_i32, query_rows, head_dim))
            .try_into()
            .unwrap();
        let step_v: Array = (step_v_data.as_slice(), (2_i32, 1_i32, query_rows, head_dim))
            .try_into()
            .unwrap();
        let scale = (head_dim as f32).sqrt().recip();
        let actual = cache
            .try_update_and_attend_on(&q, &step_k, &step_v, &query_lens, scale, None, ())
            .expect("ragged multi-row attention")
            .expect("ragged batch uses packed path");

        assert_eq!(cache.offsets(), &kv_lens);
        assert!(cache.keys.is_none());
        assert!(cache.values.is_none());
        let (k_ref, v_ref) = cache
            .turboquant()
            .expect("turboquant cache")
            .materialize_prefix_on(max_len, Dtype::Float32, ())
            .expect("materialize ragged reference");
        let mut mask_data = vec![f32::NEG_INFINITY; (2 * query_rows * max_len) as usize];
        for batch in 0..2_usize {
            for row in 0..query_lens[batch] as usize {
                let visible = (kv_lens[batch] - query_lens[batch] + row as i32 + 1) as usize;
                let start = (batch * query_rows as usize + row) * max_len as usize;
                mask_data[start..start + visible].fill(0.0);
            }
        }
        let mask: Array = (mask_data.as_slice(), (2_i32, 1_i32, query_rows, max_len))
            .try_into()
            .unwrap();
        let expected = mlx::fast::scaled_dot_product_attention(
            &q,
            &k_ref,
            &v_ref,
            scale,
            "",
            Some(&mask),
            None,
        )
        .expect("dense ragged reference");

        let actual = actual.to_vec::<f32>().unwrap();
        let expected = expected.to_vec::<f32>().unwrap();
        let row_size = head_dim as usize;
        for (batch, &query_len) in query_lens.iter().enumerate() {
            for head in 0..4_usize {
                for row in 0..query_rows as usize {
                    let start = ((batch * 4 + head) * query_rows as usize + row) * row_size;
                    if row >= query_len as usize {
                        assert!(
                            actual[start..start + row_size]
                                .iter()
                                .all(|value| value.abs() < 1.0e-6),
                            "padded output must be zero: batch={batch} head={head} row={row}"
                        );
                        continue;
                    }
                    for dim in 0..row_size {
                        let diff = (actual[start + dim] - expected[start + dim]).abs();
                        assert!(
                            diff < 2.5e-2,
                            "batch={batch} head={head} row={row} dim={dim} diff={diff}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kvcache_multi_step_accumulation() {
        // Verify two successive update_and_fetch calls accumulate per-row
        // offsets correctly, returned slice grows along axis 2, and the
        // K values written in step 1 stay intact at positions [0..4]
        // after step 2 writes positions [4..8].
        let mut c = make_cache_b(2, 1024);

        // Step 1: write 4 K/V tokens per row with marker values.
        // K shape [2, 4, 4, 256]; row 0 filled with 1.0, row 1 with 2.0.
        let n_kv_heads = 4;
        let head_dim = 256;
        let n_per_row_step1 = (n_kv_heads * 4 * head_dim) as usize;
        let mut k1_data: Vec<f32> = Vec::with_capacity(2 * n_per_row_step1);
        k1_data.extend(std::iter::repeat_n(1.0_f32, n_per_row_step1));
        k1_data.extend(std::iter::repeat_n(2.0_f32, n_per_row_step1));
        let v1_data: Vec<f32> = k1_data.iter().map(|x| x * 10.0).collect();
        let k1: Array = (&k1_data[..], (2_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();
        let v1: Array = (&v1_data[..], (2_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();

        let (kf1, _vf1) = c.update_and_fetch(&k1, &v1, &[4, 4]).expect("step 1");
        assert_eq!(c.offsets(), &[4, 4]);
        assert_eq!(kf1.shape().as_slice(), &[2, 4, 4, 256]);

        // Step 2: write 4 more K/V tokens per row with different marker
        // values (row 0 = 3.0, row 1 = 4.0).
        let mut k2_data: Vec<f32> = Vec::with_capacity(2 * n_per_row_step1);
        k2_data.extend(std::iter::repeat_n(3.0_f32, n_per_row_step1));
        k2_data.extend(std::iter::repeat_n(4.0_f32, n_per_row_step1));
        let v2_data: Vec<f32> = k2_data.iter().map(|x| x * 10.0).collect();
        let k2: Array = (&k2_data[..], (2_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();
        let v2: Array = (&v2_data[..], (2_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();

        let (kf2, _vf2) = c.update_and_fetch(&k2, &v2, &[4, 4]).expect("step 2");
        assert_eq!(c.offsets(), &[8, 8]);
        assert_eq!(kf2.shape().as_slice(), &[2, 4, 8, 256]);

        // Verify accumulated K exhaustively. Row-major [B=2, n_kv_heads=4, S=8, head_dim=256]:
        //   row 0 cols [0..4] = 1.0 (step 1), cols [4..8] = 3.0 (step 2)
        //   row 1 cols [0..4] = 2.0 (step 1), cols [4..8] = 4.0 (step 2)
        let kf2_vec: Vec<f32> = kf2.to_vec().expect("to_vec K");
        let total_k = 2 * 4 * 8 * 256;
        assert_eq!(kf2_vec.len(), total_k);
        let stride_batch = 4 * 8 * 256; // n_kv_heads * S * head_dim
        let stride_head = 8 * 256; // S * head_dim
        let stride_seq = 256; // head_dim
        for b_idx in 0..2 {
            let row_marker_step1 = if b_idx == 0 { 1.0_f32 } else { 2.0_f32 };
            let row_marker_step2 = if b_idx == 0 { 3.0_f32 } else { 4.0_f32 };
            for h in 0..4 {
                for col in 0..8 {
                    for d in 0..256 {
                        let idx = b_idx * stride_batch + h * stride_head + col * stride_seq + d;
                        let expected = if col < 4 {
                            row_marker_step1
                        } else {
                            row_marker_step2
                        };
                        assert_eq!(
                            kf2_vec[idx],
                            expected,
                            "K mismatch at b={b_idx} h={h} col={col} d={d}: expected {expected}, got {}",
                            kf2_vec[idx]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kvcache_per_row_data_isolation() {
        // Verify that a single update_and_fetch with row-distinct K values
        // produces cache contents where row 0's slab contains only row 0
        // data (no cross-row contamination from Strategy A's B-loop writes).
        let mut c = make_cache_b(2, 1024);

        let n_kv_heads = 4;
        let head_dim = 256;
        let n_per_row = (n_kv_heads * 4 * head_dim) as usize;
        // Row 0 K = all 1.0; row 1 K = all 2.0.
        let mut k_data: Vec<f32> = Vec::with_capacity(2 * n_per_row);
        k_data.extend(std::iter::repeat_n(1.0_f32, n_per_row));
        k_data.extend(std::iter::repeat_n(2.0_f32, n_per_row));
        let v_data: Vec<f32> = k_data.iter().map(|x| x * 10.0).collect();
        let k: Array = (&k_data[..], (2_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();
        let v: Array = (&v_data[..], (2_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();

        let (kf, vf) = c.update_and_fetch(&k, &v, &[4, 4]).expect("update");
        assert_eq!(c.offsets(), &[4, 4]);

        let kf_vec: Vec<f32> = kf.to_vec().expect("to_vec K");
        let total = (2 * 4 * 4 * 256) as usize;
        assert_eq!(kf_vec.len(), total);
        let row_stride = 4 * 4 * 256; // n_kv_heads * cap_so_far * head_dim
                                      // K row 0: every element in slab [0 * row_stride .. 1 * row_stride] must be 1.0
        for (offset, &value) in kf_vec[0..row_stride].iter().enumerate() {
            let i = offset;
            assert_eq!(value, 1.0_f32, "K row 0 slab corrupted at index {i}");
        }
        // K row 1: every element in slab [1 * row_stride .. 2 * row_stride] must be 2.0
        for (offset, &value) in kf_vec[row_stride..(2 * row_stride)].iter().enumerate() {
            let i = row_stride + offset;
            assert_eq!(value, 2.0_f32, "K row 1 slab corrupted at index {i}");
        }

        // V verification: same exhaustive loop pattern as K, but V markers are
        // 10.0 (row 0) / 20.0 (row 1) because v_data = k_data * 10.0.
        let vf_vec: Vec<f32> = vf.to_vec().expect("to_vec V");
        assert_eq!(vf_vec.len(), total);
        for (offset, &value) in vf_vec[0..row_stride].iter().enumerate() {
            let i = offset;
            assert_eq!(value, 10.0_f32, "V row 0 slab corrupted at index {i}");
        }
        for (offset, &value) in vf_vec[row_stride..(2 * row_stride)].iter().enumerate() {
            let i = row_stride + offset;
            assert_eq!(value, 20.0_f32, "V row 1 slab corrupted at index {i}");
        }
    }

    #[test]
    fn kvcache_adopt_row_from_basic() {
        // src: B=1, write 4 K/V tokens with marker values:
        // K = 7.0, V = 70.0. Shape: [B=1, n_kv_heads=4, seq=4, head_dim=256].
        let mut src = KVCache::new(1, 4, 256, 256, Dtype::Float32, 1024);
        let n_per_row = (4 * 4 * 256) as usize;
        let k_data: Vec<f32> = std::iter::repeat_n(7.0_f32, n_per_row).collect();
        let v_data: Vec<f32> = std::iter::repeat_n(70.0_f32, n_per_row).collect();
        let k: Array = (&k_data[..], (1_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();
        let v: Array = (&v_data[..], (1_i32, 4_i32, 4_i32, 256_i32))
            .try_into()
            .unwrap();
        src.update_and_fetch(&k, &v, &[4]).expect("src write");
        assert_eq!(src.offsets(), &[4]);

        // dst: B=2, fresh.
        let mut dst = KVCache::new(2, 4, 256, 256, Dtype::Float32, 1024);
        dst.adopt_row_from(&src, /*dst_row=*/ 1, /*src_row=*/ 0)
            .expect("adopt_row_from basic");

        assert_eq!(dst.offsets(), &[0, 4]);
        assert_eq!(dst.cap(), 1024);

        // Read back dst K/V by doing a 1-token write to row 1 with
        // per_row_lens=[0, 1] (row 0 skipped, row 1 writes 1 token at
        // offset 4 → post-write offsets=[0, 5]). The returned slice
        // is [B=2, n_kv_heads=4, max_off=5, head_dim=256]. Row 1 cols
        // [0..4] are the adopted values from src.
        let probe_k_data: Vec<f32> = vec![0.0_f32; ((2 * 4) * 256) as usize];
        let probe_v_data: Vec<f32> = vec![0.0_f32; ((2 * 4) * 256) as usize];
        let probe_k: Array = (&probe_k_data[..], (2_i32, 4_i32, 1_i32, 256_i32))
            .try_into()
            .unwrap();
        let probe_v: Array = (&probe_v_data[..], (2_i32, 4_i32, 1_i32, 256_i32))
            .try_into()
            .unwrap();
        let (kf, vf) = dst
            .update_and_fetch(&probe_k, &probe_v, &[0, 1])
            .expect("probe write to row 1");
        assert_eq!(kf.shape().as_slice(), &[2, 4, 5, 256]);
        assert_eq!(vf.shape().as_slice(), &[2, 4, 5, 256]);
        let kf_vec: Vec<f32> = kf.to_vec().expect("kf to_vec");
        let vf_vec: Vec<f32> = vf.to_vec().expect("vf to_vec");

        // Layout: [B=2, n_kv_heads=4, S=5, head_dim=256] row-major.
        let stride_batch = 4 * 5 * 256;
        let stride_head = 5 * 256;
        let stride_seq = 256;

        // Row 1 (adopted), col 0, head 0, dim 0 → K=7.0 / V=70.0
        assert_eq!(
            kf_vec[stride_batch], 7.0_f32,
            "dst row 1 col 0 head 0 dim 0 should be 7.0 (adopted K)"
        );
        assert_eq!(
            vf_vec[stride_batch], 70.0_f32,
            "dst row 1 col 0 head 0 dim 0 should be 70.0 (adopted V)"
        );
        // Row 1, col 3 (last adopted), head 3, dim 255 → K=7.0 / V=70.0
        assert_eq!(
            kf_vec[stride_batch + 3 * stride_head + 3 * stride_seq + 255],
            7.0_f32,
            "dst row 1 col 3 head 3 dim 255 should be 7.0 (adopted K, last cell)"
        );
        assert_eq!(
            vf_vec[stride_batch + 3 * stride_head + 3 * stride_seq + 255],
            70.0_f32,
            "dst row 1 col 3 head 3 dim 255 should be 70.0 (adopted V, last cell)"
        );
        // Row 0 (un-adopted), any cell → 0.0 (untouched zero buffer)
        assert_eq!(
            kf_vec[0], 0.0_f32,
            "dst row 0 should be untouched (zero buffer)"
        );
        assert_eq!(
            vf_vec[0], 0.0_f32,
            "dst row 0 V should be untouched (zero buffer)"
        );
    }

    #[test]
    fn kvcache_adopt_row_from_shape_mismatch_err() {
        // src has different n_kv_heads → adopt_row_from must Err.
        let src = KVCache::new(
            1,
            8, /* different n_kv_heads */
            256,
            256,
            Dtype::Float32,
            1024,
        );
        let mut dst = KVCache::new(2, 4, 256, 256, Dtype::Float32, 1024);
        let r = dst.adopt_row_from(&src, 1, 0);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(
            msg.contains("mismatch") || msg.contains("shape"),
            "msg should mention shape mismatch; got: {msg}"
        );
    }

    #[test]
    fn kvcache_adopt_row_from_out_of_bounds_err() {
        // Case 1: dst_row >= self.batch
        let src = KVCache::new(1, 4, 256, 256, Dtype::Float32, 1024);
        let mut dst = KVCache::new(2, 4, 256, 256, Dtype::Float32, 1024);
        let r = dst.adopt_row_from(&src, 2, 0);
        assert!(r.is_err(), "dst_row=2 with batch=2 should Err");
        let msg = format!("{}", r.unwrap_err());
        assert!(
            msg.contains("dst_row") || msg.contains("batch"),
            "msg should mention dst_row OOB; got: {msg}"
        );

        // Case 2: src_row >= src.batch
        let src2 = KVCache::new(1, 4, 256, 256, Dtype::Float32, 1024);
        let mut dst2 = KVCache::new(2, 4, 256, 256, Dtype::Float32, 1024);
        let r2 = dst2.adopt_row_from(&src2, 0, 1);
        assert!(r2.is_err(), "src_row=1 with src.batch=1 should Err");
        let msg2 = format!("{}", r2.unwrap_err());
        assert!(
            msg2.contains("src_row") || msg2.contains("batch"),
            "msg should mention src_row OOB; got: {msg2}"
        );

        // Case 3: src.offsets[src_row] > self.cap
        // src writes 8 tokens (offset=8); dst has cap=4. adopt_row_from must Err.
        let mut src3 = KVCache::new(1, 4, 256, 256, Dtype::Float32, 1024);
        let n_per_row = (4 * 8 * 256) as usize;
        let k_data: Vec<f32> = std::iter::repeat_n(1.0_f32, n_per_row).collect();
        let v_data: Vec<f32> = std::iter::repeat_n(1.0_f32, n_per_row).collect();
        let k: Array = (&k_data[..], (1_i32, 4_i32, 8_i32, 256_i32))
            .try_into()
            .unwrap();
        let v: Array = (&v_data[..], (1_i32, 4_i32, 8_i32, 256_i32))
            .try_into()
            .unwrap();
        src3.update_and_fetch(&k, &v, &[8]).expect("src3 write");
        // dst with cap=4 (< src's offset=8) → adopt_row_from should Err.
        let mut dst3 = KVCache::new(2, 4, 256, 256, Dtype::Float32, 4 /* cap=4 */);
        let r3 = dst3.adopt_row_from(&src3, 0, 0);
        assert!(r3.is_err(), "src.offsets=8 > self.cap=4 should Err");
        let msg3 = format!("{}", r3.unwrap_err());
        assert!(
            msg3.contains("cap"),
            "msg should mention cap exceeded; got: {msg3}"
        );
    }

    #[test]
    fn kvcache_adopt_row_from_dtype_mismatch_err() {
        // src: Bfloat16; dst: Float32 → adopt_row_from must Err.
        let src = KVCache::new(1, 4, 256, 256, Dtype::Bfloat16, 1024);
        let mut dst = KVCache::new(2, 4, 256, 256, Dtype::Float32, 1024);
        let r = dst.adopt_row_from(&src, 1, 0);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(
            msg.contains("mismatch") || msg.contains("dtype"),
            "msg should mention dtype mismatch; got: {msg}"
        );
    }

    mod prefix_lineage {
        use super::*;
        use crate::core::cache::prefix_segments::{
            PrefixLineage, PrefixLineageRef, PrefixSegmentId, PrefixSegmentLayout,
        };
        use crate::core::cache::PagedKvBlockOwner;

        fn lineage(stops: &[i32]) -> PrefixLineage {
            let mut start = 0;
            let refs = stops
                .iter()
                .map(|&stop| {
                    let r = PrefixLineageRef {
                        id: PrefixSegmentId::new(),
                        start,
                        stop,
                        segment_stop: stop,
                        window: false,
                    };
                    start = stop;
                    r
                })
                .collect();
            PrefixLineage {
                layout: PrefixSegmentLayout("test-layout".to_owned()),
                refs,
            }
        }

        fn paged(batch: i32, block_size: i32) -> KVCache {
            KVCache::new(batch, 1, 2, 2, Dtype::Float32, 1024)
                .with_paged(block_size, 64)
                .expect("paged cache")
        }

        fn fill(cache: &mut KVCache, lens: &[i32]) {
            let batch = lens.len() as i32;
            let seq = lens.iter().copied().max().unwrap_or(0);
            let data: Vec<f32> = (0..batch * seq * 2).map(|i| i as f32).collect();
            let k: Array = (data.as_slice(), (batch, 1_i32, seq, 2_i32))
                .try_into()
                .unwrap();
            cache.update_and_fetch(&k, &k, lens).expect("fill cache");
        }

        fn covered(cache: &KVCache, row: usize) -> Option<i32> {
            cache.prefix_lineage(row).map(PrefixLineage::covered_len)
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_set_is_cut_to_row_offset() {
            let mut c = paged(1, 128);
            fill(&mut c, &[300]);
            c.set_prefix_lineage(0, Some(lineage(&[256, 512])));
            assert_eq!(covered(&c, 0), Some(256));
            c.set_prefix_lineage(0, None);
            assert_eq!(covered(&c, 0), None);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_cleared_on_reset() {
            let mut c = paged(2, 128);
            fill(&mut c, &[512, 512]);
            c.set_prefix_lineage(0, Some(lineage(&[256, 512])));
            c.set_prefix_lineage(1, Some(lineage(&[512])));
            c.reset();
            assert_eq!(covered(&c, 0), None);
            assert_eq!(covered(&c, 1), None);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_truncated_on_snapshot_restore() {
            let mut c = paged(1, 128);
            fill(&mut c, &[300]);
            let snapshot = c.snapshot();
            fill(&mut c, &[212]);
            assert_eq!(c.offsets(), &[512]);
            c.set_prefix_lineage(0, Some(lineage(&[256, 512])));
            assert_eq!(covered(&c, 0), Some(512));
            c.restore(&snapshot).expect("restore snapshot");
            assert_eq!(covered(&c, 0), Some(256));
            assert_eq!(c.prefix_lineage(0).expect("lineage").refs.len(), 1);
        }

        /// Dense rollback reverts K/V below the snapshot offset as well, so a
        /// record made after the snapshot cannot be trusted at all.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_cleared_on_dense_snapshot_restore() {
            let mut c = KVCache::new(1, 1, 2, 2, Dtype::Float32, 1024);
            fill(&mut c, &[300]);
            let snapshot = c.snapshot();
            assert!(snapshot.restores_dense_storage());
            fill(&mut c, &[212]);
            c.set_prefix_lineage(0, Some(lineage(&[256, 512])));
            c.restore(&snapshot).expect("restore snapshot");
            assert_eq!(covered(&c, 0), None);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_truncated_on_restore_offsets() {
            let mut c = paged(2, 128);
            fill(&mut c, &[512, 512]);
            c.set_prefix_lineage(0, Some(lineage(&[256, 512])));
            c.set_prefix_lineage(1, Some(lineage(&[256, 512])));
            c.restore_offsets(&[300, 512]).expect("restore offsets");
            assert_eq!(covered(&c, 0), Some(256));
            assert_eq!(covered(&c, 1), Some(512));
        }

        /// TurboQuant caches have no page size; truncation uses the
        /// lineage's own boundaries, which are multiples of the block size.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_truncated_on_turboquant_restore_offsets() {
            let mut c = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16)
                .with_step(16)
                .with_turboquant(TurboQuantKVBits::K4V4)
                .expect("enable turboquant");
            let data: Vec<f32> = (0..(2 * 12 * 8)).map(|i| (i as f32 * 0.1).sin()).collect();
            let k: Array = (data.as_slice(), (1_i32, 2_i32, 12_i32, 8_i32))
                .try_into()
                .unwrap();
            c.update_and_fetch(&k, &k, &[12])
                .expect("turboquant update");
            c.set_prefix_lineage(0, Some(lineage(&[4, 8, 12])));
            c.restore_offsets(&[10]).expect("restore offsets");
            assert_eq!(covered(&c, 0), Some(8));
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_follows_adopted_row() {
            let mut src = paged(1, 128);
            fill(&mut src, &[512]);
            let recorded = lineage(&[256, 512]);
            src.set_prefix_lineage(0, Some(recorded.clone()));
            let mut dst = paged(2, 128);
            fill(&mut dst, &[256, 256]);
            let kept = lineage(&[256]);
            dst.set_prefix_lineage(0, Some(kept.clone()));
            dst.set_prefix_lineage(1, Some(lineage(&[128])));
            dst.adopt_row_from(&src, 1, 0).expect("adopt row");
            assert_eq!(dst.prefix_lineage(1), Some(&recorded));
            assert_eq!(dst.prefix_lineage(0), Some(&kept));

            let empty = paged(1, 128);
            dst.adopt_row_from(&empty, 0, 0).expect("adopt empty row");
            assert_eq!(dst.prefix_lineage(0), None);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_cleared_when_paged_owner_released() {
            let mut c = paged(2, 128);
            c.bind_paged_execution_rows(&[
                PagedKvBlockOwner::Request(1),
                PagedKvBlockOwner::Request(2),
            ])
            .expect("bind owners");
            fill(&mut c, &[512, 512]);
            c.set_prefix_lineage(0, Some(lineage(&[512])));
            c.set_prefix_lineage(1, Some(lineage(&[512])));
            assert!(c
                .release_paged_owner(PagedKvBlockOwner::Request(1))
                .expect("release owner"));
            assert_eq!(covered(&c, 0), None);
            assert_eq!(covered(&c, 1), Some(512));
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_moves_with_owner_when_storage_reused() {
            let owners = [PagedKvBlockOwner::Request(1)];
            let mut src = paged(1, 128);
            src.bind_paged_execution_rows(&owners).expect("bind src");
            fill(&mut src, &[512]);
            src.set_prefix_lineage(0, Some(lineage(&[512])));
            let mut dst = paged(1, 128);
            fill(&mut dst, &[256]);
            dst.set_prefix_lineage(0, Some(lineage(&[256])));
            assert!(dst
                .reuse_paged_storage_from(&mut src, &owners)
                .expect("reuse storage"));
            assert_eq!(dst.offsets(), &[512]);
            // dst's own record described pages it no longer has; the row now
            // holds owner 1's pages and keeps owner 1's record.
            assert_eq!(covered(&dst, 0), Some(512));
            assert_eq!(covered(&src, 0), None);
        }

        /// Paged row add/remove goes through storage reuse: rows of owners
        /// that were bound in the source keep their record, new owners start
        /// empty.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_kept_for_same_owner_when_storage_reused() {
            let a = PagedKvBlockOwner::Request(1);
            let b = PagedKvBlockOwner::Request(2);
            let new_owner = PagedKvBlockOwner::Request(3);
            let mut src = paged(2, 128);
            src.bind_paged_execution_rows(&[a, b]).expect("bind src");
            fill(&mut src, &[256, 512]);
            let recorded_a = lineage(&[256]);
            let recorded_b = lineage(&[256, 512]);
            src.set_prefix_lineage(0, Some(recorded_a.clone()));
            src.set_prefix_lineage(1, Some(recorded_b.clone()));
            let mut dst = paged(1, 128);
            fill(&mut dst, &[128]);
            dst.set_prefix_lineage(0, Some(lineage(&[128])));

            assert!(dst
                .reuse_paged_storage_from(&mut src, &[b, new_owner, a])
                .expect("reuse storage"));
            assert_eq!(dst.offsets(), &[512, 0, 256]);
            assert_eq!(dst.prefix_lineage(0), Some(&recorded_b));
            assert_eq!(dst.prefix_lineage(1), None);
            assert_eq!(dst.prefix_lineage(2), Some(&recorded_a));
            assert_eq!(covered(&src, 0), None);
            assert_eq!(covered(&src, 1), None);
        }

        /// A reuse rejected by its preflight moves no pages, so both sides
        /// keep their records (failures after pages move clear them).
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_unchanged_when_storage_reuse_rejected() {
            let mut src = paged(1, 128);
            fill(&mut src, &[256]);
            src.set_prefix_lineage(0, Some(lineage(&[256])));
            let mut dst = paged(1, 128);
            fill(&mut dst, &[128]);
            dst.set_prefix_lineage(0, Some(lineage(&[128])));
            let duplicate = PagedKvBlockOwner::Request(9);
            assert!(dst
                .reuse_paged_storage_from(&mut src, &[duplicate, duplicate])
                .is_err());
            assert_eq!(src.offsets(), &[256]);
            assert_eq!(dst.offsets(), &[128]);
            assert_eq!(covered(&src, 0), Some(256));
            assert_eq!(covered(&dst, 0), Some(128));
        }

        /// Rebinding moves rows between owners; a row keeps the record of the
        /// owner it is now bound to, and rows of other owners start empty.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_follows_owner_on_rebind() {
            let a = PagedKvBlockOwner::Request(1);
            let b = PagedKvBlockOwner::Request(2);
            let c_owner = PagedKvBlockOwner::Request(3);
            let mut c = paged(2, 128);
            c.bind_paged_execution_rows(&[a, b]).expect("bind a b");
            fill(&mut c, &[256, 512]);
            c.set_prefix_lineage(0, Some(lineage(&[256])));
            let recorded_b = lineage(&[512]);
            c.set_prefix_lineage(1, Some(recorded_b.clone()));
            c.bind_paged_execution_rows(&[b, c_owner, a])
                .expect("rebind b c a");
            assert_eq!(c.prefix_lineage(0), Some(&recorded_b));
            assert_eq!(covered(&c, 1), None);
            // `a` was bound before the rebind, so it keeps its record.
            assert_eq!(covered(&c, 2), Some(256));
            c.bind_paged_execution_rows(&[c_owner])
                .expect("bind c only");
            c.bind_paged_execution_rows(&[a, b]).expect("rebind a b");
            // Unbound owners lose their record; unknown is the safe answer.
            assert_eq!(covered(&c, 0), None);
            assert_eq!(covered(&c, 1), None);
        }

        /// Narrowing to a row appends to that row only and leaves every row
        /// bound with its record, whether or not the closure succeeds.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn paged_row_view_appends_in_place_and_restores_every_row() {
            let mut c = paged(2, 128);
            fill(&mut c, &[256, 512]);
            c.set_prefix_lineage(0, Some(lineage(&[256])));
            c.set_prefix_lineage(1, Some(lineage(&[512])));
            let copies = |c: &KVCache| c.paged_physical_stats().unwrap().adopt_page_copies;
            let before = copies(&c);
            c.with_paged_row(1, |row| {
                assert_eq!(row.offsets(), &[512]);
                fill(row, &[1]);
                Ok(())
            })
            .expect("append through the row view");
            assert_eq!(c.offsets(), &[256, 513]);
            assert_eq!(copies(&c), before);
            c.with_paged_row(0, |_| -> crate::Result<()> { anyhow::bail!("stop") })
                .expect_err("the closure's error");
            assert_eq!(c.offsets(), &[256, 513]);
            assert_eq!(covered(&c, 0), Some(256));
            assert_eq!(covered(&c, 1), Some(512));
            assert!(c.with_paged_row(2, |_| Ok(())).is_err());
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_follows_forked_owner() {
            let source = PagedKvBlockOwner::Request(1);
            let destination = PagedKvBlockOwner::Request(2);
            let mut c = paged(2, 128);
            c.bind_paged_execution_rows(&[source, destination])
                .expect("bind owners");
            fill(&mut c, &[512, 0]);
            let recorded = lineage(&[256, 512]);
            c.set_prefix_lineage(0, Some(recorded.clone()));
            c.set_prefix_lineage(1, Some(lineage(&[])));
            assert!(c
                .validate_paged_owner_fork(source, destination)
                .expect("validate fork"));
            assert!(c.fork_paged_owner_prevalidated(source, destination));
            assert_eq!(c.offsets(), &[512, 512]);
            assert_eq!(c.prefix_lineage(1), Some(&recorded));
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_cleared_when_immutable_prefix_installed() {
            let source = PagedKvBlockOwner::Request(1);
            let destination = PagedKvBlockOwner::Request(2);
            let pin = PagedKvBlockOwner::Immutable(100);
            let mut c = paged(2, 4);
            c.bind_paged_execution_rows(&[source, destination])
                .expect("bind owners");
            fill(&mut c, &[8, 0]);
            let handle = c
                .validate_paged_immutable_block_pin(source, 0, pin)
                .expect("validate pin")
                .expect("paged");
            assert!(c.pin_paged_immutable_block_prevalidated(pin, handle));
            c.set_prefix_lineage(0, Some(lineage(&[8])));
            c.set_prefix_lineage(1, Some(lineage(&[])));
            assert!(c
                .validate_paged_immutable_prefix_install(destination, &[handle])
                .expect("validate install"));
            assert!(c.install_paged_immutable_prefix_prevalidated(destination, &[handle]));
            assert_eq!(c.offsets(), &[8, 4]);
            assert_eq!(covered(&c, 0), Some(8));
            assert_eq!(covered(&c, 1), None);
        }

        /// Switching storage kind re-encodes (TurboQuant) or re-pages the
        /// existing K/V, so no earlier record describes it.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_cleared_when_storage_kind_changes() {
            let mut c = KVCache::new(1, 1, 2, 2, Dtype::Float32, 1024);
            fill(&mut c, &[8]);
            c.set_prefix_lineage(0, Some(lineage(&[8])));
            c.enable_paged(4, 8).expect("enable paged");
            assert_eq!(covered(&c, 0), None);

            let mut tq = KVCache::new(1, 2, 8, 8, Dtype::Float32, 16).with_step(16);
            let data: Vec<f32> = (0..(2 * 8 * 8)).map(|i| (i as f32 * 0.1).cos()).collect();
            let k: Array = (data.as_slice(), (1_i32, 2_i32, 8_i32, 8_i32))
                .try_into()
                .unwrap();
            tq.update_and_fetch(&k, &k, &[8]).expect("dense fill");
            tq.set_prefix_lineage(0, Some(lineage(&[8])));
            tq.enable_turboquant(TurboQuantKVBits::K4V4)
                .expect("enable turboquant");
            assert_eq!(covered(&tq, 0), None);
        }

        /// Restoring a stored prefix replaces the row's K/V; the caller sets
        /// the new record only after the whole restore succeeded.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn lineage_cleared_when_prefix_restored() {
            let mut source = paged(1, 128);
            fill(&mut source, &[256]);
            let layer = source.paged_prefix_layer_for_row_on(0, ()).expect("export");
            let mut c = paged(2, 128);
            fill(&mut c, &[512, 512]);
            c.set_prefix_lineage(0, Some(lineage(&[512])));
            c.set_prefix_lineage(1, Some(lineage(&[512])));
            c.restore_paged_prefix_layer_for_row_on(&layer, 0, 256, ())
                .expect("restore row");
            assert_eq!(covered(&c, 0), None);
            assert_eq!(covered(&c, 1), Some(512));
            c.set_prefix_lineage(0, Some(lineage(&[256])));
            c.restore_paged_prefix_layer_for_rows_on(&layer, &[0, 1], 256, ())
                .expect("restore rows");
            assert_eq!(covered(&c, 0), None);
            assert_eq!(covered(&c, 1), None);

            let mut dense = KVCache::new(1, 1, 2, 2, Dtype::Float32, 1024);
            fill(&mut dense, &[8]);
            dense.set_prefix_lineage(0, Some(lineage(&[8])));
            let (k, v, _) = dense
                .dense_prefix_layer_for_row_on(0, ())
                .expect("export dense");
            dense
                .restore_dense_prefix_layer_for_row_on(&k, &v, 0, 8, ())
                .expect("restore dense");
            assert_eq!(covered(&dense, 0), None);
        }
    }

    mod windowed {
        use super::*;

        const WINDOW: i32 = 16;
        const ROLLBACK: i32 = 4;

        fn windowed(batch: i32, cap: i32) -> KVCache {
            KVCache::new(batch, 1, 2, 2, Dtype::Float32, cap).with_window(WINDOW, ROLLBACK)
        }

        /// Keys whose value is their absolute position; values are ten times it.
        fn tokens(starts: &[i32], n: i32) -> (Array, Array) {
            let batch = starts.len() as i32;
            let mut k = Vec::new();
            for &start in starts {
                for j in 0..n {
                    k.extend([(start + j) as f32; 2]);
                }
            }
            let v: Vec<f32> = k.iter().map(|x| x * 10.0).collect();
            (
                (k.as_slice(), (batch, 1_i32, n, 2_i32)).try_into().unwrap(),
                (v.as_slice(), (batch, 1_i32, n, 2_i32)).try_into().unwrap(),
            )
        }

        /// Row `row` of a fetched `[batch, 1, n, 2]` array, one value per key.
        fn row_values(a: &Array, row: usize) -> Vec<f32> {
            let n = a.shape().as_slice()[2] as usize;
            let all: Vec<f32> = a.to_vec().unwrap();
            (0..n).map(|j| all[(row * n + j) * 2]).collect()
        }

        /// Append `n` tokens to a one-row cache and check the fetched keys
        /// are the positions `[base, offset)` in order.
        fn append(cache: &mut KVCache, n: i32) {
            let start = cache.offsets()[0];
            let (k, v) = tokens(&[start], n);
            let (kf, vf) = cache.update_and_fetch(&k, &v, &[n]).expect("append");
            let base = cache.bases()[0];
            let expected: Vec<f32> = (base..start + n).map(|p| p as f32).collect();
            assert_eq!(row_values(&kf, 0), expected);
            let expected_v: Vec<f32> = expected.iter().map(|x| x * 10.0).collect();
            assert_eq!(row_values(&vf, 0), expected_v);
            // Every key the first new query can attend to is still there.
            assert!(base <= (start - (WINDOW - 1)).max(0));
        }

        fn capacity(cache: &KVCache) -> i32 {
            cache.keys.as_ref().map_or(0, |k| k.shape().as_slice()[2])
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn keeps_the_window_in_order_while_storage_stays_bounded() {
            let mut c = windowed(1, 100_000);
            for n in [40, 40, 1, 1, 7, 300, 1] {
                append(&mut c, n);
            }
            for _ in 0..600 {
                append(&mut c, 1);
            }
            assert_eq!(c.offsets(), &[990]);
            assert!(c.bases()[0] >= 990 - 512);
            // The widest write was 300 tokens.
            assert!(capacity(&c) <= 512, "capacity {}", capacity(&c));
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn a_short_row_is_stored_like_a_full_history() {
            let mut c = windowed(1, 12);
            for n in [5, 1, 1, 5] {
                append(&mut c, n);
            }
            assert_eq!(c.bases(), &[0]);
            assert_eq!(capacity(&c), 12);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn rolls_back_rows_appended_one_at_a_time() {
            let mut c = windowed(1, 100_000);
            for _ in 0..500 {
                append(&mut c, 1);
                let before = c.offsets()[0];
                // Verification rows, then all but the first rejected.
                for _ in 0..ROLLBACK {
                    append(&mut c, 1);
                }
                c.restore_offsets(&[before + 1]).expect("roll back");
            }
            assert_eq!(c.offsets(), &[1000]);
            append(&mut c, 3);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn refuses_a_rollback_past_what_it_kept() {
            let mut c = windowed(1, 100_000);
            for _ in 0..400 {
                append(&mut c, 1);
            }
            let base = c.bases()[0];
            assert!(base > 0);
            let error = c
                .restore_offsets(&[base + WINDOW - 2])
                .expect_err("window no longer whole");
            assert!(error.to_string().contains("no longer holds"), "{error}");
            assert_eq!(c.offsets(), &[400]);
            c.restore_offsets(&[base + WINDOW - 1])
                .expect("still whole");
            c.restore_offsets(&[0]).expect("empty row");
            assert_eq!(c.bases(), &[0]);
            append(&mut c, 3);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn dense_snapshot_restores_storage_and_base() {
            let mut c = windowed(1, 100_000);
            for _ in 0..100 {
                append(&mut c, 1);
            }
            let snapshot = c.snapshot();
            let base = c.bases()[0];
            for _ in 0..200 {
                append(&mut c, 1);
            }
            assert!(c.bases()[0] > base);
            c.restore(&snapshot).expect("restore");
            assert_eq!((c.offsets(), c.bases()), (&[100][..], &[base][..]));
            append(&mut c, 2);
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn rows_of_a_batch_keep_their_own_bases() {
            let mut one = windowed(1, 100_000);
            for _ in 0..300 {
                append(&mut one, 1);
            }
            let mut batch = windowed(2, 100_000);
            batch.adopt_row_from(&one, 1, 0).expect("adopt long row");
            assert_eq!(batch.offsets(), &[0, 300]);
            assert_eq!(batch.bases()[1], 300 - (WINDOW - 1 + ROLLBACK));
            for step in 0..200 {
                let (k, v) = tokens(&[step, 300 + step], 1);
                let (kf, _) = batch.update_and_fetch(&k, &v, &[1, 1]).expect("step");
                for row in 0..2 {
                    let (base, offset) = (batch.bases()[row], batch.offsets()[row]);
                    let held = (offset - base) as usize;
                    let expected: Vec<f32> = (base..offset).map(|p| p as f32).collect();
                    assert_eq!(row_values(&kf, row)[..held], expected[..]);
                    assert!(base <= (offset - WINDOW).max(0));
                }
            }
            assert!(capacity(&batch) <= 256);

            let mut back = windowed(1, 100_000);
            back.adopt_row_from(&batch, 0, 1).expect("adopt back");
            assert_eq!(back.offsets(), &[500]);
            append(&mut back, 1);

            let mut full = KVCache::new(1, 1, 2, 2, Dtype::Float32, 100_000);
            let error = full
                .adopt_row_from(&batch, 0, 1)
                .expect_err("history is gone");
            assert!(error.to_string().contains("whole history"), "{error}");
        }

        #[test]
        #[serial_test::serial(mlx_metal)]
        fn exports_and_restores_the_keys_it_holds() {
            let mut c = windowed(1, 100_000);
            for _ in 0..300 {
                append(&mut c, 1);
            }
            let (k, v, len) = c.dense_prefix_layer_for_row_on(0, ()).expect("export");
            assert_eq!(len, 300);
            assert_eq!(k.shape().as_slice()[2], 300 - c.bases()[0]);

            let mut restored = windowed(1, 100_000);
            restored
                .restore_dense_prefix_layer_for_row_on(&k, &v, 0, 300, ())
                .expect("restore the held run");
            assert_eq!(restored.offsets(), &[300]);
            append(&mut restored, 2);

            // A whole prefix restores too; only the window's share is kept.
            let (k, v) = tokens(&[0], 300);
            let mut from_full = windowed(1, 100_000);
            from_full
                .restore_dense_prefix_segments_for_row_on(
                    &[
                        (
                            &slice_strided_on(&k, [0, 0, 0, 0], [1, 1, 290, 2], [1, 1, 1, 1], ())
                                .unwrap(),
                            &slice_strided_on(&v, [0, 0, 0, 0], [1, 1, 290, 2], [1, 1, 1, 1], ())
                                .unwrap(),
                        ),
                        (
                            &slice_strided_on(&k, [0, 0, 290, 0], [1, 1, 300, 2], [1, 1, 1, 1], ())
                                .unwrap(),
                            &slice_strided_on(&v, [0, 0, 290, 0], [1, 1, 300, 2], [1, 1, 1, 1], ())
                                .unwrap(),
                        ),
                    ],
                    0,
                    300,
                    (),
                )
                .expect("restore a whole prefix");
            assert_eq!(from_full.bases(), &[300 - (WINDOW - 1 + ROLLBACK)]);
            append(&mut from_full, 2);

            // A full-history cache cannot take the held run alone.
            let mut full = KVCache::new(1, 1, 2, 2, Dtype::Float32, 100_000);
            let (k, v, _) = c.dense_prefix_layer_for_row_on(0, ()).expect("export");
            assert!(full
                .restore_dense_prefix_layer_for_row_on(&k, &v, 0, 300, ())
                .is_err());
        }

        /// A stored entry's run starts at a block boundary, which can lie
        /// before what the window needs. The restored row keeps it all: the
        /// row's next export starts at that boundary or after it.
        #[test]
        #[serial_test::serial(mlx_metal)]
        fn restores_the_whole_stored_run_of_a_window() {
            let stored_from = 300 - (WINDOW - 1 + ROLLBACK) - 5;
            let (k, v) = tokens(&[stored_from], 300 - stored_from);
            let mut restored = windowed(1, 100_000);
            restored
                .restore_dense_prefix_layer_for_row_on(&k, &v, 0, 300, ())
                .expect("restore the stored run");
            assert_eq!(restored.bases(), &[stored_from]);
            assert_eq!(restored.offsets(), &[300]);
            append(&mut restored, 2);
            let (k, _) = restored
                .owned_dense_range_for_row_on(0, stored_from, 302, ())
                .expect("the run from its boundary on");
            let expected: Vec<f32> = (stored_from..302).map(|p| p as f32).collect();
            assert_eq!(row_values(&k, 0), expected);
        }

        #[test]
        fn paged_and_packed_storage_keep_the_whole_history() {
            let mut c = windowed(1, 1024);
            c.enable_paged(128, 16).expect("paged");
            assert_eq!(c.window(), 0);
        }
    }
}
