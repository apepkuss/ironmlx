//! Read-only expert paging with bounded resident storage and explicit leases.
//! A cache entry cannot be evicted while a packed execution batch pins it.
//! Callers evaluate the resulting output before dropping the batch lease;
//! CPU readers and one bounded known-route prefetch never construct MLX arrays.
use super::{
    paging_stats::{elapsed_us, PagingTelemetry},
    tensor_file::{ModelTensorFiles, RawRows},
    weights::{QuantMeta, QuantMode},
};
use anyhow::{ensure, Context, Result};
use mlx::{Array, StreamOrDevice};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{atomic::Ordering::Relaxed, mpsc, Arc, Mutex},
    time::Instant,
};

const ENTRY_OVERHEAD: usize = 2048;

#[derive(Clone)]
pub struct ExpertTableSpec {
    pub prefix: String,
    pub experts: u32,
    pub hidden: i32,
    pub intermediate: i32,
    pub quant: QuantMeta,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn fixture() -> (Fixture, Arc<ModelTensorFiles>, ExpertTableSpec) {
        let directory =
            std::env::temp_dir().join(format!("ironmlx-expert-cache-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        let spec = ExpertTableSpec {
            prefix: "experts".into(),
            experts: 3,
            hidden: 64,
            intermediate: 32,
            quant: QuantMeta {
                group_size: 32,
                bits: 4,
                mode: QuantMode::Affine,
            },
        };
        for (projection, output, input) in [
            ("gate_proj", 32, 64),
            ("up_proj", 32, 64),
            ("down_proj", 64, 32),
        ] {
            for (suffix, dtype, columns, item) in [
                ("weight", "U32", input / 8, 4),
                ("scales", "BF16", input / 32, 2),
                ("biases", "BF16", input / 32, 2),
            ] {
                let start = payload.len();
                for expert in 0..3 {
                    for _ in 0..output * columns {
                        if item == 4 {
                            payload.extend_from_slice(&(0x11111111u32 * expert).to_le_bytes());
                        } else {
                            payload.extend_from_slice(
                                &(if suffix == "scales" { 0x3f80u16 } else { 0 }).to_le_bytes(),
                            );
                        }
                    }
                }
                header.insert(
                    format!("experts.{projection}.{suffix}"),
                    serde_json::json!({
                    "dtype":dtype,"shape":[3,output,columns],"data_offsets":[start,payload.len()]}),
                );
            }
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(payload);
        std::fs::write(directory.join("model.safetensors"), bytes).unwrap();
        let files = Arc::new(ModelTensorFiles::open(&directory).unwrap());
        (Fixture(directory), files, spec)
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn published_bytes_track_distinct_leases_across_batches_and_eviction() -> Result<()> {
        let (_fixture, files, spec) = fixture();
        let mut cache = PagedExperts::new(
            files,
            vec![spec.clone(), spec],
            2 * 5888,
            16 * 1024,
            2 * 3840,
        )?;
        let check = |cache: &PagedExperts, entries, pins| {
            cache.finished_batch();
            let t = &cache.telemetry().experts;
            assert_eq!(t.payload_bytes.load(Relaxed), entries * 3840u64);
            assert_eq!(t.pinned_bytes.load(Relaxed), pins * 5888u64);
            assert_eq!(cache.pin_candidates.lock().unwrap().len() as u64, pins);
        };
        let first = cache.lease(0, 0)?;
        let batch = cache.pack(0, &[0], ().into())?;
        cache.defer(batch);
        let other = cache.lease(1, 0)?;
        check(&cache, 2, 2);
        drop(first);
        check(&cache, 2, 2);
        cache.release_deferred();
        check(&cache, 2, 1);
        drop(other);
        check(&cache, 2, 0);
        let renewed = cache.lease(0, 0)?;
        check(&cache, 2, 1);
        drop(renewed);
        // Evict a previously published pin before the next publication.
        drop(cache.lease(0, 1)?);
        let last = cache.lease(0, 2)?;
        check(&cache, 2, 1);
        drop(last);
        check(&cache, 2, 0);
        Ok(())
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn pinned_experts_block_eviction_and_release_allows_bounded_progress() {
        let (_fixture, files, spec) = fixture();
        let mut cache = PagedExperts::new(files, vec![spec], 5888, 16 * 1024, 3840).unwrap();
        assert_eq!(cache.max_batch_experts(0).unwrap(), 1);
        let pinned = cache.lease(0, 0).unwrap();
        assert!(cache.lease(0, 1).is_err());
        assert_eq!(cache.stats().charged_bytes, 5888);
        let hit = cache.lease(0, 0).unwrap();
        drop(hit);
        drop(pinned);
        let next = cache.lease(0, 1).unwrap();
        assert_eq!(next.arrays.gate_up[0].shape().as_slice(), [1, 64, 8]);
        assert!(next.arrays.gate_up[0]
            .to_vec::<u32>()
            .unwrap()
            .iter()
            .all(|&n| n == 0x11111111));
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().peak_charged_bytes, 5888);
        drop(next);
        let batch = cache.pack(0, &[2], ().into()).unwrap();
        assert!(cache.lease(0, 0).is_err());
        drop(batch);
        assert!(cache.lease(0, 0).is_ok());
        assert_eq!(cache.stats().charged_bytes, 5888);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn shrinking_evicts_unpinned_entries_and_keeps_one_entry_of_budget() {
        let (_fixture, files, spec) = fixture();
        let mut cache = PagedExperts::new(files, vec![spec], 3 * 5888, 16 * 1024, 3840).unwrap();
        let pinned = cache.lease(0, 0).unwrap();
        drop(cache.lease(0, 1).unwrap());
        drop(cache.lease(0, 2).unwrap());
        assert_eq!(cache.shrink_to(1), 2 * 5888);
        assert_eq!(cache.stats().charged_bytes, 5888);
        assert_eq!(cache.shrink_to(0), 0);
        assert!(cache.lease(0, 1).is_err());
        drop(pinned);
        assert!(cache.lease(0, 1).is_ok());
        assert_eq!(cache.stats().charged_bytes, 5888);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn evicting_bytes_frees_the_oldest_entries_and_keeps_the_budget() {
        let (_fixture, files, spec) = fixture();
        let mut cache = PagedExperts::new(files, vec![spec], 3 * 5888, 16 * 1024, 3840).unwrap();
        let pinned = cache.lease(0, 0).unwrap();
        drop(cache.lease(0, 1).unwrap());
        drop(cache.lease(0, 2).unwrap());
        assert_eq!(cache.evict_bytes(0), 0);
        assert_eq!(cache.evict_bytes(1), 5888);
        assert_eq!(cache.evict_bytes(usize::MAX), 5888);
        assert_eq!(cache.evict_bytes(1), 0);
        drop(pinned);
        drop(cache.lease(0, 1).unwrap());
        drop(cache.lease(0, 2).unwrap());
        assert_eq!(cache.stats().charged_bytes, 3 * 5888);
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn rejects_bad_budgets_and_invalid_working_sets_before_reading_payload() {
        let (_fixture, files, spec) = fixture();
        assert!(PagedExperts::new(
            Arc::clone(&files),
            vec![spec.clone()],
            5887,
            16 * 1024,
            3840
        )
        .is_err());
        assert!(
            PagedExperts::new(Arc::clone(&files), vec![spec.clone()], 5888, 1024, 3840).is_err()
        );
        let mut cache =
            PagedExperts::new(files, vec![spec], 2 * 5888, 16 * 1024, 2 * 3840).unwrap();
        for ids in [&[][..], &[0, 0][..], &[0, 3][..], &[0, 1, 2][..]] {
            assert!(cache.pack(0, ids, ().into()).is_err());
        }
        assert_eq!(cache.stats().misses, 0);
        let batch = cache.pack(0, &[2, 0], ().into()).unwrap();
        assert_eq!(batch.arrays.down[0].shape().as_slice(), [2, 64, 4]);
        assert_eq!(cache.stats().resident_experts, 2);
        drop(batch);
        let source = cache.files.tensors().next().unwrap().0.to_owned();
        assert!(cache.files.read_rows(&source, 3, 1, 4096).is_err());
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn advised_reads_restore_requested_order_and_respect_leases() -> Result<()> {
        let (_fixture, files, spec) = fixture();
        // Four expert payloads fit staging, forcing two separate reads.
        let store = Arc::new(Mutex::new(PagedExperts::new(
            files,
            vec![spec],
            3 * 5888,
            4 * 3840,
            3 * 3840,
        )?));
        let ids = [2, 0, 1];
        let batch = PagedExperts::pack_shared_inner::<true>(&store, 0, &ids, ().into())?;
        for array in [&batch.arrays.gate_up[0], &batch.arrays.down[0]] {
            let values = array.to_vec::<u32>()?;
            for (row, id) in values.chunks_exact(values.len() / 3).zip(ids) {
                assert!(row.iter().all(|&v| v == 0x11111111 * id));
            }
        }
        assert_eq!(store.lock().unwrap().stats().misses, 3);
        drop(batch);
        drop(PagedExperts::pack_shared_inner::<true>(
            &store,
            0,
            &ids,
            ().into(),
        )?);
        assert_eq!(store.lock().unwrap().stats().hits, 3);
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn prefill_scans_preserve_decode_hot_experts_and_prefetch_is_bounded() {
        use crate::core::paging_stats::{PagingPhase, PhaseGuard};
        let (_fixture, files, spec) = fixture();
        let store = Arc::new(Mutex::new(
            PagedExperts::new(files, vec![spec], 2 * 5888, 16 * 1024, 3840).unwrap(),
        ));
        {
            let _phase = PhaseGuard::enter(PagingPhase::Decode);
            for _ in 0..2 {
                drop(PagedExperts::pack_shared(&store, 0, &[0], ().into()).unwrap());
            }
        }
        {
            let _phase = PhaseGuard::enter(PagingPhase::Prefill);
            for id in [1, 2, 1, 2] {
                drop(PagedExperts::pack_shared(&store, 0, &[id], ().into()).unwrap());
            }
        }
        let mut cache = store.lock().unwrap();
        assert!(
            cache.entries.contains_key(&(0, 0)),
            "a prefill scan flushed the decode hot entry"
        );
        cache.prefetch(0, 1).unwrap();
        cache.prefetch(0, 2).unwrap();
        assert_eq!(cache.pending.as_ref().unwrap().key, (0, 1));
        drop(cache);
        drop(PagedExperts::pack_shared(&store, 0, &[1], ().into()).unwrap());
        let cache = store.lock().unwrap();
        assert!(cache.pending.is_none());
        assert_eq!(
            cache
                .telemetry
                .experts
                .current()
                .prefetch_hits
                .load(Relaxed),
            1
        );
        assert!(cache.stats().charged_bytes <= 2 * 5888);
    }
}

#[derive(Clone)]
pub struct ExpertArrays {
    pub gate_up: [Array; 3],
    pub down: [Array; 3],
}
pub struct ExpertLease {
    pub arrays: ExpertArrays,
    _pin: Arc<()>,
}
/// A compact working set. From `pack_shared` its arrays may still be lazy:
/// evaluate whatever reads them before dropping the batch, which unpins the
/// cached experts they join.
pub struct ExpertBatch {
    pub arrays: ExpertArrays,
    _leases: Vec<ExpertLease>,
}
struct Entry {
    arrays: ExpertArrays,
    pin: Arc<()>,
    age: u64,
    charge: usize,
    protected: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub charged_bytes: usize,
    pub peak_charged_bytes: usize,
    pub resident_experts: usize,
}

/// How often the residency of pinned entries is renewed, as for pinned
/// weights.
const RESIDENCY_REFRESH_MS: u32 = 500;

pub struct PagedExperts {
    files: Arc<ModelTensorFiles>,
    tables: Vec<ExpertTableSpec>,
    charges: Vec<usize>,
    entries: HashMap<(usize, u32), Entry>,
    /// Only leased entries can be pinned. New leases require exclusive access,
    /// but their last reference can disappear outside the cache. Recheck this
    /// subset at publication, keeping finished_batch callable through &self.
    pin_candidates: Mutex<HashSet<(usize, u32)>>,
    /// Entries by `(protected, age)`: oldest unprotected first, so the next
    /// victim never needs a walk past the protected ones.
    ages: BTreeMap<(bool, u64), (usize, u32)>,
    clock: u64,
    cache_bytes: usize,
    staging_bytes: usize,
    pack_bytes: usize,
    protected_bytes: usize,
    /// Decode batches whose forward has not been waited on yet.
    deferred: Vec<ExpertBatch>,
    scan_resistant: bool,
    stats: ExpertCacheStats,
    telemetry: Arc<PagingTelemetry>,
    pending: Option<PendingExpert>,
    prefetch_enabled: bool,
    /// Keep each cached expert GPU-resident. macOS otherwise compresses the
    /// colder entries when memory is tight; quantized weights do not shrink,
    /// so it spends CPU to free nothing and the next use waits to restore
    /// them. A pin ends when its entry is evicted and its buffers freed.
    resident: bool,
}

impl PagedExperts {
    pub fn new(
        files: Arc<ModelTensorFiles>,
        tables: Vec<ExpertTableSpec>,
        cache_bytes: usize,
        staging_bytes: usize,
        pack_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            !tables.is_empty(),
            "expert paging requires at least one adapted table"
        );
        let mut charges = Vec::new();
        for table in &tables {
            ensure!(
                table.experts > 0
                    && table.hidden > 0
                    && table.intermediate > 0
                    && table.quant.mode == QuantMode::Affine
                    && table.quant.bits == 4
                    && matches!(table.quant.group_size, 32 | 64 | 128)
                    && table.hidden % table.quant.group_size == 0
                    && table.intermediate % table.quant.group_size == 0,
                "unsupported paged expert quantization/geometry"
            );
            let mut bytes = 0usize;
            for (projection, output, input) in [
                ("gate_proj", table.intermediate, table.hidden),
                ("up_proj", table.intermediate, table.hidden),
                ("down_proj", table.hidden, table.intermediate),
            ] {
                for (suffix, dtype, columns) in [
                    ("weight", "U32", input / 8),
                    ("scales", "BF16", input / table.quant.group_size),
                    ("biases", "BF16", input / table.quant.group_size),
                ] {
                    let name = format!("{}.{}.{}", table.prefix, projection, suffix);
                    let info = files
                        .info(&name)
                        .with_context(|| format!("missing expert tensor {name}"))?;
                    ensure!(
                        info.dtype == dtype
                            && info.shape == [table.experts as u64, output as u64, columns as u64],
                        "paged expert checkpoint shape/dtype mismatch at {name}"
                    );
                    bytes = bytes
                        .checked_add(usize::try_from(info.bytes() / u64::from(table.experts))?)
                        .context("expert residency size overflow")?;
                }
            }
            let charge = bytes
                .checked_add(ENTRY_OVERHEAD)
                .context("expert entry charge overflow")?;
            ensure!(
                charge <= cache_bytes && bytes <= pack_bytes,
                "expert cache/pack reservation cannot fit one expert"
            );
            // Includes all raw projection rows, their fused replacement and
            // the safetensors decoder envelope while one projection loads.
            ensure!(
                bytes
                    .checked_mul(4)
                    .is_some_and(|peak| peak <= staging_bytes),
                "expert I/O staging reservation is below a complete bounded load"
            );
            charges.push(charge);
        }
        Ok(Self {
            files,
            tables,
            charges,
            entries: HashMap::new(),
            pin_candidates: Mutex::default(),
            ages: BTreeMap::new(),
            clock: 0,
            cache_bytes,
            staging_bytes,
            pack_bytes,
            protected_bytes: 0,
            deferred: Vec::new(),
            scan_resistant: match std::env::var("IRONMLX_FLASH_EXPERT_CACHE_POLICY")
                .unwrap_or_else(|_| "segmented".into())
                .as_str()
            {
                "segmented" => true,
                "lru" => false,
                _ => anyhow::bail!("IRONMLX_FLASH_EXPERT_CACHE_POLICY must be segmented or lru"),
            },
            resident: false,
            stats: ExpertCacheStats::default(),
            telemetry: Arc::new(PagingTelemetry::new(true)),
            pending: None,
            prefetch_enabled: match std::env::var("IRONMLX_FLASH_PREFETCH")
                .unwrap_or_else(|_| "auto".into())
                .as_str()
            {
                "auto" => true,
                "off" => false,
                _ => anyhow::bail!("IRONMLX_FLASH_PREFETCH must be auto or off"),
            },
        })
    }

    /// Pin entries GPU-resident as they are loaded (see `resident`).
    pub fn with_resident_entries(mut self, resident: bool) -> Self {
        // macOS drops residency soon after the GPU goes idle; renewing it
        // keeps the entries between requests too. Later starts are no-ops.
        if resident {
            if let Err(error) = mlx::memory::start_residency_refresh(RESIDENCY_REFRESH_MS) {
                tracing::warn!(%error, "expert cache residency refresh not started");
            }
        }
        self.resident = resident;
        self
    }
    pub fn with_telemetry(mut self, telemetry: Arc<PagingTelemetry>) -> Self {
        self.telemetry = telemetry;
        self.publish();
        self
    }
    pub fn telemetry(&self) -> &Arc<PagingTelemetry> {
        &self.telemetry
    }
    fn publish(&self) {
        let t = &self.telemetry.experts;
        t.budget_bytes.store(self.cache_bytes as u64, Relaxed);
        t.charged_bytes
            .store(self.stats.charged_bytes as u64, Relaxed);
        t.payload_bytes.store(
            (self.stats.charged_bytes - ENTRY_OVERHEAD * self.entries.len()) as u64,
            Relaxed,
        );
        t.peak_charged_bytes
            .fetch_max(self.stats.peak_charged_bytes as u64, Relaxed);
        t.entries.store(self.entries.len() as u64, Relaxed);
        let mut pinned_bytes = 0;
        let mut candidates = self
            .pin_candidates
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        candidates.retain(|key| {
            let entry = &self.entries[key];
            if Arc::strong_count(&entry.pin) == 1 {
                return false;
            }
            pinned_bytes += entry.charge;
            true
        });
        t.pinned_bytes.store(pinned_bytes as u64, Relaxed);
    }
    fn pin_candidates(&mut self) -> &mut HashSet<(usize, u32)> {
        self.pin_candidates
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
    }
    pub fn finished_batch(&self) {
        self.publish();
    }
    /// Keeps a batch whose forward is still unevaluated until the caller has
    /// waited on work that reads it.
    pub fn defer(&mut self, batch: ExpertBatch) {
        self.deferred.push(batch);
    }
    /// Unpins deferred batches once the caller has waited on every forward
    /// that reads them.
    pub fn release_deferred(&mut self) {
        self.deferred.clear();
    }
    fn requests(&self, table: usize, expert: u32) -> Vec<(String, u64, u64)> {
        self.range_requests(table, expert, 1)
    }
    /// The nine projection tensors' rows of `count` consecutive experts.
    fn range_requests(&self, table: usize, first: u32, count: u64) -> Vec<(String, u64, u64)> {
        ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .flat_map(|projection| {
                ["weight", "scales", "biases"]
                    .into_iter()
                    .map(move |suffix| {
                        (
                            format!("{}.{projection}.{suffix}", self.tables[table].prefix),
                            first as u64,
                            count,
                        )
                    })
            })
            .collect()
    }
    /// One known next expert, never a speculative model graph. A single raw
    /// expert fits the already reserved staging area while GPU consumes a pack.
    pub fn prefetch(&mut self, table: usize, expert: u32) -> Result<()> {
        ensure!(
            table < self.tables.len() && expert < self.tables[table].experts,
            "invalid prefetch expert"
        );
        if !self.prefetch_enabled
            || self.pending.is_some()
            || self.entries.contains_key(&(table, expert))
        {
            return Ok(());
        }
        let files = Arc::clone(&self.files);
        let requests = self.requests(table, expert);
        let budget = self.staging_bytes;
        let telemetry = Arc::clone(&self.telemetry);
        let phase = crate::core::paging_stats::current_phase();
        telemetry
            .experts
            .phase(phase)
            .prefetch_scheduled
            .fetch_add(1, Relaxed);
        telemetry
            .experts
            .pending_bytes
            .store((self.charges[table] - ENTRY_OVERHEAD) as u64, Relaxed);
        let receiver = crate::core::tensor_file::io_task(move || {
            let start = Instant::now();
            let mut rows = Vec::new();
            let mut bytes = 0usize;
            for (name, start, count) in requests {
                // Sequential inside a reader: never recursively submit to the pool.
                let row = files.read_raw_rows(&name, start, count, budget)?;
                bytes += row.data.len();
                ensure!(bytes <= budget, "prefetch staging exceeded");
                rows.push(row);
            }
            let read_us = elapsed_us(start);
            telemetry
                .experts
                .phase(phase)
                .read_bytes
                .fetch_add(bytes as u64, Relaxed);
            telemetry
                .experts
                .phase(phase)
                .read_us
                .fetch_add(read_us, Relaxed);
            Ok((rows, read_us))
        });
        self.pending = Some(PendingExpert {
            key: (table, expert),
            receiver: Some(receiver),
            telemetry: Arc::clone(&self.telemetry),
            phase,
        });
        Ok(())
    }

    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            resident_experts: self.entries.len(),
            ..self.stats
        }
    }

    pub fn max_batch_experts(&self, table: usize) -> Result<usize> {
        let charge = *self
            .charges
            .get(table)
            .context("expert table index out of bounds")?;
        Ok((self.cache_bytes / charge).min(self.pack_bytes / (charge - ENTRY_OVERHEAD)))
    }

    pub fn lease(&mut self, table: usize, expert: u32) -> Result<ExpertLease> {
        let spec = self
            .tables
            .get(table)
            .context("expert table index out of bounds")?;
        ensure!(expert < spec.experts, "expert index out of bounds");
        self.files.validate_sources()?;
        let lease = self.lease_validated(table, expert)?;
        self.files.validate_sources()?;
        Ok(lease)
    }
    fn lease_validated(&mut self, table: usize, expert: u32) -> Result<ExpertLease> {
        self.lease_loaded(table, expert, None)
    }
    fn lease_loaded(
        &mut self,
        table: usize,
        expert: u32,
        loaded: Option<ExpertArrays>,
    ) -> Result<ExpertLease> {
        self.tick();
        let key = (table, expert);
        if let Some(entry) = self.entries.get_mut(&key) {
            // A scan hit must not change the decode recency/frequency history.
            if !self.scan_resistant || !crate::core::paging_stats::is_prefill() {
                self.ages.remove(&(entry.protected, entry.age));
                entry.age = self.clock;
                if self.scan_resistant && !entry.protected {
                    self.protected_bytes += entry.charge;
                }
                entry.protected = self.scan_resistant;
                self.ages.insert((entry.protected, self.clock), key);
            }
            self.stats.hits = self.stats.hits.saturating_add(1);
            self.telemetry.experts.current().hits.fetch_add(1, Relaxed);
            let lease = ExpertLease {
                arrays: entry.arrays.clone(),
                _pin: Arc::clone(&entry.pin),
            };
            self.pin_candidates().insert(key);
            return Ok(lease);
        }
        let charge = self.charges[table];
        while self.protected_bytes > self.cache_bytes / 4 * 3 {
            let Some((&(_, age), &key)) = self.ages.range((true, 0)..).next() else {
                break;
            };
            self.ages.remove(&(true, age));
            let entry = self.entries.get_mut(&key).expect("indexed entry");
            entry.protected = false;
            self.protected_bytes -= entry.charge;
            self.ages.insert((false, age), key);
        }
        while self.stats.charged_bytes > self.cache_bytes.saturating_sub(charge) {
            self.evict_oldest()
                .context("expert cache is pinned by in-flight execution; finish/chunk the batch")?;
        }
        let arrays = match loaded {
            Some(arrays) => arrays,
            None => self.load(table, expert)?,
        };
        if self.resident {
            let buffers: Vec<&Array> = arrays.gate_up.iter().chain(&arrays.down).collect();
            if let Err(error) = mlx::memory::pin_resident(&buffers) {
                tracing::warn!(%error, "expert cache entries no longer kept GPU-resident");
                self.resident = false;
            }
        }
        let pin = Arc::new(());
        let lease = ExpertLease {
            arrays: arrays.clone(),
            _pin: Arc::clone(&pin),
        };
        self.entries.insert(
            key,
            Entry {
                arrays,
                pin,
                age: self.clock,
                charge,
                protected: false,
            },
        );
        self.ages.insert((false, self.clock), key);
        self.pin_candidates().insert(key);
        self.stats.charged_bytes += charge;
        self.stats.peak_charged_bytes = self.stats.peak_charged_bytes.max(self.stats.charged_bytes);
        self.stats.misses = self.stats.misses.saturating_add(1);
        self.telemetry
            .experts
            .current()
            .misses
            .fetch_add(1, Relaxed);
        if crate::core::paging_stats::is_prefill() {
            self.telemetry
                .experts
                .current()
                .scan_admissions
                .fetch_add(1, Relaxed);
        }
        Ok(lease)
    }

    /// Drops the oldest unpinned entry, an unprotected one first. `None`
    /// when every entry is pinned by execution in flight.
    fn evict_oldest(&mut self) -> Option<()> {
        let (slot, key) = self
            .ages
            .iter()
            .find(|(_, key)| Arc::strong_count(&self.entries[*key].pin) == 1)
            .map(|(&slot, &key)| (slot, key))?;
        self.ages.remove(&slot);
        let removed = self.entries.remove(&key).expect("indexed cache entry");
        self.pin_candidates().remove(&key);
        self.stats.charged_bytes -= removed.charge;
        if removed.protected {
            self.protected_bytes -= removed.charge;
        }
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        self.telemetry
            .experts
            .current()
            .evictions
            .fetch_add(1, Relaxed);
        Some(())
    }

    /// Lowers the cache budget to `bytes`, never below the largest entry,
    /// and evicts the oldest entries above it. Entries pinned by execution
    /// in flight stay until a later lease evicts them. Returns the bytes
    /// released now.
    pub fn shrink_to(&mut self, bytes: usize) -> usize {
        let largest = self.charges.iter().copied().max().unwrap_or(0);
        let bytes = bytes.max(largest);
        if bytes >= self.cache_bytes {
            return 0;
        }
        self.cache_bytes = bytes;
        let before = self.stats.charged_bytes;
        while self.stats.charged_bytes > self.cache_bytes && self.evict_oldest().is_some() {}
        self.publish();
        before - self.stats.charged_bytes
    }

    /// Evicts the oldest unpinned entries until at least `bytes` are free, or
    /// none are left, and returns the bytes released. The budget stays: later
    /// reads fill the cache again.
    pub fn evict_bytes(&mut self, bytes: usize) -> usize {
        let before = self.stats.charged_bytes;
        while before - self.stats.charged_bytes < bytes && self.evict_oldest().is_some() {}
        self.publish();
        before - self.stats.charged_bytes
    }

    /// `experts` must be unique; order defines the compact gather indices.
    pub fn pack(
        &mut self,
        table: usize,
        experts: &[u32],
        target: StreamOrDevice,
    ) -> Result<ExpertBatch> {
        let spec = self
            .tables
            .get(table)
            .context("expert table index out of bounds")?;
        let mut seen = std::collections::HashSet::new();
        ensure!(
            !experts.is_empty()
                && experts.len() <= self.max_batch_experts(table)?
                && experts
                    .iter()
                    .all(|&id| id < spec.experts && seen.insert(id)),
            "invalid or oversized compact expert working set"
        );
        self.files.validate_sources()?;
        let pack_start = Instant::now();
        let mut leases = Vec::with_capacity(experts.len());
        for &expert in experts {
            leases.push(self.lease_validated(table, expert)?);
        }
        let combine = |gate_up: bool, index: usize| -> Result<Array> {
            let rows: Vec<&Array> = leases
                .iter()
                .map(|lease| {
                    if gate_up {
                        &lease.arrays.gate_up[index]
                    } else {
                        &lease.arrays.down[index]
                    }
                })
                .collect();
            Ok(if rows.len() == 1 {
                rows[0].clone()
            } else {
                mlx::ops::shape::concatenate_on(&rows, 0, target)?
            })
        };
        let arrays = ExpertArrays {
            gate_up: [combine(true, 0)?, combine(true, 1)?, combine(true, 2)?],
            down: [combine(false, 0)?, combine(false, 1)?, combine(false, 2)?],
        };
        let refs: Vec<&Array> = arrays.gate_up.iter().chain(&arrays.down).collect();
        mlx::transforms::eval(&refs)?;
        self.files.validate_sources()?;
        self.telemetry
            .experts
            .current()
            .pack_us
            .fetch_add(elapsed_us(pack_start), Relaxed);
        self.publish();
        Ok(ExpertBatch {
            arrays,
            _leases: leases,
        })
    }

    fn prepare_load(&mut self, table: usize, expert: u32) -> PreparedExpertLoad {
        let pending = if self
            .pending
            .as_ref()
            .is_some_and(|p| p.key == (table, expert))
        {
            self.pending.take()
        } else {
            None
        };
        PreparedExpertLoad {
            files: Arc::clone(&self.files),
            requests: self.requests(table, expert),
            staging_bytes: self.staging_bytes,
            charge: self.charges[table],
            telemetry: Arc::clone(&self.telemetry),
            pending,
        }
    }
    fn load(&mut self, table: usize, expert: u32) -> Result<ExpertArrays> {
        self.prepare_load(table, expert).run()
    }
    /// Loading and MLX materialization happen outside the metadata lock. Raw
    /// and decoded replacement overlap is bounded by the staging reservation.
    pub fn pack_shared(
        store: &Arc<Mutex<Self>>,
        table: usize,
        experts: &[u32],
        target: StreamOrDevice,
    ) -> Result<ExpertBatch> {
        Self::pack_shared_inner::<false>(store, table, experts, target)
    }

    pub(crate) fn pack_shared_inner<const ADVISE: bool>(
        store: &Arc<Mutex<Self>>,
        table: usize,
        experts: &[u32],
        target: StreamOrDevice,
    ) -> Result<ExpertBatch> {
        let started = Instant::now();
        let (files, telemetry) = {
            let cache = store
                .lock()
                .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
            let spec = cache
                .tables
                .get(table)
                .context("expert table out of bounds")?;
            let mut unique = std::collections::HashSet::new();
            ensure!(
                !experts.is_empty()
                    && experts.len() <= cache.max_batch_experts(table)?
                    && experts
                        .iter()
                        .all(|&id| id < spec.experts && unique.insert(id)),
                "invalid or oversized compact expert working set"
            );
            (Arc::clone(&cache.files), Arc::clone(&cache.telemetry))
        };
        files.validate_sources()?;
        // Hits lease now; a prefetched expert finishes its own load; the
        // other misses are read as runs of consecutive experts, so a scan
        // reads long sequential ranges and scattered misses read together.
        let mut slots: Vec<Option<ExpertLease>> = Vec::with_capacity(experts.len());
        let mut prefetched = Vec::new();
        let mut missing = Vec::new();
        let (charge, staging, runs_of) = {
            let waiting = Instant::now();
            let mut cache = store
                .lock()
                .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
            telemetry
                .experts
                .current()
                .lock_wait_us
                .fetch_add(elapsed_us(waiting), Relaxed);
            for (slot, &expert) in experts.iter().enumerate() {
                if cache.entries.contains_key(&(table, expert)) {
                    slots.push(Some(cache.lease_validated(table, expert)?));
                    continue;
                }
                slots.push(None);
                if cache
                    .pending
                    .as_ref()
                    .is_some_and(|p| p.key == (table, expert))
                {
                    prefetched.push((slot, cache.prepare_load(table, expert)));
                } else {
                    missing.push((expert, slot));
                }
            }
            missing.sort_unstable();
            let expert_bytes = cache.charges[table] - ENTRY_OVERHEAD;
            // Raw rows and the arrays built from them both fit the staging
            // reservation.
            let per_read = (cache.staging_bytes / 2 / expert_bytes).max(1);
            let mut runs: Vec<Vec<(u32, u64, Vec<usize>)>> = Vec::new();
            let mut group: Vec<(u32, u64, Vec<usize>)> = Vec::new();
            let mut in_group = 0usize;
            for &(expert, slot) in &missing {
                if in_group == per_read {
                    runs.push(std::mem::take(&mut group));
                    in_group = 0;
                }
                match group.last_mut() {
                    Some((first, count, slots)) if *first as u64 + *count == expert as u64 => {
                        *count += 1;
                        slots.push(slot);
                    }
                    _ => group.push((expert, 1, vec![slot])),
                }
                in_group += 1;
            }
            if !group.is_empty() {
                runs.push(group);
            }
            let runs_of: Vec<_> = runs
                .into_iter()
                .map(|group| {
                    let requests: Vec<_> = group
                        .iter()
                        .flat_map(|(first, count, _)| cache.range_requests(table, *first, *count))
                        .collect();
                    (group, requests)
                })
                .collect();
            (cache.charges[table], cache.staging_bytes, runs_of)
        };
        for (slot, prepared) in prefetched {
            let arrays = prepared.run()?;
            let mut cache = store
                .lock()
                .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
            slots[slot] = Some(cache.lease_loaded(table, experts[slot], Some(arrays))?);
        }
        // Give the kernel a head start on at most one more group of
        // already routed misses. Together with the current group this
        // spans at most staging_bytes. Hints allocate no MLX buffers and
        // no_cache ignores them. Keep the original validated reads.
        // Use the original owning iterator for ordinary packing. Inspect
        // the remaining slice only when advice is enabled, without moving
        // the following group into a lookahead buffer.
        let mut runs = runs_of.into_iter();
        let mut first_run = true;
        while let Some((group, requests)) = runs.next() {
            let started = Instant::now();
            if ADVISE {
                if first_run {
                    files.advise_rows_batch(&requests)?;
                    first_run = false;
                }
                if let Some((_, next)) = runs.as_slice().first() {
                    files.advise_rows_batch(next)?;
                }
            }
            let raw = files.read_rows_batch(&requests, staging)?;
            telemetry
                .experts
                .current()
                .read_bytes
                .fetch_add(raw.iter().map(|r| r.data.len() as u64).sum(), Relaxed);
            telemetry
                .experts
                .current()
                .read_us
                .fetch_add(elapsed_us(started), Relaxed);
            let mut loaded = Vec::new();
            for ((first, count, run_slots), rows) in group.iter().zip(raw.chunks(9)) {
                for (offset, &slot) in (0..*count).zip(run_slots) {
                    let gate_up = (0..3)
                        .map(|i| rows[i].row_array(offset, Some(&rows[i + 3])))
                        .collect::<Result<Vec<_>>>()?;
                    let down = (6..9)
                        .map(|i| rows[i].row_array(offset, None))
                        .collect::<Result<Vec<_>>>()?;
                    let arrays = ExpertArrays {
                        gate_up: gate_up
                            .try_into()
                            .map_err(|_| anyhow::anyhow!("missing gate rows"))?,
                        down: down
                            .try_into()
                            .map_err(|_| anyhow::anyhow!("missing down rows"))?,
                    };
                    let bytes: usize = arrays
                        .gate_up
                        .iter()
                        .chain(&arrays.down)
                        .map(|a| a.size() * a.dtype().byte_size())
                        .sum();
                    ensure!(
                        bytes == charge - ENTRY_OVERHEAD,
                        "expert load disagrees with residency accounting"
                    );
                    loaded.push((slot, first + offset as u32, arrays));
                }
            }
            let mut cache = store
                .lock()
                .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?;
            for (slot, expert, arrays) in loaded {
                slots[slot] = Some(cache.lease_loaded(table, expert, Some(arrays))?);
            }
        }
        let leases: Vec<ExpertLease> = slots
            .into_iter()
            .map(|lease| lease.context("expert lease missing after load"))
            .collect::<Result<_>>()?;
        let combine = |gate_up: bool, index: usize| -> Result<Array> {
            let rows: Vec<_> = leases
                .iter()
                .map(|l| {
                    if gate_up {
                        &l.arrays.gate_up[index]
                    } else {
                        &l.arrays.down[index]
                    }
                })
                .collect();
            Ok(if rows.len() == 1 {
                rows[0].clone()
            } else {
                mlx::ops::shape::concatenate_on(&rows, 0, target)?
            })
        };
        let arrays = ExpertArrays {
            gate_up: [combine(true, 0)?, combine(true, 1)?, combine(true, 2)?],
            down: [combine(false, 0)?, combine(false, 1)?, combine(false, 2)?],
        };
        // The joined rows stay lazy: the caller's forward evaluates them while
        // the batch still holds its leases.
        files.validate_sources()?;
        telemetry
            .experts
            .current()
            .pack_us
            .fetch_add(elapsed_us(started), Relaxed);
        store
            .lock()
            .map_err(|_| anyhow::anyhow!("expert cache lock poisoned"))?
            .publish();
        Ok(ExpertBatch {
            arrays,
            _leases: leases,
        })
    }

    fn tick(&mut self) {
        if self.clock == u64::MAX {
            let order: Vec<_> = self
                .ages
                .iter()
                .map(|(&(protected, _), &key)| (protected, key))
                .collect();
            self.ages.clear();
            for (i, (protected, key)) in order.into_iter().enumerate() {
                let age = i as u64 + 1;
                self.entries.get_mut(&key).unwrap().age = age;
                self.ages.insert((protected, age), key);
            }
            self.clock = self.entries.len() as u64;
        }
        self.clock += 1;
    }
}

type PrefetchResult = Result<(Vec<RawRows>, u64)>;
struct PendingExpert {
    key: (usize, u32),
    receiver: Option<mpsc::Receiver<PrefetchResult>>,
    telemetry: Arc<PagingTelemetry>,
    phase: crate::core::paging_stats::PagingPhase,
}
impl Drop for PendingExpert {
    fn drop(&mut self) {
        if let Some(receiver) = self.receiver.take() {
            let _ = receiver.recv();
            self.telemetry
                .experts
                .phase(self.phase)
                .prefetch_unused
                .fetch_add(1, Relaxed);
        }
        self.telemetry.experts.pending_bytes.store(0, Relaxed);
    }
}

struct PreparedExpertLoad {
    files: Arc<ModelTensorFiles>,
    requests: Vec<(String, u64, u64)>,
    staging_bytes: usize,
    charge: usize,
    telemetry: Arc<PagingTelemetry>,
    pending: Option<PendingExpert>,
}
impl PreparedExpertLoad {
    /// The expert read and fused on the CPU into evaluated arrays: a load
    /// never waits for the GPU.
    fn run(mut self) -> Result<ExpertArrays> {
        let started = Instant::now();
        let pending = self.pending.take();
        let prefetched = pending.is_some();
        let (raw, read_us) = if let Some(mut pending) = pending {
            self.telemetry
                .experts
                .current()
                .prefetch_hits
                .fetch_add(1, Relaxed);
            pending
                .receiver
                .take()
                .expect("pending receiver")
                .recv()
                .context("prefetch reader stopped")??
        } else {
            let raw = self
                .files
                .read_rows_batch(&self.requests, self.staging_bytes)?;
            (raw, elapsed_us(started))
        };
        if !prefetched {
            self.telemetry
                .experts
                .current()
                .read_bytes
                .fetch_add(raw.iter().map(|r| r.data.len() as u64).sum(), Relaxed);
            self.telemetry
                .experts
                .current()
                .read_us
                .fetch_add(read_us, Relaxed);
        }
        ensure!(raw.len() == 9, "expert load returned the wrong row count");
        let gate_up = (0..3)
            .map(|i| raw[i].row_array(0, Some(&raw[i + 3])))
            .collect::<Result<Vec<_>>>()?;
        let down = (6..9)
            .map(|i| raw[i].row_array(0, None))
            .collect::<Result<Vec<_>>>()?;
        let arrays = ExpertArrays {
            gate_up: gate_up
                .try_into()
                .map_err(|_| anyhow::anyhow!("missing gate rows"))?,
            down: down
                .try_into()
                .map_err(|_| anyhow::anyhow!("missing down rows"))?,
        };
        let bytes: usize = arrays
            .gate_up
            .iter()
            .chain(&arrays.down)
            .map(|a| a.size() * a.dtype().byte_size())
            .sum();
        ensure!(
            bytes == self.charge - ENTRY_OVERHEAD,
            "expert load disagrees with residency accounting"
        );
        Ok(arrays)
    }
}
