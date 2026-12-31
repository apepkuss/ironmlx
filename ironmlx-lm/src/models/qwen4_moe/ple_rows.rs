//! Bounded, read-only cache of affine-4 PLE rows in their original checkpoint
//! layout. No giant tensor is mapped/evaluated by MLX. This cache is shared
//! model data; n-gram and convolution history belong to individual requests.
use super::ple_index::PleIndex;
use crate::core::load_observer::CancelFlag;
use crate::core::paging_stats::{elapsed_us, PagingTelemetry};
use crate::core::tensor_file::{ModelTensorFiles, RowColumn};
use anyhow::{ensure, Context, Result};
use mlx::{Array, StreamOrDevice};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};
use std::{sync::atomic::Ordering::Relaxed, time::Instant};

/// Row reads advised and then read together. Lookup rows are scattered over a
/// table several times larger than memory, so almost every one is a cold
/// page; the window bounds how many of those page reads are in flight.
const READAHEAD_REQUESTS: usize = 3 * 1024;
/// Threads that read the rows of a prefill lookup. Reads of one file that
/// the file cache holds wait on each other: 13.5k rows took 17 ms on two
/// threads and 42 ms on 32. Reads that go to the SSD share its queue.
const CACHED_READERS: usize = 2;
const READERS: usize = 8;

// Packed row payload lives in one slab (no allocation per row). The charge
// bounds the hash entry, ordered-map node and allocator overhead together.
const ENTRY_OVERHEAD: usize = 256;

/// The cache's map hashes a row number with one multiplication: a prefill
/// chunk looks up tens of thousands of rows that the GPU soon waits for.
#[derive(Default, Clone, Copy)]
struct RowHasher(u64);

impl std::hash::Hasher for RowHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(self.0 ^ u64::from(byte));
        }
    }
    fn write_u64(&mut self, row: u64) {
        let mixed = row.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 32);
    }
}

type RowMap = HashMap<u64, (usize, u64), std::hash::BuildHasherDefault<RowHasher>>;

pub struct PleRows {
    packed_io: bool,
    resident: Option<super::qwen4_m5_ple::ResidentPle>,
    files: Arc<ModelTensorFiles>,
    shards: Vec<String>,
    index: Arc<PleIndex>,
    /// Reads verification windows ahead of their lookup.
    stream: Option<super::ple_stream::PleStream>,
    width: usize,
    row_bytes: usize,
    group: usize,
    capacity: usize,
    staging_bytes: usize,
    /// Rows read ahead for the lookup under way, by row.
    staged: Vec<(u64, Vec<u8>)>,
    rows: RowMap,
    payload: Vec<u8>,
    telemetry: Arc<PagingTelemetry>,
    ages: BTreeMap<u64, u64>,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl PleRows {
    /// Cache and staging are separate reservations. At least one complete
    /// packed row must fit. Callers must chunk long prefill lookups to the
    /// staging limit rather than silently expanding their memory budget.
    pub fn new(
        files: Arc<ModelTensorFiles>,
        prefix: &str,
        index: PleIndex,
        width: usize,
        cache_bytes: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            width > 0 && width <= i32::MAX as usize && width.is_multiple_of(32),
            "PLE affine-4 width must divide by 32 and fit MLX dimensions"
        );
        let per_head = files.info(&format!("{prefix}.0.weight")).is_some();
        let group = if per_head { 64 } else { 32 };
        ensure!(
            !per_head || width == 128 && index.heads() == 16,
            "invalid per-head PLE layout"
        );
        let row_bytes = width
            .checked_div(2)
            .and_then(|n| n.checked_add(width / group * 4))
            .context("PLE row size overflow")?;
        let capacity = cache_bytes / (row_bytes + ENTRY_OVERHEAD);
        ensure!(capacity > 0, "PLE cache cannot fit one complete row");
        ensure!(
            width
                .checked_mul(16)
                .and_then(|n| n.checked_add(1024))
                .and_then(|n| n.checked_mul(index.heads()))
                .is_some_and(|bytes| bytes <= staging_bytes),
            "PLE staging cannot fit one complete token lookup"
        );
        let mut shards = Vec::new();
        let mut first = 0u64;
        let total = if per_head {
            index.head_sizes().iter().sum()
        } else {
            index.row_count()
        };
        let address = |row| {
            if per_head {
                index.head_row(row)
            } else {
                index.shard_row(row)
            }
        };
        while first < total {
            let (shard, local) = address(first)?;
            ensure!(local == 0, "invalid PLE shard boundary");
            let name = if per_head {
                format!("{prefix}.{shard}")
            } else {
                format!("{prefix}.shards.{shard}")
            };
            let weight = files
                .info(&format!("{name}.weight"))
                .context("missing PLE shard")?;
            let count = weight.shape.first().copied().unwrap_or(0);
            ensure!(
                count > 0 && weight.dtype == "U32" && weight.shape == [count, (width / 8) as u64],
                "invalid PLE packed weight"
            );
            for suffix in ["scales", "biases"] {
                let info = files
                    .info(&format!("{name}.{suffix}"))
                    .context("missing PLE quantization row")?;
                ensure!(
                    info.dtype == "BF16" && info.shape == [count, (width / group) as u64],
                    "invalid PLE {suffix}"
                );
            }
            let last = first
                .checked_add(count - 1)
                .context("PLE shard range overflow")?;
            ensure!(
                last < total && address(last)? == (shard, count - 1),
                "PLE checkpoint shard geometry disagrees with hash table"
            );
            first = last + 1;
            shards.push(name);
        }
        Ok(Self {
            packed_io: false,
            resident: None,
            files,
            shards,
            index: Arc::new(index),
            stream: None,
            width,
            row_bytes,
            group,
            capacity,
            staging_bytes,
            staged: Vec::new(),
            rows: RowMap::default(),
            payload: vec![0; capacity * row_bytes],
            telemetry: Arc::new(PagingTelemetry::new(false)),
            ages: BTreeMap::new(),
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }

    /// `lease`: keep the table GPU-resident with a residency lease.
    pub(super) fn load_resident(&mut self, lease: bool, cancelled: &CancelFlag) -> Result<()> {
        self.resident = Some(super::qwen4_m5_ple::ResidentPle::load(
            &self.files,
            &self.shards,
            self.index.row_count(),
            (self.group == 64).then(|| self.index.head_sizes()),
            self.width,
            self.index.device_hash_parameters()?,
            lease,
            cancelled,
        )?);
        Ok(())
    }

    /// Drop the resident rows; later lookups read the checkpoint. Graphs
    /// already submitted keep their own references to the slabs.
    pub(super) fn release_resident(&mut self) -> bool {
        self.resident.take().is_some()
    }

    pub(super) fn resident(&self) -> Option<&super::qwen4_m5_ple::ResidentPle> {
        self.resident.as_ref()
    }

    /// Let the system's file cache take the whole table in the background,
    /// so that rows read for the first time do not wait for the SSD.
    pub(super) fn fill_file_cache(&mut self) -> Result<()> {
        self.stream()?.fill_file_cache()
    }

    /// The reader of verification windows for rows that are not resident.
    pub(super) fn stream(&mut self) -> Result<&mut super::ple_stream::PleStream> {
        if self.stream.is_none() {
            self.stream = Some(super::ple_stream::PleStream::new(
                &self.files,
                &self.shards,
                &self.index,
                self.width,
                self.group,
                &self.telemetry,
            )?);
        }
        Ok(self.stream.as_mut().expect("created above"))
    }

    pub(super) fn with_packed_io(mut self, enabled: bool) -> Self {
        self.packed_io = enabled;
        self
    }

    pub fn with_telemetry(mut self, telemetry: Arc<PagingTelemetry>) -> Self {
        self.telemetry = telemetry;
        self.telemetry.ple.budget_bytes.fetch_add(
            (self.capacity * (self.row_bytes + ENTRY_OVERHEAD)) as u64,
            Relaxed,
        );
        let charged = self
            .telemetry
            .ple
            .charged_bytes
            .fetch_add(self.payload.len() as u64, Relaxed)
            + self.payload.len() as u64;
        self.telemetry
            .ple
            .peak_charged_bytes
            .fetch_max(charged, Relaxed);
        self
    }
    pub fn index(&self) -> &PleIndex {
        &self.index
    }
    /// The rows of one gather when `tokens` tokens are a prefill chunk whose
    /// rows this cache reads from the files: more than one gather holds.
    pub fn chunk_gather_rows(&self, tokens: usize) -> Option<usize> {
        let heads = self.index.heads();
        let per_gather = self.max_gather_rows() / heads * heads;
        (self.resident.is_none() && per_gather > 0 && tokens * heads > per_gather)
            .then_some(per_gather)
    }
    /// Columns of a row.
    pub fn row_width(&self) -> usize {
        self.width
    }
    pub fn max_gather_rows(&self) -> usize {
        (self.staging_bytes / (self.width * 16 + 1024)).min(i32::MAX as usize)
    }
    pub fn resident_rows(&self) -> usize {
        self.rows.len()
    }
    pub fn charged_bytes(&self) -> usize {
        self.payload.len() + self.rows.len() * ENTRY_OVERHEAD
    }

    fn physical_row(&self, row: u64) -> Result<(u64, u64)> {
        if self.group == 64 {
            self.index.head_row(row)
        } else {
            self.index.shard_row(row)
        }
    }

    /// [`Self::read_lookup_rows`] for the rows of a prefill chunk, a share
    /// to each of a few threads: read one after another they hold up the
    /// chunk for tens of milliseconds.
    fn read_many_rows(&self, rows: &[u64]) -> Result<Vec<(u64, Vec<u8>)>> {
        self.read_many_rows_during(rows, || Ok(()))
    }

    /// [`Self::read_many_rows`] while the caller's thread runs `meanwhile`.
    fn read_many_rows_during(
        &self,
        rows: &[u64],
        meanwhile: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<(u64, Vec<u8>)>> {
        let sizes = [
            self.width / 2,
            self.width / self.group * 2,
            self.width / self.group * 2,
        ];
        let mut columns = std::collections::BTreeMap::new();
        let mut located = Vec::with_capacity(rows.len());
        for &row in rows {
            let (shard, local) = self.physical_row(row)?;
            let shard = shard as usize;
            if let std::collections::btree_map::Entry::Vacant(entry) = columns.entry(shard) {
                let of = |suffix: &str| {
                    self.files
                        .row_column(&format!("{}.{suffix}", self.shards[shard]))
                };
                entry.insert([of("weight")?, of("scales")?, of("biases")?]);
            }
            located.push((row, shard, local));
        }
        self.files.validate_sources()?;
        let (row_bytes, columns) = (self.row_bytes, &columns);
        let read = |part: &[(u64, usize, u64)]| -> Result<Vec<(u64, Vec<u8>)>> {
            part.iter()
                .map(|&(row, shard, local)| {
                    let mut bytes = vec![0; row_bytes];
                    let mut at = 0;
                    for (column, size) in columns[&shard].iter().zip(sizes) {
                        column.read_into(local, &mut bytes[at..at + size])?;
                        at += size;
                    }
                    Ok((row, bytes))
                })
                .collect()
        };
        let cached = columns.values().flatten().all(RowColumn::cached);
        let threads = if cached { CACHED_READERS } else { READERS };
        let parts: Vec<_> = located
            .chunks(located.len().div_ceil(threads).max(1))
            .collect();
        let read = &read;
        let output = std::thread::scope(|scope| {
            let workers: Vec<_> = parts
                .iter()
                .map(|part| scope.spawn(move || read(part)))
                .collect();
            meanwhile()?;
            let mut output = Vec::with_capacity(located.len());
            for worker in workers {
                output.extend(
                    worker
                        .join()
                        .map_err(|_| anyhow::anyhow!("PLE row reader panicked"))??,
                );
            }
            anyhow::Ok(output)
        })?;
        self.files.validate_sources()?;
        Ok(output)
    }

    fn read_lookup_rows(&self, rows: &[u64]) -> Result<Vec<(u64, Vec<u8>)>> {
        // Fewer rows are not worth the threads.
        if rows.len() >= 256 {
            return self.read_many_rows(rows);
        }
        let mut runs: Vec<(usize, u64, u64, u64)> = Vec::new();
        for &row in rows {
            let (shard, local) = self.physical_row(row)?;
            if let Some(last) = runs.last_mut() {
                if last.0 == shard as usize && last.1 + last.3 == local && last.2 + last.3 == row {
                    last.3 += 1;
                    continue;
                }
            }
            runs.push((shard as usize, local, row, 1));
        }
        let requests: Vec<_> = runs
            .iter()
            .flat_map(|(shard, local, _, count)| {
                ["weight", "scales", "biases"]
                    .map(|suffix| (format!("{}.{suffix}", self.shards[*shard]), *local, *count))
            })
            .collect();
        let mut parts = Vec::with_capacity(requests.len());
        for window in requests.chunks(READAHEAD_REQUESTS) {
            // Without the advice the two readers fetch one cold page at a
            // time, a device round trip per read.
            self.files.advise_rows_batch(window)?;
            let budget = rows.len() * self.row_bytes;
            if self.packed_io {
                parts.extend(self.files.read_packed_columns(window, budget)?);
            } else {
                parts.extend(
                    self.files
                        .read_rows_batch(window, budget)?
                        .into_iter()
                        .map(|r| r.data),
                );
            }
        }
        let mut parts = parts.into_iter();
        let sizes = [
            self.width / 2,
            self.width / self.group * 2,
            self.width / self.group * 2,
        ];
        let mut output = Vec::with_capacity(rows.len());
        for (_, _, row, count) in runs {
            let columns: Vec<_> = parts.by_ref().take(3).collect();
            ensure!(columns.len() == 3, "incomplete PLE row read");
            for offset in 0..count as usize {
                let mut bytes = Vec::with_capacity(self.row_bytes);
                for (column, size) in columns.iter().zip(sizes) {
                    bytes.extend_from_slice(&column[offset * size..(offset + 1) * size]);
                }
                output.push((row + offset as u64, bytes));
            }
        }
        Ok(output)
    }

    /// Reads the rows of a whole prefill lookup that the cache lacks, on a few
    /// threads, before its chunks gather them: a chunk alone misses too few
    /// rows to share out. The caller's thread runs `meanwhile` during the
    /// reads. The rows wait beside the cache until [`Self::finish_prefetch`].
    pub fn prefetch(
        &mut self,
        indices: &[u64],
        meanwhile: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.staged.clear();
        if self.resident.is_some() {
            return meanwhile();
        }
        let mut missing = indices.to_vec();
        missing.sort_unstable();
        missing.dedup();
        for &row in &missing {
            self.physical_row(row)?;
        }
        missing.retain(|r| !self.rows.contains_key(r));
        if missing.len() < 256 {
            return meanwhile();
        }
        self.files.validate_sources()?;
        let started = Instant::now();
        self.staged = self.read_many_rows_during(&missing, meanwhile)?;
        let now = self.telemetry.ple.current();
        now.read_bytes
            .fetch_add((missing.len() * self.row_bytes) as u64, Relaxed);
        now.read_us.fetch_add(elapsed_us(started), Relaxed);
        Ok(())
    }

    pub fn finish_prefetch(&mut self) {
        self.staged = Vec::new();
    }

    /// Returns [row_count, row_width] BF16 entries in caller order, including
    /// duplicates. Affine arithmetic uses one fp32 FMA and one BF16 rounding,
    /// matching MLX's gather/dequantize contract for these checkpoint rows.
    ///
    /// `wait` evaluates the result before returning. A caller that gathers
    /// several chunks must wait on each to bound its staging footprint.
    pub fn gather_on(
        &mut self,
        indices: &[u64],
        wait: bool,
        target: StreamOrDevice,
    ) -> Result<Array> {
        ensure!(
            !indices.is_empty() && indices.len() <= i32::MAX as usize,
            "PLE gather needs a nonempty supported row count"
        );
        if let Some(resident) = &self.resident {
            let rows = indices
                .iter()
                .map(|&row| -> Result<u32> {
                    if self.group == 64 {
                        self.index.head_row(row)?;
                    } else {
                        ensure!(row < self.index.row_count(), "invalid resident PLE row");
                    }
                    Ok(u32::try_from(row)?)
                })
                .collect::<Result<Vec<_>>>()?;
            return resident.gather(
                &Array::try_from((rows.as_slice(), [i32::try_from(rows.len())?]))?,
                target,
            );
        }
        let result = Self::host_rows_on(&self.gather_host(indices)?, self.width)?;
        if wait {
            result.eval()?;
        }
        Ok(result)
    }

    /// The array of rows that [`Self::gather_host`] returned.
    pub fn host_rows_on(rows: &[half::bf16], width: usize) -> Result<Array> {
        Ok(Array::try_from((
            rows,
            [i32::try_from(rows.len() / width)?, i32::try_from(width)?],
        ))?)
    }

    /// The rows of [`Self::gather_on`] in host memory, without an array: for
    /// a thread other than the one that submits to the GPU. Not for resident
    /// rows, which the GPU gathers.
    pub fn gather_host(&mut self, indices: &[u64]) -> Result<Vec<half::bf16>> {
        ensure!(
            !indices.is_empty() && indices.len() <= i32::MAX as usize && self.resident.is_none(),
            "PLE gather needs a nonempty supported row count"
        );
        let peak = indices
            .len()
            .checked_mul(self.width * 16 + 1024)
            .context("PLE staging size overflow")?;
        ensure!(
            peak <= self.staging_bytes,
            "PLE gather exceeds staging reservation; chunk prefill"
        );
        // Validate all addresses and sources before touching the cache.
        for &row in indices {
            self.physical_row(row)?;
        }
        self.files.validate_sources()?;
        let mut missing: Vec<_> = indices
            .iter()
            .copied()
            .filter(|r| {
                !self.rows.contains_key(r)
                    && self
                        .staged
                        .binary_search_by_key(r, |(key, _)| *key)
                        .is_err()
            })
            .collect();
        missing.sort_unstable();
        missing.dedup();
        let prefetched = if missing.is_empty() {
            Vec::new()
        } else {
            let read_start = Instant::now();
            let rows = self.read_lookup_rows(&missing)?;
            self.telemetry
                .ple
                .current()
                .read_bytes
                .fetch_add((missing.len() * self.row_bytes) as u64, Relaxed);
            self.telemetry
                .ple
                .current()
                .read_us
                .fetch_add(elapsed_us(read_start), Relaxed);
            rows
        };
        // Rows are decoded once their slots are known, a share to each of a
        // few threads: a cache with room for all of them evicts none of
        // them on the way. A smaller one may reuse a slot, so its rows
        // decode in turn.
        let settled = indices.len() < self.capacity;
        let mut output = vec![half::bf16::ZERO; indices.len() * self.width];
        let mut slots = Vec::with_capacity(indices.len());
        let (width, group, row_bytes) = (self.width, self.group, self.row_bytes);
        let decode = move |bytes: &[u8], output: &mut [half::bf16]| {
            let scales = width / 2;
            let biases = scales + width / group * 2;
            // A group's 16 codes share a scale and a bias: their values
            // once, then a lookup for each column.
            let bf16 = |start: usize| {
                f32::from_bits(
                    (u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap()) as u32) << 16,
                )
            };
            for (index, output) in output.chunks_exact_mut(group).enumerate() {
                let (scale, bias) = (bf16(scales + 2 * index), bf16(biases + 2 * index));
                let values: [half::bf16; 16] = std::array::from_fn(|code| {
                    half::bf16::from_f32((code as f32).mul_add(scale, bias))
                });
                let first = index * group / 2;
                for (pair, &byte) in output
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(&bytes[first..first + group / 2])
                {
                    pair[0] = values[usize::from(byte & 15)];
                    pair[1] = values[usize::from(byte >> 4)];
                }
            }
        };
        // A row this gather has touched already is among the newest: only
        // its first use moves it in the order.
        if self.clock == u64::MAX {
            self.rebase_clock();
        }
        let floor = self.clock;
        // The counters once for the gather: a row costs one map lookup.
        let (mut hits, mut misses) = (0_u64, 0_u64);
        for (at, &row) in indices.iter().enumerate() {
            if self.clock == u64::MAX {
                self.rebase_clock();
            }
            let mut aged = false;
            let slot = if let Some((slot, age)) = self.rows.get_mut(&row) {
                if *age <= floor {
                    self.clock += 1;
                    self.ages.remove(age);
                    *age = self.clock;
                    aged = true;
                }
                hits += 1;
                *slot
            } else {
                use std::borrow::Cow;
                let bytes: Cow<[u8]> = if let Ok(index) =
                    prefetched.binary_search_by_key(&row, |(key, _)| *key)
                {
                    Cow::Borrowed(&prefetched[index].1)
                } else if let Ok(index) = self.staged.binary_search_by_key(&row, |(key, _)| *key) {
                    Cow::Borrowed(&self.staged[index].1)
                } else {
                    // An initially resident row can be evicted earlier in this
                    // same gather when the configured cache is exceptionally small.
                    let started = Instant::now();
                    let mut rows = self.read_lookup_rows(&[row])?;
                    self.telemetry
                        .ple
                        .current()
                        .read_bytes
                        .fetch_add(self.row_bytes as u64, Relaxed);
                    self.telemetry
                        .ple
                        .current()
                        .read_us
                        .fetch_add(elapsed_us(started), Relaxed);
                    Cow::Owned(rows.remove(0).1)
                };
                ensure!(bytes.len() == self.row_bytes, "PLE row storage changed");
                let slot = if self.rows.len() == self.capacity {
                    let (old_age, old_row) =
                        self.ages.pop_first().expect("nonempty bounded row cache");
                    let (slot, age) = self.rows.remove(&old_row).expect("LRU row exists");
                    debug_assert_eq!(old_age, age);
                    self.telemetry.ple.current().evictions.fetch_add(1, Relaxed);
                    slot
                } else {
                    self.telemetry.ple.entries.fetch_add(1, Relaxed);
                    self.telemetry
                        .ple
                        .payload_bytes
                        .fetch_add(self.row_bytes as u64, Relaxed);
                    let charge = self
                        .telemetry
                        .ple
                        .charged_bytes
                        .fetch_add(ENTRY_OVERHEAD as u64, Relaxed)
                        + ENTRY_OVERHEAD as u64;
                    self.telemetry
                        .ple
                        .peak_charged_bytes
                        .fetch_max(charge, Relaxed);
                    self.rows.len()
                };
                self.payload[slot * self.row_bytes..(slot + 1) * self.row_bytes]
                    .copy_from_slice(&bytes);
                self.clock += 1;
                aged = true;
                self.rows.insert(row, (slot, self.clock));
                misses += 1;
                slot
            };
            if aged {
                self.ages.insert(self.clock, row);
            }
            if settled {
                slots.push(slot);
            } else {
                decode(
                    &self.payload[slot * row_bytes..(slot + 1) * row_bytes],
                    &mut output[at * width..(at + 1) * width],
                );
            }
        }
        if settled {
            const THREADS: usize = 8;
            let payload = &self.payload;
            let run = |slots: &[usize], output: &mut [half::bf16]| {
                for (&slot, output) in slots.iter().zip(output.chunks_exact_mut(width)) {
                    decode(&payload[slot * row_bytes..(slot + 1) * row_bytes], output);
                }
            };
            if slots.len() < 1024 {
                run(&slots, &mut output);
            } else {
                let share = slots.len().div_ceil(THREADS);
                std::thread::scope(|scope| {
                    for (slots, output) in slots.chunks(share).zip(output.chunks_mut(share * width))
                    {
                        scope.spawn(move || run(slots, output));
                    }
                });
            }
        }
        self.hits = self.hits.saturating_add(hits);
        self.misses = self.misses.saturating_add(misses);
        let now = self.telemetry.ple.current();
        now.hits.fetch_add(hits, Relaxed);
        now.misses.fetch_add(misses, Relaxed);
        // Source validation also catches edits racing a hot-cache lookup.
        self.files.validate_sources()?;
        Ok(output)
    }

    fn rebase_clock(&mut self) {
        let order: Vec<u64> = self.ages.values().copied().collect();
        self.ages.clear();
        for (i, row) in order.into_iter().enumerate() {
            let age = i as u64 + 1;
            self.rows.get_mut(&row).unwrap().1 = age;
            self.ages.insert(age, row);
        }
        self.clock = self.rows.len() as u64;
    }
}
