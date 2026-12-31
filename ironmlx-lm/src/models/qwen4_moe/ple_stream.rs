//! Reads the n-gram rows of a verification window from the checkpoint while
//! the device runs the layers before the lookup. The device hands over the
//! window's tokens with an event, a reader thread stages their packed rows in
//! shared memory, and the lookup waits on a second event, so the host never
//! stops to learn the tokens.
use super::ple_index::{PleHistory, PleIndex};
use crate::core::paging_stats::{elapsed_us, PagingTelemetry};
use crate::core::tensor_file::{ModelTensorFiles, RowColumn};
use anyhow::{ensure, Context, Result};
use mlx::{fast::HandoffEvent, Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::{
    alloc::Layout,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Mutex, OnceLock,
    },
    time::Instant,
};

const PAGE: usize = 16384;
const WIDTH: usize = 128;
const HEADS: usize = 16;
const MAX_WINDOW: usize = super::window_tree::MAX_ROWS;
/// Rows of the windows staged at once.
const MAX_ROWS: usize = super::text_model::Qwen4TextModel::SHARED_WINDOW_ROWS;
/// Rows kept from earlier windows: rejected proposals often return.
const KEPT_ROWS: usize = 1 << 15;
/// A lookup row is three reads of scattered pages. Rows the file cache holds
/// take a few threads, which more would only hold up; once a claim takes
/// longer than a cached one, every reader joins to keep the SSD's queue full.
const READERS: usize = 31;
const CACHED_READERS: usize = 3;
const READS_PER_CLAIM: usize = 4;
const CACHED_CLAIM: std::time::Duration = std::time::Duration::from_micros(80);
const FILL_THREADS: usize = 4;
const FILL_BLOCK: usize = 4 << 20;
const HANDOFF_TIMEOUT_MS: u64 = 60_000;

/// The shared memory of windows staged at once: their tokens and parents from
/// the device in the first page, the packed rows from the reader after it.
struct Slot(*mut u8);

// SAFETY: the events order every access to the memory: the device writes the
// first page before it signals, the reader the rest before it signals back.
unsafe impl Send for Slot {}
unsafe impl Sync for Slot {}

impl Slot {
    const ROW_PAGES: usize = 4;
    const BYTES: usize = (1 + Self::ROW_PAGES) * PAGE;

    fn layout() -> Layout {
        Layout::from_size_align(Self::BYTES, PAGE).expect("valid staging layout")
    }

    fn new() -> Result<Self> {
        // SAFETY: the layout has a nonzero size.
        let memory = unsafe { std::alloc::alloc_zeroed(Self::layout()) };
        ensure!(!memory.is_null(), "cannot allocate n-gram staging memory");
        Ok(Self(memory))
    }

    fn array(self: &Arc<Self>, page: usize, pages: usize, shape: &[i32]) -> Result<Array> {
        // SAFETY: both pages are aligned and the array owns the slot.
        Ok(unsafe {
            mlx::fast::array_from_external_buffer_owned(
                self.0 as usize + page * PAGE,
                pages * PAGE,
                shape,
                Dtype::Uint32,
                Arc::clone(self) as Arc<dyn std::any::Any + Send + Sync>,
            )
        }?)
    }

    fn rows(&self) -> *mut u8 {
        // SAFETY: within the allocation.
        unsafe { self.0.add(PAGE) }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.0, Self::layout()) }
    }
}

struct Job {
    slot: Arc<Slot>,
    /// Each window's rows and the history before it.
    windows: Vec<(usize, PleHistory)>,
    value: u64,
    /// Whether the device writes the tokens, and signals once it has.
    handed_over: bool,
}

/// The reads of one job, claimed a few at a time by every reader.
struct Batch {
    columns: Arc<Columns>,
    slot: Arc<Slot>,
    /// Staged row and its shard and row there.
    rows: Vec<(usize, usize, u64)>,
    next: AtomicUsize,
    left: AtomicUsize,
    failure: Mutex<Option<anyhow::Error>>,
    owner: std::thread::Thread,
}

impl Batch {
    /// Claims reads until none is left; `waited` sees how long each took.
    fn run(&self, mut waited: impl FnMut(std::time::Duration)) {
        let total = self.rows.len() * 3;
        loop {
            let started = Instant::now();
            let first = self.next.fetch_add(READS_PER_CLAIM, Ordering::Relaxed);
            if first >= total {
                return;
            }
            let end = (first + READS_PER_CLAIM).min(total);
            for read in first..end {
                let (staged, shard, row) = self.rows[read / 3];
                let part = read % 3;
                let (offset, bytes) = self.columns.part(part);
                // SAFETY: every claimed read has its own range of the staged
                // rows, which only this window's readers touch until the
                // event is signaled.
                let into = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.slot
                            .rows()
                            .add(staged * self.columns.row_bytes + offset),
                        bytes,
                    )
                };
                if let Err(error) = self.columns.shards[shard][part].read_into(row, into) {
                    *self.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                }
            }
            if self.left.fetch_sub(end - first, Ordering::AcqRel) == end - first {
                self.owner.unpark();
            }
            waited(started.elapsed());
        }
    }
}

struct Columns {
    shards: Vec<[RowColumn; 3]>,
    group: usize,
    row_bytes: usize,
}

impl Columns {
    /// Byte offset and length of a packed row's codes, scales or biases.
    fn part(&self, part: usize) -> (usize, usize) {
        let params = WIDTH / self.group * 2;
        match part {
            0 => (0, WIDTH / 2),
            1 => (WIDTH / 2, params),
            _ => (WIDTH / 2 + params, params),
        }
    }
}

struct Reader {
    index: Arc<PleIndex>,
    files: Arc<ModelTensorFiles>,
    columns: Arc<Columns>,
    helpers: Vec<mpsc::Sender<Arc<Batch>>>,
    /// Direct-mapped rows of earlier windows.
    tags: Vec<u64>,
    kept: Vec<u8>,
    telemetry: Arc<PagingTelemetry>,
}

impl Reader {
    fn stage(&mut self, job: &Job) -> Result<()> {
        let n = job.windows.iter().map(|(rows, _)| rows).sum::<usize>();
        // SAFETY: the device wrote these before it signaled.
        let input = unsafe { std::slice::from_raw_parts(job.slot.0.cast::<u32>(), 2 * n) };
        let (tokens, parents) = input.split_at(n);
        let mut lookups = Vec::with_capacity(n * HEADS);
        let mut rows = tokens.iter().zip(parents);
        for (window, before) in &job.windows {
            let mut histories: Vec<PleHistory> = Vec::with_capacity(*window);
            for (token, &parent) in rows.by_ref().take(*window) {
                let mut history = histories
                    .get(parent as i32 as usize)
                    .unwrap_or(before)
                    .clone();
                lookups.extend(
                    self.index
                        .indices(std::slice::from_ref(token), &mut history)?
                        .into_iter()
                        .flatten(),
                );
                histories.push(history);
            }
        }
        ensure!(lookups.len() == n * HEADS, "invalid n-gram window lookup");
        let bytes = self.columns.row_bytes;
        let mut missing = Vec::new();
        for (staged, &row) in lookups.iter().enumerate() {
            let kept = row as usize % KEPT_ROWS;
            if self.tags[kept] == row {
                // SAFETY: the staged rows are this thread's until `run`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.kept.as_ptr().add(kept * bytes),
                        job.slot.rows().add(staged * bytes),
                        bytes,
                    )
                };
            } else {
                let (shard, local) = if self.columns.group == 64 {
                    self.index.head_row(row)?
                } else {
                    self.index.shard_row(row)?
                };
                missing.push((staged, shard as usize, local));
            }
        }
        let stats = self.telemetry.ple.current();
        stats
            .hits
            .fetch_add((lookups.len() - missing.len()) as u64, Ordering::Relaxed);
        stats
            .misses
            .fetch_add(missing.len() as u64, Ordering::Relaxed);
        if missing.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        self.files.validate_sources()?;
        let reads = missing.len() * 3;
        let batch = Arc::new(Batch {
            columns: Arc::clone(&self.columns),
            slot: Arc::clone(&job.slot),
            rows: missing,
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(reads),
            failure: Mutex::new(None),
            owner: std::thread::current(),
        });
        // A helper that ended leaves its reads to the others.
        let wake = |helpers: &[mpsc::Sender<Arc<Batch>>]| {
            for helper in helpers {
                let _ = helper.send(Arc::clone(&batch));
            }
        };
        let useful = self.helpers.len().min(reads / READS_PER_CLAIM);
        let mut woken = useful.min(CACHED_READERS);
        wake(&self.helpers[..woken]);
        batch.run(|claim| {
            if claim > CACHED_CLAIM && woken < useful {
                wake(&self.helpers[woken..useful]);
                woken = useful;
            }
        });
        while batch.left.load(Ordering::Acquire) > 0 {
            std::thread::park();
        }
        if let Some(error) = batch
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(error);
        }
        self.files.validate_sources()?;
        for &(staged, ..) in &batch.rows {
            let row = lookups[staged];
            let kept = row as usize % KEPT_ROWS;
            // SAFETY: every read of the batch is complete.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    job.slot.rows().add(staged * bytes),
                    self.kept.as_mut_ptr().add(kept * bytes),
                    bytes,
                )
            };
            self.tags[kept] = row;
        }
        stats
            .read_bytes
            .fetch_add((batch.rows.len() * bytes) as u64, Ordering::Relaxed);
        stats
            .read_us
            .fetch_add(elapsed_us(started), Ordering::Relaxed);
        Ok(())
    }
}

pub(super) struct PleStream {
    jobs: mpsc::Sender<Job>,
    asked: Arc<HandoffEvent>,
    staged: Arc<HandoffEvent>,
    failure: Arc<Mutex<Option<anyhow::Error>>>,
    slots: Vec<Arc<Slot>>,
    next: u64,
    group: usize,
    columns: Arc<Columns>,
    /// Ends a file cache fill with this reader.
    stop: Arc<AtomicBool>,
}

impl Drop for PleStream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn spawn(name: String, run: impl FnOnce() + Send + 'static) -> Result<()> {
    std::thread::Builder::new()
        .name(name)
        .spawn(move || {
            // The device waits for these threads within a decode step.
            #[cfg(target_os = "macos")]
            // SAFETY: changes only the calling thread's class.
            unsafe {
                libc::pthread_set_qos_class_self_np(
                    libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                    0,
                )
            };
            run()
        })
        .context("starting an n-gram row reader")?;
    Ok(())
}

impl PleStream {
    pub(super) fn new(
        files: &Arc<ModelTensorFiles>,
        shards: &[String],
        index: &Arc<PleIndex>,
        width: usize,
        group: usize,
        telemetry: &Arc<PagingTelemetry>,
    ) -> Result<Self> {
        ensure!(
            width == WIDTH && index.heads() == HEADS,
            "unsupported n-gram row layout"
        );
        let row_bytes = WIDTH / 2 + WIDTH / group * 4;
        ensure!(
            MAX_ROWS * HEADS * row_bytes <= Slot::ROW_PAGES * PAGE,
            "n-gram window exceeds its staging memory"
        );
        let shards = shards
            .iter()
            .map(|name| -> Result<[RowColumn; 3]> {
                Ok([
                    files.row_column(&format!("{name}.weight"))?,
                    files.row_column(&format!("{name}.scales"))?,
                    files.row_column(&format!("{name}.biases"))?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        let mut helpers = Vec::with_capacity(READERS);
        for reader in 0..READERS {
            let (sender, batches) = mpsc::channel::<Arc<Batch>>();
            spawn(format!("ngram-reader-{reader}"), move || {
                for batch in batches {
                    batch.run(|_| ());
                }
            })?;
            helpers.push(sender);
        }
        let columns = Arc::new(Columns {
            shards,
            group,
            row_bytes,
        });
        let mut reader = Reader {
            index: Arc::clone(index),
            files: Arc::clone(files),
            columns: Arc::clone(&columns),
            helpers,
            tags: vec![u64::MAX; KEPT_ROWS],
            kept: vec![0; KEPT_ROWS * row_bytes],
            telemetry: Arc::clone(telemetry),
        };
        let asked = Arc::new(HandoffEvent::new()?);
        let staged = Arc::new(HandoffEvent::new()?);
        let failure = Arc::new(Mutex::new(None));
        let (jobs, queue) = mpsc::channel::<Job>();
        {
            let (asked, staged, failure) = (asked.clone(), staged.clone(), failure.clone());
            spawn("ngram-stager".into(), move || {
                for job in queue {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        ensure!(
                            !job.handed_over || asked.cpu_wait(job.value, HANDOFF_TIMEOUT_MS)?,
                            "the device did not hand over a window's tokens"
                        );
                        reader.stage(&job)
                    }))
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("n-gram row reader panicked")));
                    if let Err(error) = outcome {
                        *failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
                    }
                    // The device must not be left waiting, whatever happened;
                    // the window's owner learns of the failure from `check`.
                    if let Err(error) = staged.cpu_signal(job.value) {
                        tracing::error!(%error, "cannot release a verification window");
                    }
                }
            })?;
        }
        Ok(Self {
            jobs,
            asked,
            staged,
            failure,
            slots: Vec::new(),
            next: 0,
            group,
            columns,
            stop: Arc::new(AtomicBool::new(false)),
        })
    }

    pub(super) fn fill_file_cache(&self) -> Result<()> {
        let next = Arc::new(AtomicUsize::new(0));
        for thread in 0..FILL_THREADS {
            let (columns, stop, next) = (
                Arc::clone(&self.columns),
                Arc::clone(&self.stop),
                Arc::clone(&next),
            );
            std::thread::Builder::new()
                .name(format!("ngram-fill-{thread}"))
                .spawn(move || {
                    let started = Instant::now();
                    let mut block = vec![0; FILL_BLOCK];
                    // The small scales and biases first: two of a row's three
                    // reads.
                    let order = [1, 2, 0];
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let shards = columns.shards.len();
                        if at >= 3 * shards || stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let column = &columns.shards[at % shards][order[at / shards]];
                        if let Err(error) = column.fill_file_cache(&mut block, &stop) {
                            tracing::warn!(%error, "cannot fill the file cache with n-gram rows");
                            break;
                        }
                    }
                    tracing::debug!(
                        elapsed_ms = started.elapsed().as_millis() as u64,
                        "n-gram file cache fill ended"
                    );
                })
                .context("starting an n-gram file cache fill")?;
        }
        Ok(())
    }

    /// Packed rows `[window * heads, words]` of each window's tokens `[1, W]`
    /// u32, whose rows follow its parents `[W]` i32 and the history before
    /// them. The hand-over is submitted before this returns.
    pub(super) fn stage_on(
        &mut self,
        windows: &[(&Array, &Array, &PleHistory)],
        t: StreamOrDevice,
    ) -> Result<Vec<Array>> {
        let rows: usize = windows.iter().map(|(tokens, ..)| tokens.size()).sum();
        ensure!(
            (1..=MAX_ROWS).contains(&rows)
                && windows.iter().all(|(tokens, parents, _)| {
                    (1..=MAX_WINDOW).contains(&tokens.size()) && parents.size() == tokens.size()
                }),
            "invalid n-gram windows of {rows} rows"
        );
        let slot = self.free_slot()?;
        let w = rows as i32;
        let mut input = Vec::with_capacity(2 * windows.len());
        for (tokens, ..) in windows {
            input.push(tokens.reshape_on([-1], t)?);
        }
        for (_, parents, _) in windows {
            input.push(parents.astype_on(Dtype::Uint32, t)?.reshape_on([-1], t)?);
        }
        let input = mlx::ops::shape::concatenate_on(&input.iter().collect::<Vec<_>>(), 0, t)?;
        let input = mlx::fast::copy_into_external_on(&input, &slot.array(0, 1, &[2 * w])?, &[], t)?;
        let asked = self.asked.signal_after_on(&input, &[], self.next + 1, t)?;
        let windows = windows
            .iter()
            .map(|(tokens, _, history)| (tokens.size(), (*history).clone()))
            .collect();
        let rows = self.read_on(slot, windows, true, t)?;
        mlx::transforms::async_eval(&[&asked])?;
        Ok(rows)
    }

    /// [`Self::stage_on`] for tokens the host has seen: nothing waits for
    /// the device.
    pub(super) fn stage_seen_on(
        &mut self,
        windows: &[(&[u32], &[i32], &PleHistory)],
        t: StreamOrDevice,
    ) -> Result<Vec<Array>> {
        let rows: usize = windows.iter().map(|(tokens, ..)| tokens.len()).sum();
        ensure!(
            (1..=MAX_ROWS).contains(&rows)
                && windows.iter().all(|(tokens, parents, _)| {
                    (1..=MAX_WINDOW).contains(&tokens.len()) && parents.len() == tokens.len()
                }),
            "invalid n-gram windows of {rows} rows"
        );
        let slot = self.free_slot()?;
        let tokens = windows
            .iter()
            .flat_map(|(tokens, ..)| tokens.iter().copied());
        let parents = windows
            .iter()
            .flat_map(|(_, parents, _)| parents.iter().map(|&parent| parent as u32));
        for (at, word) in tokens.chain(parents).enumerate() {
            // SAFETY: the first page holds the words of `MAX_ROWS` rows, and
            // nothing else refers to a free slot.
            unsafe { slot.0.cast::<u32>().add(at).write(word) };
        }
        let windows = windows
            .iter()
            .map(|(tokens, _, history)| (tokens.len(), (*history).clone()))
            .collect();
        self.read_on(slot, windows, false, t)
    }

    fn free_slot(&mut self) -> Result<Arc<Slot>> {
        if let Some(slot) = self.slots.iter().find(|slot| Arc::strong_count(slot) == 1) {
            return Ok(Arc::clone(slot));
        }
        let slot = Arc::new(Slot::new()?);
        self.slots.push(Arc::clone(&slot));
        Ok(slot)
    }

    /// Queues the reads of the tokens in `slot`; each window's rows, which the
    /// device waits for.
    fn read_on(
        &mut self,
        slot: Arc<Slot>,
        windows: Vec<(usize, PleHistory)>,
        handed_over: bool,
        t: StreamOrDevice,
    ) -> Result<Vec<Array>> {
        let words = (WIDTH / 2 + WIDTH / self.group * 4) as i32 / 4;
        let spans: Vec<i32> = windows
            .iter()
            .map(|(rows, _)| (rows * HEADS) as i32)
            .collect();
        let rows = slot.array(1, Slot::ROW_PAGES, &[spans.iter().sum(), words])?;
        let value = self.next + 1;
        let rows = self.staged.wait_before_on(&rows, value, &[], t)?;
        self.next = value;
        self.jobs
            .send(Job {
                slot,
                windows,
                value,
                handed_over,
            })
            .ok()
            .context("the n-gram row reader stopped")?;
        if spans.len() == 1 {
            return Ok(vec![rows]);
        }
        let mut first = 0;
        spans
            .into_iter()
            .map(|span| {
                let own = rows.slice_on([first, 0], [first + span, words], t)?;
                first += span;
                Ok(own)
            })
            .collect()
    }

    /// Fails if any window since the last call was staged without its rows.
    /// Waits for the windows still being read, as the device does.
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            self.staged.cpu_wait(self.next, 2 * HANDOFF_TIMEOUT_MS)?,
            "the n-gram row reader stalled"
        );
        match self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            Some(error) => Err(error.context("reading a window's n-gram rows")),
            None => Ok(()),
        }
    }

    /// The embeddings `[window, heads * width]` of the first `window` tokens
    /// of staged rows, with the resident table's arithmetic.
    pub(super) fn embeddings(
        &self,
        staged: &Array,
        window: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
        if KERNEL.get().is_none() {
            let kernel = MetalKernel::builder("ironmlx_qwen4_ple_staged")
                .inputs(&["rows"])
                .outputs(&["out"])
                .source(
                    r#"
                    uint c=thread_position_in_grid.x,i=thread_position_in_grid.y;
                    auto bytes=reinterpret_cast<const device uchar*>(rows+i*(16+128/G));
                    const uint v=(bytes[c/2]>>(4*(c%2)))&15u;
                    auto params=reinterpret_cast<const device bfloat*>(bytes+64);
                    out[i*128+c]=bfloat(metal::fma(float(v),float(params[c/G]),float(params[128/G+c/G])));
                "#,
                )
                .build()?;
            let _ = KERNEL.set(kernel);
        }
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[staged])
            .output_shapes(&[Shape::from([1, window, (HEADS * WIDTH) as i32])])
            .output_dtypes(&[Dtype::Bfloat16])
            .template_int("G", self.group as i32)
            .grid(WIDTH as i32, window * HEADS as i32, 1)
            .threadgroup(32, 4, 1)
            .stream(t)
            .dispatch()?;
        Ok(out.take_at(0)?)
    }
}
