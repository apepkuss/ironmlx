//! Sparse QSA history with immutable SSD pages and bounded selected-page
//! gathers. Indexer summaries and recurrent/PLE state remain in RAM.
use super::kv_pack::{self, row_bytes, PACKED_ROW, ROW};
use crate::core::active_pages::{gather_into, ActivePage, ActivePageFile, ActivePagesPool};
use anyhow::{ensure, Context, Result};
use mlx::ops::shape::{concatenate_on, contiguous_on, stack_on, transpose_axes_on};
use mlx::{Array, Dtype, StreamOrDevice};
use std::sync::Arc;

pub(crate) struct PagedQsa {
    pool: Arc<ActivePagesPool>,
    file: Arc<ActivePageFile>,
    pages: Arc<Vec<Arc<ActivePage>>>,
    tail: Arc<Vec<u8>>,
    tokens: usize,
    ratio: usize,
    heads: i32,
    dim: i32,
    /// Pages hold packed 8-bit rows (see [`kv_pack`]) instead of BF16 ones.
    packed: bool,
    /// What the next multi-row attention reads first, started by the append
    /// before it. Owned by this history alone and dropped on any change.
    ahead: std::sync::Mutex<Option<Box<Ahead>>>,
    /// Pages each query row selects, as the last multi-row attention saw.
    picks: std::sync::atomic::AtomicUsize,
}
/// A model's own multi-row prefill kernels for a paged history. Both take
/// absolute page selections `[1, rows, picks]` and absolute query ends
/// `[1, rows]`; `None` keeps the generic kernel. A history of packed rows
/// reaches `whole` as those rows and a span fold as the BF16 values they
/// read back as.
pub(crate) trait PagedPrefill {
    /// Attention over the whole history: `k`/`v` hold every page.
    fn whole(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        selected: &Array,
        ends: &Array,
    ) -> Result<Option<Array>>;
    /// Starts folding the history span by span.
    fn spans<'a>(
        &'a self,
        q: &'a Array,
        selected: &Array,
        ends: &Array,
    ) -> Result<Option<Box<dyn SpanFold + 'a>>>;
}
/// Attention folded over contiguous history spans, in increasing order.
pub(crate) trait SpanFold {
    /// Folds pages `[lo, hi)`; `k`/`v` hold exactly those pages.
    fn fold(&mut self, k: &Array, v: &Array, span: (i32, i32)) -> Result<()>;
    /// The arrays to evaluate before the span's pages may be released.
    fn state(&self) -> Vec<&Array>;
    fn finish(self: Box<Self>) -> Result<Array>;
}
/// The generic span kernel of [`super::qsa_partial`].
struct GenericFold<'a> {
    state: Option<super::qsa_partial::SpanState>,
    q: &'a Array,
    selected: Array,
    ends: Array,
    scale: f32,
    ratio: i32,
    target: StreamOrDevice,
}
impl SpanFold for GenericFold<'_> {
    fn fold(&mut self, k: &Array, v: &Array, span: (i32, i32)) -> Result<()> {
        let state = self
            .state
            .take()
            .context("active QSA span state was lost")?;
        self.state = Some(super::qsa_partial::fold_span_on(
            state,
            self.q,
            k,
            v,
            &self.selected,
            &self.ends,
            span,
            self.scale,
            self.ratio,
            self.target,
        )?);
        Ok(())
    }
    fn state(&self) -> Vec<&Array> {
        self.state.iter().flat_map(|s| s.arrays()).collect()
    }
    fn finish(self: Box<Self>) -> Result<Array> {
        let dims = self.q.shape();
        let (heads, rows) = (dims.as_slice()[1], dims.as_slice()[2]);
        self.state
            .context("active QSA span state was lost")?
            .finish_on(heads, rows, self.q.dtype(), self.target)
    }
}
struct Ahead {
    span: (usize, usize),
    /// Pages from the span start read from disk; the rest come from `extra`.
    read: std::thread::JoinHandle<Result<Arc<Staging>>>,
    head: usize,
    extra: Vec<u8>,
}
impl Clone for PagedQsa {
    fn clone(&self) -> Self {
        Self {
            pool: Arc::clone(&self.pool),
            file: Arc::clone(&self.file),
            pages: Arc::clone(&self.pages),
            tail: Arc::clone(&self.tail),
            tokens: self.tokens,
            ratio: self.ratio,
            heads: self.heads,
            dim: self.dim,
            packed: self.packed,
            ahead: std::sync::Mutex::default(),
            picks: std::sync::atomic::AtomicUsize::new(
                self.picks.load(std::sync::atomic::Ordering::Relaxed),
            ),
        }
    }
}
impl PagedQsa {
    /// An empty history whose appends are BF16 rows of `dim`, or with
    /// `packed` the packed rows of [`kv_pack`].
    pub fn new(
        pool: Arc<ActivePagesPool>,
        heads: i32,
        dim: i32,
        ratio: i32,
        packed: bool,
    ) -> Result<Self> {
        ensure!(
            heads > 0 && dim > 0 && ratio > 0 && (!packed || dim == ROW),
            "invalid active QSA geometry"
        );
        let bytes = (heads as usize)
            .checked_mul(row_bytes(dim, packed))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(ratio as usize))
            .context("active QSA page overflow")?;
        let file = pool.file(bytes)?;
        Ok(Self {
            pool,
            file,
            pages: Arc::default(),
            tail: Arc::default(),
            tokens: 0,
            ratio: ratio as usize,
            heads,
            dim,
            packed,
            ahead: std::sync::Mutex::default(),
            picks: std::sync::atomic::AtomicUsize::new(0),
        })
    }
    fn token_bytes(&self) -> usize {
        2 * self.heads as usize * row_bytes(self.dim, self.packed)
    }
    /// Elements and type of a stored key or value row.
    fn row(&self) -> (i32, Dtype) {
        if self.packed {
            (PACKED_ROW, Dtype::Uint8)
        } else {
            (self.dim, Dtype::Bfloat16)
        }
    }
    fn page_bytes(&self) -> usize {
        self.ratio * self.token_bytes()
    }
    pub fn append(&mut self, keys: &Array, values: &Array, target: StreamOrDevice) -> Result<()> {
        *self.ahead.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        let shape = keys.shape();
        let dims = shape.as_slice();
        let (width, dtype) = self.row();
        ensure!(
            dims.len() == 4
                && dims[0] == 1
                && dims[1] == self.heads
                && dims[2] > 0
                && dims[3] == width
                && keys.dtype() == dtype
                && values.shape() == shape
                && values.dtype() == keys.dtype(),
            "invalid active QSA append"
        );
        let rows = dims[2] as usize;
        let stored = self.pages.len();
        // Read the stored part of what the attention will need first while
        // the GPU produces these keys and values.
        let mut ahead = self.read_ahead(rows, self.tokens + rows);
        let k = transpose_axes_on(keys, [0, 2, 1, 3], target)?;
        let v = transpose_axes_on(values, [0, 2, 1, 3], target)?;
        let packed = contiguous_on(&stack_on(&[&k, &v], 2, target)?, false, target)?;
        packed.eval()?;
        let mut bytes = vec![0; dims[2] as usize * self.token_bytes()];
        packed.read_bytes_into(0, &mut bytes)?;
        let mut combined = Vec::with_capacity(self.tail.len() + bytes.len());
        combined.extend_from_slice(&self.tail);
        combined.extend(bytes);
        // Do not mutate the logical generation until every write succeeds.
        let payloads: Vec<_> = combined.chunks_exact(self.page_bytes()).collect();
        let mut written = Vec::with_capacity(payloads.len());
        let pages_per_batch = self.pool.config.pack_bytes / self.page_bytes();
        for batch in payloads.chunks(pages_per_batch) {
            // A large admitted prefill can exceed the gather payload ceiling.
            // Keep each write bounded and publish only after all batches succeed.
            written.extend(self.file.write_batch(batch)?);
        }
        let tail = combined
            .chunks_exact(self.page_bytes())
            .remainder()
            .to_vec();
        if !written.is_empty() {
            Arc::make_mut(&mut self.pages).extend(written);
        }
        self.tail = Arc::new(tail);
        self.tokens += rows;
        if let Some(ahead) = ahead.as_mut() {
            // Pages from `stored` on start with this append's bytes.
            let from = ahead.span.0 + ahead.head;
            if from < ahead.span.1 {
                let size = self.page_bytes();
                let begin = (from - stored) * size;
                let end = ((ahead.span.1 - stored) * size).min(combined.len());
                ahead.extra = combined[begin..end].to_vec();
            }
        }
        *self.ahead.get_mut().unwrap_or_else(|e| e.into_inner()) = ahead.map(Box::new);
        Ok(())
    }
    pub fn trim(&mut self, tokens: usize) -> Result<()> {
        *self.ahead.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        ensure!(tokens <= self.tokens, "active QSA rollback exceeds history");
        let complete = tokens / self.ratio;
        let remainder = tokens % self.ratio;
        let tail = if remainder == 0 {
            Vec::new()
        } else if complete == self.pages.len() {
            self.tail[..remainder * self.token_bytes()].to_vec()
        } else {
            self.pages[complete].read()?[..remainder * self.token_bytes()].to_vec()
        };
        if complete < self.pages.len() {
            Arc::make_mut(&mut self.pages).truncate(complete);
        }
        self.tail = Arc::new(tail);
        self.tokens = tokens;
        Ok(())
    }
    /// The keys and values of `pages`: the rows as stored with `stored_rows`,
    /// else their BF16 values.
    fn arrays(
        &self,
        pages: &[usize],
        stored_rows: bool,
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        ensure!(
            !pages.is_empty()
                && pages
                    .len()
                    .checked_mul(self.page_bytes())
                    .is_some_and(|n| n <= self.pool.config.pack_bytes),
            "active QSA gather exceeds RAM budget"
        );
        ensure!(
            pages.iter().all(|&p| p < self.tokens.div_ceil(self.ratio)),
            "active QSA page out of range"
        );
        // Selections are sorted, so stored pages come first and the partial
        // tail, if selected, is the single last page.
        let stored = pages.partition_point(|&p| p < self.pages.len());
        ensure!(
            pages.len() - stored <= 1 && pages[..stored].is_sorted(),
            "active QSA gather is not ordered"
        );
        let disk: Vec<_> = pages[..stored]
            .iter()
            .map(|&p| Arc::clone(&self.pages[p]))
            .collect();
        let tail = (stored < pages.len()).then(|| Arc::clone(&self.tail));
        let staging = fill(&disk, tail.as_deref().map(Vec::as_slice), self.page_bytes())?;
        self.wrap(staging, pages.len(), stored_rows, target)
    }
    /// Wraps a filled staging buffer of `pages` pages as keys and values, see
    /// [`Self::arrays`].
    fn wrap(
        &self,
        staging: Arc<Staging>,
        pages: usize,
        stored_rows: bool,
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        let tokens = i32::try_from(pages * self.ratio)?;
        let (width, dtype) = self.row();
        // SAFETY: the staging memory is page aligned, filled above and never
        // written again; the owner keeps it alive through the GPU's last use.
        let packed = unsafe {
            mlx::fast::array_from_external_buffer_owned(
                staging.address(),
                staging.len(),
                &[tokens, 2, self.heads, width],
                dtype,
                staging.clone(),
            )?
        };
        let (rows, width) = if self.packed && !stored_rows {
            (kv_pack::unpack_on(&packed, target)?, self.dim)
        } else {
            (packed, width)
        };
        let get = |which| -> Result<Array> {
            let array = mlx::ops::indexing::slice_strided_on(
                &rows,
                [0, which, 0, 0],
                [tokens, which + 1, self.heads, width],
                [1, 1, 1, 1],
                target,
            )?
            .reshape_on([1, tokens, self.heads, width], target)?;
            Ok(transpose_axes_on(&array, [0, 2, 1, 3], target)?)
        };
        Ok((get(0)?, get(1)?))
    }
    /// The whole history as the rows it stores.
    pub fn materialize(&self, target: StreamOrDevice) -> Result<(Array, Array)> {
        let (width, _) = self.row();
        let (k, v) = self.arrays(
            &(0..self.tokens.div_ceil(self.ratio)).collect::<Vec<_>>(),
            true,
            target,
        )?;
        let cut = |a: &Array| -> Result<Array> {
            Ok(mlx::ops::indexing::slice_strided_on(
                a,
                [0, 0, 0, 0],
                [1, self.heads, self.tokens as i32, width],
                [1, 1, 1, 1],
                target,
            )?)
        };
        Ok((cut(&k)?, cut(&v)?))
    }
    /// Contiguous page spans of the history, each half the gather budget.
    fn spans(&self) -> Vec<(usize, usize)> {
        self.spans_for(self.tokens)
    }
    fn spans_for(&self, tokens: usize) -> Vec<(usize, usize)> {
        let pages = tokens.div_ceil(self.ratio);
        let half = (self.pool.config.pack_bytes / self.page_bytes() / 2).max(1);
        let width = pages.div_ceil(pages.div_ceil(half)).max(1);
        (0..pages)
            .step_by(width)
            .map(|lo| (lo, (lo + width).min(pages)))
            .collect()
    }
    /// For an append of `rows` query rows that can select every page of the
    /// history, starts reading the stored part of what the attention will
    /// need first: the whole history when it fits one gather, else its first
    /// span. The history will hold `tokens` tokens.
    fn read_ahead(&mut self, rows: usize, tokens: usize) -> Option<Ahead> {
        let pages = tokens.div_ceil(self.ratio);
        let max_pages = self.pool.config.pack_bytes / self.page_bytes();
        let reach = rows.saturating_mul(*self.picks.get_mut());
        let span = if pages <= max_pages {
            if rows < 2 || reach < pages {
                return None;
            }
            (0, pages)
        } else {
            if rows < 2 || reach <= max_pages {
                return None;
            }
            self.spans_for(tokens)[0]
        };
        let stored = span.1.min(self.pages.len()).max(span.0);
        let disk = self.pages[span.0..stored].to_vec();
        let head = disk.len();
        let size = self.page_bytes();
        let total = span.1 - span.0;
        let read = std::thread::Builder::new()
            .name("active-qsa-read-ahead".into())
            .spawn(move || {
                let staging = Arc::new(Staging::new(total * size)?);
                // SAFETY: no array wraps the staging memory yet, and this is
                // the only view of it.
                let bytes = unsafe { staging.bytes_mut(head * size) };
                gather_into(&disk, bytes)?;
                Ok(staging)
            })
            .ok()?;
        Some(Ahead {
            span,
            read,
            head,
            extra: Vec::new(),
        })
    }
    /// The pages of `span`, from the read started ahead when it matches.
    fn take_or_read(
        &self,
        span: (usize, usize),
        stored_rows: bool,
        target: StreamOrDevice,
    ) -> Result<(Array, Array)> {
        let ahead = self
            .ahead
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .filter(|ahead| ahead.span == span);
        match ahead {
            Some(ahead) => {
                let staging = ahead
                    .read
                    .join()
                    .map_err(|_| anyhow::anyhow!("active QSA read-ahead panicked"))??;
                let size = self.page_bytes();
                let offset = ahead.head * size;
                // SAFETY: the reader has finished and returned the only
                // reference; no array wraps the memory yet.
                let bytes = unsafe { staging.bytes_mut((span.1 - span.0) * size) };
                bytes[offset..offset + ahead.extra.len()].copy_from_slice(&ahead.extra);
                self.wrap(staging, span.1 - span.0, stored_rows, target)
            }
            None => self.arrays(&(span.0..span.1).collect::<Vec<_>>(), stored_rows, target),
        }
    }
    /// Multi-row sparse attention that reads the history once, in contiguous
    /// spans, folding every span into all rows. The next span is read while
    /// the GPU folds the current one, so two spans are alive at a time and
    /// each takes half the gather budget.
    fn attention_by_span(
        &self,
        mut fold: Box<dyn SpanFold + '_>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let spans = self.spans();
        let read =
            |&(lo, hi): &(usize, usize)| self.arrays(&(lo..hi).collect::<Vec<_>>(), false, target);
        let mut next = Some(self.take_or_read(spans[0], false, target)?);
        for (index, &(lo, hi)) in spans.iter().enumerate() {
            let (k, v) = next.take().context("active QSA span was not read")?;
            fold.fold(&k, &v, (i32::try_from(lo)?, i32::try_from(hi)?))?;
            mlx::transforms::async_eval(&fold.state())?;
            if let Some(span) = spans.get(index + 1) {
                next = Some(read(span)?);
            }
            // This span's pages are released only after its fold is done.
            mlx::transforms::eval(&fold.state())?;
        }
        fold.finish()
    }
    pub fn attention(
        &self,
        q: &Array,
        selected: Option<&Array>,
        start: i32,
        scale: f32,
        prefill: Option<&dyn PagedPrefill>,
        target: StreamOrDevice,
    ) -> Result<Array> {
        let seq = q.shape().as_slice()[2] as usize;
        let pages = self.tokens.div_ceil(self.ratio);
        let max_pages = self.pool.config.pack_bytes / self.page_bytes();
        if let (Some(selected), Some(prefill), true) = (selected, prefill, seq > 1) {
            let picks = selected.shape().as_slice()[2] as usize;
            self.picks
                .store(picks, std::sync::atomic::Ordering::Relaxed);
            let ends: Vec<i32> = (1..=seq as i32).map(|row| start + row).collect();
            let ends = Array::try_from((ends.as_slice(), [1, seq as i32]))?;
            if pages <= max_pages {
                // The history fits one gather: read it whole and keep the
                // selection on the GPU, so the model's kernel sees what it
                // sees without paging. Rows that cannot reach every page read
                // more than they select, but only within that one gather.
                let (k, v) = self.take_or_read((0, pages), true, target)?;
                return match prefill.whole(q, &k, &v, selected, &ends)? {
                    Some(output) => Ok(output),
                    None => super::qsa_kernel::prefill_on(
                        q,
                        &kv_pack::values_on(&k, target)?,
                        &kv_pack::values_on(&v, target)?,
                        selected,
                        &ends,
                        scale,
                        self.ratio as i32,
                        target,
                    ),
                };
            } else if pages > max_pages && seq * picks > max_pages {
                // The rows can select more pages than one gather holds.
                if let Some(fold) = prefill.spans(q, selected, &ends)? {
                    return self.attention_by_span(fold, target);
                }
            }
        }
        let (selection, picks) = if let Some(selected) = selected {
            (
                selected.to_vec::<i32>()?,
                selected.shape().as_slice()[2] as usize,
            )
        } else {
            (Vec::new(), 0)
        };
        if seq > 1 && picks > 0 {
            self.picks
                .store(picks, std::sync::atomic::Ordering::Relaxed);
        }
        let by_span = seq > 1
            && overflows(
                &selection,
                picks,
                seq,
                start as usize,
                self.ratio,
                max_pages,
            );
        if let (Some(selected), true) = (selected, by_span) {
            // The rows' selections together cover nearly the whole history,
            // so splitting rows would read most of it again for every tile.
            let rows = seq as i32;
            let ends: Vec<i32> = (1..=rows).map(|row| start + row).collect();
            let fold = GenericFold {
                state: Some(super::qsa_partial::SpanState::new(
                    q.shape().as_slice()[1],
                    rows,
                    self.dim,
                )?),
                q,
                selected: mlx::ops::sort::sort_on(
                    &selected.astype_on(Dtype::Int32, target)?,
                    -1,
                    target,
                )?,
                ends: Array::try_from((ends.as_slice(), [1, rows]))?,
                scale,
                ratio: self.ratio as i32,
                target,
            };
            return self.attention_by_span(Box::new(fold), target);
        }
        let tiles = plan(
            &selection,
            picks,
            seq,
            start as usize,
            self.ratio,
            max_pages,
        )?;
        let mut outputs = Vec::new();
        for tile in tiles {
            let whole_history =
                tile.pages.len() == pages && tile.pages.last() == Some(&(pages - 1));
            let (k, v) = if whole_history {
                self.take_or_read((0, pages), false, target)?
            } else {
                self.arrays(&tile.pages, false, target)?
            };
            let queries = mlx::ops::indexing::slice_strided_on(
                q,
                [0, 0, tile.start as i32, 0],
                [1, q.shape().as_slice()[1], tile.end as i32, self.dim],
                [1, 1, 1, 1],
                target,
            )?;
            let output = if seq == 1 {
                if self.tokens >= 4096 {
                    super::indexed_sdpa::decode(
                        &queries,
                        &k,
                        &v,
                        &tile.pages,
                        self.tokens,
                        self.ratio,
                        scale,
                        target,
                    )?
                } else {
                    // A rollback across the tier boundary can temporarily fall
                    // below native two-pass dispatch. This bounded history uses
                    // the original native shape and mask, never renumbered keys.
                    let (keys, values) = self.materialize(target)?;
                    let mut mask = vec![false; self.tokens];
                    for &page in &tile.pages {
                        let start = page * self.ratio;
                        let end = (start + self.ratio).min(self.tokens);
                        mask[start..end].fill(true);
                    }
                    let mask = Array::try_from((mask.as_slice(), [1, 1, 1, self.tokens as i32]))?;
                    mlx::fast::scaled_dot_product_attention_on(
                        &queries,
                        &kv_pack::values_on(&keys, target)?,
                        &kv_pack::values_on(&values, target)?,
                        scale,
                        "",
                        if selected.is_some() {
                            Some(&mask)
                        } else {
                            None
                        },
                        None,
                        target,
                    )?
                }
            } else {
                let selected = Array::try_from((
                    tile.selected.as_slice(),
                    [1, (tile.end - tile.start) as i32, tile.picks as i32],
                ))?;
                let ends =
                    Array::try_from((tile.ends.as_slice(), [1, (tile.end - tile.start) as i32]))?;
                super::qsa_kernel::prefill_on(
                    &queries,
                    &k,
                    &v,
                    &selected,
                    &ends,
                    scale,
                    self.ratio as i32,
                    target,
                )?
            };
            // Release packed history before packing another tile; otherwise a
            // lazy output list would retain every tile's selected KV buffers.
            output.eval()?;
            outputs.push(output);
        }
        Ok(concatenate_on(
            &outputs.iter().collect::<Vec<_>>(),
            2,
            target,
        )?)
    }
}

/// Page-aligned host memory that a gathered history is read into and the
/// GPU then uses in place, without another copy.
/// Reads `disk` pages, then `tail` zero-padded to a page, into new staging.
fn fill(disk: &[Arc<ActivePage>], tail: Option<&[u8]>, page_bytes: usize) -> Result<Arc<Staging>> {
    let pages = disk.len() + usize::from(tail.is_some());
    let staging = Arc::new(Staging::new(pages * page_bytes)?);
    // SAFETY: no array wraps the staging memory yet, and this is the only
    // view of it.
    let bytes = unsafe { staging.bytes_mut(pages * page_bytes) };
    let (head, rest) = bytes.split_at_mut(disk.len() * page_bytes);
    gather_into(disk, head)?;
    if let Some(tail) = tail {
        rest[..tail.len()].copy_from_slice(tail);
        rest[tail.len()..].fill(0);
    }
    Ok(staging)
}
struct Staging {
    address: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}
// SAFETY: the memory is plain bytes; it is written only before any array
// wraps it and only read afterwards.
unsafe impl Send for Staging {}
unsafe impl Sync for Staging {}
impl Staging {
    /// Metal wraps external memory in whole 16 KiB pages.
    const PAGE: usize = 16 << 10;
    /// From this size on the memory is mapped, not allocated: a prefill's
    /// gathers all differ in length, and the allocator kept the freed ones,
    /// 4 GB of them over a 128K prompt on M5 Max.
    const MAPPED: usize = 16 << 20;
    fn new(bytes: usize) -> Result<Self> {
        let layout = std::alloc::Layout::from_size_align(
            bytes.max(1).next_multiple_of(Self::PAGE),
            Self::PAGE,
        )?;
        let address = if layout.size() < Self::MAPPED {
            // SAFETY: the layout has a non-zero size.
            unsafe { std::alloc::alloc_zeroed(layout) }
        } else {
            // SAFETY: a new private mapping of a non-zero size.
            let address = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    layout.size(),
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_ANON | libc::MAP_PRIVATE,
                    -1,
                    0,
                )
            };
            if address == libc::MAP_FAILED {
                std::ptr::null_mut()
            } else {
                address.cast()
            }
        };
        let address =
            std::ptr::NonNull::new(address).context("active QSA staging allocation failed")?;
        Ok(Self { address, layout })
    }
    fn address(&self) -> usize {
        self.address.as_ptr() as usize
    }
    fn len(&self) -> usize {
        self.layout.size()
    }
    /// # Safety
    /// No other reference to the memory may be alive.
    #[allow(clippy::mut_from_ref)]
    unsafe fn bytes_mut(&self, bytes: usize) -> &mut [u8] {
        debug_assert!(bytes <= self.len());
        std::slice::from_raw_parts_mut(self.address.as_ptr(), bytes)
    }
}
impl Drop for Staging {
    fn drop(&mut self) {
        if self.layout.size() < Self::MAPPED {
            // SAFETY: allocated in `new` with this layout.
            unsafe { std::alloc::dealloc(self.address.as_ptr(), self.layout) };
        } else {
            // SAFETY: mapped in `new` with this size.
            unsafe { libc::munmap(self.address.as_ptr().cast(), self.layout.size()) };
        }
    }
}

struct Tile {
    start: usize,
    end: usize,
    pages: Vec<usize>,
    selected: Vec<i32>,
    ends: Vec<i32>,
    picks: usize,
}
/// Whether the rows' pages, as [`plan`] counts them, exceed one gather:
/// exactly when [`plan`] would return more than one tile.
fn overflows(
    selected: &[i32],
    picks: usize,
    seq: usize,
    start: usize,
    ratio: usize,
    max_pages: usize,
) -> bool {
    if picks == 0 || ratio == 0 || selected.len() != seq * picks {
        return false;
    }
    let mut member = vec![false; (start + seq) / ratio + 1];
    let mut union = 0;
    for row in 0..seq {
        let end = start + row + 1;
        let complete = end / ratio;
        let partial = (!end.is_multiple_of(ratio)).then_some(complete);
        let pages = selected[row * picks..(row + 1) * picks]
            .iter()
            .filter_map(|&b| (b >= 0 && (b as usize) < complete).then_some(b as usize))
            .chain(partial);
        for page in pages {
            if !std::mem::replace(&mut member[page], true) {
                union += 1;
                if union > max_pages {
                    return true;
                }
            }
        }
    }
    false
}
fn plan(
    selected: &[i32],
    picks: usize,
    seq: usize,
    start: usize,
    ratio: usize,
    max_pages: usize,
) -> Result<Vec<Tile>> {
    ensure!(
        ratio > 0 && seq > 0 && max_pages > 0 && selected.len() == seq * picks,
        "invalid active QSA selection layout"
    );
    let mut tiles = Vec::new();
    // Page ids never exceed the last query's partial block; a flat membership
    // table keeps the per-row union check linear in the row's picks.
    let mut member = vec![false; (start + seq) / ratio + 1];
    let mut first = 0;
    while first < seq {
        let mut union = Vec::new();
        let mut last = first;
        while last < seq {
            let end = start + last + 1;
            let complete = end / ratio;
            let mut pages: Vec<usize> = if picks == 0 {
                (0..complete).collect()
            } else {
                selected[last * picks..(last + 1) * picks]
                    .iter()
                    .filter_map(|&b| (b >= 0 && (b as usize) < complete).then_some(b as usize))
                    .collect()
            };
            if !end.is_multiple_of(ratio) {
                pages.push(complete);
            }
            let added = union.len();
            for page in pages {
                if !std::mem::replace(&mut member[page], true) {
                    union.push(page);
                }
            }
            if union.len() > max_pages {
                for page in union.drain(added..) {
                    member[page] = false;
                }
                ensure!(
                    last > first,
                    "active QSA gather budget cannot fit one query"
                );
                break;
            }
            last += 1;
        }
        for &page in &union {
            member[page] = false;
        }
        let mut pages = union;
        pages.sort_unstable();
        ensure!(!pages.is_empty(), "active QSA selected no history");
        let output_picks = if picks == 0 {
            (start + last).div_ceil(ratio).max(1)
        } else {
            picks
        };
        let mut mapped = Vec::new();
        let mut ends = Vec::new();
        for row in first..last {
            let end = start + row + 1;
            let complete = end / ratio;
            let selected: Vec<i32> = if picks == 0 {
                std::iter::repeat_n(-1, output_picks - complete)
                    .chain(0..complete as i32)
                    .collect()
            } else {
                selected[row * picks..(row + 1) * picks].to_vec()
            };
            for b in selected {
                mapped.push(if b < 0 || b as usize >= complete {
                    -1
                } else {
                    pages
                        .binary_search(&(b as usize))
                        .map_err(|_| anyhow::anyhow!("active QSA lost selected block"))?
                        as i32
                });
            }
            let tail = pages.partition_point(|&p| p < complete);
            ends.push(i32::try_from(tail * ratio + end % ratio)?);
        }
        tiles.push(Tile {
            start: first,
            end: last,
            pages,
            selected: mapped,
            ends,
            picks: output_picks,
        });
        first = last;
    }
    Ok(tiles)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn assert_close(expected: &Array, actual: &Array) {
        let expected = expected
            .astype(Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let actual = actual
            .astype(Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(expected.len(), actual.len());
        let worst = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0f32, f32::max);
        // At most one BF16 rounding step (2^-7 relative).
        assert!(worst <= 1. / 128., "span attention drifted by {worst}");
    }
    #[test]
    #[ignore = "requires actual Apple GPU; history spans against one pass"]
    fn span_attention_matches_one_pass_over_history() {
        let root = std::env::temp_dir().join(format!("qsa-span-{}", uuid::Uuid::new_v4()));
        let pool = ActivePagesPool::new(crate::core::active_pages::ActivePagesConfig {
            root: root.clone(),
            cache_bytes: 1 << 20,
            pack_bytes: 4 << 20,
            disk_bytes: 32 << 20,
            min_free_bytes: 0,
        })
        .unwrap();
        let (seq, rows, picks) = (6147i32, 16i32, 128usize);
        let start = seq - rows;
        let data =
            mlx::ops::constructors::arange(0., (2 * seq * 256) as f64, 1., Dtype::Float32).unwrap();
        let wave = |a: &Array| {
            a.reshape([1, 2, seq, 256])
                .unwrap()
                .astype(Dtype::Bfloat16)
                .unwrap()
        };
        let k = wave(&mlx::ops::unary::sin(&data).unwrap());
        let v = wave(
            &mlx::ops::unary::cos(
                &mlx::ops::binary::multiply(
                    &data,
                    &Array::try_from((&[0.37f32][..], [1])).unwrap(),
                )
                .unwrap(),
            )
            .unwrap(),
        );
        let mut history = PagedQsa::new(pool.clone(), 2, 256, 4, false).unwrap();
        history.append(&k, &v, ().into()).unwrap();
        // Unsorted picks with leading sentinels, distinct per row and causal.
        let mut seed = 0x9e37_79b9u32;
        let mut selection = Vec::new();
        for row in 0..rows {
            let complete = (start + row + 1) / 4;
            let mut chosen = std::collections::BTreeSet::new();
            while chosen.len() < picks - 8 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                chosen.insert((seed >> 8) as i32 % complete);
            }
            let mut row_picks: Vec<i32> = chosen.into_iter().rev().collect();
            row_picks.extend(std::iter::repeat_n(-1, 8));
            row_picks.rotate_left(row as usize % picks);
            selection.extend(row_picks);
        }
        let selected = Array::try_from((selection.as_slice(), [1, rows, picks as i32])).unwrap();
        assert!(
            plan(&selection, picks, rows as usize, start as usize, 4, 512)
                .unwrap()
                .len()
                > 1
        );
        let q = wave(
            &mlx::ops::unary::sin(
                &mlx::ops::binary::multiply(&data, &Array::try_from((&[1.7f32][..], [1])).unwrap())
                    .unwrap(),
            )
            .unwrap(),
        )
        .reshape([1, 2 * seq, 1, 256])
        .unwrap()
        .slice([0, 0, 0, 0], [1, 16 * rows, 1, 256])
        .unwrap()
        .reshape([1, 16, rows, 256])
        .unwrap();
        let ends: Vec<i32> = (1..=rows).map(|r| start + r).collect();
        let ends = Array::try_from((ends.as_slice(), [1, rows])).unwrap();
        let expected = super::super::qsa_kernel::prefill_on(
            &q,
            &k,
            &v,
            &selected,
            &ends,
            1. / 16.,
            4,
            ().into(),
        )
        .unwrap();
        let actual = history
            .attention(&q, Some(&selected), start, 1. / 16., None, ().into())
            .unwrap();
        assert_close(&expected, &actual);
        drop(history);
        drop(pool);
        std::fs::remove_dir(root).unwrap();
    }
    /// Pages of packed rows attend exactly as pages of the BF16 values those
    /// rows read back as, on every route, and keep the rows themselves.
    #[test]
    #[ignore = "requires actual Apple GPU; packed pages against BF16 pages"]
    fn packed_pages_attend_as_the_values_they_read_back_as() {
        let root = std::env::temp_dir().join(format!("qsa-packed-{}", uuid::Uuid::new_v4()));
        let pages = 992;
        let pool = |packed: bool| {
            ActivePagesPool::new(crate::core::active_pages::ActivePagesConfig {
                root: root.join(if packed { "packed" } else { "plain" }),
                cache_bytes: 1 << 20,
                pack_bytes: (pages * 4 * 4 * row_bytes(256, packed)).max(4 << 20),
                disk_bytes: 64 << 20,
                min_free_bytes: 0,
            })
            .unwrap()
        };
        std::fs::create_dir_all(&root).unwrap();
        let seq = 6147i32;
        let noise = |rows: i32, heads: i32, step: f32| {
            let data =
                mlx::ops::constructors::arange(0., (heads * rows * 256) as f64, 1., Dtype::Float32)
                    .unwrap();
            let step = Array::try_from((&[step][..], [1])).unwrap();
            mlx::ops::unary::sin(&mlx::ops::binary::multiply(&data, &step).unwrap())
                .unwrap()
                .reshape([1, heads, rows, 256])
                .unwrap()
                .astype(Dtype::Bfloat16)
                .unwrap()
        };
        let bytes = |a: &Array| a.to_vec::<u8>().unwrap();
        let values = |a: &Array| a.to_vec::<half::bf16>().unwrap();
        let rows =
            [1.1f32, 0.37].map(|step| kv_pack::pack_on(&noise(seq, 2, step), ().into()).unwrap());
        let read = [0, 1].map(|i| kv_pack::unpack_on(&rows[i], ().into()).unwrap());
        let mut packed = PagedQsa::new(pool(true), 2, 256, 4, true).unwrap();
        let mut plain = PagedQsa::new(pool(false), 2, 256, 4, false).unwrap();
        assert!(packed.append(&read[0], &read[1], ().into()).is_err());
        // Two appends, the first ending inside a page.
        for (lo, hi) in [(0, 4099), (4099, seq)] {
            let cut = |a: &Array, width: i32| a.slice([0, 0, lo, 0], [1, 2, hi, width]).unwrap();
            packed
                .append(&cut(&rows[0], 264), &cut(&rows[1], 264), ().into())
                .unwrap();
            plain
                .append(&cut(&read[0], 256), &cut(&read[1], 256), ().into())
                .unwrap();
        }
        // One query, a few that fit one gather, and many that need spans;
        // then one query over a history rolled back below the sparse kernel.
        for (count, picks, end) in [(1, 96, seq), (4, 96, seq), (16, 128, seq), (1, 96, 3901)] {
            packed.trim(end as usize).unwrap();
            plain.trim(end as usize).unwrap();
            let start = end - count;
            let selection: Vec<i32> = (0..count)
                .flat_map(|row| {
                    let stride = (start + row + 1) / 4 / picks;
                    (0..picks).map(move |i| i * stride + (row * 5 + i) % stride)
                })
                .collect();
            let selected = Array::try_from((selection.as_slice(), [1, count, picks])).unwrap();
            let q = noise(count, 16, 1.7);
            let attend = |history: &PagedQsa| {
                values(
                    &history
                        .attention(&q, Some(&selected), start, 1. / 16., None, ().into())
                        .unwrap(),
                )
            };
            assert_eq!(attend(&packed), attend(&plain), "{count} rows to {end}");
        }
        let (k, v) = packed.materialize(().into()).unwrap();
        for (stored, row) in [k, v].iter().zip(&rows) {
            assert_eq!(
                bytes(stored),
                bytes(&row.slice([0, 0, 0, 0], [1, 2, 3901, 264]).unwrap())
            );
        }
        drop((packed, plain));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "requires actual Apple GPU; bounded multi-batch writes and Q1 prefill tiles"]
    fn large_append_q1_tiles_and_partial_write_failure_are_transactional() {
        let root = std::env::temp_dir().join(format!("qsa-batched-{}", uuid::Uuid::new_v4()));
        let cfg = crate::core::active_pages::ActivePagesConfig {
            root: root.clone(),
            cache_bytes: 8192,
            pack_bytes: 8 << 20,
            disk_bytes: 32 << 20,
            min_free_bytes: 0,
        };
        let pool = ActivePagesPool::new(cfg.clone()).unwrap();
        let seq = 6147;
        let data =
            mlx::ops::constructors::arange(0., (2 * seq * 256) as f64, 1., Dtype::Float32).unwrap();
        let k = mlx::ops::unary::sin(&data)
            .unwrap()
            .reshape([1, 2, seq, 256])
            .unwrap()
            .astype(Dtype::Bfloat16)
            .unwrap();
        let v = mlx::ops::unary::cos(&data)
            .unwrap()
            .reshape([1, 2, seq, 256])
            .unwrap()
            .astype(Dtype::Bfloat16)
            .unwrap();
        let mut history = PagedQsa::new(pool.clone(), 2, 256, 4, false).unwrap();
        history.append(&k, &v, ().into()).unwrap();
        assert_eq!(history.tokens, seq as usize);
        let picks: Vec<i32> = (0..1024).collect();
        let selected = Array::try_from((picks.as_slice(), [1, 2, 512])).unwrap();
        let tiles = plan(&picks, 512, 2, 6145, 4, 1024).unwrap();
        assert_eq!(tiles.len(), 2);
        assert!(tiles.iter().all(|t| t.end - t.start == 1));
        let q = Array::try_from((vec![1f32; 24 * 2 * 256].as_slice(), [1, 24, 2, 256]))
            .unwrap()
            .astype(Dtype::Bfloat16)
            .unwrap();
        let ends = Array::try_from((&[6146i32, 6147][..], [1, 2])).unwrap();
        let expected = super::super::qsa_kernel::prefill_on(
            &q,
            &k,
            &v,
            &selected,
            &ends,
            1. / 16.,
            4,
            ().into(),
        )
        .unwrap();
        // Two row tiles would each read most of the history: the rows are
        // folded over history spans instead, matching one pass over it.
        let actual = history
            .attention(&q, Some(&selected), 6145, 1. / 16., None, ().into())
            .unwrap();
        assert_close(&expected, &actual);
        history.trim(4093).unwrap();
        let (a, b) = history.materialize(().into()).unwrap();
        let cut = |x: &Array, end| x.slice([0, 0, 0, 0], [1, 2, end, 256]).unwrap();
        assert_eq!(
            a.to_vec::<half::bf16>().unwrap(),
            cut(&k, 4093).to_vec::<half::bf16>().unwrap()
        );
        assert_eq!(
            b.to_vec::<half::bf16>().unwrap(),
            cut(&v, 4093).to_vec::<half::bf16>().unwrap()
        );
        drop(history);
        assert_eq!(pool.stats.snapshot().disk_bytes, 0);
        drop(pool);
        let pool = ActivePagesPool::new(crate::core::active_pages::ActivePagesConfig {
            disk_bytes: 1024 * (8192 + 40),
            ..cfg
        })
        .unwrap();
        let mut history = PagedQsa::new(pool.clone(), 2, 256, 4, false).unwrap();
        assert!(history.append(&k, &v, ().into()).is_err());
        assert_eq!(history.tokens, 0);
        assert!(history.pages.is_empty() && history.tail.is_empty());
        assert_eq!(pool.stats.snapshot().live_pages, 0);
        history.append(&cut(&k, 4), &cut(&v, 4), ().into()).unwrap();
        let (a, b) = history.materialize(().into()).unwrap();
        assert_eq!(
            a.to_vec::<half::bf16>().unwrap(),
            cut(&k, 4).to_vec::<half::bf16>().unwrap()
        );
        assert_eq!(
            b.to_vec::<half::bf16>().unwrap(),
            cut(&v, 4).to_vec::<half::bf16>().unwrap()
        );
        drop(history);
        assert_eq!(pool.stats.snapshot().live_files, 0);
        assert_eq!(pool.stats.snapshot().disk_bytes, 0);
        drop(pool);
        std::fs::remove_dir(root).unwrap();
    }
    #[test]
    fn packed_causal_positions_preserve_sparse_selection_and_partial_tails() {
        let t = plan(&[0, 3, 0, 4], 2, 2, 18, 4, 8).unwrap();
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].pages, [0, 3, 4]);
        assert_eq!(t[0].selected, [0, 1, 0, 2]);
        assert_eq!(t[0].ends, [11, 12]);
    }
    /// The span route's check agrees with the planner splitting into tiles.
    #[test]
    fn overflow_check_matches_planned_tiles() {
        let mut seed = 0x2545_f491u32;
        for case in 0..200 {
            let (seq, picks, ratio) = (1 + case % 23, 1 + case % 7, 1 + case % 4);
            let start = case * 3 % 41;
            let max_pages = 1 + case % 13;
            let mut selected = Vec::with_capacity(seq * picks);
            for row in 0..seq {
                let complete = (start + row + 1) / ratio;
                for _ in 0..picks {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let pick = (seed >> 8) as usize % (complete + 2);
                    selected.push(if pick >= complete { -1 } else { pick as i32 });
                }
            }
            // A selection the planner rejects is rejected after the check too.
            if let Ok(tiles) = plan(&selected, picks, seq, start, ratio, max_pages) {
                assert_eq!(
                    overflows(&selected, picks, seq, start, ratio, max_pages),
                    tiles.len() > 1,
                    "case {case}"
                );
            }
        }
    }
    #[test]
    fn tiles_bound_union_and_keep_causal_sentinels() {
        let t = plan(&[-1, 0, 1, 2], 2, 2, 11, 4, 3).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].selected, [-1, 0]);
        assert_eq!(t[1].pages, [1, 2, 3]);
    }
}
