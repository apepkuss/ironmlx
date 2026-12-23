//! Immutable prefix snapshots and bounded safetensors writes. A snapshot holds
//! evaluated MLX arrays (see [`HeldArray`]), sharing their buffers with the
//! cache entry it was taken from instead of copying them; the disk worker only
//! reads their bytes and never builds or evaluates a graph.
use anyhow::{ensure, Context, Result};
use ironmlx_lm::core::cache::prefix_payload::{
    PagedPrefixEntry, PagedPrefixKeySpec, PrefixTensorSpec,
};
use mlx::{Array, Dtype};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Write, path::Path, sync::Arc};

/// An evaluated, row-contiguous MLX array whose status is already
/// `available`, made so on the thread that owned it.
///
/// Reading such an array's shape, dtype and bytes, cloning it and dropping it
/// change no MLX state but reference counts, which are atomic; MLX's
/// allocator frees a buffer under its own lock. Its buffer is never written
/// again: MLX reuses an input buffer for an output only when nothing else
/// holds it, and this array holds it. So any thread may read it, which is
/// what `Sync` asserts here; [`Array`] itself is not `Sync` because its
/// first availability check after evaluation writes the shared state, which
/// [`HeldArray::new`] has already done.
pub(crate) struct HeldArray(Array);

// SAFETY: see the type's documentation; only reads and clones are exposed.
unsafe impl Sync for HeldArray {}

impl HeldArray {
    /// Evaluate a row-contiguous form of `array` on the calling thread, which
    /// must own it. An array already row-contiguous keeps its buffer.
    pub fn new(array: &Array) -> Result<Self> {
        let compact = array.contiguous(false)?;
        compact.eval()?;
        ensure!(
            compact.is_available(),
            "held prefix array not available after evaluation"
        );
        Ok(Self(compact))
    }
    fn nbytes(&self) -> Result<usize> {
        self.0
            .size()
            .checked_mul(self.0.dtype().byte_size())
            .context("prefix tensor bytes overflow")
    }
}

pub(crate) struct FrozenTensor {
    name: String,
    spec: PrefixTensorSpec,
    array: HeldArray,
    /// `(axis, rows)` of a tensor that only gains rows as its prefix grows.
    growing: Option<(usize, i32)>,
}
/// Rows `start..stop` of a growing tensor, as one file holds them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RowRange {
    pub name: String,
    pub start: i32,
    pub stop: i32,
}
/// A growing tensor of an entry whose rows are in shared files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct GrowingTensor {
    pub name: String,
    pub axis: usize,
    /// The whole tensor's shape; what lies past the stored rows is zero.
    pub shape: Vec<i32>,
    pub rows: i32,
    /// The safetensors name of its type.
    pub dtype: String,
}
impl GrowingTensor {
    pub fn dtype(&self) -> Result<Dtype> {
        [
            Dtype::Uint8,
            Dtype::Int32,
            Dtype::Bfloat16,
            Dtype::Float16,
            Dtype::Float32,
        ]
        .into_iter()
        .find(|&dtype| dtype_name(dtype).is_ok_and(|name| name == self.dtype))
        .with_context(|| format!("unknown prefix tensor type {}", self.dtype))
    }
}
/// A complete prefix entry, frozen for a background write: its tensors are
/// [`HeldArray`]s sharing the entry's buffers.
pub(crate) struct FrozenPrefix {
    pub spec: PagedPrefixKeySpec,
    tensors: Vec<FrozenTensor>,
}
/// Called between bounded writes, before sync and before publication. A final
/// OS fsync itself is not preemptible.
pub(crate) struct WriteControl<'a> {
    pub chunk_bytes: usize,
    pub checkpoint: &'a dyn Fn(usize) -> Result<()>,
}
impl WriteControl<'_> {
    pub fn sync() -> Self {
        Self {
            chunk_bytes: 8 << 20,
            checkpoint: &|_| Ok(()),
        }
    }
    pub fn check(&self, bytes: usize) -> Result<()> {
        (self.checkpoint)(bytes)
    }
}
impl FrozenPrefix {
    /// Freeze `entry` on the thread that owns its arrays. Tensors that are
    /// already row-contiguous are shared, not copied.
    pub fn capture(
        spec: PagedPrefixKeySpec,
        entry: &PagedPrefixEntry,
        control: &WriteControl<'_>,
    ) -> Result<Arc<Self>> {
        control.check(0)?;
        let arrays = super::prefix_store::entry_tensors(entry);
        let growing = super::prefix_store::growing_tensors(&spec, entry)?;
        let mut tensors = Vec::with_capacity(arrays.len());
        for (name, array) in sorted(arrays) {
            control.check(0)?;
            let array = HeldArray::new(&array)?;
            tensors.push(FrozenTensor {
                growing: growing.get(&name).copied(),
                name,
                spec: PrefixTensorSpec::from_array(&array.0),
                array,
            });
        }
        let frozen = Self { spec, tensors };
        ensure!(
            frozen.payload_bytes()
                == frozen
                    .spec
                    .payload_bytes()
                    .saturating_add(entry.unkeyed_payload_bytes()),
            "frozen prefix payload mismatch"
        );
        Ok(Arc::new(frozen))
    }
    /// Bytes held, including those the key spec does not size.
    pub fn payload_bytes(&self) -> usize {
        self.tensors
            .iter()
            .map(|t| t.array.nbytes().unwrap_or(0))
            .sum()
    }
    /// The entry again, sharing the held buffers.
    pub fn thaw(&self) -> Result<PagedPrefixEntry> {
        let mut arrays = HashMap::new();
        for t in &self.tensors {
            arrays.insert(t.name.clone(), t.array.0.clone());
        }
        super::prefix_store::entry_from_tensors(&self.spec, &mut arrays)
    }
    /// The tensors whose rows [`Self::write_rows`] writes.
    pub fn growing(&self) -> Vec<GrowingTensor> {
        self.tensors
            .iter()
            .filter_map(|t| {
                let (axis, rows) = t.growing?;
                Some(GrowingTensor {
                    name: t.name.clone(),
                    axis,
                    shape: t.spec.shape.clone(),
                    rows,
                    dtype: dtype_name(t.spec.dtype).ok()?.to_owned(),
                })
            })
            .collect()
    }
    /// Write `ranges` of the growing tensors and return the file's digest.
    /// The file depends on nothing but the rows, so equal rows give equal
    /// digests whichever prefix they are taken from.
    pub fn write_rows(
        &self,
        path: &Path,
        ranges: &[RowRange],
        control: &WriteControl<'_>,
    ) -> Result<String> {
        self.stream_rows(Some(path), ranges, control)
    }
    /// The digest [`Self::write_rows`] would return, writing nothing.
    pub fn digest_rows(&self, ranges: &[RowRange], control: &WriteControl<'_>) -> Result<String> {
        self.stream_rows(None, ranges, control)
    }
    fn stream_rows(
        &self,
        path: Option<&Path>,
        ranges: &[RowRange],
        control: &WriteControl<'_>,
    ) -> Result<String> {
        let mut specs = Vec::with_capacity(ranges.len());
        for range in ranges {
            let tensor = self
                .tensors
                .iter()
                .find(|t| t.name == range.name)
                .context("prefix rows of an unknown tensor")?;
            let (axis, rows) = tensor.growing.context("prefix rows of a fixed tensor")?;
            ensure!(
                0 <= range.start && range.start < range.stop && range.stop <= rows,
                "prefix rows {}..{} of {} exceed {rows}",
                range.start,
                range.stop,
                range.name
            );
            let mut spec = tensor.spec.clone();
            spec.shape[axis] = range.stop - range.start;
            specs.push((tensor, axis, spec));
        }
        let views: Vec<_> = ranges
            .iter()
            .zip(&specs)
            .map(|(range, (tensor, axis, spec))| {
                (
                    range.name.as_str(),
                    spec,
                    Source::Rows {
                        held: &tensor.array,
                        shape: &tensor.spec.shape,
                        axis: *axis,
                        start: range.start,
                        stop: range.stop,
                    },
                )
            })
            .collect();
        write_tensors(path, None, &views, control)
    }
    /// Write every tensor but the growing ones.
    pub fn write(&self, path: &Path, control: &WriteControl<'_>) -> Result<String> {
        let views: Vec<_> = self
            .tensors
            .iter()
            .filter(|t| t.growing.is_none())
            .map(|t| (t.name.as_str(), &t.spec, Source::Held(&t.array)))
            .collect();
        write_tensors(Some(path), Some(&self.spec), &views, control)
    }
}
fn sorted(arrays: HashMap<String, Array>) -> Vec<(String, Array)> {
    let mut tensors: Vec<_> = arrays.into_iter().collect();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    tensors
}
enum Source<'a> {
    Array(&'a Array),
    Held(&'a HeldArray),
    /// Rows `start..stop` along `axis` of an array of `shape`.
    Rows {
        held: &'a HeldArray,
        shape: &'a [i32],
        axis: usize,
        start: i32,
        stop: i32,
    },
}
pub(crate) fn write_entry(
    path: &Path,
    spec: &PagedPrefixKeySpec,
    entry: &PagedPrefixEntry,
    control: &WriteControl<'_>,
) -> Result<String> {
    let tensors = sorted(super::prefix_store::entry_tensors(entry));
    let specs: Vec<_> = tensors
        .iter()
        .map(|(_, a)| PrefixTensorSpec::from_array(a))
        .collect();
    let views: Vec<_> = tensors
        .iter()
        .zip(&specs)
        .map(|((n, a), s)| (n.as_str(), s, Source::Array(a)))
        .collect();
    write_tensors(Some(path), Some(spec), &views, control)
}
fn dtype_name(dtype: Dtype) -> Result<&'static str> {
    Ok(match dtype {
        Dtype::Bool => "BOOL",
        Dtype::Uint8 => "U8",
        Dtype::Uint16 => "U16",
        Dtype::Uint32 => "U32",
        Dtype::Uint64 => "U64",
        Dtype::Int8 => "I8",
        Dtype::Int16 => "I16",
        Dtype::Int32 => "I32",
        Dtype::Int64 => "I64",
        Dtype::Float16 => "F16",
        Dtype::Bfloat16 => "BF16",
        Dtype::Float32 => "F32",
        Dtype::Float64 => "F64",
        _ => anyhow::bail!("unsupported streamed prefix dtype {dtype}"),
    })
}
/// Stream `tensors` as safetensors to `path`, or nowhere, and return the
/// digest of the bytes. `spec` names the entry in the file's metadata.
fn write_tensors(
    path: Option<&Path>,
    spec: Option<&PagedPrefixKeySpec>,
    tensors: &[(&str, &PrefixTensorSpec, Source<'_>)],
    control: &WriteControl<'_>,
) -> Result<String> {
    ensure!(
        cfg!(target_endian = "little"),
        "safetensors streaming requires little-endian host"
    );
    ensure!(control.chunk_bytes > 0, "empty prefix write buffer");
    let mut header = serde_json::Map::new();
    if let Some(spec) = spec {
        header.insert("__metadata__".into(), serde_json::json!({"ironmlx.prefix_cache.key":super::prefix_store::PagedPrefixStore::key_for(spec),"ironmlx.prefix_cache.schema_version":super::prefix_store::SCHEMA_VERSION.to_string()}));
    }
    let mut offset = 0usize;
    for (name, tensor, _) in tensors {
        let size = tensor
            .shape
            .iter()
            .try_fold(tensor.dtype.byte_size(), |n, &dim| {
                n.checked_mul(usize::try_from(dim).ok()?)
            })
            .context("prefix tensor size overflow")?;
        let end = offset.checked_add(size).context("prefix offset overflow")?;
        header.insert((*name).into(), serde_json::json!({"dtype":dtype_name(tensor.dtype)?,"shape":tensor.shape,"data_offsets":[offset,end]}));
        offset = end;
    }
    let mut header = serde_json::to_vec(&header)?;
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    control.check(0)?;
    let mut file = path.map(File::create).transpose()?;
    #[cfg(target_os = "macos")]
    if let Some(file) = &file {
        use std::os::fd::AsRawFd;
        ensure!(
            unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } != -1,
            "prefix writer F_NOCACHE: {}",
            std::io::Error::last_os_error()
        );
    }
    let mut hash = Sha256::new();
    let mut write = |bytes: &[u8]| -> Result<()> {
        control.check(bytes.len())?;
        if let Some(file) = &mut file {
            file.write_all(bytes)?;
        }
        hash.update(bytes);
        Ok(())
    };
    write(&(header.len() as u64).to_le_bytes())?;
    write(&header)?;
    // One reusable IO buffer, never a full-record CPU serialization buffer.
    let mut scratch = vec![0u8; control.chunk_bytes.min(offset.max(1))];
    let mut copy_out = |array: &Array, from: usize, len: usize| -> Result<()> {
        for start in (0..len).step_by(scratch.len()) {
            let n = (len - start).min(scratch.len());
            array.read_bytes_into(from + start, &mut scratch[..n])?;
            write(&scratch[..n])?;
        }
        Ok(())
    };
    for (_, _, source) in tensors {
        match source {
            Source::Held(held) => copy_out(&held.0, 0, held.nbytes()?)?,
            Source::Rows {
                held,
                shape,
                axis,
                start,
                stop,
            } => {
                // `HeldArray` is row-contiguous: each index of the axes
                // before `axis` holds one run of rows.
                let dims = shape
                    .iter()
                    .map(|&d| usize::try_from(d))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let row = dims[axis + 1..].iter().product::<usize>() * held.0.dtype().byte_size();
                let (start, stop) = (usize::try_from(*start)?, usize::try_from(*stop)?);
                for outer in 0..dims[..*axis].iter().product() {
                    copy_out(
                        &held.0,
                        (outer * dims[*axis] + start) * row,
                        (stop - start) * row,
                    )?;
                }
            }
            Source::Array(array) => {
                control.check(0)?;
                let compact = array.contiguous(false)?;
                compact.eval()?;
                let len = compact
                    .size()
                    .checked_mul(compact.dtype().byte_size())
                    .context("prefix tensor bytes overflow")?;
                copy_out(&compact, 0, len)?;
            }
        }
    }
    control.check(0)?;
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::super::prefix_store::{flash_durable_tests::fixture, PagedPrefixLoadStatus};
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn frozen_snapshot_is_independent_streamed_and_loadable_by_existing_codec() {
        let root = std::env::temp_dir().join(format!("prefix-frozen-{}", uuid::Uuid::new_v4()));
        let (store, spec, mut entry) = fixture(&root);
        // Whole-prompt reuse adds the final logits outside the cache key.
        entry.last_logits = Some(
            (&[1.0_f32, 2.0, 3.0][..], &[1_i32, 1, 3][..])
                .try_into()
                .unwrap(),
        );
        let control = WriteControl {
            chunk_bytes: 13,
            checkpoint: &|_| Ok(()),
        };
        let frozen = FrozenPrefix::capture(spec.clone(), &entry, &control).unwrap();
        assert_eq!(
            frozen.payload_bytes(),
            entry.observability_stats(spec.cached_len).payload_bytes
        );
        drop(entry);
        let thawed = frozen.thaw().unwrap();
        assert_eq!(thawed.main_layer_specs(), spec.main_layers);
        assert_eq!(
            thawed
                .last_logits
                .as_ref()
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [1.0, 2.0, 3.0]
        );
        store.save_frozen(&frozen, &control).unwrap();
        assert_eq!(
            store.load_observed(&spec).unwrap().status,
            PagedPrefixLoadStatus::Hit
        );
        let (raw, _) = mlx::io::load_safetensors(
            store
                .wp8_entry_dir(&spec)
                .join("private.safetensors")
                .to_str()
                .unwrap(),
        )
        .unwrap();
        let expected = super::super::prefix_store::entry_tensors(&thawed);
        for (name, a) in raw {
            let b = &expected[&name];
            assert_eq!(a.dtype(), b.dtype());
            assert_eq!(a.shape(), b.shape());
            let len = a.size() * a.dtype().byte_size();
            let mut left = vec![0; len];
            let mut right = vec![0; len];
            a.eval().unwrap();
            b.eval().unwrap();
            a.read_bytes_into(0, &mut left).unwrap();
            b.read_bytes_into(0, &mut right).unwrap();
            assert_eq!(left, right);
        }
        std::fs::remove_dir_all(root).unwrap();
    }
    /// A frozen prefix is read by the disk worker while the thread that froze
    /// it keeps using (and finally drops) the same arrays: every read sees the
    /// bytes frozen, and the last reference may go on the worker.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn held_arrays_read_the_same_bytes_on_other_threads_while_the_owner_computes() {
        let root = std::env::temp_dir().join("unused-prefix-held");
        let (_, spec, entry) = fixture(&root);
        let frozen = FrozenPrefix::capture(spec, &entry, &WriteControl::sync()).unwrap();
        let read_all = |frozen: &FrozenPrefix| -> Vec<Vec<u8>> {
            frozen
                .tensors
                .iter()
                .map(|t| {
                    let mut bytes = vec![0; t.array.nbytes().unwrap()];
                    t.array.0.read_bytes_into(0, &mut bytes).unwrap();
                    bytes
                })
                .collect()
        };
        let expected = Arc::new(read_all(&frozen));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let frozen = Arc::clone(&frozen);
                let expected = Arc::clone(&expected);
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        let mut seen = Vec::new();
                        for t in &frozen.tensors {
                            let mut bytes = vec![0; t.array.nbytes().unwrap()];
                            t.array.0.read_bytes_into(0, &mut bytes).unwrap();
                            seen.push(bytes);
                        }
                        assert_eq!(&seen, &*expected);
                    }
                })
            })
            .collect();
        // The owner keeps building graphs on the frozen arrays' sources.
        for _ in 0..50 {
            for array in super::super::prefix_store::entry_tensors(&entry).values() {
                let sum = mlx::ops::add(array, array).unwrap();
                sum.eval().unwrap();
            }
        }
        drop(entry);
        drop(frozen);
        for reader in readers {
            reader.join().unwrap();
        }
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn cancellation_cleans_staging_and_never_publishes_a_partial_prefix() {
        let root = std::env::temp_dir().join(format!("prefix-cancel-{}", uuid::Uuid::new_v4()));
        let (store, spec, entry) = fixture(&root);
        let frozen = FrozenPrefix::capture(spec.clone(), &entry, &WriteControl::sync()).unwrap();
        let writes = AtomicUsize::new(0);
        let check = |_: usize| -> Result<()> {
            anyhow::ensure!(writes.fetch_add(1, Ordering::Relaxed) < 6, "test_cancel");
            Ok(())
        };
        assert!(store
            .save_frozen(
                &frozen,
                &WriteControl {
                    chunk_bytes: 13,
                    checkpoint: &check
                }
            )
            .is_err());
        assert!(!store.contains_persisted(&spec).unwrap());
        let entries_dir = store.wp8_entry_dir(&spec).parent().unwrap().to_owned();
        for dir in [&root, &entries_dir] {
            assert!(!std::fs::read_dir(dir).unwrap().any(|e| e
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".tmp-")));
        }
        store.save_frozen(&frozen, &WriteControl::sync()).unwrap();
        assert!(store.contains_persisted(&spec).unwrap());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn capture_cancellation_stops_before_copying_the_next_tensor() {
        let root = std::env::temp_dir().join("unused-prefix-capture");
        let (_, spec, entry) = fixture(&root);
        assert!(FrozenPrefix::capture(
            spec,
            &entry,
            &WriteControl {
                chunk_bytes: 8,
                checkpoint: &|_| anyhow::bail!("cancel")
            }
        )
        .is_err());
    }
}
