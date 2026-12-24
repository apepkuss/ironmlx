//! Resident experts lent to an image encode.
//!
//! On a 32 GB Mac the experts fit in memory beside the text path but not
//! beside the encode of a large image, which reads none of them. The last
//! layers' experts are dropped while such an image is encoded and read back
//! from the checkpoint, byte for byte, before the next forward.
//!
//! Reading them back needs no admission of its own: it returns memory to
//! what the model held before the encode, whose own buffers are gone by
//! then. A failed read is tried again a few times. If it still fails the
//! layers stay lent, that request fails, and the next forward tries again.
//! Files that changed are not read again: the engine pool reloads the model.
use super::text_model::Qwen4TextModel;
use crate::core::{
    paged_experts::PagedExperts,
    tensor_file::{ModelTensorFiles, SourceChanged},
    weights::QuantMeta,
};
use anyhow::{Context, Result};
use mlx::Array;
use std::{
    ops::Range,
    sync::{Arc, Mutex},
    time::Duration,
};

/// Layers a load may lend. Their 7.2 GB cover the 6.4 GB the largest image
/// the processor passes on (4096x4096) reserves.
pub(super) const LENDABLE_LAYERS: usize = 16;
/// Layers lent and read back together. Each unit has a residency set of its
/// own, and a Metal queue takes 32 of them in all.
const UNIT_LAYERS: usize = 2;

/// gate, up and down, each as weight, scales and biases.
pub(super) type LayerExperts = [Array; 9];
const TENSORS: [&str; 9] = [
    "gate_proj.weight",
    "gate_proj.scales",
    "gate_proj.biases",
    "up_proj.weight",
    "up_proj.scales",
    "up_proj.biases",
    "down_proj.weight",
    "down_proj.scales",
    "down_proj.biases",
];

struct Unit {
    layers: Range<usize>,
    bytes: usize,
    lease: Option<mlx::memory::WeightResidency>,
    lent: bool,
}

pub(super) struct ExpertLoan {
    files: Arc<ModelTensorFiles>,
    /// Checkpoint prefix of the text model.
    root: &'static str,
    quant: QuantMeta,
    units: Vec<Unit>,
    /// Whether the load keeps its text weights GPU-resident.
    leased: bool,
    /// Whether the layers' single-token graphs exist. MLX drops a traced
    /// graph, and the weights it holds, only from the cache of the thread
    /// that created it, so the thread that runs them creates them.
    compiled: bool,
}

fn array_bytes(arrays: &[Array]) -> usize {
    arrays
        .iter()
        .map(|a| a.size() * a.dtype().byte_size())
        .sum()
}

fn lease(arrays: &[Array]) -> Option<mlx::memory::WeightResidency> {
    let refs: Vec<_> = arrays.iter().collect();
    // Room for page alignment, as for the other text weights.
    mlx::memory::WeightResidency::new(&refs, array_bytes(arrays) + (16 << 20))
        .and_then(|lease| lease.activate_on_current_queue().map(|_| lease))
        .map_err(|error| tracing::warn!(%error, "Qwen4 expert layers not kept GPU-resident"))
        .ok()
}

/// Splits `layers` into units of [`UNIT_LAYERS`].
fn units(layers: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = layers.end;
    layers
        .step_by(UNIT_LAYERS)
        .map(move |start| start..(start + UNIT_LAYERS).min(end))
}

/// The units, last first, to lend for `bytes`: `(lent, bytes)` of each unit.
fn units_to_lend(units: &[(bool, usize)], bytes: usize) -> Vec<usize> {
    let mut freed = 0;
    let mut chosen = Vec::new();
    for (index, &(lent, unit)) in units.iter().enumerate().rev() {
        if freed >= bytes {
            break;
        }
        if !lent {
            freed += unit;
            chosen.push(index);
        }
    }
    chosen
}

/// Pauses before a failed read is tried again. The request waits for them.
const RETRY_AFTER: [Duration; 3] = [
    Duration::from_millis(50),
    Duration::from_millis(200),
    Duration::from_millis(500),
];

/// Runs `read` until it succeeds, once more after each pause of `retry_after`.
fn with_retries<T>(retry_after: &[Duration], mut read: impl FnMut() -> Result<T>) -> Result<T> {
    for pause in retry_after {
        match read() {
            Err(error) if !error.is::<SourceChanged>() => {
                tracing::warn!(error = %format!("{error:#}"), "Qwen4 expert read failed; trying again");
                std::thread::sleep(*pause);
            }
            done => return done,
        }
    }
    read()
}

/// The nine tensors of `prefix`, read by one thread each.
fn read_layer(files: &ModelTensorFiles, prefix: &str) -> Result<LayerExperts> {
    let raw = std::thread::scope(|scope| {
        let jobs = TENSORS.map(|name| {
            let name = format!("{prefix}.{name}");
            scope.spawn(move || {
                let rows = files
                    .info(&name)
                    .and_then(|info| info.shape.first().copied())
                    .with_context(|| format!("missing {name}"))?;
                files.read_raw_rows(&name, 0, rows, usize::MAX)
            })
        });
        // Every reader is joined before the first error is reported.
        let read = jobs.map(|job| {
            job.join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("expert reader panicked")))
        });
        read.into_iter().collect::<Result<Vec<_>>>()
    })?;
    let arrays = raw
        .iter()
        .map(|rows| rows.whole_array())
        .collect::<Result<Vec<_>>>()?;
    arrays
        .try_into()
        .map_err(|_| anyhow::anyhow!("expert tensor count"))
}

impl ExpertLoan {
    /// `experts` are the lendable layers' loaded tensors, the first of them
    /// layer `first`'s. `leased` gives each unit its residency lease.
    pub(super) fn new(
        files: Arc<ModelTensorFiles>,
        root: &'static str,
        first: usize,
        experts: &[LayerExperts],
        quant: QuantMeta,
        leased: bool,
    ) -> Self {
        let units = units(first..first + experts.len())
            .map(|layers| {
                let arrays = experts[layers.start - first..layers.end - first].concat();
                Unit {
                    layers,
                    bytes: array_bytes(&arrays),
                    lease: leased.then(|| lease(&arrays)).flatten(),
                    lent: false,
                }
            })
            .collect();
        Self {
            files,
            root,
            quant,
            units,
            leased,
            compiled: false,
        }
    }

    pub(super) fn leases(&self) -> impl Iterator<Item = &mlx::memory::WeightResidency> {
        self.units.iter().filter_map(|unit| unit.lease.as_ref())
    }

    /// Bytes the leases hold.
    pub(super) fn leased_bytes(&self) -> usize {
        self.leases().map(|lease| lease.bytes()).sum()
    }

    fn read_back(&mut self, model: &Qwen4TextModel) -> Result<usize> {
        let mut layers = 0;
        for unit in self.units.iter_mut().filter(|unit| unit.lent) {
            let read = unit
                .layers
                .clone()
                .map(|index| {
                    let prefix = format!("{}model.layers.{index}.mlp.switch_mlp", self.root);
                    with_retries(&RETRY_AFTER, || read_layer(&self.files, &prefix))
                        .with_context(|| format!("reading back the experts of layer {index}"))
                })
                .collect::<Result<Vec<_>>>()?;
            if self.leased {
                unit.lease = lease(&read.concat());
            }
            for (index, arrays) in unit.layers.clone().zip(read) {
                model.install_layer_experts(index, arrays, self.quant)?;
            }
            layers += unit.layers.len();
            unit.lent = false;
        }
        Ok(layers)
    }
}

impl Qwen4TextModel {
    /// Paged experts make room by leaving their cache, which later reads fill
    /// again.
    fn evict_paged_experts(&self, experts: &Mutex<PagedExperts>, bytes: usize) -> Result<usize> {
        let freed = experts
            .lock()
            .map_err(|_| anyhow::anyhow!("paged expert cache poisoned"))?
            .evict_bytes(bytes);
        if freed > 0 {
            mlx::transforms::clear_cache();
            tracing::info!(
                needed_bytes = bytes,
                freed_bytes = freed,
                "Qwen4 paged experts evicted for an image encode"
            );
        }
        Ok(freed)
    }

    /// Drops whole units of experts until at least `bytes` are free, or none
    /// are left, and returns what that frees. Runs between forwards, on the
    /// thread that drives them.
    pub(super) fn lend_experts(&self, bytes: usize) -> Result<usize> {
        if let Some(experts) = &self.experts {
            return self.evict_paged_experts(experts, bytes);
        }
        let Some(loan) = &self.expert_loan else {
            return Ok(0);
        };
        let mut loan = loan
            .lock()
            .map_err(|_| anyhow::anyhow!("expert loan poisoned"))?;
        let state: Vec<_> = loan.units.iter().map(|u| (u.lent, u.bytes)).collect();
        let (mut freed, mut layers) = (0, 0);
        for index in units_to_lend(&state, bytes) {
            let unit = &mut loan.units[index];
            unit.lent = true;
            unit.lease = None;
            for layer in unit.layers.clone() {
                self.drop_layer_experts(layer)?;
            }
            freed += unit.bytes;
            layers += unit.layers.len();
        }
        if layers > 0 {
            mlx::transforms::clear_cache();
            tracing::info!(
                needed_bytes = bytes,
                freed_bytes = freed,
                layers,
                "Qwen4 experts lent to an image encode"
            );
        }
        Ok(freed)
    }

    /// Reads lent experts back. Every forward starts with it, so none runs
    /// without them whichever path the request took.
    pub(super) fn restore_experts(&self) -> Result<()> {
        let Some(loan) = &self.expert_loan else {
            return Ok(());
        };
        let mut loan = loan
            .lock()
            .map_err(|_| anyhow::anyhow!("expert loan poisoned"))?;
        if !loan.compiled {
            for unit in loan.units.iter().filter(|unit| !unit.lent) {
                for layer in unit.layers.clone() {
                    self.compile_layer_decode(layer)?;
                }
            }
            loan.compiled = true;
        }
        if loan.units.iter().any(|unit| unit.lent) {
            // The encode's buffers go before their room is taken again.
            mlx::transforms::clear_cache();
            let started = std::time::Instant::now();
            let layers = loan.read_back(self)?;
            tracing::info!(
                layers,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "Qwen4 experts read back after an image encode"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_cover_the_layers_once() {
        assert_eq!(units(24..40).count(), 8);
        assert_eq!(units(24..40).last(), Some(38..40));
        assert_eq!(units(37..40).collect::<Vec<_>>(), [37..39, 39..40]);
        assert_eq!(units(4..4).count(), 0);
    }

    #[test]
    fn lends_the_fewest_units_that_free_the_bytes() {
        let units = [(false, 10), (false, 10), (true, 10), (false, 10)];
        assert!(units_to_lend(&units, 0).is_empty());
        assert_eq!(units_to_lend(&units, 1), [3]);
        assert_eq!(units_to_lend(&units, 10), [3]);
        // One already lent frees nothing more.
        assert_eq!(units_to_lend(&units, 11), [3, 1]);
        // Short of the request it still frees what there is.
        assert_eq!(units_to_lend(&units, 99), [3, 1, 0]);
    }

    #[test]
    fn a_failed_read_is_tried_again_unless_the_files_changed() {
        let pauses = [Duration::ZERO; 3];
        let attempts = |fail: usize, error: fn() -> anyhow::Error| {
            let mut calls = 0;
            let result = with_retries(&pauses, || {
                calls += 1;
                if calls <= fail {
                    Err(error())
                } else {
                    Ok(())
                }
            });
            (calls, result.is_ok())
        };
        let io = || anyhow::Error::from(std::io::Error::other("disk")).context("layer");
        assert_eq!(attempts(0, io), (1, true));
        assert_eq!(attempts(3, io), (4, true));
        assert_eq!(attempts(9, io), (4, false));
        let changed = || anyhow::Error::from(SourceChanged).context("layer");
        assert_eq!(attempts(9, changed), (1, false));
    }

    #[test]
    fn a_touched_checkpoint_counts_as_changed() {
        let root = checkpoint(&TENSORS);
        let files = ModelTensorFiles::open(&root).unwrap();
        assert!(!files.sources_changed());
        let file = std::fs::File::options()
            .write(true)
            .open(root.join("model.safetensors"))
            .unwrap();
        file.set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
        assert!(files.sources_changed());
        assert!(read_layer(&files, "l").unwrap_err().is::<SourceChanged>());
        std::fs::remove_dir_all(root).unwrap();
    }

    fn checkpoint(tensors: &[&str]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("ironmlx-loan-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (index, name) in tensors.iter().enumerate() {
            let start = data.len();
            let (dtype, values) = if name.ends_with("weight") {
                ("U32", 6 * 4)
            } else {
                ("BF16", 6 * 2)
            };
            data.extend((0..values).map(|byte| (index * 31 + byte) as u8 & 0x3f));
            header.insert(
                format!("l.{name}"),
                serde_json::json!({"dtype":dtype,"shape":[2,1,3],"data_offsets":[start,data.len()]}),
            );
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        std::fs::write(root.join("model.safetensors"), file).unwrap();
        root
    }

    #[test]
    fn a_layer_reads_back_as_the_loader_reads_it() {
        let root = checkpoint(&TENSORS);
        let files = ModelTensorFiles::open(&root).unwrap();
        let read = read_layer(&files, "l").unwrap();
        for (name, array) in TENSORS.iter().zip(&read) {
            let name = format!("l.{name}");
            let expected = files.read_raw_rows(&name, 0, 2, usize::MAX).unwrap().data;
            assert_eq!(array.shape().as_slice(), &[2, 1, 3], "{name}");
            let bytes: Vec<u8> = if name.ends_with("weight") {
                assert_eq!(array.dtype(), mlx::Dtype::Uint32);
                let words = array.to_vec::<u32>().unwrap();
                words.iter().flat_map(|w| w.to_le_bytes()).collect()
            } else {
                assert_eq!(array.dtype(), mlx::Dtype::Bfloat16);
                // BF16 is the upper half of the F32 of the same value.
                let values = array.astype(mlx::Dtype::Float32).unwrap();
                let values = values.to_vec::<f32>().unwrap();
                let words = values.iter().map(|v| (v.to_bits() >> 16) as u16);
                words.flat_map(|w| w.to_le_bytes()).collect()
            };
            assert_eq!(bytes, expected, "{name}");
        }
        std::fs::remove_dir_all(root).unwrap();

        // A tensor that cannot be read fails the layer.
        let root = checkpoint(&TENSORS[..8]);
        let files = ModelTensorFiles::open(&root).unwrap();
        let error = read_layer(&files, "l").unwrap_err().to_string();
        assert!(error.contains("down_proj.biases"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }
}
