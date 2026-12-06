//! KV caches for an MTP head's layers — one [`KVCache`] per layer.
//!
//! Mirrors the cap-bounded design of P2 [`crate::core::cache::KVCache`]: capacity
//! is fixed at construction; per-layer `KVCache::update_and_fetch_on` enforces
//! `offset ≤ cap` independently. `num_layers` is locked at construction and
//! validated by the consumer ([`crate::nn::Mtp::forward_on`]) at forward time.

use anyhow::{anyhow, Context};
use mlx::{Dtype, StreamOrDevice};

use crate::core::cache::prefix_payload::PrefixMtpLayerPayload;
use crate::core::cache::{KVCache, KVCacheSnapshot};
use crate::models::flash_core::qsa_state::QsaState;
use crate::Result;

/// KV caches for the layers of an MTP head.
pub struct MtpCache {
    layers: Vec<KVCache>,
    qsa_rows: Option<Vec<QsaState>>,
}

/// Lightweight checkpoint for [`MtpCache`] rollback.
#[derive(Debug, Clone)]
pub struct MtpCacheSnapshot {
    layers: Vec<KVCacheSnapshot>,
    qsa_rows: Option<Vec<QsaState>>,
}

impl MtpCacheSnapshot {
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layer(&self, idx: usize) -> &KVCacheSnapshot {
        &self.layers[idx]
    }
}

impl MtpCache {
    /// Construct caches for `num_layers` layers, each a fresh [`KVCache`] with
    /// the same `cap`, `n_kv_heads`, `head_dim`, `v_head_dim`, and `dtype`.
    ///
    /// `num_layers` must be `> 0`. `cap` is the hard maximum sequence length
    /// (forwarded to each [`KVCache::new`] as its `cap` argument).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_cap(
        num_layers: usize,
        batch: i32,
        n_kv_heads: i32,
        head_dim: i32,
        v_head_dim: i32,
        dtype: Dtype,
        cap: i32,
    ) -> Result<Self> {
        if num_layers == 0 {
            return Err(anyhow!("MtpCache::new_with_cap: num_layers must be > 0"));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(KVCache::new(
                batch, n_kv_heads, head_dim, v_head_dim, dtype, cap,
            ));
        }
        Ok(Self {
            layers,
            qsa_rows: None,
        })
    }

    /// Qwen4 MTP uses independent QSA histories. The dense descriptor records
    /// capacity and dtype for batching without allocating dense buffers.
    pub(crate) fn new_qsa(batch: i32, cap: i32, dtype: Dtype) -> Result<Self> {
        anyhow::ensure!(batch > 0, "Qwen4 MTP cache requires a positive batch size");
        let mut result = Self::new_with_cap(1, batch, 2, 256, 256, dtype, cap)?;
        result.qsa_rows = Some(
            (0..batch)
                .map(|_| QsaState::new(cap))
                .collect::<Result<_>>()?,
        );
        Ok(result)
    }

    pub(crate) fn qsa_rows(&self) -> Result<&[QsaState]> {
        self.qsa_rows
            .as_deref()
            .ok_or_else(|| anyhow!("Qwen4 MTP requires QSA cache"))
    }

    /// Empty one row of a cache with QSA histories; a dense cache is left
    /// as it is.
    pub fn reset_qsa_row(&mut self, row: usize) -> Result<()> {
        if let Some(rows) = &mut self.qsa_rows {
            rows.get_mut(row).context("MTP cache row missing")?.reset();
        }
        Ok(())
    }

    pub(crate) fn qsa_rows_mut(&mut self) -> Result<&mut [QsaState]> {
        self.qsa_rows
            .as_deref_mut()
            .ok_or_else(|| anyhow!("Qwen4 MTP requires QSA cache"))
    }

    /// Rebuild a single-row MTP cache from an offloaded prefix payload.
    ///
    /// The payload carries its own logical sequence length, which may differ
    /// from the main model cache while a deferred speculative tail commit is
    /// pending. All MTP layers must still share one homogeneous cache layout
    /// and advance in lockstep.
    pub fn from_prefix_layers_for_single_row(
        layers: &[PrefixMtpLayerPayload],
        cap: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Self, i32)> {
        let first = layers
            .first()
            .ok_or_else(|| anyhow!("MtpCache::from_prefix_layers_for_single_row: empty payload"))?;
        let k_shape = first.k.shape();
        let v_shape = first.v.shape();
        let k_dims = k_shape.as_slice();
        let v_dims = v_shape.as_slice();
        if k_dims.len() != 4 || v_dims.len() != 4 {
            return Err(anyhow!(
                "MtpCache::from_prefix_layers_for_single_row: expected rank-4 K/V, got {:?}/{:?}",
                k_dims,
                v_dims
            ));
        }
        let batch = k_dims[0];
        let n_kv_heads = k_dims[1];
        let cached_len = k_dims[2];
        let head_dim = k_dims[3];
        let v_head_dim = v_dims[3];
        anyhow::ensure!(
            batch == 1
                && v_dims[0] == batch
                && v_dims[1] == n_kv_heads
                && v_dims[2] == cached_len,
            "MtpCache::from_prefix_layers_for_single_row: incompatible first-layer K/V shapes {:?}/{:?}",
            k_dims,
            v_dims
        );
        anyhow::ensure!(
            cached_len >= 0 && cached_len <= cap,
            "MtpCache::from_prefix_layers_for_single_row: cached_len {cached_len} outside [0, {cap}]"
        );
        let dtype = first.k.dtype();
        anyhow::ensure!(
            first.v.dtype() == dtype,
            "MtpCache::from_prefix_layers_for_single_row: first-layer K/V dtype mismatch {:?}/{:?}",
            dtype,
            first.v.dtype()
        );
        for (idx, layer) in layers.iter().enumerate().skip(1) {
            let layer_k_shape = layer.k.shape();
            let layer_v_shape = layer.v.shape();
            anyhow::ensure!(
                layer_k_shape.as_slice() == k_dims
                    && layer_v_shape.as_slice() == v_dims
                    && layer.k.dtype() == dtype
                    && layer.v.dtype() == dtype,
                "MtpCache::from_prefix_layers_for_single_row: layer {idx} layout differs from layer 0"
            );
        }

        let mut cache = Self::new_with_cap(
            layers.len(),
            batch,
            n_kv_heads,
            head_dim,
            v_head_dim,
            dtype,
            cap,
        )?;
        cache.restore_prefix_layers_for_row_on(layers, 0, cached_len, target)?;
        Ok((cache, cached_len))
    }

    /// Number of cached layers (fixed at construction).
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Immutable view of one layer's cache.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.num_layers()` (Vec indexing).
    pub fn layer(&self, idx: usize) -> &KVCache {
        &self.layers[idx]
    }

    /// Mutable view of one layer's cache (used by the consumer's per-layer forward path).
    ///
    /// # Panics
    ///
    /// Panics if `idx >= self.num_layers()` (Vec indexing).
    pub fn layer_mut(&mut self, idx: usize) -> &mut KVCache {
        &mut self.layers[idx]
    }

    /// Reset every contained [`KVCache`] back to `offset = 0`. Buffers are retained for reuse.
    pub fn reset(&mut self) {
        for row in self.qsa_rows.iter_mut().flatten() {
            row.reset();
        }
        for c in &mut self.layers {
            c.reset();
        }
    }

    /// Capture every MTP layer's logical KV position. No K/V buffers are copied.
    pub fn snapshot(&self) -> MtpCacheSnapshot {
        MtpCacheSnapshot {
            layers: self.layers.iter().map(KVCache::snapshot).collect(),
            qsa_rows: self.qsa_rows.clone(),
        }
    }

    /// Restore every MTP layer's logical KV position from a prior checkpoint.
    pub fn restore(&mut self, snapshot: &MtpCacheSnapshot) -> Result<()> {
        anyhow::ensure!(
            self.qsa_rows.as_ref().map(Vec::len) == snapshot.qsa_rows.as_ref().map(Vec::len),
            "MTP snapshot cache type or batch size mismatch"
        );
        if let Some(rows) = &snapshot.qsa_rows {
            self.qsa_rows = Some(rows.clone());
            return Ok(());
        }
        if snapshot.layers.len() != self.layers.len() {
            return Err(anyhow!(
                "MtpCache::restore: snapshot layers {} != cache layers {}",
                snapshot.layers.len(),
                self.layers.len()
            ));
        }
        for (layer, layer_snapshot) in self.layers.iter_mut().zip(snapshot.layers.iter()) {
            layer.restore(layer_snapshot)?;
        }
        Ok(())
    }

    /// Trim one row to `snapshot.offset + accepted_len` in every MTP layer.
    ///
    /// Speculative draft forwards already wrote the kept MTP inputs into this
    /// cache. On mismatch, callers can keep that accepted prefix by moving only
    /// logical offsets back, leaving stale rejected entries above the offset.
    pub fn trim_row_to_snapshot_prefix_len(
        &mut self,
        snapshot: &MtpCacheSnapshot,
        row: usize,
        accepted_len: usize,
    ) -> Result<()> {
        if let Some(rows) = &mut self.qsa_rows {
            let base = snapshot
                .qsa_rows
                .as_ref()
                .and_then(|rows| rows.get(row))
                .context("Qwen4 MTP snapshot row missing")?;
            let live = rows.get_mut(row).context("Qwen4 MTP cache row missing")?;
            let offset = base
                .offset
                .checked_add(i32::try_from(accepted_len)?)
                .context("Qwen4 MTP offset overflow")?;
            return live.trim_on(offset, StreamOrDevice::default());
        }
        if snapshot.layers.len() != self.layers.len() {
            return Err(anyhow!(
                "MtpCache::trim_row_to_snapshot_prefix_len: snapshot layers {} != cache layers {}",
                snapshot.layers.len(),
                self.layers.len()
            ));
        }
        let accepted_len = i32::try_from(accepted_len).map_err(|_| {
            anyhow!(
                "MtpCache::trim_row_to_snapshot_prefix_len: accepted_len {accepted_len} exceeds i32"
            )
        })?;
        for (idx, (layer, layer_snapshot)) in self
            .layers
            .iter_mut()
            .zip(snapshot.layers.iter())
            .enumerate()
        {
            let base = *layer_snapshot.offsets().get(row).ok_or_else(|| {
                anyhow!(
                    "MtpCache::trim_row_to_snapshot_prefix_len: row {row} out of snapshot offsets for layer {idx}"
                )
            })?;
            let mut offsets = layer.offsets().to_vec();
            let live = offsets.get_mut(row).ok_or_else(|| {
                anyhow!(
                    "MtpCache::trim_row_to_snapshot_prefix_len: row {row} out of live offsets for layer {idx}"
                )
            })?;
            let target = base.checked_add(accepted_len).ok_or_else(|| {
                anyhow!(
                    "MtpCache::trim_row_to_snapshot_prefix_len: base {base} + accepted_len {accepted_len} overflow"
                )
            })?;
            if target > *live {
                return Err(anyhow!(
                    "MtpCache::trim_row_to_snapshot_prefix_len: target offset {target} exceeds live offset {} for row {row} layer {idx}",
                    *live
                ));
            }
            *live = target;
            layer.restore_offsets(&offsets)?;
        }
        Ok(())
    }

    pub fn adopt_row_from(&mut self, src: &MtpCache, dst_row: usize, src_row: usize) -> Result<()> {
        if let Some(rows) = &mut self.qsa_rows {
            let source = src
                .qsa_rows
                .as_ref()
                .and_then(|rows| rows.get(src_row))
                .context("Qwen4 MTP source row missing")?;
            let mut adopted = source.clone();
            adopted.set_cap(self.layers[0].cap())?;
            *rows
                .get_mut(dst_row)
                .context("Qwen4 MTP destination row missing")? = adopted;
            return Ok(());
        }
        anyhow::ensure!(src.qsa_rows.is_none(), "MTP cache types differ");
        if self.layers.len() != src.layers.len() {
            return Err(anyhow!(
                "MtpCache::adopt_row_from: source layers {} != destination layers {}",
                src.layers.len(),
                self.layers.len()
            ));
        }
        for (idx, (dst_layer, src_layer)) in
            self.layers.iter_mut().zip(src.layers.iter()).enumerate()
        {
            dst_layer
                .adopt_row_from(src_layer, dst_row, src_row)
                .map_err(|err| anyhow!("MtpCache::adopt_row_from: layer {idx}: {err:#}"))?;
        }
        Ok(())
    }

    pub fn prefix_layers_for_row_on(
        &self,
        row: usize,
        target: impl Into<StreamOrDevice>,
    ) -> Result<(Vec<PrefixMtpLayerPayload>, i32)> {
        anyhow::ensure!(
            self.qsa_rows.is_none(),
            "Qwen4 MTP QSA history has no dense prefix representation"
        );
        let target = target.into();
        let mut payloads = Vec::with_capacity(self.layers.len());
        let mut cached_len: Option<i32> = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            let (k, v, layer_cached_len) = layer.dense_prefix_layer_for_row_on(row, target)?;
            if let Some(expected) = cached_len {
                if layer_cached_len != expected {
                    return Err(anyhow!(
                        "MtpCache::prefix_layers_for_row_on: layer {idx} cached_len {layer_cached_len} != layer0 {expected}"
                    ));
                }
            } else {
                cached_len = Some(layer_cached_len);
            }
            payloads.push(PrefixMtpLayerPayload { k, v });
        }
        Ok((payloads, cached_len.unwrap_or(0)))
    }

    pub fn restore_prefix_layers_for_row_on(
        &mut self,
        layers: &[PrefixMtpLayerPayload],
        row: usize,
        cached_len: i32,
        target: impl Into<StreamOrDevice>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.qsa_rows.is_none(),
            "Qwen4 MTP QSA history has no dense prefix representation"
        );
        let target = target.into();
        if layers.len() != self.layers.len() {
            return Err(anyhow!(
                "MtpCache::restore_prefix_layers_for_row_on: payload layers {} != cache layers {}",
                layers.len(),
                self.layers.len()
            ));
        }
        for (idx, (cache_layer, payload)) in self.layers.iter_mut().zip(layers.iter()).enumerate() {
            cache_layer
                .restore_dense_prefix_layer_for_row_on(
                    &payload.k, &payload.v, row, cached_len, target,
                )
                .map_err(|err| {
                    anyhow!("MtpCache::restore_prefix_layers_for_row_on: layer {idx}: {err:#}")
                })?;
        }
        Ok(())
    }

    /// Returns layer 0's offset (the maximum offset across rows in the
    /// lockstep-uniform case).
    ///
    /// All layers are expected to advance in lock-step when driven through
    /// [`crate::nn::Mtp::forward_on`]. This is a caller-discipline contract,
    /// not a structural invariant — if a per-layer `update_and_fetch` errors
    /// mid-loop, layer 0's offset may diverge from later layers'. In any
    /// error-recovery path, call [`reset`](Self::reset) before reuse.
    pub fn offset(&self) -> i32 {
        if let Some(rows) = &self.qsa_rows {
            return rows.iter().map(|row| row.offset).max().unwrap_or_default();
        }
        self.layers
            .first()
            .and_then(|c| c.offsets().iter().copied().max())
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cache(num_layers: usize) -> MtpCache {
        // Match P2 KVCache::new signature: (batch, n_kv_heads, head_dim, v_head_dim, dtype, cap)
        MtpCache::new_with_cap(num_layers, 1, 2, 8, 8, Dtype::Bfloat16, 16).expect("new_with_cap")
    }

    #[test]
    fn mtp_cache_new_with_cap_layers_and_zero_offset() {
        let cache = make_cache(3);
        assert_eq!(cache.num_layers(), 3);
        // All layer offsets start at 0; the wrapper exposes layer 0's offset by invariant.
        assert_eq!(cache.offset(), 0);
    }

    #[test]
    fn mtp_cache_reset_resets_all_layer_offsets() {
        let mut cache = make_cache(2);
        // Drive layer 0 forward by one update to advance its offset.
        let k0: mlx::Array = mlx::Array::zeros((1, 2, 4, 8), Dtype::Bfloat16).unwrap();
        let v0: mlx::Array = mlx::Array::zeros((1, 2, 4, 8), Dtype::Bfloat16).unwrap();
        cache.layer_mut(0).update_and_fetch(&k0, &v0, &[4]).unwrap();
        // Drive layer 1 forward similarly.
        cache.layer_mut(1).update_and_fetch(&k0, &v0, &[4]).unwrap();
        assert_eq!(cache.layer(0).offsets(), &[4]);
        assert_eq!(cache.layer(1).offsets(), &[4]);

        cache.reset();
        assert_eq!(cache.layer(0).offsets(), &[0]);
        assert_eq!(cache.layer(1).offsets(), &[0]);
        assert_eq!(cache.offset(), 0);
    }

    #[test]
    fn mtp_cache_snapshot_restore_all_layers() {
        let mut cache = make_cache(2);
        let k4: mlx::Array = mlx::Array::zeros((1, 2, 4, 8), Dtype::Bfloat16).unwrap();
        let v4: mlx::Array = mlx::Array::zeros((1, 2, 4, 8), Dtype::Bfloat16).unwrap();
        cache.layer_mut(0).update_and_fetch(&k4, &v4, &[4]).unwrap();
        cache.layer_mut(1).update_and_fetch(&k4, &v4, &[4]).unwrap();
        let snapshot = cache.snapshot();
        assert_eq!(snapshot.num_layers(), 2);
        assert_eq!(snapshot.layer(0).offsets(), &[4]);
        assert_eq!(snapshot.layer(1).offsets(), &[4]);

        cache.layer_mut(0).update_and_fetch(&k4, &v4, &[4]).unwrap();
        cache.layer_mut(1).update_and_fetch(&k4, &v4, &[4]).unwrap();
        assert_eq!(cache.layer(0).offsets(), &[8]);
        assert_eq!(cache.layer(1).offsets(), &[8]);

        cache.restore(&snapshot).expect("restore mtp snapshot");
        assert_eq!(cache.layer(0).offsets(), &[4]);
        assert_eq!(cache.layer(1).offsets(), &[4]);
    }

    #[test]
    fn mtp_cache_trim_row_to_snapshot_prefix_len_keeps_accepted_prefix() {
        let mut cache = make_cache(2);
        let k4: mlx::Array = mlx::Array::zeros((1, 2, 4, 8), Dtype::Bfloat16).unwrap();
        let v4: mlx::Array = mlx::Array::zeros((1, 2, 4, 8), Dtype::Bfloat16).unwrap();
        cache.layer_mut(0).update_and_fetch(&k4, &v4, &[4]).unwrap();
        cache.layer_mut(1).update_and_fetch(&k4, &v4, &[4]).unwrap();
        let snapshot = cache.snapshot();
        cache.layer_mut(0).update_and_fetch(&k4, &v4, &[4]).unwrap();
        cache.layer_mut(1).update_and_fetch(&k4, &v4, &[4]).unwrap();

        cache
            .trim_row_to_snapshot_prefix_len(&snapshot, 0, 2)
            .expect("trim accepted prefix");

        assert_eq!(cache.layer(0).offsets(), &[6]);
        assert_eq!(cache.layer(1).offsets(), &[6]);
    }

    #[test]
    fn mtp_cache_prefix_layers_round_trip_dense_kv() {
        let mut src = MtpCache::new_with_cap(1, 1, 1, 1, 1, Dtype::Float32, 8).expect("src");
        let k: mlx::Array = (&[1.0_f32, 2.0, 3.0][..], (1_i32, 1_i32, 3_i32, 1_i32))
            .try_into()
            .unwrap();
        let v: mlx::Array = (&[10.0_f32, 20.0, 30.0][..], (1_i32, 1_i32, 3_i32, 1_i32))
            .try_into()
            .unwrap();
        src.layer_mut(0)
            .update_and_fetch(&k, &v, &[3])
            .expect("fill src");

        let (layers, cached_len) = src.prefix_layers_for_row_on(0, ()).expect("export");

        let mut dst = MtpCache::new_with_cap(1, 1, 1, 1, 1, Dtype::Float32, 8).expect("dst");
        dst.restore_prefix_layers_for_row_on(&layers, 0, cached_len, ())
            .expect("restore");
        assert_eq!(dst.offset(), 3);

        let k_next: mlx::Array = (&[4.0_f32][..], (1_i32, 1_i32, 1_i32, 1_i32))
            .try_into()
            .unwrap();
        let v_next: mlx::Array = (&[40.0_f32][..], (1_i32, 1_i32, 1_i32, 1_i32))
            .try_into()
            .unwrap();
        let (k_full, v_full) = dst
            .layer_mut(0)
            .update_and_fetch(&k_next, &v_next, &[1])
            .expect("append after restore");
        assert_eq!(k_full.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            v_full.to_vec::<f32>().unwrap(),
            vec![10.0, 20.0, 30.0, 40.0]
        );
    }

    #[test]
    fn mtp_cache_rebuilds_single_row_from_offloaded_prefix_layers() {
        let mut src = MtpCache::new_with_cap(2, 1, 1, 1, 1, Dtype::Float32, 8).expect("src");
        for layer_idx in 0..src.num_layers() {
            let k: mlx::Array = (&[1.0_f32, 2.0, 3.0][..], &[1_i32, 1, 3, 1][..])
                .try_into()
                .expect("k");
            let v: mlx::Array = (&[4.0_f32, 5.0, 6.0][..], &[1_i32, 1, 3, 1][..])
                .try_into()
                .expect("v");
            src.layer_mut(layer_idx)
                .restore_dense_prefix_layer_for_row_on(&k, &v, 0, 3, ())
                .expect("seed source layer");
        }
        let (payloads, cached_len) = src.prefix_layers_for_row_on(0, ()).expect("export source");
        assert_eq!(cached_len, 3);

        let (restored, restored_len) =
            MtpCache::from_prefix_layers_for_single_row(&payloads, 8, ())
                .expect("restore offloaded MTP cache");
        assert_eq!(restored_len, 3);
        assert_eq!(restored.num_layers(), 2);
        assert_eq!(restored.layer(0).offsets(), &[3]);
        assert_eq!(restored.layer(1).offsets(), &[3]);
    }

    #[test]
    fn mtp_cache_rejects_offloaded_layers_with_different_lengths() {
        let first = PrefixMtpLayerPayload {
            k: (&[1.0_f32, 2.0][..], &[1_i32, 1, 2, 1][..])
                .try_into()
                .expect("first k"),
            v: (&[3.0_f32, 4.0][..], &[1_i32, 1, 2, 1][..])
                .try_into()
                .expect("first v"),
        };
        let second = PrefixMtpLayerPayload {
            k: (&[5.0_f32][..], &[1_i32, 1, 1, 1][..])
                .try_into()
                .expect("second k"),
            v: (&[6.0_f32][..], &[1_i32, 1, 1, 1][..])
                .try_into()
                .expect("second v"),
        };

        let error = match MtpCache::from_prefix_layers_for_single_row(&[first, second], 8, ()) {
            Ok(_) => panic!("mixed layer lengths must fail"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("layer 1 layout differs"));
    }

    #[test]
    fn mtp_cache_adopt_row_from_round_trip() {
        let mut src = MtpCache::new_with_cap(1, 1, 1, 1, 1, Dtype::Float32, 8).expect("src");
        let k: mlx::Array = (&[7.0_f32, 8.0][..], (1_i32, 1_i32, 2_i32, 1_i32))
            .try_into()
            .unwrap();
        let v: mlx::Array = (&[70.0_f32, 80.0][..], (1_i32, 1_i32, 2_i32, 1_i32))
            .try_into()
            .unwrap();
        src.layer_mut(0)
            .update_and_fetch(&k, &v, &[2])
            .expect("fill src");

        let mut dst = MtpCache::new_with_cap(1, 2, 1, 1, 1, Dtype::Float32, 8).expect("dst");
        dst.adopt_row_from(&src, 1, 0).expect("adopt row");
        assert_eq!(dst.layer(0).offsets(), &[0, 2]);

        let k_next: mlx::Array = (&[0.0_f32, 9.0][..], (2_i32, 1_i32, 1_i32, 1_i32))
            .try_into()
            .unwrap();
        let v_next: mlx::Array = (&[0.0_f32, 90.0][..], (2_i32, 1_i32, 1_i32, 1_i32))
            .try_into()
            .unwrap();
        let (k_full, v_full) = dst
            .layer_mut(0)
            .update_and_fetch(&k_next, &v_next, &[0, 1])
            .expect("append adopted row");
        assert_eq!(k_full.shape().as_slice(), &[2, 1, 3, 1]);
        assert_eq!(v_full.shape().as_slice(), &[2, 1, 3, 1]);
        assert_eq!(k_full.to_vec::<f32>().unwrap()[3..6], [7.0_f32, 8.0, 9.0]);
        assert_eq!(
            v_full.to_vec::<f32>().unwrap()[3..6],
            [70.0_f32, 80.0, 90.0]
        );
    }
}
