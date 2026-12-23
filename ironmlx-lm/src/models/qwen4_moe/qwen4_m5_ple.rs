//! Immutable affine-4 PLE embeddings for an admitted Qwen4 M5 model.
//! Each slab holds adjacent checkpoint rows, including their original scales
//! and biases. A lookup reads one packed row per n-gram head.
use crate::core::load_observer::CancelFlag;
use crate::core::tensor_file::ModelTensorFiles;
use anyhow::{ensure, Context, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

const SLABS: usize = 16;
const WIDTH: usize = 128;
const CODES: usize = WIDTH / 2;
const PARAMS: usize = WIDTH / 32 * 2;
const ROW_BYTES: usize = CODES + 2 * PARAMS;
pub(super) struct ResidentPle {
    slabs: Vec<Array>,
    hash: Array,
    rows_per_slab: i32,
    /// Keeps the slabs GPU-resident across idle gaps. Every lookup binds all
    /// of them, so without it the first token after a pause waits for the
    /// whole table to be made resident again. Dropped with the table.
    lease: Option<mlx::memory::WeightResidency>,
}
impl ResidentPle {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        files: &ModelTensorFiles,
        shards: &[String],
        rows: u64,
        head_sizes: Option<&[u64]>,
        width: usize,
        hash: Array,
        lease: bool,
        cancelled: &CancelFlag,
    ) -> Result<Self> {
        if let Some(sizes) = head_sizes {
            ensure!(
                width == WIDTH && sizes.len() == SLABS && shards.len() == SLABS,
                "invalid G64 PLE layout"
            );
            let mut slabs = Vec::with_capacity(SLABS);
            for (name, &count) in shards.iter().zip(sizes) {
                let count = usize::try_from(count)?;
                let mut data = vec![0u8; count * 72];
                for start in (0..count).step_by(32768) {
                    cancelled.check()?;
                    let n = (count - start).min(32768);
                    for (part, offset, stride) in
                        [("weight", 0, 64), ("scales", 64, 4), ("biases", 68, 4)]
                    {
                        let column = files.read_rows(
                            &format!("{name}.{part}"),
                            start as u64,
                            n as u64,
                            n * stride,
                        )?;
                        for (dst, src) in data[start * 72..]
                            .as_chunks_mut::<72>()
                            .0
                            .iter_mut()
                            .zip(column.chunks_exact(stride))
                        {
                            dst[offset..offset + stride].copy_from_slice(src);
                        }
                    }
                }
                let slab = Array::from_bytes(&data, &[i32::try_from(count)?, 18], Dtype::Uint32)?;
                slab.eval()?;
                slabs.push(slab);
            }
            files.validate_sources()?;
            let lease = if lease { Self::lease(&slabs) } else { None };
            // Uneven heads use the vocabulary offsets in the hash buffer.
            return Ok(Self {
                slabs,
                hash,
                rows_per_slab: 0,
                lease,
            });
        }
        ensure!(
            width == WIDTH && shards.len() == 128 && rows.is_multiple_of(128),
            "unsupported resident Qwen4 PLE layout"
        );
        let shard_rows = usize::try_from(rows / 128)?;
        let slab_rows = shard_rows * 8;
        let mut slabs = Vec::with_capacity(SLABS);
        for group in shards.as_chunks::<8>().0.iter() {
            let mut packed = vec![
                0u8;
                slab_rows
                    .checked_mul(ROW_BYTES)
                    .context("PLE slab size overflow")?
            ];
            for (name, dst) in group
                .iter()
                .zip(packed.chunks_exact_mut(shard_rows * ROW_BYTES))
            {
                let mut start = 0;
                while start < shard_rows {
                    cancelled.check()?;
                    let n = (shard_rows - start).min(32768);
                    let read = |suffix: &str, stride: usize| {
                        files.read_rows(
                            &format!("{name}.{suffix}"),
                            start as u64,
                            n as u64,
                            n * stride,
                        )
                    };
                    let w = read("weight", CODES)?;
                    let s = read("scales", PARAMS)?;
                    let b = read("biases", PARAMS)?;
                    for (i, row) in dst[start * ROW_BYTES..(start + n) * ROW_BYTES]
                        .as_chunks_mut::<ROW_BYTES>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        row[..CODES].copy_from_slice(&w[i * CODES..(i + 1) * CODES]);
                        row[CODES..CODES + PARAMS]
                            .copy_from_slice(&s[i * PARAMS..(i + 1) * PARAMS]);
                        row[CODES + PARAMS..].copy_from_slice(&b[i * PARAMS..(i + 1) * PARAMS]);
                    }
                    start += n;
                }
            }
            let slab = Array::from_bytes(
                &packed,
                &[i32::try_from(slab_rows)?, (ROW_BYTES / 4) as i32],
                Dtype::Uint32,
            )?;
            slab.eval()?;
            slabs.push(slab);
        }
        files.validate_sources()?;
        let lease = if lease { Self::lease(&slabs) } else { None };
        Ok(Self {
            slabs,
            hash,
            rows_per_slab: i32::try_from(slab_rows)?,
            lease,
        })
    }

    /// A residency lease over the slabs; like the text-weight lease it is
    /// withdrawn under memory pressure. `None` (automatic Metal residency)
    /// when the request fails.
    fn lease(slabs: &[Array]) -> Option<mlx::memory::WeightResidency> {
        let bytes = slabs
            .iter()
            .map(|slab| slab.size() * slab.dtype().byte_size())
            .sum::<usize>();
        let refs: Vec<&Array> = slabs.iter().collect();
        match mlx::memory::WeightResidency::new(&refs, bytes + (64 << 20)) {
            Ok(lease) => {
                let activated = lease.activate_on_current_queue().unwrap_or(false);
                tracing::info!(
                    bytes = lease.bytes(),
                    activated,
                    "Qwen4 n-gram table GPU residency prepared"
                );
                Some(lease)
            }
            Err(error) => {
                tracing::warn!(%error, "Qwen4 n-gram table residency unavailable; using automatic Metal residency");
                None
            }
        }
    }

    pub(super) fn embeddings(
        &self,
        tokens: &Array,
        history: &super::ple_index::PleHistory,
        parents: &Array,
        t: StreamOrDevice,
    ) -> Result<Array> {
        static HASH: OnceLock<MetalKernel> = OnceLock::new();
        if HASH.get().is_none() {
            let k = MetalKernel::builder("ironmlx_qwen4_m5_ple_hash")
                .inputs(&["ids", "history", "p", "parents"])
                .outputs(&["rows"])
                .source(
                    r#"
                    uint pos=thread_position_in_grid.y,head=thread_position_in_grid.x;
                    // The two tokens before this one on its path.
                    const int a=parents[pos],b=a>=0?parents[a]:a-1;
                    ulong first=ids[pos],prev=a>=0?ids[a]:history[2+a];
                    ulong older=b>=0?ids[b]:history[2+b];
                    ulong mixed=first*p[0] ^ prev*p[1];
                    if(head>=8) mixed^=(prev==p[35]?p[35]:older)*p[2];
                    rows[pos*16+head]=uint(mixed%p[3+head]+p[19+head]);
                "#,
                )
                .build()?;
            let _ = HASH.set(k);
        }
        let seq = i32::try_from(tokens.size())?;
        let prev = Array::try_from((history.tokens(), [2]))?;
        let mut out = HASH
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&[tokens, &prev, &self.hash, parents])
            .output_shapes(&[Shape::from([seq, 16])])
            .output_dtypes(&[Dtype::Uint32])
            .grid(16, seq, 1)
            .threadgroup(16, 1, 1)
            .stream(t)
            .dispatch()?;
        self.gather(&out.take_at(0)?, t)?
            .reshape_on([1, seq, 2048], t)
            .map_err(Into::into)
    }
    pub(super) fn gather(&self, indices: &Array, target: StreamOrDevice) -> Result<Array> {
        if self.rows_per_slab == 0 {
            return self.gather_heads(indices, target);
        }
        static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
        if KERNEL.get().is_none() {
            let mut names = vec![String::from("rows")];
            let mut source=String::from("uint c=thread_position_in_grid.x,i=thread_position_in_grid.y,row=rows[i];const device uint* table;switch(row/ROWS_PER_SLAB){");
            for i in 0..SLABS {
                names.push(format!("slab{i}"));
                source.push_str(&format!("case {i}: table=slab{i};break;"));
            }
            source.push_str(r#"default: out[i*128+c]=0;return;}
                auto bytes=reinterpret_cast<const device uchar*>(table+size_t(row%ROWS_PER_SLAB)*20);
                const uint v=(bytes[c/2]>>(4*(c%2)))&15u;
                auto params=reinterpret_cast<const device bfloat*>(bytes+64);
                out[i*128+c]=bfloat(metal::fma(float(v),float(params[c/32]),float(params[4+c/32])));
            "#);
            let k = MetalKernel::builder("ironmlx_qwen4_m5_ple_rows")
                .inputs(&names.iter().map(String::as_str).collect::<Vec<_>>())
                .outputs(&["out"])
                .source(source)
                .build()?;
            let _ = KERNEL.set(k);
        }
        if let Some(lease) = &self.lease {
            // A failed bind leaves the lookup on automatic Metal residency.
            let _ = lease.bind_on(target);
        }
        let rows = i32::try_from(indices.size())?;
        let inputs = std::iter::once(indices)
            .chain(self.slabs.iter())
            .collect::<Vec<_>>();
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&inputs)
            .output_shapes(&[Shape::from([rows, WIDTH as i32])])
            .output_dtypes(&[Dtype::Bfloat16])
            .template_int("ROWS_PER_SLAB", self.rows_per_slab)
            .grid(WIDTH as i32, rows, 1)
            .threadgroup(32, 4, 1)
            .stream(target)
            .dispatch()?;
        Ok(out.take_at(0)?)
    }

    fn gather_heads(&self, indices: &Array, target: StreamOrDevice) -> Result<Array> {
        static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
        if KERNEL.get().is_none() {
            let mut names = vec!["rows".to_owned(), "p".to_owned()];
            let mut source = String::from(
                r#"
                uint c=thread_position_in_grid.x,i=thread_position_in_grid.y,row=rows[i];
                uint h=0;
                for(uint j=1;j<16;j++) h+=uint(row>=p[19+j]);
                uint local=row-uint(p[19+h]);
                const device uint* table;
                switch(h){"#,
            );
            for i in 0..SLABS {
                names.push(format!("slab{i}"));
                source.push_str(&format!("case {i}: table=slab{i};break;"));
            }
            source.push_str(
                r#"default: out[i*128+c]=0;return;}
                auto bytes=reinterpret_cast<const device uchar*>(table+size_t(local)*18);
                const uint v=(bytes[c/2]>>(4*(c%2)))&15u;
                auto params=reinterpret_cast<const device bfloat*>(bytes+64);
                out[i*128+c]=bfloat(metal::fma(float(v),float(params[c/64]),float(params[2+c/64])));
            "#,
            );
            let k = MetalKernel::builder("ironmlx_qwen4_ple_g64")
                .inputs(&names.iter().map(String::as_str).collect::<Vec<_>>())
                .outputs(&["out"])
                .source(source)
                .build()?;
            let _ = KERNEL.set(k);
        }
        if let Some(lease) = &self.lease {
            let _ = lease.bind_on(target);
        }
        let rows = i32::try_from(indices.size())?;
        let inputs = [indices, &self.hash]
            .into_iter()
            .chain(self.slabs.iter())
            .collect::<Vec<_>>();
        let mut out = KERNEL
            .get()
            .unwrap()
            .dispatch_builder()
            .inputs(&inputs)
            .output_shapes(&[Shape::from([rows, WIDTH as i32])])
            .output_dtypes(&[Dtype::Bfloat16])
            .grid(WIDTH as i32, rows, 1)
            .threadgroup(32, 4, 1)
            .stream(target)
            .dispatch()?;
        Ok(out.take_at(0)?)
    }
}
