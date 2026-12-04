//! Multimodal RoPE — Qwen3.5-style with `mrope_section`, partial rotary
//! factor, and interleaved layout.
//!
//! At P1 we only verify **construction + parameter wiring**: `inv_freq` is
//! pre-computed via `arange` + scalar ops so the shape/dtype math is exercised
//! end-to-end. The runtime methods [`Mrope::cos_sin`] and [`Mrope::apply`]
//! deliberately return `Err` — they need concrete `position_ids` shapes that
//! only Qwen3.5 model assembly (P3) provides. P3 wires real position streams
//! into attention and asserts numerical agreement against a reference.

use std::{sync::OnceLock, time::Instant};

use mlx::compile::{compile, CompiledFn, ShapeMode};
use mlx::ops::cast::astype;
use mlx::ops::constructors;
use mlx::ops::indexing::slice;
use mlx::ops::shape::{concatenate, expand_dims, reshape, squeeze};
use mlx::{Array, Dtype, MetalKernel};
use smallvec::SmallVec;

use crate::Result;

#[derive(Clone, Copy)]
struct DecodeQueryTurboProfileEvent {
    stage: &'static str,
    elapsed_us: u128,
    batch: i32,
    q_heads: i32,
    kv_heads: i32,
    head_dim: i32,
    rot_dim: i32,
}

fn format_decode_query_turbo_profile_line(event: DecodeQueryTurboProfileEvent) -> String {
    format!(
        "{{\"event\":\"turboquant_mrope_stage\",\"stage\":\"{}\",\"elapsed_us\":{},\"batch\":{},\"q_heads\":{},\"kv_heads\":{},\"head_dim\":{},\"rot_dim\":{}}}",
        event.stage,
        event.elapsed_us,
        event.batch,
        event.q_heads,
        event.kv_heads,
        event.head_dim,
        event.rot_dim
    )
}

/// Multimodal Rotary Positional Embedding state.
///
/// Stores the precomputed `inv_freq` table and per-section rotation lengths
/// (one section per modality stream — temporal/height/width for Qwen3.5
/// vision; for text-only prompts the three streams collapse to the same
/// position id).
pub struct Mrope {
    /// Pre-computed inverse-frequency table of shape `[rot_dim/2]`.
    /// Stored once per layer; `cos`/`sin` are derived per forward.
    inv_freq: Array,
    /// Per-section rotation lengths, e.g. `[11, 11, 10]`.
    /// Sum equals `rot_dim/2`.
    sections: SmallVec<[i32; 4]>,
    /// Whether dims are interleaved (Qwen3.5: `true`) vs split-half (LLaMA: `false`).
    interleaved: bool,
    /// Number of dims actually rotated (= `head_dim * partial_rotary_factor`,
    /// rounded down to the nearest even integer).
    rot_dim: i32,
    /// Full per-head dim — the trailing `head_dim - rot_dim` channels pass
    /// through unchanged.
    head_dim: i32,
    /// Lazily-built `mlx::compile`d cos/sin pipeline. Built once per
    /// instance on first `cos_sin()` call; replayed on every subsequent call.
    cos_sin_compiled: OnceLock<CompiledFn>,
    /// Lazily-built `MetalKernel` for the fused (q, k, cos, sin) -> (q', k')
    /// apply path.
    apply_kernel: OnceLock<MetalKernel>,
    /// Lazily-built decode-only kernel for fused MRoPE plus TurboQuant query
    /// sign/WHT rotation.
    decode_query_turbo_kernel: OnceLock<MetalKernel>,
}

impl Mrope {
    pub(crate) fn interleaved_frequencies(&self) -> Option<(&Array, &[i32])> {
        self.interleaved
            .then_some((&self.inv_freq, self.sections.as_slice()))
    }

    /// Build an `Mrope` from the model config knobs.
    ///
    /// - `head_dim`: per-head channel count.
    /// - `theta`: RoPE base (Qwen3.5 uses `1e7`).
    /// - `partial`: fraction of `head_dim` rotated (Qwen3.5: `0.25`).
    /// - `sections`: per-stream lengths summing to `rot_dim/2`.
    /// - `interleaved`: whether even/odd channels alternate (Qwen3.5: `true`).
    pub fn new(
        head_dim: i32,
        theta: f32,
        partial: f32,
        sections: &[i32],
        interleaved: bool,
    ) -> Result<Self> {
        let rot_dim = (head_dim as f32 * partial) as i32 & !1; // even
        let half = rot_dim / 2;

        // inv_freq[i] = 1 / theta^(2i / rot_dim) for i in [0, half).
        // Compute via exp(-(2i / rot_dim) * ln(theta)) so we stay in fp32.
        let exps = constructors::arange(0.0, half as f64, 1.0, Dtype::Float32)?;
        let scale = 2.0_f32 / rot_dim as f32;
        // `&Array * T` is the panic-on-err scalar overload — fine for
        // construction-time arithmetic where any failure indicates a bug.
        let exps_scaled = &exps * scale;
        let log_theta = theta.ln();
        let x_log = &exps_scaled * log_theta;
        let theta_pow = x_log.exp()?;
        let one = constructors::ones((1,), Dtype::Float32)?;
        let inv_freq = &one / &theta_pow;
        // Eagerly materialise inv_freq on the constructing thread so that no
        // lazy stream-tagged computation escapes into fields that will be read
        // from other threads (e.g. tokio blocking-pool during inference).
        // MLX CommandEncoder lookup is thread_local; a lazy Array whose
        // primitive is stamped with a stream from thread A will panic when
        // evaluated on thread B that has no encoder for that stream.
        mlx::transforms::eval(&[&inv_freq]).map_err(|e| anyhow::anyhow!("{e}"))?;

        if sections.iter().sum::<i32>() != half {
            return Err(anyhow::anyhow!(
                "mrope sections sum {} must equal half rotary dim {half}",
                sections.iter().sum::<i32>()
            ));
        }

        Ok(Self {
            inv_freq,
            sections: SmallVec::from_slice(sections),
            interleaved,
            rot_dim,
            head_dim,
            cos_sin_compiled: OnceLock::new(),
            apply_kernel: OnceLock::new(),
            decode_query_turbo_kernel: OnceLock::new(),
        })
    }

    /// Reference power convention used by Flash-Next. Keep existing models'
    /// historical exp/log frequency construction unchanged.
    pub fn new_reference_power(
        head_dim: i32,
        theta: f32,
        partial: f32,
        sections: &[i32],
        interleaved: bool,
    ) -> Result<Self> {
        let mut rope = Self::new(head_dim, theta, partial, sections, interleaved)?;
        let exponents = constructors::arange(0.0, rope.rot_dim as f64, 2.0, Dtype::Float32)?;
        let dim = Array::try_from((&[rope.rot_dim as f32][..], ()))?;
        let exponent = mlx::ops::binary::divide(&exponents, &dim)?;
        let base = Array::try_from((&[theta][..], ()))?;
        let power = mlx::ops::binary::power(&base, &exponent)?;
        let one = Array::try_from((&[1.0f32][..], ()))?;
        rope.inv_freq = mlx::ops::binary::divide(&one, &power)?;
        rope.inv_freq.eval()?;
        Ok(rope)
    }

    /// Number of channels actually rotated (`head_dim * partial_rotary_factor`,
    /// rounded down to even).
    pub fn rot_dim(&self) -> i32 {
        self.rot_dim
    }

    /// Full per-head dim.
    pub fn head_dim(&self) -> i32 {
        self.head_dim
    }

    /// Per-section rotation lengths.
    pub fn sections(&self) -> &[i32] {
        self.sections.as_slice()
    }

    /// Whether the rotated channels are interleaved (`true`) or split-half
    /// (`false`).
    pub fn interleaved(&self) -> bool {
        self.interleaved
    }

    /// Pre-computed `inv_freq` table — exposed for tests / debugging.
    #[doc(hidden)]
    pub fn inv_freq(&self) -> &Array {
        &self.inv_freq
    }

    /// Compute `(cos, sin)` rotation tables from `position_ids`.
    ///
    /// `position_ids: [n_streams, B, S]` — one stream per `mrope_section`
    /// (Qwen3.5: 3 streams = temporal/height/width; text-only prompts pass
    /// 3 identical streams).
    ///
    /// Returns `(cos: [B, S, rot_dim], sin: [B, S, rot_dim])` in fp32;
    /// the full `rot_dim` (not `rot_dim/2`) is returned because the pipeline
    /// duplicates the frequency vector along the last axis.
    /// Caller is responsible for `astype` to the working compute dtype.
    ///
    /// First call lazily compiles the pipeline via `mlx::compile`; subsequent
    /// calls replay the optimized graph.
    pub fn cos_sin(&self, position_ids: &Array) -> Result<(Array, Array)> {
        let f = self.cos_sin_compiled.get_or_init(|| {
            self.build_cos_sin_pipeline()
                .expect("build_cos_sin_pipeline cannot fail at first call")
        });
        let mut outs = f.invoke(&[position_ids, &self.inv_freq])?;
        // CompiledFn::invoke returns a Vec<Array> in the order the closure
        // pushed them: [cos, sin]. Pop from the back to avoid index shifts.
        let sin = outs.pop().expect("pipeline returned cos+sin");
        let cos = outs.pop().expect("pipeline returned cos+sin");
        Ok((cos, sin))
    }

    /// Build the `mlx::compile`d cos/sin pipeline. Captures the per-position
    /// stream assignment at compile time (model constants) into a `move`
    /// closure, then computes interleaved frequencies, duplicates them along
    /// the last axis and applies cos/sin.
    ///
    /// **Qwen3.5 MRoPE layout**:
    ///
    /// For `sections=[11,11,10]` (n_streams=3, half=32, rot_dim=64):
    ///
    /// 1. Compute `freqs[s,b,t,d] = pos[s,b,t] * inv_freq[d]`, shape `[3,B,S,32]`
    /// 2. Build `freqs_t[b,t,d]` (shape `[B,S,32]`) by scatter:
    ///
    ///    - positions d=0,3,6,...,30: stream 0 (temporal):  `freqs[0,b,t,d]`
    ///    - positions d=1,4,7,...,31: stream 1 (height):    `freqs[1,b,t,d]`
    ///    - positions d=2,5,8,...,29: stream 2 (width):     `freqs[2,b,t,d]`
    ///
    ///    Source and destination index are the **same** `d`.
    /// 3. `emb = concatenate([freqs_t, freqs_t], axis=-1)` → `[B,S,64]`
    /// 4. `cos = cos(emb)`, `sin = sin(emb)` → `[B,S,64]`
    ///
    /// The returned cos/sin have shape `[B, S, rot_dim]` (NOT `rot_dim/2`).
    /// The apply kernel uses split-half rotation matching `rotate_half` in Python.
    ///
    /// Uses `ShapeMode::Fixed` (re-traces per distinct `(B, S)`) because
    /// MLX's `Slice` primitive lacks `output_shapes` inference, blocking
    /// `Shapeless`. Called once per `Mrope` instance from `cos_sin`'s
    /// `OnceLock::get_or_init`.
    fn build_cos_sin_pipeline(&self) -> Result<CompiledFn> {
        // Pre-compute the stream assignment for each of the `half` positions.
        //
        // `slot_stream[d]` = stream index whose freq value goes into position d.
        // Qwen initializes every slot from stream 0, then replaces the
        // round-robin slots owned by streams 1..N. This matters for asymmetric
        // layouts such as Qwen3-VL's [24, 20, 20]: the final four slots remain
        // on stream 0 rather than being dropped.
        //
        // Example: sections=[11,11,10], n_streams=3, half=32
        //   d=0  → stream 0   d=1  → stream 1   d=2  → stream 2
        //   d=3  → stream 0   d=4  → stream 1   d=5  → stream 2
        //   ...
        //   d=30 → stream 0   d=31 → stream 1
        let n_streams = self.sections.len() as i32;
        let half: i32 = self.sections.iter().sum();

        // Source index into freqs[stream] is the SAME as destination d,
        // matching the reference's `freqs_t[..., idx] = freqs[dim, ..., idx]`.
        let mut streams = vec![0_i32; half as usize];
        for (stream, &section_len) in self.sections.iter().enumerate().skip(1) {
            let stream = stream as i32;
            for d in (0..section_len).map(|k| stream + k * n_streams) {
                if d >= half {
                    return Err(anyhow::anyhow!(
                        "mrope section {stream} selects rotary slot {d} outside half dim {half}"
                    ));
                }
                streams[d as usize] = stream;
            }
        }
        let slot_stream: Vec<(i32, i32)> = streams
            .into_iter()
            .enumerate()
            .map(|(d, stream)| (d as i32, stream))
            .collect();

        // `move` closure captures `slot_stream`, `half`, `rot_dim`.
        // `inputs[0]` = position_ids [n_streams, B, S] i32
        // `inputs[1]` = inv_freq      [half] fp32
        //
        // The closure must return `mlx::Result` (not `crate::Result` / anyhow)
        // because that is the bound required by `mlx::compile::compile`.
        let pipeline = move |inputs: &[&Array]| -> mlx::Result<Vec<Array>> {
            let pos = inputs[0];
            let inv_freq = inputs[1];

            // 1. Compute freqs[s,b,t,d] = pos[s,b,t] * inv_freq[d]
            //    pos_f32 -> [n_streams, B, S]; expand to [n_streams, B, S, 1]
            //    inv_freq -> [half]; reshape to [1, 1, 1, half]
            let pos_f32 = astype(pos, Dtype::Float32)?;
            let pos_unsq = expand_dims(&pos_f32, &[3_i32][..])?; // [n_streams, B, S, 1]
            let inv_freq_unsq = reshape(inv_freq, &[1_i32, 1, 1, half][..])?; // [1, 1, 1, half]
            let freqs: Array = &pos_unsq * &inv_freq_unsq; // [n_streams, B, S, half]

            // 2. Build freqs_t[B, S, half] via interleaved scatter:
            //    For each output position d, take freqs[slot_stream[d], :, :, d]
            //    Source and destination index are both `d` — matching Python's in-place
            //    `freqs_t[..., idx] = freqs[dim, ..., idx]` pattern.
            let mut freq_pieces: Vec<Array> = Vec::with_capacity(half as usize);
            for &(d, s) in &slot_stream {
                // Extract freqs[s, :, :, d:d+1] → squeeze stream axis → [B, S, 1]
                let start = vec![s, 0_i32, 0, d];
                let stop = vec![s + 1, i32::MAX, i32::MAX, d + 1];
                let piece = slice(&freqs, start.as_slice(), stop.as_slice())?;
                let piece = squeeze(&piece, &[0_i32][..])?; // [B, S, 1]
                freq_pieces.push(piece);
            }
            let freqs_t = concatenate(&freq_pieces.iter().collect::<Vec<&Array>>(), -1)?; // [B, S, half]

            // 3. emb = concatenate([freqs_t, freqs_t], axis=-1) → [B, S, rot_dim]
            //    This is the Python `emb = mx.concatenate([freqs, freqs], axis=-1)` step.
            let emb = concatenate(&[&freqs_t, &freqs_t], -1)?; // [B, S, rot_dim]

            // 4. cos/sin over full rot_dim
            let cos = emb.cos()?; // [B, S, rot_dim]
            let sin = emb.sin()?; // [B, S, rot_dim]

            Ok(vec![cos, sin])
        };

        // ShapeMode::Fixed: re-traces when input shapes change (e.g. prefill S>>1
        // vs decode S=1). `Slice` does not implement `output_shapes` and therefore
        // cannot participate in a Shapeless graph; Fixed is the correct policy here.
        // Each distinct (B, S) pair traces once; the compiled graph is then replayed
        // for all subsequent calls with the same shape, so amortised cost is low.
        compile(pipeline, ShapeMode::Fixed).map_err(anyhow::Error::from)
    }

    /// Apply rotary rotation to Q and K in a single fused dispatch.
    ///
    /// `q: [B, Hq, S, HEAD_DIM]`, `k: [B, Hkv, S, HEAD_DIM]`,
    /// `cos: [B, S, ROTARY_DIM]` (fp32), `sin: [B, S, ROTARY_DIM]` (fp32).
    ///
    /// Note: cos/sin have the **full** `ROTARY_DIM` (not half), matching the
    /// output of `Mrope::cos_sin`, which duplicates the frequency vector.
    ///
    /// Returns `(q_rot, k_rot)` with the same shape and dtype as their inputs.
    /// The trailing `HEAD_DIM - ROTARY_DIM` channels pass through unchanged.
    /// Rotation pairs each channel with the corresponding channel in the other half.
    pub fn apply(&self, q: &Array, k: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
        // Apply kernel currently supports only interleaved layout (Qwen3.5).
        // If a future caller constructs Mrope with `interleaved=false`
        // (LLaMA-style split-half), this guard fires loudly rather than
        // silently producing wrong results — the shader formula is hardcoded
        // interleaved.
        if !self.interleaved {
            return Err(anyhow::anyhow!(
                "Mrope::apply: split-half (interleaved=false) layout is not implemented; only interleaved=true is supported (Qwen3.5)"
            ));
        }

        // Sanity (cheap; full validation is at MLX dispatch boundaries).
        let q_shape = q.shape();
        let k_shape = k.shape();
        let q_dims = q_shape.as_slice();
        let k_dims = k_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 {
            return Err(anyhow::anyhow!(
                "Mrope::apply expects rank-4 q/k; got q.ndim={}, k.ndim={}",
                q_dims.len(),
                k_dims.len()
            ));
        }
        if q_dims[3] != self.head_dim || k_dims[3] != self.head_dim {
            return Err(anyhow::anyhow!(
                "Mrope::apply: q.head_dim={} k.head_dim={} != configured {}",
                q_dims[3],
                k_dims[3],
                self.head_dim
            ));
        }

        // The Metal shader reads B and S from q_shape only and applies them
        // to k's stride math. Consistency check: if Q and K disagree on B or
        // S, the K addressing is silently wrong.
        if q_dims[0] != k_dims[0] {
            return Err(anyhow::anyhow!(
                "Mrope::apply: q.batch={} != k.batch={}",
                q_dims[0],
                k_dims[0]
            ));
        }
        if q_dims[2] != k_dims[2] {
            return Err(anyhow::anyhow!(
                "Mrope::apply: q.seq={} != k.seq={}",
                q_dims[2],
                k_dims[2]
            ));
        }

        let b = q_dims[0];
        let hq = q_dims[1];
        let hkv = k_dims[1];
        let s = q_dims[2];

        // cos/sin are produced by Mrope::cos_sin in fp32 with shape [B, S, rot_dim].
        // Frequency duplication makes the last axis the full rot_dim, not rot_dim/2.
        // Apply() requires that contract — silently reading wrong shape in the Metal
        // shader would surface as numerical drift far from the bug origin.
        let expected_cs_shape = [b, s, self.rot_dim];
        if cos.shape().as_slice() != expected_cs_shape {
            return Err(anyhow::anyhow!(
                "Mrope::apply: cos.shape={:?} != expected [B={}, S={}, ROT_DIM={}]",
                cos.shape().as_slice(),
                b,
                s,
                self.rot_dim
            ));
        }
        if sin.shape().as_slice() != expected_cs_shape {
            return Err(anyhow::anyhow!(
                "Mrope::apply: sin.shape={:?} != expected [B={}, S={}, ROT_DIM={}]",
                sin.shape().as_slice(),
                b,
                s,
                self.rot_dim
            ));
        }
        if cos.dtype() != Dtype::Float32 || sin.dtype() != Dtype::Float32 {
            return Err(anyhow::anyhow!(
                "Mrope::apply: cos.dtype={:?} sin.dtype={:?}; both must be Float32 (per spec § 3.1)",
                cos.dtype(),
                sin.dtype()
            ));
        }

        let kernel = self.apply_kernel.get_or_init(|| {
            self.build_apply_kernel()
                .expect("build_apply_kernel cannot fail at first call")
        });

        // Grid: cover (B*(Hq+Hkv)) × S × HEAD_DIM elements; one thread per element.
        let grid_x = b * (hq + hkv);
        let grid_y = s;
        let grid_z = self.head_dim;
        // Threadgroup: 1 thread on the (qk_head, t) axes; HEAD_DIM threads on the d axis.
        // HEAD_DIM=256 fits within Metal's 1024-thread threadgroup limit.
        let tg_x = 1;
        let tg_y = 1;
        let tg_z = self.head_dim;

        let mut outputs = kernel
            .dispatch_builder()
            .inputs(&[q, k, cos, sin])
            .output_shapes(&[q.shape().clone(), k.shape().clone()])
            .output_dtypes(&[q.dtype(), k.dtype()])
            .grid(grid_x, grid_y, grid_z)
            .threadgroup(tg_x, tg_y, tg_z)
            .template_int("HEAD_DIM", self.head_dim)
            .template_int("ROTARY_DIM", self.rot_dim)
            .dispatch()?;

        let q_rot = outputs.take_at(0)?;
        let k_rot = outputs.take_at(0)?; // erase-and-shift: K shifts to slot 0
        Ok((q_rot, k_rot))
    }

    /// Decode-only fused path for TurboQuant attention.
    ///
    /// `q: [B, Hq, 1, HEAD_DIM]`, `k: [B, Hkv, 1, HEAD_DIM]`,
    /// `cos/sin: [B, 1, ROTARY_DIM]` fp32, `query_signs: [HEAD_DIM]`.
    ///
    /// Returns:
    /// - `q_turbo_rotated: [B, Hq, HEAD_DIM]` fp32, computed as
    ///   `WHT(query_signs * MRoPE(q)) / sqrt(HEAD_DIM)`.
    /// - `k_rot: [B, Hkv, 1, HEAD_DIM]` with the same dtype as `k`.
    pub fn apply_decode_query_turbo_rotation(
        &self,
        q: &Array,
        k: &Array,
        cos: &Array,
        sin: &Array,
        query_signs: &Array,
    ) -> Result<(Array, Array)> {
        if !self.interleaved {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: split-half (interleaved=false) layout is not implemented; only interleaved=true is supported (Qwen3.5)"
            ));
        }

        let q_shape = q.shape();
        let k_shape = k.shape();
        let q_dims = q_shape.as_slice();
        let k_dims = k_shape.as_slice();
        if q_dims.len() != 4 || k_dims.len() != 4 {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation expects rank-4 q/k; got q.ndim={}, k.ndim={}",
                q_dims.len(),
                k_dims.len()
            ));
        }
        if q_dims[2] != 1 || k_dims[2] != 1 {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation expects decode seq=1; got q.seq={}, k.seq={}",
                q_dims[2],
                k_dims[2]
            ));
        }
        if q_dims[0] != k_dims[0] {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: q.batch={} != k.batch={}",
                q_dims[0],
                k_dims[0]
            ));
        }
        if q_dims[3] != self.head_dim || k_dims[3] != self.head_dim {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: q.head_dim={} k.head_dim={} != configured {}",
                q_dims[3],
                k_dims[3],
                self.head_dim
            ));
        }

        let b = q_dims[0];
        let hq = q_dims[1];
        let hkv = k_dims[1];
        let expected_cs_shape = [b, 1, self.rot_dim];
        if cos.shape().as_slice() != expected_cs_shape {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: cos.shape={:?} != expected [B={}, S=1, ROT_DIM={}]",
                cos.shape().as_slice(),
                b,
                self.rot_dim
            ));
        }
        if sin.shape().as_slice() != expected_cs_shape {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: sin.shape={:?} != expected [B={}, S=1, ROT_DIM={}]",
                sin.shape().as_slice(),
                b,
                self.rot_dim
            ));
        }
        if cos.dtype() != Dtype::Float32 || sin.dtype() != Dtype::Float32 {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: cos.dtype={:?} sin.dtype={:?}; both must be Float32",
                cos.dtype(),
                sin.dtype()
            ));
        }
        if query_signs.shape().as_slice() != [self.head_dim] {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: query_signs.shape={:?} != expected [HEAD_DIM={}]",
                query_signs.shape().as_slice(),
                self.head_dim
            ));
        }
        if query_signs.dtype() != Dtype::Float32 {
            return Err(anyhow::anyhow!(
                "Mrope::apply_decode_query_turbo_rotation: query_signs.dtype={:?}; expected Float32",
                query_signs.dtype()
            ));
        }

        let profile_enabled = std::env::var_os("IRONMLX_TURBOQUANT_ATTN_PROFILE").is_some();
        if profile_enabled {
            let start = Instant::now();
            mlx::transforms::eval(&[q, k, cos, sin, query_signs])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            eprintln!(
                "{}",
                format_decode_query_turbo_profile_line(DecodeQueryTurboProfileEvent {
                    stage: "decode_query_turbo_inputs",
                    elapsed_us: start.elapsed().as_micros(),
                    batch: b,
                    q_heads: hq,
                    kv_heads: hkv,
                    head_dim: self.head_dim,
                    rot_dim: self.rot_dim,
                })
            );
        }

        let kernel = self.decode_query_turbo_kernel.get_or_init(|| {
            self.build_decode_query_turbo_kernel()
                .expect("build_decode_query_turbo_kernel cannot fail at first call")
        });

        let profile_start = profile_enabled.then(Instant::now);
        let q_output_shape = mlx::Shape::from(vec![b, hq, self.head_dim]);
        let mut outputs = kernel
            .dispatch_builder()
            .inputs(&[q, k, cos, sin, query_signs])
            .output_shapes(&[q_output_shape, k.shape().clone()])
            .output_dtypes(&[Dtype::Float32, k.dtype()])
            .grid(b * (hq + hkv) * self.head_dim, 1, 1)
            .threadgroup(self.head_dim, 1, 1)
            .template_int("HEAD_DIM", self.head_dim)
            .template_int("ROTARY_DIM", self.rot_dim)
            .dispatch()?;

        let q_turbo_rot = outputs.take_at(0)?;
        let k_rot = outputs.take_at(0)?;
        if let Some(start) = profile_start {
            mlx::transforms::eval(&[&q_turbo_rot, &k_rot]).map_err(|e| anyhow::anyhow!("{e}"))?;
            eprintln!(
                "{}",
                format_decode_query_turbo_profile_line(DecodeQueryTurboProfileEvent {
                    stage: "decode_query_turbo_rotation",
                    elapsed_us: start.elapsed().as_micros(),
                    batch: b,
                    q_heads: hq,
                    kv_heads: hkv,
                    head_dim: self.head_dim,
                    rot_dim: self.rot_dim,
                })
            );
        }
        Ok((q_turbo_rot, k_rot))
    }

    /// Lazily build the fused Q+K rotary `MetalKernel`. Templated on
    /// `HEAD_DIM` and `ROTARY_DIM` so Metal's compiler unrolls the rotate
    /// loop and folds index arithmetic. MLX auto-injects `q_shape` / `k_shape`
    /// buffers when the source references them (see
    /// `/Volumes/Dev/mlx/mlx/backend/metal/custom_kernel.cpp:93-105,190-192`).
    ///
    /// Implements split-half rotation.
    /// cos/sin are expected to have shape `[B, S, ROTARY_DIM]`.
    fn build_apply_kernel(&self) -> Result<mlx::MetalKernel> {
        // Metal shader. Templates: HEAD_DIM, ROTARY_DIM. ROT_PAIRS = ROTARY_DIM/2.
        //
        // Each thread handles one element of (Q or K) at indices (b, head, t, d).
        // The first grid dim (qk_head) ranges over B*(Hq+Hkv): the lower B*Hq
        // values address Q; the upper B*Hkv address K. Hq, Hkv, B, S are pulled
        // from the input shape buffers (auto-injected by MLX when the source
        // references `<name>_shape`).
        // Split-half RoPE rotation: `q_rot * cos + rotate_half(q_rot) * sin`.
        //
        // cos/sin shape: [B, S, ROTARY_DIM]  (full rot_dim, from concatenate([freqs,freqs]))
        // For channel d in [0, ROTARY_DIM):
        //   d in [0, ROTARY_DIM/2): first-half
        //     y[d] = x[d] * cos[d]  -  x[d + ROTARY_DIM/2] * sin[d]
        //   d in [ROTARY_DIM/2, ROTARY_DIM): second-half
        //     y[d] = x[d] * cos[d]  +  x[d - ROTARY_DIM/2] * sin[d]
        // Channels d in [ROTARY_DIM, HEAD_DIM): pass-through unchanged.
        let src = r#"
        constexpr uint ROT_HALF = ROTARY_DIM / 2;

        uint qk_head = thread_position_in_grid.x;
        uint t       = thread_position_in_grid.y;
        uint d       = thread_position_in_grid.z;

        uint B   = (uint)q_shape[0];
        uint Hq  = (uint)q_shape[1];
        uint S   = (uint)q_shape[2];
        uint Hkv = (uint)k_shape[1];

        // Decode (b, head, is_q)
        bool is_q;
        uint b;
        uint h;
        if (qk_head < B * Hq) {
            is_q = true;
            b = qk_head / Hq;
            h = qk_head % Hq;
        } else {
            is_q = false;
            uint k_head_flat = qk_head - B * Hq;
            b = k_head_flat / Hkv;
            h = k_head_flat % Hkv;
        }

        uint H = is_q ? Hq : Hkv;
        // Row-major (B, H, S, HEAD_DIM):
        uint base = ((b * H + h) * S + t) * HEAD_DIM;

        // cos/sin: row-major (B, S, ROTARY_DIM), broadcast across heads.
        uint cs_base = (b * S + t) * ROTARY_DIM;

        if (d < ROTARY_DIM) {
            // Split-half rotation: pair (d, d + ROT_HALF) if d < ROT_HALF,
            //                      pair (d - ROT_HALF, d) if d >= ROT_HALF.
            float c  = cos[cs_base + d];
            float si = sin[cs_base + d];

            if (is_q) {
                float x_self = float(q[base + d]);
                float x_pair = (d < ROT_HALF)
                    ? float(q[base + d + ROT_HALF])
                    : float(q[base + d - ROT_HALF]);
                // rotate_half: first-half:  x*c - x_pair*s
                //              second-half: x*c + x_pair*s
                float rotated = (d < ROT_HALF)
                    ? (x_self * c - x_pair * si)
                    : (x_self * c + x_pair * si);
                q_out[base + d] = static_cast<__typeof__(*q)>(rotated);
            } else {
                float x_self = float(k[base + d]);
                float x_pair = (d < ROT_HALF)
                    ? float(k[base + d + ROT_HALF])
                    : float(k[base + d - ROT_HALF]);
                float rotated = (d < ROT_HALF)
                    ? (x_self * c - x_pair * si)
                    : (x_self * c + x_pair * si);
                k_out[base + d] = static_cast<__typeof__(*k)>(rotated);
            }
        } else {
            // Pass-through tail (HEAD_DIM - ROTARY_DIM channels).
            if (is_q) {
                q_out[base + d] = q[base + d];
            } else {
                k_out[base + d] = k[base + d];
            }
        }
        "#;

        Ok(mlx::MetalKernel::builder("ironmlx_mrope_apply_qk")
            .inputs(&["q", "k", "cos", "sin"])
            .outputs(&["q_out", "k_out"])
            .source(src)
            .ensure_row_contiguous(true)
            .atomic_outputs(false)
            .build()?)
    }

    fn build_decode_query_turbo_kernel(&self) -> Result<mlx::MetalKernel> {
        let src = r#"
        constexpr uint ROT_HALF = ROTARY_DIM / 2;

        uint group_idx = threadgroup_position_in_grid.x;
        uint lid = thread_index_in_threadgroup;

        uint B   = (uint)q_shape[0];
        uint Hq  = (uint)q_shape[1];
        uint Hkv = (uint)k_shape[1];

        threadgroup float values[HEAD_DIM];

        if (group_idx < B * Hq) {
            uint b = group_idx / Hq;
            uint h = group_idx - b * Hq;
            uint base = (b * Hq + h) * HEAD_DIM;
            uint cs_base = b * ROTARY_DIM;

            float rotated;
            if (lid < ROTARY_DIM) {
                float c = cos[cs_base + lid];
                float si = sin[cs_base + lid];
                float x_self = float(q[base + lid]);
                float x_pair = (lid < ROT_HALF)
                    ? float(q[base + lid + ROT_HALF])
                    : float(q[base + lid - ROT_HALF]);
                rotated = (lid < ROT_HALF)
                    ? (x_self * c - x_pair * si)
                    : (x_self * c + x_pair * si);
            } else {
                rotated = float(q[base + lid]);
            }

            values[lid] = rotated * (float)query_signs[lid];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint width = 1; width < HEAD_DIM; width <<= 1) {
                uint pair = lid;
                if (pair < HEAD_DIM / 2) {
                    uint block = pair / width;
                    uint offset = pair - block * width;
                    uint left = block * width * 2 + offset;
                    uint right = left + width;
                    float a = values[left];
                    float b_val = values[right];
                    values[left] = a + b_val;
                    values[right] = a - b_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            q_out[base + lid] = values[lid] / sqrt((float)HEAD_DIM);
        } else {
            uint k_group = group_idx - B * Hq;
            uint b = k_group / Hkv;
            uint h = k_group - b * Hkv;
            uint base = (b * Hkv + h) * HEAD_DIM;
            uint cs_base = b * ROTARY_DIM;

            float rotated;
            if (lid < ROTARY_DIM) {
                float c = cos[cs_base + lid];
                float si = sin[cs_base + lid];
                float x_self = float(k[base + lid]);
                float x_pair = (lid < ROT_HALF)
                    ? float(k[base + lid + ROT_HALF])
                    : float(k[base + lid - ROT_HALF]);
                rotated = (lid < ROT_HALF)
                    ? (x_self * c - x_pair * si)
                    : (x_self * c + x_pair * si);
            } else {
                rotated = float(k[base + lid]);
            }

            k_out[base + lid] = static_cast<__typeof__(*k_out)>(rotated);
        }
        "#;

        Ok(
            mlx::MetalKernel::builder("ironmlx_mrope_decode_query_turbo_rotation")
                .inputs(&["q", "k", "cos", "sin", "query_signs"])
                .outputs(&["q_out", "k_out"])
                .source(src)
                .ensure_row_contiguous(true)
                .atomic_outputs(false)
                .build()?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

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

    #[test]
    fn format_decode_query_turbo_profile_line_is_stable_json() {
        let line = format_decode_query_turbo_profile_line(DecodeQueryTurboProfileEvent {
            stage: "decode_query_turbo_rotation",
            elapsed_us: 1234,
            batch: 1,
            q_heads: 16,
            kv_heads: 4,
            head_dim: 256,
            rot_dim: 64,
        });

        assert_eq!(
            line,
            "{\"event\":\"turboquant_mrope_stage\",\"stage\":\"decode_query_turbo_rotation\",\"elapsed_us\":1234,\"batch\":1,\"q_heads\":16,\"kv_heads\":4,\"head_dim\":256,\"rot_dim\":64}"
        );
    }

    #[test]
    fn format_decode_query_turbo_profile_line_supports_input_stage() {
        let line = format_decode_query_turbo_profile_line(DecodeQueryTurboProfileEvent {
            stage: "decode_query_turbo_inputs",
            elapsed_us: 77,
            batch: 1,
            q_heads: 16,
            kv_heads: 4,
            head_dim: 256,
            rot_dim: 64,
        });

        assert_eq!(
            line,
            "{\"event\":\"turboquant_mrope_stage\",\"stage\":\"decode_query_turbo_inputs\",\"elapsed_us\":77,\"batch\":1,\"q_heads\":16,\"kv_heads\":4,\"head_dim\":256,\"rot_dim\":64}"
        );
    }

    #[test]
    #[serial(mlx_metal)]
    fn mrope_construction_with_qwen35_params() {
        // head_dim 256, partial 0.25 -> rot_dim 64, half 32.
        // sections [11, 11, 10] sum = 32, matches half.
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        assert_eq!(mrope.rot_dim(), 64);
        assert_eq!(mrope.head_dim(), 256);
        assert_eq!(mrope.sections(), &[11, 11, 10]);
        assert!(mrope.interleaved());
    }

    #[test]
    #[serial(mlx_metal)]
    fn mrope_inv_freq_shape() {
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        assert_eq!(mrope.inv_freq().shape().as_slice(), &[32]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn cos_sin_shape_and_dtype() {
        // Qwen3.5: head_dim=256, partial=0.25 -> rot_dim=64, half=32
        // Frequency duplication gives cos/sin shape [B, S, rot_dim=64].
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();

        // position_ids [3, B=1, S=8] i32, three identical streams (text-only)
        let pos: Array = (
            &[
                0_i32, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
            ][..],
            (3_i32, 1, 8),
        )
            .try_into()
            .unwrap();

        let (cos, sin) = mrope.cos_sin(&pos).expect("cos_sin");

        // Last dim is rot_dim=64, not half=32
        assert_eq!(cos.shape().as_slice(), &[1, 8, 64]);
        assert_eq!(sin.shape().as_slice(), &[1, 8, 64]);
        assert_eq!(cos.dtype(), Dtype::Float32);
        assert_eq!(sin.dtype(), Dtype::Float32);
    }

    #[test]
    #[serial(mlx_metal)]
    fn cos_sin_seq_eq_one_decode() {
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        // Decode step: position 42 across all 3 streams.
        let pos: Array = (&[42_i32, 42, 42][..], (3_i32, 1, 1)).try_into().unwrap();
        let (cos, sin) = mrope.cos_sin(&pos).expect("cos_sin seq=1");
        // Last dim is rot_dim=64
        assert_eq!(cos.shape().as_slice(), &[1, 1, 64]);
        assert_eq!(sin.shape().as_slice(), &[1, 1, 64]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_shape_and_dtype_fp32() {
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();

        // Q [B=1, Hq=64, S=4, head_dim=256], K [B=1, Hkv=8, S=4, head_dim=256]
        // Use small S=4 to keep the test fast.
        // cos/sin shape: [B, S, rot_dim=64]
        let q = Array::zeros((1_i32, 64, 4, 256), Dtype::Float32).unwrap();
        let k = Array::zeros((1_i32, 8, 4, 256), Dtype::Float32).unwrap();
        let cos = Array::zeros((1_i32, 4, 64), Dtype::Float32).unwrap();
        let sin = Array::zeros((1_i32, 4, 64), Dtype::Float32).unwrap();

        let (q_rot, k_rot) = mrope.apply(&q, &k, &cos, &sin).expect("apply");

        assert_eq!(q_rot.shape().as_slice(), &[1, 64, 4, 256]);
        assert_eq!(k_rot.shape().as_slice(), &[1, 8, 4, 256]);
        assert_eq!(q_rot.dtype(), Dtype::Float32);
        assert_eq!(k_rot.dtype(), Dtype::Float32);
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_shape_and_dtype_bf16() {
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        let q = Array::zeros((1_i32, 64, 4, 256), Dtype::Bfloat16).unwrap();
        let k = Array::zeros((1_i32, 8, 4, 256), Dtype::Bfloat16).unwrap();
        // cos/sin fp32, shape [B, S, rot_dim=64].
        let cos = Array::zeros((1_i32, 4, 64), Dtype::Float32).unwrap();
        let sin = Array::zeros((1_i32, 4, 64), Dtype::Float32).unwrap();

        let (q_rot, k_rot) = mrope.apply(&q, &k, &cos, &sin).expect("apply bf16");

        assert_eq!(q_rot.dtype(), Dtype::Bfloat16);
        assert_eq!(k_rot.dtype(), Dtype::Bfloat16);
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_partial_rotary_tail_unchanged() {
        // head_dim=256, partial=0.25 -> rot_dim=64. Tail [64..256) must be unchanged.
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();

        // Distinct integer values per element so we can spot any unintended mutation.
        // Q shape [1, 1, 1, 256] with values 0..256 (fp32).
        let q_data: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let q: Array = (q_data.as_slice(), (1_i32, 1, 1, 256)).try_into().unwrap();
        let k: Array = (q_data.as_slice(), (1_i32, 1, 1, 256)).try_into().unwrap();

        // cos = ones, sin = zeros: rotation is identity on rotated dims;
        // tail dims must also stay unchanged.
        // cos/sin shape: [B, S, rot_dim=64]
        let cos = constructors::ones((1_i32, 1, 64), Dtype::Float32).unwrap();
        let sin = Array::zeros((1_i32, 1, 64), Dtype::Float32).unwrap();

        let (q_rot, _k_rot) = mrope.apply(&q, &k, &cos, &sin).expect("apply");
        let rot_data: Vec<f32> = q_rot.to_vec().unwrap();

        // Tail must be byte-identical to input.
        for d in 64..256 {
            assert_eq!(rot_data[d], q_data[d], "tail channel {d} mutated");
        }
        // Rotated dims with cos=1 sin=0: split-half identity.
        // d<32: y[d] = x[d]*1 - x[d+32]*0 = x[d]
        // d>=32: y[d] = x[d]*1 + x[d-32]*0 = x[d]
        for d in 0..64 {
            assert_eq!(
                rot_data[d], q_data[d],
                "rotated channel {d} not identity under cos=1,sin=0"
            );
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_split_half_known_rotation() {
        // Build a tiny mrope where head_dim=4, rot_dim=4, sections=[1,1,0]
        // (sections sum to half=2). Manual values let us verify split-half rotation.
        //
        // split-half (ROT_HALF=2):
        //   d=0: y[0] = x[0]*cos[0] - x[2]*sin[0]
        //   d=1: y[1] = x[1]*cos[1] - x[3]*sin[1]
        //   d=2: y[2] = x[2]*cos[2] + x[0]*sin[2]
        //   d=3: y[3] = x[3]*cos[3] + x[1]*sin[3]
        //
        // Choose cos=[0,1,0,1], sin=[1,0,1,0]:
        //   y[0] = 1*0 - 3*1 = -3
        //   y[1] = 2*1 - 4*0 =  2
        //   y[2] = 3*0 + 1*1 =  1
        //   y[3] = 4*1 + 2*0 =  4
        let mrope = Mrope::new(4, 10000.0, 1.0, &[1, 1, 0], true).unwrap();

        // Q data: [1, 2, 3, 4] shaped [1, 1, 1, 4] (B=1, H=1, S=1, head_dim=4)
        let q: Array = (&[1.0_f32, 2.0, 3.0, 4.0][..], (1_i32, 1, 1, 4))
            .try_into()
            .unwrap();
        let k: Array = (&[10.0_f32, 20.0, 30.0, 40.0][..], (1_i32, 1, 1, 4))
            .try_into()
            .unwrap();

        // cos/sin shape: [B=1, S=1, rot_dim=4]
        let cos: Array = (&[0.0_f32, 1.0, 0.0, 1.0][..], (1_i32, 1, 4))
            .try_into()
            .unwrap();
        let sin: Array = (&[1.0_f32, 0.0, 1.0, 0.0][..], (1_i32, 1, 4))
            .try_into()
            .unwrap();

        let (q_rot, k_rot) = mrope.apply(&q, &k, &cos, &sin).expect("apply");
        let q_out: Vec<f32> = q_rot.to_vec().unwrap();
        let k_out: Vec<f32> = k_rot.to_vec().unwrap();

        assert_eq!(q_out, vec![-3.0, 2.0, 1.0, 4.0]);
        // K=[10,20,30,40]: y[0]=10*0-30*1=-30, y[1]=20*1-40*0=20, y[2]=30*0+10*1=10, y[3]=40*1+20*0=40
        assert_eq!(k_out, vec![-30.0, 20.0, 10.0, 40.0]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_gqa_different_q_kv_heads() {
        // Qwen3.5-style GQA: Hq=64, Hkv=8.
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        let q = Array::zeros((1_i32, 64, 2, 256), Dtype::Float32).unwrap();
        let k = Array::zeros((1_i32, 8, 2, 256), Dtype::Float32).unwrap();
        // cos/sin shape: [B, S, rot_dim=64]
        let cos = Array::zeros((1_i32, 2, 64), Dtype::Float32).unwrap();
        let sin = Array::zeros((1_i32, 2, 64), Dtype::Float32).unwrap();

        let (q_rot, k_rot) = mrope.apply(&q, &k, &cos, &sin).expect("apply gqa");
        // Both must produce the right shape under GQA.
        assert_eq!(q_rot.shape().as_slice(), &[1, 64, 2, 256]);
        assert_eq!(k_rot.shape().as_slice(), &[1, 8, 2, 256]);
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_decode_query_turbo_rotation_matches_apply_plus_wht() {
        let mrope = Mrope::new(8, 10000.0, 1.0, &[2, 1, 1], true).unwrap();

        let q_data: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
        let k_data: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * -0.2).collect();
        let q: Array = (q_data.as_slice(), (1_i32, 2, 1, 8)).try_into().unwrap();
        let k: Array = (k_data.as_slice(), (1_i32, 1, 1, 8)).try_into().unwrap();

        let cos: Array = (
            &[0.5_f32, 1.0, 0.25, -0.5, 0.5, 1.0, 0.25, -0.5][..],
            (1_i32, 1, 8),
        )
            .try_into()
            .unwrap();
        let sin: Array = (
            &[1.0_f32, 0.0, 0.75, 0.25, 1.0, 0.0, 0.75, 0.25][..],
            (1_i32, 1, 8),
        )
            .try_into()
            .unwrap();
        let signs_data = vec![1.0_f32, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0];
        let signs: Array = (signs_data.as_slice(), (8_i32,)).try_into().unwrap();

        let (q_rope, expected_k) = mrope.apply(&q, &k, &cos, &sin).expect("apply");
        let expected_q =
            reference_query_turbo_rotate(&q_rope.to_vec::<f32>().unwrap(), 8, &signs_data);

        let (actual_q, actual_k) = mrope
            .apply_decode_query_turbo_rotation(&q, &k, &cos, &sin, &signs)
            .expect("decode fused apply");

        assert_eq!(actual_q.shape().as_slice(), &[1, 2, 8]);
        assert_eq!(actual_k.shape().as_slice(), &[1, 1, 1, 8]);
        assert_eq!(actual_q.dtype(), Dtype::Float32);
        assert_eq!(actual_k.dtype(), Dtype::Float32);

        let actual_q = actual_q.to_vec::<f32>().unwrap();
        for (idx, (&a, &e)) in actual_q.iter().zip(expected_q.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1.0e-5,
                "q[{idx}] mismatch: actual={a} expected={e}"
            );
        }

        let actual_k = actual_k.to_vec::<f32>().unwrap();
        let expected_k = expected_k.to_vec::<f32>().unwrap();
        for (idx, (&a, &e)) in actual_k.iter().zip(expected_k.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1.0e-5,
                "k[{idx}] mismatch: actual={a} expected={e}"
            );
        }
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_rejects_wrong_cos_shape() {
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        let q = Array::zeros((1_i32, 64, 4, 256), Dtype::Float32).unwrap();
        let k = Array::zeros((1_i32, 8, 4, 256), Dtype::Float32).unwrap();
        // Wrong: cos has rot_dim/2=32 instead of the required rot_dim=64 in last axis.
        let cos = Array::zeros((1_i32, 4, 32), Dtype::Float32).unwrap();
        let sin = Array::zeros((1_i32, 4, 64), Dtype::Float32).unwrap();
        let r = mrope.apply(&q, &k, &cos, &sin);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains("cos.shape"), "msg: {msg}");
    }

    #[test]
    #[serial(mlx_metal)]
    fn apply_rejects_wrong_cos_dtype() {
        let mrope = Mrope::new(256, 1e7, 0.25, &[11, 11, 10], true).unwrap();
        let q = Array::zeros((1_i32, 64, 4, 256), Dtype::Float32).unwrap();
        let k = Array::zeros((1_i32, 8, 4, 256), Dtype::Float32).unwrap();
        // Wrong: cos is bf16 instead of fp32.
        let cos = Array::zeros((1_i32, 4, 64), Dtype::Bfloat16).unwrap();
        let sin = Array::zeros((1_i32, 4, 64), Dtype::Float32).unwrap();
        let r = mrope.apply(&q, &k, &cos, &sin);
        assert!(r.is_err());
        let msg = format!("{}", r.unwrap_err());
        assert!(msg.contains("Float32"), "msg: {msg}");
    }
}
