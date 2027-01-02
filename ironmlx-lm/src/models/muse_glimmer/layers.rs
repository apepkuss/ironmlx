//! Muse Glimmer decoder block: gated attention with normalized queries and
//! keys, sliding-window or full, followed by a SwiGLU MLP. Every sub-block is
//! normalized before and after.
use super::{
    config::TextConfig,
    ops::*,
    window::{self, WindowTree},
};
use crate::core::{
    cache::{layer::LayerCache, KVCache},
    Loader,
};
use crate::nn::{
    activations::{build_swiglu, invoke_swiglu},
    int8_prefill, Linear,
};
use anyhow::{ensure, Context, Result};
use mlx::{compile::CompiledFn, Array, Dtype, StreamOrDevice};

/// RMSNorm whose stored weight is the difference from a scale of one. The
/// whole expression runs in fp32: rounding `1 + weight` to the activation
/// dtype first changes the result.
struct CenteredNorm {
    scale: Array,
    eps: f32,
}

impl CenteredNorm {
    fn load(loader: &Loader, name: &str, eps: f32) -> Result<Self> {
        let weight = loader.tensor(&format!("{name}.weight"))?;
        let scale = weight.astype(Dtype::Float32)?.try_add(&scalar(1.0)?)?;
        mlx::transforms::eval(&[&scale])?;
        Ok(Self { scale, eps })
    }

    /// The scale and the epsilon.
    fn pair(&self) -> (&Array, f32) {
        (&self.scale, self.eps)
    }

    /// The fp32 norm of `x`.
    fn forward(&self, x: &Array, t: StreamOrDevice) -> Result<Array> {
        let x = x.astype_on(Dtype::Float32, t)?;
        Ok(mlx::fast::rms_norm_on(&x, Some(&self.scale), self.eps, t)?)
    }
}

/// Which keys each row may attend to in one forward pass, shared by the
/// layers whose caches hold the same positions.
pub(super) struct StepMasks {
    entries: Vec<(MaskKey, Array)>,
}

#[derive(PartialEq, Eq)]
struct MaskKey {
    bases: Vec<i32>,
    keys: i32,
    window: i32,
}

impl StepMasks {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// `[B, 1, S, K]`: query `offset + s` sees the key at absolute position
    /// `p` when the row has written it, it is not in the future, and it lies
    /// inside `window` (0: no limit).
    #[allow(clippy::too_many_arguments)]
    fn get(
        &mut self,
        offsets: &[i32],
        lens: &[i32],
        bases: &[i32],
        rows: i32,
        keys: i32,
        window: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let key = MaskKey {
            bases: bases.to_vec(),
            keys,
            window,
        };
        if let Some((_, mask)) = self.entries.iter().find(|(k, _)| *k == key) {
            return Ok(mask.clone());
        }
        let b = offsets.len() as i32;
        let column = |values: Vec<i32>| -> Result<Array> {
            Ok((values.as_slice(), &[b, 1, 1, 1][..]).try_into()?)
        };
        let row_index = mlx::ops::constructors::arange(0.0, f64::from(rows), 1.0, Dtype::Int32)?
            .reshape_on((1, 1, rows, 1), t)?;
        let key_index = mlx::ops::constructors::arange(0.0, f64::from(keys), 1.0, Dtype::Int32)?
            .reshape_on((1, 1, 1, keys), t)?;
        let query = column(offsets.to_vec())?.try_add_on(&row_index, t)?;
        let position = column(bases.to_vec())?.try_add_on(&key_index, t)?;
        let written = column(offsets.iter().zip(lens).map(|(o, n)| o + n).collect())?;
        let both = |a: &Array, b: &Array| a.where_on(b, a, t);
        let mut mask = both(
            &position.less_equal_on(&query, t)?,
            &position.less_on(&written, t)?,
        )?;
        if window > 0 {
            let first: Array = (&[window][..], ()).try_into()?;
            let first = query.try_sub_on(&first, t)?;
            mask = both(&mask, &position.greater_on(&first, t)?)?;
        }
        self.entries.push((key, mask.clone()));
        Ok(mask)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    gate: Linear,
    o: Linear,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    norm_eps: f32,
    /// Attention scale, including the fixed factor on normalized queries.
    scale: f32,
    rope_theta: Option<f32>,
    /// 0 for a layer that attends to the whole history.
    window: i32,
}

impl Attention {
    fn load(loader: &Loader, c: &TextConfig, layer: usize) -> Result<Self> {
        let linear = |name: &str| {
            Linear::from_loader(loader, &format!("model.layers.{layer}.self_attn.{name}"))
        };
        Ok(Self {
            q: linear("q_proj")?,
            k: linear("k_proj")?,
            v: linear("v_proj")?,
            gate: linear("gate_proj")?,
            o: linear("o_proj")?,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads,
            head_dim: c.head_dim,
            norm_eps: c.rms_norm_eps,
            scale: c.qk_scale_factor * (c.head_dim as f32).powf(-0.5),
            rope_theta: c.rope_theta(layer),
            window: if c.is_sliding(layer) {
                c.sliding_window
            } else {
                0
            },
        })
    }

    fn rotate(&self, x: Array, offsets: &[i32], t: StreamOrDevice) -> Result<Array> {
        let Some(theta) = self.rope_theta else {
            return Ok(x);
        };
        if offsets.iter().all(|o| *o == offsets[0]) {
            return Ok(mlx::fast::rope_on(
                &x,
                self.head_dim,
                false,
                Some(theta),
                1.0,
                offsets[0],
                None,
                t,
            )?);
        }
        let offsets: Array = (offsets, &[offsets.len() as i32][..]).try_into()?;
        Ok(mlx::fast::rope_with_array_offset_on(
            &x,
            self.head_dim,
            false,
            Some(theta),
            1.0,
            &offsets,
            None,
            t,
        )?)
    }

    fn forward(
        &self,
        x: &Array,
        cache: &mut KVCache,
        lens: &[i32],
        masks: &mut StepMasks,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let (b, s) = (x.shape_at(0), x.shape_at(1));
        let heads = |projected: Array, heads: i32| -> Result<Array> {
            Ok(projected.reshape_on((b, s, heads, self.head_dim), t)?)
        };
        let to_heads = |x: Array| -> Result<Array> { Ok(x.transpose_axes_on([0, 2, 1, 3], t)?) };
        let norm = |x: Array| mlx::fast::rms_norm_on(&x, None, self.norm_eps, t);
        let q = to_heads(norm(heads(self.q.forward_on(x, t)?, self.heads)?)?)?;
        let k = to_heads(norm(heads(self.k.forward_on(x, t)?, self.kv_heads)?)?)?;
        let v = to_heads(heads(self.v.forward_on(x, t)?, self.kv_heads)?)?;
        let offsets = cache.offsets().to_vec();
        let q = self.rotate(q, &offsets, t)?;
        let k = self.rotate(k, &offsets, t)?;
        let (keys, values) = cache.update_and_fetch_for_attention_on(&k, &v, lens, t)?;
        let output = self.attend(&q, &keys, &values, cache.bases(), &offsets, lens, masks, t)?;
        let output = output
            .transpose_axes_on([0, 2, 1, 3], t)?
            .reshape_on((b, s, self.heads * self.head_dim), t)?
            .try_mul_on(&self.gate.forward_on(x, t)?.sigmoid_on(t)?, t)?;
        self.o.forward_on(&output, t)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        q: &Array,
        keys: &Array,
        values: &Array,
        bases: &[i32],
        offsets: &[i32],
        lens: &[i32],
        masks: &mut StepMasks,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let s = q.shape_at(2);
        let held = keys.shape_at(2);
        // Every row ends on the last key: causal order needs no mask array.
        let aligned = lens
            .iter()
            .zip(offsets)
            .zip(bases)
            .all(|((len, offset), base)| *len == s && offset + s - base == held);
        if !aligned {
            let mask = masks.get(offsets, lens, bases, s, held, self.window, t)?;
            return Ok(mlx::fast::scaled_dot_product_attention_on(
                q,
                keys,
                values,
                self.scale,
                "array",
                Some(&mask),
                None,
                t,
            )?);
        }
        let reach = if self.window > 0 {
            held.min(self.window - 1 + s)
        } else {
            held
        };
        let (keys, values) = if reach < held {
            (
                slice(keys, 2, held - reach, held, t)?,
                slice(values, 2, held - reach, held, t)?,
            )
        } else {
            (keys.clone(), values.clone())
        };
        if s > 1 && self.window > 0 && reach > self.window {
            return Ok(mlx::fast::causal_window_attention_on(
                q,
                &keys,
                &values,
                self.scale,
                self.window,
                t,
            )?);
        }
        Ok(mlx::fast::scaled_dot_product_attention_on(
            q,
            &keys,
            &values,
            self.scale,
            if s > 1 { "causal" } else { "" },
            None,
            None,
            t,
        )?)
    }
}

/// One request's rows of a speculative window, and its cache per layer.
pub(super) struct WindowLane<'a> {
    pub(super) tree: WindowTree,
    pub(super) cache: &'a mut [LayerCache],
}

impl Attention {
    /// The rows of several requests' windows, one request after the other.
    /// `tensor` runs them on the M5 tensor units; otherwise every row, which
    /// then is a chain's, takes the attention of a single token.
    fn forward_window(
        &self,
        x: &Array,
        layer: usize,
        lanes: &mut [WindowLane<'_>],
        tensor: bool,
        t: StreamOrDevice,
    ) -> Result<Array> {
        // The four read the same rows: one pass on the tensor units.
        let inputs = [&self.q, &self.k, &self.v, &self.gate];
        let [q, k, v, gate]: [Array; 4] = match Linear::window_project_many_on(&inputs, x, t)? {
            Some(outputs) => outputs,
            None => inputs
                .iter()
                .map(|projection| projection.forward_on(x, t))
                .collect::<Result<Vec<_>>>()?,
        }
        .try_into()
        .map_err(|_| anyhow::anyhow!("Muse Glimmer attention projections"))?;
        let mut first = 0;
        let mut outputs = Vec::with_capacity(lanes.len());
        for lane in lanes.iter_mut() {
            let rows = lane.tree.rows() as i32;
            let own = |a: &Array| slice(a, 1, first, first + rows, t);
            let LayerCache::Full(cache) = &mut lane.cache[layer] else {
                anyhow::bail!("Muse Glimmer layers use K/V caches")
            };
            let (queries, keys) = window::heads_on(
                &own(&q)?,
                &own(&k)?,
                &lane.tree,
                self.norm_eps,
                self.rope_theta,
                t,
            )?;
            let values = own(&v)?
                .reshape_on((1, rows, self.kv_heads, self.head_dim), t)?
                .transpose_axes_on([0, 2, 1, 3], t)?;
            let (keys, values) =
                cache.update_and_fetch_for_attention_on(&keys, &values, &[rows], t)?;
            let held = cache.bases()[0];
            outputs.push(if tensor {
                window::attend_on(
                    &queries,
                    &keys,
                    &values,
                    &own(&gate)?,
                    &lane.tree,
                    held,
                    self.window,
                    self.scale,
                    t,
                )?
            } else {
                self.attend_rows(&queries, &keys, &values, rows, t)?
                    .try_mul_on(&own(&gate)?.sigmoid_on(t)?, t)?
            });
            first += rows;
        }
        let output = match outputs.as_slice() {
            [output] => output.clone(),
            outputs => cat(&outputs.iter().collect::<Vec<_>>(), 1, t)?,
        };
        self.o.forward_on(&output, t)
    }

    /// A chain's rows one by one over the keys each of them sees.
    fn attend_rows(
        &self,
        queries: &Array,
        keys: &Array,
        values: &Array,
        rows: i32,
        t: StreamOrDevice,
    ) -> Result<Array> {
        let held = keys.shape_at(2);
        let outputs = (0..rows)
            .map(|row| {
                let end = held - rows + row + 1;
                let start = if self.window > 0 {
                    (end - self.window).max(0)
                } else {
                    0
                };
                let q =
                    slice(queries, 1, row, row + 1, t)?.reshape_on((1, self.heads, 1, -1), t)?;
                Ok(mlx::fast::scaled_dot_product_attention_on(
                    &q,
                    &slice(keys, 2, start, end, t)?,
                    &slice(values, 2, start, end, t)?,
                    self.scale,
                    "",
                    None,
                    None,
                    t,
                )?
                .reshape_on((1, 1, self.heads * self.head_dim), t)?)
            })
            .collect::<Result<Vec<_>>>()?;
        cat(&outputs.iter().collect::<Vec<_>>(), 1, t)
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
    swiglu: CompiledFn,
}

impl Mlp {
    fn forward(&self, x: &Array, t: StreamOrDevice) -> Result<Array> {
        if int8_prefill::routes(x) {
            if let Some(y) = int8_prefill::swiglu_mlp_on(x, &self.gate, &self.up, &self.down, t)? {
                return Ok(y);
            }
        }
        // A window's rows take both in one pass on the tensor units.
        let (gate, up) = match Linear::window_project_many_on(&[&self.gate, &self.up], x, t)? {
            Some(both) => (both[0].clone(), both[1].clone()),
            None => (self.gate.forward_on(x, t)?, self.up.forward_on(x, t)?),
        };
        self.down
            .forward_on(&invoke_swiglu(&self.swiglu, &gate, &up)?, t)
    }
}

pub(super) struct DecoderLayer {
    attention: Attention,
    mlp: Mlp,
    input_norm: CenteredNorm,
    post_attention_norm: CenteredNorm,
    pre_mlp_norm: CenteredNorm,
    post_mlp_norm: CenteredNorm,
    /// What attention and the MLP compute in.
    dtype: Dtype,
}

impl DecoderLayer {
    pub(super) fn load(
        loader: &Loader,
        c: &TextConfig,
        layer: usize,
        dtype: Dtype,
    ) -> Result<Self> {
        let p = format!("model.layers.{layer}");
        let norm = |name: &str, eps: f32| CenteredNorm::load(loader, &format!("{p}.{name}"), eps);
        let attention = Attention::load(loader, c, layer)?;
        ensure!(
            attention.k.out_features() == (c.num_key_value_heads * c.head_dim) as usize
                && attention.gate.out_features() == (c.num_attention_heads * c.head_dim) as usize,
            "Muse Glimmer attention weights do not match the configuration"
        );
        Ok(Self {
            attention,
            mlp: Mlp {
                gate: Linear::from_loader(loader, &format!("{p}.mlp.gate_proj"))?,
                up: Linear::from_loader(loader, &format!("{p}.mlp.up_proj"))?,
                // Three times as many inputs as outputs: see `with_window_slices`.
                down: Linear::from_loader(loader, &format!("{p}.mlp.down_proj"))
                    .context("Muse Glimmer MLP")?
                    .with_window_slices(8),
                swiglu: build_swiglu(),
            },
            input_norm: norm("input_layernorm", c.rms_norm_eps)?,
            post_attention_norm: norm("post_attention_layernorm", c.post_norm_eps)?,
            pre_mlp_norm: norm("pre_feedforward_layernorm", c.rms_norm_eps)?,
            post_mlp_norm: norm("post_feedforward_layernorm", c.post_norm_eps)?,
            dtype,
        })
    }

    /// Every projection of the layer.
    pub(super) fn projections(&mut self) -> [&mut Linear; 8] {
        let (a, m) = (&mut self.attention, &mut self.mlp);
        [
            &mut a.q,
            &mut a.k,
            &mut a.v,
            &mut a.gate,
            &mut a.o,
            &mut m.gate,
            &mut m.up,
            &mut m.down,
        ]
    }

    /// [`Self::forward`] for the rows of speculative windows. `normalized` is
    /// the layer's input norm where the layer before wrote it, and with
    /// `next` the result comes with that layer's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_window(
        &self,
        x: &Array,
        normalized: Option<&Array>,
        next: Option<&Self>,
        layer: usize,
        lanes: &mut [WindowLane<'_>],
        tensor: bool,
        t: StreamOrDevice,
    ) -> Result<(Array, Option<Array>)> {
        let fused = tensor && x.dtype() == Dtype::Float32 && self.dtype == Dtype::Bfloat16;
        if !fused {
            let x = self.around(x, t, |input| {
                self.attention
                    .forward_window(input, layer, lanes, tensor, t)
            })?;
            return Ok((x, None));
        }
        let input = match normalized {
            Some(input) => input.clone(),
            None => self.input_norm.forward(x, t)?.astype_on(self.dtype, t)?,
        };
        let attended = self
            .attention
            .forward_window(&input, layer, lanes, tensor, t)?;
        let (x, input) = window::norms_on(
            x,
            &attended,
            self.post_attention_norm.pair(),
            self.pre_mlp_norm.pair(),
            t,
        )?;
        let mixed = self.mlp.forward(&input, t)?;
        match next {
            Some(next) => {
                let (x, input) = window::norms_on(
                    &x,
                    &mixed,
                    self.post_mlp_norm.pair(),
                    next.input_norm.pair(),
                    t,
                )?;
                Ok((x, Some(input)))
            }
            None => Ok((
                x.try_add_on(&self.post_mlp_norm.forward(&mixed, t)?, t)?,
                None,
            )),
        }
    }

    /// `x` and the result are the fp32 residual stream. The norms run in
    /// fp32 anyway; keeping the sum there too halves the distance to an fp32
    /// run (KL over prose) and saves a cast per norm.
    pub(super) fn forward(
        &self,
        x: &Array,
        cache: &mut KVCache,
        lens: &[i32],
        masks: &mut StepMasks,
        t: StreamOrDevice,
    ) -> Result<Array> {
        self.around(x, t, |input| {
            self.attention.forward(input, cache, lens, masks, t)
        })
    }

    fn around(
        &self,
        x: &Array,
        t: StreamOrDevice,
        attend: impl FnOnce(&Array) -> Result<Array>,
    ) -> Result<Array> {
        let input = self.input_norm.forward(x, t)?.astype_on(self.dtype, t)?;
        let attended = attend(&input)?;
        let x = x.try_add_on(&self.post_attention_norm.forward(&attended, t)?, t)?;
        let input = self.pre_mlp_norm.forward(&x, t)?.astype_on(self.dtype, t)?;
        let mixed = self.mlp.forward(&input, t)?;
        Ok(x.try_add_on(&self.post_mlp_norm.forward(&mixed, t)?, t)?)
    }
}
