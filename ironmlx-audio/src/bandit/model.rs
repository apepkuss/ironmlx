//! FP32 Bandit v2 Multi. The checkpoint stores PyTorch GRU gates in r,z,n order.
use super::{Stem, BANDS, BINS};
use anyhow::{ensure, Result};
use mlx::{
    compile::{compile, CompiledFn, ShapeMode},
    fast, ops, Array, Dtype,
};
use std::collections::HashMap;

type Weights = HashMap<String, Array>;

fn linear(x: &Array, w: &Weights, key: &str) -> mlx::Result<Array> {
    ops::addmm(
        &w[&format!("{key}.bias")],
        x,
        &w[&format!("{key}.weight")].transpose()?,
        1.,
        1.,
    )
}

fn norm(x: &Array, w: &Weights, key: &str) -> mlx::Result<Array> {
    fast::layer_norm(
        x,
        Some(&w[&format!("{key}.weight")]),
        Some(&w[&format!("{key}.bias")]),
        1e-5,
    )
}

// The reset gate applies to the recurrent projection including its bias.
fn step(args: &[&Array]) -> mlx::Result<Vec<Array>> {
    let (x, h, wh, bh) = (args[0], args[1], args[2], args[3]);
    let input = ops::split_n(x, 3, -1)?;
    let state = ops::split_n(&ops::add(&h.matmul(wh)?, bh)?, 3, -1)?;
    let r = ops::add(&input[0], &state[0])?.sigmoid()?;
    let z = ops::add(&input[1], &state[1])?.sigmoid()?;
    let n = ops::add(&input[2], &ops::multiply(&r, &state[2])?)?.tanh()?;
    Ok(vec![ops::add(
        &n,
        &ops::multiply(&z, &ops::subtract(h, &n)?)?,
    )?])
}

struct Recurrent {
    base: String,
    wi: Array,
    bi: Array,
    wh: Array,
    bh: Array,
}
impl Recurrent {
    fn new(w: &Weights, index: usize) -> mlx::Result<Self> {
        let base = format!("tf_model.seqband.{}", 2 * index);
        let pair = |key: &str| -> mlx::Result<Array> {
            let name = format!("{base}.rnn.{key}_l0");
            let x = ops::stack(&[&w[&name], &w[&format!("{name}_reverse")]], 0)?;
            if x.ndim() == 3 {
                x.transpose_axes([0, 2, 1])
            } else {
                x.reshape([2, 1, 768])
            }
        };
        Ok(Self {
            wi: pair("weight_ih")?,
            bi: pair("bias_ih")?,
            wh: pair("weight_hh")?,
            bh: pair("bias_hh")?,
            base,
        })
    }

    // [channel, independent sequences, steps, feature]. Transpose the two
    // middle axes after each residual so successive layers alternate time/band.
    fn forward(&self, x: &Array, w: &Weights, cell: &CompiledFn) -> mlx::Result<Array> {
        let (batch, across, steps) = (x.shape_at(0), x.shape_at(1), x.shape_at(2));
        let reverse = Array::try_from(((0..steps).rev().collect::<Vec<_>>().as_slice(), [steps]))?;
        let seq = norm(x, w, &format!("{}.norm", self.base))?
            .transpose_axes([2, 0, 1, 3])?
            .reshape([steps, -1, 128])?;
        let both = ops::stack(&[&seq, &seq.take(&reverse, 0)?], 0)?.reshape([2, -1, 128])?;
        let inputs = ops::add(&both.matmul(&self.wi)?, &self.bi)?
            .reshape([2, steps, -1, 768])?
            .transpose_axes([1, 0, 2, 3])?;
        let mut h = Array::zeros([2, batch * across, 256], Dtype::Float32)?;
        let mut states = Vec::with_capacity(steps as usize);
        for frame in ops::split_n(&inputs, steps, 0)? {
            let frame = frame.reshape([2, -1, 768])?;
            h = cell.invoke(&[&frame, &h, &self.wh, &self.bh])?.remove(0);
            states.push(h.clone());
        }
        let y = ops::stack(&states.iter().collect::<Vec<_>>(), 0)?;
        let directions = ops::split_n(&y, 2, 1)?;
        let y = ops::concatenate(&[&directions[0], &directions[1].take(&reverse, 0)?], -1)?
            .reshape([steps, batch, across, 512])?
            .transpose_axes([1, 2, 0, 3])?;
        ops::add(x, &linear(&y, w, &format!("{}.fc", self.base))?)?.transpose_axes([0, 2, 1, 3])
    }
}

pub(super) struct Network {
    w: Weights,
    layers: Vec<Recurrent>,
    cell: CompiledFn,
    bands: [[usize; 2]; BANDS],
}
impl Network {
    pub fn new(bytes: &[u8], bands: [[usize; 2]; BANDS]) -> Result<Self> {
        // Only called on the digest-verified checkpoint. Its digest covers
        // the full tensor schema, including the names indexed below.
        let (w, _) =
            mlx::io::load_safetensors_from_reader(&mut mlx::io::Reader::from_bytes(bytes))?;
        ensure!(w.len() == 1794, "unexpected Bandit tensor count");
        mlx::eval(&w.values().collect::<Vec<_>>())?;
        let layers = (0..16)
            .map(|i| Recurrent::new(&w, i))
            .collect::<mlx::Result<_>>()?;
        Ok(Self {
            w,
            layers,
            cell: compile(step, ShapeMode::Fixed)?,
            bands,
        })
    }
    pub fn window(&self, key: &str) -> mlx::Result<Vec<f32>> {
        self.w[key].to_vec()
    }
    pub fn weight_bytes(&self) -> usize {
        self.w.values().map(|v| v.size() * 4).sum()
    }

    pub fn encode(&self, data: &Array, control: &dyn crate::SessionControl) -> Result<Array> {
        let mut parts = Vec::with_capacity(BANDS);
        for (i, &[lo, hi]) in self.bands.iter().enumerate() {
            let key = format!("band_split.norm_fc_modules.{i}.combined");
            let part = data.slice(
                [0, 0, (2 * lo) as i32],
                [data.shape_at(0), data.shape_at(1), (2 * hi) as i32],
            )?;
            parts.push(linear(
                &norm(&part, &self.w, &format!("{key}.0"))?,
                &self.w,
                &format!("{key}.1"),
            )?);
        }
        let mut x = ops::stack(&parts.iter().collect::<Vec<_>>(), 1)?;
        for layer in &self.layers {
            control.check()?;
            x = layer.forward(&x, &self.w, &self.cell)?;
            x.eval()?;
        }
        Ok(x)
    }

    pub fn mask(&self, x: &Array, stem: Stem) -> mlx::Result<Array> {
        let base = format!("mask_estim.{}", stem.name());
        let (batch, frames) = (x.shape_at(0), x.shape_at(2));
        let mut parts = Vec::with_capacity(BANDS);
        for (i, part) in ops::split_n(x, BANDS as i32, 1)?.into_iter().enumerate() {
            let key = format!("{base}.norm_mlp.{i}");
            let features = norm(
                &part.reshape([batch, frames, 128])?,
                &self.w,
                &format!("{key}.norm"),
            )?;
            let hidden = linear(&features, &self.w, &format!("{key}.hidden.0"))?.tanh()?;
            let gates = ops::split_n(
                &linear(&hidden, &self.w, &format!("{key}.output.0"))?,
                2,
                -1,
            )?;
            let mask =
                ops::multiply(&gates[0], &gates[1].sigmoid()?)?.reshape([batch, frames, -1, 2])?;
            let weight = self.w[&format!("{base}.freq_weights/{i}")].reshape([-1, 1])?;
            parts.push(ops::multiply(&mask, &weight)?);
        }
        // Overlapping bands contribute weighted complex masks to the same bins.
        let packed = ops::concatenate(&parts.iter().collect::<Vec<_>>(), 2)?;
        let width = packed.shape_at(2) as usize * 2;
        let values = packed.to_vec::<f32>()?;
        let mut bins = vec![0f32; batch as usize * frames as usize * BINS * 2];
        for (dst, src) in bins
            .as_chunks_mut::<{ 2 * BINS }>()
            .0
            .iter_mut()
            .zip(values.chunks_exact(width))
        {
            let mut pos = 0;
            for &[lo, hi] in &self.bands {
                for v in &mut dst[2 * lo..2 * hi] {
                    *v += src[pos];
                    pos += 1;
                }
            }
        }
        let bytes: Vec<u8> = bins.into_iter().flat_map(f32::to_ne_bytes).collect();
        Array::from_bytes(&bytes, &[batch, frames, BINS as i32], Dtype::Complex64)
    }
}
