// Request-local overlap samples from teacher-forced MTP prefill.
use anyhow::Result;
use mlx::{Array, Dtype, StreamOrDevice as Stream};

#[derive(Clone, Default)]
pub(super) struct DraftAlignment {
    samples: Option<(Array, Array)>,
    model: Option<AlignmentModel>,
}
#[derive(Clone)]
struct AlignmentModel {
    draft_mean: Array,
    main_mean: Array,
    slope: Array,
    keys: Array,
    residual: Array,
}

fn scalar(x: f32) -> Result<Array> {
    Ok(Array::try_from((&[x][..], ()))?)
}
fn normalize(x: &Array, t: Stream) -> Result<Array> {
    let sum = x.square_on(t)?.mean_on(-1, true, t)?;
    Ok(x * &sum.maximum_on(&scalar(1e-12)?, t)?.rsqrt_on(t)?)
}
fn unit(x: &Array, t: Stream) -> Result<Array> {
    let sum = x.square_on(t)?.sum_on(-1, true, t)?;
    Ok(x * &sum.maximum_on(&scalar(1e-12)?, t)?.rsqrt_on(t)?)
}
fn kernel(x: &Array, t: Stream) -> Result<Array> {
    let pos = x.maximum_on(&scalar(0.)?, t)?;
    Ok(x + &(&pos * &pos.square_on(t)?))
}
fn alignment_pass(model: &AlignmentModel, h: &Array, t: Stream) -> Result<Array> {
    use mlx::{MetalKernel, Shape};
    use std::sync::OnceLock;
    static PRE: OnceLock<MetalKernel> = OnceLock::new();
    static POST: OnceLock<MetalKernel> = OnceLock::new();
    // Compile two entry points from one reduction. Aliases in inactive
    // branches let Metal type-check both specializations.
    let src = include_str!("qwen4_m5_alignment.metal");
    if PRE.get().is_none() {
        let pre = MetalKernel::builder("ironmlx_qwen4_m5_alignment_pre")
            .inputs(&["x", "draft_mean", "main_mean", "slope"])
            .outputs(&["key", "prior", "normalized"])
            .source(format!("#define ALIGN_FINAL 0\n{src}"))
            .build()?;
        let _ = PRE.set(pre);
    }
    if POST.get().is_none() {
        let post = MetalKernel::builder("ironmlx_qwen4_m5_alignment_post")
            .inputs(&["x", "correction", "original"])
            .outputs(&["y"])
            .source(format!("#define ALIGN_FINAL 1\n{src}"))
            .build()?;
        let _ = POST.set(post);
    }
    let shape = h.shape();
    let mut pre = PRE
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[h, &model.draft_mean, &model.main_mean, &model.slope])
        .output_shapes(&[shape.clone(), shape.clone(), shape.clone()])
        .output_dtypes(&[Dtype::Float32; 3])
        .template_int("POST", 0)
        .grid(1024, 1, 1)
        .threadgroup(1024, 1, 1)
        .stream(t)
        .dispatch()?;
    let key = pre.take_at(0)?;
    let mean = pre.take_at(0)?;
    let original = pre.take_at(0)?;
    let k = kernel(
        &key.astype_on(model.keys.dtype(), t)?
            .matmul_on(&model.keys, t)?
            .astype_on(Dtype::Float32, t)?,
        t,
    )?;
    let correction = k
        .astype_on(model.residual.dtype(), t)?
        .matmul_on(&model.residual, t)?
        .astype_on(Dtype::Float32, t)?;
    let mut post = POST
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&mean, &correction, &original])
        .output_shapes(&[Shape::from(shape.as_slice())])
        .output_dtypes(&[h.dtype()])
        .template_int("POST", 1)
        .grid(1024, 1, 1)
        .threadgroup(1024, 1, 1)
        .stream(t)
        .dispatch()?;
    Ok(post.take_at(0)?)
}
impl DraftAlignment {
    /// The teacher-forced samples kept so far; the fitted model is derived
    /// from them.
    pub(super) fn samples(&self) -> Option<&(Array, Array)> {
        self.samples.as_ref()
    }
    pub(super) fn from_samples(samples: Option<(Array, Array)>) -> Self {
        Self {
            samples,
            model: None,
        }
    }
    pub(super) fn record(&mut self, draft: &Array, shifted: &Array, t: Stream) -> Result<()> {
        let dims = draft.shape();
        let &[1, n, w] = dims.as_slice() else {
            return Ok(());
        };
        if n < 2 {
            return Ok(());
        }
        let capacity = 1024;
        let stride = ((n - 1) / (capacity / 8)).max(1);
        let slice = |a: &Array, start: i32| -> Result<Array> {
            let y = mlx::ops::indexing::slice_strided_on(
                a,
                &[0, start, 0][..],
                &[1, n - 1 + start, w][..],
                &[1, stride, 1][..],
                t,
            )?;
            Ok(y.reshape_on([-1, w], t)?.contiguous_on(false, t)?)
        };
        let mut x = slice(draft, 0)?;
        let mut y = slice(shifted, 1)?;
        if let Some((a, b)) = &self.samples {
            x = mlx::ops::shape::concatenate_on(&[a, &x], 0, t)?;
            y = mlx::ops::shape::concatenate_on(&[b, &y], 0, t)?;
        }
        let count = x.shape().as_slice()[0];
        if count > capacity {
            x = x
                .slice_on([count - capacity, 0], [count, w], t)?
                .contiguous_on(false, t)?;
            y = y
                .slice_on([count - capacity, 0], [count, w], t)?
                .contiguous_on(false, t)?;
        }
        mlx::transforms::eval(&[&x, &y])?;
        self.samples = Some((x, y));
        self.model = None;
        Ok(())
    }

    fn fit(x: &Array, y: &Array, t: Stream) -> Result<AlignmentModel> {
        let x = normalize(&x.astype_on(Dtype::Float32, t)?, t)?;
        let y = normalize(&y.astype_on(Dtype::Float32, t)?, t)?;
        let xm = x.mean_on(0, true, t)?;
        let ym = y.mean_on(0, true, t)?;
        let dx = &x - &xm;
        let dy = &y - &ym;
        let slope = (&dx * &dy).mean_on(0, true, t)?
            / dx.square_on(t)?
                .mean_on(0, true, t)?
                .maximum_on(&scalar(1e-6)?, t)?;
        let err = &dy - &(&dx * &slope);
        let keys = unit(&dx, t)?;
        let kt = keys.transpose_axes_on([1, 0], t)?;
        let gram = kernel(&keys.matmul_on(&kt, t)?, t)?;
        let n = gram.shape().as_slice()[0];
        let eye = mlx::ops::constructors::eye_on(n, n, 0, Dtype::Float32, t)?;
        let matrix = &gram + &(&eye * &scalar(0.5)?);
        let twice = &eye * &scalar(2.)?;
        let mut inverse = &eye * &scalar(1. / (2 * n + 1) as f32)?;
        // The kernel is positive semidefinite and the ridge bounds its
        // smallest eigenvalue away from zero.
        for _ in 0..15 {
            inverse = inverse.matmul_on(&(&twice - &matrix.matmul_on(&inverse, t)?), t)?;
        }
        let residual = inverse.matmul_on(&err, t)?;
        let kt = kt.astype_on(Dtype::Bfloat16, t)?;
        let residual = residual.astype_on(Dtype::Bfloat16, t)?;
        mlx::transforms::eval(&[&residual, &kt, &slope, &xm, &ym])?;
        Ok(AlignmentModel {
            draft_mean: xm,
            main_mean: ym,
            slope,
            keys: kt,
            residual,
        })
    }
    pub(super) fn apply(&mut self, h: &Array, t: Stream) -> Result<Array> {
        if self.model.is_none() {
            let Some((x, y)) = &self.samples else {
                return Ok(h.clone());
            };
            self.model = Some(Self::fit(x, y, t)?);
        }
        let model = self.model.as_ref().unwrap();
        if h.shape().as_slice() != [1, 1, 8192] {
            return Ok(h.clone());
        }
        alignment_pass(model, h, t)
    }
}
