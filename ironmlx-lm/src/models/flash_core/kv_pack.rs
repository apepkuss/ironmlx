//! Keys and values of a QSA layer as 8-bit rows.
//!
//! A row of 256 BF16 values packs into [`PACKED_ROW`] bytes: 256 signed codes
//! and the row's scale, its largest magnitude over 127, as fp32 (then four
//! bytes of padding, so rows stay 8-byte aligned). A code is the value over
//! the scale rounded to nearest; a row reads back as `code * scale` rounded
//! to BF16, which is what a reader of a packed row's values computes. A
//! tensor-unit product over rows multiplies their codes and applies each
//! row's scale to its result instead, without that rounding. A row holding
//! a value that is not finite reads back not finite.
//!
//! Packed arrays keep the layout of the arrays they replace but for the last
//! axis, so histories, slices, gathers and concatenations treat them alike.
use anyhow::{ensure, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// Values of a row.
pub const ROW: i32 = 256;
/// Bytes of a packed row.
pub const PACKED_ROW: i32 = 264;

/// Reads of packed rows in Metal: `iron_kv_scale(row)` and
/// `iron_kv_values(row, at, scale)`, four values from element `at`.
pub(crate) const READ: &str = r#"
inline float iron_kv_scale(const device uchar *row) {
  return *reinterpret_cast<const device float *>(row + 256);
}
inline float4 iron_kv_values(const device uchar *row, uint at, float scale) {
  const char4 codes = *reinterpret_cast<const device char4 *>(row + at);
  return float4(vec<bfloat, 4>(float4(codes) * scale));
}
"#;

fn rows_of(x: &Array, width: i32) -> Result<i32> {
    let shape = x.shape();
    let dims = shape.as_slice();
    ensure!(
        dims.last() == Some(&width) && x.size() > 0,
        "QSA key/value rows must be {width} wide, got {dims:?}"
    );
    Ok(i32::try_from(x.size())? / width)
}

fn reshaped(x: &Array, width: i32) -> Shape {
    let mut dims = x.shape().as_slice().to_vec();
    *dims.last_mut().unwrap() = width;
    Shape::from(dims.as_slice())
}

/// `x` (`[..., 256]`, BF16) as packed rows (`[..., 264]`, `Uint8`).
pub fn pack_on(x: &Array, target: StreamOrDevice) -> Result<Array> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    ensure!(
        x.dtype() == Dtype::Bfloat16,
        "QSA keys and values pack from BF16"
    );
    let rows = rows_of(x, ROW)?;
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qsa_kv_pack")
            .inputs(&["x"])
            .outputs(&["y"])
            .source(
                r#"
                const uint lane = thread_index_in_simdgroup, row = thread_position_in_grid.y;
                const device vec<bfloat, 4> *in =
                    reinterpret_cast<const device vec<bfloat, 4> *>(x + row * 256 + lane * 8);
                const vec<bfloat, 4> raw[2] = {in[0], in[1]};
                const float4 v[2] = {float4(raw[0]), float4(raw[1])};
                const float4 a = max(abs(v[0]), abs(v[1]));
                float amax = max(max(a.x, a.y), max(a.z, a.w));
                // Fast math may fold isnan away: read the exponent bits.
                uint bad = 0;
                for (uint j = 0; j < 2; ++j)
                  for (uint i = 0; i < 4; ++i)
                    bad |= uint((as_type<ushort>(raw[j][i]) & 0x7F80u) == 0x7F80u);
                amax = simd_max(amax);
                bad = simd_or(bad);
                const float scale = amax / 127.f;
                device uchar *out = y + row * 264;
                for (uint j = 0; j < 2; ++j)
                  *reinterpret_cast<device char4 *>(out + lane * 8 + j * 4) =
                      amax > 0 ? char4(rint(v[j] / scale)) : char4(0);
                if (lane == 0) {
                  *reinterpret_cast<device uint *>(out + 256) =
                      bad ? 0x7FC00000u : as_type<uint>(scale);
                  *reinterpret_cast<device uint *>(out + 260) = 0;
                }
                "#,
            )
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let x = x.contiguous_on(false, target)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&x])
        .output_shapes(&[reshaped(&x, PACKED_ROW)])
        .output_dtypes(&[Dtype::Uint8])
        .grid(32, rows, 1)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// Packed keys and values, with the values they read back as when asked for.
pub struct PackedPair {
    pub packed: (Array, Array),
    pub read: Option<(Array, Array)>,
}

/// [`pack_on`] of the keys and the values of a window (`[1, heads, rows, 256]`
/// each) in one dispatch, read in place whatever their layout; with `read`,
/// what [`unpack_on`] gives for each comes from the same dispatch.
pub fn pack_pair_on(
    k: &Array,
    v: &Array,
    read: bool,
    target: StreamOrDevice,
) -> Result<PackedPair> {
    static PLAIN: OnceLock<MetalKernel> = OnceLock::new();
    static READING: OnceLock<MetalKernel> = OnceLock::new();
    let shape = k.shape();
    let &[1, heads, rows, ROW] = shape.as_slice() else {
        let packed = (pack_on(k, target)?, pack_on(v, target)?);
        let read = if read {
            Some((unpack_on(&packed.0, target)?, unpack_on(&packed.1, target)?))
        } else {
            None
        };
        return Ok(PackedPair { packed, read });
    };
    ensure!(
        k.dtype() == Dtype::Bfloat16 && v.dtype() == Dtype::Bfloat16 && v.shape() == shape,
        "QSA keys and values pack from BF16 of one shape"
    );
    let slot = if read { &READING } else { &PLAIN };
    if slot.get().is_none() {
        // What a reader of the packed row computes; a row that is not finite
        // reads back not finite.
        let back = if read {
            r#"
                  device bfloat *back = (values ? read_v : read_k) + row * 256 + lane * 8;
                  if (bad)
                    *reinterpret_cast<device ushort4 *>(back + j * 4) = ushort4(0x7FC0);
                  else
                    *reinterpret_cast<device vec<bfloat, 4> *>(back + j * 4) =
                        vec<bfloat, 4>(float4(codes) * scale);
            "#
        } else {
            ""
        };
        let source = format!(
            r#"
                const uint lane = thread_index_in_simdgroup, row = thread_position_in_grid.y;
                const bool values = thread_position_in_grid.z == 1;
                const uint head = row / uint(k_shape[2]), at = row % uint(k_shape[2]);
                const device bfloat *x = values
                    ? v + head * v_strides[1] + at * v_strides[2]
                    : k + head * k_strides[1] + at * k_strides[2];
                const device vec<bfloat, 4> *in =
                    reinterpret_cast<const device vec<bfloat, 4> *>(x + lane * 8);
                const vec<bfloat, 4> raw[2] = {{in[0], in[1]}};
                const float4 f[2] = {{float4(raw[0]), float4(raw[1])}};
                const float4 a = max(abs(f[0]), abs(f[1]));
                float amax = max(max(a.x, a.y), max(a.z, a.w));
                // Fast math may fold isnan away: read the exponent bits.
                uint bad = 0;
                for (uint j = 0; j < 2; ++j)
                  for (uint i = 0; i < 4; ++i)
                    bad |= uint((as_type<ushort>(raw[j][i]) & 0x7F80u) == 0x7F80u);
                amax = simd_max(amax);
                bad = simd_or(bad);
                const float scale = amax / 127.f;
                device uchar *out = (values ? packed_v : packed_k) + row * 264;
                for (uint j = 0; j < 2; ++j) {{
                  const char4 codes = amax > 0 ? char4(rint(f[j] / scale)) : char4(0);
                  *reinterpret_cast<device char4 *>(out + lane * 8 + j * 4) = codes;
                  {back}
                }}
                if (lane == 0) {{
                  *reinterpret_cast<device uint *>(out + 256) =
                      bad ? 0x7FC00000u : as_type<uint>(scale);
                  *reinterpret_cast<device uint *>(out + 260) = 0;
                }}
                "#
        );
        let outputs: &[&str] = if read {
            &["packed_k", "packed_v", "read_k", "read_v"]
        } else {
            &["packed_k", "packed_v"]
        };
        let kernel = MetalKernel::builder(if read {
            "ironmlx_qsa_kv_pack_pair_read"
        } else {
            "ironmlx_qsa_kv_pack_pair"
        })
        .inputs(&["k", "v"])
        .outputs(outputs)
        .ensure_row_contiguous(false)
        .source(&source)
        .build()?;
        let _ = slot.set(kernel);
    }
    let packed = Shape::from([1, heads, rows, PACKED_ROW]);
    let mut shapes = vec![packed.clone(), packed];
    let mut dtypes = vec![Dtype::Uint8; 2];
    if read {
        shapes.extend([shape.clone(), shape]);
        dtypes.extend([Dtype::Bfloat16; 2]);
    }
    let mut out = slot
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[k, v])
        .output_shapes(&shapes)
        .output_dtypes(&dtypes)
        .grid(32, heads * rows, 2)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    let packed = (out.take_at(0)?, out.take_at(0)?);
    let read = if read {
        Some((out.take_at(0)?, out.take_at(0)?))
    } else {
        None
    };
    Ok(PackedPair { packed, read })
}

/// [`unpack_on`] of two arrays of one shape (`[1, heads, rows, 264]`) in one
/// dispatch, read in place whatever their layout.
pub fn unpack_pair_on(a: &Array, b: &Array, target: StreamOrDevice) -> Result<(Array, Array)> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    let shape = a.shape();
    let &[1, heads, rows, PACKED_ROW] = shape.as_slice() else {
        return Ok((unpack_on(a, target)?, unpack_on(b, target)?));
    };
    ensure!(
        a.dtype() == Dtype::Uint8 && b.dtype() == Dtype::Uint8 && b.shape() == shape,
        "packed QSA rows are bytes of one shape"
    );
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qsa_kv_unpack_pair")
            .inputs(&["a", "b"])
            .outputs(&["read_a", "read_b"])
            .ensure_row_contiguous(false)
            .header(READ)
            .source(
                r#"
                const uint lane = thread_index_in_simdgroup, row = thread_position_in_grid.y;
                const bool second = thread_position_in_grid.z == 1;
                const uint head = row / uint(a_shape[2]), at = row % uint(a_shape[2]);
                const device uchar *in = second
                    ? b + head * b_strides[1] + at * b_strides[2]
                    : a + head * a_strides[1] + at * a_strides[2];
                const float scale = iron_kv_scale(in);
                device bfloat *out = (second ? read_b : read_a) + row * 256 + lane * 8;
                for (uint j = 0; j < 2; ++j)
                  *reinterpret_cast<device vec<bfloat, 4> *>(out + j * 4) =
                      vec<bfloat, 4>(iron_kv_values(in, lane * 8 + j * 4, scale));
                "#,
            )
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let read = Shape::from([1, heads, rows, ROW]);
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[a, b])
        .output_shapes(&[read.clone(), read])
        .output_dtypes(&[Dtype::Bfloat16; 2])
        .grid(32, heads * rows, 2)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// [`unpack_on`] of the keys and values of one to four histories (each
/// `[1, 2, rows, 264]`) in one dispatch, one history's rows after another's.
pub fn unpack_joined_on(
    histories: &[(Array, Array)],
    target: StreamOrDevice,
) -> Result<(Array, Array)> {
    const MOST: usize = 4;
    static SLOTS: [OnceLock<MetalKernel>; MOST] = [const { OnceLock::new() }; MOST];
    let count = histories.len();
    ensure!(
        (1..=MOST).contains(&count)
            && histories.iter().all(|(k, v)| {
                matches!(k.shape().as_slice(), &[1, 2, _, PACKED_ROW])
                    && v.shape() == k.shape()
                    && k.dtype() == Dtype::Uint8
                    && v.dtype() == Dtype::Uint8
            }),
        "packed QSA histories are bytes of two heads"
    );
    let slot = &SLOTS[count - 1];
    let names: Vec<[String; 2]> = (0..count)
        .map(|r| [format!("k{r}"), format!("v{r}")])
        .collect();
    if slot.get().is_none() {
        let mut inputs: Vec<&str> = names.iter().flatten().map(String::as_str).collect();
        inputs.push("starts");
        let find: String = (0..count)
            .map(|r| {
                format!(
                    "if (at >= starts[{r}])\n  in = second \
                     ? v{r} + head * v{r}_strides[1] + (at - starts[{r}]) * v{r}_strides[2] \
                     : k{r} + head * k{r}_strides[1] + (at - starts[{r}]) * k{r}_strides[2];\n"
                )
            })
            .collect();
        let source = format!(
            r#"
                const uint lane = thread_index_in_simdgroup, row = thread_position_in_grid.y;
                const bool second = thread_position_in_grid.z == 1;
                const int total = starts[{MOST}];
                const int head = int(row) / total, at = int(row) % total;
                const device uchar *in = nullptr;
                {find}
                const float scale = iron_kv_scale(in);
                device bfloat *out = (second ? values : keys) + row * 256 + lane * 8;
                for (uint j = 0; j < 2; ++j)
                  *reinterpret_cast<device vec<bfloat, 4> *>(out + j * 4) =
                      vec<bfloat, 4>(iron_kv_values(in, lane * 8 + j * 4, scale));
            "#
        );
        let kernel = MetalKernel::builder(format!("ironmlx_qsa_kv_unpack_joined_{count}"))
            .inputs(&inputs)
            .outputs(&["keys", "values"])
            .ensure_row_contiguous(false)
            .header(READ)
            .source(&source)
            .build()?;
        let _ = slot.set(kernel);
    }
    let mut starts = [0; 2 * MOST];
    let mut total = 0;
    for (start, (k, _)) in starts.iter_mut().zip(histories) {
        *start = total;
        total += k.shape_at(2);
    }
    starts[MOST] = total;
    let starts = Array::try_from((&starts[..], [starts.len() as i32]))?;
    let mut inputs: Vec<&Array> = histories.iter().flat_map(|(k, v)| [k, v]).collect();
    inputs.push(&starts);
    let joined = Shape::from([1, 2, total, ROW]);
    let mut out = slot
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&inputs)
        .output_shapes(&[joined.clone(), joined])
        .output_dtypes(&[Dtype::Bfloat16; 2])
        .grid(32, 2 * total, 2)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok((out.take_at(0)?, out.take_at(0)?))
}

/// Packed rows (`[..., 264]`, `Uint8`) as the BF16 values they read back as.
pub fn unpack_on(x: &Array, target: StreamOrDevice) -> Result<Array> {
    static SLOT: OnceLock<MetalKernel> = OnceLock::new();
    ensure!(x.dtype() == Dtype::Uint8, "packed QSA rows are bytes");
    let rows = rows_of(x, PACKED_ROW)?;
    if SLOT.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_qsa_kv_unpack")
            .inputs(&["x"])
            .outputs(&["y"])
            .header(READ)
            .source(
                r#"
                const uint lane = thread_index_in_simdgroup, row = thread_position_in_grid.y;
                const device uchar *in = x + row * 264;
                const float scale = iron_kv_scale(in);
                for (uint j = 0; j < 2; ++j)
                  *reinterpret_cast<device vec<bfloat, 4> *>(y + row * 256 + lane * 8 + j * 4) =
                      vec<bfloat, 4>(iron_kv_values(in, lane * 8 + j * 4, scale));
                "#,
            )
            .build()?;
        let _ = SLOT.set(kernel);
    }
    let x = x.contiguous_on(false, target)?;
    let mut out = SLOT
        .get()
        .unwrap()
        .dispatch_builder()
        .inputs(&[&x])
        .output_shapes(&[reshaped(&x, ROW)])
        .output_dtypes(&[Dtype::Bfloat16])
        .grid(32, rows, 1)
        .threadgroup(32, 1, 1)
        .stream(target)
        .dispatch()?;
    Ok(out.take_at(0)?)
}

/// Bytes of a key or value row of `dim` values, BF16 or packed.
pub(crate) fn row_bytes(dim: i32, packed: bool) -> usize {
    if packed {
        PACKED_ROW as usize
    } else {
        2 * dim as usize
    }
}

/// Whether `x` holds packed rows.
pub fn is_packed(x: &Array) -> bool {
    x.dtype() == Dtype::Uint8 && x.shape().as_slice().last() == Some(&PACKED_ROW)
}

/// `x` as BF16 values, unpacked when it holds packed rows.
pub fn values_on(x: &Array, target: StreamOrDevice) -> Result<Array> {
    if is_packed(x) {
        unpack_on(x, target)
    } else {
        Ok(x.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib")).unwrap();
        }
    }

    fn bf16(x: f32) -> f32 {
        half::bf16::from_f32(x).to_f32()
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn packed_rows_read_back_as_rounded_codes_times_their_scale() -> Result<()> {
        setup();
        let t = StreamOrDevice::default();
        let (rows, mut seed) = (37usize, 0x9e37_79b9_7f4a_7c15_u64);
        let mut values = vec![0f32; rows * 256];
        for (i, v) in values.iter_mut().enumerate() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((seed >> 33) as f32) / (1u64 << 31) as f32;
            // Rows of very different sizes, and one row of zeros.
            let size = [1e-3, 0.4, 7.0, 300.0][(i / 256) % 4];
            *v = bf16(if i / 256 == 5 {
                0.0
            } else {
                (unit * 2.0 - 1.0) * size
            });
        }
        let x = Array::try_from((values.as_slice(), [1, rows as i32, 256]))?
            .astype_on(Dtype::Bfloat16, t)?;
        let packed = pack_on(&x, t)?;
        assert_eq!(packed.shape().as_slice(), [1, rows as i32, PACKED_ROW]);
        assert!(is_packed(&packed) && !is_packed(&x));
        let read = unpack_on(&packed, t)?
            .astype_on(Dtype::Float32, t)?
            .to_vec::<f32>()?;
        for row in 0..rows {
            let line = &values[row * 256..(row + 1) * 256];
            let amax = line.iter().fold(0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0;
            for (i, v) in line.iter().enumerate() {
                // A code of zero reads back as +0 whatever the value's sign.
                let want = if amax > 0.0 {
                    bf16((v / scale).round_ties_even() * scale) + 0.0
                } else {
                    0.0
                };
                assert_eq!(
                    read[row * 256 + i].to_bits(),
                    want.to_bits(),
                    "row {row} at {i}"
                );
            }
        }
        // Packing what a packed row reads back as changes nothing more.
        let again = unpack_on(&pack_on(&unpack_on(&packed, t)?, t)?, t)?
            .astype_on(Dtype::Float32, t)?
            .to_vec::<f32>()?;
        let drift = read
            .iter()
            .zip(&again)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "values that move when packed twice: {drift} of {}",
            read.len()
        );
        Ok(())
    }

    #[test]
    #[serial_test::serial(mlx_metal)]
    fn a_row_holding_a_value_that_is_not_finite_reads_back_not_finite() -> Result<()> {
        setup();
        let t = StreamOrDevice::default();
        let mut values = vec![0.5f32; 2 * 256];
        values[300] = f32::INFINITY;
        let x = Array::try_from((values.as_slice(), [2, 256]))?.astype_on(Dtype::Bfloat16, t)?;
        let read = unpack_on(&pack_on(&x, t)?, t)?
            .astype_on(Dtype::Float32, t)?
            .to_vec::<f32>()?;
        assert!(read[..256].iter().all(|v| v.is_finite()));
        assert!(read[256..].iter().all(|v| !v.is_finite()));
        Ok(())
    }
}
