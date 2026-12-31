//! The gated-delta recurrence of one-pass verification windows: every row of
//! one to four requests' windows in one dispatch, each request on its own
//! state. A row's arithmetic depends on the rows of its path alone: not on
//! the window they came in, nor on the requests that share the dispatch.
//!
//! A window keeps one of its rows, so it stores what replays its rows, not
//! their states: the next window takes the kept ones in before its own.
use super::m5_window::ROWS;
use crate::models::flash_core::math::{activation_table, ActivationTable};
use anyhow::{ensure, Result};
use mlx::{Array, Dtype, MetalKernel, Shape, StreamOrDevice};
use std::sync::OnceLock;

/// Takes the kept rows into a lane's 32 floats of `state`.
const REPLAY: &str = include_str!("m5_window_gdn_replay.metal");
/// Requests of one dispatch.
pub(crate) const REQUESTS: usize = 4;
/// The most words of a window's [`program`].
const PROGRAM: usize = 25;
/// First row, rows, rows kept of the window before, then which; the program.
const PLAN: usize = 3 + ROWS as usize + PROGRAM;
/// `k` (bf16), `delta` and `g` (f32) of a window's rows, in bf16 words.
const HELD_K: i32 = 0;
const HELD_DELTA: i32 = HELD_K + ROWS * 16 * 128;
const HELD_G: i32 = HELD_DELTA + 2 * ROWS * 32 * 128;
const HELD: i32 = HELD_G + 2 * ROWS * 32;
/// The SIMD groups of a value head's threadgroup.
const GROUPS: i32 = 16;

/// The convolution's taps, the gates' `A_log` and `dt_bias` and the output
/// norm's weight in one array.
pub(crate) fn constants_on(
    [taps, a_log, dt_bias, gamma]: [&Array; 4],
    t: StreamOrDevice,
) -> Result<Array> {
    ensure!(
        taps.shape().as_slice() == [8192, 4, 1]
            && a_log.size() == 32
            && dt_bias.size() == 32
            && gamma.size() == 128
            && [taps, a_log, dt_bias, gamma]
                .iter()
                .all(|a| a.dtype() == Dtype::Bfloat16),
        "unsupported gated-delta window weights"
    );
    let flat = [taps, a_log, dt_bias, gamma]
        .into_iter()
        .map(|a| a.reshape_on([-1], t))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(mlx::ops::shape::concatenate_on(
        &flat.iter().collect::<Vec<_>>(),
        0,
        t,
    )?)
}

/// What a window without pending rows passes for them.
pub(crate) fn nothing_held() -> Result<Array> {
    Ok(Array::zeros([HELD], Dtype::Bfloat16)?)
}

/// The order a window's rows are taken in, each from its parent's state, as
/// chains of rows that move the state on, every chain from the state the
/// window starts from. After such a row come the rows that follow it and
/// have none after them: they read the state it leaves.
///
/// The words are the chains, then for each its rows, then for each of those
/// the row, the rows that only read its state, and which. A chain that
/// branches off another starts with the rows above the branch again, which
/// then leave the same state and outputs.
fn program(parents: &[i32]) -> Result<Vec<i32>> {
    let rows = parents.len();
    let mut children = vec![Vec::new(); rows];
    for (row, &parent) in parents.iter().enumerate().skip(1) {
        ensure!(
            (0..row as i32).contains(&parent),
            "invalid gated-delta window tree"
        );
        children[parent as usize].push(row);
    }
    let mut chains = Vec::new();
    let mut branches = vec![(0, Vec::new())];
    while let Some((mut row, mut path)) = branches.pop() {
        let mut chain: Vec<i32> = path.iter().flat_map(|&above| [above, 0]).collect();
        let mut moved = path.len() as i32;
        loop {
            let (below, read): (Vec<usize>, Vec<usize>) = children[row]
                .iter()
                .partition(|&&child| !children[child].is_empty());
            chain.extend([row as i32, read.len() as i32]);
            chain.extend(read.iter().map(|&child| child as i32));
            path.push(row as i32);
            moved += 1;
            let Some((&next, others)) = below.split_first() else {
                break;
            };
            branches.extend(others.iter().rev().map(|&other| (other, path.clone())));
            row = next;
        }
        chains.push((moved, chain));
    }
    let mut words = vec![chains.len() as i32];
    for (moved, chain) in chains {
        words.push(moved);
        words.extend(chain);
    }
    ensure!(
        words.len() <= PROGRAM,
        "gated-delta window tree of too many steps"
    );
    Ok(words)
}

/// The kernel's plan for requests of these rows' parents (each request's
/// from 0, -1 for its first), each with the rows kept of its last window.
pub(crate) fn plan(requests: &[(&[i32], &[i32])]) -> Result<Array> {
    let mut plan = outline(
        &requests
            .iter()
            .map(|(parents, kept)| (parents.len(), *kept))
            .collect::<Vec<_>>(),
    )?;
    for (at, (parents, _)) in plan.as_chunks_mut::<PLAN>().0.iter_mut().zip(requests) {
        let program = program(parents)?;
        at[3 + ROWS as usize..][..program.len()].copy_from_slice(&program);
    }
    Ok(Array::try_from((
        plan.as_slice(),
        [requests.len() as i32, PLAN as i32],
    ))?)
}

/// [`plan`] for windows whose trees the host has yet to read: `parents` has
/// each request's rows' in turn, as the kernel takes them, and the device
/// writes the programs.
pub(crate) fn plan_on(
    requests: &[(usize, &[i32])],
    parents: &Array,
    t: StreamOrDevice,
) -> Result<Array> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    let rows: usize = requests.iter().map(|(rows, _)| rows).sum();
    ensure!(
        parents.dtype() == Dtype::Int32 && parents.size() >= rows,
        "invalid gated-delta window trees"
    );
    let outline = outline(requests)?;
    let count = requests.len() as i32;
    let outline = Array::try_from((outline.as_slice(), [count, PLAN as i32]))?;
    if KERNEL.get().is_none() {
        let kernel = MetalKernel::builder("ironmlx_m5_window_gdn_plan")
            .inputs(&["outline", "parents"])
            .outputs(&["plan"])
            .source(format!(
                "constexpr int ROWS = {ROWS}, PLAN = {PLAN};\n{}",
                include_str!("m5_window_gdn_plan.metal")
            ))
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    Ok(KERNEL
        .get()
        .expect("kernel built")
        .dispatch_builder()
        .inputs(&[&outline, parents])
        .output_shapes(&[Shape::from([count, PLAN as i32])])
        .output_dtypes(&[Dtype::Int32])
        .grid(count, 1, 1)
        .threadgroup(1, 1, 1)
        .stream(t)
        .dispatch()?
        .take_at(0)?)
}

/// A plan without its programs, for requests of these rows.
fn outline(requests: &[(usize, &[i32])]) -> Result<Vec<i32>> {
    let mut plan = vec![0; PLAN * requests.len()];
    let mut first = 0;
    for (at, (rows, kept)) in plan.as_chunks_mut::<PLAN>().0.iter_mut().zip(requests) {
        ensure!(
            (1..=ROWS as usize).contains(rows) && kept.len() <= ROWS as usize,
            "invalid gated-delta window"
        );
        at[..3].copy_from_slice(&[first, *rows as i32, kept.len() as i32]);
        at[3..3 + kept.len()].copy_from_slice(kept);
        first += *rows as i32;
    }
    Ok(plan)
}

/// `projected` `[1, M, 12352]` holds every request's rows in turn, `parents`
/// their trees' (each from 0), and `requests` the convolution state,
/// recurrent state and held rows of each. Returns the output projection's
/// input `[1, M, 4096]`, the convolution state after each row
/// `[1, 3 * M, 8192]`, then for each request the state its rows start from
/// and what replays them.
pub(crate) fn window_on(
    projected: &Array,
    parents: &Array,
    plan: &Array,
    constants: &Array,
    requests: &[&Array],
    t: StreamOrDevice,
) -> Result<Vec<Array>> {
    static KERNELS: [OnceLock<MetalKernel>; REQUESTS] = [const { OnceLock::new() }; REQUESTS];
    let count = requests.len() / 3;
    let &[1, rows, 12352] = projected.shape().as_slice() else {
        anyhow::bail!("unsupported gated-delta window rows")
    };
    ensure!(
        (1..=REQUESTS).contains(&count)
            && requests.len() % 3 == 0
            && projected.dtype() == Dtype::Bfloat16
            && plan.shape().as_slice() == [count as i32, PLAN as i32]
            && requests.as_chunks::<3>().0.iter().all(|own| {
                own[0].shape().as_slice() == [1, 3, 8192]
                    && own[0].dtype() == Dtype::Bfloat16
                    && own[1].shape().as_slice() == [1, 32, 128, 128]
                    && own[1].dtype() == Dtype::Float32
                    && own[2].shape().as_slice() == [HELD]
                    && own[2].dtype() == Dtype::Bfloat16
            }),
        "unsupported gated-delta window"
    );
    let slot = &KERNELS[count - 1];
    if slot.get().is_none() {
        let names =
            |what: &str| -> Vec<String> { (0..count).map(|r| format!("{what}{r}")).collect() };
        let (convs, states, helds) = (names("conv"), names("state"), names("held"));
        let (afters, holds) = (names("after"), names("hold"));
        let mut inputs = vec!["proj", "parents", "plan", "constants_", "silu", "sig"];
        let mut outputs = vec!["y", "conv_out"];
        for r in 0..count {
            inputs.extend([convs[r].as_str(), &states[r], &helds[r]]);
            outputs.extend([afters[r].as_str(), &holds[r]]);
        }
        let source = format!(
            "const device bfloat *convs[] = {{{}}}, *helds[] = {{{}}};\n\
             const device float *states[] = {{{}}};\n\
             device float *afters[] = {{{}}};\n\
             device bfloat *holds[] = {{{}}};\n\
             constexpr int ROWS = {ROWS}, PLAN = {PLAN}, HELD_K = {HELD_K}, \
             HELD_DELTA = {HELD_DELTA}, HELD_G = {HELD_G};\n{}{REPLAY}{}",
            convs.join(", "),
            helds.join(", "),
            states.join(", "),
            afters.join(", "),
            holds.join(", "),
            include_str!("m5_window_gdn.metal"),
            include_str!("m5_window_gdn_rows.metal")
        );
        let kernel = MetalKernel::builder(format!("ironmlx_m5_window_gdn_{count}"))
            .inputs(&inputs)
            .outputs(&outputs)
            .header(format!(
                "{}{}",
                super::gdn_prep::HEADER,
                include_str!("m5_window_gdn_header.metal")
            ))
            .source(&source)
            .build()?;
        let _ = slot.set(kernel);
    }
    let (silu, sig) = (
        activation_table(ActivationTable::Bf16Silu, t)?,
        activation_table(ActivationTable::F32Sigmoid, t)?,
    );
    let mut inputs = vec![projected, parents, plan, constants, &silu, &sig];
    inputs.extend(requests);
    let mut shapes = vec![
        Shape::from([1, rows, 4096]),
        Shape::from([1, 3 * rows, 8192]),
    ];
    let mut dtypes = vec![Dtype::Bfloat16; 2];
    for _ in 0..count {
        shapes.extend([Shape::from([1, 32, 128, 128]), Shape::from([HELD])]);
        dtypes.extend([Dtype::Float32, Dtype::Bfloat16]);
    }
    let mut out = slot
        .get()
        .expect("kernel built")
        .dispatch_builder()
        .inputs(&inputs)
        .output_shapes(&shapes)
        .output_dtypes(&dtypes)
        .grid(GROUPS * 32, 32, count as i32)
        .threadgroup(GROUPS * 32, 1, 1)
        .stream(t)
        .dispatch()?;
    (0..shapes.len()).map(|_| Ok(out.take_at(0)?)).collect()
}

/// `state` after the kept `rows` of `held`, in [`window_on`]'s arithmetic.
pub(crate) fn replay_on(
    held: &Array,
    state: &Array,
    rows: &[i32],
    t: StreamOrDevice,
) -> Result<Array> {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    if KERNEL.get().is_none() {
        let source = format!(
            "constexpr int HELD_K = {HELD_K}, HELD_DELTA = {HELD_DELTA}, HELD_G = {HELD_G}, \
             HK = 16, HV = 32, D = 128;\n{}{REPLAY}{}",
            r#"
const int quarter = int(thread_position_in_grid.x) & 3;
const int dv = int(thread_position_in_grid.y) * 8 + (int(thread_position_in_grid.x) >> 2);
const int hv = int(thread_position_in_grid.z), hk = hv / 2;
const int cell = (hv * D + dv) * D + quarter * 32;
float4 state[8];
for (int i = 0; i < 8; ++i)
  state[i] = *reinterpret_cast<const device float4 *>(base + cell + 4 * i);
const int kept = kept_[0];
const auto which = kept_ + 1;
"#,
            "for (int i = 0; i < 8; ++i)\n  \
             *reinterpret_cast<device float4 *>(after + cell + 4 * i) = state[i];\n"
        );
        let kernel = MetalKernel::builder("ironmlx_m5_window_gdn_replay")
            .inputs(&["base", "held", "kept_"])
            .outputs(&["after"])
            .source(&source)
            .build()?;
        let _ = KERNEL.set(kernel);
    }
    let mut kept = vec![0; 1 + ROWS as usize];
    ensure!(rows.len() < kept.len(), "invalid gated-delta replay");
    kept[0] = rows.len() as i32;
    kept[1..=rows.len()].copy_from_slice(rows);
    Ok(KERNEL
        .get()
        .expect("kernel built")
        .dispatch_builder()
        .inputs(&[
            state,
            held,
            &Array::try_from((kept.as_slice(), [1 + ROWS]))?,
        ])
        .output_shapes(&[state.shape()])
        .output_dtypes(&[Dtype::Float32])
        .grid(32, GROUPS, 32)
        .threadgroup(32, 1, 1)
        .stream(t)
        .dispatch()?
        .take_at(0)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tree of up to [`ROWS`] rows.
    fn trees() -> Vec<Vec<i32>> {
        let mut trees = vec![vec![-1]];
        let mut first = 0;
        for rows in 1..ROWS {
            let last = trees.len();
            for at in first..last {
                for parent in 0..rows {
                    let mut tree = trees[at].clone();
                    tree.push(parent);
                    trees.push(tree);
                }
            }
            first = last;
        }
        trees
    }

    /// A program takes every row once after its parent and before the rows
    /// that follow it, and the rows a chain takes again are those above its
    /// branch.
    #[test]
    fn a_program_takes_each_row_from_its_parents_state() -> Result<()> {
        for tree in trees() {
            let words = program(&tree)?;
            let mut at = 1;
            let mut seen = vec![false; tree.len()];
            for _ in 0..words[0] {
                let (mut state, moved) = (-1, words[at]);
                at += 1;
                for _ in 0..moved {
                    let (row, read) = (words[at], words[at + 1] as usize);
                    assert_eq!(tree[row as usize], state, "{tree:?} {words:?}");
                    seen[row as usize] = true;
                    state = row;
                    for &reader in &words[at + 2..at + 2 + read] {
                        assert_eq!(tree[reader as usize], state, "{tree:?} {words:?}");
                        assert!(!std::mem::replace(&mut seen[reader as usize], true));
                    }
                    at += 2 + read;
                }
            }
            assert_eq!(at, words.len());
            assert!(seen.iter().all(|&seen| seen), "{tree:?} {words:?}");
        }
        Ok(())
    }

    /// The device writes the plan the host does, for every tree.
    #[test]
    #[serial_test::serial(mlx_metal)]
    fn the_device_plans_as_the_host_does() -> Result<()> {
        let trees = trees();
        for trees in trees.chunks(64) {
            let requests: Vec<(&[i32], &[i32])> = trees
                .iter()
                .map(|tree| (tree.as_slice(), &[1, 3][..]))
                .collect();
            let rows: Vec<(usize, &[i32])> = requests
                .iter()
                .map(|(tree, kept)| (tree.len(), *kept))
                .collect();
            let parents: Vec<i32> = trees.iter().flatten().copied().collect();
            let parents = Array::try_from((parents.as_slice(), [parents.len() as i32]))?;
            assert_eq!(
                plan_on(&rows, &parents, StreamOrDevice::default())?.to_vec::<i32>()?,
                plan(&requests)?.to_vec::<i32>()?
            );
        }
        Ok(())
    }
}
