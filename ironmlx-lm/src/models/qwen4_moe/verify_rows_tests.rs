//! Real-weight check that two requests' MTP verification windows, run as one
//! layer-major pass, give each request the bits of its own single-request
//! verification, and leave its cache where that verification leaves it.
use super::load_plan::{Qwen4LoadPlan, Qwen4LoadRequest};
use super::text_model::Qwen4TextModel;
use crate::core::cache::layer::LayerCache;
use crate::core::speculative_model::{MtpSharedWindow, MtpSpeculativeModel};
use crate::core::{Loader, Model, Tokenizer};
use anyhow::Context;
use mlx::{Array, Dtype, StreamOrDevice};

const TEXTS: [&str; 2] = [
    "The history of the printing press begins in the fifteenth century, when movable metal type allowed books to be produced far faster than scribes could copy them. ",
    "量子计算利用叠加和纠缠来处理信息。与经典比特只能处于零或一不同，量子比特可以同时处于两种状态的组合。",
];

fn bits(a: &Array) -> Vec<u32> {
    a.astype(Dtype::Float32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
#[ignore = "requires IRONMLX_QWEN4_SNAPSHOT and an M5 GPU"]
fn two_request_windows_match_single_request_verify() {
    let snapshot = std::path::PathBuf::from(std::env::var("IRONMLX_QWEN4_SNAPSHOT").unwrap());
    let tokenizer = Tokenizer::from_model_dir(&snapshot).unwrap();
    mlx::memory::set_cache_limit(512 << 20);
    let request = Qwen4LoadRequest::new(100 << 30, 2, 4096, 2048, 0)
        .with_environment()
        .unwrap();
    let plan = Qwen4LoadPlan::inspect(&snapshot, &request).unwrap();
    let loader = plan.open_loader(&snapshot).unwrap();
    let model: Qwen4TextModel = plan
        .build_model(&loader, crate::core::residency::ResidentWeightsMode::Auto)
        .unwrap();
    let target = StreamOrDevice::Default;
    let (rows, seq) = Qwen4TextModel::VERIFY_WINDOW_ROWS;
    assert!(model.verify_rows_ready(rows, seq, target));
    let prompt_len = 300;
    let windows = 6;
    let prompts: Vec<Vec<u32>> = TEXTS
        .iter()
        .map(|text| {
            let mut tokens = Vec::new();
            while tokens.len() < prompt_len + windows + seq + 1 {
                tokens.extend(tokenizer.encode(text, false).unwrap());
            }
            tokens
        })
        .collect();
    let mut caches: Vec<_> = prompts
        .iter()
        .map(|tokens| {
            let mut cache = model.new_cache(2048).unwrap();
            model
                .forward_hidden_tokens_on(&tokens[..prompt_len], &mut cache, &[], target)
                .unwrap();
            cache
        })
        .collect();
    // Windows at successive offsets cover different expert routes and both
    // the hidden window and the state each request continues from.
    for offset in 0..windows {
        let start = prompt_len + offset;
        let bases: Vec<_> = caches.iter().map(|c| c.snapshot()).collect();
        let mut expected = Vec::new();
        for (r, cache) in caches.iter_mut().enumerate() {
            let window = &prompts[r][start..start + seq];
            let (output, prefixes) = model
                .forward_verify_hidden_tokens_on(window, None, cache, &[], None, None, target)
                .unwrap();
            let next = model
                .forward_hidden_tokens_on(&prompts[r][start + seq..][..1], cache, &[], target)
                .unwrap();
            expected.push((bits(&output.hidden), bits(&next.hidden), prefixes.len()));
            cache.restore(&bases[r]).unwrap();
        }
        let tokens: Vec<u32> = (0..rows)
            .flat_map(|r| prompts[r][start..start + seq].to_vec())
            .collect();
        let (hidden, prefixes) = model
            .forward_verify_rows_on(&tokens, &mut caches, &[None, None], target)
            .unwrap();
        for (r, cache) in caches.iter_mut().enumerate() {
            assert_eq!(cache.position as usize, prompt_len + seq);
            let next = model
                .forward_hidden_tokens_on(&prompts[r][start + seq..][..1], cache, &[], target)
                .unwrap();
            assert_eq!(bits(&hidden[r]), expected[r].0, "window {offset} row {r}");
            assert_eq!(bits(&next.hidden), expected[r].1, "next {offset} row {r}");
            assert_eq!(prefixes.len(), expected[r].2);
            cache.restore(&bases[r]).unwrap();
        }
    }
}

/// Every request's rows of a shared MTP window have the hidden states, the
/// logits and the picks of its own window, and so have those of the next
/// ones, after each request kept a different number of tokens.
#[test]
#[ignore = "requires IRONMLX_QWEN4_MTP, a snapshot with its MTP head, and an M5 GPU"]
fn shared_mtp_windows_match_each_requests_own() -> anyhow::Result<()> {
    let (model, mtp) = mtp_model(4)?;
    let target = StreamOrDevice::Default;
    anyhow::ensure!(model.mtp_shared_window_rows() == 16);
    // Lengths on both sides of the frozen history, the dense limit and the
    // radix selection's range.
    let contexts = [63, 2047, 2101, 33_001];
    let groups: [&[usize]; 6] = [
        &[2, 2],
        &[3, 2],
        &[3, 3],
        &[3, 3, 2],
        &[3, 3, 3, 3],
        &[4; 4],
    ];
    for (which, widths) in groups.iter().enumerate() {
        let mut offsets = Vec::new();
        let mut own = Vec::new();
        let mut shared = Vec::new();
        for lane in 0..widths.len() {
            let context = contexts[(lane + which) % contexts.len()];
            let ids: Vec<u32> = (0..context as u32)
                .map(|i| 1000 + (i + 7 * lane as u32) * 37 % 5000)
                .collect();
            own.push(mtp_prefill(&model, &ids, 2048)?);
            shared.push(mtp_prefill(&model, &ids, 2048)?);
            offsets.push(context);
        }
        let _verify = crate::nn::verify_qmm_scope();
        for round in 0..3 {
            let ids = widths
                .iter()
                .enumerate()
                .map(|(lane, &rows)| {
                    let ids: Vec<u32> = (0..rows)
                        .map(|row| (10562 + 977 * lane + 389 * round + 61 * row) as u32)
                        .collect();
                    Array::try_from((ids.as_slice(), [1, rows as i32]))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let kept = |lane: usize| 1 + (lane + round) % widths[lane];
            let mut expected = Vec::new();
            for (lane, cache) in own.iter_mut().enumerate() {
                let base: Vec<_> = cache.iter().map(|layer| layer.snapshot()).collect();
                model.begin_mtp_accepted_prefix_capture(cache)?;
                let hidden = mtp_hidden(&model, &ids[lane], offsets[lane], cache)?;
                let logits = model.project_mtp_verify_hidden_on(&hidden, target)?;
                let picks = model.mtp_verified_argmax_on(&mtp, &hidden, target)?;
                let picks = picks.context("greedy picks")?.to_vec::<u32>()?;
                // A row on its own, as ordinary decode projects it.
                let width = hidden.shape().as_slice()[2];
                for (row, pick) in picks.iter().enumerate() {
                    let at = row as i32;
                    let one = hidden.slice(&[0, at, 0][..], &[1, at + 1, width][..])?;
                    let vocab = logits.size() / picks.len();
                    let own = &bits(&logits)[row * vocab..(row + 1) * vocab];
                    for alone in [
                        model.project_hidden_on(&one, target)?,
                        model.project_mtp_verify_hidden_on(&one, target)?,
                    ] {
                        let best = mlx::ops::reduction::argmax(&alone, -1, false)?;
                        anyhow::ensure!(best.to_vec::<u32>()? == [*pick], "row {row} alone: pick");
                        let alone = bits(&alone);
                        let differ = alone.iter().zip(own).filter(|(a, b)| a != b).count();
                        anyhow::ensure!(differ == 0, "row {row} alone: {differ} logits differ");
                    }
                }
                expected.push((bits(&hidden), bits(&logits), picks));
                model.restore_prefix_rows_on(cache, &base, &[kept(lane)], target)?;
            }
            let bases: Vec<Vec<_>> = shared
                .iter()
                .map(|cache| cache.iter().map(|layer| layer.snapshot()).collect())
                .collect();
            let mut windows = Vec::new();
            for (lane, cache) in shared.iter_mut().enumerate() {
                model.begin_mtp_accepted_prefix_capture(cache)?;
                windows.push(MtpSharedWindow {
                    ids: &ids[lane],
                    start: offsets[lane],
                    cache,
                });
            }
            let hidden = model.forward_mtp_shared_windows_on(&mut windows, target)?;
            let all: Vec<&Array> = hidden.iter().collect();
            let all = mlx::ops::shape::concatenate_on(&all, 1, target)?;
            let logits = bits(&model.project_mtp_verify_hidden_on(&all, target)?);
            let picks = model.mtp_verified_argmax_on(&mtp, &all, target)?;
            let picks = picks.context("greedy picks")?.to_vec::<u32>()?;
            let vocab = logits.len() / picks.len();
            let mut at = 0;
            for (lane, (own_hidden, own_logits, own_picks)) in expected.iter().enumerate() {
                let rows = at..at + widths[lane];
                at = rows.end;
                let name = format!("group {which} round {round} request {lane}");
                anyhow::ensure!(&bits(&hidden[lane]) == own_hidden, "{name}: hidden states");
                anyhow::ensure!(
                    logits[rows.start * vocab..rows.end * vocab] == own_logits[..],
                    "{name}: logits"
                );
                anyhow::ensure!(picks[rows] == own_picks[..], "{name}: picks");
                model.restore_prefix_rows_on(
                    &mut shared[lane],
                    &bases[lane],
                    &[kept(lane)],
                    target,
                )?;
                offsets[lane] += kept(lane) as i32;
            }
        }
    }
    Ok(())
}

/// A request's tokens leave the same hidden states in windows of any width
/// and in plain decode, alone or beside other requests.
#[test]
#[ignore = "requires IRONMLX_QWEN4_MTP, a snapshot with its MTP head, and an M5 GPU"]
fn plain_steps_match_windows() -> anyhow::Result<()> {
    const ROWS: usize = 8;
    let (model, _mtp) = mtp_model(4)?;
    // Hidden states of `requests`' next tokens, taken `width` at a time.
    let run = |cache: &mut [LayerCache], requests: &[Vec<u32>], start: i32, width: usize| {
        let count = requests.len();
        let mut hidden = vec![Vec::new(); count];
        for at in (0..ROWS).step_by(width) {
            let ids: Vec<u32> = requests
                .iter()
                .flat_map(|ids| ids[at..at + width].iter().copied())
                .collect();
            let ids = Array::try_from((ids.as_slice(), [count as i32, width as i32]))?;
            let out = bits(&mtp_hidden(&model, &ids, start + at as i32, cache)?);
            let own = out.len() / count;
            for (all, own) in hidden.iter_mut().zip(out.chunks(own)) {
                all.extend_from_slice(own);
            }
        }
        anyhow::Ok(hidden)
    };
    for context in [16, 63, 600, 2047, 2101] {
        let prompts: Vec<Vec<u32>> = (0..4)
            .map(|r| {
                (0..context)
                    .map(|i| 1000 + (i + 7 * r) * 37 % 5000)
                    .collect()
            })
            .collect();
        let next: Vec<Vec<u32>> = (0..4)
            .map(|r| {
                (0..ROWS as u32)
                    .map(|i| 10562 + 977 * r + 389 * i)
                    .collect()
            })
            .collect();
        let start = context as i32;
        let mut expected = Vec::new();
        for (prompt, next) in prompts.iter().zip(&next) {
            let mut cache = mtp_prefill(&model, prompt, 2048)?;
            let base: Vec<_> = cache.iter().map(|layer| layer.snapshot()).collect();
            let next = std::slice::from_ref(next);
            let mut own = None;
            for (width, verify) in [(ROWS, true), (4, true), (2, true), (1, true), (1, false)] {
                let _verify = verify.then(crate::nn::verify_qmm_scope);
                let hidden = run(&mut cache, next, start, width)?.remove(0);
                for (layer, base) in cache.iter_mut().zip(&base) {
                    layer.restore(base)?;
                }
                let own = own.get_or_insert_with(|| hidden.clone());
                let differ = hidden.iter().zip(&*own).filter(|(a, b)| a != b).count();
                anyhow::ensure!(
                    hidden.len() == own.len() && differ == 0,
                    "context {context} width {width} verify {verify}: {differ} values differ"
                );
            }
            expected.push(own.context("no window ran")?);
        }
        for requests in 2..=4 {
            // Each request's own prefill, in one cache.
            let mut cache = mtp_prefill(&model, &prompts[0], 2048)?;
            for prompt in &prompts[1..requests] {
                let own = mtp_prefill(&model, prompt, 2048)?;
                for (all, own) in cache.iter_mut().zip(own) {
                    let (LayerCache::Flash(all), LayerCache::Flash(own)) = (all, own) else {
                        unreachable!()
                    };
                    all.rows.extend(own.rows);
                    all.refresh_offsets();
                }
            }
            let hidden = run(&mut cache, &next[..requests], start, 1)?;
            for (request, (hidden, own)) in hidden.iter().zip(&expected).enumerate() {
                let differ = hidden.iter().zip(own).filter(|(a, b)| a != b).count();
                anyhow::ensure!(
                    hidden.len() == own.len() && differ == 0,
                    "context {context} request {request} of {requests}: {differ} values differ"
                );
            }
        }
    }
    Ok(())
}

fn mtp_model(
    sequences: usize,
) -> anyhow::Result<(
    Qwen4TextModel,
    <Qwen4TextModel as MtpSpeculativeModel>::MtpHead,
)> {
    let snapshot = std::path::PathBuf::from(std::env::var("IRONMLX_QWEN4_MTP")?);
    mlx::memory::set_cache_limit(512 << 20);
    let request =
        Qwen4LoadRequest::new(100 << 30, sequences, 34_816, 2048, 2 << 30).with_environment()?;
    let plan = Qwen4LoadPlan::inspect(&snapshot, &request)?;
    let loader = plan.open_loader(&snapshot)?;
    let mut model: Qwen4TextModel =
        plan.build_model(&loader, crate::core::residency::ResidentWeightsMode::Auto)?;
    drop(loader);
    model.finish_load()?;
    let mtp = model.load_mtp_head(&Loader::open_mtp(&snapshot)?)?;
    Ok((model, mtp))
}

fn mtp_hidden(
    model: &Qwen4TextModel,
    ids: &Array,
    start: i32,
    cache: &mut [LayerCache],
) -> anyhow::Result<Array> {
    let &[requests, rows] = ids.shape().as_slice() else {
        anyhow::bail!("token ids must be [requests, rows]")
    };
    let positions: Vec<i32> = (0..3 * requests)
        .flat_map(|_| start..start + rows)
        .collect();
    let positions = Array::try_from((positions.as_slice(), [3, requests, rows]))?;
    model.forward_text_hidden(
        ids,
        &positions,
        None,
        None,
        Some(cache),
        StreamOrDevice::Default,
    )
}

fn mtp_prefill(
    model: &Qwen4TextModel,
    ids: &[u32],
    chunk: usize,
) -> anyhow::Result<Vec<LayerCache>> {
    let mut cache = model.make_cache(1, 34_816, Dtype::Bfloat16)?;
    let mut at = 0;
    for part in ids.chunks(chunk) {
        let rows = part.len() as i32;
        let part = Array::try_from((part, [1, rows]))?;
        mtp_hidden(model, &part, at, &mut cache)?.eval()?;
        at += rows;
    }
    Ok(cache)
}
