//! Real-weight check that two requests' MTP verification windows, run as one
//! layer-major pass, give each request the bits of its own single-request
//! verification, and leave its cache where that verification leaves it.
use super::load_plan::{Qwen4LoadPlan, Qwen4LoadRequest};
use super::text_model::Qwen4TextModel;
use crate::core::Tokenizer;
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
