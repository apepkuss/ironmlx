//! Opt-in bitwise reference of greedy decode for Qwen3.8 Flash-Next
//! (`qwen4_exp`) and Qwen4 MoE (`qwen4_moe`), so two builds can be shown to
//! produce identical logits on the same prompts. The model is loaded through
//! its own production load plan, so a checkpoint gets its own execution
//! profile.
//!
//! Each case prefills a prompt, then hashes every single-token decode step's
//! float32 logits and greedy token. On Flash-Next every other step also hashes
//! the hidden states its DFlash2 draft taps. The reference is a JSON file under
//! `tests/fixtures/decode_reference/`, named after the checkpoint's
//! `model_type`, or `IRONMLX_FLASH_DECODE_DIGEST_FILE`. A run fails if the file
//! is missing; `IRONMLX_FLASH_DECODE_DIGEST_RECORD=1` writes it instead and
//! refuses to replace an existing one. `IRONMLX_FLASH_PROMPT_FILE` adds a
//! `custom` case.
//!
//! Only steps whose context exceeds the QSA indexer budget build the decode
//! mask; each case reports them as `qsa_mask_steps`.
use ironmlx_lm::{
    core::Tokenizer,
    models::{
        qwen4_exp::{
            config::FlashTextConfig,
            load_plan::{FlashLoadPlan, FlashLoadRequest},
            text_model::{FlashCache, FlashTextModel},
        },
        qwen4_moe::{
            load_plan::{Qwen4LoadPlan, Qwen4LoadRequest},
            text_model::Qwen4TextModel,
        },
    },
};
use mlx::{Array, Dtype};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

const GIB: u64 = 1 << 30;
const PREFILL_CHUNK: usize = 2048;
/// Fixed so the adopted execution profile does not follow the machine's
/// free memory.
const USABLE_BYTES: u64 = 100 * GIB;
const MAX_CACHE_CAP: usize = 8192;
/// The target layers the incoai Flash-Next DFlash2 draft conditions on.
const FLASH_CAPTURE_LAYERS: [usize; 5] = [5, 15, 25, 35, 45];

/// About 6,000 tokens: several prefill chunks and past the QSA budget. The
/// same text as the `long` request of `scripts/greedy-output-reference.py`.
fn long_prompt() -> String {
    let mut text = String::new();
    for i in 0..250u64 {
        text.push_str(&format!(
            "Record {i:04}: warehouse {} holds {} crates of item {}.\n",
            i % 17,
            (i * 7919) % 1000,
            (i * 104729) % 9973
        ));
    }
    text + "\nWhich warehouse holds record 0137, and how many crates does it hold?"
}

/// Each case's prompt tokens: a user message rendered with the checkpoint's
/// own chat template and thinking off, as the server renders it.
fn cases(tokenizer: &Tokenizer) -> Vec<(&'static str, Vec<u32>, usize)> {
    let chat = |text: &str| {
        tokenizer
            .render_and_encode_generation_prompt(
                &[json!({"role": "user", "content": text})],
                Some(&json!({"enable_thinking": false})),
            )
            .unwrap()
    };
    let mut cases = vec![
        ("short", chat("Hello!"), 32),
        ("long", chat(&long_prompt()), 16),
    ];
    if let Ok(path) = std::env::var("IRONMLX_FLASH_PROMPT_FILE") {
        let steps = std::env::var("IRONMLX_FLASH_DECODE_STEPS")
            .map(|value| value.parse::<usize>().unwrap())
            .unwrap_or(32);
        let text = std::fs::read_to_string(path).unwrap();
        cases.push(("custom", tokenizer.encode(&text, false).unwrap(), steps));
    }
    cases
}

/// The forward entry points this reference drives, shared by both models.
trait DecodeModel {
    fn config(&self) -> &FlashTextConfig;
    fn new_cache(&self, cap: i32) -> anyhow::Result<FlashCache>;
    fn prefill(&self, tokens: &[u32], cache: &mut FlashCache) -> anyhow::Result<()>;
    fn decode(
        &self,
        token: u32,
        cache: &mut FlashCache,
        captures: &[usize],
    ) -> anyhow::Result<(Array, Vec<Array>)>;
}

macro_rules! decode_model {
    ($model:ty) => {
        impl DecodeModel for $model {
            fn config(&self) -> &FlashTextConfig {
                &self.config
            }
            fn new_cache(&self, cap: i32) -> anyhow::Result<FlashCache> {
                <$model>::new_cache(self, cap)
            }
            fn prefill(&self, tokens: &[u32], cache: &mut FlashCache) -> anyhow::Result<()> {
                self.forward_hidden_tokens_on(tokens, cache, &[], ().into())?;
                Ok(())
            }
            fn decode(
                &self,
                token: u32,
                cache: &mut FlashCache,
                captures: &[usize],
            ) -> anyhow::Result<(Array, Vec<Array>)> {
                let output = self.forward_tokens_on(&[token], cache, captures, ().into())?;
                Ok((output.logits, output.captures))
            }
        }
    };
}
decode_model!(FlashTextModel);
decode_model!(Qwen4TextModel);

struct CaseResult {
    digest: String,
    tokens: Vec<u32>,
    prompt_tokens: usize,
    mask_steps: usize,
    median_ms: f64,
}

fn decode_case(model: &dyn DecodeModel, tokens: &[u32], steps: usize) -> CaseResult {
    assert!(steps > 4, "at least five decode steps are required");
    assert!(
        tokens.len() + steps < MAX_CACHE_CAP,
        "prompt exceeds the cache cap"
    );
    let config = model.config();
    let capture_layers: &[usize] = if config.model_type == "qwen4_exp_text" {
        &FLASH_CAPTURE_LAYERS
    } else {
        &[]
    };
    let mut cache = model.new_cache((tokens.len() + steps + 32) as i32).unwrap();
    // Every hashed step is a single-token decode: the last prompt token is
    // the first decode input.
    let (head, last) = tokens.split_at(tokens.len() - 1);
    for chunk in head.chunks(PREFILL_CHUNK) {
        model.prefill(chunk, &mut cache).unwrap();
    }
    let vocab = config.vocab_size as usize;
    let picks = config.indexer_budget / config.indexer_compress_ratio;
    let mut hash = Sha256::new();
    let mut feed = last[0];
    let mut generated = Vec::with_capacity(steps);
    let mut millis = Vec::with_capacity(steps);
    let mut mask_steps = 0;
    for step in 0..steps {
        let total = (tokens.len() + step) as i32;
        mask_steps += usize::from(total / config.indexer_compress_ratio > picks);
        let captures: &[usize] = if step % 2 == 1 { capture_layers } else { &[] };
        let started = Instant::now();
        let (logits, output_captures) = model.decode(feed, &mut cache, captures).unwrap();
        // Timing covers plain decode steps only, after warm-up.
        if captures.is_empty() && step >= 4 {
            millis.push(started.elapsed().as_secs_f64() * 1e3);
        }
        assert_eq!(output_captures.len(), captures.len());
        for capture in &output_captures {
            for value in capture
                .astype(Dtype::Float32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
            {
                hash.update(value.to_bits().to_le_bytes());
            }
        }
        let logits = logits
            .astype(Dtype::Float32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let row = &logits[logits.len() - vocab..];
        let mut best = 0usize;
        for (index, &value) in row.iter().enumerate() {
            hash.update(value.to_bits().to_le_bytes());
            if value > row[best] {
                best = index;
            }
        }
        feed = best as u32;
        generated.push(feed);
        hash.update(feed.to_le_bytes());
    }
    millis.sort_by(f64::total_cmp);
    CaseResult {
        digest: hash
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        tokens: generated,
        prompt_tokens: tokens.len(),
        mask_steps,
        median_ms: millis[millis.len() / 2],
    }
}

fn command_output(program: &str, args: &[&str]) -> String {
    Command::new(program)
        .args(args)
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .unwrap_or_default()
}

#[test]
#[ignore = "requires IRONMLX_FLASH_SNAPSHOT, M5 Max and at least 128 GiB RAM"]
fn real_flash_resident_decode_digest() {
    let snapshot =
        PathBuf::from(std::env::var("IRONMLX_FLASH_SNAPSHOT").expect("snapshot required"));
    let root: Value =
        serde_json::from_reader(std::fs::File::open(snapshot.join("config.json")).unwrap())
            .unwrap();
    let model_type = root["model_type"].as_str().unwrap().to_owned();
    let reference_file = std::env::var("IRONMLX_FLASH_DECODE_DIGEST_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/decode_reference")
                .join(format!("{model_type}.json"))
        });
    let record = std::env::var("IRONMLX_FLASH_DECODE_DIGEST_RECORD").as_deref() == Ok("1");
    let display = reference_file.display();
    match (record, reference_file.exists()) {
        (true, true) => panic!("{display} exists; record mode never replaces a reference"),
        (false, false) => {
            panic!("{display} is missing; record it with IRONMLX_FLASH_DECODE_DIGEST_RECORD=1")
        }
        _ => {}
    }
    let tokenizer = Tokenizer::from_model_dir(&snapshot).unwrap();

    mlx::memory::set_cache_limit(512 * 1024 * 1024);
    mlx::memory::set_wired_limit(96usize << 30).unwrap();
    let model: Box<dyn DecodeModel> = if model_type == "qwen4_moe" {
        let request = Qwen4LoadRequest::new(USABLE_BYTES, 1, MAX_CACHE_CAP, PREFILL_CHUNK, 0)
            .with_environment()
            .unwrap();
        let plan = Qwen4LoadPlan::inspect(&snapshot, &request).unwrap();
        let loader = plan.open_loader(&snapshot).unwrap();
        Box::new(
            plan.build_model(
                &loader,
                ironmlx_lm::core::residency::ResidentWeightsMode::Auto,
            )
            .unwrap(),
        )
    } else {
        let request = FlashLoadRequest::new(USABLE_BYTES, 1, MAX_CACHE_CAP, PREFILL_CHUNK, 0)
            .with_environment()
            .unwrap();
        let plan = FlashLoadPlan::inspect(&snapshot, &request).unwrap();
        let loader = plan.open_loader(&snapshot).unwrap();
        Box::new(
            plan.build_model(
                &loader,
                ironmlx_lm::core::residency::ResidentWeightsMode::Auto,
            )
            .unwrap(),
        )
    };

    let mut results = serde_json::Map::new();
    for (name, tokens, steps) in cases(&tokenizer) {
        assert!(!tokens.is_empty(), "{name} prompt must not be empty");
        let result = decode_case(model.as_ref(), &tokens, steps);
        println!(
            "case={name} decode_digest={} prompt_tokens={} steps={steps} qsa_mask_steps={} decode_ms_median={:.3}",
            result.digest, result.prompt_tokens, result.mask_steps, result.median_ms
        );
        results.insert(
            name.to_owned(),
            json!({
                "prompt_tokens": result.prompt_tokens,
                "steps": steps,
                "qsa_mask_steps": result.mask_steps,
                "digest": result.digest,
                "tokens": result.tokens,
            }),
        );
    }

    if record {
        let reference = json!({
            "snapshot": snapshot.file_name().and_then(|name| name.to_str()),
            "model_type": model_type,
            "usable_bytes": USABLE_BYTES,
            "max_cache_cap": MAX_CACHE_CAP,
            "recorded": {
                "commit": command_output("git", &["-C", env!("CARGO_MANIFEST_DIR"), "rev-parse", "HEAD"]),
                "chip": command_output("sysctl", &["-n", "machdep.cpu.brand_string"]),
            },
            "cases": results,
        });
        std::fs::create_dir_all(reference_file.parent().unwrap()).unwrap();
        std::fs::write(
            &reference_file,
            serde_json::to_string_pretty(&reference).unwrap() + "\n",
        )
        .unwrap();
        return;
    }
    let reference: Value =
        serde_json::from_reader(std::fs::File::open(&reference_file).unwrap()).unwrap();
    let expected = reference["cases"].as_object().unwrap();
    let mut differences = Vec::new();
    for (name, actual) in &results {
        let Some(expected) = expected.get(name) else {
            differences.push(format!("{name}: not in the reference"));
            continue;
        };
        if expected["digest"] == actual["digest"] {
            continue;
        }
        let (want, got) = (
            expected["tokens"].as_array().unwrap(),
            actual["tokens"].as_array().unwrap(),
        );
        let first = want.iter().zip(got).position(|(a, b)| a != b);
        differences.push(match first {
            Some(step) => format!("{name}: greedy token differs from step {step}"),
            None => format!("{name}: same tokens, different logits"),
        });
    }
    assert!(
        differences.is_empty(),
        "decode differs from {display}: {differences:?}"
    );
}
