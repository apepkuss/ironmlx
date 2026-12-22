use super::*;
use std::{cell::Cell, path::PathBuf, time::Instant};
fn init() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Ok(root) = std::env::var("MLX_DIR") {
            mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib")).unwrap();
        }
    });
}
struct Control(Cell<bool>);
impl SessionControl for Control {
    fn check(&self) -> crate::Result<()> {
        if self.0.get() {
            Err(AudioError::Cancelled)
        } else {
            Ok(())
        }
    }
}
fn compare(label: &str, actual: &Array, expected: &Array) {
    assert_eq!(actual.shape(), expected.shape(), "{label}");
    let a = actual
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let b = expected
        .astype(Dtype::Float32)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let max = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let mse = a
        .iter()
        .zip(&b)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    let rms = (b.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / b.len() as f64).sqrt();
    eprintln!("{label}: max={max}, rel_rms={}", mse.sqrt() / rms.max(1e-8));
    assert!(a.iter().all(|v| v.is_finite()));
    assert!(
        mse.sqrt() / rms.max(1e-8) < 0.03,
        "{label}: excessive numerical drift"
    );
}
#[test]
fn options_and_reserved_sampling() {
    init();
    let mut o = BreezeOptions::default();
    o.temperature = 0.;
    let mut logits = vec![0f32; 2052];
    logits[2049] = 100.;
    logits[7] = 10.;
    let mut key = mlx::random::key(1).unwrap();
    let a = Array::try_from((logits.as_slice(), [2052])).unwrap();
    assert_eq!(
        sample(
            &a,
            true,
            &o,
            &mut key,
            #[cfg(feature = "breeze-profile")]
            &mut profile::Profile::new().unwrap()
        )
        .unwrap()
        .item::<i32>()
        .unwrap(),
        7
    );
    o.cfg_scale = f32::NAN;
    assert!(o.validate().is_err());
    o = BreezeOptions::default();
    o.max_tokens = 0;
    assert!(o.validate().is_err());
    o = BreezeOptions::default();
    o.instructions = Some(" ".into());
    assert!(o.validate().is_err());
}

#[test]
fn deferred_depth_sampling_preserves_draws_and_rejects_invalid_frames() -> anyhow::Result<()> {
    init();
    let logits = (0..2051)
        .map(|i| ((i % 47) as f32 * 0.17).cos())
        .collect::<Vec<_>>();
    let x = Array::try_from((logits.as_slice(), [2051]))?;
    for (temperature, top_k, top_p) in [(0., 0, 1.), (0.68, 50, 1.), (0.9, 0, 0.8)] {
        let options = BreezeOptions {
            temperature,
            top_k,
            top_p,
            ..Default::default()
        };
        let draw = |input: &Array, key: &mut Array| {
            sample(
                input,
                false,
                &options,
                key,
                #[cfg(feature = "breeze-profile")]
                &mut profile::Profile::new()?,
            )
        };
        let mut eager = mlx::random::key(36)?;
        let mut lazy = mlx::random::key(36)?;
        let mut expected = vec![7];
        let mut ids = vec![Array::try_from((&[7i32][..], []))?];
        for _ in 0..15 {
            expected.push(draw(&x, &mut eager)?.item::<i32>()?);
            ids.push(draw(&x, &mut lazy)?);
        }
        assert_eq!(read_frame(&ids)?, expected);
        assert_eq!(lazy.to_vec::<u32>()?, eager.to_vec::<u32>()?);
        let mut bad = logits.clone();
        bad[2047] = f32::NAN;
        ids[3] = draw(&Array::try_from((bad.as_slice(), [2051]))?, &mut lazy)?;
        assert!(read_frame(&ids)
            .unwrap_err()
            .to_string()
            .contains("non-finite Breeze logits"));
    }
    Ok(())
}
#[test]
fn local_mask_is_bidirectional_and_bounded() {
    init();
    let m = transformer::local_mask(7, 4)
        .unwrap()
        .to_vec::<bool>()
        .unwrap();
    assert!(m[3 * 7 + 2]);
    assert!(!m[3 * 7 + 1]);
    assert!(m[3 * 7 + 5]);
    assert!(!m[3 * 7]);
    assert!(!m[3 * 7 + 6]);
    assert!(m[1]); // future token is visible, unlike causal attention
    assert_eq!(
        split_text(&"好".repeat(1201))
            .iter()
            .map(|s| s.chars().count())
            .collect::<Vec<_>>(),
        [600, 600, 1]
    );
}
#[test]
#[ignore = "requires IRONMLX_BREEZE_SNAPSHOT and IRONMLX_BREEZE_REFERENCE, MLX_ENABLE_TF32=0"]
fn real_network_parity() {
    init();
    let path = PathBuf::from(std::env::var("IRONMLX_BREEZE_SNAPSHOT").unwrap());
    let reference = std::env::var("IRONMLX_BREEZE_REFERENCE").unwrap();
    let (r, _) = mlx::io::load_safetensors(&reference).unwrap();
    let m = BreezeTts::load(&path, 600 * 24000).unwrap();
    let c = Control(Cell::new(false));
    for (label, text, instruction) in [
        ("en", "Hello.", "A clear and calm English narrator."),
        ("zh", "你好。", "一位温柔清晰的中文女声。"),
    ] {
        let ids = m
            .tokenizer
            .encode(format!("[S0]<ins_bos>{instruction}<ins_eos>{text}"), true)
            .unwrap();
        assert_eq!(
            ids.get_ids(),
            r[&format!("{label}.ids")]
                .astype(Dtype::Uint32)
                .unwrap()
                .to_vec::<u32>()
                .unwrap()
        );
        let prompt = m
            .encode_text(&format!("[S0]<ins_bos>{instruction}<ins_eos>{text}"), &c)
            .unwrap();
        compare(
            &format!("{label}.prompt"),
            &prompt,
            &r[&format!("{label}.prompt")],
        );
        let mut cache = m.backbone.cache();
        let h = last(m.backbone.forward(prompt, &mut cache, &c).unwrap()).unwrap();
        compare(
            &format!("{label}.hidden"),
            &h,
            &r[&format!("{label}.hidden")],
        );
        compare(
            &format!("{label}.logits"),
            &m.head.forward(&h).unwrap(),
            &r[&format!("{label}.logits")],
        );
        let frame = r[&format!("{label}.frame")].to_vec::<i32>().unwrap();
        let mut dc = m.depth.cache();
        let depth = |x, cache: &mut Cache| {
            m.depth
                .forward_grouped(x, cache, &c, DEFAULT_DEPTH_GROUP, || {})
        };
        depth(m.depth_proj.forward(&h).unwrap(), &mut dc)
            .unwrap()
            .eval()
            .unwrap();
        for i in 0..15 {
            let ids = Array::try_from((&[frame[i] + i as i32 * 2051][..], [1, 1])).unwrap();
            let x = m
                .depth_proj
                .forward(&m.depth_embed.forward(&ids).unwrap())
                .unwrap();
            let d = depth(x, &mut dc).unwrap();
            let head = m
                .depth_head
                .slice([i as i32, 0, 0], [i as i32 + 1, 1024, 2051])
                .unwrap()
                .reshape([1024, 2051])
                .unwrap();
            let logits = ops::matmul(&d, &head).unwrap().reshape([1, 2051]).unwrap();
            compare(
                &format!("{label}.depth.{i}"),
                &logits,
                &r[&format!("{label}.depth.{i}")],
            );
        }
        let codes = Array::try_from((frame.as_slice(), [1, 1, 16])).unwrap();
        let next = last(
            m.backbone
                .forward(m.audio_embedding(&codes).unwrap(), &mut cache, &c)
                .unwrap(),
        )
        .unwrap();
        compare(
            &format!("{label}.next"),
            &next,
            &r[&format!("{label}.next")],
        );
    }
}
#[test]
#[ignore = "requires IRONMLX_BREEZE_SNAPSHOT; optionally IRONMLX_BREEZE_OUTPUT"]
fn real_synthesis_acceptance() {
    init();
    let path = PathBuf::from(std::env::var("IRONMLX_BREEZE_SNAPSHOT").unwrap());
    let c = Control(Cell::new(false));
    let start = Instant::now();
    let mut model = BreezeTts::load(&path, 600 * 24000).unwrap();
    eprintln!(
        "load {:?} memory {:?}",
        start.elapsed(),
        mlx::memory::snapshot()
    );
    let mut reference = None;
    for (name, text, instructions, cfg) in [
        (
            "design-en",
            "Hello.",
            Some("A clear and calm English narrator."),
            1.,
        ),
        ("design-zh", "你好。", Some("一位温柔清晰的中文女声。"), 4.),
        ("clone", "Welcome.", None, 1.),
        (
            "direction",
            "Good morning.",
            Some("Speak softly and warmly."),
            4.,
        ),
    ] {
        let use_reference = matches!(name, "clone" | "direction");
        let options = BreezeOptions {
            instructions: instructions.map(String::from),
            cfg_scale: cfg,
            ref_text: if use_reference {
                Some("Hello.".into())
            } else {
                None
            },
            ..Default::default()
        };
        let request = TtsRequest {
            text: text.into(),
            reference: if use_reference {
                reference.clone().unwrap()
            } else {
                PcmBuffer {
                    format: PcmFormat {
                        sample_rate: 24000,
                        channels: 1,
                    },
                    samples: vec![],
                }
            },
            language: Language::Auto,
            seed: Some(42),
            output_policy: OutputPolicy::Chunks,
            breeze: Some(options),
        };
        let start = Instant::now();
        let mut session = model.start(request, &c).unwrap();
        let mut samples = Vec::new();
        let mut first = true;
        loop {
            match session.advance().unwrap() {
                TtsStep::Progress => {}
                TtsStep::Audio(chunk) => {
                    if first {
                        eprintln!("{name} first audio {:?}", start.elapsed());
                        first = false;
                    }
                    assert_eq!(chunk.start_frame, samples.len() as u64);
                    samples.extend(chunk.pcm.samples);
                }
                TtsStep::Finished(summary) => {
                    assert_eq!(summary.total_frames, samples.len() as u64);
                    break;
                }
            }
        }
        drop(session);
        assert!(samples.len() > 2400, "{name}: empty/too short");
        assert!(samples.iter().all(|v| v.is_finite()));
        let seconds = samples.len() as f64 / 24000.;
        eprintln!(
            "{name} seconds={seconds:.3} elapsed={:?} RTF={:.3} memory={:?}",
            start.elapsed(),
            start.elapsed().as_secs_f64() / seconds,
            mlx::memory::snapshot()
        );
        let pcm = PcmBuffer {
            format: PcmFormat {
                sample_rate: 24000,
                channels: 1,
            },
            samples,
        };
        if name == "design-en" {
            reference = Some(pcm.clone());
        }
        if let Ok(out) = std::env::var("IRONMLX_BREEZE_OUTPUT") {
            std::fs::create_dir_all(&out).unwrap();
            let mut bytes = Vec::new();
            crate::io::write_wav(&pcm, &mut bytes).unwrap();
            std::fs::write(Path::new(&out).join(format!("{name}.wav")), bytes).unwrap();
        }
    }
    let design_request = |output_policy| TtsRequest {
        text: "Hello.".into(),
        reference: PcmBuffer {
            format: PcmFormat {
                sample_rate: 24000,
                channels: 1,
            },
            samples: Vec::new(),
        },
        language: Language::Auto,
        seed: Some(42),
        output_policy,
        breeze: Some(BreezeOptions {
            instructions: Some("A clear and calm English narrator.".into()),
            ..Default::default()
        }),
    };
    let mut session = model
        .start(design_request(OutputPolicy::Collect), &c)
        .unwrap();
    let mut collected = Vec::new();
    loop {
        match session.advance().unwrap() {
            TtsStep::Audio(chunk) => {
                assert_eq!(chunk.start_frame, collected.len() as u64);
                collected.extend(chunk.pcm.samples);
            }
            TtsStep::Finished(_) => break,
            TtsStep::Progress => {}
        }
    }
    assert!(matches!(
        session.advance(),
        Err(AudioError::InvalidSessionState)
    ));
    drop(session);
    assert_eq!(
        collected,
        reference.unwrap().samples,
        "same seed and collect/chunks must produce identical samples across requests"
    );
    let mut session = model
        .start(design_request(OutputPolicy::Chunks), &c)
        .unwrap();
    assert!(matches!(session.advance().unwrap(), TtsStep::Progress));
    c.0.set(true);
    assert!(matches!(session.advance(), Err(AudioError::Cancelled)));
    assert!(matches!(
        session.advance(),
        Err(AudioError::InvalidSessionState)
    ));
    drop(session);
    let request = TtsRequest {
        text: "Hello".into(),
        reference: PcmBuffer {
            format: PcmFormat {
                sample_rate: 24000,
                channels: 1,
            },
            samples: vec![],
        },
        language: Language::Auto,
        seed: Some(42),
        output_policy: OutputPolicy::Chunks,
        breeze: Some(BreezeOptions {
            instructions: Some("A calm narrator".into()),
            ..Default::default()
        }),
    };
    assert!(matches!(
        model.start(request, &c),
        Err(AudioError::Cancelled)
    ));
}

#[test]
#[ignore = "requires IRONMLX_BREEZE_SNAPSHOT (BF16) and Metal"]
fn real_depth_cfg_parity() -> anyhow::Result<()> {
    init();
    let path = PathBuf::from(std::env::var("IRONMLX_BREEZE_SNAPSHOT")?);
    let model = BreezeTts::load(&path, 600 * 24000)?;
    assert!(model.config.quantization.is_none());
    assert_eq!(mlx::default_device().device_type, mlx::DeviceType::Gpu);
    let c = Control(Cell::new(false));
    let stack = &model.depth;
    let (mut cond, mut uncond, mut paired) = (stack.cache(), stack.cache(), stack.cache());
    let forward =
        |x, cache: &mut Cache| stack.forward_grouped(x, cache, &c, DEFAULT_DEPTH_GROUP, || {});
    // Distinct initial histories, then the same sampled prefix in both rows.
    let hidden = (0..4096)
        .map(|i| (i as f32 * 0.213).sin() + (i as f32 * 0.64).cos())
        .collect::<Vec<_>>();
    let h = Array::try_from((hidden.as_slice(), [2, 1, 2048]))?.astype(Dtype::Bfloat16)?;
    let mut a = model
        .depth_proj
        .forward(&h.slice([0, 0, 0], [1, 1, 2048])?)?;
    let mut b = model
        .depth_proj
        .forward(&h.slice([1, 0, 0], [2, 1, 2048])?)?;
    for pos in 0..16 {
        let pair = forward(ops::concatenate(&[&a, &b], 0)?, &mut paired)?;
        let left = forward(a, &mut cond)?;
        let right = forward(b, &mut uncond)?;
        let exact =
            |label: &str, layer: usize, x: &Array, y: &Array, both: &Array| -> anyhow::Result<()> {
                let expected = ops::concatenate(&[x, y], 0)?;
                assert_eq!(expected.shape(), both.shape());
                let bits = |v: &Array| -> anyhow::Result<Vec<u32>> {
                    Ok(v.astype(Dtype::Float32)?
                        .to_vec::<f32>()?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect())
                };
                let mismatch = bits(&expected)?
                    .into_iter()
                    .zip(bits(both)?)
                    .position(|(l, r)| l != r);
                assert_eq!(mismatch, None, "{label} at position {pos}, layer {layer}");
                Ok(())
            };
        exact("hidden", paired.len(), &left, &right, &pair)?;
        for (i, ((l, r), p)) in cond.iter().zip(&uncond).zip(&paired).enumerate() {
            let (lk, lv) = l.as_ref().unwrap();
            let (rk, rv) = r.as_ref().unwrap();
            let (pk, pv) = p.as_ref().unwrap();
            assert_eq!(pk.shape_at(2), pos + 1);
            exact("key", i, lk, rk, pk)?;
            exact("value", i, lv, rv, pv)?;
        }
        if pos < 15 {
            let id = Array::try_from((&[pos * 2051 + 73][..], [1, 1]))?;
            a = model.depth_proj.forward(&model.depth_embed.forward(&id)?)?;
            b = a.clone();
        } else {
            break;
        }
    }
    Ok(())
}

#[test]
fn cache_keys_distinguish_voice_and_prompt_inputs() {
    let mut pcm = PcmBuffer {
        format: PcmFormat {
            sample_rate: 24000,
            channels: 1,
        },
        samples: vec![0., 0.1, 0., -0.1],
    };
    let key = voice_key(&pcm, "hello");
    assert_ne!(key, voice_key(&pcm, "world"));
    pcm.format.sample_rate = 22050;
    assert_ne!(key, voice_key(&pcm, "hello"));
    pcm.format.sample_rate = 24000;
    pcm.format.channels = 2;
    assert_ne!(key, voice_key(&pcm, "hello"));
    pcm.format.channels = 1;
    pcm.samples[1] += 0.01;
    assert_ne!(key, voice_key(&pcm, "hello"));

    let mut opts = BreezeOptions {
        instructions: Some("calm".into()),
        cfg_scale: 1.6,
        ..Default::default()
    };
    let key = prompt_key("hello", &opts);
    assert_ne!(key, prompt_key("world", &opts));
    opts.temperature = 0.;
    opts.cfg_scale = 2.;
    assert_eq!(key, prompt_key("hello", &opts));
    opts.cfg_scale = 1.;
    assert_ne!(key, prompt_key("hello", &opts));
    opts.cfg_scale = 1.6;
    opts.instructions = Some("soft".into());
    assert_ne!(key, prompt_key("hello", &opts));
}

#[test]
#[ignore = "requires IRONMLX_BREEZE_SNAPSHOT"]
fn cached_voice_switch_and_cancel() -> anyhow::Result<()> {
    init();
    let path = PathBuf::from(std::env::var("IRONMLX_BREEZE_SNAPSHOT")?);
    let mut model = BreezeTts::load(&path, 600 * 24000)?;
    let control = Control(Cell::new(false));
    let request = |level: f32, text: &str| TtsRequest {
        text: text.into(),
        reference: PcmBuffer {
            format: PcmFormat {
                sample_rate: 24000,
                channels: 1,
            },
            samples: (0..24000).map(|i| level * (i as f32 * 0.1).sin()).collect(),
        },
        language: Language::Auto,
        seed: Some(36),
        output_policy: OutputPolicy::Chunks,
        breeze: Some(BreezeOptions {
            instructions: Some("Speak softly.".into()),
            ref_text: Some("Good morning.".into()),
            cfg_scale: 1.6,
            ..Default::default()
        }),
    };
    let first = |model: &mut BreezeTts, level, text: &str| -> anyhow::Result<Vec<u32>> {
        let mut session = model.start(request(level, text), &control)?;
        loop {
            match session.advance()? {
                TtsStep::Progress => {}
                TtsStep::Audio(c) => {
                    return Ok(c.pcm.samples.into_iter().map(f32::to_bits).collect())
                }
                TtsStep::Finished(_) => anyhow::bail!("expected a waveform"),
            }
        }
    };
    let baseline = first(&mut model, 0.2, "Welcome back.")?;
    let voice = model.voice.as_ref().unwrap();
    let key = voice.key;
    let (prompt, state) = voice.prefill.as_ref().unwrap();
    let prompt = *prompt;
    let length = state.cache[0].as_ref().unwrap().0.shape_at(2);
    {
        let mut session = model.start(request(0.2, "Welcome back."), &control)?;
        assert!(matches!(session.advance()?, TtsStep::Progress));
        control.0.set(true);
        assert!(matches!(session.advance(), Err(AudioError::Cancelled)));
        control.0.set(false);
    }
    assert_eq!(first(&mut model, 0.2, "Welcome back.")?, baseline);
    let voice = model.voice.as_ref().unwrap();
    assert_eq!(
        voice.prefill.as_ref().unwrap().1.cache[0]
            .as_ref()
            .unwrap()
            .0
            .shape_at(2),
        length
    );
    first(&mut model, 0.2, "See you later.")?;
    let voice = model.voice.as_ref().unwrap();
    assert_eq!(voice.key, key);
    assert_ne!(voice.prefill.as_ref().unwrap().0, prompt);
    drop(model.start(request(0.3, "Welcome back."), &control)?);
    let voice = model.voice.as_ref().unwrap();
    assert_ne!(voice.key, key);
    assert!(voice.prefill.is_none());
    assert_eq!(first(&mut model, 0.2, "Welcome back.")?, baseline);
    Ok(())
}
