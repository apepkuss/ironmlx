//! A tiny random Muse Glimmer and the checkpoint's chat template against the
//! official `transformers` implementation (see `fixtures/muse_glimmer`).
use anyhow::Result;
use ironmlx_lm::{
    core::{
        chat_template::{ChatTemplate, ChatTemplateSpecialTokens},
        vision::DenseVlMethods,
        Loader, Model,
    },
    models::MuseGlimmerModel,
};
use mlx::{ops::indexing::slice, Array, Dtype};
use std::path::PathBuf;

const VOCAB: i32 = 97;
const TOKENS: i32 = 20;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/muse_glimmer")
}

fn close(name: &str, a: &Array, b: &Array, tolerance: f32) -> Result<()> {
    assert_eq!(a.shape(), b.shape(), "{name}");
    let diff = a.try_sub(b)?.abs()?;
    // `max` can skip a NaN; the sum cannot.
    let sum = diff.sum(mlx::ops::All, false)?.item::<f32>()?;
    let max = diff.max(mlx::ops::All, false)?.item::<f32>()?;
    assert!(
        sum.is_finite() && max < tolerance,
        "{name}: max error {max}"
    );
    Ok(())
}

#[test]
#[serial_test::serial]
fn text_and_vision_match_the_official_implementation() -> Result<()> {
    // Full-precision matrix products, as the server runs with.
    std::env::set_var("MLX_ENABLE_TF32", "0");
    if let Ok(root) = std::env::var("MLX_DIR") {
        mlx::metal::set_metallib_path(&format!("{root}/lib/mlx.metallib"))?;
    }
    let root = fixture();
    let model = MuseGlimmerModel::from_loader(&Loader::open_multimodal(&root)?)?;
    let (reference, _) =
        mlx::io::load_safetensors(root.join("reference.safetensors").to_str().unwrap())?;
    let ids = reference["ids"].reshape((1, TOKENS))?;
    let want = &reference["logits"];
    let run = |caches: &mut Vec<_>, from: i32, to: i32| -> Result<Array> {
        let part = slice(&ids, [0, from], [1, to])?;
        let hidden =
            model.forward_text_hidden(&part, &part, None, None, Some(caches), ().into())?;
        model.project_hidden_on(&hidden, ().into())
    };
    let expected = |from: i32, to: i32| slice(want, [0, from, 0], [1, to, VOCAB]);

    let mut caches = model.make_cache(1, 32, model.cache_dtype())?;
    close("one pass", &run(&mut caches, 0, TOKENS)?, want, 2e-4)?;

    // Chunks that start inside, across and past the eight-token window, then
    // single steps.
    let mut caches = model.make_cache(1, 32, model.cache_dtype())?;
    for (from, to) in [(0, 5), (5, 14), (14, 17), (17, 18), (18, 19), (19, 20)] {
        let got = run(&mut caches, from, to)?;
        close(&format!("{from}..{to}"), &got, &expected(from, to)?, 2e-4)?;
    }

    // Right-padded rows give each row's own last logits, and keep doing so in
    // the step after, whatever the lengths of their neighbours.
    let lens = [TOKENS - 1, 3, 11];
    let padded: Vec<i32> = lens
        .iter()
        .flat_map(|len| (0..TOKENS - 1).map(move |i| if i < *len { i * 7 % VOCAB } else { 0 }))
        .collect();
    let batch: Array = (padded.as_slice(), &[3, TOKENS - 1][..]).try_into()?;
    let mut caches = model.make_cache(3, 32, model.cache_dtype())?;
    let prefill = model.batched_prefill(
        &batch,
        &batch,
        &batch,
        &batch,
        &lens,
        Some(&mut caches),
        ().into(),
    )?;
    let next: Vec<i32> = lens.iter().map(|len| len * 7 % VOCAB).collect();
    let next: Array = (next.as_slice(), &[3, 1][..]).try_into()?;
    let step = model.forward_on(&next, &next, None, None, Some(&mut caches), ().into())?;
    for (row, len) in (0..).zip(lens) {
        for (got, at) in [(&prefill, len - 1), (&step, len)] {
            close(
                &format!("row {row} position {at}"),
                &slice(got, [row, 0, 0], [row + 1, 1, VOCAB])?,
                &expected(at, at + 1)?,
                2e-4,
            )?;
        }
    }

    // 6 x 10 patches: larger than the 4 x 4 attention window and the
    // position table, and not square.
    let vision =
        model.compute_vision_embeds(&[reference["pixels"].clone()], &[(1, 6, 10)], ().into())?;
    close(
        "vision",
        &vision.astype(Dtype::Float32)?,
        &reference["vision"],
        2e-4,
    )
}

#[test]
fn chat_template_renders_as_the_official_tokenizer_does() -> Result<()> {
    let template = ChatTemplate::new_with_special_tokens(
        include_str!("fixtures/muse_glimmer/chat_template.jinja"),
        ChatTemplateSpecialTokens {
            bos_token: Some("<|begin_of_text|>".into()),
            ..Default::default()
        },
    )?;
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/muse_glimmer/template_cases.json"))?;
    for case in cases.as_array().unwrap() {
        let rendered = template.render_serializable(
            case["messages"].as_array().unwrap(),
            true,
            Some(&case["kwargs"]),
        )?;
        assert_eq!(rendered, case["text"].as_str().unwrap(), "{}", case["name"]);
    }
    Ok(())
}
