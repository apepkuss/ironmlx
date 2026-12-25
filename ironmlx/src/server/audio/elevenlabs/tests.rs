use super::*;

fn parts(deltas: &[&str]) -> Vec<(String, u16)> {
    let mut buffer = text::Text::default();
    let mut result: Vec<_> = deltas.iter().flat_map(|s| buffer.append(s)).collect();
    result.extend(buffer.flush());
    result
        .into_iter()
        .map(|s| (s.text, s.pause_before_ms))
        .collect()
}

#[test]
fn boundaries_are_independent_of_transport_chunks() {
    let s = "CA8321 在 10:40 起飞。上海气温 12.5 度。\nDr. Lee paid $1,000.50. Ready?";
    let pieces: Vec<_> = s
        .char_indices()
        .map(|(i, c)| &s[i..i + c.len_utf8()])
        .collect();
    let expected = vec![
        ("CA8321 在 10:40 起飞。".into(), 0),
        ("上海气温 12.5 度。".into(), 180),
        ("Dr. Lee paid $1,000.50.".into(), 260),
        ("Ready?".into(), 180),
    ];
    assert_eq!(parts(&[s]), expected);
    assert_eq!(parts(&pieces), expected);
    let sentence = "最早一班是国航 C A 八三二一，上午十点四十分起飞，下午一点到达。";
    assert_eq!(parts(&[sentence]), vec![(sentence.into(), 0)]);
    let mut b = text::Text::default();
    assert!(b.append("5.").is_empty());
    assert!(!b.pending_stop());
    b.append("7 degrees.");
    assert!(b.pending_stop());
    assert_eq!(b.commit_stop()[0].text, "5.7 degrees.");
}

#[test]
fn spaces_that_end_messages_do_not_split_chinese() {
    assert_eq!(
        parts(&[" ", "今天 ", "上海 ", "， ", "多云 ", " ", "。 "]),
        vec![("今天上海，多云。".into(), 0)]
    );
    assert_eq!(
        parts(&["東京 ", "は ", "晴れ ", "です ", "。 "]),
        vec![("東京は晴れです。".into(), 0)]
    );
    assert_eq!(
        parts(&["Hello ", "there. ", "上海 12 度。"]),
        vec![("Hello there.".into(), 0), ("上海 12 度。".into(), 180)]
    );
}

#[test]
fn flush_ends_a_segment_and_marks_without_sound_are_skipped() {
    let mut b = text::Text::default();
    assert!(b.append("上海").is_empty());
    assert_eq!(b.flush()[0].text, "上海");
    assert!(b.flush().is_empty());
    assert_eq!(b.append("下雨。")[0].pause_before_ms, 110);
    assert!(b.append("**\n😊\n---\n").is_empty());
}

fn parameters(query: &str) -> Result<(String, u32), String> {
    let uri = format!("/x?{query}").parse().unwrap();
    let Query(parameters) =
        Query::<Parameters>::try_from_uri(&uri).map_err(|error| error.body_text())?;
    parameters
        .check()
        .map_err(|error| error.message().to_owned())
}

#[test]
fn parameters_name_a_model_and_raw_pcm() {
    assert_eq!(
        parameters("model_id=m&output_format=pcm_24000&auto_mode=true&language_code=zh"),
        Ok(("m".into(), 24000))
    );
    for (query, expected) in [
        ("output_format=pcm_24000", "model_id"),
        ("model_id=m", "output_format"),
        ("model_id=m&output_format=mp3_44100_128", "output_format"),
        (
            "model_id=m&output_format=pcm_24000&seed=-1",
            "invalid digit",
        ),
        (
            "model_id=m&output_format=pcm_24000&inactivity_timeout=181",
            "inactivity_timeout",
        ),
        (
            "model_id=m&output_format=pcm_24000&enable_ssml_parsing=true",
            "ssml",
        ),
    ] {
        let error = parameters(query).unwrap_err();
        assert!(error.contains(expected), "{query}: {error}");
    }
}

#[test]
fn close_reasons_explain_the_error_and_fit_the_protocol() {
    assert_eq!(
        close_reason(&invalid("no")),
        "invalid_speech_stream: no".to_owned()
    );
    let long = close_reason(&invalid("声音".repeat(100)));
    assert!((121..=123).contains(&long.len()), "{}", long.len());
}

#[test]
fn messages_of_official_clients_are_understood() {
    let first: ClientMessage = serde_json::from_value(json!({
        "text": " ",
        "try_trigger_generation": true,
        "voice_settings": null,
        "generation_config": {"chunk_length_schedule": [50]},
    }))
    .unwrap();
    assert!(first.text == " " && first.flush.is_none() && first.ironmlx.is_none());
    let options = json!({"text": " ", "ironmlx": {"instructions": "calm", "cfg_scale": 1.6}});
    assert!(serde_json::from_value::<ClientMessage>(options).is_ok());
    let typo = json!({"text": " ", "ironmlx": {"instruction": "calm"}});
    assert!(serde_json::from_value::<ClientMessage>(typo).is_err());
    assert!(serde_json::from_value::<ClientMessage>(json!({"flush": true})).is_err());

    assert_eq!(audio_event(Some(vec![1, 2]))["audio"], "AQI=");
    assert!(audio_event(Some(vec![1, 2]))["isFinal"].is_null());
    assert!(audio_event(None)["audio"].is_null());
    assert_eq!(audio_event(None)["isFinal"], true);
}

#[test]
fn join_preserves_unbroken_audio_and_accounts_for_model_silence() {
    let format = PcmFormat {
        sample_rate: 24000,
        channels: 1,
    };
    let pcm = |samples| PcmBuffer { format, samples };
    let mut join = join::Join::new(format);
    let mut actual = join.push(pcm(vec![0.25; 1920]), None).unwrap();
    actual.extend(join.push(pcm(vec![-0.25; 1920]), None).unwrap());
    actual.extend(join.finish().unwrap());
    let mut expected = vec![];
    for x in [0.25, -0.25] {
        write_pcm_s16le(&pcm(vec![x; 1920]), &mut expected).unwrap();
    }
    assert_eq!(actual, expected);

    let mut join = join::Join::new(format);
    let mut a = vec![0.3; 7680];
    a[7200..].fill(0.);
    let mut b = vec![-0.3; 7680];
    b[..240].fill(0.);
    let mut bytes = join.push(pcm(a), None).unwrap().len();
    bytes += join.push(pcm(b), Some(180)).unwrap().len();
    bytes += join.finish().unwrap().len();
    assert_eq!(bytes / 2, 15360 + 180 * 24 - 480 - 240);
}
