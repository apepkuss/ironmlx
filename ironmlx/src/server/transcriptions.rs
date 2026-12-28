//! OpenAI-compatible multipart audio transcription on the native ASR worker.
use super::api_error::{ApiError, ApiProtocol};
use super::subtitles::{self, SubtitleError, SubtitleFormat};
use axum::{
    body::{to_bytes, Body},
    extract::{FromRequest, Multipart, Request, State},
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use ironmlx_audio::{AudioIo, DecodeLimits};
use ironmlx_runtime::core::{
    alignment_execution::AlignmentRequest,
    asr_execution::{AsrExecutionError, AsrRequest},
    engine_pool::{EnginePoolState, EngineVariant},
    process_memory::global_process_memory_governor,
};
use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
    time::Duration,
};
use tokio::sync::Semaphore;

pub(super) const MAX_ASR_REQUEST_BYTES: usize = 129 * 1024 * 1024;

fn input_slots() -> Arc<Semaphore> {
    static SLOTS: OnceLock<Arc<Semaphore>> = OnceLock::new();
    SLOTS.get_or_init(|| Arc::new(Semaphore::new(5))).clone()
}

pub(super) async fn transcriptions(
    State(pool): State<EnginePoolState>,
    request: Request,
) -> Response {
    transcriptions_with_pool(pool, request).await
}
pub(super) async fn transcriptions_with_pool(pool: EnginePoolState, request: Request) -> Response {
    let request_id = uuid::Uuid::new_v4().to_string();
    let mut response = match execute(pool, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(ApiProtocol::OpenAi),
    };
    response.headers_mut().insert(
        "x-request-id",
        HeaderValue::from_str(&request_id).expect("UUID"),
    );
    response
}
async fn execute(pool: EnginePoolState, request: Request) -> Result<Response, ApiError> {
    let separation_only = request.uri().path() == "/v1/audio/separations";
    let alignment_only = request.uri().path() == "/v1/audio/alignments";
    let diarization_only = request.uri().path() == "/v1/audio/diarizations";
    let mut diarization_options = ironmlx_audio::diarization::Options::default();
    let slot = input_slots().try_acquire_owned().map_err(|_| {
        if separation_only {
            ApiError::service_unavailable(
                "separation_input_queue_full",
                "Audio input queue is full",
            )
        } else {
            ApiError::service_unavailable("asr_input_queue_full", "ASR input queue is full")
        }
    })?;
    let governor = global_process_memory_governor();
    governor.sample_process();
    let input_memory = governor
        .try_reserve(1536 * 1024 * 1024, "Audio input")
        .map_err(|e| {
            ApiError::service_unavailable(
                if separation_only {
                    "separation_memory_unavailable"
                } else {
                    "asr_memory_unavailable"
                },
                e.to_string(),
            )
        })?;
    let job = request
        .extensions()
        .get::<super::audio_files::Job>()
        .cloned();
    let (parts, body) = request.into_parts();
    let bytes = tokio::time::timeout(
        Duration::from_secs(60),
        to_bytes(body, MAX_ASR_REQUEST_BYTES),
    )
    .await
    .map_err(|_| {
        ApiError::from_status(
            StatusCode::REQUEST_TIMEOUT,
            if separation_only {
                "separation_input_timeout"
            } else {
                "asr_input_timeout"
            },
            "Audio upload timed out",
        )
    })?
    .map_err(|_| {
        ApiError::from_status(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request_body_too_large",
            "Audio request exceeds 129 MiB",
        )
    })?;
    let request = Request::from_parts(parts, Body::from(bytes));
    let mut multipart = Multipart::from_request(request, &())
        .await
        .map_err(|e| ApiError::invalid_request("invalid_multipart", e.to_string()))?;
    let mut seen = HashSet::new();
    let mut file = None;
    let mut file_ref = None;
    let mut output = "bytes".to_owned();
    let mut model = None;
    let mut language = None;
    let mut prompt = None;
    let mut format = if separation_only { "wav" } else { "json" }.to_string();
    let mut stems = Vec::new();
    let mut stream = false;
    let mut text = None;
    let mut granularities = HashSet::new();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::invalid_request("invalid_multipart", e.to_string()))?
    {
        let name = field
            .name()
            .ok_or_else(|| {
                ApiError::invalid_request("invalid_multipart", "Multipart field must have a name")
            })?
            .to_string();
        if !(name == "timestamp_granularities[]" || (separation_only && name == "stems[]"))
            && !seen.insert(name.clone())
        {
            return Err(ApiError::invalid_request(
                "duplicate_parameter",
                format!("Duplicate field: {name}"),
            ));
        }
        if name == "file" {
            let data = field
                .bytes()
                .await
                .map_err(|e| ApiError::invalid_request("invalid_audio_input", e.to_string()))?;
            if data.is_empty() || data.len() > 128 * 1024 * 1024 {
                return Err(ApiError::invalid_request(
                    "invalid_audio_input",
                    "Audio file must be nonempty and at most 128 MiB",
                ));
            }
            file = Some(data);
            continue;
        }
        let data = field
            .bytes()
            .await
            .map_err(|e| ApiError::invalid_request("invalid_multipart", e.to_string()))?;
        if data.len() > 16384 {
            return Err(ApiError::invalid_request(
                "invalid_value",
                format!("Field {name} exceeds 16384 bytes"),
            ));
        }
        let value = std::str::from_utf8(&data)
            .map_err(|_| {
                ApiError::invalid_request("invalid_value", format!("Field {name} is not UTF-8"))
            })?
            .to_owned();
        if name == "file_ref" {
            file_ref = Some(value);
            continue;
        }
        if separation_only {
            match name.as_str() {
                "model" => model = Some(value),
                "response_format" => format = value,
                "output" => output = value,
                "stems" | "stems[]" => super::separations::parse_stems(&value, &mut stems)?,
                _ => {
                    return Err(ApiError::invalid_request(
                        "unsupported_parameter",
                        format!("Unsupported separation parameter: {name}"),
                    )
                    .with_param(Some(name)))
                }
            }
            continue;
        }
        match name.as_str() {
            "text" if alignment_only => text = Some(value),
            "timestamp_granularities[]"
                if !alignment_only
                    && !diarization_only
                    && matches!(value.as_str(), "word" | "segment") =>
            {
                granularities.insert(value);
            }
            "model" => model = Some(value),
            "language" => language = Some(value),
            "prompt" if !diarization_only => prompt = Some(value),
            "threshold" | "min_duration" | "merge_gap" | "latency" if diarization_only => {
                let mut options = serde_json::to_value(diarization_options)
                    .map_err(|e| ApiError::internal("diarization_options_failed", e.to_string()))?;
                options[&name] = if name == "latency" {
                    value.into()
                } else {
                    serde_json::from_str(&value).map_err(|_| {
                        ApiError::invalid_request("invalid_value", format!("Invalid {name}"))
                    })?
                };
                diarization_options = serde_json::from_value(options).map_err(|_| {
                    ApiError::invalid_request("invalid_value", format!("Invalid {name}"))
                })?;
            }
            "response_format" => format = value,
            "chunking_strategy" if !alignment_only && !diarization_only && value == "auto" => {}
            "stream" if value == "false" => {}
            "stream" if value == "true" => stream = true,
            "temperature"
                if !alignment_only
                    && !diarization_only
                    && value.parse::<f32>().ok() == Some(0.) => {}
            _ => {
                return Err(ApiError::invalid_request(
                    "unsupported_parameter",
                    format!("Unsupported ASR parameter or value: {name}"),
                )
                .with_param(Some(name)))
            }
        }
    }
    let model = model.filter(|s| !s.trim().is_empty()).ok_or_else(|| {
        ApiError::invalid_request("missing_required_parameter", "model is required")
    })?;
    let destination = super::audio_files::Job::output(job.clone(), &output)?;
    let file = match (file, file_ref) {
        (Some(bytes), None) => bytes,
        (None, Some(name)) => super::audio_files::Job::input(job, name, 128 * 1024 * 1024)
            .await?
            .into(),
        (None, None) => {
            return Err(ApiError::invalid_request(
                "missing_required_parameter",
                "file or file_ref is required",
            ))
        }
        _ => {
            return Err(ApiError::invalid_request(
                "invalid_audio_input",
                "file and file_ref are mutually exclusive",
            ))
        }
    };
    if separation_only {
        return super::separations::execute(
            pool,
            model,
            file,
            stems,
            format,
            destination,
            super::diarizations::InputReservation {
                memory: Arc::new(input_memory),
                slot: Arc::new(slot),
            },
        )
        .await;
    }
    let subtitle_format = match format.as_str() {
        "srt" => Some(SubtitleFormat::Srt),
        "vtt" => Some(SubtitleFormat::Vtt),
        _ => None,
    };
    if !matches!(
        format.as_str(),
        "json" | "text" | "verbose_json" | "srt" | "vtt" | "diarized_json" | "rttm"
    ) || (alignment_only && format != "json" && subtitle_format.is_none())
        || (diarization_only && !matches!(format.as_str(), "json" | "rttm"))
        || (!diarization_only && format == "rttm")
    {
        return Err(ApiError::invalid_request(
            "unsupported_response_format",
            "Transcription supports json, text, verbose_json, srt, vtt and diarized_json; alignment supports json, srt and vtt; diarization supports json and rttm",
        )
        .with_param(Some("response_format".into())));
    }
    if stream && format != "json" {
        return Err(ApiError::invalid_request(
            "unsupported_response_format",
            "Streaming transcription requires response_format=json",
        ));
    }
    if !granularities.is_empty() && format != "verbose_json" {
        return Err(ApiError::invalid_request(
            "invalid_value",
            "timestamp_granularities[] requires response_format=verbose_json",
        ));
    }
    if language.as_ref().is_some_and(|s| s.is_empty()) {
        return Err(ApiError::invalid_request(
            "invalid_value",
            "language must be nonempty",
        ));
    }
    if diarization_only && (language.is_some() || prompt.is_some()) {
        return Err(ApiError::invalid_request(
            "unsupported_parameter",
            "Diarization does not accept language or prompt",
        ));
    }
    diarization_options
        .validate()
        .map_err(|e| ApiError::invalid_request("invalid_value", e.to_string()))?;
    let is_correct_task = if diarization_only {
        pool.is_diarization_model(&model).await
    } else if alignment_only {
        pool.is_alignment_model(&model).await
    } else {
        pool.is_asr_model(&model).await
    }
    .map_err(ApiError::engine_resolution)?;
    if !is_correct_task {
        return Err(ApiError::invalid_request(
            "model_task_mismatch",
            "The selected model does not support this audio task",
        )
        .with_param(Some("model".into())));
    }
    if alignment_only
        && (stream
            || prompt.is_some()
            || text.as_ref().is_none_or(|v| v.trim().is_empty())
            || language.as_ref().is_none_or(|v| v.trim().is_empty()))
    {
        return Err(ApiError::invalid_request(
            "invalid_value",
            "Alignment requires text and language, and does not accept stream or prompt",
        ));
    }
    let settings = if diarization_only {
        ironmlx_runtime::core::asr_execution::AsrSettings {
            max_audio_duration_seconds: 7200,
            max_output_tokens: 1024,
        }
    } else if alignment_only {
        ironmlx_runtime::core::asr_execution::AsrSettings {
            max_audio_duration_seconds: 300,
            max_output_tokens: 1024,
        }
    } else {
        pool.asr_settings(&model)
            .await
            .map_err(|e| ApiError::internal("asr_settings_failed", e.to_string()))?
    };
    // Resolve the fixed dependency before spending GPU time on transcription.
    let needs_alignment =
        format == "verbose_json" || format == "diarized_json" || subtitle_format.is_some();
    if !alignment_only
        && needs_alignment
        && !pool
            .is_alignment_model(FIXED_ALIGNER)
            .await
            .map_err(ApiError::engine_resolution)?
    {
        return Err(ApiError::invalid_request(
            "alignment_model_unavailable",
            "Register the Qwen3-ForcedAligner-0.6B-8bit checkpoint before requesting timestamps",
        ));
    }
    if format == "diarized_json"
        && !pool
            .is_diarization_model(ironmlx_audio::diarization::MODEL_ID)
            .await
            .map_err(ApiError::engine_resolution)?
    {
        return Err(ApiError::invalid_request(
            "missing_diarization_model",
            "Register mlx-community/Nemotron-3-Diarization for diarized transcription",
        ));
    }
    let (pcm, input_memory, slot) = tokio::task::spawn_blocking(move || {
        let limits = DecodeLimits {
            max_duration_seconds: settings.max_audio_duration_seconds,
            max_encoded_bytes: 128 * 1024 * 1024,
            max_pcm_bytes: 512 * 1024 * 1024,
            ..DecodeLimits::default()
        };
        let pcm = ironmlx_audio::io::NativeAudioIo.decode(&file, &limits)?;
        if !diarization_only && pcm.frames()? as u64 * 80 <= u64::from(pcm.format.sample_rate) {
            return Err(ironmlx_audio::AudioError::InvalidInput {
                field: "file",
                reason: "ASR audio must exceed 12.5 ms".into(),
            });
        }
        Ok::<_, ironmlx_audio::AudioError>((pcm, input_memory, slot))
    })
    .await
    .map_err(|e| ApiError::internal("audio_input_failed", e.to_string()))?
    .map_err(|e| ApiError::invalid_request("invalid_audio_input", e.to_string()))?;
    let input_memory = Arc::new(input_memory);
    let slot = Arc::new(slot);
    if diarization_only {
        return super::diarizations::execute(
            pool,
            model,
            pcm,
            diarization_options,
            format,
            stream,
            super::diarizations::InputReservation {
                memory: input_memory,
                slot,
            },
        )
        .await;
    }
    if alignment_only {
        let result = align_audio(
            &pool,
            &model,
            pcm,
            text.unwrap(),
            language.unwrap(),
            input_memory,
            slot,
        )
        .await?;
        return if let Some(format) = subtitle_format {
            subtitle_response(&result.text, &result.words, result.duration, format)
                .map_err(subtitle_error)
        } else {
            Ok(Json(result).into_response())
        };
    }
    let alignment_pcm = needs_alignment.then(|| pcm.clone());
    let (_, lease) = pool
        .resolve_engine(Some(&model))
        .await
        .map_err(ApiError::engine_resolution)?;
    let EngineVariant::Asr(runtime) = lease.engine() else {
        return Err(ApiError::invalid_request(
            "model_task_mismatch",
            "The selected model does not support ASR",
        ));
    };
    let runtime = runtime.clone();
    let (events, receiver) = tokio::sync::mpsc::channel(16);
    let request = AsrRequest {
        pcm,
        language,
        prompt,
        max_tokens: settings.max_output_tokens,
        streaming_context: None,
        progress: stream.then(|| events.clone()),
        input_memory: Some(input_memory.clone()),
        input_slot: Some(slot.clone()),
    };
    if stream {
        let (output, result) = tokio::sync::mpsc::channel::<
            Result<axum::response::sse::Event, std::convert::Infallible>,
        >(16);
        tokio::spawn(async move {
            let mut receiver = receiver;
            let inference = runtime.transcribe(request, lease);
            tokio::pin!(inference);
            loop {
                tokio::select! {
                    biased;
                    _ = output.closed() => break,
                    result = &mut inference => {
                        while let Ok(delta) = receiver.try_recv() {
                            if output.send(Ok(transcript_event("transcript.text.delta", serde_json::json!({"delta":delta})))).await.is_err() { return; }
                        }
                        let event = match result {
                            Ok(result) => transcript_event("transcript.text.done", serde_json::json!({"text":result.text})),
                            Err(error) => transcript_event("error", serde_json::json!({"error":{"message":error.to_string(),"type":"server_error"}})),
                        };
                        let _ = output.send(Ok(event)).await;
                        break;
                    }
                    Some(delta) = receiver.recv() => {
                        if output.send(Ok(transcript_event("transcript.text.delta", serde_json::json!({"delta":delta})))).await.is_err() { break; }
                    }
                }
            }
        });
        return Ok(
            axum::response::Sse::new(tokio_stream::wrappers::ReceiverStream::new(result))
                .keep_alive(axum::response::sse::KeepAlive::default())
                .into_response(),
        );
    }
    let result = runtime
        .transcribe(request, lease)
        .await
        .map_err(execution_error)?;
    drop(runtime);
    if let Some(pcm) = alignment_pcm {
        return timestamped_transcription(
            &pool,
            result,
            pcm,
            TimestampOutput {
                granularities,
                subtitle_format,
                diarized: format == "diarized_json",
            },
            input_memory,
            slot,
        )
        .await;
    }
    Ok(if format == "text" {
        (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            result.text,
        )
            .into_response()
    } else {
        Json(serde_json::json!({"text":result.text})).into_response()
    })
}
pub(super) const FIXED_ALIGNER: &str = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit";

struct TimestampOutput {
    granularities: HashSet<String>,
    subtitle_format: Option<SubtitleFormat>,
    diarized: bool,
}

fn subtitle_response(
    text: &str,
    words: &[ironmlx_audio::qwen3_asr::AlignedWord],
    duration: f64,
    format: SubtitleFormat,
) -> Result<Response, SubtitleError> {
    let body = subtitles::render(text, words, duration, format)?;
    Ok(([(header::CONTENT_TYPE, format.content_type())], body).into_response())
}

fn subtitle_error(error: SubtitleError) -> ApiError {
    match error {
        SubtitleError::UnavailableTiming => ApiError::from_status(
            StatusCode::UNPROCESSABLE_ENTITY,
            "subtitle_timing_unavailable",
            error.to_string(),
        ),
        _ => ApiError::internal("subtitle_output_failed", error.to_string()),
    }
}

async fn align_audio(
    pool: &EnginePoolState,
    model: &str,
    pcm: ironmlx_audio::PcmBuffer,
    text: String,
    language: String,
    input_memory: Arc<ironmlx_runtime::core::process_memory::MemoryReservation>,
    input_slot: Arc<tokio::sync::OwnedSemaphorePermit>,
) -> Result<ironmlx_audio::qwen3_asr::Alignment, ApiError> {
    let (_, lease) = pool
        .resolve_engine(Some(model))
        .await
        .map_err(ApiError::engine_resolution)?;
    let EngineVariant::Alignment(runtime) = lease.engine() else {
        return Err(ApiError::invalid_request(
            "model_task_mismatch",
            "The selected model does not support forced alignment",
        ));
    };
    let runtime = runtime.clone();
    runtime
        .align(
            AlignmentRequest {
                pcm,
                text,
                language,
                input_memory: Some(input_memory),
                input_slot: Some(input_slot),
            },
            lease,
        )
        .await
        .map_err(execution_error)
}

async fn timestamped_transcription(
    pool: &EnginePoolState,
    result: ironmlx_audio::qwen3_asr::Transcription,
    pcm: ironmlx_audio::PcmBuffer,
    output: TimestampOutput,
    input_memory: Arc<ironmlx_runtime::core::process_memory::MemoryReservation>,
    input_slot: Arc<tokio::sync::OwnedSemaphorePermit>,
) -> Result<Response, ApiError> {
    let mut granularities = output.granularities;
    if granularities.is_empty() {
        granularities.insert("segment".into());
    }
    let mut words = Vec::new();
    let mut segments = Vec::new();
    let rate = pcm.format.sample_rate as f64;
    let channels = pcm.format.channels as usize;
    let frames = pcm.samples.len() / channels;
    for segment in &result.segments {
        if segment.text.trim().is_empty() {
            continue;
        }
        let start = ((segment.start * rate).round() as usize).min(frames);
        let end = ((segment.end * rate).round() as usize).min(frames);
        let chunk = ironmlx_audio::PcmBuffer {
            format: pcm.format,
            samples: pcm.samples[start * channels..end * channels].to_vec(),
        };
        let aligned = align_audio(
            pool,
            FIXED_ALIGNER,
            chunk,
            segment.text.clone(),
            segment.language.clone(),
            input_memory.clone(),
            input_slot.clone(),
        )
        .await?;
        if let (Some(first), Some(last)) = (aligned.words.first(), aligned.words.last()) {
            segments.push(serde_json::json!({"id":segments.len(), "start":first.start+segment.start, "end":last.end+segment.start, "text":segment.text}));
        }
        words.extend(aligned.words.into_iter().map(|mut w| {
            w.start += segment.start;
            w.end += segment.start;
            w
        }));
    }
    if output.diarized {
        let turns = super::diarizations::infer(
            pool,
            ironmlx_audio::diarization::MODEL_ID,
            pcm,
            ironmlx_audio::diarization::Options::default(),
            super::diarizations::InputReservation {
                memory: input_memory,
                slot: input_slot,
            },
        )
        .await?;
        return Ok(Json(
            super::diarizations::attribute(&result.text, &words, result.duration, &turns)
                .map_err(|e| ApiError::internal("diarization_attribution_failed", e.to_string()))?,
        )
        .into_response());
    }
    if let Some(format) = output.subtitle_format {
        return subtitle_response(&result.text, &words, result.duration, format)
            .map_err(subtitle_error);
    }
    let mut body = serde_json::json!({"task":"transcribe", "language":result.language, "duration":result.duration, "text":result.text});
    if granularities.contains("word") {
        body["words"] = serde_json::to_value(words)
            .map_err(|e| ApiError::internal("alignment_output_failed", e.to_string()))?;
    }
    if granularities.contains("segment") {
        body["segments"] = segments.into();
    }
    Ok(Json(body).into_response())
}

fn transcript_event(kind: &str, mut value: serde_json::Value) -> axum::response::sse::Event {
    value["type"] = kind.into();
    axum::response::sse::Event::default()
        .event(kind)
        .data(value.to_string())
}

pub(super) fn execution_error(error: AsrExecutionError) -> ApiError {
    match error {
        AsrExecutionError::InvalidInput(message) => {
            ApiError::invalid_request("invalid_value", message)
        }
        AsrExecutionError::QueueFull
        | AsrExecutionError::WorkerStopped
        | AsrExecutionError::Memory(_) => {
            ApiError::service_unavailable("asr_unavailable", error.to_string())
        }
        AsrExecutionError::WrongEngine => {
            ApiError::invalid_request("model_task_mismatch", error.to_string())
        }
        AsrExecutionError::Timeout => ApiError::from_status(
            StatusCode::GATEWAY_TIMEOUT,
            "asr_timeout",
            error.to_string(),
        ),
        AsrExecutionError::Inference(error) => {
            if let Some(audio) = error.downcast_ref::<ironmlx_audio::AudioError>() {
                if matches!(audio, ironmlx_audio::AudioError::InvalidInput { .. }) {
                    return ApiError::invalid_request("invalid_audio_input", error.to_string());
                }
                if matches!(audio, ironmlx_audio::AudioError::GenerationLimitExceeded) {
                    return ApiError::invalid_request("asr_output_limit_exceeded",
                        "ASR output reached this model's configured token budget; increase max_output_tokens");
                }
                if matches!(audio, ironmlx_audio::AudioError::DeadlineExceeded) {
                    return ApiError::from_status(
                        StatusCode::GATEWAY_TIMEOUT,
                        "asr_timeout",
                        error.to_string(),
                    );
                }
            }
            ApiError::internal("asr_inference_failed", format!("{error:#}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn untimed_subtitles_return_an_openai_error_not_a_partial_file() {
        let words = [ironmlx_audio::qwen3_asr::AlignedWord {
            word: "Hello".into(),
            start: 1.,
            end: 1.,
        }];
        let response = subtitle_response("Hello", &words, 2., SubtitleFormat::Vtt)
            .map_err(subtitle_error)
            .unwrap_err()
            .into_response(ApiProtocol::OpenAi);
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(error["error"]["code"], "subtitle_timing_unavailable");
    }
}
