//! The ElevenLabs text-to-speech WebSocket: text comes in as it is written,
//! audio goes out as it is spoken. Every sentence is one audio request, so an
//! idle connection does not occupy the model.
mod join;
mod text;

use super::*;
use axum::extract::{
    ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade},
    Path, Query,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures::{
    stream::{SplitSink, SplitStream},
    SinkExt, StreamExt,
};
use ironmlx_audio::{breeze_tts::BreezeOptions, TtsRequest};
use ironmlx_runtime::core::audio_execution::SpeechPlayback;
use serde_json::{json, Value};
use text::Segment;
use tokio::sync::mpsc;

type Sink = SplitSink<WebSocket, Message>;
type Source = SplitStream<WebSocket>;

const MAX_CONNECTIONS: usize = 16;
const MAX_MESSAGE_BYTES: usize = 64 * 1024;
/// Longer ones are not even read, which leaves no way to report the error.
const MAX_FRAME_BYTES: usize = 1024 * 1024;
/// Sentences read ahead of the one being spoken; the socket is not read
/// further beyond that.
const MAX_WAITING_SEGMENTS: usize = 64;

pub(in crate::server) fn is_stream_input(path: &str) -> bool {
    path.starts_with("/v1/text-to-speech/") && path.ends_with("/stream-input")
}

#[derive(Debug, Deserialize)]
pub(in crate::server) struct Parameters {
    model_id: Option<String>,
    output_format: Option<String>,
    seed: Option<u32>,
    inactivity_timeout: Option<u64>,
    #[serde(default)]
    enable_ssml_parsing: bool,
}

impl Parameters {
    /// The model and the sample rate of the audio to return.
    fn check(&self) -> Result<(String, u32), Box<ApiError>> {
        let invalid = |message: &str| Err(Box::new(invalid(message)));
        let Some(model) = self.model_id.as_ref().filter(|id| !id.trim().is_empty()) else {
            return invalid("model_id must name a local speech model");
        };
        let rate = self
            .output_format
            .as_deref()
            .and_then(|format| format.strip_prefix("pcm_"))
            .and_then(|rate| rate.parse().ok());
        let Some(rate) = rate else {
            return invalid(
                "output_format must be raw PCM at the sample rate of the model, such as pcm_24000",
            );
        };
        if !(1..=180).contains(&self.inactivity_timeout.unwrap_or(20)) {
            return invalid("inactivity_timeout must be from 1 to 180 seconds");
        }
        if self.enable_ssml_parsing {
            return invalid("enable_ssml_parsing is not supported");
        }
        Ok((model.clone(), rate))
    }
}

/// Fields without an effect here, such as `voice_settings`, are ignored.
#[derive(Debug, Deserialize)]
struct ClientMessage {
    text: String,
    #[serde(default)]
    flush: Option<bool>,
    #[serde(default)]
    ironmlx: Option<ModelOptions>,
}

/// What a local model takes in addition to the ElevenLabs settings.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelOptions {
    instructions: Option<String>,
    cfg_scale: Option<f32>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
}

pub(in crate::server) async fn stream_input(
    State(pool): State<EnginePoolState>,
    voices: Extension<super::super::voices::VoiceStore>,
    voice: Path<String>,
    parameters: Result<Query<Parameters>, axum::extract::rejection::QueryRejection>,
    upgrade: WebSocketUpgrade,
) -> Response {
    with_pool(pool, voices, voice, parameters, upgrade)
}

pub(in crate::server) fn with_pool(
    pool: EnginePoolState,
    Extension(voices): Extension<super::super::voices::VoiceStore>,
    Path(voice): Path<String>,
    parameters: Result<Query<Parameters>, axum::extract::rejection::QueryRejection>,
    upgrade: WebSocketUpgrade,
) -> Response {
    static CONNECTIONS: Semaphore = Semaphore::const_new(MAX_CONNECTIONS);
    let checked = parameters
        .map_err(|error| Box::new(invalid(error.body_text())))
        .and_then(|Query(parameters)| Ok((parameters.check()?, parameters)));
    let ((model, sample_rate), parameters) = match checked {
        Ok(checked) => checked,
        Err(error) => return error.into_response(ApiProtocol::OpenAi),
    };
    let Ok(slot) = CONNECTIONS.try_acquire() else {
        return ApiError::service_unavailable(
            "speech_stream_busy",
            "Too many open speech connections",
        )
        .into_response(ApiProtocol::OpenAi);
    };
    let session = Session {
        pool,
        voices,
        voice,
        model,
        sample_rate,
        seed: parameters.seed,
        inactivity: Duration::from_secs(parameters.inactivity_timeout.unwrap_or(20)),
    };
    upgrade
        .max_message_size(MAX_FRAME_BYTES)
        .max_frame_size(MAX_FRAME_BYTES)
        .on_upgrade(move |socket| async move {
            let _slot = slot;
            let (mut sink, mut source) = socket.split();
            // Clients take the closing of the connection for the end of the
            // audio, and any other code than 1000 for an error.
            let close = match session.run(&mut source, &mut sink).await {
                Ok(()) => CloseFrame {
                    code: 1000,
                    reason: "".into(),
                },
                Err(End::Disconnected) => return,
                Err(End::Failed(error)) => {
                    let code = if error.status().is_client_error() {
                        1008
                    } else {
                        1011
                    };
                    tracing::warn!(
                        code = error.code(),
                        message = error.message(),
                        "speech connection failed"
                    );
                    let event = json!({
                        "message": error.message(),
                        "error": error.code(),
                        "code": code,
                    });
                    let _ = send(&mut sink, event).await;
                    CloseFrame {
                        code,
                        reason: close_reason(&error).into(),
                    }
                }
            };
            let closing = async {
                sink.send(Message::Close(Some(close))).await?;
                // Input that is still unread would reset the connection and
                // take the last messages with it.
                while let Some(Ok(_)) = source.next().await {}
                Ok::<_, axum::Error>(())
            };
            let _ = tokio::time::timeout(Duration::from_secs(5), closing).await;
        })
}

enum End {
    Disconnected,
    Failed(Box<ApiError>),
}

impl From<ApiError> for End {
    fn from(error: ApiError) -> Self {
        Self::Failed(Box::new(error))
    }
}
impl From<Box<ApiError>> for End {
    fn from(error: Box<ApiError>) -> Self {
        Self::Failed(error)
    }
}

/// The official client often shows this alone. The protocol allows 123 bytes.
fn close_reason(error: &ApiError) -> String {
    let mut reason = format!("{}: {}", error.code(), error.message());
    while reason.len() > 123 {
        reason.pop();
    }
    reason
}

fn invalid(message: impl Into<String>) -> ApiError {
    ApiError::invalid_request("invalid_speech_stream", message)
}

/// The next message with text, or `None` after `inactivity`.
async fn receive(source: &mut Source, inactivity: Duration) -> Result<Option<ClientMessage>, End> {
    let next = async {
        loop {
            match source.next().await {
                Some(Ok(Message::Text(text))) if text.len() > MAX_MESSAGE_BYTES => {
                    return Err(invalid("a message must not exceed 64 KiB").into())
                }
                Some(Ok(Message::Text(text))) => {
                    return serde_json::from_str(&text)
                        .map_err(|error| invalid(format!("invalid message: {error}")).into())
                }
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(Message::Binary(_))) => {
                    return Err(invalid("messages must be JSON text").into())
                }
                _ => return Err(End::Disconnected),
            }
        }
    };
    match tokio::time::timeout(inactivity, next).await {
        Ok(message) => message.map(Some),
        Err(_) => Ok(None),
    }
}

async fn send(sink: &mut Sink, event: Value) -> Result<(), End> {
    let message = Message::Text(event.to_string());
    match tokio::time::timeout(Duration::from_secs(30), sink.send(message)).await {
        Ok(Ok(())) => Ok(()),
        _ => Err(End::Disconnected),
    }
}

fn audio_event(audio: Option<Vec<u8>>) -> Value {
    json!({
        "isFinal": audio.is_none().then_some(true),
        "audio": audio.map(|bytes| STANDARD.encode(bytes)),
        "normalizedAlignment": null,
        "alignment": null,
    })
}

struct Session {
    pool: EnginePoolState,
    voices: super::super::voices::VoiceStore,
    voice: String,
    model: String,
    sample_rate: u32,
    seed: Option<u32>,
    inactivity: Duration,
}

/// The parts of a request that every sentence shares.
struct Voice {
    reference: PcmBuffer,
    breeze: Option<BreezeOptions>,
}

impl Session {
    async fn run(self, source: &mut Source, sink: &mut Sink) -> Result<(), End> {
        let Some(mut first) = receive(source, self.inactivity).await? else {
            return send(sink, audio_event(None)).await;
        };
        let voice = self
            .prepare(first.ironmlx.take().unwrap_or_default())
            .await?;
        let (tx, rx) = mpsc::channel(MAX_WAITING_SEGMENTS);
        tokio::select! {
            // Audio that is ready goes out before the end of the input counts.
            biased;
            result = self.speak(voice, sink, rx) => result,
            end = read(source, first, self.inactivity, tx) => Err(end),
        }
    }

    /// Check the voice and the settings, and load the model before the first
    /// sentence is complete.
    async fn prepare(&self, options: ModelOptions) -> Result<Voice, End> {
        let request = SpeechRequest {
            model: self.model.clone(),
            input: String::new(),
            ref_audio: None,
            output: None,
            voice: Some(VoiceSelector::Name(self.voice.clone())),
            response_format: "pcm".into(),
            stream: true,
            ref_text: None,
            instructions: options.instructions,
            cfg_scale: options.cfg_scale,
            max_tokens: options.max_tokens,
            temperature: options.temperature,
            top_p: options.top_p,
            top_k: options.top_k,
            seed: None,
        };
        let prepared = prepare(
            self.pool.clone(),
            self.voices.clone(),
            admit()?,
            None,
            move || {
                request.validate_voice()?;
                Ok(request)
            },
        )
        .await?;
        let rate = prepared.runtime.output_format().sample_rate;
        if rate != self.sample_rate {
            return Err(invalid(format!("output_format must be pcm_{rate} for this model")).into());
        }
        Ok(Voice {
            reference: prepared.request.reference,
            breeze: prepared.request.breeze,
        })
    }

    async fn speak(
        &self,
        voice: Voice,
        sink: &mut Sink,
        mut segments: mpsc::Receiver<Segment>,
    ) -> Result<(), End> {
        let playback = SpeechPlayback::begin();
        let mut join = join::Join::new(PcmFormat {
            sample_rate: self.sample_rate,
            channels: 1,
        });
        let mut spoken = 0u64;
        while let Some(segment) = segments.recv().await {
            let mut pause = (spoken > 0).then_some(segment.pause_before_ms);
            let mut output = self.submit(&voice, segment.text, spoken, &playback).await?;
            spoken += 1;
            while let Some(AudioOutput::Chunk(chunk)) =
                output.next().await.map_err(runtime_error)?
            {
                let bytes = join.push(chunk.chunk.pcm, pause.take())?;
                if !bytes.is_empty() {
                    send(sink, audio_event(Some(bytes))).await?;
                }
            }
        }
        let tail = join.finish()?;
        if !tail.is_empty() {
            send(sink, audio_event(Some(tail))).await?;
        }
        send(sink, audio_event(None)).await
    }

    async fn submit(
        &self,
        voice: &Voice,
        text: String,
        index: u64,
        playback: &SpeechPlayback,
    ) -> Result<AudioResponse, End> {
        let (runtime, lease) = resolve(self.pool.clone(), self.model.clone()).await?;
        let samples = voice.reference.samples.len();
        let memory = global_process_memory_governor()
            .try_reserve(samples * 4 + text.len(), "audio input")
            .map_err(|error| runtime_error(error.into()))?;
        let request = TtsRequest {
            breeze: voice.breeze.clone(),
            // The same seed for every sentence would repeat its random numbers.
            seed: self.seed.map(|seed| u64::from(seed) + (index << 32)),
            ..speech_request(text, voice.reference.clone(), true)
        };
        Ok(runtime
            .submit_part(request, memory, lease, playback)
            .await
            .map_err(runtime_error)?)
    }
}

/// Read text until the client ends it, then watch for a disconnect.
async fn read(
    source: &mut Source,
    first: ClientMessage,
    inactivity: Duration,
    segments: mpsc::Sender<Segment>,
) -> End {
    match read_text(source, first, inactivity, segments).await {
        Err(end) => end,
        Ok(()) => loop {
            match source.next().await {
                Some(Ok(message)) if !matches!(message, Message::Close(_)) => {}
                _ => break End::Disconnected,
            }
        },
    }
}

async fn read_text(
    source: &mut Source,
    first: ClientMessage,
    inactivity: Duration,
    segments: mpsc::Sender<Segment>,
) -> Result<(), End> {
    let mut text = text::Text::default();
    let mut message = Some(first);
    let mut last = tokio::time::Instant::now();
    loop {
        let received = message.is_some();
        let (complete, ended) = match message {
            Some(ClientMessage {
                ironmlx: Some(_), ..
            }) => return Err(invalid("ironmlx belongs in the first message").into()),
            Some(ClientMessage { text: delta, .. }) if delta.is_empty() => (text.flush(), true),
            Some(ClientMessage {
                text: delta, flush, ..
            }) => {
                let mut complete = text.append(&delta);
                if flush == Some(true) {
                    complete.extend(text.flush());
                }
                (complete, false)
            }
            // A period without a word after it for a moment ends a sentence.
            None if last.elapsed() < inactivity => (text.commit_stop(), false),
            // Speak what has arrived rather than dropping it.
            None => (text.flush(), true),
        };
        for segment in complete {
            if segments.send(segment).await.is_err() {
                return Err(End::Disconnected);
            }
        }
        if ended {
            return Ok(());
        }
        // Waiting for room above is not the client being silent.
        if received {
            last = tokio::time::Instant::now();
        }
        let left = inactivity.saturating_sub(last.elapsed());
        let wait = if text.pending_stop() {
            left.min(Duration::from_millis(240))
        } else {
            left
        };
        message = receive(source, wait).await?;
    }
}

#[cfg(test)]
mod tests;
