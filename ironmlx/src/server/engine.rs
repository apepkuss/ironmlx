//! HTTP adapters over the native model pool.
use super::{anthropic, api_transport::ApiJson, diffusion_gemma, images, openai, responses};
use ironmlx_runtime::core::engine_pool::*;

use crate::Result;
use axum::{
    body::{Body, HttpBody},
    extract::{Extension, Multipart, Path, State},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use tokio_stream::StreamExt;

/// Server composition of network settings and transport-independent runtime options.
#[derive(Debug, Clone)]
pub struct EnginePoolRuntimeConfig {
    pub network: super::security::ServerNetworkConfig,
    pub options: EngineRuntimeOptions,
    pub voice_profile_dir: std::path::PathBuf,
}

pub(crate) trait EngineRoutedRequest {
    fn model(&self) -> Option<&str>;
    fn set_model(&mut self, model: String);
}

impl EngineRoutedRequest for openai::ChatRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

impl EngineRoutedRequest for responses::ResponsesRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

impl EngineRoutedRequest for anthropic::MessagesRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

impl EngineRoutedRequest for images::ImagesGenerationRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

impl EngineRoutedRequest for images::ImagesEditRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

/// Each call takes the lease and keeps it for as long as the reply runs
/// (`hold_while_streaming`).
pub(crate) trait EngineLeaseHttpAdapter {
    async fn openai_chat_completions(self, req: openai::ChatRequest) -> Response;
    async fn openai_responses(self, req: responses::ResponsesRequest) -> Response;
    async fn openai_images_generations(self, req: images::ImagesGenerationRequest) -> Response;
    async fn openai_images_edits(self, req: images::ImagesEditRequest) -> Response;
    async fn anthropic_messages(self, req: anthropic::MessagesRequest) -> Response;
}
impl EngineLeaseHttpAdapter for EngineLease {
    async fn openai_chat_completions(self, req: openai::ChatRequest) -> Response {
        let response = self.engine().openai_chat_completions(req).await;
        hold_while_streaming(self, response)
    }

    async fn openai_responses(self, req: responses::ResponsesRequest) -> Response {
        let response = self.engine().openai_responses(req).await;
        hold_while_streaming(self, response)
    }

    async fn openai_images_generations(self, req: images::ImagesGenerationRequest) -> Response {
        let response = self.engine().openai_images_generations(req).await;
        hold_while_streaming(self, response)
    }

    async fn openai_images_edits(self, req: images::ImagesEditRequest) -> Response {
        let response = self.engine().openai_images_edits(req).await;
        hold_while_streaming(self, response)
    }

    async fn anthropic_messages(self, req: anthropic::MessagesRequest) -> Response {
        let response = self.engine().anthropic_messages(req).await;
        hold_while_streaming(self, response)
    }
}

/// A streamed reply is still being generated after its handler has returned.
/// Its body keeps `guard`, the request's engine lease, until the stream ends
/// or the client goes away; otherwise the model counts as idle while it is
/// working and can be unloaded under the request. A reply whose length is
/// known is complete already and gives the lease back at once.
fn hold_while_streaming<G: Send + 'static>(guard: G, response: Response) -> Response {
    if response.body().size_hint().exact().is_some() {
        return response;
    }
    let (parts, body) = response.into_parts();
    let chunks = body.into_data_stream().map(move |chunk| {
        let _held = &guard;
        chunk
    });
    Response::from_parts(parts, Body::from_stream(chunks))
}

pub(crate) fn apply_default_output_budget(
    request: &mut responses::ResponsesRequest,
    default: Option<usize>,
) {
    if request.max_output_tokens.is_none() {
        request.max_output_tokens = default;
    }
}

pub(crate) trait EngineVariantHttpAdapter {
    async fn openai_chat_completions(&self, req: openai::ChatRequest) -> Response;
    async fn openai_responses(&self, req: responses::ResponsesRequest) -> Response;
    async fn openai_images_generations(&self, req: images::ImagesGenerationRequest) -> Response;
    async fn openai_images_edits(&self, req: images::ImagesEditRequest) -> Response;
    async fn anthropic_messages(&self, req: anthropic::MessagesRequest) -> Response;
}
impl EngineVariantHttpAdapter for EngineVariant {
    async fn openai_chat_completions(&self, req: openai::ChatRequest) -> Response {
        match self {
            Self::Asr(_)
            | Self::Alignment(_)
            | Self::Separation(_)
            | Self::Diarization(_)
            | Self::Audio(_)
            | Self::Decision(_)
            | Self::QwenImage(_)
            | Self::Embedding(_) => {
                super::audio::task_mismatch(super::api_error::ApiProtocol::OpenAi)
            }
            Self::Qwen35(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::Qwen35Moe(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::Qwen36Moe(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::Qwen38FlashNext(state) => {
                openai::chat_completions_with_state(state.clone(), req).await
            }
            Self::Qwen4Moe(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::Gemma4(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::Gemma4Drafter(state) => {
                openai::chat_completions_with_gemma4_drafter_state(state.as_ref().clone(), req)
                    .await
            }
            Self::Glm4MoeLite(state) => {
                openai::chat_completions_with_state(state.clone(), req).await
            }
            Self::Llama(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::Inkling2(state) => openai::chat_completions_with_state(state.clone(), req).await,
            Self::MuseGlimmer(state) => {
                openai::chat_completions_with_state(state.clone(), req).await
            }
            Self::MiniCpmV46(state) => {
                openai::chat_completions_with_state(state.clone(), req).await
            }
            Self::DiffusionGemma(state) => {
                diffusion_gemma::openai_chat_completions_with_state(state.clone(), req).await
            }
            // The runtime's test-only engine serves no requests.
            #[allow(unreachable_patterns)]
            _ => super::audio::task_mismatch(super::api_error::ApiProtocol::OpenAi),
        }
    }

    async fn openai_responses(&self, req: responses::ResponsesRequest) -> Response {
        match self {
            Self::Asr(_)
            | Self::Alignment(_)
            | Self::Separation(_)
            | Self::Diarization(_)
            | Self::Audio(_)
            | Self::Decision(_)
            | Self::QwenImage(_)
            | Self::Embedding(_) => {
                super::audio::task_mismatch(super::api_error::ApiProtocol::OpenAi)
            }
            Self::Qwen35(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Qwen35Moe(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Qwen36Moe(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Qwen38FlashNext(state) => {
                responses::responses_with_state(state.clone(), req).await
            }
            Self::Qwen4Moe(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Gemma4(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Gemma4Drafter(state) => {
                responses::responses_with_state(state.base.clone(), req).await
            }
            Self::Glm4MoeLite(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Llama(state) => responses::responses_with_state(state.clone(), req).await,
            Self::Inkling2(state) => responses::responses_with_state(state.clone(), req).await,
            Self::MuseGlimmer(state) => responses::responses_with_state(state.clone(), req).await,
            Self::MiniCpmV46(state) => responses::responses_with_state(state.clone(), req).await,
            Self::DiffusionGemma(state) => {
                diffusion_gemma::openai_responses_with_state(state.clone(), req).await
            }
            // The runtime's test-only engine serves no requests.
            #[allow(unreachable_patterns)]
            _ => super::audio::task_mismatch(super::api_error::ApiProtocol::OpenAi),
        }
    }

    async fn openai_images_generations(&self, req: images::ImagesGenerationRequest) -> Response {
        match self {
            Self::QwenImage(state) => images::generate_with_state(state.clone(), req).await,
            _ => super::audio::task_mismatch(super::api_error::ApiProtocol::OpenAi),
        }
    }

    async fn openai_images_edits(&self, req: images::ImagesEditRequest) -> Response {
        match self {
            Self::QwenImage(state) => images::edit_with_state(state.clone(), req).await,
            _ => super::audio::task_mismatch(super::api_error::ApiProtocol::OpenAi),
        }
    }

    async fn anthropic_messages(&self, req: anthropic::MessagesRequest) -> Response {
        match self {
            Self::Asr(_)
            | Self::Alignment(_)
            | Self::Separation(_)
            | Self::Diarization(_)
            | Self::Audio(_)
            | Self::Decision(_)
            | Self::QwenImage(_)
            | Self::Embedding(_) => {
                super::audio::task_mismatch(super::api_error::ApiProtocol::Anthropic)
            }
            Self::Qwen35(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Qwen35Moe(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Qwen36Moe(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Qwen38FlashNext(state) => {
                anthropic::messages_with_state(state.clone(), req).await
            }
            Self::Qwen4Moe(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Gemma4(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Gemma4Drafter(state) => {
                anthropic::messages_with_gemma4_drafter_state(state.as_ref().clone(), req).await
            }
            Self::Glm4MoeLite(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Llama(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::Inkling2(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::MuseGlimmer(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::MiniCpmV46(state) => anthropic::messages_with_state(state.clone(), req).await,
            Self::DiffusionGemma(state) => {
                diffusion_gemma::anthropic_messages_with_state(state.clone(), req).await
            }
            // The runtime's test-only engine serves no requests.
            #[allow(unreachable_patterns)]
            _ => super::audio::task_mismatch(super::api_error::ApiProtocol::Anthropic),
        }
    }
}
pub(crate) trait EnginePoolHttpAdapter {
    async fn resolve_request_engine<R>(&self, request: &mut R) -> Result<EngineLease>
    where
        R: EngineRoutedRequest;
    async fn app_openai_chat_completions(&self, req: openai::ChatRequest) -> Result<Response>;
    async fn app_openai_responses(&self, req: responses::ResponsesRequest) -> Result<Response>;
    async fn app_openai_images_generations(
        &self,
        req: images::ImagesGenerationRequest,
    ) -> Result<Response>;
    async fn app_openai_images_edits(&self, req: images::ImagesEditRequest) -> Result<Response>;
    async fn app_anthropic_messages(&self, req: anthropic::MessagesRequest) -> Result<Response>;
    async fn model_list(&self) -> OpenAiModelList;
}
impl EnginePoolHttpAdapter for EnginePoolState {
    async fn resolve_request_engine<R>(&self, request: &mut R) -> Result<EngineLease>
    where
        R: EngineRoutedRequest,
    {
        let requested = request
            .model()
            .filter(|model| !model.is_empty())
            .map(str::to_owned);
        if self.is_audio_model(requested.as_deref()).await?
            || self.is_decision_model(requested.as_deref()).await?
        {
            return Err(super::audio::ModelTaskMismatch.into());
        }
        let (model_id, engine) = self.resolve_engine(requested.as_deref()).await?;
        if requested.is_none() {
            request.set_model(model_id);
        }
        Ok(engine)
    }

    async fn app_openai_chat_completions(&self, mut req: openai::ChatRequest) -> Result<Response> {
        let engine = self.resolve_request_engine(&mut req).await?;
        req.apply_default_output_budget(engine.default_max_output_tokens());
        Ok(engine.openai_chat_completions(req).await)
    }

    async fn app_openai_responses(&self, mut req: responses::ResponsesRequest) -> Result<Response> {
        let engine = self.resolve_request_engine(&mut req).await?;
        apply_default_output_budget(&mut req, engine.default_max_output_tokens());
        Ok(engine.openai_responses(req).await)
    }

    async fn app_openai_images_generations(
        &self,
        mut req: images::ImagesGenerationRequest,
    ) -> Result<Response> {
        let engine = self.resolve_request_engine(&mut req).await?;
        Ok(engine.openai_images_generations(req).await)
    }

    async fn app_openai_images_edits(
        &self,
        mut req: images::ImagesEditRequest,
    ) -> Result<Response> {
        let engine = self.resolve_request_engine(&mut req).await?;
        Ok(engine.openai_images_edits(req).await)
    }

    async fn app_anthropic_messages(
        &self,
        mut req: anthropic::MessagesRequest,
    ) -> Result<Response> {
        let engine = self.resolve_request_engine(&mut req).await?;
        Ok(engine.anthropic_messages(req).await)
    }

    async fn model_list(&self) -> OpenAiModelList {
        let data = self
            .model_snapshots()
            .await
            .into_iter()
            .map(|model| OpenAiModelInfo {
                object: "model",
                created: 0,
                owned_by: "ironmlx",
                id: model.id,
                context_window: model.context_window,
                max_output_tokens: model.max_output_tokens,
                load_policy: model.load_policy,
                state: model.state,
                unload_reason: model.unload_reason,
                last_error: model.last_error,
                changed_unix_ms: model.changed_unix_ms,
                load_started_unix_ms: model.load_started_unix_ms,
                loaded_unix_ms: model.loaded_unix_ms,
                last_used_unix_ms: model.last_used_unix_ms,
                failed_unix_ms: model.failed_unix_ms,
                load_attempts: model.load_attempts,
                request_count: model.request_count,
            })
            .collect();
        OpenAiModelList {
            object: "list",
            data,
            models: super::systemone::model_list(self).await,
        }
    }
}
pub async fn serve_engine_pool(
    config: EnginePoolConfig,
    runtime: EnginePoolRuntimeConfig,
) -> Result<()> {
    let network = runtime.network.clone();
    let voices = super::voices::VoiceStore::open(runtime.voice_profile_dir)?;
    let state = EnginePoolState::new(config, runtime.options).await?;
    state.start_model_ttl_sweeper();
    state.start_memory_governor_monitor();
    let app = engine_pool_router()
        .merge(super::voices::router())
        .layer(Extension(voices))
        .with_state(state);

    let serve_result =
        super::security::serve_router(app, network, "ironmlx EnginePool server").await;
    ironmlx_runtime::core::cache::prefix_store::shutdown_process_async_prefix_store_queue();
    serve_result
}

pub(crate) fn engine_pool_router() -> Router<EnginePoolState> {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/healthz", get(healthz_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/models/:model_id/load", post(load_model_handler))
        .route("/v1/models/:model_id/unload", post(unload_model_handler))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/responses", post(openai_responses))
        .route("/v1/images/generations", post(openai_images_generations))
        .route("/v1/images/edits", post(openai_images_edits))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/audio/speech", post(super::audio::speech))
        .route(
            "/v1/text-to-speech/:voice_id/stream-input",
            get(super::audio::elevenlabs::stream_input),
        )
        .route("/v1/realtime", get(super::realtime::realtime))
        .route("/v1/realtime/calls", post(super::webrtc::create))
        .route(
            "/v1/realtime/calls/:call_id/hangup",
            post(super::webrtc::hangup),
        )
        .route(
            "/v1/audio/transcriptions",
            post(super::transcriptions::transcriptions).layer(
                axum::extract::DefaultBodyLimit::max(super::transcriptions::MAX_ASR_REQUEST_BYTES),
            ),
        )
        .route(
            "/v1/audio/alignments",
            post(super::transcriptions::transcriptions).layer(
                axum::extract::DefaultBodyLimit::max(super::transcriptions::MAX_ASR_REQUEST_BYTES),
            ),
        )
        .route(
            "/v1/audio/separations",
            post(super::transcriptions::transcriptions).layer(
                axum::extract::DefaultBodyLimit::max(super::transcriptions::MAX_ASR_REQUEST_BYTES),
            ),
        )
        .route(
            "/v1/audio/diarizations",
            post(super::transcriptions::transcriptions).layer(
                axum::extract::DefaultBodyLimit::max(super::transcriptions::MAX_ASR_REQUEST_BYTES),
            ),
        )
        .route("/v1/systemone", post(super::systemone::system_one))
        .route("/v1/decisions", post(super::decisions::decisions))
        .route(
            "/v1/embeddings",
            post(super::embeddings::embeddings).layer(axum::extract::DefaultBodyLimit::max(
                super::security::MAX_REQUEST_BODY_BYTES,
            )),
        )
}

async fn openai_chat_completions(
    State(pool): State<EnginePoolState>,
    ApiJson(mut req): ApiJson<openai::ChatRequest>,
) -> Response {
    let engine = match pool.resolve_request_engine(&mut req).await {
        Ok(engine) => engine,
        Err(error) => {
            return super::api_error::ApiError::engine_resolution(error)
                .into_response(super::api_error::ApiProtocol::OpenAi)
        }
    };
    engine.openai_chat_completions(req).await
}

async fn openai_responses(
    State(pool): State<EnginePoolState>,
    ApiJson(mut req): ApiJson<responses::ResponsesRequest>,
) -> Response {
    let engine = match pool.resolve_request_engine(&mut req).await {
        Ok(engine) => engine,
        Err(error) => {
            return super::api_error::ApiError::engine_resolution(error)
                .into_response(super::api_error::ApiProtocol::OpenAi)
        }
    };
    engine.openai_responses(req).await
}

async fn openai_images_generations(
    State(pool): State<EnginePoolState>,
    ApiJson(mut req): ApiJson<images::ImagesGenerationRequest>,
) -> Response {
    let engine = match pool.resolve_request_engine(&mut req).await {
        Ok(engine) => engine,
        Err(error) => {
            return super::api_error::ApiError::engine_resolution(error)
                .into_response(super::api_error::ApiProtocol::OpenAi)
        }
    };
    engine.openai_images_generations(req).await
}

async fn openai_images_edits(
    State(pool): State<EnginePoolState>,
    multipart: Multipart,
) -> Response {
    let mut req = match images::parse_edit_request(multipart).await {
        Ok(request) => request,
        Err(response) => return response,
    };
    let engine = match pool.resolve_request_engine(&mut req).await {
        Ok(engine) => engine,
        Err(error) => {
            return super::api_error::ApiError::engine_resolution(error)
                .into_response(super::api_error::ApiProtocol::OpenAi)
        }
    };
    engine.openai_images_edits(req).await
}

async fn anthropic_messages(
    State(pool): State<EnginePoolState>,
    ApiJson(mut req): ApiJson<anthropic::MessagesRequest>,
) -> Response {
    let engine = match pool.resolve_request_engine(&mut req).await {
        Ok(engine) => engine,
        Err(error) => {
            return super::api_error::ApiError::engine_resolution(error)
                .into_response(super::api_error::ApiProtocol::Anthropic)
        }
    };
    engine.anthropic_messages(req).await
}

async fn models_handler(State(pool): State<EnginePoolState>) -> Json<OpenAiModelList> {
    Json(pool.model_list().await)
}

async fn load_model_handler(
    State(pool): State<EnginePoolState>,
    Path(model_id): Path<String>,
) -> Response {
    match pool.load_model(&model_id).await {
        Ok(result) => Json(result).into_response(),
        Err(error) => super::api_error::ApiError::engine_resolution(error)
            .into_response(super::api_error::ApiProtocol::OpenAi),
    }
}

async fn unload_model_handler(
    State(pool): State<EnginePoolState>,
    Path(model_id): Path<String>,
) -> Response {
    match pool.unload_model(&model_id).await {
        Ok(result) => Json(result).into_response(),
        Err(error) => super::api_error::ApiError::engine_resolution(error)
            .into_response(super::api_error::ApiProtocol::OpenAi),
    }
}

async fn healthz_handler(State(pool): State<EnginePoolState>) -> Json<EnginePoolHealth> {
    Json(pool.health_snapshot().await)
}

#[derive(Debug, Serialize)]
pub(crate) struct OpenAiModelList {
    object: &'static str,
    data: Vec<OpenAiModelInfo>,
    models: Vec<super::systemone::SystemOneModelInfo>,
}

#[derive(Debug, Serialize)]
struct OpenAiModelInfo {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_window: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<usize>,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
    load_policy: EngineLoadPolicy,
    state: EngineRuntimeState,
    #[serde(skip_serializing_if = "Option::is_none")]
    unload_reason: Option<EngineUnloadReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    changed_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    load_started_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loaded_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_used_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    failed_unix_ms: Option<u64>,
    load_attempts: u64,
    request_count: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DropFlag(std::sync::Arc<std::sync::atomic::AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn streamed_reply_keeps_its_lease_until_the_stream_ends() {
        use std::sync::atomic::Ordering;
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<&'static str, std::io::Error>>(1);
        let streamed = Response::new(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ));

        // The handler returns here; the reply has not produced anything yet.
        let response = hold_while_streaming(DropFlag(released.clone()), streamed);
        assert!(!released.load(Ordering::SeqCst));

        let mut chunks = response.into_body().into_data_stream();
        tx.send(Ok("data: first\n\n")).await.expect("send");
        let first = chunks.next().await.expect("chunk").expect("data");
        assert_eq!(&first[..], b"data: first\n\n");
        assert!(!released.load(Ordering::SeqCst));

        drop(tx);
        assert!(chunks.next().await.is_none());
        drop(chunks);
        assert!(released.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn dropped_stream_and_complete_reply_give_the_lease_back() {
        use std::sync::atomic::Ordering;
        // The client went away mid-stream.
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (_tx, rx) = tokio::sync::mpsc::channel::<Result<&'static str, std::io::Error>>(1);
        let streamed = Response::new(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ));
        let response = hold_while_streaming(DropFlag(released.clone()), streamed);
        assert!(!released.load(Ordering::SeqCst));
        drop(response);
        assert!(released.load(Ordering::SeqCst));

        // A reply that is already complete keeps its body and length.
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let response =
            hold_while_streaming(DropFlag(released.clone()), Response::new(Body::from("{}")));
        assert!(released.load(Ordering::SeqCst));
        assert_eq!(response.body().size_hint().exact(), Some(2));
    }

    #[test]
    fn per_model_output_budget_applies_only_when_responses_request_omits_it() {
        let mut omitted: responses::ResponsesRequest =
            serde_json::from_value(serde_json::json!({"input": "hello"}))
                .expect("Responses request");
        apply_default_output_budget(&mut omitted, Some(8192));
        assert_eq!(omitted.max_output_tokens, Some(8192));

        let mut explicit: responses::ResponsesRequest = serde_json::from_value(
            serde_json::json!({"input": "hello", "max_output_tokens": 1024}),
        )
        .expect("Responses request");
        apply_default_output_budget(&mut explicit, Some(8192));
        assert_eq!(explicit.max_output_tokens, Some(1024));
    }

    #[tokio::test]
    async fn engine_pool_errors_render_for_each_public_protocol() {
        let openai = crate::server::api_error::ApiError::engine_resolution(
            EngineRegistryError::UnknownModel {
                id: "missing".to_owned(),
            }
            .into(),
        )
        .into_response(crate::server::api_error::ApiProtocol::OpenAi);
        assert_eq!(openai.status(), axum::http::StatusCode::NOT_FOUND);
        let body = axum::body::to_bytes(openai.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "model_not_found");

        let anthropic =
            crate::server::api_error::ApiError::engine_resolution(anyhow::anyhow!("engine failed"))
                .into_response(crate::server::api_error::ApiProtocol::Anthropic);
        assert_eq!(
            anthropic.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(anthropic.headers()[axum::http::header::RETRY_AFTER], "5");
        let request_id = anthropic.headers()["request-id"]
            .to_str()
            .unwrap()
            .to_owned();
        let body = axum::body::to_bytes(anthropic.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "overloaded_error");
        assert_eq!(body["error"]["code"], "engine_unavailable");
        assert_eq!(body["request_id"], request_id);
    }
    #[test]
    fn engine_pool_router_builds_control_routes() {
        let _router = super::engine_pool_router();
    }
}
