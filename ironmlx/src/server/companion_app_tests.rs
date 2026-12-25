//! Models loaded beside a generation model the server runs outside the
//! engine pool. Loads run the runtime's test load hook, without weights.

use super::*;
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use ironmlx_runtime::core::load_registry::LoadRegistry;
use ironmlx_runtime::core::runtime_metrics::{MemorySampling, RuntimeMetricsHub};
use serde_json::{json, Value};
use tower::ServiceExt;

/// The id of `eof_tests::state`, the primary model here.
const PRIMARY: &str = "eof-test";

pub(crate) fn options(
    root: &Path,
    configure: impl FnOnce(&mut crate::cli::serve::ServeArgs),
) -> CompanionOptions {
    let mut args = super::tests::serve_args();
    configure(&mut args);
    let mut runtime = crate::cli::serve::engine_runtime_config(&args).unwrap();
    runtime.voice_profile_dir = root.join("voices");
    CompanionOptions {
        model_dir: root.join("primary"),
        runtime,
        max_loaded_models: args.max_loaded_models,
        scheduler_options: SchedulerResolutionOptions::from(&args),
    }
}

struct Server {
    app: Router,
    root: tempfile::TempDir,
}

impl Server {
    async fn start(configure: impl FnOnce(&mut crate::cli::serve::ServeArgs)) -> Self {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("primary")).unwrap();
        std::fs::write(
            root.path().join("primary/config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        let mut state = crate::server::responses::eof_tests::state().await;
        state.model_weight_bytes = 3 << 30;
        let metrics = RuntimeMetricsHub::new(MemorySampling::Cached);
        metrics.set_default_model(Some(PRIMARY));
        let (app, manager) = companion_router(
            state,
            None,
            None,
            LoadRegistry::new(),
            metrics,
            options(root.path(), configure),
        )
        .await
        .unwrap();
        manager.pool.install_test_load_hook();
        Self { app, root }
    }

    async fn request(&self, method: &str, path: &str, body: Value) -> (StatusCode, Value) {
        let request = Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = self.app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    async fn load(&self, model: &str, extra: Value) -> (StatusCode, Value) {
        let dir = self.root.path().join(model);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3_5"}"#).unwrap();
        std::fs::write(dir.join("model.safetensors"), vec![0_u8; 1024]).unwrap();
        let mut body = json!({"model": model, "model_dir": dir});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        self.request("POST", "/admin/api/models/load", body).await
    }

    async fn loaded(&self) -> Value {
        let (status, body) = self
            .request("GET", "/admin/api/models/loaded", json!({}))
            .await;
        assert_eq!(status, StatusCode::OK);
        body
    }
}

fn ids(models: &Value) -> Vec<&str> {
    let models = models.as_array().unwrap();
    models.iter().map(|m| m["id"].as_str().unwrap()).collect()
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(mlx_metal)]
async fn a_speech_model_loads_and_unloads_beside_the_primary_model() {
    let server = Server::start(|_| {}).await;
    let loaded = server.loaded().await;
    assert_eq!(ids(&loaded), [PRIMARY]);
    assert_eq!(loaded[0]["default"], true);
    assert_eq!(loaded[0]["architecture"], "qwen4_moe");
    assert!(loaded[0]["dflash2"].is_object());

    // A client's wish for another default does not move it.
    let (status, body) = server
        .load("speech", json!({"audio": {}, "set_default": true}))
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "loaded");
    assert_eq!(ids(&body["loaded_models"]), [PRIMARY, "speech"]);
    assert_eq!(body["loaded_models"][0]["default"], true);
    assert_eq!(body["loaded_models"][1]["default"], false);
    assert_eq!(body["loaded_models"][1]["runtime_kind"], "tts");
    assert!(body["loaded_models"][1].get("dflash2").is_none());

    let model = json!({"model": "speech"});
    let (status, body) = server
        .request("POST", "/admin/api/models/pin", model.clone())
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["loaded_models"][1]["pinned"], true);
    let (_, body) = server
        .request("POST", "/admin/api/models/unload", model)
        .await;
    assert_eq!(body["success"], true, "{body}");
    assert_eq!(ids(&body["loaded_models"]), [PRIMARY]);
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(mlx_metal)]
async fn the_primary_model_stays_the_only_generation_model() {
    let server = Server::start(|_| {}).await;
    let (status, body) = server.load("another", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["code"], "dflash2_unload_required");
    let (_, body) = server
        .request(
            "POST",
            "/admin/api/models/unload",
            json!({"model": PRIMARY}),
        )
        .await;
    assert_eq!(body["success"], false);
    assert_eq!(body["code"], "dflash2_unload_required");
    let (status, body) = server
        .request("POST", "/admin/api/models/pin", json!({"model": PRIMARY}))
        .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(body["code"], "dflash2_unload_required");
    assert_eq!(ids(&server.loaded().await), [PRIMARY]);
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(mlx_metal)]
async fn the_primary_model_counts_in_the_limits() {
    let server = Server::start(|args| args.max_loaded_models = Some(1)).await;
    let (_, body) = server.load("speech", json!({"audio": {}})).await;
    assert_eq!(body["code"], "max_loaded_models_reached", "{body}");

    let server = Server::start(|args| args.memory_limit_model_gb = Some(3)).await;
    let (_, body) = server.load("speech", json!({"audio": {}})).await;
    assert_eq!(body["code"], "model_memory_limit_exceeded", "{body}");
}
