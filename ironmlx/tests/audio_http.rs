//! Real-model speech transport and lifecycle acceptance (explicit local resources).
//!
//! IRONMLX_AUDIO_HTTP_MODEL points to JSON {"path": <snapshot>, "audio":
//! {"derived_resources": ..., "resource_lock": ..., "wetext_fsts": ...,
//! "unidic_dir": ...}}. IRONMLX_AUDIO_HTTP_REFERENCE is a 1–60 second WAV.
//! IRONMLX_AUDIO_HTTP_LLM is a local supported LLM snapshot for coexistence.
//! Run with MLX_ENABLE_TF32=0 and cargo test -p ironmlx --release --test audio_http
//! -- --ignored --nocapture --test-threads=1. No downloads or resource conversion.
//! IRONMLX_AUDIO_HTTP_BINARY can pin an external production Release helper.
//! Set IRONMLX_AUDIO_HTTP_BUNDLE to an assembled IronMLX.app to exercise its
//! helper and metallib instead. That mode removes all MLX_/DYLD_ overrides and
//! runs outside the checkout; the executable supplies its own precision default.
#[path = "common/ironmlx_process.rs"]
mod ironmlx_process;
use base64::Engine;
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    process::{Child, Stdio},
    time::{Duration, Instant},
};

struct Server {
    child: Child,
    client: reqwest::Client,
    base: String,
    root: PathBuf,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    async fn start() -> Self {
        Self::start_with_manifest(None).await
    }
    async fn start_with_manifest(manifest: Option<&std::path::Path>) -> Self {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let root =
            std::env::temp_dir().join(format!("ironmlx-audio-http-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let mut command = if let Some(bundle) = std::env::var_os("IRONMLX_AUDIO_HTTP_BUNDLE") {
            let bundle = PathBuf::from(bundle).canonicalize().unwrap();
            let helper = bundle.join("Contents/Helpers/ironmlx");
            let metallib = bundle.join("Contents/Resources/mlx.metallib");
            assert!(helper.is_file() && metallib.is_file(), "incomplete Bundle");
            let mut command = std::process::Command::new(&helper);
            for (key, _) in std::env::vars_os() {
                if key.to_string_lossy().starts_with("MLX_")
                    || key.to_string_lossy().starts_with("DYLD_")
                {
                    command.env_remove(key);
                }
            }
            command.arg("--mlx-metallib").arg(&metallib);
            command.current_dir(&root);
            eprintln!(
                "Bundle helper: {}; metallib: {}",
                helper.display(),
                metallib.display()
            );
            command
        } else if let Some(binary) = std::env::var_os("IRONMLX_AUDIO_HTTP_BINARY") {
            let mut command = std::process::Command::new(binary);
            command.arg("--mlx-metallib").arg(
                PathBuf::from(std::env::var_os("MLX_DIR").expect("MLX_DIR must be set"))
                    .join("lib/mlx.metallib"),
            );
            command.env("MLX_ENABLE_TF32", "0");
            command
        } else {
            let mut command = ironmlx_process::command();
            command.env("MLX_ENABLE_TF32", "0");
            command
        };
        command.arg("serve");
        if let Some(manifest) = manifest {
            command.arg("--model-manifest").arg(manifest);
        }
        let child = command
            .arg("--port")
            .arg(port.to_string())
            .arg("--voice-profile-dir")
            .arg(root.join("voices"))
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(root.join("server.log")).unwrap())
            .spawn()
            .unwrap();
        let mut server = Self {
            child,
            client: reqwest::Client::builder()
                .no_proxy()
                .no_proxy()
                .timeout(Duration::from_secs(330))
                .build()
                .unwrap(),
            base: format!("http://127.0.0.1:{port}"),
            root,
        };
        eprintln!("audio HTTP evidence: {}", server.root.display());
        for _ in 0..600 {
            assert!(
                server.child.try_wait().unwrap().is_none(),
                "server exited during startup: {}",
                std::fs::read_to_string(server.root.join("server.log")).unwrap_or_default()
            );
            if server
                .client
                .get(format!("{}/health", server.base))
                .send()
                .await
                .is_ok()
            {
                return server;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("server startup failed: {}", server.root.display());
    }
    async fn post(&self, path: &str, body: &Value) -> reqwest::Response {
        self.client
            .post(format!("{}{path}", self.base))
            .json(body)
            .send()
            .await
            .unwrap()
    }
    async fn memory(&self) -> Value {
        let health: Value = self
            .client
            .get(format!("{}/healthz", self.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        health["memory"].clone()
    }
    async fn models(&self) -> Vec<Value> {
        self.client
            .get(format!("{}/admin/api/models/loaded", self.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }
    async fn load(&self, fixture: &Value, id: &str, policy: Value) {
        let mut audio = fixture["audio"].clone();
        audio["execution"] = policy;
        let started = Instant::now();
        let response = self
            .post(
                "/admin/api/models/load",
                &json!({"model":id,"model_dir":fixture["path"],"audio":audio}),
            )
            .await;
        let status = response.status();
        let body = response.text().await.unwrap();
        assert!(status.is_success(), "load {id}: {status} {body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["success"],
            true,
            "{body}"
        );
        eprintln!("load {id}: {:?}", started.elapsed());
    }
    async fn unload(&self, id: &str) {
        let response = self
            .post("/admin/api/models/unload", &json!({"model":id}))
            .await;
        assert!(response.status().is_success());
        for _ in 0..500 {
            if !self.models().await.iter().any(|m| m["id"] == id) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("model {id} did not unload");
    }
    async fn idle(&self, id: &str) {
        for _ in 0..500 {
            if self
                .models()
                .await
                .iter()
                .any(|m| m["id"] == id && m["active_requests"] == 0 && m["queued_requests"] == 0)
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("model {id} did not release execution");
    }
}
fn request(id: &str, reference: &str, text: &str, stream: bool) -> Value {
    json!({"model":id,"input":text,"ref_audio":reference,"stream":stream,"response_format":if stream {"pcm"} else {"wav"}})
}
fn voice_request(id: &str, voice: &str, text: &str, stream: bool) -> Value {
    json!({"model":id,"input":text,"voice":voice,"stream":stream,"response_format":if stream {"pcm"} else {"wav"}})
}
fn headers(response: &reqwest::Response, stream: bool) {
    assert_eq!(response.status(), 200);
    let h = response.headers();
    assert_eq!(
        h["content-type"],
        if stream { "audio/pcm" } else { "audio/wav" }
    );
    assert_eq!(h["x-audio-sample-rate"], "22050");
    assert_eq!(h["x-audio-channels"], "1");
    assert_eq!(h["x-audio-sample-format"], "s16le");
    assert!(h.contains_key("x-request-id"));
    if stream {
        assert!(!h.contains_key("content-length"));
        assert_eq!(h["x-ironmlx-streaming-granularity"], "segment");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires pinned audio resources and reference WAV"]
async fn real_voice_profile_speech_wav_and_pcm() {
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_MODEL").unwrap()).unwrap(),
    )
    .unwrap();
    let reference_bytes =
        std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_REFERENCE").unwrap()).unwrap();
    let reference = base64::engine::general_purpose::STANDARD.encode(&reference_bytes);
    let server = Server::start().await;

    let response = server
        .post(
            "/v1/audio/voices",
            &json!({
                "id": "acceptance-voice",
                "name": "Acceptance Voice",
                "language": "zh-CN",
                "ref_audio": reference,
            }),
        )
        .await;
    let status = response.status();
    let profile: Value = response.json().await.unwrap();
    assert_eq!(status, 201, "{profile}");
    assert_eq!(profile["id"], "acceptance-voice");
    assert_eq!(profile["enabled"], true);

    let voices: Value = server
        .client
        .get(format!("{}/v1/audio/voices", server.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(voices["data"][0]["id"], "acceptance-voice");
    assert!(voices["data"][0].get("reference_sha256").is_none());

    let preview = server
        .client
        .get(format!(
            "{}/v1/audio/voices/acceptance-voice/preview",
            server.base
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(preview.status(), 200);
    assert_eq!(preview.headers()["x-ironmlx-voice-preview"], "reference");
    assert_eq!(preview.bytes().await.unwrap().as_ref(), reference_bytes);

    let mut audio = fixture["audio"].clone();
    audio["execution"] = json!({"segment_tokens":12});
    let registered = server
        .post(
            "/admin/api/models/register",
            &json!({"model":"tts","model_dir":fixture["path"],"audio":audio}),
        )
        .await;
    let status = registered.status();
    let reply: Value = registered.json().await.unwrap();
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["status"], "registered");
    assert!(
        server.models().await.is_empty(),
        "registration must not load audio weights"
    );

    server
        .load(&fixture, "tts", json!({"segment_tokens":12}))
        .await;
    let text = "你好，这是声音配置的语音合成验收。";
    let response = server
        .post(
            "/v1/audio/speech",
            &voice_request("tts", "acceptance-voice", text, false),
        )
        .await;
    headers(&response, false);
    let wav = response.bytes().await.unwrap();
    assert!(wav.len() > 44);
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");

    let mut response = server
        .post(
            "/v1/audio/speech",
            &voice_request("tts", "acceptance-voice", text, true),
        )
        .await;
    headers(&response, true);
    let mut pcm = Vec::new();
    while let Some(chunk) = response.chunk().await.unwrap() {
        pcm.extend_from_slice(&chunk);
    }
    assert!(!pcm.is_empty() && pcm.len() % 2 == 0);
    assert_ne!(&pcm[..4], b"RIFF");

    server.idle("tts").await;
    eprintln!("IndexTTS lazy registration, load, voice WAV and PCM passed; WAV={} bytes PCM={} bytes; memory={}", wav.len(), pcm.len(), server.memory().await);
    server.unload("tts").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires pinned audio resources, reference WAV, and local LLM snapshot"]
async fn real_speech_http_lifecycle() {
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_MODEL").unwrap()).unwrap(),
    )
    .unwrap();
    let reference = base64::engine::general_purpose::STANDARD
        .encode(std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_REFERENCE").unwrap()).unwrap());
    let server = Server::start().await;
    let initial_memory = server.memory().await;
    // Five incomplete bodies exhaust bounded input admission without starting
    // any native decode. Disconnecting releases every body reservation.
    let address = server.base.strip_prefix("http://").unwrap();
    let mut incomplete = Vec::new();
    use tokio::io::AsyncWriteExt;
    for _ in 0..5 {
        let mut socket = tokio::net::TcpStream::connect(address).await.unwrap();
        socket.write_all(b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 1000000\r\n\r\n{").await.unwrap();
        incomplete.push(socket);
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    let overloaded = server.post("/v1/audio/speech", &json!({})).await;
    assert_eq!(overloaded.status(), 503);
    drop(incomplete);
    for _ in 0..100 {
        if server.memory().await["process_governor"]["reserved_bytes"] == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        server.memory().await["process_governor"]["reserved_bytes"],
        0
    );

    eprintln!("server logs: {}", server.root.display());
    server
        .load(&fixture, "tts", json!({"segment_tokens":12}))
        .await;
    let short = "你好，这是语音测试。今天的天气很好。";
    let long = short.repeat(12);
    let response = server
        .post(
            "/v1/audio/speech",
            &request("tts", &reference, short, false),
        )
        .await;
    headers(&response, false);
    let length = response.headers()["content-length"]
        .to_str()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let wav = response.bytes().await.unwrap();
    assert_eq!(wav.len(), length);
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(
        u32::from_le_bytes(wav[4..8].try_into().unwrap()) as usize + 8,
        wav.len()
    );
    assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 22050);
    assert!(wav[44..].iter().any(|b| *b != 0));
    let started = Instant::now();
    let mut response = server
        .post("/v1/audio/speech", &request("tts", &reference, &long, true))
        .await;
    headers(&response, true);
    let first = started.elapsed();
    let mut pcm = Vec::new();
    while let Some(chunk) = response.chunk().await.unwrap() {
        pcm.extend_from_slice(&chunk);
    }
    assert!(started.elapsed() > first + Duration::from_millis(100));
    assert!(!pcm.is_empty() && pcm.len() % 2 == 0);
    assert_ne!(&pcm[..4], b"RIFF");
    // A client can split each transport chunk on arbitrary byte boundaries.
    let reassembled: Vec<u8> = pcm.chunks(777).flatten().copied().collect();
    assert_eq!(pcm, reassembled);
    eprintln!(
        "PCM first={first:?} total={:?} bytes={}",
        started.elapsed(),
        pcm.len()
    );
    server.idle("tts").await;

    for (body, status) in [
        (
            json!({"model":"tts","input":"x","ref_audio":reference,"voice":"x"}),
            400,
        ),
        (request("tts", &reference, " ", false), 400),
        (
            request("tts", "data:audio/wav;base64,AAAA", "x", false),
            400,
        ),
        (request("unknown", &reference, "x", false), 404),
        (request("tts", &reference, &"字".repeat(22000), false), 413),
    ] {
        let r = server.post("/v1/audio/speech", &body).await;
        let actual = r.status();
        let text = r.text().await.unwrap();
        assert_eq!(actual.as_u16(), status, "{text}");
        assert!(serde_json::from_str::<Value>(&text).unwrap()["error"].is_object());
    }
    let r = server
        .post(
            "/v1/chat/completions",
            &json!({"model":"tts","messages":[{"role":"user","content":"Hello"}]}),
        )
        .await;
    assert_eq!(r.status(), 400);

    // A disconnected consumer must cancel the active session and permit unload.
    let response = server
        .post(
            "/v1/audio/speech",
            &request("tts", &reference, &short.repeat(100), true),
        )
        .await;
    headers(&response, true);
    drop(response);
    server.idle("tts").await;

    // Exercise the full native lane: one executing plus four queued requests.
    let response = server
        .post(
            "/v1/audio/speech",
            &request("tts", &reference, &short.repeat(100), true),
        )
        .await;
    headers(&response, true);
    let mut queued = Vec::new();
    for expected in 1..=4 {
        let client = server.client.clone();
        let url = format!("{}/v1/audio/speech", server.base);
        let body = request("tts", &reference, short, true);
        queued.push(tokio::spawn(async move {
            client.post(url).json(&body).send().await
        }));
        let mut reached = false;
        for _ in 0..200 {
            if server
                .models()
                .await
                .iter()
                .any(|m| m["id"] == "tts" && m["queued_requests"] == expected)
            {
                reached = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(reached, "queue did not reach {expected}");
    }
    let overloaded = server
        .post("/v1/audio/speech", &request("tts", &reference, short, true))
        .await;
    assert_eq!(overloaded.status(), 503);
    assert!(overloaded.headers().contains_key("retry-after"));
    for task in queued {
        task.abort();
        let _ = task.await;
    }
    drop(response);
    server.idle("tts").await;
    server.unload("tts").await;

    server
        .load(
            &fixture,
            "queue-timeout",
            json!({"queue_timeout_ms":20,"segment_tokens":12}),
        )
        .await;
    let active = server
        .post(
            "/v1/audio/speech",
            &request("queue-timeout", &reference, &short.repeat(100), true),
        )
        .await;
    headers(&active, true);
    let timeout = server
        .post(
            "/v1/audio/speech",
            &request("queue-timeout", &reference, short, true),
        )
        .await;
    assert_eq!(timeout.status(), 504);
    drop(active);
    server.idle("queue-timeout").await;
    server.unload("queue-timeout").await;

    server
        .load(
            &fixture,
            "slow-consumer",
            json!({"slow_consumer_timeout_ms":200,"segment_tokens":12}),
        )
        .await;
    let mut slow = server
        .post(
            "/v1/audio/speech",
            &request("slow-consumer", &reference, &short.repeat(100), true),
        )
        .await;
    headers(&slow, true);
    let started = Instant::now();
    // Do not poll the body: reqwest/hyper and the TCP receive window eventually
    // fill, propagating pressure to the bounded native output channel.
    loop {
        if server
            .models()
            .await
            .iter()
            .any(|m| m["id"] == "slow-consumer" && m["active_requests"] == 0)
        {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(90),
            "slow consumer failed to stop worker"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let mut failed = false;
    loop {
        match slow.chunk().await {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    assert!(failed, "slow consumer produced normal EOF");
    eprintln!("backpressure cancellation {:?}", started.elapsed());
    server.unload("slow-consumer").await;

    server
        .load(
            &fixture,
            "first-timeout",
            json!({"first_audio_timeout_ms":1,"segment_tokens":12}),
        )
        .await;
    let r = server
        .post(
            "/v1/audio/speech",
            &request("first-timeout", &reference, short, true),
        )
        .await;
    assert_eq!(r.status(), 504);
    server.idle("first-timeout").await;
    server.unload("first-timeout").await;

    // A bounded output policy triggers a genuine model generation failure after
    // earlier segments have already crossed the HTTP boundary.
    server
        .load(
            &fixture,
            "output-limit",
            json!({"max_output_frames":200000,"segment_tokens":12}),
        )
        .await;
    let mut r = server
        .post(
            "/v1/audio/speech",
            &request("output-limit", &reference, &long, true),
        )
        .await;
    headers(&r, true);
    let mut failed = false;
    let mut bytes = 0;
    loop {
        match r.chunk().await {
            Ok(Some(b)) => bytes += b.len(),
            Ok(None) => break,
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    assert!(
        failed && bytes > 0,
        "post-200 generation failure became normal EOF"
    );
    server.idle("output-limit").await;
    server.unload("output-limit").await;

    server
        .load(
            &fixture,
            "execution-timeout",
            json!({"execution_timeout_ms":8000,"segment_tokens":12}),
        )
        .await;
    let mut r = server
        .post(
            "/v1/audio/speech",
            &request("execution-timeout", &reference, &long, true),
        )
        .await;
    headers(&r, true);
    let mut failed = false;
    loop {
        match r.chunk().await {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    assert!(failed, "post-200 execution timeout became normal EOF");
    server.idle("execution-timeout").await;
    server.unload("execution-timeout").await;

    // Both model families run in the same process and memory governor, on their
    // own registered streams. The LLM response must remain usable during TTS.
    server
        .load(&fixture, "coexist", json!({"segment_tokens":12}))
        .await;
    let llm = std::env::var("IRONMLX_AUDIO_HTTP_LLM").unwrap();
    let r = server
        .post(
            "/admin/api/models/load",
            &json!({"model":"llm","model_dir":llm,"max_cache_cap":2048}),
        )
        .await;
    let status = r.status();
    let text = r.text().await.unwrap();
    assert!(status.is_success(), "{text}");
    let mut audio = server
        .post(
            "/v1/audio/speech",
            &request("coexist", &reference, &long, true),
        )
        .await;
    headers(&audio, true);
    let chat=server.post("/v1/chat/completions",&json!({"model":"llm","messages":[{"role":"user","content":"Say hello."}],"max_tokens":16,"temperature":0})).await;
    let status = chat.status();
    let text = chat.text().await.unwrap();
    assert_eq!(status, 200, "{text}");
    let chat: Value = serde_json::from_str(&text).unwrap();
    assert!(
        chat["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "{chat}"
    );
    let mut bytes = 0;
    while let Some(chunk) = audio.chunk().await.unwrap() {
        bytes += chunk.len();
    }
    assert!(bytes > 0);
    server.idle("coexist").await;
    server.unload("coexist").await;
    server.unload("llm").await;
    assert!(server.models().await.is_empty());
    // The existing causal scheduler owns its model on a detached thread and
    // exits after its command sender closes. Observe that real completion,
    // rather than equating an empty model registry with an already joined actor.
    let reclaim_started = Instant::now();
    let allowed_active = initial_memory["mlx_active_bytes"].as_u64().unwrap() + 64 * 1024 * 1024;
    let immediate_memory = server.memory().await;
    let mut final_memory = immediate_memory.clone();
    while final_memory["mlx_active_bytes"].as_u64().unwrap() > allowed_active
        || final_memory["process_governor"]["reserved_bytes"] != 0
    {
        assert!(
            reclaim_started.elapsed() < Duration::from_secs(10),
            "active allocations or reservations survived actor shutdown: {final_memory}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        final_memory = server.memory().await;
    }
    eprintln!(
        "unload reclaim: initial_active={} immediate_active={} final_active={} waited={:?}",
        initial_memory["mlx_active_bytes"],
        immediate_memory["mlx_active_bytes"],
        final_memory["mlx_active_bytes"],
        reclaim_started.elapsed()
    );
    eprintln!("final memory: {final_memory}");
    eprintln!("real speech HTTP lifecycle passed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires pinned audio resources and reference WAV"]
async fn real_speech_unload_defers_until_worker_stops() {
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_MODEL").unwrap()).unwrap(),
    )
    .unwrap();
    let reference = base64::engine::general_purpose::STANDARD
        .encode(std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_REFERENCE").unwrap()).unwrap());
    let server = Server::start().await;
    server
        .load(&fixture, "tts", json!({"segment_tokens":12}))
        .await;
    let mut output = server
        .post(
            "/v1/audio/speech",
            &request(
                "tts",
                &reference,
                &"你好，这是语音测试。今天的天气很好。".repeat(100),
                true,
            ),
        )
        .await;
    headers(&output, true);
    let response = server
        .post("/admin/api/models/unload", &json!({"model":"tts"}))
        .await;
    assert_eq!(response.status(), 200);
    let result: Value = response.json().await.unwrap();
    assert_eq!(result["status"], "unload_deferred", "{result}");
    let list: Value = server
        .client
        .get(format!("{}/v1/models", server.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["data"][0]["state"], "draining");
    // An active request still owns native computation memory while the registry
    // drains, and remains able to return audio until its consumer disconnects.
    assert!(
        server.memory().await["process_governor"]["reserved_bytes"]
            .as_u64()
            .unwrap()
            >= 32 * 1024 * 1024 * 1024
    );
    assert!(!output.chunk().await.unwrap().unwrap().is_empty());
    drop(output);
    let started = Instant::now();
    loop {
        let list: Value = server
            .client
            .get(format!("{}/v1/models", server.base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let memory = server.memory().await;
        if list["data"][0]["state"] == "unloaded"
            && memory["process_governor"]["reserved_bytes"] == 0
            && memory["mlx_active_bytes"].as_u64().unwrap() < 64 * 1024 * 1024
        {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "draining worker retained resources: {list} {memory}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    eprintln!(
        "active audio unload completed safely after disconnect: {:?}",
        started.elapsed()
    );
}

/// Exercise the second configuration entry point with actual untagged IndexTTS
/// resources, while preserving strict registration of language-model configs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires pinned audio resources and reference WAV"]
async fn real_indextts_manifest_preload_and_registration_validation() {
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_MODEL").unwrap()).unwrap(),
    )
    .unwrap();
    let reference = base64::engine::general_purpose::STANDARD
        .encode(std::fs::read(std::env::var("IRONMLX_AUDIO_HTTP_REFERENCE").unwrap()).unwrap());
    let config: Value = serde_json::from_slice(
        &std::fs::read(PathBuf::from(fixture["path"].as_str().unwrap()).join("config.json"))
            .unwrap(),
    )
    .unwrap();
    assert!(
        config.get("model_type").is_none(),
        "this regression requires an untagged TTS config"
    );
    let manifest_root = tempfile::tempdir().unwrap();
    let manifest = manifest_root.path().join("models.json");
    std::fs::write(&manifest, json!({"models":[{"id":"tts-manifest","path":fixture["path"],"audio":fixture["audio"],"load_policy":"preload"}]}).to_string()).unwrap();
    let server = Server::start_with_manifest(Some(&manifest)).await;
    let models: Value = server
        .client
        .get(format!("{}/v1/models", server.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["data"].as_array().unwrap().len(), 1, "{models}");
    assert_eq!(models["data"][0]["id"], "tts-manifest");
    assert_eq!(models["data"][0]["state"], "loaded");
    assert_eq!(models["data"][0]["load_policy"], "preload");
    let response = server
        .post(
            "/v1/audio/speech",
            &request(
                "tts-manifest",
                &reference,
                "你好，这是模型配置注册测试。",
                false,
            ),
        )
        .await;
    headers(&response, false);
    let wav = response.bytes().await.unwrap();
    assert!(wav.len() > 44 && wav[44..].iter().any(|b| *b != 0));
    assert_eq!(&wav[..4], b"RIFF");
    let health: Value = server
        .client
        .get(format!("{}/healthz", server.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "healthy", "{health}");
    eprintln!(
        "IndexTTS manifest preload and WAV passed; WAV={} bytes; health={health}",
        wav.len()
    );
    let unloaded = server
        .post("/v1/models/tts-manifest/unload", &json!({}))
        .await;
    // A preload model is intentionally protected from manual unload.
    let status = unloaded.status();
    let reply = unloaded.text().await.unwrap();
    assert_eq!(status, 503, "{reply}");
    assert!(reply.contains("preload policy"), "{reply}");
    drop(server);

    // Manifest serving has fixed model-control routes, while dynamic
    // registration belongs to the App daemon. Validate rejections there.
    let server = Server::start().await;
    let rejected = server
        .post(
            "/admin/api/models/register",
            &json!({"model":"not-a-language-model","model_dir":fixture["path"]}),
        )
        .await;
    let status = rejected.status();
    let reply: Value = rejected.json().await.unwrap();
    assert_eq!(status, 400, "{reply}");
    assert!(reply.to_string().contains("missing model_type"));
    let rejected = server.post("/admin/api/models/register", &json!({"model":"bad-audio-overrides","model_dir":fixture["path"],"audio":fixture["audio"],"max_cache_cap":4096})).await;
    assert_eq!(rejected.status(), 400);
    eprintln!("Strict language-model type and audio-override registration validation passed");
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn text_stream(server: &Server, voice: &str, query: &str) -> Socket {
    let base = server.base.replacen("http:", "ws:", 1);
    let url = format!("{base}/v1/text-to-speech/{voice}/stream-input?{query}");
    tokio_tungstenite::connect_async(url).await.unwrap().0
}

async fn send_text(ws: &mut Socket, message: Value) {
    use futures::SinkExt;
    let message = tokio_tungstenite::tungstenite::Message::Text(message.to_string());
    ws.send(message).await.unwrap();
}

/// The next event, or the code the server closed the connection with.
async fn next_event(ws: &mut Socket) -> Result<Value, u16> {
    use futures::StreamExt;
    use tokio_tungstenite::tungstenite::Message;
    match ws.next().await.unwrap().unwrap() {
        Message::Text(text) => Ok(serde_json::from_str(&text).unwrap()),
        Message::Close(frame) => Err(frame.unwrap().code.into()),
        other => panic!("unexpected message: {other:?}"),
    }
}

async fn rest_of_audio(ws: &mut Socket) -> Vec<u8> {
    let mut pcm = Vec::new();
    loop {
        let event = next_event(ws).await.unwrap();
        if event["isFinal"] == true {
            assert!(event["audio"].is_null());
            assert_eq!(next_event(ws).await, Err(1000));
            return pcm;
        }
        pcm.extend(audio_of(&event));
    }
}

fn audio_of(event: &Value) -> Vec<u8> {
    let audio = event["audio"].as_str().unwrap_or_else(|| panic!("{event}"));
    base64::engine::general_purpose::STANDARD
        .decode(audio)
        .unwrap()
}

/// A client must be able to hear sentence one before it knows sentence two.
async fn assert_text_stream(server: &Server) {
    const QUERY: &str = "model_id=breeze&output_format=pcm_24000&seed=17";
    const VOICE: &str = "breeze-reference";
    let init = || json!({"text":" ", "voice_settings":null, "try_trigger_generation":true});

    let mut ws = text_stream(server, VOICE, QUERY).await;
    send_text(&mut ws, init()).await;
    for text in ["Welcome ", "back! "] {
        send_text(&mut ws, json!({"text":text, "try_trigger_generation":true})).await;
    }
    let first = audio_of(&next_event(&mut ws).await.unwrap());
    assert!(!first.is_empty());
    // An open connection between two sentences must not occupy the model.
    let other = json!({"model":"breeze", "input":"Welcome back!", "voice":VOICE, "response_format":"pcm", "stream":true, "seed":17});
    let other = server.post("/v1/audio/speech", &other).await;
    assert_eq!(other.status(), 200);
    let other = other.bytes().await.unwrap();
    send_text(&mut ws, json!({"text":"It is nice to hear from you"})).await;
    send_text(&mut ws, json!({"text":" ", "flush":true})).await;
    send_text(&mut ws, json!({"text":""})).await;
    let mut pcm = first;
    pcm.extend(rest_of_audio(&mut ws).await);
    // The same voice, seed and sentence give the same audio as the HTTP
    // endpoint, apart from the 5 ms fade where the next sentence joins.
    let same = other.len() - 240;
    assert_eq!(pcm[..same], other[..same]);
    assert!(pcm.len() > other.len() + 24_000);

    // Text that is left when the client falls silent is spoken.
    let mut ws = text_stream(server, VOICE, &format!("{QUERY}&inactivity_timeout=1")).await;
    send_text(&mut ws, json!({"text":"Welcome back"})).await;
    assert!(!rest_of_audio(&mut ws).await.is_empty());

    let long = "word ".repeat(20_000);
    for (voice, query, message, code) in [
        ("missing", QUERY, init(), "voice_not_found"),
        (
            VOICE,
            "model_id=breeze&output_format=pcm_16000",
            init(),
            "invalid_speech_stream",
        ),
        (VOICE, QUERY, json!({"flush":true}), "invalid_speech_stream"),
        (VOICE, QUERY, json!({"text":long}), "invalid_speech_stream"),
    ] {
        let mut ws = text_stream(server, voice, query).await;
        send_text(&mut ws, message).await;
        let event = next_event(&mut ws).await.unwrap();
        assert_eq!(event["error"], code, "{event}");
        assert!(event["message"].is_string());
        assert_eq!(next_event(&mut ws).await, Err(1008));
    }
    let base = server.base.replacen("http:", "ws:", 1);
    let mp3 = format!("{base}/v1/text-to-speech/{VOICE}/stream-input?model_id=breeze");
    let error = tokio_tungstenite::connect_async(mp3).await.unwrap_err();
    assert!(error.to_string().contains("400"), "{error}");

    // Leaving in the middle of a sentence frees the model.
    let mut ws = text_stream(server, VOICE, QUERY).await;
    send_text(&mut ws, json!({"text":"Please continue speaking clearly and naturally while the client disconnects. "})).await;
    next_event(&mut ws).await.unwrap();
    drop(ws);
    server.idle("breeze").await;
}

/// Run once per BF16/MXFP8 snapshot with IRONMLX_BREEZE_SNAPSHOT.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires complete local Breeze snapshot and native GPU inference"]
async fn real_breeze_design_clone_stream_cancel_and_reload() {
    let snapshot = std::env::var("IRONMLX_BREEZE_SNAPSHOT").expect("IRONMLX_BREEZE_SNAPSHOT");
    let server = Server::start().await;
    let load = json!({"model":"breeze", "model_dir":snapshot});
    let response = server.post("/admin/api/models/load", &load).await;
    let status = response.status();
    let body: Value = response.json().await.unwrap();
    assert!(
        status.is_success() && body["success"] == true,
        "load {status}: {body}"
    );
    let profile: Value = server
        .client
        .get(format!(
            "{}/admin/api/audio/execution-profile?model=breeze",
            server.base
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(profile["output_frames_per_second"], 24000);
    assert_eq!(profile["defaults"]["max_output_frames"], 14400000);
    let text = "Hello, welcome to IronMLX. This is a clear and natural voice.";
    let mut design = json!({"model":"breeze", "input":text, "instructions":"A calm and clear English narrator.", "seed":42, "max_tokens":750, "response_format":"wav"});
    let response = server.post("/v1/audio/speech", &design).await;
    if response.status() != 200 {
        panic!("design: {}", response.text().await.unwrap());
    }
    assert_eq!(response.headers()["x-audio-sample-rate"], "24000");
    let wav = response.bytes().await.unwrap();
    assert!(wav.len() > 44 && &wav[..4] == b"RIFF");
    assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24000);
    let reference = base64::engine::general_purpose::STANDARD.encode(&wav);
    let response = server.post("/v1/audio/voices", &json!({"id":"breeze-reference", "name":"Breeze reference", "ref_audio":reference, "ref_text":text})).await;
    assert_eq!(response.status(), 201);
    let profile: Value = response.json().await.unwrap();
    assert_eq!(profile["ref_text"], text);
    let profiles: Value = server
        .client
        .get(format!("{}/admin/api/audio/voices", server.base))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(profiles["data"][0]["ref_text"], text);
    let clone = json!({"model":"breeze", "input":"Welcome back. It is nice to hear from you.", "voice":"breeze-reference", "response_format":"wav", "seed":17});
    let response = server.post("/v1/audio/speech", &clone).await;
    let status = response.status();
    let cloned = response.bytes().await.unwrap();
    assert_eq!(status, 200, "clone: {}", String::from_utf8_lossy(&cloned));
    assert!(cloned.len() > 44 && &cloned[..4] == b"RIFF");
    tokio::time::timeout(Duration::from_secs(120), assert_text_stream(&server))
        .await
        .expect("text stream timed out");
    design["stream"] = json!(true);
    design["response_format"] = json!("pcm");
    let response = server.post("/v1/audio/speech", &design).await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["x-audio-sample-rate"], "24000");
    assert_eq!(
        response.headers()["x-ironmlx-streaming-granularity"],
        "incremental_waveform"
    );
    let pcm = response.bytes().await.unwrap();
    assert!(!pcm.is_empty() && pcm.len() % 2 == 0);
    design["input"] = json!("This is a longer recording to exercise cancellation. Please continue speaking clearly and naturally while the client disconnects from the streaming response.");
    let mut response = server.post("/v1/audio/speech", &design).await;
    assert_eq!(response.status(), 200);
    assert!(response.chunk().await.unwrap().is_some());
    drop(response);
    server.idle("breeze").await;
    server.unload("breeze").await;
    let response = server.post("/admin/api/models/load", &load).await;
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["success"], true, "reload: {body}");
    server.unload("breeze").await;
    // Preserve useful evidence when requested, otherwise remove the isolated store.
    if let Some(output) = std::env::var_os("IRONMLX_BREEZE_HTTP_OUTPUT") {
        let output = PathBuf::from(output);
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(output.join("design.wav"), &wav).unwrap();
        std::fs::write(output.join("clone.wav"), &cloned).unwrap();
        std::fs::write(output.join("design.pcm"), &pcm).unwrap();
        std::fs::copy(server.root.join("server.log"), output.join("server.log")).unwrap();
    }
    let root = server.root.clone();
    drop(server);
    std::fs::remove_dir_all(root).unwrap();
}
