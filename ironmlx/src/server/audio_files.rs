//! Local audio exchange. Only the loopback listener installs a Registry.
//! File names are single components resolved relative to a pinned directory fd.
use super::api_error::{ApiError, ApiProtocol};
use axum::{
    extract::{Extension, Request},
    http::{header, HeaderMap, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use ironmlx_audio::PcmBuffer;
use rustix::fs::{openat, unlinkat, AtFlags, Mode, OFlags};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufWriter, Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use uuid::Uuid;

const JOB: &str = "x-ironmlx-audio-job";
const PATH: &str = "/v1/audio/file-jobs";
const TTL: Duration = Duration::from_secs(3600);
const MAX_JOBS: usize = 32;

#[derive(Clone, Default)]
pub(super) struct Registry(Arc<Mutex<HashMap<String, Arc<Directory>>>>);

struct Directory {
    dir: File,
    temp: tempfile::TempDir,
    last_used: Mutex<Instant>,
}

#[derive(Clone)]
pub(super) struct Job(Arc<Directory>);

impl Drop for Job {
    fn drop(&mut self) {
        *self.0.last_used.lock().unwrap() = Instant::now();
    }
}

fn denied() -> ApiError {
    ApiError::from_status(
        StatusCode::FORBIDDEN,
        "audio_job_required",
        "Local audio files require an active loopback job",
    )
}
fn invalid_file() -> ApiError {
    ApiError::invalid_request(
        "invalid_audio_file_ref",
        "Expected a readable regular audio file in this job",
    )
}
fn storage_error() -> ApiError {
    ApiError::internal("audio_file_io", "Could not create local audio files")
}
fn error(e: ApiError) -> Response {
    e.into_response(ApiProtocol::OpenAi)
}

impl Directory {
    fn new(token: &str) -> io::Result<Self> {
        let temp = tempfile::Builder::new()
            .prefix("ironmlx-audio-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()?;
        let dir = File::options()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(temp.path())?;
        let this = Self {
            dir,
            temp,
            last_used: Mutex::new(Instant::now()),
        };
        // Proof of access to the private directory, never returned over HTTP.
        this.create(".credential")?.write_all(token.as_bytes())?;
        Ok(this)
    }

    fn create(&self, name: &str) -> io::Result<File> {
        Ok(openat(
            &self.dir,
            name,
            OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW,
            Mode::RUSR | Mode::WUSR,
        )?
        .into())
    }
}

fn expired(dir: &Arc<Directory>) -> bool {
    Arc::strong_count(dir) == 1 && dir.last_used.lock().unwrap().elapsed() >= TTL
}

pub(super) async fn authorize(mut req: Request, next: Next) -> Response {
    if !req.uri().path().starts_with("/v1/audio/") {
        return next.run(req).await;
    }
    let registry = req.extensions().get::<Registry>().cloned();
    if req.uri().path() == PATH && registry.is_none() {
        return error(denied());
    }
    if req.headers().contains_key(JOB) {
        let Some(registry) = registry else {
            return error(denied());
        };
        let Some(token) = token(req.headers()) else {
            return error(denied());
        };
        if req.uri().path() != PATH {
            let job = registry
                .0
                .lock()
                .unwrap()
                .get(token)
                .filter(|d| !expired(d))
                .cloned();
            let Some(job) = job else {
                return error(denied());
            };
            let lease = Job(job);
            req.extensions_mut().insert(lease.clone());
            let response = next.run(req).await;
            drop(lease);
            return response;
        }
    }
    next.run(req).await
}

fn token(headers: &HeaderMap) -> Option<&str> {
    let mut values = headers.get_all(JOB).iter();
    let value = values.next()?.to_str().ok()?;
    values.next().is_none().then_some(value)
}

pub(super) fn router<S: Clone + Send + Sync + 'static>() -> Router<S> {
    Router::new().route(PATH, get(capabilities).post(create).delete(release))
}
async fn capabilities(Extension(_): Extension<Registry>) -> Json<Value> {
    Json(
        json!({"version":1,"idle_timeout_seconds":TTL.as_secs(),"input":"file_ref","output":"file"}),
    )
}
async fn create(Extension(registry): Extension<Registry>, headers: HeaderMap) -> Response {
    if headers
        .get("x-ironmlx-audio-files")
        .is_none_or(|v| v != "1")
        || headers.contains_key(header::ORIGIN)
    {
        return error(denied());
    }
    let token = Uuid::new_v4().simple().to_string();
    let key = token.clone();
    let Ok(Ok(directory)) = tokio::task::spawn_blocking(move || Directory::new(&key)).await else {
        return error(storage_error());
    };
    let body = json!({"directory":directory.temp.path(), "idle_timeout_seconds":TTL.as_secs()});
    let mut jobs = registry.0.lock().unwrap();
    if jobs.len() >= MAX_JOBS {
        return error(ApiError::service_unavailable(
            "audio_job_limit",
            "Release an existing audio job first",
        ));
    }
    jobs.insert(token.clone(), Arc::new(directory));
    drop(jobs);
    let weak = Arc::downgrade(&registry.0);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let Some(jobs) = weak.upgrade() else { break };
            let removed = {
                let mut map = jobs.lock().unwrap();
                let Some(dir) = map.get(&token) else { break };
                if !expired(dir) {
                    continue;
                }
                map.remove(&token)
            };
            tokio::task::spawn_blocking(move || drop(removed));
            break;
        }
    });
    (
        StatusCode::CREATED,
        [(header::CACHE_CONTROL, "no-store")],
        Json(body),
    )
        .into_response()
}
async fn release(Extension(registry): Extension<Registry>, headers: HeaderMap) -> Response {
    let Some(token) = token(&headers) else {
        return error(denied());
    };
    let dir = {
        let mut jobs = registry.0.lock().unwrap();
        let Some(dir) = jobs.get(token) else {
            return error(denied());
        };
        if Arc::strong_count(dir) != 1 {
            return error(ApiError::from_status(
                StatusCode::CONFLICT,
                "audio_job_busy",
                "Audio job is in use",
            ));
        }
        jobs.remove(token).unwrap()
    };
    match tokio::task::spawn_blocking(move || Arc::into_inner(dir).unwrap().temp.close()).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        _ => error(storage_error()),
    }
}

impl Job {
    pub(super) fn output(job: Option<Self>, value: &str) -> Result<Option<Self>, ApiError> {
        match value {
            "bytes" => Ok(None),
            "file" => job.map(Some).ok_or_else(denied),
            _ => Err(ApiError::invalid_request(
                "invalid_audio_output",
                "Expected bytes or file",
            )),
        }
    }

    fn read(&self, name: &str, limit: usize) -> Result<Vec<u8>, ApiError> {
        if name.len() > 255
            || !name
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        {
            return Err(invalid_file());
        }
        let file: File = openat(
            &self.0.dir,
            name,
            OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC | OFlags::NOFOLLOW,
            Mode::empty(),
        )
        .map_err(|_| invalid_file())?
        .into();
        let meta = file.metadata().map_err(|_| invalid_file())?;
        if !meta.is_file() || meta.nlink() != 1 || meta.len() == 0 || meta.len() > limit as u64 {
            return Err(invalid_file());
        }
        let mut bytes = Vec::with_capacity(meta.len() as usize);
        file.take(meta.len() + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| invalid_file())?;
        if bytes.len() as u64 != meta.len() {
            return Err(invalid_file());
        }
        Ok(bytes)
    }

    pub(super) async fn input(
        job: Option<Self>,
        name: String,
        limit: usize,
    ) -> Result<Vec<u8>, ApiError> {
        let job = job.ok_or_else(denied)?;
        tokio::task::spawn_blocking(move || job.read(&name, limit))
            .await
            .map_err(|_| storage_error())?
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(super) enum Reference {
    Base64(String),
    Local {
        file_ref: String,
    },
    #[serde(skip)]
    Loaded(Vec<u8>),
}
impl Reference {
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Base64(s) if s.is_empty())
    }
    pub(super) async fn load(self, job: Option<Job>) -> Result<Self, ApiError> {
        if let Self::Local { file_ref } = self {
            Ok(Self::Loaded(
                Job::input(
                    job,
                    file_ref,
                    ironmlx_audio::DecodeLimits::default().max_encoded_bytes,
                )
                .await?,
            ))
        } else {
            Ok(self)
        }
    }
}

// Uncommitted files are removed on every error and when the async caller
// disappears while the blocking encoder still owns its request reservation.
struct Pending {
    job: Job,
    names: Vec<String>,
    manifest: Vec<Value>,
}
impl Drop for Pending {
    fn drop(&mut self) {
        for name in &self.names {
            let _ = unlinkat(&self.job.0.dir, name.as_str(), AtFlags::empty());
        }
    }
}

impl Pending {
    fn encode(&mut self, stem: &str, pcm: &PcmBuffer, wav: bool) -> Result<(), ApiError> {
        let ext = if wav { "wav" } else { "f32le" };
        let name = format!("{}-{stem}.{ext}", Uuid::new_v4().simple());
        let file = self.job.0.create(&name).map_err(|_| storage_error())?;
        self.names.push(name);
        let mut writer = BufWriter::with_capacity(65536, file);
        if wav {
            ironmlx_audio::io::write_wav(pcm, &mut writer).map_err(|_| storage_error())?;
        } else {
            pcm.validate().map_err(|_| storage_error())?;
            for sample in &pcm.samples {
                writer
                    .write_all(&sample.to_le_bytes())
                    .map_err(|_| storage_error())?;
            }
        }
        writer.flush().map_err(|_| storage_error())?;
        self.manifest.push(json!({
            "stem": stem,
            "file_ref": self.names.last().unwrap(),
            "format": if wav { "wav" } else { "pcm_f32le" },
            "sample_rate": pcm.format.sample_rate,
            "channels": pcm.format.channels,
            "frames": pcm.samples.len() / usize::from(pcm.format.channels)
        }));
        Ok(())
    }
}
pub(super) async fn publish(
    job: Job,
    tracks: Vec<(&'static str, PcmBuffer)>,
    wav: bool,
    reservation: impl Send + 'static,
) -> Result<Response, ApiError> {
    let mut pending = tokio::task::spawn_blocking(move || {
        let _reservation = reservation;
        let mut pending = Pending {
            job,
            names: vec![],
            manifest: vec![],
        };
        for (stem, pcm) in tracks {
            pending.encode(stem, &pcm, wav)?;
        }
        Ok::<_, ApiError>(pending)
    })
    .await
    .map_err(|_| storage_error())??;
    let response = (
        [(header::CACHE_CONTROL, "no-store")],
        Json(json!({"files":pending.manifest})),
    )
        .into_response();
    pending.names.clear();
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::security::{lan_api_router, local_management_router};
    use axum::body::{to_bytes, Body};
    use ironmlx_audio::PcmFormat;
    use sha2::{Digest, Sha256};
    use std::{fs, os::unix::fs::symlink, path::PathBuf};
    use tower::ServiceExt;

    fn new_job() -> Job {
        Job(Arc::new(Directory::new("test").unwrap()))
    }
    #[test]
    fn bounded_reads_stay_inside_the_original_directory() {
        let job = new_job();
        let root = job.0.temp.path();
        let other = new_job();
        let path = root.join("input.wav");
        fs::write(&path, b"123").unwrap();
        assert_eq!(job.read("input.wav", 3).unwrap(), b"123");
        assert!(job.read("input.wav", 2).is_err());
        assert!(other.read("input.wav", 4).is_err());
        symlink(&path, root.join("link")).unwrap();
        fs::create_dir(root.join("folder")).unwrap();
        for name in [
            "",
            ".credential",
            "..",
            "../input.wav",
            "/etc/hosts",
            "input.wav\0",
            "link",
            "folder",
            "https://example.com",
        ] {
            assert!(job.read(name, 1024).is_err(), "{name}");
        }
        fs::hard_link(&path, root.join("another.wav")).unwrap();
        assert!(job.read("input.wav", 4).is_err());
        assert!(job.read("another.wav", 4).is_err());
    }
    #[tokio::test]
    async fn rollback_and_exact_pcm_export() {
        let job = new_job();
        let pcm = PcmBuffer {
            format: PcmFormat {
                sample_rate: 48000,
                channels: 2,
            },
            samples: vec![0.25, -0.125],
        };
        let mut bad = pcm.clone();
        bad.samples.push(f32::NAN);
        assert!(publish(
            job.clone(),
            vec![("speech", pcm.clone()), ("music", bad)],
            false,
            ()
        )
        .await
        .is_err());
        assert_eq!(fs::read_dir(job.0.temp.path()).unwrap().count(), 1);
        let response = publish(job.clone(), vec![("sfx", pcm.clone())], false, ())
            .await
            .unwrap();
        let value: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 2048).await.unwrap()).unwrap();
        let item = &value["files"][0];
        assert_eq!(item["frames"], 1);
        assert_eq!(item["stem"], "sfx");
        assert_eq!(
            job.read(item["file_ref"].as_str().unwrap(), 8).unwrap(),
            pcm.samples
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn listener_credential_and_lifecycle() {
        let app = router().route(
            "/v1/audio/test",
            get(|Extension(_): Extension<Job>| async { "ok" }),
        );
        let local = local_management_router(app.clone());
        let lan = lan_api_router(app, Sha256::digest(b"test").into());
        let call = |app: Router, method: &str, path: &str, token: &str| {
            let mut req = Request::builder()
                .method(method)
                .uri(path)
                .header("authorization", "Bearer test")
                .header("x-ironmlx-audio-files", "1");
            if !token.is_empty() {
                req = req.header(JOB, token)
            }
            app.oneshot(req.body(Body::empty()).unwrap())
        };
        let create = call(local.clone(), "POST", PATH, "").await.unwrap();
        assert_eq!(create.status(), 201);
        let bytes = to_bytes(create.into_body(), 2048).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        let path = PathBuf::from(value["directory"].as_str().unwrap());
        let token = fs::read_to_string(path.join(".credential")).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains(&token));
        assert_eq!(
            call(lan.clone(), "POST", PATH, "").await.unwrap().status(),
            403
        );
        for (app, key, expected) in [
            (local.clone(), "invalid", 403),
            (lan, &token, 403),
            (local.clone(), &token, 200),
        ] {
            assert_eq!(
                call(app, "GET", "/v1/audio/test", key)
                    .await
                    .unwrap()
                    .status(),
                expected
            );
        }
        assert_eq!(
            call(local.clone(), "DELETE", PATH, &token)
                .await
                .unwrap()
                .status(),
            204
        );
        assert!(!path.exists());
        assert_eq!(
            call(local, "GET", "/v1/audio/test", &token)
                .await
                .unwrap()
                .status(),
            403
        );
    }

    #[tokio::test]
    async fn active_job_cannot_expire_or_be_released() {
        let registry = Registry::default();
        let job = new_job();
        registry
            .0
            .lock()
            .unwrap()
            .insert("test".into(), job.0.clone());
        *job.0.last_used.lock().unwrap() = Instant::now() - TTL;
        assert!(!expired(&job.0));
        let mut headers = HeaderMap::new();
        headers.insert(JOB, "test".parse().unwrap());
        assert_eq!(
            release(Extension(registry.clone()), headers).await.status(),
            409
        );
        drop(job);
        let map = registry.0.lock().unwrap();
        let dir = &map["test"];
        assert!(!expired(dir));
        *dir.last_used.lock().unwrap() = Instant::now() - TTL;
        assert!(expired(dir));
    }
}
