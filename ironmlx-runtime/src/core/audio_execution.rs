//! Bounded, worker-local audio execution sharing the process memory governor.
//! Only owned host PCM crosses the worker boundary; model/session objects never do.
pub use super::playback_priority::SpeechPlayback;
use super::{
    engine_pool::EngineLease,
    process_memory::{global_process_memory_governor, MemoryReservation},
};
use ironmlx_audio::{
    indextts25::{IndexTts25Loader, INDEXTTS25_MAX_OUTPUT_FRAMES},
    AudioError, Language, OutputPolicy, PcmChunk, ResolvedModelResources, SessionControl, TtsModel,
    TtsRequest, TtsStep, TtsSummary,
};
use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot, Notify, OwnedSemaphorePermit, Semaphore};

pub const AUDIO_QUEUE_CAPACITY: usize = 4;
pub const AUDIO_CHUNK_FRAMES: usize = 8192;
pub const AUDIO_CHANNEL_CAPACITY: usize = 8;

/// Explicit local resources, outside the immutable source snapshot. No downloads.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioModelResources {
    pub derived_resources: PathBuf,
    pub resource_lock: PathBuf,
    pub wetext_fsts: PathBuf,
    pub unidic_dir: PathBuf,
    #[serde(default)]
    pub execution: AudioExecutionLimits,
}
impl AudioModelResources {
    /// IndexTTS 2.5 resources at the layout the App prepares under the data
    /// root. Only the location is fixed here; the loader verifies contents.
    pub fn prepared_indextts25(data_root: &std::path::Path) -> anyhow::Result<Self> {
        let directory = data_root
            .join("audio/indextts25")
            .join(ironmlx_audio::indextts25::source_revision());
        let resources = Self {
            derived_resources: directory.join("derived"),
            resource_lock: directory.join("sources.json"),
            wetext_fsts: directory.join("text/wetext/fsts"),
            unidic_dir: directory.join("text/unidic-lite-1.0.8/unidic_lite/dicdir"),
            execution: AudioExecutionLimits::default(),
        };
        if !resources.resource_lock.is_file() {
            anyhow::bail!(
                "IndexTTS 2.5 reference encoder and text resources are not prepared at {}; \
                 download IndexTTS 2.5 once in the IronMLX App to prepare them, or pass \
                 --model-manifest with an explicit audio resources entry",
                directory.display()
            );
        }
        Ok(resources)
    }

    fn resolved(&self, snapshot: PathBuf) -> ResolvedModelResources {
        ResolvedModelResources {
            source_snapshot: snapshot,
            derived_resources: self.derived_resources.clone(),
            resource_lock: self.resource_lock.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioExecutionLimits {
    pub queue_timeout: Duration,
    pub first_audio_timeout: Duration,
    pub execution_timeout: Duration,
    pub slow_consumer_timeout: Duration,
    /// Output service limit in native model sample frames.
    pub max_output_frames: u64,
    pub segment_tokens: usize,
    /// Tracks an omitted JSON field until the model's sample rate is known.
    /// This marker is never serialized.
    #[doc(hidden)]
    pub max_output_frames_uses_default: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct AudioExecutionLimitsWire {
    #[serde(with = "duration_millis", rename = "queue_timeout_ms")]
    queue_timeout: Duration,
    #[serde(with = "duration_millis", rename = "first_audio_timeout_ms")]
    first_audio_timeout: Duration,
    #[serde(with = "duration_millis", rename = "execution_timeout_ms")]
    execution_timeout: Duration,
    #[serde(with = "duration_millis", rename = "slow_consumer_timeout_ms")]
    slow_consumer_timeout: Duration,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "optional_frame_limit"
    )]
    max_output_frames: Option<u64>,
    segment_tokens: usize,
}

// An omitted field uses the model default; an explicit null is still invalid.
fn optional_frame_limit<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<u64>, D::Error> {
    u64::deserialize(deserializer).map(Some)
}

impl Default for AudioExecutionLimitsWire {
    fn default() -> Self {
        Self::from(&AudioExecutionLimits::default())
    }
}
impl From<&AudioExecutionLimits> for AudioExecutionLimitsWire {
    fn from(value: &AudioExecutionLimits) -> Self {
        Self {
            queue_timeout: value.queue_timeout,
            first_audio_timeout: value.first_audio_timeout,
            execution_timeout: value.execution_timeout,
            slow_consumer_timeout: value.slow_consumer_timeout,
            max_output_frames: if value.max_output_frames_uses_default
                && value.max_output_frames == INDEXTTS25_MAX_OUTPUT_FRAMES
            {
                None
            } else {
                Some(value.max_output_frames)
            },
            segment_tokens: value.segment_tokens,
        }
    }
}
impl Serialize for AudioExecutionLimits {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        AudioExecutionLimitsWire::from(self).serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for AudioExecutionLimits {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = AudioExecutionLimitsWire::deserialize(deserializer)?;
        Ok(Self {
            queue_timeout: value.queue_timeout,
            first_audio_timeout: value.first_audio_timeout,
            execution_timeout: value.execution_timeout,
            slow_consumer_timeout: value.slow_consumer_timeout,
            max_output_frames: value
                .max_output_frames
                .unwrap_or(INDEXTTS25_MAX_OUTPUT_FRAMES),
            max_output_frames_uses_default: value.max_output_frames.is_none(),
            segment_tokens: value.segment_tokens,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AudioExecutionProfile {
    pub defaults: AudioExecutionLimits,
    pub constraints: AudioExecutionConstraints,
    pub output_frames_per_second: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AudioExecutionConstraints {
    pub deadline_ms: AudioExecutionRange,
    pub max_output_frames: AudioExecutionRange,
    pub segment_tokens: AudioExecutionRange,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AudioExecutionRange {
    pub min: u64,
    pub max: u64,
}

impl AudioExecutionProfile {
    pub fn current() -> Self {
        Self::for_sample_rate(22050)
    }
    pub fn for_sample_rate(sample_rate: u32) -> Self {
        let maximum_frames = u64::from(sample_rate) * 600;
        Self {
            defaults: AudioExecutionLimits {
                max_output_frames: maximum_frames,
                max_output_frames_uses_default: false,
                ..Default::default()
            },
            constraints: AudioExecutionConstraints {
                deadline_ms: AudioExecutionRange {
                    min: 1,
                    max: Duration::from_secs(24 * 60 * 60).as_millis() as u64,
                },
                max_output_frames: AudioExecutionRange {
                    min: 1,
                    max: maximum_frames,
                },
                segment_tokens: AudioExecutionRange { min: 6, max: 120 },
            },
            output_frames_per_second: sample_rate,
        }
    }
}
impl Default for AudioExecutionLimits {
    fn default() -> Self {
        Self {
            queue_timeout: Duration::from_secs(60),
            first_audio_timeout: Duration::from_secs(120),
            execution_timeout: Duration::from_secs(900),
            slow_consumer_timeout: Duration::from_secs(30),
            max_output_frames: INDEXTTS25_MAX_OUTPUT_FRAMES,
            max_output_frames_uses_default: true,
            segment_tokens: 120,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum AudioExecutionError {
    #[error("audio execution requires a lease for the same model worker")]
    WrongEngine,
    #[error("audio request queue is full")]
    QueueFull,
    #[error("audio {0} deadline exceeded")]
    Timeout(&'static str),
    #[error("audio worker terminated unexpectedly")]
    WorkerStopped,
    #[error("audio request cancelled")]
    Cancelled,
    #[error(transparent)]
    Memory(#[from] super::process_memory::MemoryReservationError),
    #[error(transparent)]
    Model(#[from] AudioError),
}
pub type AudioExecutionResult<T> = Result<T, AudioExecutionError>;

/// The allocation's owner must retain this reservation until consumption/drop.
/// Transport can place it inside a reference-counted byte owner.
pub struct AudioOutputChunk {
    pub chunk: PcmChunk,
    pub reservation: MemoryReservation,
}
pub enum AudioOutput {
    Chunk(AudioOutputChunk),
    Finished(TtsSummary),
}

#[derive(Default)]
struct Counts {
    active: AtomicUsize,
    queued: AtomicUsize,
    /// Woken when a request starts to run. The engine lease, which also wakes
    /// it, is taken before the request counts here.
    request_waker: OnceLock<Arc<Notify>>,
}

impl Counts {
    fn active_and_queued(&self) -> (usize, usize) {
        (
            self.active.load(Ordering::SeqCst),
            self.queued.load(Ordering::SeqCst),
        )
    }

    fn start(self: &Arc<Self>) -> Active {
        self.active.fetch_add(1, Ordering::SeqCst);
        if let Some(waker) = self.request_waker.get() {
            waker.notify_one();
        }
        Active(self.clone())
    }
}
struct Queued(Arc<Counts>);
impl Drop for Queued {
    fn drop(&mut self) {
        self.0.queued.fetch_sub(1, Ordering::SeqCst);
    }
}
struct Active(Arc<Counts>);
impl Drop for Active {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Job {
    request: TtsRequest,
    playback: SpeechPlayback,
    control: Arc<RequestControl>,
    tx: mpsc::Sender<AudioOutputChunk>,
    terminal: oneshot::Sender<AudioExecutionResult<TtsSummary>>,
    _permit: OwnedSemaphorePermit,
    _active: Active,
    _input: MemoryReservation,
    _lease: EngineLease,
}
struct RequestControl {
    cancelled: AtomicBool,
    started: Instant,
    first_audio: AtomicBool,
    limits: AudioExecutionLimits,
}
impl RequestControl {
    fn status(&self) -> AudioExecutionResult<()> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(AudioExecutionError::Cancelled);
        }
        if self.started.elapsed() >= self.limits.execution_timeout {
            return Err(AudioExecutionError::Timeout("execution"));
        }
        if !self.first_audio.load(Ordering::Acquire)
            && self.started.elapsed() >= self.limits.first_audio_timeout
        {
            return Err(AudioExecutionError::Timeout("first audio"));
        }
        Ok(())
    }
}
impl SessionControl for RequestControl {
    fn check(&self) -> ironmlx_audio::Result<()> {
        self.status().map_err(|e| match e {
            AudioExecutionError::Cancelled => AudioError::Cancelled,
            _ => AudioError::DeadlineExceeded,
        })
    }
}

/// Dropping the stream signals cancellation. Worker-owned permits, leases and
/// computation memory remain alive through the final GPU synchronization.
pub struct AudioResponse {
    rx: mpsc::Receiver<AudioOutputChunk>,
    terminal: Option<oneshot::Receiver<AudioExecutionResult<TtsSummary>>>,
    control: Arc<RequestControl>,
    completed: Option<TtsSummary>,
    done: bool,
}
impl Drop for AudioResponse {
    fn drop(&mut self) {
        self.control.cancelled.store(true, Ordering::Release);
    }
}
impl AudioResponse {
    pub async fn next(&mut self) -> AudioExecutionResult<Option<AudioOutput>> {
        if self.done {
            return Ok(None);
        }
        let first = !self.control.first_audio.load(Ordering::Acquire);
        let duration = if first {
            self.control
                .limits
                .first_audio_timeout
                .min(self.control.limits.execution_timeout)
        } else {
            self.control.limits.execution_timeout
        };
        let deadline = tokio::time::Instant::from_std(self.control.started + duration);
        match tokio::time::timeout_at(deadline, self.next_inner()).await {
            Ok(result) => result,
            Err(_) => {
                self.done = true;
                self.control.cancelled.store(true, Ordering::Release);
                Err(AudioExecutionError::Timeout(if first {
                    "first audio"
                } else {
                    "execution"
                }))
            }
        }
    }
    async fn next_inner(&mut self) -> AudioExecutionResult<Option<AudioOutput>> {
        if self.done {
            return Ok(None);
        }
        loop {
            // Failure has priority over buffered, unsent audio. Success is held
            // until every preceding chunk has been received.
            if let Some(terminal) = self.terminal.as_mut() {
                match terminal.try_recv() {
                    Ok(Ok(summary)) => {
                        self.completed = Some(summary);
                        self.terminal = None;
                    }
                    Ok(Err(error)) => {
                        self.done = true;
                        self.rx.close();
                        return Err(error);
                    }
                    Err(oneshot::error::TryRecvError::Closed) => {
                        self.done = true;
                        return Err(AudioExecutionError::WorkerStopped);
                    }
                    Err(oneshot::error::TryRecvError::Empty) => {}
                }
            }
            if self.completed.is_some() {
                if let Some(chunk) = self.rx.recv().await {
                    return Ok(Some(AudioOutput::Chunk(chunk)));
                }
                self.done = true;
                return Ok(Some(AudioOutput::Finished(self.completed.take().unwrap())));
            }
            tokio::select! {
                biased;
                result = self.terminal.as_mut().expect("pending terminal") => {
                    self.terminal = None;
                    match result {
                        Ok(Ok(summary)) => self.completed = Some(summary),
                        Ok(Err(error)) => { self.done = true; self.rx.close(); return Err(error); }
                        Err(_) => { self.done = true; return Err(AudioExecutionError::WorkerStopped); }
                    }
                }
                chunk = self.rx.recv() => {
                    if let Some(chunk) = chunk { return Ok(Some(AudioOutput::Chunk(chunk))); }
                    // Sender closes just before publishing the terminal result.
                    match self.terminal.take().expect("pending terminal").await {
                        Ok(Ok(summary)) => { self.done = true; return Ok(Some(AudioOutput::Finished(summary))); }
                        Ok(Err(error)) => { self.done = true; return Err(error); }
                        Err(_) => { self.done = true; return Err(AudioExecutionError::WorkerStopped); }
                    }
                }
            }
        }
    }
}

/// Cloneable handle to one dedicated native worker and its serial admission lane.
#[derive(Clone)]
pub struct AudioRuntime {
    inner: Arc<WorkerHandle>,
}
struct WorkerHandle {
    sender: Option<std::sync::mpsc::Sender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    execution: Arc<Semaphore>,
    counts: Arc<Counts>,
    model_weight_bytes: usize,
    limits: AudioExecutionLimits,
    breeze: bool,
}
impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            // A draining pool can release its last reference in a completed job.
            // In that case the worker exits on its next recv, on the same thread.
            if thread.thread().id() != std::thread::current().id() {
                let _ = thread.join();
            }
        }
    }
}
impl AudioRuntime {
    pub(crate) async fn load(
        snapshot: PathBuf,
        resources: AudioModelResources,
    ) -> anyhow::Result<Self> {
        let breeze = is_breeze(&snapshot)?;
        let limits =
            resources
                .execution
                .resolve_for_sample_rate(if breeze { 24000 } else { 22050 })?;
        let max_output_frames = limits.max_output_frames;
        let segment_tokens = limits.segment_tokens;
        let (sender, receiver) = std::sync::mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = oneshot::channel();
        let thread = std::thread::Builder::new()
            .name("ironmlx-audio".into())
            .spawn(move || {
                let load = || -> anyhow::Result<(Box<dyn TtsModel>, usize)> {
                    let stream = mlx::new_stream(mlx::Device::gpu(0))?;
                    mlx::set_default_stream(stream);
                    if breeze {
                        let bytes = ironmlx_audio::breeze_tts::preflight(&snapshot)? as usize;
                        return Ok((
                            Box::new(ironmlx_audio::breeze_tts::BreezeTts::load(
                                &snapshot,
                                max_output_frames,
                            )?),
                            bytes,
                        ));
                    }
                    let loader = IndexTts25Loader::new(
                        resources.wetext_fsts.clone(),
                        resources.unidic_dir.clone(),
                    )
                    .with_limits(
                        ironmlx_audio::text::TextLimits {
                            segment_tokens,
                            ..Default::default()
                        },
                        max_output_frames,
                    )?;
                    let resolved = resources.resolved(snapshot);
                    let model = loader.load_model(&resolved)?;
                    // Loading already validates every weight. Count the verified
                    // backing files without repeating multi-GB integrity hashing.
                    let mut bytes = 0usize;
                    for name in [
                        "gpt.safetensors",
                        "codec.safetensors",
                        "s2mel.safetensors",
                        "bigvgan.safetensors",
                        "model.safetensors",
                    ] {
                        bytes = bytes
                            .checked_add(usize::try_from(
                                std::fs::metadata(resolved.source_snapshot.join(name))?.len(),
                            )?)
                            .ok_or_else(|| anyhow::anyhow!("audio weight size overflow"))?;
                    }
                    for name in ["auxiliary.safetensors", "campplus.safetensors"] {
                        bytes = bytes
                            .checked_add(usize::try_from(
                                std::fs::metadata(resolved.derived_resources.join(name))?.len(),
                            )?)
                            .ok_or_else(|| anyhow::anyhow!("audio weight size overflow"))?;
                    }
                    Ok((Box::new(model), bytes))
                };
                match load() {
                    Ok((mut model, bytes)) => {
                        if ready_tx.send(Ok(bytes)).is_ok() {
                            while let Ok(job) = receiver.recv() {
                                run_job(model.as_mut(), job);
                            }
                        }
                        let _ = mlx::synchronize();
                        drop(model);
                        mlx::clear_streams();
                    }
                    Err(error) => {
                        let _ = mlx::synchronize();
                        mlx::clear_streams();
                        let _ = ready_tx.send(Err(error));
                    }
                }
            })?;
        // The pool owns this load future; a disconnected HTTP waiter must not
        // abort it. It retains snapshot and load reservations until completion.
        let bytes = ready_rx
            .await
            .map_err(|_| anyhow::anyhow!("audio loader stopped"))??;
        Ok(Self {
            inner: Arc::new(WorkerHandle {
                sender: Some(sender),
                thread: Some(thread),
                execution: Arc::new(Semaphore::new(1)),
                counts: Arc::new(Counts::default()),
                model_weight_bytes: bytes,
                limits,
                breeze,
            }),
        })
    }
    pub fn architecture(&self) -> &'static str {
        if self.inner.breeze {
            "breeze_tts"
        } else {
            "indextts25"
        }
    }
    pub fn output_format(&self) -> ironmlx_audio::PcmFormat {
        ironmlx_audio::PcmFormat {
            sample_rate: if self.inner.breeze { 24000 } else { 22050 },
            channels: 1,
        }
    }
    pub fn streaming_granularity(&self) -> &'static str {
        if self.inner.breeze {
            "incremental_waveform"
        } else {
            "segment"
        }
    }
    pub fn is_breeze(&self) -> bool {
        self.inner.breeze
    }
    pub fn model_weight_bytes(&self) -> usize {
        self.inner.model_weight_bytes
    }
    pub fn active_and_queued(&self) -> (usize, usize) {
        self.inner.counts.active_and_queued()
    }

    /// Reads the queue counters without holding the runtime, whose drop
    /// joins the worker thread.
    pub(crate) fn queue_counter(&self) -> impl Fn() -> (usize, usize) + Send + Sync + 'static {
        let counts = self.inner.counts.clone();
        move || counts.active_and_queued()
    }

    /// Stores the waker without holding the runtime. Only the first is kept.
    pub(crate) fn request_waker(&self) -> impl Fn(Arc<Notify>) + Send + Sync + 'static {
        let counts = self.inner.counts.clone();
        move |waker| {
            let _ = counts.request_waker.set(waker);
        }
    }

    pub async fn submit(
        &self,
        request: TtsRequest,
        input: MemoryReservation,
        lease: EngineLease,
    ) -> AudioExecutionResult<AudioResponse> {
        self.submit_part(request, input, lease, &SpeechPlayback::begin())
            .await
    }

    /// Submit one part of a speech whose parts are played back to back.
    pub async fn submit_part(
        &self,
        request: TtsRequest,
        input: MemoryReservation,
        lease: EngineLease,
        playback: &SpeechPlayback,
    ) -> AudioExecutionResult<AudioResponse> {
        match lease.engine() {
            super::engine_pool::EngineVariant::Audio(runtime)
                if Arc::ptr_eq(&runtime.inner, &self.inner) => {}
            _ => return Err(AudioExecutionError::WrongEngine),
        }
        let permit = match self.inner.execution.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                self.inner
                    .counts
                    .queued
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                        (n < AUDIO_QUEUE_CAPACITY).then_some(n + 1)
                    })
                    .map_err(|_| AudioExecutionError::QueueFull)?;
                let queued = Queued(self.inner.counts.clone());
                let permit = tokio::time::timeout(
                    self.inner.limits.queue_timeout,
                    self.inner.execution.clone().acquire_owned(),
                )
                .await
                .map_err(|_| AudioExecutionError::Timeout("queue"))?
                .map_err(|_| AudioExecutionError::WorkerStopped)?;
                drop(queued);
                permit
            }
        };
        let active = self.inner.counts.start();
        let control = Arc::new(RequestControl {
            cancelled: AtomicBool::new(false),
            started: Instant::now(),
            first_audio: AtomicBool::new(false),
            limits: self.inner.limits.clone(),
        });
        let (tx, rx) = mpsc::channel(AUDIO_CHANNEL_CAPACITY);
        let (terminal, terminal_rx) = oneshot::channel();
        let response = AudioResponse {
            rx,
            terminal: Some(terminal_rx),
            control: control.clone(),
            completed: None,
            done: false,
        };
        let job = Job {
            request,
            control,
            tx,
            terminal,
            playback: playback.clone(),
            _permit: permit,
            _active: active,
            _input: input,
            _lease: lease,
        };
        self.inner
            .sender
            .as_ref()
            .ok_or(AudioExecutionError::WorkerStopped)?
            .send(job)
            .map_err(|_| AudioExecutionError::WorkerStopped)?;
        Ok(response)
    }
}

fn run_job(model: &mut dyn TtsModel, job: Job) {
    let Job {
        request,
        control,
        tx,
        terminal,
        playback,
        _permit,
        _active,
        _input,
        _lease,
    } = job;
    let governor = global_process_memory_governor();
    // Keep reservations outside the unwind boundary through synchronization.
    governor.sample_process();
    let format = model.capabilities().output_format;
    let computation_bytes = if format.sample_rate == 24000 { 4 } else { 32 } * 1024 * 1024 * 1024;
    let reservation = governor.try_reserve_prefill(computation_bytes, "audio computation");
    let result = match reservation.as_ref() {
        Ok(_) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> AudioExecutionResult<TtsSummary> {
                control.status()?;
                let playback = playback.part();
                let mut session = model.start(request, control.as_ref())?;
                let mut frames = 0u64;
                loop {
                    control.status()?;
                    let step = session.advance().map_err(|e| {
                        control
                            .status()
                            .err()
                            .unwrap_or(AudioExecutionError::Model(e))
                    })?;
                    match step {
                        TtsStep::Progress => {}
                        TtsStep::Finished(summary) => {
                            if frames == 0 || frames != summary.total_frames {
                                return Err(AudioExecutionError::WorkerStopped);
                            }
                            return Ok(summary);
                        }
                        TtsStep::Audio(chunk) => {
                            if chunk.start_frame != frames
                                || chunk.pcm.samples.is_empty()
                                || chunk.pcm.samples.len() > AUDIO_CHUNK_FRAMES
                                || chunk.pcm.format.channels != 1
                                || chunk.pcm.format != format
                            {
                                return Err(AudioExecutionError::WorkerStopped);
                            }
                            frames += chunk.pcm.samples.len() as u64;
                            playback.produced(Duration::from_secs_f64(
                                chunk.pcm.samples.len() as f64 / f64::from(format.sample_rate),
                            ));
                            governor.sample_process();
                            // f32 PCM plus its s16 transport representation, including
                            // Vec allocation capacity, remains reserved across send.
                            let reservation = governor.try_reserve(
                                chunk.pcm.samples.capacity() * 4 + chunk.pcm.samples.len() * 2,
                                "audio output chunk",
                            )?;
                            let mut output = AudioOutputChunk { chunk, reservation };
                            let started = Instant::now();
                            loop {
                                control.status()?;
                                match tx.try_send(output) {
                                    Ok(()) => {
                                        control.first_audio.store(true, Ordering::Release);
                                        break;
                                    }
                                    Err(mpsc::error::TrySendError::Closed(_)) => {
                                        return Err(AudioExecutionError::Cancelled)
                                    }
                                    Err(mpsc::error::TrySendError::Full(value)) => output = value,
                                }
                                playback.set_blocked(true);
                                if started.elapsed() >= control.limits.slow_consumer_timeout {
                                    return Err(AudioExecutionError::Timeout("slow consumer"));
                                }
                                std::thread::park_timeout(Duration::from_millis(5));
                            }
                            playback.set_blocked(false);
                        }
                    }
                }
            },
        ))
        .unwrap_or(Err(AudioExecutionError::WorkerStopped)),
        Err(_) => Err(AudioExecutionError::Memory(
            reservation.as_ref().err().unwrap().clone(),
        )),
    };
    let result = match mlx::synchronize() {
        Ok(()) => result,
        Err(e) => Err(AudioExecutionError::Model(e.into())),
    };
    drop(reservation);
    governor.sample_process();
    drop(tx);
    if let Err(error) = &result {
        tracing::warn!(%error, "audio request failed");
    }
    let _ = terminal.send(result);
    // Drop the lease away from the model-owning thread, so draining/unload can
    // join that thread without self-join. GPU work has already synchronized.
    std::thread::spawn(move || drop((_lease, _input, _active, _permit)));
}

/// Construct the agreed request after bounded native input decoding.
pub fn speech_request(
    text: String,
    reference: ironmlx_audio::PcmBuffer,
    stream: bool,
) -> TtsRequest {
    TtsRequest {
        text,
        reference,
        language: Language::Auto,
        seed: None,
        breeze: None,
        output_policy: if stream {
            OutputPolicy::Chunks
        } else {
            OutputPolicy::Collect
        },
    }
}

impl AudioExecutionLimits {
    /// Resolve only omitted limits, preserving every explicit frame count.
    pub fn resolve_for_sample_rate(&self, sample_rate: u32) -> anyhow::Result<Self> {
        let mut resolved = self.clone();
        if resolved.max_output_frames_uses_default
            && resolved.max_output_frames == INDEXTTS25_MAX_OUTPUT_FRAMES
        {
            resolved.max_output_frames = u64::from(sample_rate) * 600;
        }
        resolved.max_output_frames_uses_default = false;
        resolved.validate_for_sample_rate(sample_rate)?;
        Ok(resolved)
    }
    pub fn validate(&self) -> anyhow::Result<()> {
        self.validate_for_sample_rate(22050)
    }
    pub fn validate_for_sample_rate(&self, sample_rate: u32) -> anyhow::Result<()> {
        let profile = AudioExecutionProfile::for_sample_rate(sample_rate);
        let maximum_deadline = Duration::from_millis(profile.constraints.deadline_ms.max);
        if [
            self.queue_timeout,
            self.first_audio_timeout,
            self.execution_timeout,
            self.slow_consumer_timeout,
        ]
        .iter()
        .any(|value| *value > maximum_deadline)
            || self.queue_timeout.is_zero()
            || self.first_audio_timeout.is_zero()
            || self.execution_timeout.is_zero()
            || self.slow_consumer_timeout.is_zero()
            || self.max_output_frames == 0
            || self.max_output_frames > profile.constraints.max_output_frames.max
            || !(profile.constraints.segment_tokens.min as usize
                ..=profile.constraints.segment_tokens.max as usize)
                .contains(&self.segment_tokens)
        {
            anyhow::bail!(
                "audio execution settings must satisfy the runtime profile: {:?}",
                profile.constraints
            );
        }
        Ok(())
    }
}
mod duration_millis {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;
    pub fn serialize<S: Serializer>(value: &Duration, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u64(
            value
                .as_millis()
                .try_into()
                .map_err(serde::ser::Error::custom)?,
        )
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Duration, D::Error> {
        Ok(Duration::from_millis(u64::deserialize(deserializer)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn execution_profile_is_the_validation_source_of_truth() {
        let profile = AudioExecutionProfile::current();
        assert_eq!(
            profile.defaults,
            AudioExecutionLimits::default()
                .resolve_for_sample_rate(22050)
                .unwrap()
        );
        assert_eq!(profile.constraints.deadline_ms.min, 1);
        assert_eq!(profile.constraints.deadline_ms.max, 86_400_000);
        assert_eq!(profile.constraints.max_output_frames.max, 13_230_000);
        assert_eq!(profile.output_frames_per_second, 22_050);
        assert_eq!(
            profile.constraints.segment_tokens,
            AudioExecutionRange { min: 6, max: 120 }
        );
        profile.defaults.validate().unwrap();
    }

    #[test]
    fn model_frame_defaults_preserve_explicit_values_and_json_round_trips() {
        for json in ["{}", r#"{"queue_timeout_ms":1234}"#] {
            let limits: AudioExecutionLimits = serde_json::from_str(json).unwrap();
            assert_eq!(
                limits
                    .resolve_for_sample_rate(24000)
                    .unwrap()
                    .max_output_frames,
                14400000
            );
            assert_eq!(
                limits
                    .resolve_for_sample_rate(22050)
                    .unwrap()
                    .max_output_frames,
                13230000
            );
            let saved = serde_json::to_value(&limits).unwrap();
            assert!(saved.get("max_output_frames").is_none());
            assert!(saved.get("max_output_frames_uses_default").is_none());
            let restored: AudioExecutionLimits = serde_json::from_value(saved).unwrap();
            assert_eq!(
                restored
                    .resolve_for_sample_rate(24000)
                    .unwrap()
                    .max_output_frames,
                14400000
            );
        }
        let explicit: AudioExecutionLimits =
            serde_json::from_str(r#"{"max_output_frames":13230000}"#).unwrap();
        assert_eq!(
            explicit
                .resolve_for_sample_rate(24000)
                .unwrap()
                .max_output_frames,
            13230000
        );
        let saved = serde_json::to_value(&explicit).unwrap();
        assert_eq!(saved["max_output_frames"], 13230000);
        let restored: AudioExecutionLimits = serde_json::from_value(saved).unwrap();
        assert_eq!(
            restored
                .resolve_for_sample_rate(24000)
                .unwrap()
                .max_output_frames,
            13230000
        );
        let resolved_default = AudioExecutionLimits::default()
            .resolve_for_sample_rate(24000)
            .unwrap();
        let saved = serde_json::to_value(&resolved_default).unwrap();
        assert_eq!(saved["max_output_frames"], 14400000);
        let restored: AudioExecutionLimits = serde_json::from_value(saved).unwrap();
        assert_eq!(
            restored
                .resolve_for_sample_rate(24000)
                .unwrap()
                .max_output_frames,
            14400000
        );
        let zero: AudioExecutionLimits =
            serde_json::from_str(r#"{"max_output_frames":0}"#).unwrap();
        assert!(zero.resolve_for_sample_rate(24000).is_err());
        assert!(zero.resolve_for_sample_rate(22050).is_err());
        assert!(
            serde_json::from_str::<AudioExecutionLimits>(r#"{"max_output_frames":null}"#).is_err()
        );
    }

    #[test]
    fn breeze_profile_uses_native_output_rate() {
        let profile = AudioExecutionProfile::for_sample_rate(24000);
        assert_eq!(profile.defaults.max_output_frames, 14400000);
        assert_eq!(profile.output_frames_per_second, 24000);
        assert!(profile.defaults.validate_for_sample_rate(24000).is_ok());
        assert!(profile.defaults.validate().is_err());
        assert!(serde_json::from_str::<AudioModelResources>("{}").is_ok());
    }

    fn response(
        limits: AudioExecutionLimits,
    ) -> (
        AudioResponse,
        mpsc::Sender<AudioOutputChunk>,
        oneshot::Sender<AudioExecutionResult<TtsSummary>>,
    ) {
        let control = Arc::new(RequestControl {
            cancelled: AtomicBool::new(false),
            started: Instant::now(),
            first_audio: AtomicBool::new(false),
            limits,
        });
        let (tx, rx) = mpsc::channel(8);
        let (terminal, terminal_rx) = oneshot::channel();
        (
            AudioResponse {
                rx,
                terminal: Some(terminal_rx),
                control,
                completed: None,
                done: false,
            },
            tx,
            terminal,
        )
    }
    #[tokio::test]
    async fn unexpected_worker_exit_is_an_error_not_eof() {
        let (mut output, tx, terminal) = response(Default::default());
        drop((tx, terminal));
        assert!(matches!(
            output.next().await,
            Err(AudioExecutionError::WorkerStopped)
        ));
        assert!(output.next().await.unwrap().is_none());
    }
    #[tokio::test]
    async fn first_audio_deadline_cancels_a_worker_without_releasing_its_resources() {
        let limits = AudioExecutionLimits {
            first_audio_timeout: Duration::from_millis(5),
            ..Default::default()
        };
        let (mut output, _tx, _terminal) = response(limits);
        let control = output.control.clone();
        assert!(matches!(
            output.next().await,
            Err(AudioExecutionError::Timeout("first audio"))
        ));
        assert!(control.cancelled.load(Ordering::Acquire));
    }
    #[tokio::test]
    async fn execution_deadline_remains_active_after_first_audio() {
        let limits = AudioExecutionLimits {
            execution_timeout: Duration::from_millis(5),
            ..Default::default()
        };
        let (mut output, _tx, _terminal) = response(limits);
        output.control.first_audio.store(true, Ordering::Release);
        assert!(matches!(
            output.next().await,
            Err(AudioExecutionError::Timeout("execution"))
        ));
    }
    #[tokio::test]
    async fn a_started_request_wakes_the_metrics_when_it_is_counted() {
        let counts = Arc::new(Counts::default());
        let waker = Arc::new(Notify::new());
        counts.request_waker.set(waker.clone()).unwrap();
        let active = counts.start();
        tokio::time::timeout(Duration::from_millis(50), waker.notified())
            .await
            .expect("woken");
        assert_eq!(counts.active_and_queued(), (1, 0));
        drop(active);
        assert_eq!(counts.active_and_queued(), (0, 0));
    }
    #[test]
    fn dropping_consumer_cancels_its_worker() {
        let (output, _tx, _terminal) = response(Default::default());
        let control = output.control.clone();
        drop(output);
        assert!(control.cancelled.load(Ordering::Acquire));
    }
    #[test]
    fn policy_configuration_uses_milliseconds_and_rejects_invalid_limits() {
        let limits: AudioExecutionLimits =
            serde_json::from_str(r#"{"queue_timeout_ms":1234,"max_output_frames":22050}"#).unwrap();
        assert_eq!(limits.queue_timeout, Duration::from_millis(1234));
        assert!(limits.validate().is_ok());
        assert!(
            serde_json::from_str::<AudioExecutionLimits>(r#"{"queue_timeout_ms":null}"#).is_err()
        );
        assert!(serde_json::from_str::<AudioExecutionLimits>(r#"{"unknown":1}"#).is_err());
        assert!(AudioExecutionLimits {
            max_output_frames: 600 * 22050 + 1,
            ..limits
        }
        .validate()
        .is_err());
    }
}

/// Metadata-only routing; inference resources are validated by the Breeze loader.
pub fn is_breeze(path: &std::path::Path) -> anyhow::Result<bool> {
    if !path.join("config.json").is_file() {
        return Ok(false);
    }
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
    Ok(config.get("model_type").and_then(|v| v.as_str()) == Some("breeze_tts"))
}
