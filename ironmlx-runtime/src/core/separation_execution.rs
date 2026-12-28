//! Serialized, cancellable source separation. MLX arrays stay on the owning thread.
use super::{
    engine_pool::{EngineLease, EngineVariant},
    process_memory::{global_process_memory_governor, MemoryReservation},
    runtime_usage::{ModelRuntimeUsageCounters, ModelRuntimeUsageSnapshot},
};
use ironmlx_audio::{
    bandit::{Bandit, Stem},
    AudioError, PcmBuffer, SessionControl,
};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::{oneshot, OwnedSemaphorePermit};

pub const SEPARATION_QUEUE_CAPACITY: usize = 4;

#[derive(Debug, thiserror::Error)]
pub enum SeparationError {
    #[error("separation worker unavailable")]
    Unavailable,
    #[error("separation queue full")]
    Full,
    #[error("separation requires the same model lease")]
    WrongEngine,
    #[error("separation timeout")]
    Timeout,
    #[error("{0}")]
    Memory(String),
    #[error("{0}")]
    Inference(#[from] anyhow::Error),
}
type Reply = Result<Vec<PcmBuffer>, SeparationError>;
pub struct SeparationRequest {
    pub pcm: PcmBuffer,
    pub stems: Vec<Stem>,
    pub input_memory: Arc<MemoryReservation>,
    pub input_slot: Arc<OwnedSemaphorePermit>,
}

#[derive(Default)]
struct Counts {
    pending: AtomicUsize,
    active: AtomicUsize,
}
impl Counts {
    fn current(&self) -> (usize, usize) {
        let active = self.active.load(Ordering::SeqCst);
        (
            active,
            self.pending.load(Ordering::SeqCst).saturating_sub(active),
        )
    }
}

struct Job {
    request: SeparationRequest,
    reply: oneshot::Sender<Reply>,
    deadline: Instant,
    counts: Arc<Counts>,
    _lease: EngineLease,
}
impl SessionControl for Job {
    fn check(&self) -> ironmlx_audio::Result<()> {
        if self.reply.is_closed() {
            return Err(AudioError::Cancelled);
        }
        if Instant::now() >= self.deadline {
            return Err(AudioError::DeadlineExceeded);
        }
        Ok(())
    }
}
impl Job {
    fn run(&self, model: &Bandit) -> Reply {
        self.check().map_err(|_| SeparationError::Timeout)?;
        let governor = global_process_memory_governor();
        governor.sample_process();
        let _reservation = governor
            .try_reserve(3 * 1024 * 1024 * 1024, "Bandit separation inference")
            .map_err(|e| SeparationError::Memory(e.to_string()))?;
        let result = model.separate(&self.request.pcm, &self.request.stems, self);
        mlx::synchronize().map_err(anyhow::Error::from)?;
        self.check().map_err(|_| SeparationError::Timeout)?;
        Ok(result?)
    }
}

struct Worker {
    sender: Option<mpsc::SyncSender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    counts: Arc<Counts>,
    weight_bytes: usize,
    usage: ModelRuntimeUsageCounters,
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(thread) = self.thread.take() {
            if thread.thread().id() != std::thread::current().id() {
                let _ = thread.join();
            }
        }
    }
}

#[derive(Clone)]
pub struct SeparationRuntime {
    inner: Arc<Worker>,
}

impl SeparationRuntime {
    pub(crate) async fn load(path: PathBuf) -> anyhow::Result<Self> {
        let (sender, receiver) = mpsc::sync_channel::<Job>(SEPARATION_QUEUE_CAPACITY);
        let (ready_tx, ready_rx) = oneshot::channel();
        let counts = Arc::new(Counts::default());
        let thread = std::thread::Builder::new()
            .name("ironmlx-separation".into())
            .spawn(move || {
                let load = || -> anyhow::Result<_> {
                    let device = mlx::Device::gpu(0);
                    mlx::set_default_device(device);
                    mlx::set_default_stream(mlx::new_stream(device)?);
                    Bandit::load(&path)
                };
                let model = match load() {
                    Ok(model) => model,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                if ready_tx.send(Ok(model.weight_bytes())).is_err() {
                    return;
                }
                while let Ok(job) = receiver.recv() {
                    job.counts.active.store(1, Ordering::SeqCst);
                    let result = job.run(&model);
                    job.counts.active.store(0, Ordering::SeqCst);
                    job.counts.pending.fetch_sub(1, Ordering::SeqCst);
                    let _ = job.reply.send(result);
                }
                let _ = mlx::synchronize();
            })?;
        let weight_bytes = ready_rx.await??;
        Ok(Self {
            inner: Arc::new(Worker {
                sender: Some(sender),
                thread: Some(thread),
                counts,
                weight_bytes,
                usage: Default::default(),
            }),
        })
    }
    pub fn active_and_queued(&self) -> (usize, usize) {
        self.inner.counts.current()
    }
    pub(crate) fn queue_counter(&self) -> impl Fn() -> (usize, usize) + Send + Sync + 'static {
        let counts = self.inner.counts.clone();
        move || counts.current()
    }
    pub fn usage(&self) -> ModelRuntimeUsageSnapshot {
        self.inner.usage.snapshot(false)
    }
    pub fn model_weight_bytes(&self) -> usize {
        self.inner.weight_bytes
    }
    pub async fn separate(&self, request: SeparationRequest, lease: EngineLease) -> Reply {
        if !matches!(lease.engine(),EngineVariant::Separation(runtime) if Arc::ptr_eq(&runtime.inner,&self.inner))
        {
            return Err(SeparationError::WrongEngine);
        }
        let timeout = Duration::from_secs(
            180 + 2 * request.pcm.samples.len() as u64
                / u64::from(request.pcm.format.channels.max(1))
                / u64::from(request.pcm.format.sample_rate.max(1)),
        );
        let (reply, rx) = oneshot::channel();
        let sender = self
            .inner
            .sender
            .as_ref()
            .ok_or(SeparationError::Unavailable)?;
        let counts = self.inner.counts.clone();
        counts.pending.fetch_add(1, Ordering::SeqCst);
        sender
            .try_send(Job {
                request,
                reply,
                deadline: Instant::now() + timeout,
                counts,
                _lease: lease,
            })
            .map_err(|e| {
                self.inner.counts.pending.fetch_sub(1, Ordering::SeqCst);
                match e {
                    mpsc::TrySendError::Full(_) => SeparationError::Full,
                    mpsc::TrySendError::Disconnected(_) => SeparationError::Unavailable,
                }
            })?;
        tokio::time::timeout(timeout, rx)
            .await
            .map_err(|_| SeparationError::Timeout)?
            .map_err(|_| SeparationError::Unavailable)?
    }
}
