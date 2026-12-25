//! Lets realtime audio keep ahead of its playback on a shared GPU.
//!
//! A producer reports how much audio it has generated. Text generation calls
//! [`before_prefill_chunk`] and [`before_decode_step`] between its GPU
//! submissions and waits there while some producer's audio is not far enough
//! ahead of its playback position. Only the time of the submissions changes,
//! never their contents. Without a running producer a call costs one load.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Text generation waits below this much audio ahead of playback ...
const LOW: Duration = Duration::from_millis(100);
/// ... until there is this much.
const HIGH: Duration = Duration::from_millis(150);
/// One wait never lasts longer, whatever the producer does.
const MAX_WAIT: Duration = Duration::from_secs(10);
/// A producer that has nothing to play for this long in total while text
/// generation waits for it cannot reach realtime on this machine, or needs
/// long to start. Waiting for it longer would only stall the text.
const STARVED_LIMIT: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(1);

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static PLAYBACKS: Mutex<Vec<Playback>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Default)]
struct Playback {
    id: u64,
    /// When the audio generated so far has all been played; `None` before
    /// the first audio.
    plays_until: Option<Instant>,
    audio: Duration,
    /// The producer waits for something other than the GPU.
    blocked: bool,
    starved: Duration,
    yields: u32,
    yielded: Duration,
    /// Waiting before this moment is in `yielded` and `starved` already;
    /// several generation threads can wait at once.
    counted_until: Option<Instant>,
}

impl Playback {
    fn produced(&mut self, now: Instant, audio: Duration) {
        // Playback that ran dry resumes with the new audio.
        let from = self.plays_until.map_or(now, |until| until.max(now));
        self.plays_until = Some(from + audio);
        self.audio += audio;
    }

    fn lead(&self, now: Instant) -> Duration {
        self.plays_until
            .map_or(Duration::ZERO, |until| until.saturating_duration_since(now))
    }

    /// Some generation thread waited from `from` until `now`.
    fn waited(&mut self, from: Instant, now: Instant) {
        let from = self.counted_until.map_or(from, |until| until.max(from));
        let span = now.saturating_duration_since(from);
        self.yielded += span;
        if self.lead(now).is_zero() {
            self.starved += span;
        }
        self.counted_until = Some(from.max(now));
    }

    fn needs_gpu(&self, now: Instant, level: Duration) -> bool {
        !self.blocked && self.starved < STARVED_LIMIT && self.lead(now) < level
    }
}

fn playbacks() -> MutexGuard<'static, Vec<Playback>> {
    PLAYBACKS.lock().unwrap_or_else(|error| error.into_inner())
}

/// One running producer; dropping it releases waiting work.
pub(crate) struct PlaybackProducer(u64);

impl PlaybackProducer {
    pub(crate) fn begin() -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let mut playbacks = playbacks();
        playbacks.push(Playback {
            id,
            ..Playback::default()
        });
        ACTIVE.store(playbacks.len(), Ordering::Release);
        Self(id)
    }

    fn update(&self, change: impl FnOnce(&mut Playback)) {
        if let Some(playback) = playbacks().iter_mut().find(|p| p.id == self.0) {
            change(playback);
        }
    }

    pub(crate) fn produced(&self, audio: Duration) {
        self.update(|playback| playback.produced(Instant::now(), audio));
    }

    /// Whether the producer currently waits for its consumer or for input,
    /// so that nothing has to make way for it.
    pub(crate) fn set_blocked(&self, blocked: bool) {
        self.update(|playback| playback.blocked = blocked);
    }

    /// The next part of one speech starts. Each part may take a moment to
    /// its first audio, so it gets the whole allowance again.
    fn resume(&self) {
        self.update(|playback| {
            playback.blocked = false;
            playback.starved = Duration::ZERO;
        });
    }
}

/// One playback that consecutive audio requests produce together: audio that
/// is still to be played when a part ends counts for the next part, and
/// nothing makes way between parts.
#[derive(Clone)]
pub struct SpeechPlayback(Arc<PlaybackProducer>);

impl SpeechPlayback {
    pub fn begin() -> Self {
        let producer = PlaybackProducer::begin();
        producer.set_blocked(true);
        Self(Arc::new(producer))
    }

    pub(crate) fn part(&self) -> SpeechPart {
        self.0.resume();
        SpeechPart(self.0.clone())
    }
}

/// The running part of a [`SpeechPlayback`]; dropping it ends the part.
pub(crate) struct SpeechPart(Arc<PlaybackProducer>);

impl std::ops::Deref for SpeechPart {
    type Target = PlaybackProducer;

    fn deref(&self) -> &PlaybackProducer {
        &self.0
    }
}

impl Drop for SpeechPart {
    fn drop(&mut self) {
        self.0.set_blocked(true);
    }
}

impl Drop for PlaybackProducer {
    fn drop(&mut self) {
        let ended = {
            let mut playbacks = playbacks();
            let index = playbacks.iter().position(|p| p.id == self.0);
            let ended = index.map(|index| playbacks.swap_remove(index));
            ACTIVE.store(playbacks.len(), Ordering::Release);
            ended
        };
        if let Some(playback) = ended.filter(|playback| playback.yields > 0) {
            tracing::info!(
                audio_ms = playback.audio.as_millis() as u64,
                yields = playback.yields,
                yielded_ms = playback.yielded.as_millis() as u64,
                starved_ms = playback.starved.as_millis() as u64,
                "text generation made way for audio playback"
            );
        }
    }
}

/// How long one prompt token took in the last measured prefill chunk. Starts
/// at a slow value: too long a wait costs a moment once, too short a one
/// interrupts the audio.
static PREFILL_TOKEN_NS: AtomicU64 = AtomicU64::new(250_000);
/// Smaller chunks say little about the time per token.
const MEASURED_CHUNK_TOKENS: usize = 256;

#[derive(Clone, Copy)]
struct RunningChunk {
    prefill: u64,
    start: usize,
    tokens: usize,
    started: Instant,
}

thread_local! {
    /// The prefill chunk this generation thread submitted last.
    static RUNNING: Cell<Option<RunningChunk>> = const { Cell::new(None) };
}

fn record(chunk: RunningChunk) {
    let ns = chunk.started.elapsed().as_nanos() / chunk.tokens.max(1) as u128;
    // A chunk that was refused before it ran takes next to no time.
    if chunk.tokens >= MEASURED_CHUNK_TOKENS && ns >= 1_000 {
        PREFILL_TOKEN_NS.store(u64::try_from(ns).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
}

/// Identifies one prefill to [`before_prefill_chunk`] where its request has
/// no id at hand.
pub(crate) fn new_prefill() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed) | 1 << 63
}

/// Call before each chunk of `prefill`, which begins at prompt position
/// `start` and is `tokens` long over all its rows. The
/// audio must outlast the chunk, because its producer hardly advances while
/// the chunk holds the GPU.
pub(crate) fn before_prefill_chunk(
    prefill: u64,
    start: usize,
    tokens: usize,
    cancelled: &dyn Fn() -> bool,
) {
    // The time since a chunk of another prefill may have been idle time, and
    // a chunk planned again at the same position has not run.
    let ran = |chunk: &RunningChunk| chunk.prefill == prefill && chunk.start < start;
    if let Some(chunk) = RUNNING.take().filter(ran) {
        record(chunk);
    }
    let expected = PREFILL_TOKEN_NS
        .load(Ordering::Relaxed)
        .saturating_mul(tokens as u64);
    make_way(Duration::from_nanos(expected), cancelled);
    RUNNING.set(Some(RunningChunk {
        prefill,
        start,
        tokens,
        started: Instant::now(),
    }));
}

/// Call before each decode step or window.
pub(crate) fn before_decode_step(cancelled: &dyn Fn() -> bool) {
    if let Some(chunk) = RUNNING.take() {
        record(chunk);
    }
    make_way(Duration::ZERO, cancelled);
}

/// Wait while a running producer needs the GPU to stay ahead of its playback
/// for the next submission, which takes `next`.
fn make_way(next: Duration, cancelled: &dyn Fn() -> bool) {
    if ACTIVE.load(Ordering::Acquire) == 0 {
        return;
    }
    let begin = Instant::now();
    let mut polled = begin;
    let mut level = LOW + next;
    loop {
        let now = Instant::now();
        {
            let mut playbacks = playbacks();
            let first = polled == begin;
            let mut waiting = false;
            for playback in playbacks.iter_mut() {
                if !playback.needs_gpu(now, level) {
                    continue;
                }
                waiting = true;
                if first {
                    playback.yields += 1;
                }
                playback.waited(polled, now);
            }
            if !waiting {
                return;
            }
        }
        if now - begin >= MAX_WAIT || cancelled() {
            return;
        }
        level = HIGH + next;
        polled = now;
        std::thread::sleep(POLL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    #[test]
    fn lead_counts_audio_not_played_yet() {
        let start = Instant::now();
        let mut playback = Playback::default();
        assert!(playback.needs_gpu(start, LOW));
        playback.produced(start, 200 * MS);
        assert_eq!(playback.lead(start + 50 * MS), 150 * MS);
        assert!(!playback.needs_gpu(start + 50 * MS, LOW));
        assert!(playback.needs_gpu(start + 150 * MS, LOW));
        // Playback that ran dry resumes with the next audio instead of
        // having to make up for the gap first.
        playback.produced(start + 500 * MS, 120 * MS);
        assert_eq!(playback.lead(start + 500 * MS), 120 * MS);
    }

    #[test]
    fn a_producer_that_waits_or_cannot_keep_up_needs_no_gpu() {
        let now = Instant::now();
        let blocked = Playback {
            blocked: true,
            ..Playback::default()
        };
        assert!(!blocked.needs_gpu(now, LOW));
        let slow = Playback {
            starved: STARVED_LIMIT,
            ..Playback::default()
        };
        assert!(!slow.needs_gpu(now, LOW));
    }

    #[test]
    fn threads_that_wait_together_count_once() {
        let start = Instant::now();
        let mut playback = Playback::default();
        playback.waited(start, start + 10 * MS);
        playback.waited(start + 5 * MS, start + 12 * MS);
        playback.waited(start + 2 * MS, start + 11 * MS);
        playback.waited(start + 20 * MS, start + 21 * MS);
        assert_eq!(playback.starved, 13 * MS);
        assert_eq!(playback.yielded, 13 * MS);
    }

    #[test]
    #[serial_test::serial(playback_priority)]
    fn parts_of_a_speech_share_its_playback() {
        let state = |speech: &SpeechPlayback, now| {
            let playbacks = playbacks();
            let playback = playbacks.iter().find(|p| p.id == speech.0 .0).unwrap();
            (playback.needs_gpu(now, LOW), playback.starved)
        };
        let speech = SpeechPlayback::begin();
        let now = Instant::now();
        assert!(!state(&speech, now).0, "no part runs yet");
        let part = speech.part();
        assert!(state(&speech, now).0);
        part.produced(Duration::from_secs(5));
        part.update(|playback| playback.starved = STARVED_LIMIT);
        drop(part);
        let part = speech.part();
        // The next part starts with 5 s of audio in hand and its own allowance.
        assert_eq!(state(&speech, now), (false, Duration::ZERO));
        assert!(state(&speech, now + Duration::from_secs(6)).0);
        drop(part);
        assert!(!state(&speech, now + Duration::from_secs(6)).0);
    }

    #[test]
    #[serial_test::serial(playback_priority)]
    fn generation_waits_for_audio_and_not_for_a_slow_or_ended_producer() {
        let elapsed = |f: &dyn Fn()| {
            let begin = Instant::now();
            f();
            begin.elapsed()
        };
        let step = || before_decode_step(&|| false);

        let producer = PlaybackProducer::begin();
        producer.produced(Duration::from_secs(5));
        assert!(elapsed(&step) < 100 * MS);
        producer.set_blocked(true);
        assert!(elapsed(&step) < 100 * MS);
        drop(producer);

        // Audio arriving ends the wait.
        let producer = PlaybackProducer::begin();
        let waited = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(200 * MS);
                producer.produced(Duration::from_secs(5));
            });
            elapsed(&step)
        });
        assert!((150 * MS..1500 * MS).contains(&waited), "{waited:?}");
        drop(producer);

        // A producer that never delivers holds text generation up once.
        let producer = PlaybackProducer::begin();
        let waited = elapsed(&step);
        assert!(waited >= STARVED_LIMIT && waited < MAX_WAIT, "{waited:?}");
        assert!(elapsed(&step) < 100 * MS);
        drop(producer);

        let producer = PlaybackProducer::begin();
        assert!(elapsed(&|| before_decode_step(&|| true)) < 100 * MS);
        drop(producer);
        assert_eq!(ACTIVE.load(Ordering::Acquire), 0);
    }
}
