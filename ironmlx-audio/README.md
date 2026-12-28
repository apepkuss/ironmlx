# ironmlx-audio developer reference

[简体中文](README.zh-CN.md)

Native audio model infrastructure for IronMLX. The crate owns PCM values,
audio decoding/encoding, reference waveform preparation, text preparation,
component weight loading and native IndexTTS 2.5 / Breeze TTS 2 speech synthesis.

```mermaid
flowchart TD
    audio[ironmlx-audio] --> core[ironmlx-core]
    audio --> mlx[mlx]
    core --> mlx
    mlx --> sys[mlx-sys]
```

Production dependencies exclude the HTTP server, inference runtime, LLM/VLM
library, Python and automatic resource downloads. Scheduling, model leases,
process memory reservations and transport cancellation belong to the runtime.

For server registration, WAV responses and PCM streaming, see the
[speech API contract](../docs/audio-speech-api.md).

## Qwen3-ASR recognition

Native `qwen3_asr::Qwen3Asr` supports the published 0.6B and 1.7B affine 8-bit
checkpoints: 128-bin Whisper features, convolutional audio encoder and cached
Qwen3 text decoder. Tokenization, feature extraction and inference use Rust/MLX;
Python is only used for reference comparisons during development.

Use `ironmlx transcribe` or OpenAI-compatible `POST /v1/audio/transcriptions`.
The offline profile accepts mono/stereo WAV, FLAC and MP3 with automatic long-audio segmentation,
converts to 16 kHz, and returns text with automatic or explicit language selection.
See [Speech recognition API](../docs/audio-transcriptions-api.md) for usage and bounds.

## Public interfaces

| Interface | Responsibility |
| --- | --- |
| `PcmFormat`, `PcmBuffer`, `PcmChunk` | Owned interleaved finite f32 audio; chunk positions count frames. Validate at boundaries. |
| `AudioIo`, `io::NativeAudioIo` | Decode bounded audio files identified by bytes; encode PCM s16le and RIFF WAV. |
| `signal::prepare_reference` | Validate the entire reference, average stereo channels, crop its first 15 seconds and derive 16 kHz / 22050 Hz mono waveforms. |
| `text::IndexTts25TextFrontend` | Resolve language, normalize, apply pronunciation annotations, segment and produce both frontend and canonical GPT token sequences. |
| `resources::{ComponentSpec, inspect_component, load_component}` | Verify digest, exact keys, offsets, shapes and dtypes; load into core's `WeightMap`. Loading also rejects non-finite weights. |
| `features::{reference_mel, speaker_fbank, semantic_features}` | Fixed reference mel, Kaldi fbank and SeamlessM4T features with padding masks. |
| `indextts25::{IndexTts25ReferenceEncoder, ReferenceConditioning}` | Verified worker-local reference encoding and opaque evaluated conditioning tensors. |
| `resources::derived` | Verify and load immutable offline auxiliary artifacts. |
| `TtsModel`, `TtsSession`, `SessionControl` | Exclusive worker-local model/session ownership, finite computation advances, cancellation/deadline checks and ordered audio/terminal results. |
| `indextts25::{IndexTts25Loader, IndexTts25}` | Inspect all required resources and construct the native worker-local synthesizer. |
| `TtsLoader`, `ResolvedModelResources` | Construct models from explicit local snapshot, auxiliary artifact and resource-lock paths. |

The native synthesis path includes GPT autoregressive generation, EnhancedCodecV25,
S2Mel length regulation and 25-step flow matching, and BigVGAN V2. HTTP routes,
scheduling and process-wide admission remain responsibilities of their callers.
A component inspection covers only that component; the concrete loader inspects
the complete synthesis resource set.

## Fixed IndexTTS 2.5 profile

Resource revisions, hashes, conversion mapping and external asset identities
are recorded in `resources/indextts25/sources.json`; tensor schemas are stored
alongside it. Main weights use the published fp16 checkpoint, with the w2v-BERT
component retaining its original f32 weights. Auxiliary tensor conversion is
performed offline. Immutable snapshots are never rewritten by this library.

The text frontend uses the published 60509-token vocabulary and its exact
special-token ordering. The vocabulary's empty-byte entry at rank 48474 is
retained. GPT canonicalization removes existing IDs 0/1 before adding one
BOS/EOS pair; the 60510-row embedding is not cropped to vocabulary size.

Languages are Chinese, English, Japanese, Spanish and Arabic. WeText 0.1.2
FSTs and UniDic-lite 1.0.8 files are verified before loading. English/Chinese
follow the upstream wrapper, including its limited `'s` expansion; WeText's
optional general contractions expansion is disabled. Japanese uses native
MeCab surface segmentation, with `g2p_ratio=0`. Spanish uses the fixed basic
normalization profile without NeMo. Auto language selection is a script
heuristic; plain Latin text reports ambiguity and Arabic/CJK mixtures require
an explicit language.

Text defaults: 65536 input bytes, 262144 normalized bytes, 120 tokens per
segment (including language prefix), 602 canonical positions per segment,
16384 total canonical tokens and 256 segments. Protected pronunciation
annotations stay whole and fail if they exceed position capacity. FST work
is bounded to 262144 states, 1048576 arcs and 4194304 relaxations, with
cancellation checks during traversal. Shortest-path relaxation compares exact
f32 values to preserve WeText preferences smaller than rustfst's KDELTA.

The IO profile accepts RIFF WAV PCM 16/24/32 and IEEE float32, FLAC and MPEG
Layer III audio. Input Base64 uses the standard alphabet with canonical padding.
WAV structure, complete MP3 frame envelopes and FLAC decoded frame counts/checksums
are checked; unsupported codecs are rejected. MP3 free-format bitrate is unsupported.
Default file and decoded PCM limits are 16 MiB and 48 MiB. Reference preparation
accepts 1–60 seconds, 8–96 kHz and mono/stereo, and derives both target rates
from the same cropped waveform. Resampling uses the torchaudio default Hann
sinc kernel, width 6 and rolloff 0.99, with ceil output length.

PCM output quantizes `sample * 32768`, rounds half values away from zero and
saturates to signed 16-bit little-endian. WAV and raw PCM share the same encoder.
`write_wav` / `write_pcm_s16le` accept a caller-owned `Write` sink so storage
limits and ownership can be supplied by the runtime.

## Loading and synthesis

`IndexTts25Loader::new(wetext_fsts, unidic_dir)` takes explicit directories for
`wetext/fsts` and `unidic_lite/dicdir`. `ResolvedModelResources` supplies the
immutable main snapshot, the verified auxiliary artifact directory, and a copy
of `resources/indextts25/sources.json`. The resource lock must match the embedded
profile; it cannot override model hashes or tensor schemas. `inspect` reports
missing or mismatched resources. `load_model` additionally constructs the text
frontend and checks finite weights. GPT/S2Mel arrays shared with the reference
encoder retain the same storage rather than loading duplicate copies.

Set `MLX_ENABLE_TF32=0` **before any MLX initialization in the process**. The
library requires this setting and never changes the process-wide MLX mode.
A successful resource inspection does not verify that startup condition.

`TtsModel::start` creates an exclusive session without synthesizing the request.
`advance` prepares reference/text, advances one GPT token or CFM Euler step, or
runs a bounded codec/vocoder phase. Model layer loops also check `SessionControl`.
Callers pull the next advance only when they can accept its result; the library
creates no threads or unbounded output channel. A single GPU dispatch is not
preemptible, so cancellation takes effect at the next computation checkpoint.
`Finished` and every error are terminal, and dropping the session releases its
exclusive model borrow.

The fixed profile uses temperature 0.8, top-k 30, top-p 0.8, repetition penalty
10, at most 1500 GPT generation steps per segment, 25 CFM steps, guidance 0.7,
duration factor 1 and speed 1. Each request owns its PRNG key; seeded sampling
uses explicit Gumbel-max so MLX's categorical implementation changes cannot
silently change the sampler. Reproducibility still requires fixed model,
software and hardware. Sampling ends at EOS; exhausting the step budget is an
error. After EOS, if more than 30 silence tokens (ID 52) occurred, each silence
run is limited to 10 tokens, following the fixed reference.

Both output policies use the same generation and postprocessing path. Segments
are peak-normalized if needed, clipped to [-0.99, 0.99], and separated by 4410
zero samples (200 ms). Output is finite f32, 22050 Hz mono. Empty or non-finite
waveforms fail. `Chunks` emits each completed segment before starting the next;
`Collect` buffers the request until generation completes. Both return nonempty
`Audio` blocks of at most 8192 frames with continuous `start_frame` offsets.
The default output limit is 600 seconds, including inter-segment silence;
`with_limits` configures text and output policies. Output overflow returns
`GenerationLimitExceeded`, never a successful truncated result.

Streaming granularity is **Segment**. The current path completes codec decoding
and non-causal flow matching for the whole segment before vocoding. Cutting a completed segment
into transport blocks does not provide token-by-token waveform generation.
The library does not advertise `IncrementalWaveform`.

### Memory ownership

`ResourceReport::static_tensor_bytes` counts verified checkpoint tensor payloads
once per component, including unused checkpoint tensors retained by the loader.
It excludes CPU text resources, MLX allocator caches, temporary computation
buffers and output. It is not a process memory estimate or an admission decision.
Reference conditioning exposes its evaluated logical tensor payload size.

Sessions retain one reference-conditioning set and one segment's generation
state. GPT KV caches grow with the text prefix and semantic sequence; flow
matching includes the reference mel and generated mel frames (bounded to 6452
combined frames). Attention workspace grows quadratically with this length.
The vocoder accepts at most 5160 generated mel frames. `Chunks` retains only
the current segment's PCM; `Collect` additionally retains at most the configured
whole-request f32 output (52,920,000 sample bytes at the default limit).
Collection reserves capacity explicitly before appending. Returned chunks are
owned by the caller and are no longer session buffers.

The runtime must budget CPU resources, reference and request buffers, transient
MLX workspace, allocator cache and consumer-owned audio in its shared governor.
`mlx::memory::snapshot()` exposes process-wide MLX allocator counters; logical
tensor sizes alone cannot account for shared storage, views or temporary kernels.
This crate does not create a second process-level governor.

## Verification

Run the regular library tests with the repository's MLX build environment:

```sh
cargo test -p ironmlx-audio
cargo test -p mlx --test audio_ops
cargo clippy -p ironmlx-audio --all-targets -- -D warnings
```

Numerical fixtures cover WAV/FLAC/MP3 decoding, seven torchaudio resampling
ratios, and multilingual text/segmentation/token parity. Resource tests cover
hash/schema/missing-file failures and non-finite weights. MLX tests compare
convolution against scalar reference calculations and FFT against a direct DFT.

The explicit real-resource tests require these environment variables:

- `IRONMLX_INDEXTTS25_SNAPSHOT`: pinned main snapshot directory.
- `IRONMLX_WETEXT_FSTS`: extracted `wetext/fsts` directory.
- `IRONMLX_UNIDIC_DIR`: extracted `unidic_lite/dicdir` directory.

```sh
cargo test -p ironmlx-audio --test text_reference -- --ignored
cargo test -p ironmlx-audio --test resources real_component_loading -- --ignored
```

These tests execute native Rust/C++ paths. Python packages are used only to
generate reference fixtures, not by the tests or library. Large external
resources are not bundled with source. See `NOTICE.md` for provenance.
Fixture regeneration and pinned Python verification dependencies are documented
in `tests/fixtures/README.md`.

## Reference encoding

`IndexTts25ReferenceEncoder::inspect(snapshot, derived)` reports missing or
mismatched reference resources. `load` verifies all required tensors before
constructing the encoder. `encode` accepts decoded PCM and a `SessionControl`,
then derives reference mel, normalized w2v-BERT `hidden_states[17]`, CAMPPlus
style, emotion, GPT conditioning and S2Mel length-regulator `prompt_condition`.
`ReferenceConditioning` keeps model tensors private and exposes frame counts
and evaluated tensor payload bytes for accounting. It is not synthesized audio.
Execution is exclusive to its owning worker; cancellation is checked during
feature frames and between evaluated network layers. A single MLX kernel is
not preemptible. Source references use the existing 1–60 second validation and
first-15-second crop; network inputs remain bounded to that crop.

Reference encoding requires `MLX_ENABLE_TF32=0` **before process MLX
initialization**. The loader rejects a missing/different environment value.
MLX caches this setting, so changing the environment after initialization does
not establish the required precision. The caller owns process configuration;
this library does not mutate it. This is the numerically verified profile for
float32 reference encoders on hardware supporting TF32.

See [offline audio tools](tools/README.md) for conversion and baseline regeneration.
For explicit full-chain parity tests, supply the pinned snapshot plus:

- `IRONMLX_INDEXTTS25_DERIVED`: verified converted auxiliary directory.
- `IRONMLX_REFERENCE_FEATURES`: real speech feature baseline file.
- `IRONMLX_REFERENCE_DIRECTORY`: directory containing all three encoder baselines.
- `IRONMLX_REFERENCE_ENCODERS`: one encoder baseline for isolated network tests.

```sh
MLX_ENABLE_TF32=0 cargo test --locked -p ironmlx-audio real_reference_pipeline_parity -- --ignored --nocapture
cargo test --locked -p ironmlx-audio --test derived_resources -- --include-ignored
cargo test --locked -p ironmlx-audio --test features -- --include-ignored --nocapture
```

Regular tests include a synthetic spectral baseline without external resources.
Real-resource tests are opt-in and must be run explicitly before claiming
numerical reference-encoder acceptance.

### Synthesis numerical and session tests

The offline `tools/reference_gpt.py`, `tools/reference_acoustic.py` and
`tools/reference_synthesis.py` scripts use the fixed upstream revision and
explicit random keys. Acoustic/full-generation baselines require Python MLX
0.32.2 to match the native backend's FP16 kernel selection. Generated model
outputs and real audio belong outside the source tree's tracked fixtures.

In addition to the resource variables above, set:

- `IRONMLX_INDEXTTS25_DERIVED`: verified auxiliary artifact directory.
- `IRONMLX_REFERENCE_GPT`: GPT prefill/cache/sampling safetensors baseline.
- `IRONMLX_REFERENCE_ACOUSTIC`: codec, length regulator, flow and vocoder baseline.
- `IRONMLX_REFERENCE_SYNTHESIS`: complete sampled sequences and waveform baseline.
- `IRONMLX_REFERENCE_FEATURES`: feature baseline containing `speech_1s.wave16`.

```sh
cargo test -p ironmlx-audio --lib real_complete_generation_parity -- --ignored --nocapture
cargo test -p ironmlx-audio --lib real_session_error_boundaries -- --ignored --nocapture
cargo test -p ironmlx-audio --test synthesis -- --ignored --nocapture
```

The complete-generation test checks Chinese/English sampled sequences through
EOS and component/waveform numerical agreement. Session tests check multisegment
output, identical seeded collect/chunk samples, continuous block offsets,
cancellation during model computation, terminal reuse and output limits. Set
`IRONMLX_SYNTHESIS_OUTPUT` to an untracked directory to save test WAV files.
These tests do not establish HTTP behavior, subjective voice quality or an
end-to-end latency SLA.

## App resource integration

The App orchestrates resource preparation and download validation; these are not
production dependencies of the audio crate. User-facing voice configuration and
model settings are documented in [the user guide](../docs/user-guide.md#speech-synthesis).

### Repository contract

The supported reference is
[`mlx-community/IndexTTS-2.5-fp16`](https://huggingface.co/mlx-community/IndexTTS-2.5-fp16/tree/65644cd70da15309ffeb74aa03f3686bb04e3eb1):

| File | Purpose |
| --- | --- |
| `config.json`, `config.yaml` | Model configuration |
| `model_manifest.json`, `conversion_report.json` | Component manifest and conversion record |
| `gpt.safetensors` | UnifiedVoice GPT |
| `codec.safetensors` | Speech codec |
| `s2mel.safetensors` | S2Mel |
| `bigvgan.safetensors` | Vocoder |
| `model.safetensors` | w2v-BERT speech frontend, not the GPT weights |
| `multilingual_zh_ja_yue_char_del.tiktoken` | tiktoken vocabulary; no `tokenizer.json` |
| `feat1.pt`, `feat2.pt`, `wav2vec2bert_stats.pt` | Timbre, emotion and feature statistics; extracted through fixed storage mappings without executing pickle |
| `README.md`, `LICENSE*` | Repository documentation and licenses |

Recognition requires `model_family=IndexTTS`, `model_version=2.5` and
`format_version=1` in the manifest, cross-checked against the configuration version
and vocabulary path. The four component filenames come from the manifest, and
their sizes must match the remote inventory for the pinned revision. Missing
components, vocabulary or auxiliary files are rejected before weight download so
an incomplete snapshot is never published.

The App reuses its pinned commit, SHA-256 / Git blob verification, resumable
downloads, disk reservation, download queue, journal and atomic publication flow.
Model files are stored under:

```text
~/.ironmlx/models/huggingface/<owner>--<repo>/snapshots/<commit>/
```

### Automatic resource preparation

`.ironmlx-snapshot.json` records `model_type=indextts2_5`,
`artifact_role=tts` and the complete download inventory. The inference resource
profile uses pinned versions and SHA-256 checks for:

- The five safetensors components, configuration and vocabulary from the main model.
- CAMPPlus auxiliary weights and the w2v-BERT configuration, reusing the w2v-BERT weights already present in the main model.
- Natively rebuilt timbre, emotion, statistics and CAMPPlus safetensors.
- WeText 0.1.2 FST data, the UniDic-lite 1.0.8 dictionary, provenance records and licenses.

Auxiliary download caches and prepared resources are stored under
`~/.ironmlx/audio/indextts25/`. The App verifies pinned inputs and outputs, prepares
them in a temporary directory, then publishes the complete directory. It does not
modify the model snapshot or execute Python or pickle from downloaded packages.
Resumable download caches remain available for retries, while cancellation or
failure never publishes a ready state.

Model-file integrity and inference-resource readiness are checked independently.
Missing or changed resources are shown as not ready; the model becomes loadable
after preparation succeeds. The native loader verifies the resources again when
loading them.

### App integration verification

Ordinary regression checks do not require model files:

```sh
swift test -c release --package-path ironmlx-app
node scripts/tests/test-dashboard-tts.mjs
```

Real download acceptance uses an isolated data directory and the Release download
helper explicitly:

```sh
IRONMLX_TEST_DOWNLOAD_INDEXTTS=1 \
IRONMLX_TEST_DOWNLOAD_ROOT=/absolute/path/to/isolated-data \
IRONMLX_TEST_DOWNLOAD_BACKEND=/absolute/path/to/IronMLX.app/Contents/Helpers/ironmlx \
swift test -c release --package-path ironmlx-app --filter indexTTSLiveDownloadUsingAppService
```

Then use the same isolated directory to verify saved App configuration, model
loading, backend restart recovery and the WAV/PCM endpoints:

```sh
IRONMLX_TEST_DOWNLOAD_ROOT=/absolute/path/to/isolated-data \
IRONMLX_AUDIO_APP_BUNDLE=/absolute/path/to/IronMLX.app \
IRONMLX_AUDIO_APP_REFERENCE=/absolute/path/to/reference.wav \
swift test -c release --package-path ironmlx-app --filter audioAppLoadsAndRestoresFromSavedConfigurationWithBundle
```

Native Qwen3-ForcedAligner affine 8-bit inference uses the shared audio/text backbone and a separate timestamp classification head. `Qwen3Asr::align` accepts audio plus supplied text. The server exposes independent alignment and fixed ASR-plus-alignment workflows; see the same API contract for language units, limits and timestamp precision.

## Bandit v2 Multi source separation

`bandit::Bandit::load` opens the SHA-256-verified FP32 checkpoint on its worker.
`separate` accepts an interleaved `PcmBuffer`, a nonempty list of distinct
`Stem` values and a `SessionControl`. It returns 48 kHz tracks in request order.
All stems share the 64 band projections and 16 bidirectional GRU layers per
eight-second window. Only selected complex mask heads and inverse transforms
run. The spectral frame hop is 512 samples and the offline window hop is four
seconds. See the [source separation API](../docs/audio-separations-api.md).

## Nemotron 3 speaker diarization

`diarization::NemotronDiarization` loads the published Nemotron 3 BF16 MLX
checkpoint, with strict configuration/tensor validation and no Python runtime.
The native implementation uses a feature-stacking RoPE encoder and bounded
arrival-order speaker cache/FIFO state. It supports eight speaker activity
channels at 10 ms resolution, including simultaneous activity.

`diarize` accepts owned PCM and resamples it to mono 16 kHz; `Options` controls
threshold, minimum turn duration, gap merging and latency preset. The progress
callback receives the absolute starting frame and native activity probabilities.
The returned `Diarization` has recording duration, active-label count, speaker
turns and an RTTM formatter.

For incremental PCM, call `init_stream(options)` and repeatedly call
`feed(&mut state, samples, false, control)` with finite mono 16 kHz samples.
Flush once with `feed(&mut state, &[], true, control)`. PCM partitions do not
reset speaker identity or time, and a finished state rejects further input.
`offline`, `low`, `very_low`, and `ultra_low` match the documented cache/window
presets; all retain bounded PCM history and encoder context. Models/states belong
to one native worker, not the HTTP task.

The managed runtime adds queue/memory admission, cancellation, deadlines and
model leases. The [recognition and diarization API](../docs/audio-transcriptions-api.md)
exposes independent JSON/RTTM/file-SSE, the Qwen3 three-model workflow and optional
Realtime WebSocket speaker labels. `DiarizationRuntime::start_stream` retains
worker-local caches across turns; `DiarizationStream::snapshot` flushes a copy
without consuming the live right context. Dropping a stream cancels its work and
releases its cache reservation and model lease.
The APIs label speakers; they do not identify people or extract separate voices.

## Breeze TTS 2

`breeze_tts::BreezeTts` supports the two mlx-community Breeze-TTS-2 MLX
snapshots: BF16 and MXFP8 (8 bits, group size 32). `preflight` checks the local
resource layout; `preflight_model_metadata` validates configuration before weights
are downloaded. The independent `audio_tokenizer/model.safetensors` is mandatory
and contains both the reference encoder and waveform decoder. No IndexTTS
auxiliary weights, WeText FSTs or Japanese dictionary are needed.

The native pipeline uses a bidirectional T5Gemma2 text encoder, Qwen3 backbone,
16-codebook depth generation and a Qwen3-TTS codec. Output is finite mono f32 at
24000 Hz. `BreezeOptions` selects reference-free voice design (`instructions`),
voice cloning (`reference` plus exact `ref_text`), or directed cloning (both).
English and Chinese are supported, including the checkpoint's inline vocal-event
tokens. References are resampled to mono 24 kHz and are used in full, up to 60
seconds, so their transcript remains aligned. Instruction and reference text are
limited to 16384 UTF-8 bytes each; the assembled model prompt is bounded to 8192
positions. Text is split at newlines or 600 characters, with at most 256 segments.

The depth decoder evaluates its residual once per 12-layer pass. Each layer
still checks for cancellation and updates its own KV cache. Text and backbone
stacks evaluate groups of up to 12 layers for dense GPU inputs of up to 512
positions per forward pass. Longer inputs, CPU and quantized models retain
per-layer evaluation. Only `breeze-profile` builds accept
`IRONMLX_BREEZE_DEPTH_GROUP` (1, 2, 4, 6 or 12, default 12). To compare all
five settings with byte-for-byte PCM checks, run
[`benchmark_breeze_tts.py`](../scripts/benchmark_breeze_tts.py) with
`--depth-groups` and the profiling binary. This loads five copies of the model.

With dense BF16 weights on GPU, two-branch CFG batches the conditional and
unconditional rows at each depth position. The projection kernel shares weight
reads and preserves single-row accumulation order. Each row has its own KV
history. Output heads run separately and the 15 codebooks are sampled in order.
The backbone keeps separate prompts of potentially different lengths. CPU,
quantized and single-branch requests keep their original execution paths.

Each `depth_cfg` profile call covers both rows. At the default group size,
initialization and 15 codebook steps require 16 layer-group evaluations per
frame, down from 32 across `depth_cond` and `depth_uncond` for serial CFG.

Only the first codebook can signal EOS. Read that ID immediately and pass
each subsequent lazy ID to the next depth embedding in sampling order.
A negative ID flags non-finite logits. Embedding lookups use a safe index
until frame validation rejects the entire frame before backbone or codec use.
This reduces sampling readbacks from 32 to two per frame. In profiles,
`heads_and_validation` measures graph construction and `sampling` includes
the initial EOS read. Deferred work runs in the next depth pass or in
`frame_readback`. Compare the combined time across these stages.

Each loaded model retains at most one reference embedding (16 MiB tensor
limit) and one associated prompt snapshot (64 MiB of KV and hidden tensors)
in memory. Changing the sample rate, channels, PCM samples or transcript
replaces the voice and invalidates its snapshot. A snapshot hit requires
the same text segment, instructions and CFG branch count. Reference-free
requests bypass both caches. Sampling, generated frames and codec history
remain request-local. Unloading the model releases both entries.

In profiling records, `voice_hit` indicates reference reuse and `prefill_hits`
counts matching segments. Skipped stages may be absent. Measure first use,
new text with the same voice and exact repeats separately. Run the opt-in
`cached_voice_switch_and_cancel` test with a local snapshot to verify cache
replacement and cancellation. The next backbone update runs before sampling
the next frame, allowing completed audio to be returned first.

Streaming emits waveform after every four code frames (320 ms of generated
audio), preserving convolution history, transposed-convolution overlap and codec
attention state. This duration describes chunk size, not wall-clock latency.
Collect mode buffers the same incremental decode path. Both modes use a
request-local random key, cancellation checkpoints, continuous sample offsets and
a native-frame output cap (default service policy: 600 seconds). Reaching a token
or output limit fails explicitly; it does not return a successful truncation.
Dropping or terminating a session resets codec state.

Real acceptance tests are opt-in and use local files:

```sh
export IRONMLX_BREEZE_SNAPSHOT=/absolute/path/to/model/snapshot
export IRONMLX_BREEZE_REFERENCE=/absolute/path/to/network-reference.safetensors
MLX_ENABLE_TF32=0 cargo test -p ironmlx-audio --lib breeze_tts::tests::real_network_parity -- --ignored --nocapture
MLX_ENABLE_TF32=0 cargo test -p ironmlx-audio --lib breeze_tts::tests::real_synthesis_acceptance -- --ignored --nocapture
# BF16 on Metal only
MLX_ENABLE_TF32=0 cargo test --release -p ironmlx-audio --lib breeze_tts::tests::real_depth_cfg_parity -- --ignored --exact --test-threads=1
```

Run each command once per precision variant. Set `IRONMLX_BREEZE_OUTPUT` to save
synthesis WAV evidence. See the offline tools for the pinned Python baseline.
Network parity checks Chinese/English token IDs, projected text, backbone logits,
all fifteen depth heads and cached next-frame output. This verifies numerical
agreement, not perceptual voice quality or an end-to-end latency guarantee.
