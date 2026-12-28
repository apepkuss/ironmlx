# English subtitle ASR with and without source separation

[中文对比报告](../zh-CN/benchmarks/subtitle-asr.md)

## Setup

These are local warm pipeline measurements on Apple M1 Pro (16 GPU cores, 32 GiB unified memory), macOS 26.6.2, branch base `15b1e7dc`. The installed IronMLX 0.7.2 service runs Qwen3-ASR-1.7B-8bit and Qwen3-ForcedAligner-0.6B-8bit. The release helper's SHA-256 is `833a34cfd0370419d532dbba9de676bbcb5489c7c8fb7238762188931174bb5e`. Both separators are Python MLX 0.33.0 prototypes outside the app. The direct path sends the identical 48 kHz stereo input to ASR. The HTDemucs path extracts vocals at 44.1 kHz and resamples back. Bandit extracts speech at 48 kHz. Both use FP32, one stereo chunk at a time, reflected context, Hann overlap-add and four-second hops. Their respective windows are 7.8 and 8 seconds. HTDemucs uses the same [isolated version override](htdemucs.md) as the earlier benchmark.

Requests use the [local transcription API](../audio-transcriptions-api.md) with English forced, temperature zero, no prompt, verbose JSON and word plus segment timestamps. No external speech gate was applied. Each path warms up separately. Each scored input is processed once per route, in the order direct, HTDemucs, Bandit. Wall time includes separation, resampling, float WAV serialization, local HTTP, recognition, forced alignment and JSON decoding. It excludes model loading, test assembly, scoring, translation and subtitle rendering. An output-limit failure on the last direct negative control prompted a restart with explicit error recording. The first 20 completed direct records were retained. The same failed request was repeated and its second attempt is included. The original runner SHA-256 was `fe93d1ff23bb7fbddf5a08adc9a18b11bd6768609238514fa2ff6d2ae0b65a8b`. Success handling and inference settings were unchanged.

## Inputs

- [LibriSpeech](https://www.openslr.org/12/) by V. Panayotov, G. Chen, D. Povey and S. Khudanpur, CC BY 4.0, via the [pinned Hugging Face subset](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a). Twelve recordings from one narrator were trimmed, normalized and arranged as two 24-second sequences. Each was rendered clean, with instrumental music and effects, with quieter left-panned speech under stronger backing, and with a local English song and effects. The 472 reference words are four presentations of 118 words. The single 120-second input reuses five of these scenes to check segmentation. Its score is separate.
- Six eight-second singing-only controls use the same local song from seconds 36–84. The six non-speech controls comprise silence, two instrumental excerpts, two effects excerpts and one instrumental/effects mix. Singing contains intelligible vocal content. A returned lyric still counts as a false subtitle for a dialogue-only application.
- [His Girl Friday (1940), Wikimedia Commons](https://commons.wikimedia.org/wiki/File:His_Girl_Friday_(1940).webm), approximately 05:00–05:48. The Opus DASH initialization segment and audio representation 0 chunks 76 through 87 were concatenated (SHA-256 `26f03f2481bb099cc969c76c4b73b1cdfa36d64d1c2c0b1d8813b257c6a0a806`). FFmpeg 7.1.1 decoded 47.9935 seconds of stereo PCM16 at 48 kHz. Zero padding adds 6.5 ms. The local reference was transcribed by ear before recognition. Times were estimated by listening and inspecting pauses. Rapid speech, overlapping turns, spelling choices and uncertain short interjections limit precision. One dialogue scene cannot establish performance across films.

## Scoring

Word error rate uses the sum of substitutions, deletions and insertions divided by total reference words. Normalization lowercases, removes straight and curly apostrophes, and extracts ASCII alphanumeric runs. No spelling or semantic correction is applied. The deletion rate measures missing words. A zero-hit cue has no exact reference word match in the global edit alignment. This is a proxy for missing dialogue. Timing requires both endpoint words to match exactly in all three routes, so coverage is reported alongside error. Absolute onset and offset errors use the first and last matched word boundaries. The aligner's nominal grid is 80 ms.

The controlled clips use the first and last 10 ms frames within 40 dB of the peak frame power in the clean utterance. Quiet lead-in noise affects this reference. A secondary calculation uses a 25 dB cutoff on the same clean audio, without rerunning recognition or changing the set of scored cues. The film uses independent manual boundaries. Negative controls report nonempty responses and request failures separately. The scoring output contains hashes, aggregate and per-record error counts, match indices, reference boundaries and time offsets. It omits audio, lyrics and transcript text.

## Reproduction

Use the two local ASR snapshots, the two local separation snapshots and the recorded input files. The local song stays outside Git. A different recording changes the benchmark. `MUSIC` is the instrumental WAV from the [Bandit experiment](bandit-v2-multi.md) and `BANDIT_REPORT` the report written there. `SCENE` is the decoded film WAV and `REFERENCE` a UTF-8 TSV with start seconds, end seconds and words per row. Use an empty records directory for each experiment. The runner resumes by skipping existing per-clip results. Local intermediate files include transcripts.

```sh
uv venv --python 3.12.12 .venv
source .venv/bin/activate
uv pip install mlx==0.33.0 numpy==2.5.5 scipy==1.18.1 soundfile==0.14.0 pyarrow==27.0.0 requests==2.34.2 jiwer==4.0.0 rapidfuzz==4.0.1 packaging tqdm
uv pip install --no-deps demucs-mlx==1.6.1 mlx-spectro==0.9.10 mlx-audio-io==1.3.24
export DEMUCS_MLX_ATTENTION_FP16=0
mkdir -p reports/asr
curl -fL https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet -o reports/asr/books.parquet
python scripts/benchmark_subtitle_asr.py reports/asr/books.parquet "$MUSIC" "$SONG" "$BANDIT_REPORT" reports/asr/records
python scripts/benchmark_subtitle_film.py "$SCENE" "$REFERENCE" reports/asr/records
python scripts/score_subtitle_asr.py reports/asr/records reports/asr/results.json --books reports/asr/books.parquet
```

## Results and follow-up

In the 48-second dialogue scene the direct route made 9 word errors out of 174 in 6.12 seconds. HTDemucs made 12 in 9.17 seconds and Bandit made 11 in 26.50 seconds. Across the eight controlled clips, Bandit reduced WER from 9.11% to 2.97%. HTDemucs produced 11.65%. The larger Bandit improvements were in the quieter speech and competing singing conditions. For the 120-second continuous input, Bandit reduced deletions from 12 to 2 while adding approximately 48 seconds. This supports selective separation when background audio interferes.

All three English-forced paths emitted words for all six song-only controls. On the six non-speech controls the direct and HTDemucs paths each produced five nonempty responses and one token-limit error. Bandit produced six nonempty responses. A separate diagnostic repeated only the direct non-speech requests with the language field omitted. All six returned empty text and zero words. This experiment does not establish performance with automatic language detection on dialogue or singing.

## SpaceX documentary follow-up

[Detailed Chinese analysis](../zh-CN/benchmarks/subtitle-spacex.md)

Four 48-second windows of the user-supplied [Starship – Don’t Panic](https://youtu.be/ySV9CaDPTak) cover launch communications, propulsion engineering, speech over music and sparse exclamations amid cheering. Automatic caption events informed window selection. Each local foreground dialogue reference was transcribed by ear before running the corresponding scene. The sample is purposive, with 393 reference words in 48 cues. Callsigns, acronyms, cut-off words and faint background speech are uncertain. The four clips total 192 seconds of a 1,692.448-second film.

The same setup and scoring as above yielded 42 errors in 16.71 seconds for direct recognition, 41 in 28.82 seconds for HTDemucs and 38 in 98.03 seconds for Bandit. The two separation paths helped on the first two windows and hurt on the last two. The comparison excludes Chinese translation. This sample does not support always running a separator. Each route had one word timestamp spanning more than ten seconds, including words outside the shared timing subset.

Use the environment above, FFmpeg 7.1.1, the local MKV as `MOVIE`, and a directory `REF` containing the four local reference TSVs. The recording, reference text and raw API responses remain outside the repository. The scoring output includes hashes and per-cue measurements. Each scene runs a separate warm-up per route followed by a single timed request. Two eight-second controls within the scenes are scored separately. The language diagnostic reprocesses each dialogue input, checks the float audio hashes against the timed request and omits the language field. Diagnostic timings are excluded.

```sh
set -e
export DEMUCS_MLX_ATTENTION_FP16=0
D=$(mktemp -d)
for n in 180 840 1260 1440; do
  mkdir -p "$D/$n"
  ffmpeg -v error -ss "$n" -i "$MOVIE" -t 48 -map 0:a:0 -ac 2 -ar 48000 -c:a pcm_s16le "$D/$n/scene.wav"
  python scripts/benchmark_subtitle_film.py "$D/$n/scene.wav" "$REF/spacex-$n.tsv" "$D/$n/records"
done
python scripts/benchmark_subtitle_controls.py "$D"
python scripts/benchmark_subtitle_controls.py "$D" --dialogue
python scripts/score_subtitle_documentary.py "$D" "$MOVIE" "$D/spacex.json"
```
