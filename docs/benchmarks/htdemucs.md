# HTDemucs and Bandit v2 Multi on Apple M1 Pro

[中文对比与结论](../zh-CN/benchmarks/htdemucs.md) · [Bandit baseline](bandit-v2-multi.md)

## Results

At a common eight-second window and four-second hop, HTDemucs processed 120 seconds in 7.44 seconds and Bandit in 46.35 seconds. Their MLX peaks were 2.64 and 1.69 GiB respectively. Bandit achieved 17.68 and 14.62 dB dialogue SNR on the centered and quieter left-panned scenes, compared with 16.67 and 11.49 dB for HTDemucs. On this fixture, Bandit is the stronger candidate for offline dubbing and HTDemucs for previews. The native 7.8-second HTDemucs window took 6.92 seconds with a four-second hop, with less than 0.01 dB change in dialogue SNR.

## Matched comparison

The two standalone Python MLX probes use the same M1 Pro (16 GPU cores, 32 GiB unified memory), macOS 26.6.2, Git base `15b1e7dc`, Python 3.12.12, MLX 0.33.0, NumPy 2.5.5 and SciPy 1.18.1. Bandit measurements and stereo diagnostics come from the previous run. The new HTDemucs measurements use FP32 attention. These compare specific implementations, including a Python-stepped recurrent network and a package with optimized Metal kernels. The earlier Bandit one-second run partly overlapped CPU reference work. Each setting was timed once. MLX peak allocation excludes NumPy buffers. Both scripts hold full recordings in host memory.

The probe loads the [single-model HTDemucs checkpoint](https://huggingface.co/mlx-community/demucs-mlx/tree/d4519e24ddc2dd4a11d56a193092433d852c3961) directly from the local snapshot. It strictly loads the 573 tensors after stripping the bag prefix. It uses the network's internal normalization. The script verifies the exact music file and generated reference waveforms against the recorded SHA-256 values before starting. The 120 seconds consist of two 12-second scenes repeated five times. Speech, music and transient noise have separate references. Each scene uses the same three synthetic English speech clips. Repeats measure sustained throughput and edge effects. They are not independent evidence about different speakers, languages or real productions.

- The common comparison uses eight-second windows with one- and four-second hops. HTDemucs overrides the configured duration in memory for this test. We also measure both hops at the trained 7.8 seconds and a separate 7.8-second package path using `apply_model`, 25% overlap, a single shift, seed 237 and batch size one. The last path has different chunking and compilation, so its timing stands alone.
- The matched passes use reflected context, a periodic Hann taper and overlap normalization. Each invocation processes one stereo window. HTDemucs consumes stereo jointly. Bandit treats the channels as separate batch items. The HTDemucs clock includes resampling the stereo input from 48 to 44.1 kHz, all four tracks back to 48 kHz, and all windowing and accumulation. Loading, warm-up, scoring, file I/O and the optional two-track subtraction are excluded. Window timings omit track-level resampling.
- For each scene we average five waveform SNR scores in dB, including gain errors. The reference for dialogue is isolated speech. The reference for background is music plus effects. We compare `vocals` with `speech`, and `drums + bass + other` with `music + sfx`. We independently score the 48 kHz mixture minus estimated speech for both models. No HTDemucs output maps directly to isolated sound effects. Spatial diagnostics include absolute interchannel level difference error and SNR of the left-minus-right background signal.
- Single-window profiles contain one warm-up and three timed calls. The CPU check restores the convolution layouts, group normalization keys and packed QKV weights of the [PyTorch implementation](https://github.com/facebookresearch/demucs). All local tensors are consumed, with strict loading. Both models see the same native-rate window before any overlap-add. The extra stage profiles synchronize before and after the cross-transformer, so their three entries measure the portions before, within and after it separately.

## Reproduction

Run from the repository root. Set `MUSIC` to the same local 12-second WAV retained from the Bandit test, and `BANDIT_REPORT` to the report that `benchmark_bandit.py` wrote for it. The benchmark stops if the WAV differs from the one in that report. The weights, WAV and reports stay outside Git. The scripts accept `--snapshot PATH` to override the local IronMLX cache path.

The [demucs-mlx package](https://pypi.org/project/demucs-mlx/1.6.1/) specifies MLX 0.32.3 or newer within 0.32.x. Start with the supported environment.

```sh
uv venv --python 3.12.12 .venv
source .venv/bin/activate
uv pip install mlx==0.32.3 numpy==2.5.5 scipy==1.18.1 demucs-mlx==1.6.1 mlx-spectro==0.9.10 mlx-audio-io==1.3.24
uv pip check
mkdir -p reports/htdemucs
DEMUCS_MLX_ATTENTION_FP16=1 python scripts/benchmark_htdemucs.py "$MUSIC" "$BANDIT_REPORT" reports/htdemucs/supported.json
```

For the matched MLX 0.33.0 experiment use an isolated second environment. Only this comparison deliberately overrides the package's MLX upper bound. The default attention run changes the attention kernel to FP16 while retaining FP32 weights and projections. Set `--save DIRECTORY` on the benchmark to retain four-stem NumPy predictions with shape `(4, 2, 5760000)`.

```sh
uv venv --python 3.12.12 .venv-matched
source .venv-matched/bin/activate
uv pip install mlx==0.33.0 numpy==2.5.5 scipy==1.18.1 torch==2.16.0 torchaudio==2.11.1 demucs==4.0.1 safetensors==0.8.0 packaging tqdm
uv pip install --no-deps demucs-mlx==1.6.1 mlx-spectro==0.9.10 mlx-audio-io==1.3.24
DEMUCS_MLX_ATTENTION_FP16=1 python scripts/benchmark_htdemucs.py "$MUSIC" "$BANDIT_REPORT" reports/htdemucs/attention-fp16.json
DEMUCS_MLX_ATTENTION_FP16=0 python scripts/benchmark_htdemucs.py "$MUSIC" "$BANDIT_REPORT" reports/htdemucs/attention-fp32.json
DEMUCS_MLX_ATTENTION_FP16=0 python scripts/check_htdemucs_reference.py "$MUSIC" > reports/htdemucs/reference.json
```
