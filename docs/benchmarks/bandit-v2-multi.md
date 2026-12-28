# Bandit v2 Multi on Apple M1 Pro

[简体中文实测结果](../zh-CN/benchmarks/bandit-v2-multi.md)

## Results

Processing 120 seconds of stereo took 192.35 seconds with the default one-second hop and 46.35 seconds with a four-second hop. Median FP32 time per eight-second window was 1.540 seconds, with 92.4% spent in recurrent blocks. Using FP16 only in the GRUs reduced the single-window median to 1.306 seconds.

With the four-second hop, dialogue SNR improved by 16.05 dB for centered speech and 19.78 dB for quieter left-panned speech. The two dialogue scores were within 0.10 dB of the default hop. Combined background SNR reached 16.01 and 19.70 dB. Isolated effects reached only about 2.2 and 2.3 dB. Prioritize offline dialogue and background extraction and validate on real film audio before offering separate music and effects controls.

## Scope and method

This standalone Python feasibility probe uses the [MLX checkpoint](https://huggingface.co/wangzi6224/bandit-v2-multi-mlx/tree/3e950cf9823139fd8aa5e89a3576189c4c4f9ffc) in the IronMLX model store. The app treated this model as download-only at the time of this probe. See the [native Rust/MLX API results](../zh-CN/benchmarks/bandit-native.md) for the subsequent integration. The run used an Apple M1 Pro with 16 GPU cores and 32 GiB unified memory on macOS 26.6.2, base commit `15b1e7dc`. The measurement file includes the probe, weights, configuration, music and fixture hashes.

The FP32 probe uses SciPy for a 2048-point STFT and inverse STFT with 512-sample shifts, reflected centering and window-energy normalization. MLX Metal runs the 64 band projections, 16 alternating bidirectional GRU blocks and three complex mask heads. Both directions share a batched step, with input projections computed across all frames. Each recurrent block ends in a synchronization. The first profile is warm-up. Remaining profiles record the first eight seconds three times. The 18 values per profile are the front end, 8 alternating pairs of time and band blocks, then the mask heads and reconstruction. Block timing includes normalization, recurrence, output projection, residual and synchronization.

The monaural network processes left and right as separate batch entries. Each invocation receives a single stereo window. The 120-second input alternates two 12-second scenes five times. Both use the project's [three synthetic English speech clips](../../ironmlx-lm/tests/fixtures/embedding_gemma2/README.md), original instrumental backing and filtered noise with transient effects. The first places dialogue in the center over quieter music. The second pans quieter speech left and effects right over louder music. The repeats exercise sustained inference on two distinct mixes. They give no evidence about language coverage, actor variety, room acoustics or professionally mastered films.

For each hop the probe runs a complete pass over the recording. It measures padding, inference, CPU transfers, reconstruction and periodic Hann overlap-add. It skips windows wholly outside the recording. It excludes loading, fixture creation, encoding, writing and scoring. The CPU cross-check overlapped part of the first run. Peak MLX allocations exclude host arrays. The probe holds full-length audio in RAM. Throughput does not establish streaming latency or bounded memory over feature-length recordings.

## Reproduction

Use an existing model snapshot at the default location or pass `--snapshot PATH` to both scripts. Supply the original test WAV for exact reproduction. Another 12-second stereo 48 kHz PCM16 music bed creates a new quality test. The original WAV is retained with the local benchmark artifacts outside Git. Its SHA-256 is `9cc075f3f14c03837474a58a14578e5b5a5714b89313831351d998d0b45242bc`.

```sh
uv venv --python 3.12.12 .venv
source .venv/bin/activate
uv pip install mlx==0.33.0 numpy==2.5.5 scipy==1.18.1
mkdir -p reports/bandit
python scripts/benchmark_bandit.py "$MUSIC" reports/bandit/run.json --save reports/bandit
```

The independent reference uses the [upstream model](https://github.com/kwatcharasupat/bandit-v2/tree/d5563d9031e95fdaa3e5a73d5020b9a0df61adb6) and the same converted weights. The checker substitutes torch.nn.Module for the empty training base, restores duplicate parameter aliases and loads the state strictly. It compares the initial unpadded eight-second stereo window before chunk overlap-add. The largest absolute sample difference across stems was below 2e-7. This checks implementation agreement separately from source separation accuracy.

```sh
uv pip install torch==2.16.0 torchaudio==2.11.1 safetensors==0.8.0 librosa==1.0.1
git clone https://github.com/kwatcharasupat/bandit-v2.git reports/bandit/upstream
git -C reports/bandit/upstream checkout --detach d5563d9031e95fdaa3e5a73d5020b9a0df61adb6
python scripts/check_bandit_reference.py reports/bandit/upstream "$MUSIC" reports/bandit/first.npy
```

For each 12-second scene the score is 20 log10 of reference RMS divided by waveform error RMS across both channels. It includes gain error. Improvement subtracts the score of the unseparated input. ILD is the left-to-right RMS ratio in dB. Compare each stem with its own original image. Background is music plus effects. The alternative background is the mixture minus estimated speech. Each scene's reported values average its five occurrences in dB, including the padded edges.

Run `python scripts/analyze_bandit.py "$MUSIC" reports/bandit` after the FP32 pass to reproduce the stereo and precision diagnostics. These include the SNR of the background L−R signal, the correlation of the estimated speech channels and the level of the estimated speech relative to background at samples where the reference dialogue is zero. The precision comparison changes only the GRU input and recurrent operations to FP16. It uses one eight-second window, one warm-up and three timed passes per setting.
