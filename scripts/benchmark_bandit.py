"""Local Bandit v2 Multi feasibility probe. See docs/benchmarks/bandit-v2-multi.md."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy import fft, signal
from scipy.io import wavfile

RATE = 48000
CHUNK = 8 * RATE
STEMS = ("speech", "music", "sfx")
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = (
    Path.home()
    / ".ironmlx/models/huggingface/wangzi6224--bandit-v2-multi-mlx"
    / "snapshots/3e950cf9823139fd8aa5e89a3576189c4c4f9ffc"
)


@mx.compile
def gru_step(x, h, w, b):
    # PyTorch reset-after GRU. Leading axis packs both directions.
    r, z, n = mx.split(x, 3, axis=-1)
    hr, hz, hn = mx.split(h @ w + b, 3, axis=-1)
    candidate = mx.tanh(n + mx.sigmoid(r + hr) * hn)
    return candidate + mx.sigmoid(z + hz) * (h - candidate)


def linear(x, w, key):
    return mx.addmm(w[key + ".bias"], x, w[key + ".weight"].T)


def norm(x, w, key):
    return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1e-5)


class Bandit:
    def __init__(self, snapshot, half=False):
        cfg = json.loads((snapshot / "config.json").read_text())
        self.bands = cfg["band_specs"]
        self.w = mx.load(str(snapshot / "model.safetensors"))
        self.window = np.array(self.w["stft.window"])
        self.scale = np.linalg.norm(self.window)
        self.layers = []
        for i in range(0, 32, 2):
            base = f"tf_model.seqband.{i}"
            params = []
            for key in ("weight_ih", "bias_ih", "weight_hh", "bias_hh"):
                pair = mx.stack(
                    [
                        self.w[base + ".rnn." + key + "_l0" + suffix]
                        for suffix in ("", "_reverse")
                    ]
                )
                if half:
                    pair = pair.astype(mx.float16)
                params.append(pair.swapaxes(1, 2) if pair.ndim == 3 else pair[:, None])
            self.layers.append((base, *params))
        mx.eval(self.layers_as_arrays(), self.w)

    def layers_as_arrays(self):
        return [x for layer in self.layers for x in layer[1:]]

    def recurrent(self, x, layer):
        base, wi, bi, wh, bh = layer
        batch, across, steps, dim = x.shape
        seq = norm(x, self.w, base + ".norm").astype(wi.dtype)
        seq = seq.transpose(2, 0, 1, 3).reshape(steps, -1, dim)
        both = mx.stack([seq, seq[::-1]]).reshape(2, -1, dim)
        inputs = (both @ wi + bi).reshape(2, steps, -1, 768).swapaxes(0, 1)
        h = mx.zeros((2, batch * across, 256), dtype=wi.dtype)
        outputs = []
        for frame in mx.split(inputs, steps, axis=0):
            h = gru_step(frame[0], h, wh, bh)
            outputs.append(h)
        y = mx.stack(outputs)
        y = mx.concatenate([y[:, 0], y[::-1, 1]], axis=-1)
        y = y.reshape(steps, batch, across, 512).transpose(1, 2, 0, 3)
        return (x + linear(y.astype(mx.float32), self.w, base + ".fc")).swapaxes(1, 2)

    def split(self, spectrum):
        data = mx.array(spectrum.view(np.float32))
        pieces = []
        for i, (lo, hi) in enumerate(self.bands):
            base = f"band_split.norm_fc_modules.{i}.combined."
            x = norm(data[:, :, 2 * lo : 2 * hi], self.w, base + "0")
            pieces.append(linear(x, self.w, base + "1"))
        return mx.stack(pieces, axis=1)

    def masks(self, x, stem):
        base = f"mask_estim.{stem}."
        parts = []
        for i, (lo, hi) in enumerate(self.bands):
            key = base + f"norm_mlp.{i}."
            features = norm(x[:, i], self.w, key + "norm")
            hidden = mx.tanh(linear(features, self.w, key + "hidden.0"))
            a, b = mx.split(linear(hidden, self.w, key + "output.0"), 2, axis=-1)
            mask = (a * mx.sigmoid(b)).reshape(*a.shape[:2], hi - lo, 2)
            parts.append(mask * self.w[base + f"freq_weights/{i}"][:, None])
        values = np.asarray(mx.concatenate(parts, axis=2)).view(np.complex64)[..., 0]
        mask = np.zeros((*values.shape[:2], 1025), np.complex64)
        pos = 0
        for lo, hi in self.bands:
            mask[..., lo:hi] += values[..., pos : pos + hi - lo]
            pos += hi - lo
        return mask

    def __call__(self, audio, profile=None):
        t = time.perf_counter()
        padded = np.pad(audio, ((0, 0), (1024, 1024)), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, 2048, axis=-1)[
            :, ::512
        ]
        spectrum = fft.rfft(frames * self.window) / self.scale
        x = self.split(spectrum)
        if profile is not None:
            mx.eval(x)
            profile.append(time.perf_counter() - t)
        for layer in self.layers:
            t = time.perf_counter()
            x = self.recurrent(x, layer)
            mx.eval(x)
            if profile is not None:
                profile.append(time.perf_counter() - t)
        t = time.perf_counter()
        stems = []
        for stem in STEMS:
            frames = (
                fft.irfft(spectrum * self.masks(x, stem)) * self.scale * self.window
            )
            out = np.zeros_like(padded)
            weight = np.zeros(out.shape[-1], np.float32)
            for i in range(frames.shape[1]):
                region = slice(i * 512, i * 512 + 2048)
                out[:, region] += frames[:, i]
                weight[region] += self.window**2
            stems.append(out[:, 1024:-1024] / weight[1024:-1024])
        if profile is not None:
            profile.append(time.perf_counter() - t)
        return np.stack(stems)


def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)))


def fixture(music):
    rate, bed = wavfile.read(music)
    assert rate == RATE and bed.shape == (12 * RATE, 2)
    bed = bed.T.astype("f")
    speech = np.zeros(12 * RATE, "f")
    for i, name in enumerate(("sunny", "train", "window", "train", "window", "sunny")):
        path = (
            ROOT / "ironmlx-lm/tests/fixtures/embedding_gemma2/audio" / (name + ".wav")
        )
        rate, clip = wavfile.read(path)
        assert rate == 16000
        clip = signal.resample_poly(clip.astype("f"), 3, 1)
        offset = i * 2 * RATE + RATE // 5
        speech[offset : offset + len(clip)] = clip
    rng = np.random.default_rng(237)
    effects = signal.sosfilt(
        signal.butter(3, 0.04, output="sos"), rng.normal(size=speech.size)
    )
    for start in (0.45, 1.0, 2.87, 4.52, 5.9, 7.6, 9.94, 11.3):
        t = np.arange(RATE // 2) / RATE
        burst = (rng.normal(size=t.size) + 2 * np.sin(2 * np.pi * 115 * t)) * np.exp(
            -22 * t
        )
        effects[int(start * RATE) : int(start * RATE) + len(t)] += burst

    def pan(x, left, right, level):
        stereo = x * np.array([[left], [right]])
        return stereo * (level / rms(stereo))

    centered = [
        pan(speech, 1, 1, 0.047),
        pan(bed, 0.6, 1, 0.032),
        pan(effects, 1, 0.3, 0.022),
    ]
    off_axis = [
        pan(speech, 1, 0.45, 0.029),
        pan(bed[::-1], 1, 0.65, 0.046),
        pan(effects, 0.24, 1, 0.025),
    ]
    return np.concatenate([centered, off_axis], axis=-1).astype("f")


def snr(target, estimate):
    return float(20 * np.log10(rms(target) / max(rms(target - estimate), 1e-15)))


def ild(x):
    return float(20 * np.log10(rms(x[0]) / rms(x[1])))


def quality(ref, out):
    mix = ref.sum(axis=0)
    background = ref[1] + ref[2]
    result = {}
    for label, target, est in [
        *zip(STEMS, ref, out),
        ("background", background, out[1] + out[2]),
        ("mix_minus_speech", background, mix - out[0]),
    ]:
        result[label] = {
            "snr_db": snr(target, est),
            "input_snr_db": snr(target, mix),
            "ild_db": ild(est),
            "target_ild_db": ild(target),
            "channel_snr_db": [snr(a, b) for a, b in zip(target, est)],
        }
    result["sum_snr_db"] = snr(mix, out.sum(axis=0))
    return result


def measure(model, ref, repeats, hop, save):
    # Only evaluate windows overlapping the recording. Reflected context and
    # periodic Hann weights give constant overlap-add for both tested hops.
    audio = np.tile(ref.sum(axis=0), repeats)
    samples = audio.shape[-1]
    stride = hop * RATE
    pad = CHUNK - stride
    window = signal.windows.hann(CHUNK, sym=False).astype("f") * (2 * stride / CHUNK)
    mx.reset_peak_memory()
    times = []
    t0 = time.perf_counter()
    x = np.pad(audio, ((0, 0), (pad, pad)), mode="reflect")
    out = np.zeros((3, *x.shape), "f")
    for start in range(0, x.shape[-1] - CHUNK + 1, stride):
        tick = time.perf_counter()
        region = slice(start, start + CHUNK)
        out[..., region] += model(x[:, region]) * window
        times.append(time.perf_counter() - tick)
        if len(times) % 10 == 0:
            print(f"hop {hop}s, {len(times)} windows, {sum(times):.2f}s", flush=True)
    out = out[..., pad : pad + samples]
    elapsed = time.perf_counter() - t0
    assert out.shape == (3, 2, samples) and np.isfinite(out).all()
    if save:
        np.save(save / f"hop-{hop}.npy", out)
    cases = []
    for i in range(2 * repeats):
        j = i % 2
        cases.append(
            quality(
                ref[..., j * 12 * RATE : (j + 1) * 12 * RATE],
                out[..., i * 12 * RATE : (i + 1) * 12 * RATE],
            )
        )
    return {
        "hop_seconds": hop,
        "wall_seconds": elapsed,
        "seconds_per_window": times,
        "rtf": elapsed * RATE / samples,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "cases": cases,
    }


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("music", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--half-gru", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    ref = fixture(args.music)
    model = Bandit(args.snapshot, args.half_gru)
    report = {
        "hardware": mx.device_info(),
        "os": platform.mac_ver()[0],
        "versions": {
            "mlx": mx.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "script_sha256": sha(Path(__file__)),
        "snapshot": args.snapshot.name,
        "weights_sha256": sha(args.snapshot / "model.safetensors"),
        "config_sha256": sha(args.snapshot / "config.json"),
        "music_sha256": sha(args.music),
        "fixture_sha256": hashlib.sha256(ref.tobytes()).hexdigest(),
        "half_gru": args.half_gru,
        "audio_seconds": 24 * args.repeats,
        "profiles": [],
        "runs": [],
    }
    for i in range(4):
        profile = []
        first = model(ref.sum(axis=0)[:, :CHUNK], profile)
        print("profile", i, sum(profile), flush=True)
        report["profiles"].append(profile)
    if args.save:
        np.save(args.save / "first.npy", first)
    for hop in [1, 4]:
        report["runs"].append(measure(model, ref, args.repeats, hop, args.save))
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
