"""HTDemucs stereo dialogue probe on the exact Bandit fixture."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
import scipy
from benchmark_bandit import RATE, ROOT, fixture, quality, rms, sha, snr
from demucs_mlx.mlx_htdemucs import HTDemucsMLX
from scipy import signal

SNAPSHOT = (
    Path.home()
    / ".ironmlx/models/huggingface/mlx-community--demucs-mlx/snapshots/d4519e24ddc2dd4a11d56a193092433d852c3961"
)
NATIVE = 44100
SOURCES = ["drums", "bass", "other", "vocals"]


def config(snapshot, seconds):
    cfg = json.loads((snapshot / "htdemucs_config.json").read_text())
    kwargs = cfg["kwargs"]
    if (
        cfg["num_models"] != 1
        or kwargs["sources"] != SOURCES
        or kwargs["samplerate"] != NATIVE
        or Fraction(kwargs["segment"]) != Fraction(39, 5)
    ):
        raise ValueError("Expected the single 7.8-second stereo HTDemucs checkpoint")
    kwargs["segment"] = Fraction(str(seconds))
    return kwargs


def load(snapshot, seconds):
    model = HTDemucsMLX(**config(snapshot, seconds))
    weights = mx.load(str(snapshot / "htdemucs.safetensors"))
    model.load_weights(
        [(k.removeprefix("model_0."), v) for k, v in weights.items()], strict=True
    )
    model.eval()
    mx.eval(model.parameters())
    return model


def forward(model, x):
    y = model(mx.array(x[None]))
    mx.eval(y)
    return np.asarray(y[0])


def resample(x, to_native):
    up, down = (147, 160) if to_native else (160, 147)
    return signal.resample_poly(x, up, down, axis=-1)


def score(clean, estimates):
    """Reuse Bandit metrics, without assigning music or SFX labels to Demucs stems."""
    voice = estimates[3]
    bg = estimates[:3].sum(axis=0)
    target = clean[1] + clean[2]
    # Two summands of the background, only used by quality() to form sums.
    metrics = quality(
        clean, np.stack([voice, estimates[0], estimates[1] + estimates[2]])
    )
    del metrics["music"], metrics["sfx"]
    gaps = clean[0, 0] == 0
    metrics["stereo"] = {
        "background_side_snr_db": snr(target[0] - target[1], bg[0] - bg[1]),
        "background_error_vs_dialogue_db": float(
            20 * np.log10(rms(bg - target) / rms(clean[0]))
        ),
        "speech_channel_correlation": float(np.corrcoef(voice)[0, 1]),
        "speech_stem_in_gaps_vs_background_db": float(
            20 * np.log10(rms(voice[:, gaps]) / rms(target[:, gaps]))
        ),
    }
    return metrics


def overlap(model, x, width, hop):
    steps = round(hop * NATIVE)
    pad = ((width - 1) // steps) * steps
    padded = np.pad(x, ((0, 0), (pad, width)), mode="reflect")
    weight = signal.windows.hann(width, sym=False).astype("f")
    total = np.zeros(padded.shape[-1], "f")
    output = np.zeros((4, *padded.shape), "f")
    times = []
    for start in range(0, pad + x.shape[-1], steps):
        t = time.perf_counter()
        region = slice(start, start + width)
        output[..., region] += forward(model, padded[:, region]) * weight
        total[region] += weight
        times.append(time.perf_counter() - t)
    keep = slice(pad, pad + x.shape[-1])
    if total[keep].min() <= 0:
        raise ValueError("Gap in window coverage")
    return output[..., keep] / total[keep], times


def measure(model, ref, seconds, hop, save):
    from demucs_mlx.apply_mlx import apply_model

    mix = np.tile(ref.sum(axis=0), 5)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    x = resample(mix, True)
    t1 = time.perf_counter()
    if hop is None:
        # Separate practical check of the package's own chunking and shift.
        y = apply_model(
            model, mx.array(x[None]), shifts=1, overlap=0.25, batch_size=1, seed=237
        )
        mx.eval(y)
        y = np.asarray(y[0])
        times = []
    else:
        y, times = overlap(model, x, round(NATIVE * seconds), hop)
    t2 = time.perf_counter()
    out = resample(y, False)
    end = time.perf_counter()
    assert out.shape == (4, 2, 120 * RATE) and np.isfinite(out).all()
    if save:
        np.save(save / f"ht-{seconds}-{hop}.npy", out)
    cases = []
    for i in range(10):
        start = (i % 2) * 12 * RATE
        cases.append(
            score(
                ref[..., start : start + 12 * RATE],
                out[..., i * 12 * RATE : (i + 1) * 12 * RATE],
            )
        )
    return {
        "seconds": seconds,
        "hop_seconds": hop if hop else 5.85,
        "method": "hann" if hop else "apply_model_bs1_shift1_seed237",
        "wall_seconds": end - t0,
        "rtf": (end - t0) / 120,
        "input_resampling_seconds": t1 - t0,
        "output_resampling_seconds": end - t2,
        "seconds_per_window": times,
        "mlx_peak_bytes": mx.get_peak_memory(),
        "output_sha256": hashlib.sha256(out.tobytes()).hexdigest(),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("music", type=Path)
    parser.add_argument(
        "bandit_report", type=Path, help="report written by benchmark_bandit.py"
    )
    parser.add_argument("report", type=Path)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    ref = fixture(args.music)
    baseline = json.loads(args.bandit_report.read_text())
    digest = hashlib.sha256(ref.tobytes()).hexdigest()
    if (
        digest != baseline["fixture_sha256"]
        or sha(args.music) != baseline["music_sha256"]
    ):
        raise ValueError("Input differs from the recorded Bandit test")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    report = {
        "hardware": mx.device_info(),
        "os": platform.mac_ver()[0],
        "versions": {
            "python": platform.python_version(),
            "mlx": mx.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "demucs_mlx": version("demucs-mlx"),
            "mlx_spectro": version("mlx-spectro"),
        },
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "script_sha256": sha(Path(__file__)),
        "bandit_report_sha256": sha(args.bandit_report),
        "snapshot": args.snapshot.name,
        "weights_sha256": sha(args.snapshot / "htdemucs.safetensors"),
        "config_sha256": sha(args.snapshot / "htdemucs_config.json"),
        "music_sha256": sha(args.music),
        "fixture_sha256": digest,
        "audio_seconds": 120,
        "sources": SOURCES,
        "profiles": {},
        "runs": [],
    }
    sample = resample(ref.sum(axis=0), True)
    for seconds, hops in ((8, [1, 4]), (7.8, [1, 4, None])):
        model = load(args.snapshot, seconds)
        profiles = []
        for _ in range(4):
            t = time.perf_counter()
            first = forward(model, sample[:, : round(NATIVE * seconds)])
            profiles.append(time.perf_counter() - t)
            assert first.shape == (4, 2, round(NATIVE * seconds))
        print(seconds, profiles, flush=True)
        report["profiles"][str(seconds)] = profiles
        for hop in hops:
            run = measure(model, ref, seconds, hop, args.save)
            print(seconds, hop, run["wall_seconds"], run["mlx_peak_bytes"], flush=True)
            report["runs"].append(run)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        del first, model
        mx.clear_cache()


if __name__ == "__main__":
    main()
