"""Three matched local IronMLX ASR paths. See docs/benchmarks/subtitle-asr.md."""

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import benchmark_bandit as bb
import benchmark_htdemucs as ht
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
from scipy import signal
from scipy.io import wavfile

ASR = "mlx-community/Qwen3-ASR-1.7B-8bit"
ALIGNER = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
RATE = bb.RATE
PATHS = ("raw", "htdemucs", "bandit")
SETS = ((18, 19, 20, 21, 22), (27, 29, 33, 35, 36, 43, 56))
BASE = "http://127.0.0.1:9068/v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pan(x, left, right, level):
    y = x * np.array([[left], [right]], dtype="f")
    return y * (level / float(bb.rms(y)))


def dialogue(rows, indices):
    """Trim leading/trailing silence by clean-source energy, never using ASR."""
    parts = []
    for i in indices:
        row = rows[i]
        data, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert sr == 16000
        frames = data[: len(data) // 160 * 160].reshape(-1, 160)
        power = np.mean(frames**2, axis=-1)
        active = np.flatnonzero(power >= power.max() * 1e-4)
        data = data[160 * active[0] : 160 * (active[-1] + 1)]
        data = signal.resample_poly(data, 3, 1)
        parts.append((row, data / float(bb.rms(data))))
    output = np.zeros(24 * RATE, "f")
    gap = (len(output) - sum(len(x) for _, x in parts)) // (len(parts) + 1)
    assert gap > 0
    pos = gap
    lines = []
    for row, x in parts:
        output[pos : pos + len(x)] = x
        lines.append(
            {
                "id": row["id"],
                "start": pos / RATE,
                "end": (pos + len(x)) / RATE,
                "text": row["text"],
            }
        )
        pos += len(x) + gap
    return output, lines


def samples(args):
    rows = pq.read_table(args.books).to_pylist()
    fixture = bb.fixture(args.music)
    instrumental = np.tile(fixture[1, :, : 12 * RATE], 2)
    fx = np.tile(fixture[2, :, : 12 * RATE], 2)
    with sf.SoundFile(args.song) as src:
        src.seek(src.samplerate * 36)
        song = signal.resample_poly(
            src.read(src.samplerate * 48, dtype="float32", always_2d=True).T,
            RATE,
            src.samplerate,
            axis=-1,
        )
    assert song.shape == (2, 48 * RATE)
    cases = []
    for i, indices in enumerate(SETS):
        speech, lines = dialogue(rows, indices)
        vocals = song[:, i * 24 * RATE : (i + 1) * 24 * RATE]
        for label, audio in [
            ("clean", pan(speech, 1, 1, 0.047)),
            ("score", pan(speech, 1, 1, 0.047) + instrumental + fx),
            (
                "weak",
                pan(speech, 1, 0.45, 0.020)
                + pan(instrumental[::-1], 1, 1, 0.053)
                + pan(fx[::-1], 1, 1, 0.035),
            ),
            ("song", pan(speech, 1, 1, 0.030) + pan(vocals, 1, 1, 0.043) + fx),
        ]:
            cases.append((label + str(i), audio, lines))
    # Five chapters in a single request, with unknown boundaries to the recognizer.
    order = [0, 5, 2, 7, 1]
    cues = [
        dict(c, start=c["start"] + j * 24, end=c["end"] + j * 24)
        for j, k in enumerate(order)
        for c in cases[k][2]
    ]
    cases.append(
        ("continuous", np.concatenate([cases[k][1] for k in order], axis=1), cues)
    )
    for i in range(6):
        cases.append(
            (
                f"singing{i}",
                pan(song[:, i * 8 * RATE : (i + 1) * 8 * RATE], 1, 1, 0.043),
                [],
            )
        )
    for i, x in enumerate(
        [
            np.zeros((2, 8 * RATE), "f"),
            instrumental[:, : 8 * RATE],
            instrumental[:, 4 * RATE : 12 * RATE],
            fx[:, : 8 * RATE],
            fx[:, 4 * RATE : 12 * RATE],
            (fx + instrumental)[:, 2 * RATE : 10 * RATE],
        ]
    ):
        cases.append((f"nonspeech{i}", x, []))
    return [
        (label, (x / max(1, float(abs(x).max()) / 0.95)).astype("f"), lines)
        for label, x, lines in cases
    ]


def separate(name, model, x):
    if name == "raw":
        return x
    if name == "htdemucs":
        y, _ = ht.overlap(model, ht.resample(x, True), round(7.8 * ht.NATIVE), 4)
        return ht.resample(y, False)[3]
    pad = 4 * RATE
    padded = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    weights = signal.windows.hann(bb.CHUNK, sym=False).astype("f")
    out = np.zeros((3, *padded.shape), "f")
    for start in range(0, x.shape[-1] + pad, pad):
        region = slice(start, start + bb.CHUNK)
        out[..., region] += model(padded[:, region]) * weights
    return out[0, :, pad:-pad]


def recognize(session, audio):
    buf = io.BytesIO()
    wavfile.write(buf, RATE, np.ascontiguousarray(audio.T, dtype="f"))
    result = session.post(
        BASE + "/audio/transcriptions",
        files={"file": ("audio.wav", buf.getvalue(), "audio/wav")},
        data={
            "model": ASR,
            "language": "en",
            "response_format": "verbose_json",
            "temperature": "0",
            "timestamp_granularities[]": ["word", "segment"],
        },
        timeout=420,
    )
    if not result.ok:
        code = result.json()["error"]["code"]
        if code == "asr_output_limit_exceeded":
            return {"failure": code}
        raise RuntimeError((result.status_code, code))
    return result.json()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("books", "music", "song", "bandit_report", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if os.getenv("DEMUCS_MLX_ATTENTION_FP16") != "0":
        raise ValueError("Set DEMUCS_MLX_ATTENTION_FP16=0 for the FP32 comparison")
    assert (
        bb.sha(args.books)
        == "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"
    )
    assert (
        bb.sha(args.music) == json.loads(args.bandit_report.read_text())["music_sha256"]
    )
    session = requests.Session()
    session.trust_env = False
    available = {
        item["id"] for item in session.get(BASE + "/models", timeout=5).json()["data"]
    }
    assert {ASR, ALIGNER} <= available
    cases = samples(args)
    warm = cases[0][1][:, : bb.CHUNK]
    meta = {
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=bb.ROOT
        ).strip(),
        "python": platform.python_version(),
        "macos": platform.mac_ver()[0],
        "mlx": mx.__version__,
        "hardware": mx.device_info(),
        "packages": {
            k: version(k)
            for k in [
                "numpy",
                "scipy",
                "soundfile",
                "demucs-mlx",
                "mlx-spectro",
                "pyarrow",
                "requests",
            ]
        },
        "files": {k: bb.sha(getattr(args, k)) for k in ("books", "music", "song")},
        "scripts": {
            p.name: bb.sha(p)
            for p in (Path(__file__), Path(bb.__file__), Path(ht.__file__))
        },
        "asr": ASR,
        "aligner": ALIGNER,
        "models": {},
    }
    for folder in [bb.SNAPSHOT, ht.SNAPSHOT] + [
        next(
            (
                Path.home()
                / ".ironmlx/models/huggingface"
                / name.replace("/", "--")
                / "snapshots"
            ).glob("*")
        )
        for name in (ASR, ALIGNER)
    ]:
        meta["models"][folder.parent.parent.name] = {
            "revision": folder.name,
            "sha256": bb.sha(next(folder.glob("*.safetensors"))),
        }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for name in PATHS:
        model = {
            "raw": lambda: None,
            "htdemucs": lambda: ht.load(ht.SNAPSHOT, 7.8),
            "bandit": lambda: bb.Bandit(bb.SNAPSHOT),
        }[name]()
        recognize(session, separate(name, model, warm))
        for label, x, lines in cases:
            record = args.out / f"{name}-{label}.json"
            if record.exists():
                continue
            t0 = time.perf_counter()
            y = separate(name, model, x)
            t1 = time.perf_counter()
            response = recognize(session, y)
            t2 = time.perf_counter()
            assert y.shape == x.shape and np.isfinite(y).all()
            result = {
                "route": name,
                "clip": label,
                "seconds": x.shape[-1] / RATE,
                "input_sha256": digest(x.tobytes()),
                "output_sha256": digest(y.tobytes()),
                "separation": t1 - t0,
                "asr_alignment": t2 - t1,
                "total": t2 - t0,
                "lines": lines,
                "response": response,
            }
            record.write_text(json.dumps(result, indent=2) + "\n")
            print(
                name,
                label,
                round(t2 - t0, 3),
                response.get("failure", len(response.get("words", []))),
                flush=True,
            )
        del model
        mx.clear_cache()


if __name__ == "__main__":
    main()
