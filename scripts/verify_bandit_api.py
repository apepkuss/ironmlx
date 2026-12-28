"""Local FP32 Bandit API parity and warm throughput probe. No media in the report."""

import argparse
import hashlib
import io
import json
import platform
import subprocess
import time
from pathlib import Path

import benchmark_bandit as bb
import numpy as np
import requests
from scipy.io import wavfile

MODEL = "wangzi6224/bandit-v2-multi-mlx"


def reference(audio, model):
    hop = bb.CHUNK // 2
    assert audio.shape[-1] % hop == 0
    x = np.pad(audio, ((0, 0), (hop, hop)), mode="reflect")
    window = bb.signal.windows.hann(bb.CHUNK, sym=False).astype("f")
    output = np.zeros((3, *x.shape), "f")
    for start in range(0, audio.shape[-1] + 1, hop):
        region = slice(start, start + bb.CHUNK)
        output[..., region] += model(x[:, region]) * window
    return output[..., hop:-hop]


def prepare(directory, music):
    model = bb.Bandit(bb.SNAPSHOT)
    ref = bb.fixture(music)
    mix = ref.sum(axis=0)
    np.save(directory / "ref.npy", ref)
    wavfile.write(directory / "mix.wav", bb.RATE, mix.T)
    np.save(directory / "hop-4.npy", reference(mix, model))
    rate, scene = wavfile.read(directory / "scene.wav")
    assert rate == bb.RATE and scene.dtype == np.int16 and scene.shape == (48 * rate, 2)
    np.save(directory / "scene-ref.npy", reference(scene.T.astype("f") / 32768, model))


def measure(session, url, path, stems, target=None):
    source = path.read_bytes()
    rate, x = wavfile.read(io.BytesIO(source))
    assert rate == bb.RATE and x.shape[1] == 2
    start = time.perf_counter()
    response = session.post(
        url,
        files={"file": (path.name, source, "audio/wav")},
        data={"model": MODEL, "response_format": "pcm_f32le", "stems": ",".join(stems)},
        timeout=780,
    )
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    assert response.headers["x-audio-stems"] == ",".join(stems)
    assert response.headers["x-audio-channels"] == "2"
    assert response.headers["x-audio-sample-rate"] == str(bb.RATE)
    if len(stems) == 1:
        assert response.headers["content-type"] == "application/octet-stream"
        tracks = [response.content]
    else:
        mime, boundary = response.headers["content-type"].split("; boundary=")
        assert mime == "multipart/mixed"
        parts = response.content.split(b"--" + boundary.encode())
        assert parts[0] == b"" and parts[-1] == b"--\r\n"
        tracks = []
        for name, part in zip(stems, parts[1:-1], strict=True):
            header, data = part.split(b"\r\n\r\n", 1)
            assert f'name="{name}"'.encode() in header and data.endswith(b"\r\n")
            tracks.append(data[:-2])
    output = np.stack([np.frombuffer(t, dtype="<f4").reshape(-1, 2).T for t in tracks])
    assert output.shape == (len(stems), 2, len(x)) and np.isfinite(output).all()
    row = {
        "file": path.name,
        "input_sha256": bb.sha(path),
        "seconds": len(x) / rate,
        "wall_s": elapsed,
        "rtf": elapsed * rate / len(x),
        "stems": {},
    }
    for index, name in enumerate(stems):
        y = output[index]
        info = {"sha256": hashlib.sha256(tracks[index]).hexdigest(), "rms": bb.rms(y)}
        assert info["rms"] > 0
        if target is not None:
            ref = target[bb.STEMS.index(name)]
            info["reference_sha256"] = hashlib.sha256(ref.tobytes()).hexdigest()
            info["snr_vs_python_db"] = bb.snr(ref, y)
            info["max_abs_error"] = float(np.max(np.abs(ref - y)))
            assert info["snr_vs_python_db"] > 80 and info["max_abs_error"] < 1e-4, info
        row["stems"][name] = info
    print(path.name, stems, round(elapsed, 3), flush=True)
    return row, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--music",
        type=Path,
        help="Rebuild the Python reference using the local 12-second fixture",
    )
    parser.add_argument("--port", type=int, default=19876)
    args = parser.parse_args()
    directory = args.directory
    if args.music:
        prepare(directory, args.music)
    session = requests.Session()
    session.trust_env = False
    url = f"http://127.0.0.1:{args.port}/v1/audio/separations"
    sources = [
        Path(__file__),
        Path(bb.__file__),
        *sorted((bb.ROOT / "ironmlx-audio/src/bandit").glob("*")),
        bb.ROOT / "ironmlx-runtime/src/core/separation_execution.rs",
        bb.ROOT / "ironmlx/src/server/separations.rs",
        bb.ROOT / "ironmlx/src/server/transcriptions.rs",
    ]
    meta = {
        "git_base": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=bb.ROOT, text=True
        ).strip(),
        "sources": {str(p.relative_to(bb.ROOT)): bb.sha(p) for p in sources},
        "binary_sha256": bb.sha(bb.ROOT / "target/release/ironmlx"),
        "hardware": bb.mx.device_info(),
        "macos": platform.mac_ver()[0],
        "python_mlx": bb.mx.__version__,
        "model": MODEL,
        "snapshot": bb.SNAPSHOT.name,
        "weights_sha256": bb.sha(bb.SNAPSHOT / "model.safetensors"),
        "window_s": 8,
        "hop_s": 4,
        "precision": "FP32",
        "response_format": "pcm_f32le",
    }
    mix = directory / "mix.wav"
    warmup, _ = measure(session, url, mix, bb.STEMS)
    records = []
    for name, stem_names, ref_name in [
        ("mix", bb.STEMS, "hop-4"),
        ("scene", bb.STEMS, "scene-ref"),
        ("scene", ("speech",), "scene-ref"),
        ("long", bb.STEMS, None),
    ]:
        target = np.load(directory / f"{ref_name}.npy") if ref_name else None
        row, output = measure(
            session, url, directory / f"{name}.wav", stem_names, target
        )
        if name == "mix":
            ref = np.load(directory / "ref.npy")
            row["quality_by_half"] = [
                bb.quality(a, b)
                for a, b in zip(np.split(ref, 2, axis=-1), np.split(output, 2, axis=-1))
            ]
        records.append(row)
        args.report.write_text(
            json.dumps(
                {"metadata": meta, "warmup": warmup, "records": records},
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    assert (
        records[1]["stems"]["speech"]["sha256"]
        == records[2]["stems"]["speech"]["sha256"]
    )


if __name__ == "__main__":
    main()
