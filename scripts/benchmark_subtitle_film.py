"""Run a separately annotated 48-second English film scene through the same local paths."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from benchmark_subtitle_asr import PATHS, RATE, bb, digest, ht, mx, recognize, separate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    if os.getenv("DEMUCS_MLX_ATTENTION_FP16") != "0":
        raise ValueError("Set DEMUCS_MLX_ATTENTION_FP16=0")
    x, sr = sf.read(args.scene, dtype="float32", always_2d=True)
    assert sr == RATE and x.shape[1] == 2 and 0 <= 48 * RATE - len(x) < RATE // 10
    x = np.pad(x.T, ((0, 0), (0, 48 * RATE - len(x))))
    lines = []
    for i, row in enumerate(args.reference.read_text().splitlines()):
        start, end, text = row.split("\t")
        assert 0 <= float(start) < float(end) <= 48 and text.strip()
        lines.append(
            {
                "id": f"scene-{i + 1}",
                "start": float(start),
                "end": float(end),
                "text": text,
            }
        )
    assert lines
    args.records.mkdir(exist_ok=True, parents=True)
    metadata = {k: bb.sha(getattr(args, k)) for k in ("scene", "reference")}
    metadata["script_sha256"] = bb.sha(Path(__file__))
    (args.records / "film.json").write_text(json.dumps(metadata, indent=2) + "\n")
    session = requests.Session()
    session.trust_env = False
    for name in PATHS:
        model = {
            "raw": lambda: None,
            "htdemucs": lambda: ht.load(ht.SNAPSHOT, 7.8),
            "bandit": lambda: bb.Bandit(bb.SNAPSHOT),
        }[name]()
        recognize(session, separate(name, model, x[:, : bb.CHUNK]))
        start = time.perf_counter()
        y = separate(name, model, x)
        split = time.perf_counter()
        reply = recognize(session, y)
        end = time.perf_counter()
        assert x.shape == y.shape and np.isfinite(y).all()
        record = {
            "route": name,
            "clip": "film",
            "seconds": 48,
            "input_sha256": digest(x.tobytes()),
            "output_sha256": digest(y.tobytes()),
            "separation": split - start,
            "asr_alignment": end - split,
            "total": end - start,
            "lines": lines,
            "response": reply,
        }
        (args.records / f"{name}-film.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
        print(name, round(end - start, 2), len(reply["words"]), flush=True)
        del model
        mx.clear_cache()


if __name__ == "__main__":
    main()
