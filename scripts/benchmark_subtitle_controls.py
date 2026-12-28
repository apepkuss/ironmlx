"""Compare forced English and automatic detection on documentary excerpts."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from benchmark_subtitle_asr import PATHS, RATE, bb, digest, ht, mx, recognize, separate


class AutoLanguage(requests.Session):
    def post(self, url, **kwargs):
        del kwargs["data"]["language"]
        return super().post(url, **kwargs)


SCENES = (180, 840, 1260, 1440)


def check_dialogue(directory, route, model, session):
    """Use the existing forced-English run as a byte-for-byte audio control."""
    session.trust_env = False
    for start in SCENES:
        root = directory / str(start)
        record = json.loads((root / "records" / f"{route}-film.json").read_text())
        x, rate = sf.read(root / "scene.wav", dtype="float32", always_2d=True)
        assert rate == RATE and x.shape == (48 * RATE, 2)
        assert digest(x.T.tobytes()) == record["input_sha256"]
        y = separate(route, model, x.T)
        assert digest(y.tobytes()) == record["output_sha256"]
        reply = recognize(session, y)
        (root / "records" / f"auto-{route}.json").write_text(
            json.dumps(reply, indent=2) + "\n"
        )
        print(
            route, start, reply.get("failure"), len(reply.get("words", [])), flush=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dialogue", action="store_true")
    args = parser.parse_args()
    assert os.environ["DEMUCS_MLX_ATTENTION_FP16"] == "0"
    clips = {}
    for scene, offset in [(180, 4), (1440, 1)]:
        data, rate = sf.read(
            args.directory / str(scene) / "scene.wav",
            start=offset * RATE,
            frames=8 * RATE,
            dtype="float32",
            always_2d=True,
        )
        assert rate == RATE and data.shape == (8 * RATE, 2)
        clips[scene + offset] = data.T
    sessions = {"en": requests.Session(), "auto": AutoLanguage()}
    rows = []
    for route in PATHS:
        model = {
            "raw": lambda: None,
            "htdemucs": lambda: ht.load(ht.SNAPSHOT, 7.8),
            "bandit": lambda: bb.Bandit(bb.SNAPSHOT),
        }[route]()
        if args.dialogue:
            check_dialogue(args.directory, route, model, sessions["auto"])
            del model
            mx.clear_cache()
            continue
        for start, x in clips.items():
            y = separate(route, model, x)
            assert y.shape == x.shape and np.isfinite(y).all()
            for lang, session in sessions.items():
                session.trust_env = False
                reply = recognize(session, y)
                ok = "failure" not in reply
                rows.append(
                    {
                        "start_s": start,
                        "duration_s": 8,
                        "route": route,
                        "language": lang,
                        "input_sha256": digest(x.tobytes()),
                        "output_sha256": digest(y.tobytes()),
                        "failure": reply.get("failure"),
                        "nonempty": bool(reply["text"].strip()) if ok else None,
                        "aligned_words": len(reply["words"]) if ok else None,
                    }
                )
                print(
                    route,
                    start,
                    lang,
                    rows[-1]["failure"],
                    rows[-1]["aligned_words"],
                    flush=True,
                )
        del model
        mx.clear_cache()
    if not args.dialogue:
        (args.directory / "controls.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
