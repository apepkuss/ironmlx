"""Aggregate paired 48-second documentary trials without exporting dialogue."""

import argparse
import json
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import score_subtitle_asr as scorer
from benchmark_subtitle_asr import ALIGNER, ASR, bb, ht, mx
from benchmark_subtitle_controls import SCENES

ROUTES = scorer.ROUTES


def read(path):
    return json.loads(path.read_text())


def metadata(movie):
    scripts = Path(__file__).parent
    names = (
        "benchmark_subtitle_asr",
        "benchmark_subtitle_film",
        "benchmark_subtitle_controls",
        "score_subtitle_asr",
        "score_subtitle_documentary",
        "benchmark_bandit",
        "benchmark_htdemucs",
    )
    models = {}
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
        models[folder.parent.parent.name] = {
            "revision": folder.name,
            "sha256": bb.sha(next(folder.glob("*.safetensors"))),
        }
    helper = Path("/Applications/IronMLX.app/Contents/Helpers/ironmlx")
    return {
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=bb.ROOT, text=True
        ).strip(),
        "hardware": mx.device_info(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "packages": {
            k: version(k)
            for k in (
                "mlx",
                "numpy",
                "scipy",
                "soundfile",
                "demucs-mlx",
                "mlx-spectro",
                "mlx-audio-io",
                "pyarrow",
                "requests",
                "jiwer",
                "rapidfuzz",
            )
        },
        "models": models,
        "helper_sha256": bb.sha(helper),
        "scripts": {f"{name}.py": bb.sha(scripts / f"{name}.py") for name in names},
        "movie_sha256": bb.sha(movie),
        "source_id": "ySV9CaDPTak",
        "windows": {},
    }


def summarize(rows):
    shared = set.intersection(
        *[
            {
                (r["clip"], i)
                for r in rows
                if r["route"] == route
                for i, c in enumerate(r["cues"])
                if "start_error_ms" in c and "end_error_ms" in c
            }
            for route in ROUTES
        ]
    )
    return {
        label: {
            route: scorer.aggregate(
                [
                    r
                    for r in rows
                    if r["route"] == route and (label == "all" or r["clip"] == label)
                ],
                shared,
            )
            for route in ROUTES
        }
        for label in ["all", *map(str, SCENES)]
    }


def normalized(text):
    # Exploratory only. Keep the original WER unchanged.
    text = text.lower().replace("’", "'")
    for a, b in [
        ("lift off", "liftoff"),
        ("22", "twenty two"),
        ("gonna", "going to"),
        ("we'll", "we will"),
        ("uh", ""),
    ]:
        text = re.sub(r"\b" + a + r"\b", b, text)
    return scorer.tokens(text)


def measure(run):
    row = scorer.score(run)
    response = run["response"]
    ref = normalized(" ".join(line["text"] for line in run["lines"]))
    wer, _ = scorer.matching(ref, normalized(response["text"]))
    row["normalized_ref_words"] = len(ref)
    row["normalized_errors"] = wer.substitutions + wer.deletions + wer.insertions
    row["language"] = response["language"]
    row["long_words_s"] = [
        [w["start"], w["end"]] for w in response["words"] if w["end"] - w["start"] > 2
    ]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "movie", "report"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    meta = metadata(args.movie)
    rows = []
    automatic = []
    for scene in SCENES:
        directory = args.directory / str(scene)
        folder = directory / "records"
        info = read(folder / "film.json")
        assert info["scene"] == bb.sha(directory / "scene.wav")
        assert info["script_sha256"] == meta["scripts"]["benchmark_subtitle_film.py"]
        meta["windows"][str(scene)] = info
        baseline = read(folder / "raw-film.json")
        for route in ROUTES:
            run = read(folder / f"{route}-film.json")
            assert run["route"] == route and run["seconds"] == 48
            assert (
                run["lines"] == baseline["lines"]
                and run["input_sha256"] == baseline["input_sha256"]
            )
            run["clip"] = str(scene)
            rows.append(measure(run))
            auto = read(folder / f"auto-{route}.json")
            diagnostic = measure(dict(run, response=auto))
            for key in ("total", "separation", "asr_alignment"):
                del diagnostic[key]
            diagnostic["same_text"] = auto["text"] == run["response"]["text"]
            automatic.append(diagnostic)
    controls = read(args.directory / "controls.json")
    assert len(controls) == 12
    for start in (184, 1441):
        samples = [r for r in controls if r["start_s"] == start]
        assert len({r["input_sha256"] for r in samples}) == 1
        for route in ROUTES:
            pair = [r for r in samples if r["route"] == route]
            assert {r["language"] for r in pair} == {"en", "auto"}
            assert len({r["output_sha256"] for r in pair}) == 1
    result = {
        "metadata": meta,
        "summary": summarize(rows),
        "records": rows,
        "auto_language_records": automatic,
        "controls": controls,
    }
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
