"""Score the three local recognition paths. Do not export lyrics or transcript text."""

import argparse
import hashlib
import json
import re
import statistics
from importlib.metadata import version
from pathlib import Path

from jiwer import process_words

ROUTES = ("raw", "htdemucs", "bandit")
SPEECH = ("clean", "score", "weak", "song")
CONTROLS = ("singing", "nonspeech")


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "").replace("'", ""))


def matching(ref, hyp):
    wer = process_words(" ".join(ref), " ".join(hyp))
    pairs = {}
    for chunk in wer.alignments[0]:
        if chunk.type == "equal":
            pairs.update(
                zip(
                    range(chunk.ref_start_idx, chunk.ref_end_idx),
                    range(chunk.hyp_start_idx, chunk.hyp_end_idx),
                )
            )
    return wer, pairs


def score(record):
    reply = record["response"]
    row = {
        key: record[key]
        for key in (
            "route",
            "clip",
            "seconds",
            "input_sha256",
            "output_sha256",
            "separation",
            "asr_alignment",
            "total",
        )
    }
    if "failure" in reply:
        if record["lines"]:
            raise ValueError(
                "Speech recognition failed on a scored dialogue. Do not drop the case."
            )
        return {**row, "failure": reply["failure"]}
    hyp = tokens(reply["text"])
    assert abs(reply["duration"] - row["seconds"]) < 0.001
    row.update(
        nonempty=bool(reply["text"].strip()),
        hyp_words=len(hyp),
        segments=len(reply["segments"]),
        transcript_sha256=hashlib.sha256(reply["text"].encode()).hexdigest(),
    )
    if not record["lines"]:
        return row
    ref = []
    bounds = []
    for line in record["lines"]:
        first = len(ref)
        ref.extend(tokens(line["text"]))
        bounds.append((first, len(ref) - 1))
    wer, pairs = matching(ref, hyp)
    timed = [
        (token, w["start"], w["end"])
        for w in reply["words"]
        for token in tokens(w["word"])
    ]
    indices = matching(hyp, [t[0] for t in timed])[1] if hyp else {}
    row.update(
        ref_words=len(ref),
        S=wer.substitutions,
        D=wer.deletions,
        I=wer.insertions,
        wer=wer.wer,
        matches=sorted(pairs),
        cues=[],
    )
    for line, (first, last) in zip(record["lines"], bounds):
        cue = {k: line[k] for k in ("id", "start", "end")}
        cue["hits"] = sum(i in pairs for i in range(first, last + 1))
        cue["words"] = last - first + 1
        for idx, key, axis in [(first, "start", 1), (last, "end", 2)]:
            word = indices.get(pairs.get(idx))
            if word is not None:
                cue[key + "_error_ms"] = round(
                    1000 * (timed[word][axis] - line[key]), 3
                )
        row["cues"].append(cue)
    return row


def aggregate(rows, shared):
    result = {
        k: sum(r[k] for r in rows)
        for k in ("seconds", "total", "separation", "asr_alignment")
    }
    result["clips"] = len(rows)
    result["hyp_words"] = sum(r["hyp_words"] for r in rows if "failure" not in r)
    result["failed"] = sum("failure" in r for r in rows)
    if "cues" not in rows[0]:
        result["false_positive_clips"] = sum(r.get("nonempty", False) for r in rows)
        result["correctly_empty"] = (
            len(rows) - result["failed"] - result["false_positive_clips"]
        )
        return result
    for key in ("S", "D", "I", "ref_words"):
        result[key] = sum(r[key] for r in rows)
    result["wer"] = (result["S"] + result["D"] + result["I"]) / result["ref_words"]
    result["word_deletion_rate"] = result["D"] / result["ref_words"]
    cues = {(r["clip"], i): c for r in rows for i, c in enumerate(r["cues"])}
    result["cue_count"] = len(cues)
    result["zero_hit_cues"] = sum(c["hits"] == 0 for c in cues.values())
    result["paired_cues"] = sum(k in shared for k in cues)
    result["timed_cues"] = sum(
        "start_error_ms" in c and "end_error_ms" in c for c in cues.values()
    )
    for key in ("start", "end"):
        offsets = [abs(c[key + "_error_ms"]) for k, c in cues.items() if k in shared]
        result[key + "_mae_ms"] = statistics.mean(offsets) if offsets else None
    return result


def active_offsets(books):
    """Check sensitivity to low-level lead-in noise without changing any ASR input."""
    import io

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    offsets = {}
    for row in pq.read_table(books).to_pylist():
        data, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert rate == 16000
        power = np.mean(data[: len(data) // 160 * 160].reshape(-1, 160) ** 2, axis=1)

        def edges(db, power=power):
            frames = np.flatnonzero(power >= power.max() * 10 ** (-db / 10))
            return frames[[0, -1]]

        offsets[row["id"]] = ((edges(25) - edges(40)) * 10).tolist()
    return offsets


def sensitivity(records, shared, books):
    offsets = active_offsets(books)
    result = {}
    for route in ROUTES:
        errors = {"start": [], "end": []}
        for row in records:
            if row["route"] != route or not row["clip"].startswith(SPEECH):
                continue
            for i, cue in enumerate(row["cues"]):
                if (row["clip"], i) not in shared:
                    continue
                for side, delta in zip(("start", "end"), offsets[cue["id"]]):
                    errors[side].append(abs(cue[side + "_error_ms"] - delta))
        result[route] = {
            f"{side}_mae_ms": statistics.mean(values) if values else None
            for side, values in errors.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--books", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.records / "meta.json").read_text())
    meta["scorer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta["jiwer"] = version("jiwer")
    meta["rapidfuzz"] = version("rapidfuzz")
    records = []
    for route in ROUTES:
        for path in sorted(args.records.glob(route + "-*.json")):
            records.append(score(json.loads(path.read_text())))
    expected = {
        f"{k}{i}" for k in SPEECH + CONTROLS for i in range(2 if k in SPEECH else 6)
    } | {"continuous"}
    extra = ()
    if (args.records / "film.json").is_file():
        meta["film"] = json.loads((args.records / "film.json").read_text())
        expected.add("film")
        extra = ("film",)
    assert len(records) == 3 * len(expected)
    for label in expected:
        group = [r for r in records if r["clip"] == label]
        assert {r["route"] for r in group} == set(ROUTES)
        assert len({r["input_sha256"] for r in group}) == 1
    shared = set.intersection(
        *[
            {
                (r["clip"], i)
                for r in records
                if r["route"] == route
                for i, cue in enumerate(r.get("cues", []))
                if "start_error_ms" in cue and "end_error_ms" in cue
            }
            for route in ROUTES
        ]
    )
    summary = {}
    for label in (*SPEECH, "short", "continuous", *CONTROLS, *extra):
        prefix = SPEECH if label == "short" else label
        summary[label] = {
            route: aggregate(
                [
                    r
                    for r in records
                    if r["route"] == route and r["clip"].startswith(prefix)
                ],
                shared,
            )
            for route in ROUTES
        }
    if args.books:
        if (
            hashlib.sha256(args.books.read_bytes()).hexdigest()
            != meta["files"]["books"]
        ):
            raise ValueError("Wrong reference corpus")
        summary["short_timing_at_minus25_db"] = sensitivity(records, shared, args.books)
    args.report.write_text(
        json.dumps(
            {"metadata": meta, "summary": summary, "records": records},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
