#!/usr/bin/env python3
"""Compare ordinary and breeze-profile Release servers over local streaming HTTP."""

import argparse
import base64
from contextlib import closing, contextmanager, ExitStack
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import tempfile
import time


def request(port, path, body=None):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=300)) as conn:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
        res = conn.getresponse()
        data = res.read()
        if not 200 <= res.status < 300:
            raise RuntimeError(f"{path}: HTTP {res.status} {data[:500]}")
        return data.decode() if path == "/health" else json.loads(data)


@contextmanager
def server(args, name, config, reference, group=None):
    binary = (args.profile if group is not None else getattr(args, name)).resolve()
    log = args.out / f"{name}.log"
    with tempfile.TemporaryDirectory() as home, log.open("xb") as output:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cmd = [
            str(binary),
            "--mlx-metallib",
            str(args.metallib.resolve()),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--voice-profile-dir",
            str(Path(home) / "voices"),
        ]
        env = dict(os.environ, HOME=home, MLX_ENABLE_TF32="0")
        env.pop("IRONMLX_BREEZE_DEPTH_GROUP", None)
        if group is not None:
            env["IRONMLX_BREEZE_DEPTH_GROUP"] = str(group)
        proc = subprocess.Popen(cmd, env=env, cwd=home, stdout=output, stderr=output)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"startup failed, see {log}")
                try:
                    health = request(port, "/health")
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            voice = dict(
                config["voice"], ref_audio=base64.b64encode(reference).decode()
            )
            profile = request(port, "/v1/audio/voices", voice)
            if profile["reference_sha256"] != config["ref_sha256"]:
                raise ValueError("voice checksum mismatch")
            load = dict(
                model=next(iter(config["requests"].values()))["model"],
                model_dir=str(args.snapshot.resolve()),
            )
            start = time.perf_counter()
            result = request(port, "/admin/api/models/load", load)
            load_s = time.perf_counter() - start
            if not result["success"]:
                raise RuntimeError(result)
            info = dict(
                cmd=cmd,
                binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                load=load,
                load_s=load_s,
                response=result,
                health=health,
            )
            (args.out / f"{name}.json").write_text(json.dumps(info, indent=2))
            yield port
            health = request(port, "/healthz")
            (args.out / f"{name}-memory.json").write_text(
                json.dumps(health["memory"], indent=2)
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def synthesize(port, body, pcm_path=None):
    payload = json.dumps(body).encode()
    pcm, reads = bytearray(), []
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=300)) as conn:
        start = time.perf_counter_ns()
        conn.request(
            "POST", "/v1/audio/speech", payload, {"Content-Type": "application/json"}
        )
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"speech HTTP {r.status}: {r.read()[:500]}")
        expected = {
            "x-audio-sample-rate": "24000",
            "x-audio-channels": "1",
            "x-audio-sample-format": "s16le",
            "x-ironmlx-streaming-granularity": "incremental_waveform",
        }
        if any(r.getheader(k) != v for k, v in expected.items()):
            raise ValueError(r.getheaders())
        while data := r.read1(65536):
            pcm.extend(data)
            reads.append((time.perf_counter_ns() - start, len(pcm)))
        wall = time.perf_counter_ns() - start
    if not pcm or len(pcm) % 2 or not any(pcm):
        raise ValueError("invalid PCM")
    if pcm_path is not None:
        pcm_path.write_bytes(pcm)
    return dict(
        wall_ns=wall,
        first_ns=reads[0][0],
        reads=reads,
        samples=len(pcm) // 2,
        pcm_sha256=sha256(pcm).hexdigest(),
        request_id=r.getheader("x-request-id"),
        rtf=wall / 1e9 / (len(pcm) / 48000),
    )


def summarize(path):
    """Aggregate by elapsed time. Do not weight a short and a long utterance equally."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    measured = [row for row in rows if not row["warmup"]]
    groups = {}
    for row in measured:
        key = (row["run"], row["case"])
        pair = groups.setdefault(key, {})
        if row["variant"] in pair:
            raise ValueError(f"duplicate result for {key}")
        pair[row["variant"]] = row
    if not groups:
        raise ValueError("no measurements")
    deltas = []
    for key, pair in groups.items():
        a, b = pair["baseline"], pair["profile"]
        if a["pcm_sha256"] != b["pcm_sha256"]:
            raise ValueError(f"PCM mismatch for {key}")
        deltas.append(100 * (b["wall_ns"] / a["wall_ns"] - 1))

    def stats(values):
        return dict(min=min(values), median=median(values), max=max(values))

    def stages(records, bucket):
        totals = {}
        for row in records:
            for name, stage in row["trace"][bucket].items():
                totals[name] = totals.get(name, 0) + stage["ns"]
        return {
            k: dict(
                mean_ms=v / len(records) / 1e6, share_pct=100 * v / sum(totals.values())
            )
            for k, v in sorted(totals.items(), key=lambda item: -item[1])
        }

    baseline = [p["baseline"] for p in groups.values()]
    profiled = [p["profile"] for p in groups.values()]
    cases = {}
    for key in sorted({row["case"] for row in measured}):
        a = [r for r in baseline if r["case"] == key]
        b = [r for r in profiled if r["case"] == key]
        cases[key] = dict(
            pairs=len(a),
            first_ms=stats([r["first_ns"] / 1e6 for r in a]),
            wall_ms=stats([r["wall_ns"] / 1e6 for r in a]),
            audio_s=stats([r["samples"] / 24000 for r in a]),
            rtf=stats([r["rtf"] for r in a]),
            stages=stages(b, "stages"),
            first_pcm=stages(b, "first_pcm"),
        )
    return dict(
        pairs=len(groups),
        overhead_pct=stats(deltas),
        paired_deltas_pct=deltas,
        baseline_rtf=stats([r["rtf"] for r in baseline]),
        baseline_first_ms=stats([r["first_ns"] / 1e6 for r in baseline]),
        stages=stages(profiled, "stages"),
        first_pcm=stages(profiled, "first_pcm"),
        cases=cases,
    )


def read_trace(out, name, count, row):
    lines = (out / f"{name}.log").read_text().splitlines()
    timing = [s.split("BREEZE_PROFILE ", 1)[1] for s in lines if "BREEZE_PROFILE " in s]
    if len(timing) != count:
        raise ValueError("expected one timing record per profile request")
    trace = json.loads(timing[-1])
    if (
        trace["samples"] != row["samples"]
        or sum(s["ns"] for s in trace["stages"].values()) != trace["total_ns"]
    ):
        raise ValueError("timing or sample count mismatch")
    return trace


def depth_matrix(args, config, reference):
    """Rotate group order by prompt, then reverse it on the paired pass."""
    groups = [1, 2, 4, 6, 12]
    cases = config["requests"]
    with ExitStack() as stack, (args.out / "runs.jsonl").open("x") as records:
        ports = {
            g: stack.enter_context(server(args, f"group-{g}", config, reference, g))
            for g in groups
        }
        count = 0
        for run in range(args.runs + 1):
            for i, (key, body) in enumerate(cases.items()):
                if not run and i:
                    break
                count += 1
                offset = (i + (run - 1) // 2) % len(groups) if run else 0
                order = groups[offset:] + groups[:offset]
                if run and run % 2 == 0:
                    order.reverse()
                for g in order:
                    pcm = args.out / f"run-{run}-case-{i}-group-{g}.pcm"
                    row = synthesize(ports[g], body, pcm)
                    trace = read_trace(args.out, f"group-{g}", count, row)
                    stages = trace["stages"]
                    forwards = sum(
                        stages.get(k, {}).get("calls", 0)
                        for k in ("depth_cond", "depth_uncond", "depth_cfg")
                    )
                    if (
                        not forwards
                        or trace["depth_group"] != g
                        or trace["depth_layer_evals"] != forwards * (12 // g)
                    ):
                        raise ValueError(f"unexpected Depth evaluation count for {g}")
                    row.update(
                        case=key,
                        run=run,
                        group=g,
                        warmup=not run,
                        trace=trace,
                        pcm=pcm.name,
                        memory=request(ports[g], "/healthz")["memory"],
                    )
                    print(json.dumps(row), file=records, flush=True)
                    print(
                        run,
                        key,
                        g,
                        row["samples"],
                        round(row["rtf"], 3),
                        row["pcm_sha256"][:12],
                        flush=True,
                    )
                baseline = (args.out / f"run-{run}-case-{i}-group-1.pcm").read_bytes()
                for g in groups[1:]:
                    if (
                        args.out / f"run-{run}-case-{i}-group-{g}.pcm"
                    ).read_bytes() != baseline:
                        raise ValueError(f"PCM mismatch: {run} {key} group={g}")
    rows = [
        json.loads(line) for line in (args.out / "runs.jsonl").read_text().splitlines()
    ]
    summary = {}
    for g in groups:
        measured = [r for r in rows if r["group"] == g and not r["warmup"]]
        summary[g] = dict(
            requests=len(measured),
            median_first_ms=median(r["first_ns"] for r in measured) / 1e6,
            median_rtf=median(r["rtf"] for r in measured),
            peak_mlx_bytes=max(r["memory"]["mlx_peak_bytes"] for r in measured),
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", type=Path)
    mode.add_argument(
        "--depth-groups",
        action="store_true",
        help="compare 1/2/4/6/12 layers per eval using five profile servers and save raw PCM",
    )
    for key in (
        "profile",
        "metallib",
        "snapshot",
        "cases",
        "reference",
        "out",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--runs", type=int, default=2, help="paired runs per case after warmup"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    config = json.loads(args.cases.read_text())
    requests = list(config["requests"].values())
    if not requests or any(
        item["model"] != requests[0]["model"]
        or item["voice"] != config["voice"]["id"]
        or item.get("stream") is not True
        or item.get("response_format") != "pcm"
        or item.get("seed") is None
        for item in requests
    ):
        parser.error(
            "provide seeded PCM streaming requests sharing one model and voice"
        )
    reference = args.reference.read_bytes()
    if sha256(reference).hexdigest() != config["ref_sha256"]:
        raise ValueError("unexpected reference WAV")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "cases.json").write_bytes(args.cases.read_bytes())
    if args.depth_groups:
        depth_matrix(args, config, reference)
        return
    cases = config["requests"]
    with (
        server(args, "baseline", config, reference) as a,
        server(args, "profile", config, reference) as b,
    ):
        ports = {"baseline": a, "profile": b}
        with (args.out / "runs.jsonl").open("x") as records:
            for run in range(args.runs + 1):
                for i, key in enumerate(cases):
                    if run == 0 and i:
                        break
                    hashes = set()
                    order = list(ports)
                    if run and (run + i) % 2 == 0:
                        order.reverse()
                    for name in order:
                        row = synthesize(ports[name], cases[key])
                        row.update(case=key, run=run, variant=name, warmup=run == 0)
                        if name == "profile":
                            count = (run - 1) * len(cases) + i + 2 if run else 1
                            row["trace"] = read_trace(args.out, name, count, row)
                        print(json.dumps(row), file=records, flush=True)
                        hashes.add(row["pcm_sha256"])
                        print(
                            run,
                            key,
                            name,
                            row["samples"],
                            round(row["rtf"], 3),
                            flush=True,
                        )
                    if len(hashes) > 1:
                        raise ValueError(f"PCM mismatch: {run} {key}")

    summary = summarize(args.out / "runs.jsonl")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
