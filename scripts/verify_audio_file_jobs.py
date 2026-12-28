"""Integration probe for an isolated macOS EnginePool with both listeners.

The workspace directory contains the isolated helper's pid, models.json,
addr (LAN IP), cert (test CA), secret (test API key), and scene.wav.
No credentials, absolute paths, audio or transcribed text enter the report.
"""

import argparse
import base64
import ctypes
import hashlib
import io
import json
import platform
import subprocess
import threading
import time
import uuid
import wave
from email import policy
from email.parser import BytesParser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
BANDIT = "wangzi6224/bandit-v2-multi-mlx"
ASR = "mlx-community/Qwen3-ASR-0.6B-8bit"
ALIGN = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
DIAR = "mlx-community/Nemotron-3-Diarization"
TTS = "mlx-community/Breeze-TTS-2-mlx-8bit"
JOB = "X-IronMLX-Audio-Job"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def usage(pid):
    # Darwin's rusage_info_v2 starts with a 16-byte UUID and 18 u64 fields.
    counters = (ctypes.c_uint64 * 20)()
    if LIB.proc_pid_rusage(pid, 2, ctypes.byref(counters)):
        raise OSError("proc_pid_rusage failed")
    return counters[8], counters[18], counters[19]


def measure(pid, call):
    done = threading.Event()
    start = usage(pid)
    samples = [start[0]]

    def poll():
        while not done.wait(0.05):
            samples.append(usage(pid)[0])

    monitor = threading.Thread(target=poll)
    monitor.start()
    try:
        t = time.perf_counter()
        r = call()
        elapsed = time.perf_counter() - t
    finally:
        done.set()
        monitor.join()
    end = usage(pid)
    return r, {
        "seconds": elapsed,
        "request_body_bytes": len(r.request.body),
        "response_body_bytes": len(r.content),
        "initial_rss": start[0],
        "peak_rss": max(*samples, end[0]),
        "disk_read_bytes": end[1] - start[1],
        "disk_written_bytes": end[2] - start[2],
    }


def audio_parts(r):
    mime = r.headers["Content-Type"]
    if not mime.startswith("multipart/"):
        return {"speech": r.content}
    h = f"Content-Type: {mime}\r\n\r\n".encode("ascii")
    m = BytesParser(policy=policy.default).parsebytes(h + r.content)
    return {
        p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
        for p in m.iter_parts()
    }


def read_files(root, r):
    tracks = {}
    for item in r.json()["files"]:
        path = root / item["file_ref"]
        assert path.parent == root and not path.is_symlink()
        data = path.read_bytes()
        if item["format"] == "wav":
            with wave.open(io.BytesIO(data)) as w:
                assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (
                    item["sample_rate"],
                    item["channels"],
                    item["frames"],
                )
        else:
            assert len(data) == 4 * item["channels"] * item["frames"]
        tracks[item["stem"]] = data
    return tracks


def run(d, report, port):
    local = f"http://127.0.0.1:{port}/v1/audio/"
    lan = f"https://{(d / 'addr').read_text().strip()}:{port}/v1/audio/"
    key = (d / "secret").read_text().strip()
    pid = int((d / "pid").read_text())
    scene = (d / "scene.wav").read_bytes()
    source = ROOT / "ironmlx/src/server"
    inputs = [
        Path(__file__).resolve(),
        *[
            source / (s + ".rs")
            for s in (
                "audio_files",
                "audio",
                "voices",
                "security",
                "transcriptions",
                "separations",
            )
        ],
    ]
    data = {
        "base": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "host": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "macos": platform.mac_ver()[0],
        "ram_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "binary": sha((ROOT / "target/release/ironmlx").read_bytes()),
        "sources": {str(f.relative_to(ROOT)): sha(f.read_bytes()) for f in inputs},
        "snapshots": {
            m["id"]: Path(m["path"]).name
            for m in json.loads((d / "models.json").read_text())["models"]
        },
        "input_sha256": sha(scene),
        "modes": [],
        "checks": {},
    }
    c = data["checks"]
    session = requests.Session()
    session.trust_env = False

    def record(label, value):
        c[label] = value
        report.write_text(json.dumps(data, indent=2) + "\n")
        print(label, str(value)[:120], flush=True)

    def call(
        endpoint,
        method="POST",
        remote=False,
        auth=True,
        expect=200,
        headers=None,
        **kwargs,
    ):
        h = dict(headers or {})
        if remote and auth:
            h["Authorization"] = "Bearer " + key
        r = session.request(
            method,
            (lan if remote else local) + endpoint,
            headers=h,
            verify=str(d / "cert") if remote else True,
            timeout=450,
            allow_redirects=False,
            **kwargs,
        )
        if r.status_code != expect:
            raise RuntimeError(endpoint, r.status_code, r.content[:350])
        return r

    def form(endpoint, model, payload=None, **kwargs):
        files = {
            k: (None, v)
            for k, v in {"model": model, **kwargs.pop("fields", {})}.items()
        }
        if payload is not None:
            files["file"] = ("input.wav", payload, "audio/wav")
        return call(endpoint, files=files, **kwargs)

    def create():
        r = call("file-jobs", headers={"X-IronMLX-Audio-Files": "1"}, expect=201)
        root = Path(r.json()["directory"])
        assert root.is_dir() and (root.stat().st_mode & 0o777) == 0o700
        return root, {JOB: (root / ".credential").read_text().strip()}

    def release(root, h):
        call("file-jobs", "DELETE", headers=h, expect=204)
        assert not root.exists()

    record("capabilities", call("file-jobs", "GET").json())
    root, h = create()
    try:
        (root / "scene.wav").write_bytes(scene)
        record(
            "lan_no_key",
            call("file-jobs", "GET", remote=True, auth=False, expect=401).status_code,
        )
        record(
            "lan_with_key",
            call("file-jobs", "GET", remote=True, expect=403).status_code,
        )
        record(
            "lan_valid_job_blocked",
            form(
                "separations",
                BANDIT,
                fields={"file_ref": "scene.wav"},
                headers=h,
                remote=True,
                expect=403,
            ).status_code,
        )
        record(
            "lan_output_blocked",
            form(
                "separations",
                BANDIT,
                scene,
                fields={"output": "file"},
                remote=True,
                expect=403,
            ).status_code,
        )
        record(
            "missing_job",
            form(
                "transcriptions", ASR, fields={"file_ref": "scene.wav"}, expect=403
            ).status_code,
        )
        record(
            "conflict",
            form(
                "separations",
                BANDIT,
                scene,
                fields={"file_ref": "scene.wav"},
                headers=h,
                expect=400,
            ).status_code,
        )
        (root / "link").symlink_to(d / "scene.wav")
        for invalid in ("link", "../scene.wav", "/tmp/test.wav", ".credential"):
            form(
                "separations",
                BANDIT,
                fields={"file_ref": invalid},
                headers=h,
                expect=400,
            )
        record("invalid_paths_rejected", 4)
        other, second = create()
        try:
            record(
                "cross_job",
                form(
                    "transcriptions",
                    ASR,
                    fields={"file_ref": "scene.wav"},
                    headers=second,
                    expect=400,
                ).status_code,
            )
        finally:
            release(other, second)
        # Warm up first, then time complete HTTP requests with the model loaded.
        form("separations", BANDIT, scene, fields={"stems": "speech"})
        expected = None
        for inp, out, remote in [
            ("bytes", "bytes", False),
            ("file", "bytes", False),
            ("bytes", "file", False),
            ("file", "file", False),
            ("bytes", "bytes", True),
        ]:
            fields = {"output": out}
            if inp == "file":
                fields["file_ref"] = "scene.wav"
            r, row = measure(
                pid,
                lambda inp=inp, out=out, fields=fields, remote=remote: form(
                    "separations",
                    BANDIT,
                    scene if inp == "bytes" else None,
                    fields=fields,
                    headers=h if "file" in (inp, out) else None,
                    remote=remote,
                ),
            )
            tracks = read_files(root, r) if out == "file" else audio_parts(r)
            assert list(tracks) == ["speech", "music", "sfx"]
            hashes = {k: sha(v) for k, v in tracks.items()}
            if expected is None:
                expected = hashes
            assert hashes == expected
            if inp == out == "file":
                speech = r.json()["files"][0]["file_ref"]
            row.update(input=inp, output=out, lan=remote, sha256=hashes)
            data["modes"].append(row)
            record("matched_modes", len(data["modes"]))
        speech_bytes = (root / speech).read_bytes()
        text = ""
        for endpoint, model, extra in [
            ("transcriptions", ASR, {"language": "en"}),
            ("alignments", ALIGN, {"language": "en"}),
            ("diarizations", DIAR, {}),
        ]:
            if model == ALIGN:
                extra["text"] = text
            ref = form(
                endpoint, model, fields={"file_ref": speech, **extra}, headers=h
            ).json()
            upload = form(
                endpoint, model, speech_bytes, fields=extra, remote=True
            ).json()
            assert ref == upload, (endpoint, ref.keys(), upload.keys())
            if model == ASR:
                text = ref["text"]
                assert text.strip()
            if model == ALIGN:
                assert ref["words"]
            record(
                endpoint,
                {
                    "equal": True,
                    "digest": sha(json.dumps(ref, sort_keys=True).encode()),
                    "items": len(
                        ref.get("words", ref.get("segments", ref.get("text", "")))
                    ),
                },
            )
        # Use a freshly synthesized voice for both cloning and profile storage.
        prompt = "今天的天气很好，我们一起去散步吧。"
        body = {"model": TTS, "input": prompt, "instructions": "自然的女声", "seed": 42}
        wav = call("speech", remote=True, json=body).content
        design = call("speech", headers=h, json={**body, "output": "file"})
        saved = read_files(root, design)["speech"]
        assert saved == wav
        record("speech_design", {"bytes": len(wav), "sha256": sha(wav)})
        ref = {"file_ref": design.json()["files"][0]["file_ref"]}
        clone = {
            "model": TTS,
            "input": "欢迎使用本地语音服务。",
            "ref_text": prompt,
            "seed": 42,
        }
        a = call(
            "speech", headers=h, json={**clone, "ref_audio": ref, "output": "file"}
        )
        b = call(
            "speech",
            remote=True,
            json={**clone, "ref_audio": base64.b64encode(wav).decode()},
        )
        assert read_files(root, a)["speech"] == b.content
        record("speech_clone", {"bytes": len(b.content), "sha256": sha(b.content)})
        voice = "probe_" + uuid.uuid4().hex[:12]
        call(
            "voices",
            headers=h,
            json={
                "id": voice,
                "name": "Temporary probe",
                "ref_audio": ref,
                "ref_text": prompt,
            },
            expect=201,
        )
        try:
            call(
                "voices/" + voice,
                "PATCH",
                headers=h,
                json={"ref_audio": ref, "ref_text": prompt},
            )
            assert call("voices/" + voice + "/preview", "GET").content == wav
            record("voice_profile_roundtrip", True)
        finally:
            call("voices/" + voice, "DELETE")
    finally:
        release(root, h)
    record("released", True)
    record(
        "released_token",
        form(
            "transcriptions",
            ASR,
            fields={"file_ref": "scene.wav"},
            headers=h,
            expect=403,
        ).status_code,
    )


if __name__ == "__main__":
    LIB = ctypes.CDLL("/usr/lib/libproc.dylib")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--port", type=int, default=19879)
    args = parser.parse_args()
    run(args.workspace, args.report, args.port)
