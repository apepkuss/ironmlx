# Local audio file references

[简体中文](zh-CN/audio-file-jobs.md) · [API reference](api-reference.md)

Native clients on the same Mac can pass file references over loopback. For example, a client can demux audio into a job directory, request dialogue extraction and give the resulting file name to ASR. This avoids transferring the dialogue back and forth over HTTP. The server still reads, decodes and writes audio.

## Transport options

| Input | Output | Use case |
| --- | --- | --- |
| Upload | Response bytes | Existing clients, remote devices, short clips |
| Local reference | Response bytes | Local file, immediate consumption |
| Upload | File manifest | In-memory audio with results saved to disk |
| Local reference | File manifest | Local workflows that reuse tracks |

Clients on another device use [LAN HTTPS and a Bearer API key](security-boundary.md) with existing upload and response formats. LAN callers cannot create jobs or use local references. Keep job credentials local. Remote clients can save response bytes to their own disks.

## Local jobs

The App backend and CLI EnginePool expose the following endpoints on the loopback listener. Use the configured local address. The App defaults to port 9068.

1. Probe with `GET /v1/audio/file-jobs`. The current `version` is 1. Select byte transfer before inference if an older server lacks this capability.
2. Send an empty `POST /v1/audio/file-jobs` with `X-IronMLX-Audio-Files: 1` and no `Origin` header. A 201 response contains a private temporary `directory` and `idle_timeout_seconds`. Read `.credential` inside this directory and pass its content in the `X-IronMLX-Audio-Job` request header. The directory mode is 0700. The credential and generated tracks use 0600. Use byte transfer if the client cannot access the server's temporary directory.
3. Finish writing input before submitting it. File names start with an ASCII letter or digit and contain only ASCII letters, digits, dots, hyphens and underscores, up to 255 bytes. Absolute paths, subdirectories, symlinks and multiply linked files are rejected. Leave inputs unchanged during inference.
4. Archive the results you need, then send `DELETE /v1/audio/file-jobs` with the same credential. A 204 response confirms deletion of the entire job directory. Keep original media elsewhere.

Each listener accepts up to 32 jobs. Releasing a busy job returns 409. Jobs expire after 3600 idle seconds and the server checks for expired files every minute. Create new jobs after a restart. An abrupt exit can leave OS temporary files. Invalid credentials and LAN references return 403. Invalid or missing files and conflicting input fields return 400. The job limit returns 503. Failed writes roll back pending outputs without returning a partial manifest. Release an abandoned job before resubmitting a timed-out operation.

## Fields

| Endpoint | Input | Output |
| --- | --- | --- |
| [Separation](audio-separations-api.md) | Exactly one multipart field, binary `file` or text `file_ref` | `output=bytes` (default) or `output=file` |
| [Transcription, alignment, diarization](audio-transcriptions-api.md) | Substitute `file_ref` for `file` | Existing text, subtitle or structured responses |
| [Speech synthesis](audio-speech-api.md) | JSON `ref_audio` accepts a Base64 string or `{"file_ref":"voice.wav"}` | Complete WAV supports `"output":"file"`, default `bytes` |
| Create or update voice profiles | Same `ref_audio` object. The service copies the reference into persistent profile storage | Profile metadata. Preview still returns audio bytes |

Streaming PCM, WebSocket and WebRTC retain their byte transports. Existing format, duration and resource limits apply. Separation can export headerless `pcm_f32le`. Select WAV for reuse by other audio endpoints. The manifest lists server-generated file names in request order. Consume outputs only after a successful response.

```json
{"files":[{"stem":"speech","file_ref":"a13b-speech.wav","format":"wav","sample_rate":48000,"channels":2,"frames":576000}]}
```

## Extract and transcribe dialogue

This example assumes registered models and access to the loopback service and its temporary directory.

```python
from pathlib import Path
import shutil
import requests

base = "http://127.0.0.1:9068/v1/audio/"
client = requests.Session()
client.trust_env = False
job = client.post(base + "file-jobs", headers={"X-IronMLX-Audio-Files": "1"},
                  timeout=10, allow_redirects=False)
job.raise_for_status()
root = Path(job.json()["directory"])
headers = {"X-IronMLX-Audio-Job": (root / ".credential").read_text().strip()}

def invoke(endpoint, **fields):
    r = client.post(base + endpoint, headers=headers, timeout=900,
                    files={k: (None, v) for k, v in fields.items()},
                    allow_redirects=False)
    r.raise_for_status()
    return r.json()

try:
    shutil.copyfile("input.wav", root / "input.wav")
    result = invoke("separations", model="wangzi6224/bandit-v2-multi-mlx",
                    file_ref="input.wav", stems="speech", output="file")
    speech = result["files"][0]["file_ref"]
    print(invoke("transcriptions", model="mlx-community/Qwen3-ASR-0.6B-8bit",
                 file_ref=speech, language="en")["text"])
finally:
    client.delete(base + "file-jobs", headers=headers, timeout=30,
                  allow_redirects=False).raise_for_status()
```
