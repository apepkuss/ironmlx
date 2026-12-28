# Source separation API

[简体中文](zh-CN/audio-separations-api.md) · [API reference](api-reference.md)

`POST /v1/audio/separations` is an IronMLX file inference extension available through the App and the CLI EnginePool. It returns independent audio tracks. The client handles media demuxing, track selection, subtitles, translation and remixing.

For independent input and output selection, credentials, cleanup, LAN fallback and a separation-to-ASR example see [Local file references](audio-file-jobs.md).

## Extract speech

Download and load [Bandit v2 Multi FP32](https://huggingface.co/wangzi6224/bandit-v2-multi-mlx/tree/3e950cf9823139fd8aa5e89a3576189c4c4f9ffc) from the model page. An existing verified copy of this revision can be reused. The snapshot needs `config.json` and `model.safetensors`. The model type is `bandit_v2`, with runtime kind `audio_separation`. The loader checks the weight SHA-256. Other weight revisions and HTDemucs are outside this inference profile.

```sh
curl --fail-with-body http://127.0.0.1:9068/v1/audio/separations \
  -F model=wangzi6224/bandit-v2-multi-mlx \
  -F file=@input.wav -F stems=speech -F response_format=wav \
  -o speech.wav
```

## Request

Use `multipart/form-data` and allow a long client timeout for large inputs.

| Field | Contract |
| --- | --- |
| `model` | Required registered model ID |
| `file` | Use exactly one of `file` and `file_ref`. WAV (16/24/32-bit integer or float32), FLAC or MP3. Mono or stereo at 8–96 kHz. Up to 300 seconds and 128 MiB per file, 129 MiB per request |
| `file_ref` | Local job input file name |
| `output` | Defaults to `bytes`. Local jobs can use `file` for an ordered JSON file manifest |
| `stems` | Defaults to `speech,music,sfx`. Use a comma-separated list or repeat `stems[]`. Each name may appear once. Response order matches request order |
| `response_format` | Defaults to `wav` (signed 16-bit PCM). Use `pcm_f32le` for headerless interleaved little-endian float32 samples |

Native Rust/MLX inference runs offline at 48 kHz with eight-second windows and four-second hops. Channels are processed independently, preserving the channel count. Output frame count is the ceiling of input frames × 48000 / input sample rate. Only the requested mask heads and reconstructions run after the shared encoder. Some music and effects can bleed across tracks. Estimated stems need not sum exactly to the input.

## Response

With `output=bytes`, a single requested stem returns `audio/wav` or `application/octet-stream`. For multiple stems, use the `boundary` in the returned `multipart/mixed` content type. Each part has a `Content-Disposition` name identifying the stem. Response headers also include `X-Audio-Sample-Rate`, `X-Audio-Channels`, `X-Audio-Stems` and `X-Request-Id`. Streaming is unavailable.

```python
from email import policy
from email.parser import BytesParser
from pathlib import Path
import requests

with open("input.wav", "rb") as audio:
    r = requests.post("http://127.0.0.1:9068/v1/audio/separations",
                      files={"file": audio},
                      data={"model": "wangzi6224/bandit-v2-multi-mlx"}, timeout=900)
r.raise_for_status()
header = f"Content-Type: {r.headers['Content-Type']}\r\n\r\n".encode("ascii")
message = BytesParser(policy=policy.default).parsebytes(header + r.content)
for part in message.iter_parts():
    name = part.get_param("name", header="content-disposition")
    if name in {"speech", "music", "sfx"}:
        Path(f"{name}.wav").write_bytes(part.get_payload(decode=True))
```

## Errors and resources

Errors use the standard JSON `error` object. Invalid parameters, formats and task mismatches return 400, unknown models 404, oversized request bodies 413, insufficient memory or full queues 503 and inference timeouts 504. Each model serializes inference and accepts up to four waiting requests. A disconnect cancels queued work or stops active inference at a subsequent computation checkpoint.
