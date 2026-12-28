# 音源分离 API

[English](../audio-separations-api.md) · [API 参考](api-reference.md) · [实机验证](benchmarks/bandit-native.md)

`POST /v1/audio/separations` 是 IronMLX 的文件推理扩展。App 和 CLI EnginePool 均可提供此端点。模型服务只返回独立音轨。调用方负责视频解封装、选择轨道、字幕、翻译与混音。

同机任务支持独立选择输入与输出方式。凭据、清理、跨设备回退及分离后直接转写的示例见[本机文件引用](audio-file-jobs.md)。

## 提取对白

在模型页面下载并加载 [Bandit v2 Multi FP32](https://huggingface.co/wangzi6224/bandit-v2-multi-mlx/tree/3e950cf9823139fd8aa5e89a3576189c4c4f9ffc)。已下载的同版快照可在通过校验后复用。需要标准的 `config.json` 和 `model.safetensors`。模型类型为 `bandit_v2`，运行时能力为 `audio_separation`。加载时核验权重 SHA-256，其他权重版本及 HTDemucs 暂不支持推理。

```sh
curl --fail-with-body http://127.0.0.1:9068/v1/audio/separations \
  -F model=wangzi6224/bandit-v2-multi-mlx \
  -F file=@input.wav -F stems=speech -F response_format=wav \
  -o speech.wav
```

## 请求

使用 `multipart/form-data`。请为处理长文件留出足够的客户端超时时间。

| 字段 | 约定 |
| --- | --- |
| `model` | 必填，已注册的模型 ID |
| `file` | 与 `file_ref` 二选一。WAV（16/24/32 位整数或 32 位浮点）、FLAC 或 MP3，8–96 kHz，单声道或立体声，最长 300 秒，文件至多 128 MiB，请求总计至多 129 MiB |
| `file_ref` | 仅限本机，传入任务目录内的音频文件名 |
| `output` | 默认 `bytes`。本机任务可选 `file`，按轨道返回 JSON 文件清单 |
| `stems` | 默认 `speech,music,sfx`。用逗号分隔，或重复传入 `stems[]`。对白、音乐、音效按指定顺序返回，各限一次 |
| `response_format` | 默认 `wav`，16 位有符号 PCM。`pcm_f32le` 为无文件头的小端交错浮点样本 |

原生 Rust/MLX 以 48 kHz、8 秒窗口、4 秒步长执行离线推理。逐声道处理并保留输入声道数，输出帧数为输入帧数乘以 48000 再除以输入采样率，向上取整。各轨共享特征计算，只计算请求的掩码和重建结果。模型估计的音乐与音效可能串音，各轨相加不保证精确还原输入。

## 响应

`output=bytes` 时，单轨直接返回 `audio/wav` 或 `application/octet-stream`。多轨返回 `multipart/mixed`，从响应头的 `boundary` 解析各部分，按每部分 `Content-Disposition` 的 `name` 识别轨道。响应头还提供 `X-Audio-Sample-Rate`、`X-Audio-Channels`、`X-Audio-Stems` 和 `X-Request-Id`。不提供流式输出。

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

## 错误和资源

错误使用统一的 JSON `error` 结构。参数、格式或任务不匹配返回 400，模型不存在返回 404，请求体过大返回 413，队列或内存不足返回 503，推理超时返回 504。单模型串行处理，最多排队 4 个请求。断开连接会取消排队任务或在后续计算检查点停止推理。
