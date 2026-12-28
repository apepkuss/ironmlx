# 音频 API 本机文件引用

[English](../audio-file-jobs.md) · [API 参考](api-reference.md)

同一台 Mac 上的原生客户端可通过回环地址交换文件引用。例如 IronVoice 把视频解封装后的音频写进任务目录，IronMLX 完成分离，IronVoice 再把对白的文件名交给 ASR。两次请求之间无需下载或重新上传对白。模型服务仍会读取、解码和写入音频。

## 选择传输方式

| 输入 | 输出 | 适用情况 |
| --- | --- | --- |
| 上传字节 | 返回字节 | 现有客户端、跨设备、短音频 |
| 本机引用 | 返回字节 | 本机已有文件，立即消费结果 |
| 上传字节 | 文件清单 | 本机音频在内存中，结果需要落盘 |
| 本机引用 | 文件清单 | 本机多步骤处理，音轨将被复用 |

另一台设备使用 [LAN HTTPS 和 Bearer API Key](security-boundary.md)，沿用原有上传和响应格式。LAN 禁止创建文件任务和使用本机引用。不要转发任务凭据。跨设备客户端仍可自行将响应保存到自己的磁盘。

## 本机任务

App 后端和 CLI EnginePool 支持以下回环接口。使用客户端配置的本机地址，App 默认端口为 9068。

1. `GET /v1/audio/file-jobs` 探测能力，当前 `version` 为 1。旧版本不支持时，在开始推理之前选择字节传输。
2. `POST /v1/audio/file-jobs` 携带 `X-IronMLX-Audio-Files: 1`，无需正文。原生客户端不发送 `Origin`。201 响应包含独立临时目录 `directory` 和 `idle_timeout_seconds`。客户端从该目录的 `.credential` 读取凭据，通过请求头 `X-IronMLX-Audio-Job` 传入。目录权限为 0700，凭据和服务生成的音轨为 0600。客户端若无法访问服务进程的临时目录，应使用字节传输。
3. 将完整输入写入目录再提交，使用普通文件名。首字符须为 ASCII 字母或数字，其余字符可含字母、数字、点、连字符和下划线，最多 255 字节。禁止绝对路径、子目录、符号链接和多重硬链接。推理期间不要改写文件。
4. 在归档需要的结果之后，携带同一凭据调用 `DELETE /v1/audio/file-jobs`。204 表示任务目录及其中的所有文件已删除。请保留原始媒体，目录中仅存放临时副本和中间结果。

每个监听器最多 32 个任务。正在执行的请求会保留任务，期间释放返回 409。空闲 3600 秒后引用失效，服务每分钟检查回收。服务重启后重新建任务，异常退出可能留下系统临时文件。无效凭据或 LAN 引用返回 403，引用非法、文件缺失或同时提供两种输入返回 400。达到任务数上限返回 503。写入失败时不返回部分清单，未提交的服务输出会清理。客户端超时后应先检查任务状态或释放任务，避免盲目重复推理。

## 接口字段

| 接口 | 输入 | 输出 |
| --- | --- | --- |
| [分离](audio-separations-api.md) | multipart 的 `file` 或文本字段 `file_ref`，二选一 | `output=bytes`（默认）或 `output=file` |
| [转写、强制对齐、说话人分离](audio-transcriptions-api.md) | 同样用 `file_ref` 替代 `file`，其他参数不变 | 维持原有文字、字幕和结构化结果 |
| [语音合成](audio-speech-api.md) | JSON 的 `ref_audio` 可使用原有 Base64 字符串或 `{"file_ref":"voice.wav"}` | 非流式 WAV 支持 `"output":"file"`，默认 `bytes` |
| 创建或更新声音档案 | 同样支持 `ref_audio` 引用。服务将参考音频复制进持久化档案 | 返回档案元数据，预览接口仍返回原始音频 |

流式 PCM、WebSocket 和 WebRTC 继续传输字节。文件引用沿用每个接口的格式、时长和资源限制。音源分离的 `pcm_f32le` 是无文件头导出格式，需要继续交给其他音频接口时请选 WAV。文件清单按请求顺序返回，文件名由服务生成。只有在收到成功响应后才使用对应文件。

```json
{"files":[{"stem":"speech","file_ref":"a13b-speech.wav","format":"wav","sample_rate":48000,"channels":2,"frames":576000}]}
```

## 分离对白并转写

示例假设模型已注册、客户端具有目录访问权限并使用了本机服务。只有文本结果离开任务目录。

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
