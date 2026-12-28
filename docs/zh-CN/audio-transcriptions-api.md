# 语音识别、对齐与说话人分离 API

[English](../audio-transcriptions-api.md)

转写、强制对齐和说话人分离均可用 [本机文件引用](audio-file-jobs.md) 的 `file_ref` 替代上传字段 `file`。LAN 客户端继续上传音频。

IronMLX 的 App 后端和模型池服务均提供 OpenAI 兼容的
`POST /v1/audio/transcriptions`，使用原生 Rust/MLX 在本地推理，支持：

- `mlx-community/Qwen3-ASR-0.6B-8bit`
- `mlx-community/Qwen3-ASR-1.7B-8bit`

## App 服务管理

在模型管理中下载或导入模型并加载，App 负责管理模型与推理服务状态。
上游应用通过转写 API 提交音频、语言和可选的背景或词汇提示，并处理返回文本。
Dashboard 不提供转写客户端。已注册的模型也支持通过 API 请求按需加载。

先前仅下载保存的快照会通过原生预检重新确认支持状态，保留已下载的权重文件。
ASR 模型不能设为默认聊天生成模型。

## API

请求使用 `multipart/form-data`，需要 `model` 以及 `file` 或 `file_ref`。
可选字段为 `language`、`prompt`、`response_format` 和 `timestamp_granularities[]`。
省略 `language` 时自动识别。`response_format` 支持六个值：

| 值 | 返回内容 | 调用模型 |
| --- | --- | --- |
| `json`（默认） | JSON 格式的转写文字 | 仅 ASR |
| `text` | 纯文本 | 仅 ASR |
| `verbose_json` | 转写文字、时长及指定粒度的时间戳 | ASR 加固定 ForcedAligner |
| `srt` | SubRip 字幕文本 | ASR 加固定 ForcedAligner |
| `vtt` | WebVTT 字幕文本 | ASR 加固定 ForcedAligner |
| `diarized_json` | 带说话人和时间戳的转写文字 | ASR、固定 ForcedAligner 与 Nemotron |

只做单模型转写时，使用 `json` 或 `text`，不传 `timestamp_granularities[]`。
字幕请求也不传此字段；它只用于 `verbose_json`。
采用贪心解码，接受 `temperature=0`。使用 `stream=true`、`response_format=json` 时返回 SSE，
事件为 `transcript.text.delta` 和 `transcript.text.done`；拼接增量文本即可得到最终文本。

```sh
curl http://127.0.0.1:9068/v1/audio/transcriptions \
  -F model=mlx-community/Qwen3-ASR-0.6B-8bit \
  -F file=@speech.wav \
  -F language=zh
```

```json
{"text":"甚至出现交易几乎停滞的情况。"}
```

OpenAI SDK 可通过 IronMLX 的 `base_url` 调用 `audio.transcriptions.create`；
模型名使用上述本地模型 ID，认证沿用当前网络模式。Anthropic Messages 不承载 ASR。

CLI 也可直接使用本地快照：

```sh
ironmlx transcribe --model /absolute/path/to/snapshot --audio speech.wav --language zh
ironmlx serve --model /absolute/path/to/snapshot --model-id mlx-community/Qwen3-ASR-0.6B-8bit
```

App 后端的 `/admin/api/models/register`、`/admin/api/models/load` 使用现有
`model`、`model_dir` 字段。ASR 不需要 IndexTTS 的 `audio` 资源配置，也不额外下载
音色、词典或辅助模型。模型池清单使用普通 `id`、`path`、`load_policy` 字段。

## 长音频与资源边界

服务端在低能量位置将长录音自动分为连续的 25–30 秒片段，逐段识别并合并文本。
音频不裁剪，分段不重叠、不跳过样本；英文片段之间补空格，中文等文本直接拼接。
每段默认最多生成 1,024 个 token，达到生成上限会报错，不将截断结果当作成功返回。
实时识别的已确认前缀也计入该段预算，连续更新不会绕过设置。

App 的模型参数页为每个 ASR 模型分别保存以下设置，修改用于新请求与新实时会话，
重启后由 App 恢复到后端：

| 模型 | 默认最大音频时长 | 默认每段最大输出 Token |
| --- | --- | --- |
| Qwen3-ASR-0.6B-8bit | 1,200 秒 | 1,024 |
| Qwen3-ASR-1.7B-8bit | 1,200 秒 | 1,024 |

两个规格没有官方给出的不同上限，因此采用相同初始策略，用户可分别调整。
时长参考[官方分段策略](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/utils.py)，
输出预算参考[官方评测配置](https://github.com/QwenLM/Qwen3-ASR#evaluation)；
这些是 IronMLX 的默认策略，不是模型的硬上限。时长可设为 1–7,200 秒，
输出预算可设为 1–8,192 Token。时长限制适用于一次文件请求或一轮显式提交的实时输入，
输出预算适用于每个识别片段，不限制合并后全文的总 Token 数。留空恢复该模型的默认值。
超过 20 分钟的文件应先提高该模型的时长设置，自动分段处理仍保留。

App 通过本机管理端点 `POST /admin/api/models/asr` 应用设置，
正文为 `{"model":"模型 ID","settings":{"max_audio_duration_seconds":1200,"max_output_tokens":1024}}`。
`GET /admin/api/models/asr?model=模型ID` 返回有效设置和模型默认值。
该端点不加载权重、不重载模型，也不修改正在进行的请求；App 将设置持久化在模型参数中。

- 支持 WAV PCM/浮点、FLAC、MP3；最大时长按模型设置，服务允许至多两小时，编码文件最大 128 MiB、解码 PCM 最大 512 MiB。
  高采样率或双声道录音可能先达到解码字节上限。
- 单声道或双声道、8–96 kHz，原生转换为 16 kHz 单声道。
- 背景提示最多 16,384 个 UTF-8 字节。
- 每模型最多四个排队 GPU 任务；长录音在片段间让出工作线程，使实时请求能穿插执行。
- 上传超时 60 秒；处理期限为 180 秒加录音时长的两倍。
- 断开请求会取消计算；已提交的 GPU 工作完成后才释放模型租约和内存预留。

不支持的参数、重复的普通字段、不支持的输出格式和非零温度会明确报错。
带说话人的输出使用下文的组合工作流。流式文件转写要求 `response_format=json`。

## 带时间戳转写：固定双模型流程

向现有转写接口传入 `response_format=verbose_json`。`model` 仍选择两款受支持的
Qwen3-ASR 中的一款；IronMLX 先转写，再用固定的
`mlx-community/Qwen3-ForcedAligner-0.6B-8bit` 对齐每段音频和识别文字。
请提前下载、注册该辅助模型，请求不会自动下载权重。当前不提供 `alignment_model`
参数或任意模型组合接口。

```sh
curl http://127.0.0.1:9068/v1/audio/transcriptions \
  -F model=mlx-community/Qwen3-ASR-0.6B-8bit -F file=@speech.wav \
  -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word' -F 'timestamp_granularities[]=segment'
```

响应包含 `task`、`text`、`language`、`duration`（秒），以及请求的
`words: [{word,start,end}]` 和／或 `segments: [{id,text,start,end}]`。
`timestamp_granularities[]` 是数组字段，`[]` 表示可传入多个值。
`word` 请求字词级时间戳，`segment` 请求片段级时间戳；同时请求时，像上例一样
重复传入同名 multipart 字段。此字段仅适用于 `verbose_json`，省略时默认 `segment`；
在其他输出格式下传入会报错。两种时间戳均来自真实对齐；片段时间覆盖该 ASR 窗口中
首个至最后一个对齐单元，不代表按句分段或 VAD 边界。长音频结果会加上窗口在
原始录音中的时间偏移。普通 `json`／`text` 和 SSE 仍只调用 ASR；时间戳 JSON 使用
非流式 `verbose_json`，字幕使用下文的非流式 `srt` 或 `vtt`。
文件时间戳接口与下文的可选实时说话人标注独立；后者也提供已对齐文字的时间戳。
字段遵循 [OpenAI 转写契约](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create)，
不伪造 Whisper 专属的 token 评分或置信度字段。

缺少辅助模型、对齐语言不受支持、容量不足或对齐失败时，整个请求报错，不返回
缺失或伪造时间戳的成功结果。进入对齐步骤前释放 ASR 租约，仍遵守原有模型数量、
固定加载与内存策略：App 达到模型数量上限会拒绝加载，通常需要给两款模型留出
加载名额；使用 lazy 模型的模型池服务可以按既有策略卸载空闲且未固定的模型，
因此可以只保留一个加载名额。

## 独立强制对齐（IronMLX 扩展）

`POST /v1/audio/alignments` 使用 multipart，必须提供 `model`、音频（`file` 或 `file_ref`）、`text`、
`language`。`model` 指定已注册的 ForcedAligner；此接口仅对齐，不运行 ASR。
`response_format` 支持 `json`（默认）、`srt` 或 `vtt`。
不接受采样参数、提示词、流式输出或时间戳粒度参数。
这是 IronMLX 扩展接口，不是 OpenAI 或 Anthropic 标准 API。

```sh
curl http://127.0.0.1:9068/v1/audio/alignments \
  -F model=mlx-community/Qwen3-ForcedAligner-0.6B-8bit \
  -F file=@speech.wav -F 'text=甚至出现交易几乎停滞的情况。' -F language=zh
```

JSON 返回 `{text,language,duration,words:[{word,start,end}]}`，时间单位为秒。
独立对齐最多接受 300 秒音频、16,384 个 UTF-8 字节的文字和 2,048 个有声文字单元；
音频和文字合计不能超过 8,192 个上下文 token。更长的独立对齐输入应由上游拆成
相互匹配的音频／文字对，不能在不知道文字归属的情况下仅切音频。组合流程则利用
各 ASR 窗口的转写文字自动处理，并沿用对应 ASR 模型的时长设置。
文件、上传、排队、取消和内存边界与转写接口共用。

该对齐模型支持中文、粤语、英语、德语、西班牙语、法语、意大利语、葡萄牙语、俄语、
日语和韩语。其他语言仍可普通转写，但不能使用此固定对齐流程。
中文汉字逐字对齐，空格分隔的文字按清理后的词处理。本原生实现对日语逐字符对齐、
韩语按空格单位对齐，不使用上游 nagisa／soynlp 分词；因此 `words` 不保证在所有语言
中都是语言学意义上的词。标点保留在顶层全文中，没有独立时间戳。
模型预测时间戳的粒度为 80 ms，返回小数秒不表示具有更细精度。
对齐给定文字不等于验证文字识别正确。

App 将该模型标为 `runtime_kind: "alignment"`，支持音频输入，不支持流式输出、
默认聊天模型、生成采样或输出 Token 参数。旧的已校验仅下载快照在加载时通过
原生预检后升级，保留已有权重。App 不增加录音或转写操作页面。

## SRT 与 WebVTT 字幕

转写接口使用 OpenAI 已定义的 `response_format=srt` 或 `response_format=vtt`。
后端调用所选 Qwen3-ASR 和固定 ForcedAligner，请提前注册两款模型。
独立的 IronMLX 强制对齐接口也接受这两个格式，使用已有 `text` 和 `language`，不运行 ASR。
省略仅用于 `verbose_json` 的 `timestamp_granularities[]`。
`stream=true` 会报错；字幕按完整文档返回。

```sh
# 音频 -> 转写 -> 对齐 -> SubRip 文本
curl http://127.0.0.1:9068/v1/audio/transcriptions \
  -F model=mlx-community/Qwen3-ASR-0.6B-8bit \
  -F file=@speech.wav -F language=zh -F response_format=srt \
  -o speech.srt

# 音频 + 已有文字 -> 对齐 -> WebVTT 文本
curl http://127.0.0.1:9068/v1/audio/alignments \
  -F model=mlx-community/Qwen3-ForcedAligner-0.6B-8bit \
  -F file=@speech.wav -F 'text=甚至出现交易几乎停滞的情况。' \
  -F language=zh -F response_format=vtt -o speech.vtt
```

| 格式 | Content-Type | 时间格式 | 文件头 |
| --- | --- | --- | --- |
| `srt` | `application/x-subrip; charset=utf-8` | `HH:MM:SS,mmm` | 无文件头，字幕条目带序号 |
| `vtt` | `text/vtt; charset=utf-8` | `HH:MM:SS.mmm` | `WEBVTT` 后空一行 |

响应体为 UTF-8 字幕文本，不使用 JSON 包装，也不返回服务端文件地址。
上游可自行保存为 `.srt` 或 `.vtt`。例如：

```srt
1
00:00:00,400 --> 00:00:03,680
甚至出现交易几乎停滞的情况。

```

字幕条目使用原始录音坐标中的对齐字词时间，跨 ASR 窗口重新分段，
不会直接将一个 25–30 秒识别窗口当成一条字幕。默认在条目已有一秒时优先按句末标点分段，
在已有三秒或一行文字时考虑分句标点，并在至少 600 ms 的停顿处分段。
目标为每条六秒、最多两行，每行 42 个显示单位；汉字等全宽字符按两个单位计算。
这些是排版启发规则，不是语言学分句或广播字幕标准认证。
单个长对齐单元，或合并无时长单元时，可能超出目标；不会为满足限制而丢弃文字。
本次不增加字幕样式请求参数。

保留原文标点与大小写，统一空白字符，并在字幕正文中转义字面的 `&`、`<`、`>`。
零时长单元与邻近的有时长内容合并。若非空讲话无法形成毫秒精度下的正时长区间，
返回 HTTP 422，`error.code=subtitle_timing_unavailable`，不猜测时间或返回半份字幕。
无效或与文字不匹配的对齐返回 OpenAI 形状的 `subtitle_output_failed` 服务端错误。
识别文字为空时返回空 SRT，或仅含 WebVTT 文件头的文档，不添加占位条目。

字幕导出继承 ASR 识别错误和对齐精度，包括模型的 80 ms 时间戳分类粒度及可能的长静音偏差；
毫秒格式不提高准确率。原有时长、上下文、模型依赖、容量、超时与取消规则继续生效。
SSE 和实时 WebSocket 不增加字幕输出，Dashboard 不增加转写控件。

## 说话人分离：Nemotron 3

`mlx-community/Nemotron-3-Diarization` 的 BF16 版本已通过 Rust/MLX 原生运行，
验证快照为 `59ed2dbfc1346dcea9d423c71306a3a2499c568f`。
最多区分 8 位说话人，保留重叠讲话。`speaker_0` 等编号按出现顺序分配，
仅在同一份录音内有效，不代表真实身份，也不能跨录音直接比较。
输出帧步长为 10 ms，不代表边界准确率达到 10 ms。
App 负责下载、加载、卸载、按需淘汰及状态展示；已验证的旧“仅下载”快照
通过原生元数据预检后直接升级，无需重新下载权重。不增加录音或转写客户端 UI。
模型采用 [OpenMDW-1.1](https://huggingface.co/nvidia/Nemotron-3-Diarization)，
由用户下载，App 不内置模型权重。

### 独立说话人分离 API（IronMLX 扩展）

`POST /v1/audio/diarizations` 接收 multipart 的 `model` 与二进制 `file`。
只运行说话人分离，不返回转写文字，也不拆出每个人的独立音轨。
支持 WAV、FLAC、MP3，8–96 kHz 的单/双声道会转换为 16 kHz 单声道。
每次限制为编码音频 128 MiB、解码 PCM 512 MiB、录音两小时；
原有输入容量、模型队列、内存、超时和取消规则继续生效。

| 可选字段 | 默认值 | 取值 |
| --- | --- | --- |
| `response_format` | `json` | `json`、`rttm` |
| `threshold` | `0.5` | 活动概率阈值，严格大于 0 且小于 1 |
| `min_duration` | `0` | 最小讲话段时长，0–30 秒；先过滤，再合并间隔 |
| `merge_gap` | `0` | 合并同一说话人讲话段的最大间隔，0–5 秒 |
| `latency` | `offline` | `offline`、`low`、`very_low`、`ultra_low` |
| `stream` | `false` | JSON 输出时可以设置 `true` |

四种延迟预设的输入缓冲分别为 30.4、1.04、0.64、0.32 秒，
不包含计算时间及 STFT 前瞻。低延迟会减少可用上下文。
说话人缓存与 FIFO 在窗口间持续保留，大小有界。
不接受语言、已有文字、提示词、生成采样、姓名参考及指定说话人数；不支持的字段明确报错。

```sh
curl http://127.0.0.1:9068/v1/audio/diarizations \
  -F model=mlx-community/Nemotron-3-Diarization -F file=@meeting.wav

curl http://127.0.0.1:9068/v1/audio/diarizations \
  -F model=mlx-community/Nemotron-3-Diarization -F file=@meeting.wav \
  -F response_format=rttm -o meeting.rttm
```

JSON 结构为 `{duration,num_speakers,segments:[{speaker,start,end}]}`。
时间单位为秒，使用原始录音坐标；不同说话人的时间段可以重叠。
`num_speakers` 是出现过的输出编号数，不是经过独立核实的人数。
RTTM 为 UTF-8 的 `text/plain`，每个讲话段一行 `SPEAKER audio 1 起点 时长 ...`。

`stream=true` 返回 SSE：`diarization.chunk` 携带 `{type,start,end,segments}`，
最后的 `diarization.done` 携带 `{type,result}`。
窗口边界可能拆开讲话段，中间事件的最短时长和间隔规则在各窗口内计算；
最终结果会按整段录音重新过滤与合并，以最终结果为准。流式失败返回 OpenAI 形状的 `error` 事件。
这是上传文件的流式处理，不是麦克风 WebSocket 协议；Rust 模型接口另有
保持状态的 `init_stream` / `feed`，结束时需要最终刷新。

### 带说话人的转写：固定三模型工作流

在 `POST /v1/audio/transcriptions` 使用 OpenAI 已定义的
`response_format=diarized_json`，`model` 选择已支持的任一 Qwen3-ASR。
先注册所选 ASR、固定的 Qwen3-ForcedAligner 和 Nemotron 模型。
依赖检查在 ASR 推理前完成；后端依次识别文字、对齐字词、对同一录音做说话人分离，
再按时间重叠关系归属字词。独立服务器的 lazy 模型池可在步骤之间淘汰模型，只有一个加载槽位时也能执行。
App 仍遵循手动容量策略，需要给三个模型预留加载槽位，或先卸载其他模型。

```sh
curl http://127.0.0.1:9068/v1/audio/transcriptions \
  -F model=mlx-community/Qwen3-ASR-0.6B-8bit -F file=@meeting.wav \
  -F language=zh -F response_format=diarized_json
```

响应使用 OpenAI 的 `task`、`duration`、`text`、`segments` 字段；
每个文字段有 `type=transcript.text.segment`、`id`、`speaker`、`start`、`end`、`text`。
IronMLX 额外返回每段的 `speakers`、`ambiguous` 和独立的 `diarization` 结果。
某位说话人与一个字词重叠至少 20% 时进入候选，唯一候选获得归属；
多个候选返回 `speaker=unknown`、候选列表及 `ambiguous=true`；没有候选则为
`unknown`、空列表。相邻且归属相同的内容会合并，保留原文标点。
这不提供混合声音分离，也不能补回 ASR 漏掉的文字。
目前组合工作流按非流式请求执行；省略只用于 `verbose_json` 的 `timestamp_granularities[]`。
为兼容客户端，接受 `chunking_strategy=auto`，实际沿用 IronMLX 已定义的 ASR 分段规则。
其他分段配置和真实身份识别尚不支持。实时连接可通过下文的 IronMLX 扩展启用说话人标注。
现有 SRT/VTT 继续使用 ASR 加对齐的行为。

本地 CLI 示例：

```sh
ironmlx diarize --model /path/to/Nemotron-3-Diarization --audio meeting.wav
ironmlx diarize --model /path/to/Nemotron-3-Diarization --audio meeting.wav \
  --latency low --response-format rttm
```

## 实时识别

上游应用连接：

```text
ws://127.0.0.1:9068/v1/realtime?intent=transcription&model=mlx-community/Qwen3-ASR-0.6B-8bit
```

LAN 模式使用现有的认证 `wss` 端点和 Bearer 请求头。App 后端与模型池服务均支持该路径；
App 不提供录音客户端。服务端先发送 `session.created`，随后可配置会话：

```json
{"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"mlx-community/Qwen3-ASR-0.6B-8bit","language":"zh"},"turn_detection":null}}}}
```

支持可选 `prompt`。省略 `language` 自动识别，也可用单元素 `languages` 数组。
会话配置仅在两次音频轮次之间修改。未知处理选项会被拒绝。
也接受 beta 格式的 `transcription_session.update` 和 PCM16 字段名。

持续发送 **24 kHz、单声道、带符号 PCM16、小端序**样本的 Base64：

```json
{"type":"input_audio_buffer.append","audio":"BASE64_PCM16"}
```

每条追加消息最多四秒，建议按较短音频帧发送。每累积两秒新音频便执行一次识别，
无需先提交音频结束。实现重新编码当前音频窗口，并在初始更新后回退五个 token 构造稳定前缀。
连续输入在不超过 30 秒的窗口内寻找低能量边界，自动确认一个结果项并开始下一项，使会话内存保持有界。
边界不会早于当前已识别音频的位置。

根据 `item_id` 处理以下事件：

| 事件 | 上游应用行为 |
| --- | --- |
| `conversation.item.input_audio_transcription.partial` | IronMLX 扩展：用 `transcript` 替换当前临时文本；`revision` 在当前结果项内递增 |
| `conversation.item.input_audio_transcription.delta` | 追加稳定文本 `delta` |
| `conversation.item.input_audio_transcription.completed` | 用 `transcript` 作为最终确认文本 |
| `conversation.item.input_audio_transcription.failed` | 处理当前结果项的错误，不能视为成功 |

不要将临时全文与稳定增量拼入同一个文本缓冲区。
上游检测语音结束后发送 `input_audio_buffer.commit`，至少需要 100 ms 音频；
服务端发送 `input_audio_buffer.committed` 与最终结果，连接继续接受下一轮音频。
`completed` 增加 IronMLX 扩展字段 `is_final`：自动窗口结果为 `false`，
显式提交轮次的最后一个结果为 `true`。提交时仍有多个待处理窗口，应等待该标记再结束接收。
`input_audio_buffer.clear` 取消并丢弃当前轮次，返回 `input_audio_buffer.cleared`。
断开连接会取消正在执行的工作。

每进程最多八个实时连接；单连接最多缓冲 60 秒音频；WebSocket 消息最大 512 KiB；
空闲超时 90 秒，连接与累计输入音频限制两小时。输入过快或队列满时明确报错。
活跃会话持有模型租约；延迟取决于硬件和并发负载，建立连接本身不代表满足某个延迟指标。

协议实现 OpenAI Realtime 的转写子集，并增加上述可修订临时文本事件。
支持下文的 WebRTC 接入；不提供降噪或音频生成。可选说话人标注与时间戳见下文。
麦克风采集和文本展示由上游应用负责；客户端 VAD 可按需使用。

### WebRTC 接入（OpenAI Realtime 风格）

WebRTC 与 WebSocket 共用转写、VAD、可选说话人标注和资源调度。新增的是音频传输方式；
App 仍不提供录音或结果展示界面。使用标准浏览器 `RTCPeerConnection`，
发送一条 Opus 音频轨道，并创建可靠、有序、名为 `oai-events` 的 DataChannel。
音频走媒体轨道，JSON 会话事件走 DataChannel，不通过 DataChannel 发送 Base64 音频。

创建端点为 `POST /v1/realtime/calls`，请求采用 multipart：

| 字段 | 含义 |
| --- | --- |
| `sdp` | 浏览器生成的 SDP offer，最多 64 KiB；提交前等待本地 ICE 收集完成 |
| `session` | 可选 JSON 字符串；支持下方的转写会话配置 |

```json
{"type":"transcription","audio":{"input":{"transcription":{"model":"mlx-community/Qwen3-ASR-0.6B-8bit","language":"zh"},"turn_detection":{"type":"server_vad"},"diarization":{}}}}
```

省略 `diarization` 默认关闭；`{}` 开启默认说话人标注，`null` 关闭。
也可指定 `model`、`threshold`、`latency`，与下文 WebSocket 扩展一致。
辅助模型仍固定为 Qwen3-ForcedAligner 和 Nemotron，开启时需准备三个模型的加载容量。
本端点也接受 `type: "realtime"`，将其规范为仅转写会话；不提供语音生成或对话模型调用。
ASR 模型放在 `audio.input.transcription.model`；不要使用生成模型的会话字段。
初始 VAD 默认开启，可显式设 `turn_detection: null` 使用手动提交。

服务端返回 **201 Created**、`Content-Type: application/sdp`，正文为 SDP answer。
将 answer 传给 `setRemoteDescription`。`Location` 头给出
`/v1/realtime/calls/{call_id}`。连接成功后，DataChannel 返回 `session.created`，
随后发送与 WebSocket 相同的转写、VAD 和说话人事件。
也接受 `application/sdp` 的原始 SDP 正文，并用 URL 的 `model` 参数指定 ASR 模型；
其他配置可在发送语音前通过 DataChannel 的 `session.update` 更新。
SDP 自行协商 Opus 的 48 kHz RTP 时钟与双声道格式标识，后端解码为 24 kHz 单声道 PCM；
会话中的 PCM 格式描述的是内部推理输入，不能用它改变媒体轨道的协商格式。
只接受一条发送音频轨道和一个 DataChannel，不接受视频或其他音频编码。

```sh
curl http://127.0.0.1:9068/v1/realtime/calls \
  -F 'sdp=<offer.sdp' \
  -F 'session={"audio":{"input":{"transcription":{"model":"mlx-community/Qwen3-ASR-0.6B-8bit","language":"zh"}}}}' \
  -D call-headers.txt -o answer.sdp
curl -X POST http://127.0.0.1:9068/v1/realtime/calls/CALL_ID/hangup
```

`POST /v1/realtime/calls/{call_id}/hangup` 返回 200 并关闭连接、取消未完成工作；
不存在或已清理的连接返回 404。挂断不等待转写完成。需要最后结果时，先结束讲话并保持静音
供 VAD 提交，或通过 DataChannel 发送 `input_audio_buffer.commit`，等待 `completed`
或启用标注时的 `diarized` 最终项，再挂断。音频轨道和 DataChannel 之间没有全局消息顺序，
手动提交前应停止讲话并留出媒体到达的时间；服务端会先排空已收到的短时重排序缓冲。
`input_audio_buffer.clear` 同时丢弃待排序音频并重置当前转写/说话人上下文。
修改会话时，暂停 RTP 发送并等待当前轮次和标注完成，收到更新确认后再恢复。

浏览器必须运行在 HTTPS 或 localhost 上。LAN 模式沿用现有 HTTPS 端点和 Bearer 认证。
默认允许 localhost、回环地址，以及当前服务接口地址的安全来源访问这两个端点；
其他前端来源用 `IRONMLX_WEBRTC_ALLOWED_ORIGINS` 配置逗号分隔的精确 HTTPS origin，
例如 `https://speech.example.com`。浏览器可直接发送 Bearer 头，也可由上游服务器代理
SDP 请求，避免将长期 API key 放在浏览器中。不新增临时密钥签发或 SIP 接口。

服务端媒体 UDP 套接字绑定收到请求的服务接口，默认不联系外部 ICE 服务。
可通过 `IRONMLX_WEBRTC_ICE_SERVERS` 配置标准 ICE server JSON 数组：

```json
[{"urls":["stun:stun.example.com:3478"]},{"urls":["turn:turn.example.com:3478"],"username":"USER","credential":"PASSWORD"}]
```

`IRONMLX_WEBRTC_ICE_POLICY` 默认为 `all`；设为 `relay` 可要求后端只使用 TURN 中继候选。
如果收集不到可用候选，建连请求返回 `webrtc_ice_unavailable`（503）。
浏览器自己的 STUN/TURN 配置放在 `RTCPeerConnection({iceServers})` 中，
与后端配置分别生效。跨 NAT 时需部署可达的 STUN/TURN 或合适的网络转发；
IronMLX 不包含 STUN/TURN 服务端。HTTP 的 HTTPS 端口与媒体 UDP 端口是不同的通道。
本实现一次交换完整 SDP，不提供后续 PATCH trickle ICE 或连接内重新协商；
网络接口变化后重新创建 call。

WebRTC 与 WebSocket 合计最多八个实时会话，沿用两小时连接/输入和 90 秒输入空闲限制。
创建请求最多 128 KiB；ICE 收集超时 20 秒，创建总超时 30 秒，
SDP 返回后等待 DataChannel 打开最多 30 秒。DataChannel 单消息最多 256 KiB，
发送缓冲有界，慢接收者会在超时后断开；传输层最多缓存 128 条待处理输入消息。
RTP 排序缓冲最多 64 包、常规等待 60 ms；丢包或 DTX 的时间间隔保留为静音，
不把后续文字向前移动。超过 60 秒的 RTP 时钟跳变、解码失败或积压会明确报错并结束连接。
这些缓冲及模型窗口不是端到端延迟承诺。

可直接复用上游浏览器模块 [`examples/webrtc-transcription-client.js`](../../examples/webrtc-transcription-client.js)：

```javascript
import { connectTranscription } from './webrtc-transcription-client.js';
const client = await connectTranscription({
  baseUrl: 'http://127.0.0.1:9068', language: 'zh', diarization: true,
  onEvent: event => console.log(event)
});
// 等待所需的最终转写/标注后结束；hangup 会取消剩余工作。
await client.hangup();
```

该模块负责麦克风采集、SDP 交换和挂断；展示逻辑仍由上游实现。
后端使用原生 WebRTC 协议栈及静态链接的 libopus，无需 FFmpeg、Python 或浏览器进程。
浏览器仅用于上游和开发验收。

### 实时说话人标注（IronMLX 扩展）

在 WebSocket 或 WebRTC 转写会话的 `session.audio.input.diarization` 中设置对象即可启用；默认关闭，
设为 `null` 关闭。该字段与下面三个新事件是 IronMLX 扩展，不是 OpenAI 标准字段。
需注册并准备好 Qwen3-ASR、固定 Qwen3-ForcedAligner-0.6B-8bit 和
`mlx-community/Nemotron-3-Diarization`，并提供至少三个模型的加载容量。
App 仍只提供后端服务，不增加麦克风或转写操作控件。

```json
{"type":"session.update","session":{"audio":{"input":{"transcription":{"language":"zh"},"diarization":{"model":"mlx-community/Nemotron-3-Diarization","threshold":0.5,"latency":"low"}}}}}
```

`diarization: {}` 使用以上默认值。`threshold` 必须大于 0 且小于 1；
`latency` 支持 `low`、`very_low`、`ultra_low`，对应模型输入窗口约 1.04、0.64、0.32 秒，
不是端到端延迟保证。实时模式不接受 `offline`、`min_duration`、`merge_gap`、
指定人数或已知说话人信息。只支持上述固定辅助模型组合。
手动 `commit` 和服务端 VAD 都可使用；静音也必须随原始音频持续发送给服务端。
24 kHz PCM 会在保留跨包相位和滤波器上下文的前提下转换为 Nemotron 所需的 16 kHz。

| 新事件 | 含义与客户端处理 |
| --- | --- |
| `input_audio_buffer.diarization.started` | 启用或重置后的 `diarization_id` 和 `audio_start_ms`；以该 ID 区分说话人上下文 |
| `input_audio_buffer.diarization.delta` | 持续返回 `start`、`end` 与活动 `segments`；时间为接受音频时间轴上的秒数，可能没有活动或多人重叠，跨块的同一说话人区间可以连续 |
| `conversation.item.input_audio_transcription.diarized` | 当前确认文字经过强制对齐后的说话人结果；按 `item_id` 与原 `completed` 事件关联，使用 `segments` 展示带时间戳及说话人的文字 |

原有 `partial`、`delta` 和 `completed` 事件的含义保持不变，临时文字不附加推测标签。
启用标注后，`completed` 只代表文字完成，还应等待同一 `item_id` 的 `diarized`。
`diarized` 包含 `content_index`、`diarization_id`、`transcript`、`language`、`is_final`、
原始全局时间 `start/end`、文字 `segments` 和独立活动结果 `diarization`。
文字分段的 `speaker`、`speakers`、`ambiguous` 与文件组合流程相同；
重叠讲话保留候选标签并返回 `unknown`，不假装已经分离重叠语音。
分段文字拼接后等于该项的 `transcript`，其中 `start/end` 也使用全局秒数。

```json
{"type":"conversation.item.input_audio_transcription.diarized","item_id":"item_...","content_index":0,"diarization_id":"diar_...","transcript":"你好。","language":"Chinese","is_final":true,"start":2.0,"end":4.0,"segments":[{"type":"transcript.text.segment","id":"seg_0","speaker":"speaker_0","speakers":["speaker_0"],"ambiguous":false,"start":2.4,"end":3.2,"text":"你好。"}],"diarization":{"duration":2.0,"num_speakers":1,"segments":[{"speaker":"speaker_0","start":2.3,"end":3.4}]}}
```

说话人模型保留同一上下文的缓存，跨显式提交、VAD 轮次及 30 秒滚动窗口延续标签，
不会每轮重新初始化。提交末尾使用当前音频的副本补齐右侧上下文，不污染后续流状态。
确认标注使用当时的音频快照，不因后续音频自动修订；在线结果可能与整段录音离线重算不同。
客户端用 `diarized.segments` 展示确认文字，活动事件用于独立活动时间轴。
标签是模型给出的会话内编号，不保证真实身份或无误识别。

清空会取消当前与排队工作、丢弃尚未返回的标注，并创建新的 `diarization_id`；
已接受音频的全局时间轴继续前进。修改说话人配置也会开启新上下文；
保持配置不变时修改语言、prompt 或 VAD 会保留上下文。
只能在音频与标注均处理完成后修改会话设置；非法配置不会替换原配置。
每连接最多缓存 60 秒待处理音频，标注队列最多 16 项且音频总量最多 60 秒，
活动历史最多保留 90 秒；输入过快时先拒绝追加，不静默丢包。
推理或对齐失败会返回 `realtime_diarization_failed` 并结束连接；断连会取消工作并释放模型租约。

### 服务端 VAD

通过 `session.audio.input.turn_detection` 启用，也接受 beta 顶层
`session.turn_detection`：

```json
{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500}}}}}
```

省略配置时保留当前模式；初始为手动模式（`null`）。在轮次之间将
`turn_detection` 设为 `null` 可关闭 VAD。阈值范围 0–1，前置保留范围
0–1,000 ms，静音时长范围 100–3,000 ms。
Earshot 1.2.2 使用内置分类器在本地 CPU 上按 16 ms 帧检测，无需额外下载模型。
检测器的重采样不改变交给 ASR 的原始 24 kHz PCM。这是声学 VAD，不是语义 VAD。

服务端发出 `input_audio_buffer.speech_started`，携带 `item_id` 和
`audio_start_ms`；讲话结束后发出同一 ID 的 `input_audio_buffer.speech_stopped`
及 `audio_end_ms`。时间相对于已接受音频的时间轴，包含前置保留与尾部静音；
这些是语音边界，不是字词时间戳。上游必须持续发送静音音频才能检测静音结束，
网络停止发包不等于静音。结束后自动发送 `input_audio_buffer.committed`，
并以 `is_final: true` 完成转写，无需客户端提交。
后续讲话可以在前一段推理期间排队，总待处理 PCM 仍限制为 60 秒。
连续讲话即使没有静音，也会在约 28 秒时自动分段，保证 ASR 窗口有界。

仍可用 `input_audio_buffer.commit` 主动结束当前讲话，不完整检测帧也会保留。
没有活动讲话时提交会报错。清空会取消当前及排队轮次并重置检测器；断连会取消所有工作。
每模型的音频时长和输出预算仍有效；VAD 轮次超过时长限制时明确报错并关闭会话、取消待处理任务。
不支持降噪、`semantic_vad` 或对话生成/打断选项。这些是 API 会话参数，App 不增加任务操作界面。

可运行的上游客户端见 [`examples/transcription-client.swift`](../../examples/transcription-client.swift)。
客户端按录音速率发送原始 PCM，同时接收临时结果，将确认结果以 JSON 行写入标准输出。
输入必须是无 WAV 文件头的 24 kHz 单声道 PCM16 小端序；可先在上游转换格式：

```sh
ffmpeg -i speech.wav -ar 24000 -ac 1 -f s16le speech.pcm
swiftc -parse-as-library examples/transcription-client.swift -o /tmp/ironmlx-transcription-client
/tmp/ironmlx-transcription-client --audio speech.pcm --language zh
```


添加 `--diarization true` 可启用实时说话人标注。客户端会等待 `diarized` 的最终项，
将带说话人文字写入标准输出，活动事件写入标准错误；需先准备三个模型。

使用 `--model` 指定 1.7B 模型，`--url` 指定实时端点。LAN 模式的 Bearer 密钥通过
`IRONMLX_API_KEY` 环境变量传入，不写入命令行参数。空缓冲区提交仍会返回参数错误。

模型能力返回 `runtime_kind: "asr"`，声明音频输入与流式支持。卸载、TTL、模型数量和
进程内存策略继续生效；ASR 不使用通用生成调度器、KV 策略、MTP 或 PromptLookup 控件。
