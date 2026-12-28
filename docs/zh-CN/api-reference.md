# API 参考

[English](../api-reference.md) · [开发者指南](developer-guide.md#api-接入)

从这里按能力选择 API 专题，或通过端点索引查找具体接口。各专题提供请求字段、响应、错误与限制；首次接入示例见[开发者指南](developer-guide.md#api-快速开始)。

## API 专题

| 专题 | 内容 |
| --- | --- |
| [服务与管理 API](service-api.md) | 公共访问约定、健康检查、模型发现与管理接口 |
| [文本与视觉 API](text-vision-api.md) | Responses、Chat Completions、Messages；文本与图片理解、思考、工具、结构化输出 |
| [Embedding API](text-embeddings.md) | 文本、图片、音频与组合输入；输出维度与编码 |
| [本机文件引用](audio-file-jobs.md) | 同机音频文件交换、跨设备回退与临时文件清理 |
| [语音合成 API](audio-speech-api.md) | IndexTTS / Breeze 语音输出、音色设计、声音配置与参考文字稿 |
| [语音识别与对齐 API](audio-transcriptions-api.md) | 独立转写、强制对齐、时间戳与 SRT/WebVTT 字幕 |
| [音源分离 API](audio-separations-api.md) | 分离对白、音乐和音效，可选择输出轨道 |
| [图片生成 API](image-generation-api.md) | 文生图与单图条件编辑 |
| [System One API](laya-systemone-api.md) | Laya 的选择、评分与真假概率请求 |
| [OpenAI Decisions API](openai-decisions-api.md) | 通过官方 OpenAI SDK 获取 Laya 的 predicate、choice 与 score 答案 |

## 端点索引

可用范围取决于服务模式及已配置的兼容模型。表格汇总公开文档中的端点；App 模型管理接口与 EnginePool 模型控制接口使用不同路径。

| 方法 | 端点 | 用途 | 可用范围 | 详细文档 |
| --- | --- | --- | --- | --- |
| `GET` | `/health` | HTTP 服务响应 | App / EnginePool / 文本 CLI / DFlash2 | [服务与管理 API](service-api.md#get-health) |
| `GET` | `/healthz` | 运行状态 | App / EnginePool / CLI | [服务与管理 API](service-api.md#get-healthz) |
| `GET` | `/v1/models` | 模型发现 | App / EnginePool / DFlash2 / System One CLI | [服务与管理 API](service-api.md#get-v1models) |
| `POST` | `/v1/responses` | Responses 推理 | App / EnginePool / CLI; 兼容模型 | [文本与视觉 API](text-vision-api.md#openai-responses-api) |
| `POST` | `/v1/chat/completions` | Chat Completions 推理 | App / EnginePool / CLI; 兼容模型 | [文本与视觉 API](text-vision-api.md#openai-chat-completions) |
| `POST` | `/v1/messages` | Messages 推理 | App / EnginePool / CLI; 兼容模型 | [文本与视觉 API](text-vision-api.md#anthropic-messages) |
| `POST` | `/v1/embeddings` | 文本、图片、音频与组合向量 | App / EnginePool; EmbeddingGemma 2 | [Embedding API](text-embeddings.md#调用) |
| `GET` / `POST` / `DELETE` | `/v1/audio/file-jobs` | 探测、创建及释放本机任务 | App / EnginePool，仅回环地址 | [本机文件引用](audio-file-jobs.md) |
| `POST` | `/v1/audio/speech` | 语音合成 | App / EnginePool; 音频模型 | [语音合成 API](audio-speech-api.md#请求) |
| `GET` | `/v1/text-to-speech/{voice_id}/stream-input` | 边写边读；ElevenLabs WebSocket 协议 | App / EnginePool；音频模型 | [语音合成 API](audio-speech-api.md#边写边读) |
| `POST` | `/v1/audio/transcriptions` | 语音识别；对齐时间戳或 SRT/WebVTT 字幕 | App / EnginePool；ASR 模型 | [语音识别 API](audio-transcriptions-api.md) |
| `POST` | `/v1/audio/alignments` | 已有文字与音频对齐；JSON 或 SRT/WebVTT（IronMLX 扩展） | App / EnginePool；ForcedAligner 模型 | [独立强制对齐](audio-transcriptions-api.md#独立强制对齐ironmlx-扩展) |
| `POST` | `/v1/audio/diarizations` | 说话人时间段；JSON、RTTM 或文件 SSE（IronMLX 扩展） | App / EnginePool; Nemotron 3 Diarization | [API](audio-transcriptions-api.md) |
| `POST` | `/v1/audio/separations` | 音源分离，单轨或多轨输出（IronMLX 扩展） | App / EnginePool · Bandit v2 Multi | [API](audio-separations-api.md) |
| `GET` | `/v1/realtime` | 实时转写，可选说话人标注及对齐时间戳 | App / EnginePool; ASR WebSocket 会话 | [Realtime](audio-transcriptions-api.md) |
| `POST` | `/v1/realtime/calls` | 建立 WebRTC 音频及 DataChannel 连接，可选说话人标注 | App / EnginePool；ASR 会话 | [实时 API](audio-transcriptions-api.md) |
| `POST` | `/v1/realtime/calls/{call_id}/hangup` | 关闭并取消 WebRTC 连接 | App / EnginePool | [实时 API](audio-transcriptions-api.md) |
| `GET` | `/v1/audio/voices` | 查询可用声音 | App / EnginePool; 配置声音服务 | [语音合成 API](audio-speech-api.md) |
| `GET` | `/admin/api/audio/voices` | 查询全部声音（含禁用项） | App / EnginePool; 配置声音服务 | [语音合成 API](audio-speech-api.md) |
| `POST` | `/v1/audio/voices` | 创建声音 | App / EnginePool; 配置声音服务 | [语音合成 API](audio-speech-api.md) |
| `PATCH` | `/v1/audio/voices/{id}` | 更新声音 | App / EnginePool; 配置声音服务 | [语音合成 API](audio-speech-api.md) |
| `DELETE` | `/v1/audio/voices/{id}` | 删除声音 | App / EnginePool; 配置声音服务 | [语音合成 API](audio-speech-api.md) |
| `GET` | `/v1/audio/voices/{id}/preview` | 参考音频试听 | App / EnginePool; 配置声音服务 | [语音合成 API](audio-speech-api.md) |
| `POST` | `/v1/images/generations` | 文生图 | App / EnginePool; 图片模型 | [图片生成 API](image-generation-api.md) |
| `POST` | `/v1/images/edits` | 单图条件编辑 | App / EnginePool; 图片模型 | [图片生成 API](image-generation-api.md) |
| `POST` | `/v1/systemone` | 结构化决策 | App / EnginePool / System One CLI; 决策模型 | [System One API](laya-systemone-api.md#api-端点) |
| `POST` | `/v1/decisions` | OpenAI Decisions 推理 | App / EnginePool / System One CLI; 决策模型 | [OpenAI Decisions API](openai-decisions-api.md#请求) |
| `POST` | `/v1/models/{model_id}/load` | 加载模型 | EnginePool | [EnginePool 控制接口](engine-pool.md) |
| `POST` | `/v1/models/{model_id}/unload` | 卸载模型 | EnginePool | [EnginePool 控制接口](engine-pool.md) |
| `GET` | `/admin/api/models/loaded` | 已加载模型与指标 | App | [服务与管理 API](service-api.md#管理接口) |
| `GET` | `/admin/api/log-level` | 查询日志级别 | 仅本机回环 | [服务与管理 API](service-api.md#日志级别管理仅本机) |
| `POST` | `/admin/api/log-level` | 修改日志级别 | 仅本机回环 | [服务与管理 API](service-api.md#日志级别管理仅本机) |
| `POST` | `/admin/api/models/register` | 注册本地模型资源 | App 模型管理 daemon | [音频资源注册示例](audio-speech-api.md#注册本地资源) |
| `POST` | `/admin/api/models/load` | 加载本地模型；可选 `load_id` 与 `async` | App 模型管理 daemon | [模型加载任务](service-api.md#模型加载任务app) |
| `GET` | `/admin/api/models/loads` | 加载进度 | App / DFlash2 | [模型加载任务](service-api.md#模型加载任务app) |
| `POST` | `/admin/api/models/loads/{load_id}/cancel` | 取消加载 | App 模型管理 daemon | [模型加载任务](service-api.md#模型加载任务app) |

局域网认证见[服务与管理 API](service-api.md#服务地址认证与约定)。独立 System One 的认证及模型发现形状见其[独立 CLI 说明](laya-systemone-api.md#可选的独立-cli)。

## Agent 接入

按应用选择 [OpenCode](opencode.md)、[Hermes Agent](hermes-agent.md)、[oh-my-pi](oh-my-pi.md) 或 [DeepSeek Harness（DSH）](dsh.md) 配置指南。
