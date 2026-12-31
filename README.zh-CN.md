<p align="center">
  <img src="ironmlx-app/Packaging/AppIcon-1024.png" width="120" alt="IronMLX App icon">
</p>

<h1 align="center">IronMLX</h1>

<p align="center">
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Built_with-Rust-B7410E?logo=rust" alt="Built with Rust"></a>
  <img src="https://img.shields.io/badge/Platform-Apple_Silicon-000000?logo=apple" alt="Apple Silicon">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue" alt="Apache License 2.0"></a>
</p>

<p align="center">
  <strong>私享 AI，尽在 Apple Silicon。</strong> 用本地 AI 模型服务你的 Agents。
</p>

<p align="center">
  <a href="#安装与首次运行">安装</a> ·
  <a href="#性能">性能</a> ·
  <a href="https://apepkuss.github.io/ironmlx/zh/docs/supported-models.html">支持的模型</a> ·
  <a href="https://apepkuss.github.io/ironmlx/zh/docs/api-reference.html">API 参考</a> ·
  <a href="https://apepkuss.github.io/ironmlx/zh/docs/">文档</a> ·
  <a href="https://apepkuss.github.io/ironmlx/zh/">官网</a>
</p>

<p align="center">
  <a href="README.md" lang="en">🇺🇸 English</a> |
  <span lang="zh-Hans">🇨🇳 中文</span>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-overview-dark.png">
    <img src="docs/images/dashboard-overview.png" width="820" alt="IronMLX Dashboard 状态页，Qwen3.8-27B-4bit 以 DFlash2 运行">
  </picture>
</p>

IronMLX 是一款内置本地推理服务的 macOS App，服务用 Rust 编写，基于 [MLX](https://github.com/ml-explore/mlx)。它在你的 Mac 上运行开源模型，并提供兼容 OpenAI 与 Anthropic 的接口，提示词和输出都留在本机。

## 核心能力

- **图形界面** — 通过 Dashboard 可视化管理模型、查看服务状态与调整配置。

- **Agent 集成** — 为 [OpenCode](docs/zh-CN/opencode.md)、[Hermes Agent](docs/zh-CN/hermes-agent.md)、[oh-my-pi](docs/zh-CN/oh-my-pi.md)、[社区 DSH Desktop](docs/zh-CN/dsh.md#dsh-desktop-app-配置) 和[官方 DeepSeek Harness CLI / Desktop](docs/zh-CN/dsh.md#官方-deepseek-harness-一键配置) 提供一键配置。

- **多类模型** — 支持[文本与视觉](docs/zh-CN/text-vision-api.md)、[文本、图片与音频向量](docs/zh-CN/text-embeddings.md)、[语音合成](docs/zh-CN/audio-speech-api.md)、[语音识别](docs/zh-CN/audio-transcriptions-api.md)、[音源分离](docs/zh-CN/audio-separations-api.md)、[图片生成](docs/zh-CN/image-generation-api.md)和决策推理（[System One](docs/zh-CN/laya-systemone-api.md) 或 [OpenAI Decisions API](docs/zh-CN/openai-decisions-api.md)）。

- **模型管理** — 从 Hugging Face、ModelScope 下载模型，支持[本地导入](docs/zh-CN/user-guide.md#导入已有模型)与多模型管理。

- **API 兼容** — 兼容 [OpenAI 与 Anthropic API](docs/zh-CN/api-reference.md)，支持流式响应、工具调用协议和结构化输出。

- **推理优化** — 连续批处理与 KV 缓存；兼容模型支持 [MTP、DFlash2 或 Assistant](docs/zh-CN/supported-models.md) 加速。

- **隐私与诊断** — 默认仅本机访问，支持可选的[局域网认证](docs/zh-CN/security-boundary.md)和[本地脱敏诊断导出](docs/zh-CN/diagnostic-bundle.md)。

## 性能

以预填充和解码速度为目标。与其他本地推理应用在同一台 Mac 上实测，测试配置和结果完整公布，包括 IronMLX 不是最快的项目。

| 模型 | 短提示词 | 30K 提示词 |
| --- | --- | --- |
| Qwen3.8 27B（Dense） | [单请求](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen38-dense-b1-short.html) · [4 路并发](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen38-dense-b4-short.html) | [单请求](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen38-dense-b1-30k.html) · [4 路并发](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen38-dense-b4-30k.html) |
| Qwen3.6 35B A3B（MoE） | [单请求](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen36-moe-b1-short.html) · [4 路并发](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen36-moe-b4-short.html) | [单请求](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen36-moe-b1-30k.html) · [4 路并发](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/qwen36-moe-b4-30k.html) |

长上下文：[128K 与 256K 提示词](https://apepkuss.github.io/ironmlx/zh/docs/benchmarks/ironmlx-long-context.html)。

## 安装与首次运行

需要 Apple Silicon 和 macOS 26.4 或更高版本，不支持 Intel Mac。

1. **下载** — 从 [GitHub Releases](https://github.com/apepkuss/ironmlx/releases) 获取 Apple Silicon 版 DMG 或 ZIP。
2. **安装并启动** — 使用 DMG 时，将 `IronMLX.app` 拖入 `Applications`，等待复制完成，推出磁盘映像，再从 Finder 的“应用程序”中启动；使用 ZIP 时，解压后打开 App。
3. **加载模型** — 在 Dashboard 中下载或导入[兼容模型](docs/zh-CN/supported-models.md)，然后加载。
4. **接入 Agent 或 API（可选）** — 按照 [Agent 配置](docs/zh-CN/user-guide.md#agent-配置)或 [API 快速开始](docs/zh-CN/developer-guide.md#api-快速开始)进行配置。App 默认服务地址为 `http://127.0.0.1:9068`。

> [!TIP]
> 完整配置说明见[用户指南](docs/zh-CN/user-guide.md#安装与启动)。

### 发送第一个请求

把 `your-model-id` 换成第一条命令返回的 ID。

```bash
curl http://127.0.0.1:9068/v1/models

curl http://127.0.0.1:9068/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "your-model-id", "messages": [{"role": "user", "content": "你好"}]}'
```

## 开发

[从源码构建](docs/zh-CN/building-from-source.md) · [参与贡献](docs/zh-CN/contributing.md) · [支持](docs/zh-CN/support.md) · [安全](docs/zh-CN/security.md)

## 许可证

- **源码** — IronMLX 原创源代码采用 [Apache License 2.0](LICENSE)，版权与归属说明见 [NOTICE](NOTICE)。

- **第三方组件** — 第三方依赖和随 App 打包的资产遵循各自许可证，详见[第三方声明](THIRD_PARTY_NOTICES.md)和[许可证文本](THIRD_PARTY_LICENSES/)。

- **模型权重** — IronMLX 不授权或再分发模型权重；请遵守上游模型仓库的许可证及使用条款。
