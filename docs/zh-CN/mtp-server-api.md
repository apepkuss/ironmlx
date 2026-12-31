# Qwen MTP 配置与使用

[English](../mtp-server-api.md)

面向配置 Qwen MTP 的 CLI/API 集成者。需要兼容主模型和匹配的 MTP head；启动开关不代表每个请求都会使用 MTP。

## 入口

- `ironmlx generate --mtp-model-dir ...`：CLI 贪心生成。
- `ironmlx serve --mtp-model-dir ...`：启动时启用 MTP；OpenAI/Anthropic 请求不接受逐请求 MTP 参数。

## 模型范围

| 主模型 | 辅助模型要求 |
| --- | --- |
| Qwen3.5 / 3.6 / 3.8 Dense | 匹配的 Qwen MTP head |
| Qwen3.5 / 3.6 MoE | 匹配的 Qwen MoE MTP head |
| Qwen4 35B A3B oQ4e | 同一检查点内嵌的 MTP head |

兼容组合支持文本/VL CLI 和 OpenAI/Anthropic 服务，仍须满足下列请求条件。
本页描述 Qwen MTP 路径。同一个 `--mtp-model-dir` CLI 参数也接受兼容的 Gemma4 assistant drafter，但使用不同执行路径和采样规则；下文 Qwen 限制不应套用于 Gemma4，见[支持模型](supported-models.md)。
它也接受 Inkling 2 Mini 检查点自带的 DSpark drafter，前提是检查点包含 `mtp.safetensors`（例如 Inkling-2-Mini-oQ4e-mtp，传入同一个检查点目录）。DSpark 支持贪心、采样和带约束的请求（JSON Schema 与工具调用），提议不划算时会自动改用普通解码，不受下文 Qwen 限制约束。

在 App 模型设置中打开 **MTP 加速**即可使用 Qwen4 35B A3B oQ4e 内嵌的 MTP 权重。
使用 CLI 时，`--model` 和 `--mtp-model-dir` 指向同一个检查点目录。`--mtp-draft-tokens`
默认 3，可设为 1–3。走 M5 路径且 KV 缓存在内存中时，每个请求每步最多起草 2 个，一起解码的请求合并为一次验证。
其他情况下，每个请求从配置值起步，按接受率和验证开销调整。最多 4 个 MTP 请求一起解码；
`--max-sequences`（App 的「并发请求数」）超过 4 时，启动日志会给出警告，多出的请求在准入队列里等待。
[N-gram 表选项](dflash2-server-api.md#n-gram-表)在这里同样适用。Qwen4 启用 MTP 时同样支持持久化前缀复用：保存的前缀连同
MTP head 的 QSA 历史和草稿上下文一起保存，命中后的起草与完整预填充完全相同。

## 请求与缓存限制

- CLI 文本和视觉贪心请求均可使用 MTP；视觉请求在视觉 token 替换后，使用文本主干隐藏状态驱动 draft。
- 服务支持 `--max-sequences N`，N 至少为 1；模型可以限制一起解码的 MTP 请求数（Qwen4 为 4）。符合条件的贪心请求可以使用 MTP，视觉请求需先完成视觉预填充。符合条件的采样请求在独占执行时，可在调度器试测或已确认该请求形状有收益的情况下使用精确 MTP 采样。Qwen4 的采样请求在一起解码时也可以使用。其他采样请求走普通解码。
- Qwen3 系列模型可将 `--paged-prefix-cache-dir` 与 MTP 组合，重复的兼容文本/视觉请求同时恢复主模型和 draft 缓存。不带值时目录为 `~/.ironmlx/cache/paged_prefix_cache`。
- `--mtp-draft-tokens` 是启动配置，省略时按模型选择默认 draft 深度。

## `/healthz` 字段

启用 MTP 时包含：

```json
{
  "mtp": {
    "enabled": true,
    "draft_tokens": 2,
    "prefill_count": 7,
    "step_count": 42,
    "fallback_prefill_count": 1,
    "drafted_tokens": 84,
    "accepted_draft_tokens": 63
  }
}
```

`enabled` 表示启动时启用了 MTP head；`draft_tokens` 是配置的 draft 预算，禁用时为 null。
`prefill_count` 和 `step_count` 分别表示 MTP prefill 与 decode-step 调用数；`fallback_prefill_count` 表示活动 batch 不满足 MTP 条件、改用普通调度路径的 prefill 次数。
`drafted_tokens` 和 `accepted_draft_tokens` 用于观察主模型验证路径接受了多少 draft token。
禁用时字段形状不变：

```json
{
  "mtp": {
    "enabled": false,
    "draft_tokens": null,
    "prefill_count": 0,
    "step_count": 0,
    "fallback_prefill_count": 0,
    "drafted_tokens": 0,
    "accepted_draft_tokens": 0
  }
}
```

## 请求边界

不支持逐请求设置 `mtp_model_dir` 或 `mtp_draft_tokens`。使用启动参数选择执行路径，通过运行指标确认实际使用情况。
