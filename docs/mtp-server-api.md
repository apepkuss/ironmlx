# Qwen MTP configuration and usage

[简体中文](zh-CN/mtp-server-api.md)

For CLI/API integrators configuring Qwen MTP. Start with a compatible main model and matching MTP head; the server flag enables a path, not a guarantee that every request uses it.

## Scope

MTP is exposed in two product entry points:

- `ironmlx generate --mtp-model-dir ...` enables Qwen MTP for greedy CLI
  generation.
- `ironmlx serve --mtp-model-dir ...` enables Qwen MTP as a server-startup
  feature. OpenAI and Anthropic request bodies do not accept per-request MTP
  parameters.

## Support Matrix

| Main model | Required auxiliary model |
| --- | --- |
| Qwen3.5 / 3.6 / 3.8 Dense | Matching Qwen MTP head |
| Qwen3.5 / 3.6 MoE | Matching Qwen MoE MTP head |
| Qwen4 35B A3B oQ4e | MTP head embedded in the same checkpoint |

Compatible combinations support text/VL CLI and OpenAI/Anthropic serving, subject to the request constraints below.
This page describes the Qwen MTP path. The same `--mtp-model-dir` CLI option also accepts a compatible Gemma4 assistant drafter, which uses a separate execution path and sampling rules. Do not apply the Qwen-only constraints below to Gemma4; see [Supported models](supported-models.md).
It also accepts the DSpark drafter shipped inside an Inkling 2 Mini checkpoint that includes `mtp.safetensors` (for example Inkling-2-Mini-oQ4e-mtp; pass the same checkpoint directory). DSpark serves greedy, sampled and constrained requests (JSON Schema and tool calls), skips proposals on its own when they would be slower than ordinary decoding, and is not bound by the Qwen-only constraints below.

For Qwen4 35B A3B oQ4e, enable **MTP acceleration** in the App's model
settings. For the CLI, pass the same checkpoint directory to `--model`
and `--mtp-model-dir`. `--mtp-draft-tokens` defaults to 3 and accepts 1 to
3. On the M5 path with the KV cache in memory, each request uses at most two
drafts per step, and the requests that decode together are verified in one pass.
Otherwise, each request starts at the configured count and adjusts it from its
acceptance rate and verification cost. At most four MTP requests decode
together; with `--max-sequences` above 4 (the App's concurrent request limit),
the server logs a warning at startup and further requests wait in the admission
queue. The [n-gram table option](dflash2-server-api.md#n-gram-table) also
applies here. Persistent
prefix reuse also works with Qwen4 MTP: a saved prefix keeps the MTP head's QSA
history and draft context, so a restored request drafts exactly as if it had
prefilled the whole prompt.

## Current constraints

- MTP is supported only for Qwen dense/MoE main models with a matching Qwen MTP
  head.
- `ironmlx generate --mtp-model-dir` supports Qwen text and Qwen VL greedy
  requests. VL requests use the scheduler-backed MTP path so the draft head sees
  the text-backbone hidden state produced after vision token replacement.
- `ironmlx serve --mtp-model-dir` supports `--max-sequences N` for `N >= 1`.
  A model can bound how many MTP requests decode together (Qwen4: 4).
- Server MTP supports eligible greedy requests, including Qwen VL requests
  after vision prefill produces the text-backbone state. An eligible sampled
  request running alone can use exact MTP sampling when the scheduler enters
  its performance trial or has qualified that request shape. With Qwen4,
  sampled requests can also use it while decoding together. Other sampled
  requests use ordinary decoding.
- Qwen3-family models can combine `--paged-prefix-cache-dir` with `--mtp-model-dir`; repeated
  eligible text or Qwen VL prompts restore both the main paged prefix cache and
  the MTP draft cache state. Passing `--paged-prefix-cache-dir` without a value
  uses `~/.ironmlx/cache/paged_prefix_cache`.
- `--mtp-draft-tokens` is a startup-level setting. If omitted, the model-aware default policy chooses the draft depth.

## `/healthz` MTP fields

`GET /healthz` always returns an `mtp` object:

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

Field meanings:

- `enabled`: `true` when the server was started with an MTP head.
- `draft_tokens`: configured startup draft-token budget, or `null` when MTP is
  disabled.
- `prefill_count`: number of scheduler MTP prefill calls observed by the server.
- `step_count`: number of scheduler MTP decode-step calls observed by the server.
- `fallback_prefill_count`: number of MTP-enabled prefill calls that used the
  ordinary scheduler path because the active batch was not MTP-eligible.
- `drafted_tokens`: latest cumulative number of draft tokens proposed by the
  scheduler MTP path.
- `accepted_draft_tokens`: latest cumulative number of proposed draft tokens
  accepted by the main-model verification path.

When MTP is disabled, the shape remains stable:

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

## Non-goals

The current MTP support does not add dynamic per-request `mtp_model_dir` or
`mtp_draft_tokens`. The request API remains compatible with the existing OpenAI
and Anthropic payloads, while server observability can confirm whether the
startup-level MTP path is active.
