# DFlash2 configuration and usage

[简体中文](zh-CN/dflash2-server-api.md)

For advanced App users and CLI/API integrators configuring DFlash2. Check the model combination first, then use the startup example. Execution details below support tuning and troubleshooting.

## Scope

DFlash2 has three entry points:

- `ironmlx generate --dflash2-model-dir ...` for local text generation.
- `ironmlx serve --dflash2-model-dir ...` for a fixed target/draft HTTP server.
- The App model settings, selecting a compatible draft and restarting into a separate actor.

Recorded validation covers:

| Role | Checkpoint |
| --- | --- |
| Target | `mlx-community/Qwen3.8-27B-4bit` or `mlx-community/Qwen3.8-27B-8bit` |
| Draft | `z-lab/Qwen3.8-27B-DFlash2` |
| Target (MoE) | `mlx-community/Qwen3.6-35B-A3B-4bit`, `-5bit`, `-6bit` or `-8bit` |
| Draft (MoE) | `incoai/Qwen3.6-35B-A3B-DFlash2` (BF16) |
| Target (Flash) | `mlx-community/Qwen3.8-Flash-Next-4bit` |
| Draft (Flash) | `incoai/Qwen3.8-Flash-Next-DFlash2` (BF16) |
| Target (Muse Glimmer) | `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` |
| Draft (Muse Glimmer) | `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` |

Text and image requests are served; video is not. The target loads its vision encoder on the first image request, and the draft cannot be loaded as a normal base model. Qwen3.8 27B Dense targets must use affine 4-bit or 8-bit; Qwen3.6 35B A3B targets have their own limits, described in [Qwen3.6 35B A3B (MoE)](#qwen36-35b-a3b-moe). Flash has its own [qualified recipe](#qwen38-flash-next). Qwen4 has its own [pair and limits](#qwen4-35b-a3b), and so does [Muse Glimmer](#muse-glimmer-15-30b). Other quantized or unquantized targets are not marked compatible by the App.

## Startup example

```bash
ironmlx serve \
  --model /path/to/Qwen3.8-27B-8bit \
  --model-id mlx-community/Qwen3.8-27B-8bit \
  --dflash2-model-dir /path/to/Qwen3.8-27B-DFlash2 \
  --dflash2-draft-bits 4 \
  --max-sequences 8 \
  --dflash2-tensor-batch-max-width 4 \
  --admission-queue-max 2 \
  --port 8080
```

| Option | Accepted values / behavior |
| --- | --- |
| `--dflash2-block-size` | Optional 2–16 override. When omitted, IronMLX uses the checkpoint width capped at the qualified Q8 default (Q16 for Muse Glimmer). For the other targets, widths above 8 are explicit opt-in and require a compatible checkpoint. |
| `--dflash2-draft-bits` | 0, 4 or 8; 0 preserves BF16 draft weights |
| `--dflash2-tree-max-nodes` | 0–15; 0 is the stable linear default, while a positive value opts affine-4 B1 requests into the bounded best-first tree |
| `--dflash2-position-keyed-sampling` | Explicitly opts sampled requests into the versioned device-side position-keyed sampler; changes same-seed output |
| `--max-sequences` | Positive active-request limit |
| `--model-id` | Stable public ID; defaults to the model path if omitted |
| `--dflash2-tensor-batch-max-width` | Positive tensor-group width limit; default 4; 1 disables cross-request tensor batching, not request concurrency. Qwen3.8 27B Dense only: the Qwen3.6 MoE target accepts the option but never forms tensor groups ([Qwen3.6 35B A3B (MoE)](#qwen36-35b-a3b-moe)) |
| `--m5-dflash2-profile` | `auto` (default) or `off`; `auto` turns on the qualified M5 settings of the target's family on Apple GPU generation 17 or newer (`healthz.dflash2.m5_profile`) |
| `--ane` | `auto` (default) or `off`, independent of the M5 GPU profile. On qualified Apple M5 Max machines, Qwen3.8-27B affine4/group64 prefill MLPs share eligible full 2048-token chunks starting below position 65,536 with the Neural Engine (W8A8), in ordinary and DFlash2 inference. `off` keeps all computation on the GPU. `healthz.ane` and each loaded model's `ane` report the independent policy, eligibility, completed jobs and live shared-buffer bytes. |

Actual group width is the minimum of max sequences, tensor width limit and the number of ready requests with compatible execution shapes. The width limit does not increase active slots or replace max sequences.

The recorded `z-lab/Qwen3.8-27B-DFlash2` checkpoint declares block size 8, so automatic resolution selects Q8 and it cannot exercise the Q16 proposal lane. Q16 is fail-closed and explicit: the target's affine-4 B1 verify capability and the draft checkpoint must both support the requested width. No checkpoint is widened implicitly.

## App configuration

The scanner identifies `DFlash2DraftModel` as an auxiliary artifact. A draft appears in the selector only if it satisfies backend constraints and matches the target's hidden size, vocabulary, context length, layer count, RMS epsilon and RoPE theta. FFN widths are not compared because the draft has its own FFN, and the number of target taps is independent of the draft's depth. Flash's intentional RoPE-theta difference is checked against its author pair contract below. Incomplete or incompatible artifacts are rejected.

Dashboard exposes the DFlash2 switch, compatible draft, draft precision and Tensor Batch limit. Block size is shown read-only: it is the selected checkpoint width, capped at 16 for Muse Glimmer and at 8 for other targets, and a value saved by an earlier App version is ignored. Wider explicit blocks remain a CLI option. An empty tensor batch limit uses the backend default of 4. The effective tensor batch width is also bounded by Max Sequences.
Enabling DFlash2 makes the target the default and only chat model and restarts the backend into the fixed target/draft actor; loaded speech, source separation, embedding and decision models load again beside it. Disabling or changing its settings also requires a controlled restart. Validation, startup or recovery failure restores the prior configuration and model parameters, then restarts the previous path.

`GET /v1/models` and `/healthz` list the target first, followed by the [models that run beside it](#models-beside-the-target). Dashboard and menu bar recover target/draft state from health and saved settings without exposing the draft as an ordinary model.
The loaded DFlash2 target can be pinned from the model list. The DFlash2 server never unloads its target automatically, so the pin is kept in the App configuration without a backend call; when DFlash2 is turned off, the target reloads through the engine pool with the pin and stays exempt from TTL auto-unload and automatic release.
Dashboard shows target/draft, block size, precision, TPS, acceptance rate, windows, rollbacks, residual corrections and peak memory. Health and diagnostics also include tensor width limit, observed maximum width, windows, group count and divergence splits.

## Models beside the target

A DFlash2 server also runs speech synthesis, speech recognition, alignment, diarization, source separation, embedding and decision models in the same process. Load, unload, pin and register them with the same `/admin/api/models` routes as the ordinary App backend, and call them with their usual inference routes. For example, with the server on port 8080:

```bash
curl -s http://127.0.0.1:8080/admin/api/models/load -H 'Content-Type: application/json' -d '{"model":"tts","model_dir":"/path/to/Breeze-TTS-2-mlx"}'
```

- Chat and image models are refused with the code `dflash2_unload_required`. So are unloading and pinning the target itself: it ends with the server.
- `--max-loaded-models` counts the target, `--memory-limit-model-gb` and `--memory-limit-total-gb` include its memory, and `--model-ttl-minutes` applies only to the other models.
- While speech is synthesized, text generation gives way when less than 0.1 s of audio is ahead of playback, so the audio keeps up with normal playback speed. Text generation is slower during that time; its output does not change. This applies to every text model that shares a server with a speech model, not only to DFlash2.
- When a machine cannot synthesize speech in real time on its own, text generation stops giving way after 2 s of accumulated gaps in one request.

## Qwen3.6 35B A3B (MoE)

The MoE combination runs through its own target implementation and qualification, independent of Qwen3.8. It does not inherit Qwen3.8 profiles, tree defaults, draft-precision options or batching.

| Item | Limit |
| --- | --- |
| Target recipe | Affine, group size 64, 4/5/6/8 bits, with exactly the 8-bit `mlp.gate` and `shared_expert_gate` overrides the mlx-community checkpoints ship. Other recipes (including OptiQ) are rejected at load time. |
| Draft precision | The BF16 checkpoint is quantized at load to affine 4-bit (group size 64) by default (`--dflash2-draft-bits 4`); `0` keeps it in BF16. `8` is rejected. The App offers 4-bit (default) and BF16. The startup log's `draft_loaded_precision` reports the precision read back from the loaded projections. |
| Verify width | Up to 8 for every bit width. When `--dflash2-block-size` is omitted the checkpoint width is capped at 8; an explicit value above 8 is an error. |
| Execution | Without the M5 profile, B1 only: `--max-sequences` still bounds how many requests are active, but every target forward carries one request, and active requests take turns window by window. With the M5 profile active, ready greedy requests, including constrained requests, are verified together as ragged linear rows, up to the smaller of `--max-sequences` and 4 rows per forward. Each constrained row applies its own speculative masks and advances its own constraint state; this includes native reasoning budgets. Sampled requests still run alone. The Qwen3.8 tensor groups are never formed: `--dflash2-tensor-batch-max-width` is accepted but has no effect, and health reports a tensor width limit of 1. |
| Draft budget | Under the M5 profile, eligible single-request greedy, unconstrained linear windows draft up to the configured block's maximum draft count, then verify the leading positions whose drafter confidence reaches 0.5, with at least one draft position verified. The target still checks acceptance. Sampled or constrained single-request windows retain the adaptive window-cost policy, which calibrates against ordinary one-token windows. Ragged rows draft a fixed 3 tokens (verify width 4), and a request left alone after taking part in ragged windows keeps that budget in preference to confidence verification. Without the profile, the adaptive policy remains the default. There is no CLI option for these budget policies. |
| Prefill | With the M5 affine4 target path active, a single-request prompt that fits one prefill chunk runs in one graph instead of splitting off its final token. This applies without prefix caching or on a cold cache miss; a restored prefix retains scheduler prefill for the remainder. Longer prompts remain chunked. |
| Tree | `--dflash2-tree-max-nodes` 1–15 enables the flat tree for greedy, unconstrained requests. Sampled requests and requests with a constraint (including the reasoning budget attached to thinking-enabled requests) run linear windows instead; `tree_fallback_linear_windows` counts those windows and the server logs the reason once per request. With the M5 profile active a configured tree does not stop ragged batching: concurrent greedy requests run ragged linear windows, and an eligible unconstrained request running alone runs tree windows. |
| Sampling | Exact speculative sampling is supported. `--dflash2-position-keyed-sampling` is rejected for this target. |

Without the M5 profile, every greedy result, linear or tree, is token-identical to ordinary decoding of the same target. With the M5 profile active, greedy output can differ from ordinary decoding: ragged rows run ordinary batched kernels whose values are not bit-identical to the row's B1 decode, so a request's output can depend on which requests it was batched with; affine4 targets run M5 projections and expert kernels, whose reduction order differs between calls below 256 tokens and wider calls; eligible prefill projections above 128 rows use tiled GEMM; and long prompts take D256 NAX attention and the long-chunk GatedDeltaNet scan, which also change summation order. Prefill chunk shape can therefore affect output. A request served alone with the same execution configuration is reproducible. Linear windows are the default because the tree measured slower than linear windows at every bit width on M5 Max.

The M5 profile (`--m5-dflash2-profile`) uses its own MoE table and never inherits the Qwen3.8 settings. When active it turns on, among others, the M5 tensor-unit affine4 projections and expert kernels, tiled prefill GEMM, eligible single-graph prefill, confidence-based single-request verification, batched drafting, ragged linear batching of concurrent requests, D256 NAX attention for long prompts (prefill from 2,048 keys, decode and verify from 8,193), per-shape split-K for the affine4 projections, startup warmup and GPU-resident weights. The startup log's `effective_settings` and the non-null values in `healthz.dflash2.m5_profile.settings` list exactly what is on. The affine4 projections run for affine4 targets only; they are deterministic, but their output differs from ordinary MLX decoding, and the execution fingerprint reports `projections=m5-affine4-v1` (other widths report `product-stable-v2`). MoE targets have no dense MLP, so they never use the Neural Engine (`ane_status` is `not_applicable`, or `disabled` with `--ane off`). `healthz.dflash2.m5_profile.target` reports `qwen36-moe`; a target outside the qualified recipes is rejected at startup.

## Qwen4 35B A3B

Pair `mlx-community/Qwen4-35B-A3B-4bit` (uniform affine 4-bit, group size 64)
with `incoai/Qwen4-35B-A3B-DFlash2` (BF16). The default block size is 8. The BF16
draft is quantized at load to affine 4-bit by default (`--dflash2-draft-bits 4`);
`0` keeps it in BF16 and `8` is rejected. The App offers 4-bit (default) and
BF16. `--dflash2-tree-max-nodes` above 0 and `--dflash2-position-keyed-sampling`
are rejected at startup.
`Qwen4-35B-A3B-oQ4e-mtp` retains its embedded MTP and cannot use this draft.

```bash
ironmlx serve --model /path/to/Qwen4-35B-A3B-4bit \
  --dflash2-model-dir /path/to/Qwen4-35B-A3B-DFlash2 \
  --dflash2-draft-bits 4 --max-sequences 4
```

`--max-sequences` sets how many requests can be active; available memory can
lower the number that run together at long contexts. On the M5 path with the
KV cache in memory, up to four active requests are verified in one pass and
further ones form another pass. Otherwise each active request is verified in
turn. A new request joins between the decode steps of the running ones, and a
long prompt is read in chunks with decode steps in between.

### N-gram table

Qwen4 checkpoints include an n-gram embedding table of about 11.5 GB (4-bit) or
12.8 GB (oQ4e). `--ngram-table` chooses where it is held, for ordinary, MTP and
DFlash2 serving alike:

| Value | Behavior |
| --- | --- |
| `stream` | Reads the rows a request needs from the checkpoint on SSD, which saves the table's memory. On M5 the speed stays about the same |
| `resident` | Keeps the table in memory. On other chips this can process prompts faster. If the table does not fit beside the rest of the model, that load streams it and logs a warning |

When the option is omitted, a model on the M5 path uses `stream`. Elsewhere the
table is `resident` if it takes at most a fifth of the machine's memory, and
`stream` otherwise. In the App, the same choice is in the model's parameters.

## Muse Glimmer 1.5 30B

Pair `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` with
`kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit`. This draft is published already
quantized to affine 4-bit, so `--dflash2-draft-bits` accepts only `4`, and the
App offers only that precision. The publisher's own 4-bit draft,
`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, loads the same way, with its
scales and zero points as stored; on an M5 Max it accepts as many tokens a
window on prose and about 3.5% fewer on coding prompts. The default block size is the checkpoint's 16.
`--dflash2-tree-max-nodes` above 0 and `--dflash2-position-keyed-sampling` are
rejected at startup.

```bash
ironmlx serve --model /path/to/Muse-Glimmer-1.5-30B-MLX-4bit \
  --dflash2-model-dir /path/to/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit \
  --max-sequences 4
```

With the M5 profile active, the drafter proposes a small tree of continuations,
the number verified follows their estimated acceptance, and up to four active
requests are verified in one pass. Greedy output and output with a given `seed`
depend neither on the block size nor on the requests that run alongside. Their
text can differ from ordinary decoding without DFlash2, because the M5 kernels
add up products in another order. Sampling with a `top_k` of 1–64, which includes
the model's own default of 64, runs in these passes too; a request with another
`top_k` is verified on its own. Elsewhere, and with `--m5-dflash2-profile off`,
short linear windows are verified one request at a time.

A request that runs alone, greedy or sampling with a `top_k` of 1–64, also has
verified, beside the drafter's proposals, the tokens that followed an earlier
occurrence of its latest ones.
Text a request repeats from its prompt or its own output, such as code it
copies or edits, is then accepted up to a whole window at a time. Once a request
has taken 16 such tokens one after another, its windows hold them alone, up to
32 tokens a window, and nothing is drafted for them until the output leaves the
repeated text. On an M5 Max, copying code from a 6,000-token prompt decodes
about twice as fast as with the drafter alone. Greedy output and output with a
given `seed` are the same with and without it; without a seed the tokens are
drawn from the same distribution.

With the M5 profile active, prompt processing also multiplies the MLP weights by
activations rounded to 8 bits, with one scale per token and 64 inputs. On an M5
Max this shortens the time to the first token by 14–22% for prompts of 2,800 to
165,000 tokens. Answer accuracy on lookup, code-tracing and retrieval tasks is
unchanged; the wording of an answer can differ from BF16 activations.

Images, tool calls, JSON output and both prefix caches work as without DFlash2.

## Qwen3.8 Flash-Next

The qualified pair is `mlx-community/Qwen3.8-Flash-Next-4bit` (affine 4-bit,
group 32) with `incoai/Qwen3.8-Flash-Next-DFlash2` (BF16). It supports text
and image requests, including concurrent requests. Flash requires draft bits
`0` (the automatic default for this family), block widths 2–8, linear
verification and the stateful sampler. Flat trees, position-keyed sampling,
MTP, Prompt Lookup and TurboQuant KV are not
qualified. The author draft's RoPE theta differs from the target by design;
the pair is checked against its exact capture-layer and geometry contract.
Flash also supports complete durable prefix artifacts, including the drafter's
context tail and final target hidden state (see the storage constraints below).

The complete checkpoint is about 112 GB. Its PLE rows always stay on SSD.
Before loading, IronMLX reserves the configured concurrency/context envelope,
vision tower, draft and temporary memory; routed experts remain resident if
that entire plan fits, otherwise a bounded read-only SSD expert cache is used.
`IRONMLX_FLASH_EXPERT_RESIDENCY=auto|full|ssd` selects the policy, and
`IRONMLX_FLASH_EXPERT_CACHE_MIB` sets the SSD-mode cache ceiling (16384 MiB
by default). Smaller machines may need lower Max Sequences or context capacity;
SSD paging does not make request state free. Existing standalone imports are
recognized without reimporting. The App keeps Flash's default context at 32K
and uses BF16 KV even when global settings select another KV format.

The M5 profile reports target `qwen38-flash-next` and has an independent
settings table. It retains native group-32 weight layouts, batches draft
requests and verifies each request's QSA/PLE/GDN state transactionally. Older
GPUs and `--m5-dflash2-profile off` use the generic path. Flash-Next's ordinary
and DFlash2 computation stays on the GPU. DFlash is adaptive: it measures ordinary and narrow
windows before wider probes, and can choose ordinary decode when speculation
costs more. Acceptance and hardware determine any throughput benefit.

```bash
ironmlx serve --model /path/to/Qwen3.8-Flash-Next-4bit \
  --dflash2-model-dir /path/to/Qwen3.8-Flash-Next-DFlash2 \
  --dflash2-draft-bits 0 --max-sequences 1 --max-cache-cap 32768
```

See the [qualification record](development/qwen38-flash-next-qualification.md)
for fixed source identities, numerical gates and measured limits. Video input
is not exposed by the current HTTP image contract.

## Execution and concurrency

The separate actor does not use ordinary Scheduler, MTP or Prompt Lookup execution. Each request owns target/draft caches, a sampler and PRNG state.
With one max sequence, one request advances; larger limits permit that many active requests. For Qwen3.8 27B Dense targets, ready requests with identical execution keys form bounded MLX tensor groups (the Qwen3.6 MoE and Flash targets batch as ragged rows instead; see [Qwen3.6 35B A3B (MoE)](#qwen36-35b-a3b-moe). [Qwen4](#qwen4-35b-a3b) and [Muse Glimmer](#muse-glimmer-15-30b) share verification passes on M5). Excess requests form subsequent groups and advance in rotation. Different constraints, sampling shapes or cache states remain separate; differing accepted lengths split caches back into requests, which can regroup later. Benefits depend on hardware, workload and acceptance rate.

The optional tree builds a best-first candidate lattice capped at 15 nodes, batches at most eight root-to-leaf paths into one target verify forward, and commits only the accepted row's transactional cache state. For Qwen3.8 27B Dense it is limited to affine-4, unconstrained B1 execution, and enabling it sets the effective cross-request tensor width to one because its batch lanes are reserved for tree paths. The Qwen3.6 MoE flat tree verifies its nodes in one forward at every qualified bit width. `tree_windows` and `tree_drafted_nodes` expose actual use rather than merely configured eligibility.

When slots fill, requests wait in the admission queue. A full queue returns HTTP 503, `scheduler_queue_full`, and `Retry-After: 5`. Streaming disconnect releases caches and slots at the next safe boundary after the current forward.

## Foreground and background priority

Chat Completions and Responses requests may set `service_tier: "flex"` for
low-priority title generation, summaries, warmups, and similar work. Omitted
tiers plus `auto` and `default` are foreground. A foreground arrival causes an
active flex request to pause after its current decode/verify round. The actor
keeps the target/draft cache, sampler, PRNG, accepted-token history, and tensor
state in memory; it does not replay the prompt or restart the request. Paused
work resumes FIFO when no foreground request is active or queued.

DFlash2 serving routes every request through its priority-aware actor, so this
contract applies to every DFlash2 Chat Completions and Responses request. This
is an IronMLX-local scheduling interpretation of the OpenAI-compatible field,
not an implementation of hosted billing, SLA, project-tier, or capacity-pool
semantics. IronMLX accepts `auto`, `default`, and `flex`; other tier values are
rejected.

Priority changes latency scheduling, not memory admission. A paused request
continues to own its charged cache memory, so the memory governor may still
reject new work when the real resident set cannot fit it. `background: true`
in the Responses API remains unsupported because that field requests a stored
asynchronous job, not scheduling priority.

`healthz.scheduler.background_paused` is the live paused count;
`background_preemptions` and `background_resumes` are cumulative counters.

## Sampling

Both greedy and sampled requests use DFlash2 verification. GreedyVerify preserves byte-for-byte equality with ordinary Q=1 decoding. SampledVerify uses exact speculative sampling: probabilistic acceptance, rejection residuals, bonus tokens and per-request reproducible PRNG state.

Stateful exact sampling remains the default. `--dflash2-position-keyed-sampling` switches positive-temperature requests to `PositionKeyedV1`, where every draw is a device-side function of seed, absolute output position and token ID after the configured penalties and top-k/top-p/min-p filters. This makes a serial linear window and a drafted/tree window choose the same token at the same position, independent of batch shape. The mode intentionally does not preserve the default sampler's same-seed token sequence.

All three APIs accept `temperature`, `top_p`, `top_k`, `min_p`, `seed` and the three penalty controls listed in the [text and vision API](text-vision-api.md). Omitted fields use checkpoint defaults; the recorded Qwen3.8 setup defaults to `top_k=20`.
A fixed seed promises reproducibility only within the same IronMLX/MLX versions, checkpoint, settings and execution shape, not across versions.

## HTTP protocols

| Endpoint | Synchronous / SSE | Termination |
| --- | --- | --- |
| `/v1/chat/completions` | Both | Chat chunks and `[DONE]` |
| `/v1/responses` | Both | Responses typed lifecycle |
| `/v1/messages` | Both | Anthropic Messages lifecycle |

See the [Text and vision API](text-vision-api.md) for strict fields, errors and disconnect behavior.

## Incompatible combinations

The path rejects MTP, Prompt Lookup, TurboQuant (`turbo3`, `turbo4`, `k3v4`), ordinary paged KV prefix caching, Scheduler profiles and Scheduler autotune reports. Qwen4 supports `--kv-quant int8` (default) and `--kv-quant bf16`. Only Flash-Next accepts `--active-kv-offload` with DFlash2. It does not silently switch to another speculative path.

Its own prefix cache uses dense K/V. Set `--prefix-lru-cache-max-bytes` for an
in-memory budget; optionally add `--paged-prefix-cache-dir` to persist compatible
entries in a separate DFlash2 store across restarts. The directory requires an
explicit memory budget and does not enable paged attention. Use
`--ssd-prefix-cache-max-gb` for a fixed limit in GiB. Add `--ssd-prefix-cache-auto`
to use that value as a starting point. In Auto, the server estimates the size
of one prefix at the configured context length and revises the limit as it
observes larger saves. It targets 20% headroom, subject to the volume's free
space, a 10 GiB reserve, and a 100 GiB cap. The limit allocates no space in
advance. Inspect `prefix_persistence.disk_quota` in `/healthz` for the effective
limit and the reason a write was skipped.

The memory cache can shrink
under pressure and to admit requests. Flash-Next entries hold each layer's complete state, so they share no K/V with each other. See the [0.5.0 changes](release-notes/0.5.0.md).

## Health metrics

Chat enables image attachments when `GET /healthz` reports
`dflash2.supports_vision` as true. Both the image processor and target must
support images. The encoder can still load on demand. Older servers that omit
the field leave attachments disabled. Chat accepts up to four images per
message. The HTTP limit is 32 images per request, including earlier messages.

Each stored prefix accounts for the pixels, grid and order of the images it
covers. Appending an image can reuse an earlier turn. Changing an image
prevents reuse of the part containing that image.

`GET /healthz` exposes a `dflash2` object with configuration and accumulated metrics. Prefix entry/byte/eviction counts describe the hot-memory artifact cache; logical prefix hits/misses/saves and reused-token counters can also include Flash disk records. They are not physical SSD operation counts. These numbers illustrate field shapes, not performance guarantees:

```json
{
  "dflash2": {
    "enabled": true,
    "supports_vision": true,
    "block_size": 4,
    "draft_quantization_bits": 4,
    "tree_max_nodes": 15,
    "position_keyed_sampling": true,
    "requests": 3,
    "windows": 96,
    "drafted_tokens": 384,
    "accepted_draft_tokens": 256,
    "rollback_count": 31,
    "tree_windows": 40,
    "tree_drafted_nodes": 512,
    "sampled_requests": 1,
    "exact_sampling_windows": 32,
    "exact_acceptance_draws": 128,
    "exact_residual_corrections": 9,
    "exact_bonus_samples": 18,
    "latest_generation_tps": 54.9,
    "latest_acceptance_rate": 0.68,
    "peak_memory_bytes": 21474836480
  }
}
```

`scheduler.b_max`, `b_active`, `b_queued`, and `background_paused` represent actor capacity, active requests, queued requests, and in-memory paused flex requests. Interpret performance metrics with the hardware, prompt, acceptance rate and sampling settings.
