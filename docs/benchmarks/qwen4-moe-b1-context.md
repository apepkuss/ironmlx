# Qwen4 35B A3B B1 performance comparison from short prompts to 1M tokens

[简体中文](../zh-CN/benchmarks/qwen4-moe-b1-context.md)

> [!NOTE]
> This page compares single requests at six input lengths, from a short question to a prompt of about 1M tokens. For IronMLX alone on other models at 128K and 256K, see [IronMLX long-context performance](ironmlx-long-context.md).

The B1 single-request comparison benchmarks IronMLX against a leading inference application on Apple Silicon. It has two purposes: to help developers identify IronMLX's strengths and weaknesses and set the direction for further optimization, and to show users how IronMLX actually performs so they can judge whether it fits their use case.

This page covers the Qwen4-35B-A3B mixture-of-experts model with one request at a time and an output limit of 256 tokens, at six input lengths: a short question (51–94 tokens, 62 at the median), about 4K, 30K, 128K and 256K tokens, and about 1M tokens (1,047,575). Both applications use the model's MTP head for speculative decoding, and every length is measured with greedy decoding and with sampling. The applications in this comparison are oMLX 0.8.6rc2 and IronMLX 0.7.0. See [Applications and configuration](#applications-and-configuration) for details on each. For the test environment setup, test method, and other details, see [Method](#method).

## Summary

<!-- benchmark:scaling qwen4-moe-b1-context -->

- **Faster decoding at every length, and the gap grows with the context.** With greedy decoding IronMLX decodes 10% faster than oMLX from short questions to 30K, 19% faster at 128K, 29% at 256K, and twice as fast at 1M (114.9 against 57.1 tok/s). With sampling it is faster at every length except 30K, where the two are level (167.9 against 169.6 tok/s; see [Decode speed by task](#decode-speed-by-task)).
- **Slower to the first token from 4K up.** IronMLX takes 23–30% longer than oMLX to the first token at every length from 4K to 1M: 0.869 against 0.675 s at 4K, 35.29 against 27.11 s at 128K, and 397.9 against 324.5 s at 1M. With long prompts this is mostly the time to read the input (prefill).
- **Completion time follows the first token.** For short questions IronMLX finishes 7–8% sooner; at 4K the two are within 4%; from 30K up IronMLX takes 18–27% longer, because the 256 output tokens take only a few seconds and the prefill dominates.
- **Short questions are level once both applications are warm.** IronMLX's lead in time to first token on short questions (0.089 against 0.108 s) comes from oMLX's first requests of a session being slower; without the first task of each length the two are within 2% (see [Without the first request](#without-the-first-request)).
- **Slightly less memory from 30K up.** Peak memory is 0.4–2.2 GiB lower with IronMLX from 30K to 1M (65.9 against 67.4 GiB at 1M) and 0.7 GiB higher at 4K; for short questions the two are the same (34.3 GiB).
- **Reproducible output.** IronMLX's output was byte-identical in all three rounds for every task, with greedy decoding and with sampling at a fixed seed. oMLX's greedy output was identical at every length up to 256K but differed between rounds on all three 1M tasks; with sampling it differed on most tasks.

### Results by metric

The tables below give the median over three rounds, with the minimum and maximum in parentheses; each round's value is the median of that round's tasks (six per length, three at 1M). The better value of each pair is in bold.

Time to first token (s, lower is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | **0.089 (0.088–⁠0.093)** | 0.108 (0.104–⁠0.109) | **0.092 (0.088–⁠0.094)** | 0.105 (0.095–⁠0.111) |
| 4K | 0.869 (0.868–⁠0.870) | **0.675 (0.674–⁠0.680)** | 0.869 (0.868–⁠0.870) | **0.677 (0.675–⁠0.677)** |
| 30K | 7.32 (7.32–⁠7.38) | **5.85 (5.83–⁠5.97)** | 7.32 (7.32–⁠7.34) | **5.86 (5.74–⁠5.86)** |
| 128K | 35.29 (33.97–⁠35.70) | **27.11 (25.54–⁠27.88)** | 35.28 (34.49–⁠35.30) | **27.30 (27.09–⁠27.41)** |
| 256K | 72.52 (71.79–⁠72.71) | **58.05 (57.18–⁠58.17)** | 71.78 (71.30–⁠72.86) | **58.02 (57.29–⁠58.88)** |
| 1M | 397.87 (397.33–⁠400.51) | **324.55 (324.44–⁠324.60)** | 399.02 (396.95–⁠400.71) | **323.78 (323.04–⁠325.22)** |

Decode speed (tok/s, higher is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | **206.5 (204.2–⁠206.7)** | 187.3 (186.5–⁠188.1) | **194.8 (190.2–⁠195.2)** | 176.7 (169.3–⁠184.7) |
| 4K | **179.9 (179.5–⁠180.1)** | 163.7 (158.0–⁠164.5) | **177.1 (171.9–⁠177.5)** | 160.7 (159.3–⁠181.4) |
| 30K | **176.9 (176.7–⁠177.1)** | 160.9 (159.7–⁠162.1) | 167.9 (163.7–⁠168.1) | **169.6 (167.5–⁠172.1)** |
| 128K | **151.1 (149.4–⁠151.4)** | 127.2 (127.0–⁠127.6) | **140.0 (139.9–⁠140.5)** | 122.5 (121.4–⁠122.9) |
| 256K | **141.6 (141.4–⁠142.2)** | 109.5 (105.0–⁠110.3) | **134.6 (130.1–⁠135.1)** | 110.8 (106.4–⁠114.7) |
| 1M | **114.9 (114.8–⁠115.0)** | 57.1 (55.1–⁠59.1) | **110.6 (100.0–⁠110.9)** | 56.2 (55.7–⁠61.9) |

Completion time (s, lower is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | **1.38 (1.36–⁠1.39)** | 1.48 (1.45–⁠1.55) | **1.42 (1.42–⁠1.44)** | 1.55 (1.55–⁠1.60) |
| 4K | 2.33 (2.32–⁠2.33) | **2.24 (2.23–⁠2.29)** | 2.31 (2.31–⁠2.44) | **2.26 (2.08–⁠2.28)** |
| 30K | 8.81 (8.81–⁠8.82) | **7.47 (7.42–⁠7.60)** | 8.91 (8.89–⁠8.92) | **7.39 (7.28–⁠7.41)** |
| 128K | 37.14 (35.86–⁠37.46) | **29.25 (27.74–⁠29.90)** | 37.10 (36.41–⁠37.13) | **29.52 (29.30–⁠29.61)** |
| 256K | 74.45 (73.71–⁠74.63) | **60.38 (59.46–⁠60.44)** | 73.78 (73.41–⁠74.99) | **60.18 (59.66–⁠61.04)** |
| 1M | 400.09 (399.55–⁠402.73) | **329.02 (328.80–⁠329.07)** | 401.29 (399.22–⁠402.97) | **327.92 (327.91–⁠329.75)** |

Peak memory while serving (GiB, lower is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | 34.3 (34.3–⁠34.3) | 34.3 (34.3–⁠34.3) | 34.4 (34.4–⁠34.4) | **34.3 (34.3–⁠34.4)** |
| 4K | 36.6 (36.5–⁠36.6) | **35.9 (35.8–⁠35.9)** | 36.6 (36.6–⁠36.6) | **35.9 (35.9–⁠35.9)** |
| 30K | **37.2 (37.2–⁠37.3)** | 37.6 (37.6–⁠37.6) | **37.3 (37.3–⁠37.3)** | 37.6 (37.6–⁠37.6) |
| 128K | **39.9 (39.9–⁠39.9)** | 41.0 (41.0–⁠41.1) | **39.9 (39.9–⁠39.9)** | 41.1 (41.0–⁠41.1) |
| 256K | **43.4 (43.3–⁠43.4)** | 45.3 (45.3–⁠45.3) | **43.3 (43.2–⁠43.4)** | 45.3 (45.3–⁠45.3) |
| 1M | **65.9 (65.3–⁠66.2)** | 67.4 (67.4–⁠67.4) | **65.2 (65.2–⁠65.3)** | 67.4 (67.4–⁠67.5) |

### Without the first request

Within each session, the first request at a new length carries one-time costs. IronMLX's first short request takes 0.18–0.34 s to the first token against about 0.085 s for the others, and its decode speed on that request varies by up to 16% between rounds even though its output is identical. oMLX's first one or two requests at a length are slower too (0.15–0.40 s to the first token for short questions). The tables below repeat the medians without the first task of each length (Coding 1), leaving five tasks per length and two at 1M.

Time to first token (s, lower is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | **0.086 (0.085–⁠0.088)** | 0.087 (0.086–⁠0.090) | **0.091 (0.086–⁠0.091)** | 0.093 (0.087–⁠0.093) |
| 4K | 0.868 (0.868–⁠0.869) | **0.674 (0.674–⁠0.679)** | 0.868 (0.867–⁠0.871) | **0.675 (0.674–⁠0.676)** |
| 30K | 7.37 (7.34–⁠7.39) | **5.87 (5.85–⁠5.96)** | 7.38 (7.37–⁠7.40) | **5.83 (5.83–⁠5.87)** |
| 128K | 35.28 (33.95–⁠35.69) | **27.08 (25.53–⁠27.87)** | 35.22 (34.46–⁠35.27) | **27.27 (27.05–⁠27.35)** |
| 256K | 72.58 (71.86–⁠72.76) | **58.39 (57.24–⁠58.44)** | 71.93 (71.35–⁠72.87) | **58.22 (57.42–⁠58.89)** |
| 1M | 396.84 (396.00–⁠399.08) | **323.20 (322.72–⁠323.25)** | 397.53 (396.18–⁠398.89) | **322.30 (321.96–⁠323.26)** |

Decode speed (tok/s, higher is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | 197.4 (197.2–⁠197.8) | **198.1 (197.3–⁠199.0)** | **193.9 (193.7–⁠194.0)** | 180.6 (172.6–⁠195.3) |
| 4K | **184.7 (184.4–⁠184.8)** | 171.7 (161.6–⁠173.5) | **172.6 (172.2–⁠172.8)** | 170.5 (166.0–⁠176.9) |
| 30K | **168.7 (168.6–⁠169.0)** | 159.9 (159.5–⁠162.2) | 161.9 (161.9–⁠162.2) | **174.7 (168.4–⁠177.0)** |
| 128K | **144.9 (144.2–⁠145.4)** | 125.2 (124.9–⁠126.4) | **132.7 (132.7–⁠133.0)** | 119.6 (118.4–⁠119.7) |
| 256K | **139.8 (138.3–⁠140.1)** | 106.3 (106.1–⁠106.9) | **128.8 (128.7–⁠129.3)** | 112.9 (112.9–⁠116.9) |
| 1M | **116.0 (116.0–⁠116.2)** | 58.7 (58.5–⁠60.0) | **106.3 (106.3–⁠106.4)** | 58.5 (58.2–⁠62.6) |

Completion time (s, lower is better):

| Input | IronMLX greedy | oMLX greedy | IronMLX sampling | oMLX sampling |
|---|---|---|---|---|
| 62 (short) | **1.37 (1.37–⁠1.37)** | 1.39 (1.38–⁠1.54) | **1.43 (1.43–⁠1.44)** | 1.50 (1.39–⁠1.57) |
| 4K | 2.25 (2.25–⁠2.25) | **2.16 (2.15–⁠2.26)** | 2.35 (2.34–⁠2.35) | **2.17 (2.12–⁠2.22)** |
| 30K | 8.93 (8.93–⁠9.01) | **7.54 (7.46–⁠7.63)** | 8.95 (8.95–⁠9.02) | **7.35 (7.31–⁠7.42)** |
| 128K | 37.02 (35.74–⁠37.32) | **29.17 (27.74–⁠29.91)** | 37.02 (36.38–⁠37.10) | **29.47 (29.28–⁠29.60)** |
| 256K | 74.60 (73.74–⁠74.78) | **60.78 (59.52–⁠60.84)** | 73.91 (73.62–⁠75.14) | **60.48 (59.98–⁠61.15)** |
| 1M | 399.04 (398.19–⁠401.27) | **327.46 (327.10–⁠327.61)** | 399.93 (398.58–⁠401.30) | **326.39 (326.38–⁠327.64)** |

Without the first request, short questions are level in time to first token (within 2%) and greedy decode speed (within 0.4%), with IronMLX 7% faster at sampling, and the decode lead at 4K and 30K narrows to 1–8%, with oMLX 8% faster at 30K with sampling. From 128K up the conclusions do not change.

### Decode speed by task

Decode speed depends on how many draft tokens the MTP head gets accepted, which varies with the content. The table below shows the 30K tasks (median of three rounds, tok/s), IronMLX against oMLX.

| Task | Greedy, IronMLX | Greedy, oMLX | Sampling, IronMLX | Sampling, oMLX |
|---|---|---|---|---|
| Coding 1 | **185.1** | 161.9 | **180.3** | 162.2 |
| Coding 2 | **198.9** | 171.3 | 173.9 | **177.0** |
| Coding 3 | **193.2** | 191.3 | **182.0** | 178.2 |
| Knowledge 1 | **156.3** | 145.5 | 139.1 | **148.9** |
| Knowledge 2 | **168.7** | 159.9 | 161.9 | **183.3** |
| Knowledge 3 | **153.1** | 152.4 | 137.4 | **148.0** |

With greedy decoding both applications produce the same kind of answer and IronMLX is faster or level on every task. With sampling the two applications generate different text for the same seed, so their draft acceptance differs: oMLX is faster on all three knowledge tasks and on Coding 2. The 30K sampling result therefore reflects the generated content as much as the engines.

## Method

### Hardware and software

| Item | Configuration |
|---|---|
| Computer | MacBook Pro (Mac17,6), Apple M5 Max with a 40-core GPU, 128 GB unified memory |
| Operating system | macOS 26.4 (25E246) |
| Test date | December 13, 2026 (15:57–22:48 UTC) |
| Isolation | One inference server at a time; no other inference server or GPU compute job ran during the test. The benchmark client ran on the same Mac and connected over `127.0.0.1`. The display stayed on for the whole test |
| Thermal control | Before every session the Mac stayed idle for at least 45 seconds and macOS thermal pressure had read nominal for the last 30 seconds in a row. Thermal pressure was sampled during each session: it stayed nominal for every request up to 30K and rose to high during most requests at 128K and above, for both applications |

### Applications and configuration

| Application | Source | Configuration |
|---|---|---|
| IronMLX 0.7.0 | Release build (`cargo build --release`) of commit `5b7254984` with MLX `1179c47e`, the MLX revision pinned for releases; server binary SHA-256 `e635c81a…` frozen for the whole test. The `v0.7.0` tag (`17c313798`) differs from this commit only in version numbers, changes to the app's built-in chat, and a fix to the reported cached-token count; the inference code is the same | Started as the app starts it (`--model-manifest`, MTP enabled), which applies the sampling defaults of the model's `generation_config.json`; `MLX_ENABLE_TF32=0`. The context is the machine default (262,144 tokens on this Mac) for the first five lengths and `--max-cache-cap 1048576` for the 1M requests |
| oMLX 0.8.6rc2 | Notarized app from the GitHub release (`oMLX-0.8.6rc2-macos26-27.dmg`, bundling MLX 0.32.5) | `omlx-cli serve --no-cache --max-concurrent-requests 1`; model settings `trust_remote_code` and `mtp_enabled` only. Its default context is the model's 1,048,576 tokens. Its optional 8-bit activation prefill is off by default and stayed off: none of its server logs shows `oQ A8 prefill kernels enabled` |

Both applications compute with the same precision (4-bit weights, 16-bit activations). Reusable cross-request prefix caching is off for both.

### Model

| Model | Source | Revision | Format |
|---|---|---|---|
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | [Hugging Face](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1) | `b2ba2a33a33b9885ec2795ad418bcf54735499d1` | MLX safetensors, mixture of experts with about 3B active parameters per token, oQ4e mixed 4/6/8-bit affine quantization, with an MTP head |

Both applications read the same files on disk. oMLX additionally loads the model's four Python files with `trust_remote_code`.

### Workload and procedure

- **Requests:** streaming `/v1/chat/completions`, one user message, thinking off, `max_tokens` 256, no `ignore_eos`. Greedy: `temperature` 0, `top_p` 1. Sampling: `temperature` 1.0, `top_p` 0.95, `top_k` 20 (the values in the model's `generation_config.json`), with a fixed `seed` per task. Every scored request produced exactly 256 output tokens.
- **Prompts:** six tasks per length (three coding, three knowledge); at 1M the three coding tasks. The short prompts are the questions alone. The longer prompts put synthetic project material related to the question before it, built by the same generator at every length. Server-side prompt lengths: 51–94, 4,023, 30,743, 131,095, 261,655 and 1,047,575 tokens.
- **Sessions:** each session starts a fresh server, sends one unscored warm-up request, then the scored requests one at a time with 2 seconds between them, then stops the server. The short, 4K, 30K and 128K lengths share a session and run from short to long; 256K and 1M each have their own sessions. Each round has twelve sessions: three groups (short–128K, 256K, 1M), each with IronMLX and oMLX, greedy and sampling.
- **Rounds:** rounds 1 and 2 ran each group's four sessions in opposite orders (oMLX greedy, IronMLX greedy, IronMLX sampling, oMLX sampling, then the reverse). A rule fixed before the test added a third round to any group in which a median of time to first token, decode speed or completion time differed by more than 5% between rounds 1 and 2. All three groups met it (the largest differences were in oMLX's sampling decode speed and in IronMLX's 1M sampling decode speed, which moved with its first task), so all three ran a third round in the order of round 1: 36 sessions in all.
- **Metrics:** time to first token runs from the send to the first content chunk; decode speed is (output tokens − 1) ÷ (time between the first and last content chunks); completion runs from the send to the end of the stream; all three are measured by the client. Memory is the peak physical footprint of the server's process tree, sampled every 0.1 s during each request; the page converts it to GiB. Each round takes the median of the tasks (the maximum for memory), and the tables take the median of the rounds.
- **Validity:** all 36 sessions completed with no request errors and no error lines in the server logs.

## Scope and limitations

The conclusions on this page apply only under the conditions described in [Method](#method). The following are not covered by this test or need to be kept in mind:

- **IronMLX measured from a source build.** The IronMLX numbers come from a release build of commit `5b7254984`, not from the 0.7.0 app package. The `v0.7.0` tag changes no inference code relative to that commit.
- **A hot Mac at long lengths.** Most requests at 128K and above ran under high thermal pressure for both applications, and the results include that slowdown. In round 1 both applications were 4–9% faster at 128K than in rounds 2 and 3; the ratio between them stayed the same.
- **One request at a time.** Concurrent requests, batching, and multi-user traffic are not covered.
- **Sampling compares different text.** With sampling each application generates its own text, so decode speeds at the same length can differ because of the content alone.
- **Few tasks at 1M.** The 1M length has three tasks per round, so a single slower request moves its median more than at the other lengths.
- Other Macs and memory sizes, other models, prefix caching across turns, tail latency, and answer quality are not covered.
