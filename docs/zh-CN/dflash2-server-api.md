# DFlash2 配置与使用

[English](../dflash2-server-api.md)

面向需要配置 DFlash2 的 App 高级用户及 CLI/API 集成者。先检查模型组合，再按启动示例配置；内部执行语义供调优与排错参考。

## 范围

DFlash2 当前通过独立执行路径提供三类入口：

- `ironmlx generate --dflash2-model-dir ...`：本地文本生成；
- `ironmlx serve --dflash2-model-dir ...`：固定 target 与 draft 的 HTTP 服务。
- IronMLX App：在模型管理中为兼容 target 选择 DFlash2 draft，并重启为独立 actor。

已验收的模型组合是：

| 角色 | Checkpoint |
|---|---|
| Target | `mlx-community/Qwen3.8-27B-4bit` 或 `mlx-community/Qwen3.8-27B-8bit` |
| Draft | `z-lab/Qwen3.8-27B-DFlash2` |
| Target（MoE） | `mlx-community/Qwen3.6-35B-A3B-4bit`、`-5bit`、`-6bit` 或 `-8bit` |
| Draft（MoE） | `incoai/Qwen3.6-35B-A3B-DFlash2`（BF16） |
| Target（Flash） | `mlx-community/Qwen3.8-Flash-Next-4bit` |
| Draft（Flash） | `incoai/Qwen3.8-Flash-Next-DFlash2`（BF16） |
| Target（Muse Glimmer） | `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` |
| Draft（Muse Glimmer） | `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` |

支持文本与图片请求，不支持视频。Target 在首个图片请求时加载视觉编码器；DFlash2 draft
不能作为普通 base model 加载。Qwen3.8 27B Dense target 必须使用 affine 4-bit 或 affine 8-bit；Qwen3.6 35B A3B
target 的限制见 [Qwen3.6 35B A3B（MoE）](#qwen36-35b-a3bmoe)。Flash 使用[独立配方](#qwen38-flash-next)。Qwen4 的组合与限制见 [Qwen4 35B A3B](#qwen4-35b-a3b)，Muse Glimmer 的见 [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)。其他量化格式和
非量化 target 不会被 App 标记为 DFlash2 兼容。

## 启动示例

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

`--dflash2-block-size` 是可选的 `2..=16` 显式覆盖值；省略时 IronMLX 自动采用
draft checkpoint 声明的宽度，并以已资格化的 Q8 作为默认上限（Muse Glimmer 为 Q16）。对其他 target，大于 `8` 的宽度属于
显式 opt-in，并要求 draft checkpoint 自身声明支持。
`--dflash2-draft-bits` 接受 `0`、`4` 或
`8`，其中 `0` 表示保持 draft BF16。`--max-sequences` 必须大于零。`--model-id`
用于把稳定的公开模型 ID 与本地 target 路径分离；省略时沿用 `--model` 的值。

`--m5-dflash2-profile` 接受 `auto`（默认）或 `off`；`auto` 在 Apple GPU 第 17 代及更新机型上启用
target 所属模型族已认定的 M5 设置（见 `healthz.dflash2.m5_profile`）。
`--ane` 接受 `auto`（默认）或 `off`，独立于 M5 GPU profile。在已适配的 Apple M5 Max 上，
Qwen3.8-27B affine4/group64 的普通推理和 DFlash2 预填充，可将起点低于 65,536 的适用完整
2048-token 分块中的部分 MLP 通道交给神经引擎计算（W8A8）。`off` 让全部计算留在 GPU 上。
`healthz.ane` 和各已加载模型的 `ane` 字段独立报告策略、资格、已完成作业及共享缓冲区字节数。

`--dflash2-tree-max-nodes` 接受 `0..=15`：默认 `0` 保持稳定的线性提议路径，正值仅为
affine-4、无约束、B1 请求显式启用有界 best-first 草稿树。
`--dflash2-position-keyed-sampling` 为正温度请求显式启用版本化的设备端位置键采样；
它会改变相同 seed 的输出序列，不会静默成为默认行为。

`--dflash2-tensor-batch-max-width` 是单个 DFlash2 tensor group 的安全上限，接受
正整数。省略时使用默认值 `4`；设为 `1` 会关闭跨请求 tensor batching，
但不关闭 actor 的请求级并发。实际宽度为
`min(max_sequences, tensor_batch_max_width, 当前就绪且执行形态兼容的请求数)`。
因此该参数只限制一次 tensor 操作合并的行数，不增加活动请求数，也不替代
`--max-sequences`。该参数只作用于 Qwen3.8 27B Dense：Qwen3.6 MoE target 接受该参数，但从不组成 tensor group
（见 [Qwen3.6 35B A3B（MoE）](#qwen36-35b-a3bmoe)）。

当前已验收的 `z-lab/Qwen3.8-27B-DFlash2` checkpoint 声明的 block size 为 `8`，
因此不能覆盖 Q16 提议。Q16 采用 fail-closed 资格：target 的 affine-4 B1 verify lane 与
draft checkpoint 必须同时支持所请求宽度，运行时不会隐式扩宽 checkpoint。

## App 接入

App 的模型扫描器把 `DFlash2DraftModel` 识别为辅助 artifact，不把它列为可独立加载的
base model。只有同时满足后端 DFlash2 draft 配置约束，并与 target 的 hidden size、
vocab、上下文长度、target 层数、RMS epsilon 和 RoPE theta 一致的
draft（FFN 宽度不比较，因为 draft 有自己的 FFN；target tap 数量也与 draft 层数无关），才会出现在 target 的 DFlash2 选择器中。Flash 的 RoPE theta 例外按下文作者组合合同验证；不完整或不兼容的 artifact fail closed。

Dashboard 提供 DFlash2 开关、兼容 draft 选择、运行时 draft 精度和
Tensor Batch 上限。block size 只读显示，取所选 checkpoint 宽度，Muse Glimmer 上限为 16，其他 target 上限为 8；
旧版 App 保存的值会被忽略，更宽的显式 block 只能通过 CLI 指定。Tensor Batch 上限留空时不下发显式参数，由后端使用默认值
`4`；填写正整数时作为高级安全护栏下发。App 帮助信息同步说明该值与全局
Max Sequences 的最小值关系。
DFlash2 与 MTP、Prompt Lookup 严格互斥。启用后 target 成为默认且唯一的对话模型，App 重启
后端并以固定 target/draft actor 提供服务，随后重新加载此前已加载的语音、音源分离、向量和决策模型；禁用或修改 DFlash2 参数同样通过受控重启
生效。配置校验、启动或恢复失败时，App 恢复此前的配置与模型参数，再重启原执行路径。

`GET /v1/models` 与 `/healthz` 先列出 target，再列出[与它同时运行的模型](#与-target-同时运行的模型)。
Dashboard 与菜单栏从 `/healthz` 和持久化配置恢复 target/draft 状态，不把 draft 暴露为普通模型。
已加载的 DFlash2 target 可以在模型列表中固定（📌）。DFlash2 服务本身不会自动卸载 target，
因此固定只记录在 App 配置中，不调用后端；关闭 DFlash2 后，target 经引擎池带着固定重新加载，
继续免于 TTL 自动卸载和自动释放。

Dashboard 运行态展示 target/draft、block size、draft 精度、TPS、接受率、窗口数、
回滚数、精确残差修正数和峰值内存；`/healthz` 与诊断包同时记录 tensor batch 的
生效上限、实际最大宽度、窗口数、建组数和分歧拆分数。

## 与 target 同时运行的模型

DFlash2 服务可以在同一进程里运行语音合成、语音识别、对齐、说话人分离、音源分离、向量和决策模型。
加载、卸载、固定和注册使用与普通 App 后端相同的 `/admin/api/models` 路由，推理使用各自原有的接口。
例如服务在 8080 端口时：

```bash
curl -s http://127.0.0.1:8080/admin/api/models/load -H 'Content-Type: application/json' -d '{"model":"tts","model_dir":"/path/to/Breeze-TTS-2-mlx"}'
```

- 对话和图像模型会被拒绝，错误码为 `dflash2_unload_required`；卸载或固定 target 本身也是如此，它随服务结束。
- `--max-loaded-models` 把 target 计算在内，`--memory-limit-model-gb` 和 `--memory-limit-total-gb`
  包含它占用的内存，`--model-ttl-minutes` 只作用于其他模型。
- 合成语音时，如果已生成的音频领先播放不到 0.1 秒，文字生成会让出 GPU，使音频跟得上正常播放。
  这段时间文字生成会变慢，内容不变。所有与语音模型同在一个服务里的文字模型都是如此，不限于 DFlash2。
- 如果机器单独合成语音也达不到实时，单个请求累计断音 2 秒后，文字生成不再让路。

## Qwen3.6 35B A3B（MoE）

MoE 组合使用独立的 target 实现与资格认定，不继承 Qwen3.8 的 profile、tree 默认值、
draft 精度选项或批处理设置。

| 项目 | 限制 |
|---|---|
| Target 量化配方 | Affine、group size 64、4/5/6/8 bit，且只带 mlx-community checkpoint 自带的 `mlp.gate` 与 `shared_expert_gate` 8-bit 覆盖。其他配方（包括 OptiQ）在加载时拒绝。 |
| Draft 精度 | 默认在加载时把 BF16 checkpoint 量化为 affine 4-bit（group size 64，`--dflash2-draft-bits 4`）；`0` 保持 BF16；`8` 会被拒绝。App 提供 4-bit（默认）和 BF16。启动日志的 `draft_loaded_precision` 是从已加载投影层读回的实际精度。 |
| Verify 宽度 | 所有位宽最多 8。省略 `--dflash2-block-size` 时 checkpoint 宽度被限制到 8；显式传入大于 8 的值直接报错。 |
| 执行方式 | 未启用 M5 profile 时仅 B1：`--max-sequences` 仍限制同时活跃的请求数，但每次 target forward 只处理一个请求，活跃请求按窗口轮流推进。M5 profile 生效时，就绪的 greedy 请求（包括受约束请求）作为 ragged 线性行一起 verify，每次 forward 最多 `--max-sequences` 与 4 中较小者个请求。受约束行独立应用自己的推测 mask，并推进各自的约束状态，包括原生 reasoning budget。采样请求仍单独推进。两种情况都不组成 Qwen3.8 的 tensor group：`--dflash2-tensor-batch-max-width` 被接受但不起作用，health 报告的 tensor 宽度上限为 1。 |
| 草稿预算 | M5 profile 下，符合条件、单独推进的 greedy、无约束线性窗口先按配置 block 的最大草稿数起草，再验证 drafter 置信度达到 0.5 的连续前缀，至少验证一个草稿位置；target 继续执行接受检查。单独推进的采样或受约束窗口保留自适应窗口成本策略，以普通单 token 窗口为基准校准。ragged 行固定起草 3 个 token（verify 宽度 4），参与过 ragged 窗口后单独剩下的请求优先沿用这一预算，不使用置信度验证。未启用 profile 时，默认仍为自适应策略。这些预算策略没有 CLI 选项。 |
| 预填充 | M5 affine4 target 路径生效时，可放入一个预填充分块的单请求提示词使用一个图完成，不再拆出最后一个 token。此行为适用于无前缀缓存或缓存冷未命中；恢复了前缀时，剩余部分保留 scheduler 预填充。更长的提示词仍分块处理。 |
| Tree | `--dflash2-tree-max-nodes` 取 1–15 时，对 greedy 且无约束的请求启用 flat tree。采样请求和带约束的请求（包括开启 thinking 时附带的 reasoning budget）改走线性窗口，`tree_fallback_linear_windows` 统计这些窗口，服务端日志对每个请求记录一次原因。M5 profile 生效时，配置 tree 不会停止 ragged 合批：并发的 greedy 请求走 ragged 线性窗口，单独推进且符合条件的无约束请求走 tree 窗口。 |
| 采样 | 支持精确推测采样。该 target 拒绝 `--dflash2-position-keyed-sampling`。 |

未启用 M5 profile 时，所有 greedy 结果（线性或 tree）都与同一 target 的普通解码逐 token 一致。M5 profile 生效时，greedy 输出可能与普通解码不同：ragged 行使用普通的批量 kernel，数值与该行单独 B1 解码不逐位一致，因此请求的输出可能取决于与哪些请求合批；affine4 target 使用 M5 投影与专家 kernel，少于 256 token 的调用与更宽调用的归约顺序不同；符合条件、超过 128 行的预填充投影使用 tiled GEMM；长提示词使用的 D256 NAX 注意力和长分块 GatedDeltaNet 扫描也会改变求和顺序。因此预填充分块形状可能影响输出。单独处理的请求在相同执行配置下可复现。默认使用线性窗口，
因为在 M5 Max 上每个位宽的 tree 都比线性窗口慢。

M5 profile（`--m5-dflash2-profile`）使用独立的 MoE 设置表，不继承 Qwen3.8 的设置。生效时开启的内容包括：
M5 tensor-unit affine4 投影与专家 kernel、tiled 预填充 GEMM、符合条件的单图预填充、基于置信度的单请求验证、批量草稿、并发请求的 ragged 线性合批、长提示的 D256 NAX
注意力（预填充从 2,048 个 key 起，解码与 verify 从 8,193 个 key 起）、affine4 投影按形状选择的 split-K、启动预热和 GPU 驻留
权重。实际开启了什么，以启动日志的 `effective_settings` 和 `healthz.dflash2.m5_profile.settings` 中的
非 null 值为准。affine4 投影只用于 affine4 target，结果确定，但与普通 MLX 解码输出不同；执行指纹显示
`projections=m5-affine4-v1`（其他位宽显示 `product-stable-v2`）。MoE target 没有稠密 MLP，因此从不使用神经引擎（`ane_status` 为
`not_applicable`，使用 `--ane off` 时为 `disabled`）。`healthz.dflash2.m5_profile.target` 显示 `qwen36-moe`；不在已认定配方内的 target
在启动时即被拒绝。

## Qwen4 35B A3B

将 `mlx-community/Qwen4-35B-A3B-4bit`（统一 Affine 4-bit，分组大小 64）
与 `incoai/Qwen4-35B-A3B-DFlash2`（BF16）配对。默认块宽为 8。BF16 草稿默认在加载时量化为 affine 4-bit
（`--dflash2-draft-bits 4`）；`0` 保持 BF16，`8` 会被拒绝。App 提供 4-bit（默认）
和 BF16。`--dflash2-tree-max-nodes` 大于 0 或启用 `--dflash2-position-keyed-sampling` 时，启动会被拒绝。
`Qwen4-35B-A3B-oQ4e-mtp` 继续使用内置 MTP，无法与此草稿配对。

```bash
ironmlx serve --model /path/to/Qwen4-35B-A3B-4bit \
  --dflash2-model-dir /path/to/Qwen4-35B-A3B-DFlash2 \
  --dflash2-draft-bits 4 --max-sequences 4
```

`--max-sequences` 设定最多有几个活动请求；上下文很长时，可用内存可能让同时运行的请求更少。
走 M5 路径且 KV 缓存在内存中时，最多 4 个活动请求合并为一次验证，更多的请求另组一次；其他情况下各活动请求轮流验证。
新请求在运行中请求的解码步之间加入；长提示词分块读取，块与块之间继续解码。

### N-gram 表

Qwen4 检查点带有一张 n-gram 嵌入表，4-bit 版本约 11.5 GB，oQ4e 版本约 12.8 GB。
`--ngram-table` 决定它放在哪里，普通、MTP 和 DFlash2 服务都适用：

| 取值 | 行为 |
| --- | --- |
| `stream` | 按需从 SSD 上的检查点读取请求用到的行，省下整张表的内存。M5 上速度基本不变 |
| `resident` | 整张表常驻内存。其他芯片上处理提示词可能更快。如果放不下，本次加载改为从磁盘读取，并在日志中给出警告 |

省略该参数时，走 M5 路径的模型使用 `stream`；其他情况下，表不超过本机内存的五分之一时使用
`resident`，否则使用 `stream`。在 App 中，模型参数窗口提供同样的选项。

## Muse Glimmer 1.5 30B

将 `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` 与
`kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` 配对。这个草稿发布时已量化为 affine 4-bit，
因此 `--dflash2-draft-bits` 只接受 `4`，App 也只提供这一档精度。发布方自己的 4 位草稿
`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` 也按同样方式加载，缩放和零点保持文件里的原值；
在 M5 Max 上，它在散文类提示词上每轮接受的 token 数相同，在编程提示词上约少 3.5%。默认块宽取检查点声明的 16。
`--dflash2-tree-max-nodes` 大于 0 或启用 `--dflash2-position-keyed-sampling` 时，启动会被拒绝。

```bash
ironmlx serve --model /path/to/Muse-Glimmer-1.5-30B-MLX-4bit \
  --dflash2-model-dir /path/to/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit \
  --max-sequences 4
```

M5 profile 生效时，草稿模型给出一棵小的候选树，按估计的接受率决定验证多少个，最多 4 个活动请求合并为一次验证。
贪心输出和指定 `seed` 的输出不随块宽变化，也不受同时运行的其他请求影响；但 M5 内核的求和顺序不同，
文字可能与不开 DFlash2 的普通解码不同。`top_k` 为 1–64（包括模型自带的默认值 64）的采样请求同样参与合并验证，
其他 `top_k` 的请求单独验证。在其他芯片上，或使用 `--m5-dflash2-profile off` 时，按较短的线性窗口逐个请求验证。

单独运行的请求（贪心，或 `top_k` 为 1–64 的采样），除了草稿的候选，还会一并验证"最近几个 token 上一次出现之后的那些 token"。
请求复述提示词或自己已输出的内容（例如照抄、改写代码）时，每个窗口最多可整窗接受。
连续接受 16 个这样的 token 之后，窗口里只放这些 token，每个窗口最多 32 个，并且不再起草，直到输出离开被复述的内容。
在 M5 Max 上，从 6,000 token 的提示词里照抄代码，解码速度约为只用草稿时的 2 倍。贪心输出和指定 `seed` 的输出，
开与不开相同；不指定 seed 时，token 取自同一分布。

M5 profile 生效时，处理提示词阶段的前馈层还会把激活取整到 8 位再与权重相乘，每个 token 每 64 个输入共用一个缩放。
在 M5 Max 上，2.8K 到 165K token 的提示词首字时间缩短 14%–22%。查表、代码追踪和检索题的正确率不变；
回答的措辞可能与 BF16 激活时不同。

图片、工具调用、JSON 输出和两级前缀缓存的用法与不开 DFlash2 时相同。

## Qwen3.8 Flash-Next

已验证的组合为 `mlx-community/Qwen3.8-Flash-Next-4bit`（affine 4-bit、group 32）
与 `incoai/Qwen3.8-Flash-Next-DFlash2`（BF16）。支持文本、图片和并发请求。
Flash 的草稿精度必须为 `0`（本系列默认值），block size 为 2–8，使用线性验证
与有状态采样。暂不启用平面树、位置键控采样、MTP、Prompt Lookup、TurboQuant KV。
支持完整 Flash 前缀持久化，同时保存 DFlash2 所需的隐藏状态尾部与最后隐藏状态。
草稿与主模型的 RoPE theta 按作者设计不同；兼容性按该组合的
捕获层和尺寸合同检查。

完整权重约 112 GB，PLE 始终按需从 SSD 读取。加载前规划并发、上下文、视觉塔、
草稿与临时内存；只有完整预算可容纳时专家才全部驻留，否则使用有界、只读的
SSD 专家缓存。`IRONMLX_FLASH_EXPERT_RESIDENCY=auto|full|ssd` 选择策略，
`IRONMLX_FLASH_EXPERT_CACHE_MIB` 设置 SSD 模式缓存上限，默认 16384 MiB。
小内存机器可能需要降低 Max Sequences 或上下文容量；SSD 专家缓存不会免除
请求状态的内存需求。已有 standalone 导入无需重新导入。App 默认上下文保持
32K，即使全局选择其他 KV 格式，Flash 仍使用 BF16 KV。

M5 profile 的 target 为 `qwen38-flash-next`，有独立设置表，保留原生 group-32
权重布局，批量生成草稿，并对各请求的 QSA/PLE/GDN 状态执行事务验证。
旧 GPU 和 `--m5-dflash2-profile off` 使用通用路径。Flash-Next 的普通推理和
DFlash2 计算均使用 GPU。
DFlash 先测普通解码和窄窗口，再决定是否探测宽窗口；投机成本较高时回退普通
解码。性能收益取决于接受率和硬件。

```bash
ironmlx serve --model /path/to/Qwen3.8-Flash-Next-4bit \
  --dflash2-model-dir /path/to/Qwen3.8-Flash-Next-DFlash2 \
  --dflash2-draft-bits 0 --max-sequences 1 --max-cache-cap 32768
```

固定源码身份、数值验证与测量边界见[验证记录](../development/qwen38-flash-next-qualification.md)。
当前 HTTP 图片协议没有开放视频输入。

## 执行与并发语义

DFlash2 server 使用独立 actor，不进入普通 Scheduler、MTP 或 Prompt Lookup
执行路径。每个活动请求独立持有 target cache、draft cache、sampler 和 PRNG 状态。

当 `--max-sequences=1` 时，actor 只推进一个请求；当值大于 1 时，actor 最多维护
对应数量的活动请求。对 Qwen3.8 target，执行 key 相同的就绪请求会在 Tensor Batch 上限内组成一个
`B=N` MLX tensor group（Qwen3.6 MoE target 改为 ragged 行合批，见
[Qwen3.6 35B A3B（MoE）](#qwen36-35b-a3bmoe)；[Qwen4](#qwen4-35b-a3b) 和 [Muse Glimmer](#muse-glimmer-15-30b) 在 M5 上合并验证）；超出上限的请求组成后续 group，并由 actor 轮转推进。
不同约束、采样形态或 cache 状态的请求保持独立；组内接受长度分歧时拆回请求级 cache，
后续满足条件时可重新建组。`batch>1` 的实际收益仍取决于硬件、请求形态和接受率。

可选草稿树从候选 lattice 中 best-first 选择最多 15 个节点，把最多 8 条根到叶路径放入
一次 target verify forward，并只提交实际接受路径对应行的事务性 cache 状态。对 Qwen3.8，启用树后
跨请求 tensor batch 的生效宽度固定为 `1`，因为 batch lane 被树路径占用；Qwen3.6 MoE 的 flat tree 在
每个已认定位宽上都用一次 forward verify 全部节点。
`tree_windows` 和 `tree_drafted_nodes` 分别记录实际执行的树窗口与草稿节点数。

活动槽满后，请求进入 `--admission-queue-max` 控制的等待队列。活动槽和队列都满时，
服务返回 HTTP 503、稳定错误码 `scheduler_queue_full` 和 `Retry-After: 5`。流式客户
端断连后，请求在当前 forward 完成后的下一个安全边界释放 cache 与活动槽。

## 前台与后台优先级

Chat Completions 与 Responses 请求可通过 `service_tier: "flex"` 标记标题生成、摘要、
warmup 等低优先级工作。省略 tier 以及 `auto`、`default` 都是前台。前台请求到达后，
活动中的 flex 请求会在当前 decode/verify 轮次结束时暂停。actor 在内存中保留 target/draft
cache、sampler、PRNG、已接受 token 历史与 tensor 状态；恢复时不重放 prompt，也不重启请求。
没有活动或排队的前台工作后，暂停请求按 FIFO 恢复。

DFlash2 服务的每个请求都经过支持优先级的 actor，因此以上契约适用于所有 DFlash2 Chat
Completions 与 Responses 请求。这是 IronMLX 对 OpenAI 兼容字段的本地调度语义映射，不代表
实现了托管平台的计费、SLA、项目层级或独立容量池语义。IronMLX 接受 `auto`、`default` 与
`flex`；其他 tier 值均被拒绝。

优先级只改变延迟调度，不绕过内存准入。暂停请求继续占有已计费 cache 内存；真实驻留集
无法容纳新请求时，内存 governor 仍可拒绝准入。Responses 的 `background: true` 仍不支持，
因为它表示需要服务端存储的异步作业，而不是调度优先级。

`healthz.scheduler.background_paused` 是实时暂停数；`background_preemptions` 与
`background_resumes` 是累计计数。

## Sampling

Greedy 和非 Greedy 请求都使用 DFlash2 verify。GreedyVerify 保持与普通 Q=1 解码
逐字节一致；SampledVerify 使用精确 speculative sampling，包括概率接受、拒绝后的
残差采样、bonus token 采样和请求级可复现 PRNG。

三组 API 均支持 `temperature`、`top_p`、`top_k`、`min_p`、`seed` 和三种惩罚参数，详见[文本与视觉 API](text-vision-api.md)。请求未指定字段时，
使用 checkpoint 的 generation defaults；已验收 Qwen3.8 配置默认提供
`top_k=20`。固定 seed 只承诺同一 IronMLX/MLX、checkpoint、配置和执行形态下的
可复现性，不是跨版本随机序列兼容承诺。

默认仍为 stateful exact sampling。显式启用 `--dflash2-position-keyed-sampling` 后，
`PositionKeyedV1` 会在应用 repetition/frequency/presence penalty 与 top-k/top-p/min-p
过滤后，以 seed、绝对输出位置和 token ID 在设备端生成抽样键。因此线性窗口、树窗口与
不同 batch 形态在同一绝对位置选择相同 token；但它不承诺复现默认采样器的同 seed 序列。

## HTTP 协议

DFlash2 actor 接入以下文本协议的同步与 SSE 路径：

| 协议 | 同步 | SSE | 终止语义 |
|---|:---:|:---:|---|
| `POST /v1/chat/completions` | 是 | 是 | Chat chunk + `[DONE]` |
| `POST /v1/responses` | 是 | 是 | Responses typed lifecycle |
| `POST /v1/messages` | 是 | 是 | Anthropic Messages lifecycle |

HTTP transport、严格字段校验、错误 envelope 与断连语义见
[文本与视觉 API](text-vision-api.md)。

## 隔离约束

当前 DFlash2 路径明确拒绝与以下功能组合：

- MTP；
- Prompt Lookup；
- TurboQuant（`turbo3`、`turbo4`、`k3v4`）；
- 普通 paged KV 前缀缓存；
- Scheduler profile 与 Scheduler autotune report。

Qwen4 支持 `--kv-quant int8`（默认）和 `--kv-quant bf16`。搭配 DFlash2 时，只有 Flash-Next 接受 `--active-kv-offload`。

独立路径的前缀缓存使用 dense K/V。通过 `--prefix-lru-cache-max-bytes` 设置内存预算；
可另加 `--paged-prefix-cache-dir`，在独立的 DFlash2 存储中持久化兼容条目，供重启后
复用。配置目录必须显式设置内存预算，不会启用 paged attention。
`--ssd-prefix-cache-max-gb` 指定固定上限，单位为 GiB。加上 `--ssd-prefix-cache-auto`
后，该值作为自动配额的起点。服务按有效上下文长度估算单份完整前缀的大小，
遇到更大的实际快照时动态调整配额，目标是预留 20% 余量。自动配额受磁盘可用空间、
10 GiB 保留空间和 100 GiB 上限约束，不会预先占用磁盘。在 `/healthz` 的
`prefix_persistence.disk_quota` 中可以查看生效配额和跳过写入的原因。

内存缓存会在压力下或为请求准入腾出
空间而缩减。Flash-Next 的条目保存每层的完整状态，条目之间不共享 K/V。详见 [0.5.0 变更](release-notes/0.5.0.md)。

这些限制用于保持 DFlash2 路径的 cache 所有权、数值正确性与性能资格独立，不会静默
回退到其他 speculative 路径。

## `/healthz`

App 根据 `GET /healthz` 返回的 `dflash2.supports_vision` 决定是否在 Chat 中启用图片附件。
图片预处理器和主模型都支持图片时，该字段在首次加载视觉编码器前就为真。
旧版服务未返回此字段时，Chat 会关闭图片附件。Chat 每条消息最多添加 4 张图片，
HTTP 每次请求最多包含 32 张图片，计入历史消息中的图片。

开启前缀缓存后，每个缓存边界会记录所覆盖图片的像素、网格和顺序的摘要。
追加图片可以复用之前的对话前缀。替换图片后，包含被替换图片的前缀不会命中。

`GET /healthz` 的 `dflash2` 对象公开配置与累计指标。前缀条目数、字节数和淘汰数仍指
热内存中的 artifact；逻辑命中、未命中、保存操作及复用 token 计数也可包含 Flash 的
磁盘记录，不代表物理 SSD 操作次数。以下数值仅用于展示字段形状：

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

`scheduler.b_max`、`scheduler.b_active`、`scheduler.b_queued` 和
`scheduler.background_paused` 分别表示 actor 配置的活动上限、当前活动请求、排队请求与
内存中暂停的 flex 请求。性能字段用于现场观测，不能脱离硬件、prompt、
接受率和采样配置作为通用性能承诺。
