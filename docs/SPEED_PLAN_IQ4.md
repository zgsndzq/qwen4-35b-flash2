# Qwen4-35B-A3B / 8GB 部署手册 —— 正面清单 · 负面清单 · 结论

日期：2026-12-06（初稿）/ 2026-12-07（更新：alesha 线，IQ3_XXS，decode 72.8）
机器：RTX 4060 Laptop 8GB（8188 MiB）/ Ryzen 7 8845H 8C16T / 32 GB DDR5 / Windows
模型：`Qwen4-35B-A3B-UD-IQ4_XS`（poly 线，trunk40 pack）/ `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`（alesha 线），上下文 128K

> **2026-12-07 结论更新**：alesha 线（`saatvik-viniak/Strata` 分支 `qwen4-35b-a3b`）在 8GB 上跑到
> **decode 72.8 t/s @6.6K 上下文**（prefill 1354），超过 poly 线全部记录。关键不是 KV 精度，是
> `--expert-cache-per-layer`：GPU 专家命中率 46% → **87%**。详见 §2b 与 §3 新增行。

---

## 0. 结论（先看这四条）

1. **量化精度是第一变量。** Qwen4-35B-A3B 对权重量化极其敏感（HF 讨论区的说法在本机复现）：
   IQ2_XXS 这一档输出不可用，IQ4_XS 是**质量评估**可用的下限。想真正保质量只有**往上抬精度**（Q5/Q6/Q8），
   靠 Loop、靠采样参数、靠引擎调优都补不回来。IQ3_XXS 是速度线的取舍（GSQ-RCO 分配下只 1 层 2-bit down），
   质量结论不要拿它下。
2. **alesha 比 poly 快一个档，但原因不是 KV。** 同机同日：alesha（IQ3_XXS + fp16 KV + per-layer）
   decode **72.8 t/s @6.6K**；poly（IQ4_XS + q8_0 + vram-pool）历史最好 61–66 t/s @短 prompt。
   差异来自 **`--expert-cache-per-layer`（命中率 87% vs ~46%）**，不是 KV 精度、不是 pool。
   注意：poly 的 `--vram-pool` / `--expert-swaps` / `--stage-ring` 在 Strata 里都没有等价物，
   两套源码不同源，参数不能互抄。
3. **Loop 至今不能稳定输出。** 官方 `strata_dual_coda_loop_v1` 和 poly 的 MLX T=3 都试过：输出里
   `</think` 标记错乱、重复、漏行，时好时坏。两者张量结构不同、不可互换。→ 停止投入。
4. **现行主线 = alesha + GSQ-RCO IQ3_XXS + fp16 KV（kv-resident 8192）+ per-layer 68×40，
   无 Loop、无 MTP。** poly + IQ4_XS 那份配置冻结保留作备胎和精度对照，随时可切。

---

## 1. poly 对照配置（IQ4_XS，冻结保留作精度基准）

文件：`llmserver-qwen4-poly-iq4-loop.json`（名字里的 loop 是历史遗留，**实际不挂 Loop**）
引擎：`engine-loop/strata-poly-p11.exe`（上游 poly.11 `7cef952`，2026-12-06 自编译）

```
--model .../Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
--max-context 131072 --kv q8_0
--vram-pool --vram-reserve-mib 300
--threads 8 --stage-ring 1
--ram-experts-mib 6000
--conversation-cache-min-free-mib 0
```

env：`STRATA_ROUTE_TAIL_SKIP=0 / STRATA_ROUTE_PRIOR=0 / STRATA_PREFILL_CPU_SHARE=0`

采样（唯一配置源在服务端 JSON，llmchat 和 agent 的采样字段全留 null）：
`temperature 1.0 / top_p 0.95 / top_k 20 / min_p 0.01 / presence 0.0`，
`reasoning_effort: low`，`reasoning_budget_tokens: 8192`。

启动日志基线：2215/10496 专家上卡（3.5 GiB）+ 6000 MiB RAM 池，13.2 GiB 专家留在页缓存，
加载约 11 s，`ready for requests (context 131072)`。

## 2. 官方 0.1.74 配置（历史备胎，冻结不动）

文件：`llmserver-qwen4-iq4-loop.json`，引擎 `E:/qwen4/vendor/strata-0174/engine/strata.exe`

```
--pack .../qwen4-35b-a3b-trunk40 --native .../Qwen4-35B-A3B-trunk40.gguf
--ple-gguf .../UD-IQ4_XS-00002-of-00002.gguf --expert-profile .../expert-profile.bin
--expert-cache auto --mmap-experts --vram-reserve-mib 300 --prefill 4096
--max-context 131072 --kv int8 --kv-grow --spec 2
--conversation-cache-min-free-mib 0 --conversation-cache-mib 0
```

2001 个专家槽，decode **21.9–24.1 t/s**（1200 token 代码生成）。无 Loop、无 MTP。

---

## 2b. 现行最快配置（alesha 线，2026-12-07 实测 72.8 t/s）

文件：`llmserver-qwen4-alesha.json`，引擎 `src/alesha-build-avx/strata.exe`（源码 `src/alesha-source`，
= `saatvik-viniak/Strata` 分支 `qwen4-35b-a3b`；**与 poly 不是同一套源码**）

```
--pack .../alesha-pack/packs/qwen4-gsq-iq3xxs --native .../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf
--ple-gguf .../IQ3_XXS-00002-of-00002.gguf --ple-io direct
--kv fp16 --kv-resident 8192 --max-context 131072
--expert-profile .../dflash2/expert-profile-40x256.bin
--expert-cache 6000 --expert-cache-per-layer
--vram-reserve-mib 812 --ram-experts-gb 10 --mmap-experts
--prefill 6144 --conversation-cache-mib 0 --conversation-cache-min-free-mib 0
--suffix-draft 4 --lookup-chain 4 --lookup-max-t 8 --lookup-sizes 4,8 --spec 6
```

`user_args: ["--draft-conf", "0.7"]`（0.7 是本机实测的纠偏值，见正面清单）。

草稿：DFlash2 `dflash2-q4_0-sel4.pack`（`--draft-tap block-input`，服务层自动补 `--draft-fallback none`，
`--draft-conf` 按槽数自动选 0.5/0.7）。CPU vision 保留（只值 ~2 t/s）。

启动日志基线：`expert cache 2720 slots, 3.00 GiB`、`PER-LAYER: each layer owns 68 slots`、
`KV streaming: 8192 of 131072 cells in VRAM, 2.50 GiB of pinned RAM`、`320 MiB of VRAM free`。

---

## 3. 正面清单（已生效，逐项保留）

| 项 | 做法 | 依据 / 实测 |
|---|---|---|
| RAM 专家池 | poly `--ram-experts-mib 6000` | 纯 RAM 池，**零显存代价**。poly 峰值 31–33 t/s 就来自这个 + 大槽位 + 草稿命中 |
| 专家槽拉满（**仅 poly**） | `--vram-reserve-mib 300`（默认 700） | 官方 1526 → **1772**（无 Loop 2001）；poly 到 **2215**。alesha 不可照抄：8GB WDDM 下 0 MiB 空闲会换页，见下方 reserve 812 行 |
| KV 8bit（**仅 poly / IQ4_XS 线**） | poly `--kv q8_0` / 官方 `--kv int8` | Qwen4 下 544 bytes/行。官方引擎不认 `q8_0`，只接受 `fp16,int8,fp8,q4_0,k8v4`。alesha 线已改回 fp16：int8 attention 不走 tensor core，反而更慢 |
| 关对话缓存 | `--conversation-cache-min-free-mib 0`（官方另加 `--conversation-cache-mib 0`） | 禁掉误释放引擎缓冲的路径（`illegal memory access` 的来源之一） |
| 关近似 | env 三个 `=0` | 修掉路由/预填的近似算法，算错就掉质量 |
| 线程/流水 | poly `--threads 8 --stage-ring 1` | 8845H 是 8 物理核，超线程不帮忙 |
| 不挂 Loop | 去掉 `--loop-adapter/passes/coda`、`--q4-loop-*` | 质量不稳定（见结论 3）；且让出 229 个专家槽 |
| 不挂 MTP | 不传 `--mtp` | 草稿层实测 2504 MiB，槽位 2001→226 |
| 采样单一来源 | 只在服务端 JSON 配 | 客户端全 null，避免 llmchat/agent 两处各配一套互相打架 |
| **每层均分专家槽** | alesha `--expert-cache-per-layer` | 默认策略按到达顺序发槽，位置 0 的专家吃掉大半；每层独立后 68 槽/层×40 层，GPU 命中率 **46% → 87%**，decode **49 → 72.8**（同机同日同 prompt）。**本轮最大提速点** |
| **KV 走 pinned RAM** | `--kv fp16 --kv-resident 8192` | KV 主体 2.5 GiB 放 pinned RAM，显存只留 8192 cell（6.6K 上下文全驻留、零回读）。槽 845 → 3169 |
| **KV 保持 fp16** | 不用 int8 | 同 prompt 对照：fp16+resident 8192 = **59.7** vs int8+resident 4096 = **49.0**。int8 attention 不走 fp16 tensor core，省下的带宽被算力吃回去 |
| **显存留 300 MiB+ 余量** | `--vram-reserve-mib 812`（同配置 512 只多 4 MiB 空闲） | 512 档 3000 槽只多跑 72.4 且触发 `LOW: requests may stall`；812 档 2720 槽 72.8 且 320 MiB 空闲，稳 |
| **per-layer 与槽上限解耦** | `--expert-cache 6000` 由引擎按显存压到 2720 | 槽数不是越多越好，**分布**才是；继续加槽到 3000 无收益 |
| **常驻专家（RAM 副本）** | `--mmap-experts --ram-experts-gb 10` | 去掉后专家全走文件缓存：decode **19.6**（灾难）。这是 kv-grow 的代价，见负面清单 |
| **文本级双草稿** | DFlash2 + `--suffix-draft 4 --lookup-chain 4 --lookup-sizes 4,8 --lookup-max-t 8` | 接受率 60–68%；每窗口成本 20–35 MiB，本例合计约 0.2 GiB，值得 |
| **草稿置信度钉 0.7** | `user_args: ["--draft-conf", "0.7"]` | 本机 DFlash2 在 Qwen4 上会偏离，0.7 把它纠回来：拒绝率明显下降、速度不受影响。0.5 更差且不提速；0.8+ 质量更好但要掉一些速度。**注意**：自动值按“显存估算的槽数”查表（8GB 卡估 ≥7500 槽 → 0.5），与真实 2560–2720 槽不符，必须写进 `user_args` 才不被 `strip_draft_flags` 冲掉 |

### 速度口径（同机器，别跨口径比）

| 组合 | KV | 特殊开关 | decode |
|---|---|---|---:|
| poly IQ2_XXS | q4_0 | `--tail-skip 4 --defer-rank 4` | 59–67 t/s（**拿精度换的，不可用**） |
| poly IQ4_XS + Loop T=3 | q8_0 | 共享 pass KV、12 GB RAM 专家 | 37.0 t/s（输出不稳定，弃） |
| 官方 IQ4_XS | int8 | mmap + reserve 300 + spec 2 | 21.9–24.1 t/s |
| poly IQ4_XS（现行） | q8_0 | ram-experts 6000、无 Loop | 20.1 t/s（411 token 冷启动短跑，仅供参考） |

> 37 → 20 的落差不是回归：前者带 Loop 的多 pass 共享 KV + 12 GB RAM 专家，后者是刚加载完的短跑。
> 要拿准数据必须同口径重跑，别拿这两行下结论。

### 2026-12-07 alesha 线同口径矩阵（IQ3_XXS，greedy，512 输出，唯一 nonce prompt）

| 配置 | 专家槽 | 命中率 | 6.6K 上下文 | 2.5K 上下文 |
|---|---:|---:|---:|---:|
| 原始 fp16 全量 KV（无 kv-resident） | 845 | — | 46.2 | — |
| fp16 + kv-resident 8192 | 3169 | ~46% | 49.0–53.6 | 59.7 |
| fp16 + kv-resident 16384 | 3004 | — | 57.7 | — |
| int8 + kv-resident 4096 | 3299 | — | — | 49.0 |
| kv-grow + 无常驻专家 | 3348 | — | 19.6 | — |
| MTP 草稿头（spec 4） | 1195 | — | — | 36.7（接受 38%） |
| **fp16 + kv-resident 8192 + per-layer** | **2720** | **87%** | **72.8** | **73.2** |
| 同上，reserve 512（75 槽/层） | 3000 | 87% | 72.4 | — |

6.6K 那三行是三次独立加载的复现（72.1 / 73.2 / 72.8），不是单次抖动。

### 填充速度（prefill）从哪来 —— 同 6.6K prompt，512 输出

| KV 存储 | per-layer | 专家槽 | prefill | decode | 结论 |
|---|---|---:|---:|---:|---|
| fp16 | 无 | 3169 | 1304–1314 | 49.0–53.6 | 基线 |
| fp16 | 有 | 2720 | 1328–1359 | 70.9–72.8 | per-layer 对 prefill 只加 ~3%，对 decode +45% |
| **fp8** | 有 | 2840 | **1396** | **74.3** | decode 最高，prefill 与 fp16 同级；仍是 8bit 量化 |
| **int8** | 有 | 2840 | **1957** | 69.1 | prefill 最快（+48%），decode 低 5%；仍是 8bit 量化 |

**prefill 由 KV 存储格式主导，decode 由专家命中率主导，草稿头与 prefill 无关**（草稿只在
decode 的 verify 窗口里跑，prefill 阶段根本不参与）。int8 的 1957 t/s 来自 prompt attention 走
int8 码本路径；fp8 虽然字节数相同，但 prompt attention 走 fp16 tensor core，所以回到 1396。

选型：精度优先 → fp16（1354 / 72.8）；要填充最快且可接受 8bit KV → int8（1957 / 69.1）；
要 decode 最高 → fp8（1396 / 74.3）。三者槽数几乎相同，差别全在 KV 路径。

### 待决项：KV 精度 ↔ 填充速度的两难（2026-12-07 记录，**当前用 fp16**）

三种 KV 存储在同一张卡、同一 prompt（6.6K token）、同一 per-layer 缓存下测出来的实测值：

| KV 存储 | prefill | decode | 显存字节/cell | 精度 | 结论 |
|---|---:|---:|---:|---|---|
| **fp16（现行）** | 1328–1359 | 70.9–72.8 | 2112 B | 无损 | 精度优先的默认档 |
| fp8 | 1396 | **74.3** | 1056 B | E4M3 + 每 64 一个 fp16 scale | decode 最高，但仍是 8bit 量化 |
| int8 | **1957** | 69.1 | 1056 B | INT8 + 每 64 一个 fp16 scale | 填充最快（+48%），decode 低 5% |

- **prefill 归 KV 格式**：int8 的 prompt attention 走 int8 码本路径；fp8 字节数相同但走 fp16 tensor core，所以回到 fp16 档位。
- **decode 归 per-layer 命中率**（三者都是 71 槽/层左右），与 KV 格式弱相关。
- 折算成一次 6.6K 输入的端到端：fp16 约 4.9 s 填充 + 7.0 s 出 512 token；int8 约 3.4 s + 7.4 s。
  **长 prompt / agent 场景 int8 总耗时更短；多轮短对话 fp16 更划算。**
- 决定：**现在用 fp16**（精度不让步）。这条留作以后优化项，等有明确的"填充优先"负载再切 int8 档，
  并把该档当成独立配置（不要在同一份 JSON 里来回改，避免缓存与 profile 互相污染）。



---

## 4. 还能动的（唯一有意义的杠杆）

**alesha 线（当前主线）**：

1. **`--expert-profile-save` / 自适应分层**：profile 现在是静态 `40x256.bin`；开 `--expert-profile-save`
   让其按实际路由重排，178 槽/层以上可能还有空间（当前 68 槽/层已 87% 命中，天花板不远）。
2. **`--kv-resident` 做 6144 / 10240 的细扫**：8192 覆盖 6.6K 上下文刚好够；如果你常用到 12K+，
   16384 那档（57.7）说明回读代价明显，需要按真实上下文长度定点。
3. **`--lookup-long-match 8`**：代码/编辑类 prompt 的 lookup 命中可再抬一档（文本草稿，不占显存）。
4. **`--draft-conf` 手调 0.6/0.7**：槽数变化后自动值在 0.5/0.7 之间跳，可按自己的 prompt 类型定点。

**poly / 精度线**（维持原判断）：

5. **上 Q5_K_M / Q6_K**：这是"真正保质量"的正路，不是调参。代价是权重体积和 RAM 压力，
   要实测槽位与 t/s 的跌幅。
6. **`STRATA_ADAPT_OVERLAP=1`**：官方实测 A4000 类 +5.9%，RTX 5090 Laptop 有 −21% 记录，需本机 A/B。
7. **抬 Windows 页面文件到 24–32 GB**：当前 commit 上限 40.3 GiB、已用 31.2、页面文件仅 9 GB，
   RAM 专家副本最多 5.7 GiB（poly 走自己的池，不受此限；官方 resident/arena 模式受限）。

---

## 5. 负面清单（不要再试）

| 项 | 为什么不行 | 实测 / 报错 |
|---|---|---|
| **IQ2 / IQ3 档跑质量评估** | 精度不够，输出直接崩，评估结论无意义 | 用户明令：不搞低精度跑质量 |
| **Loop（官方 dual-coda / poly MLX T=3）** | 输出不稳定：`</think` 标记错乱、重复、漏行，时好时坏 | 两者张量结构不同（289 张量 147 MB，mixer 覆盖 12–27 全 16 层 + coda 28–39 + rank128 LoRA）vs（36 张量 23.9 MB，mixer 仅 15/19/23/27，零 LoRA，无 coda）→ **不可互换** |
| `--tail-skip` / `--defer-rank` | 拿精度换速度的旁路开关 | 加上后 IQ2 能到 59–67 t/s，但输出质量不能看；用户明令禁止 |
| `--kv q4_0` / `--kv k8v4` | V 降精度 | 需求是"不降精度"，除非明确放宽 |
| `--mtp` + `--mtp-q4 all` | 草稿层实测 2504 MiB（不是文档说的 0.9 GiB），必须 `STRATA_MTP_KEEP=1` 才不被自动关 | 槽 2001→**226**，输出头 397 MiB 被挤到内存，decode **8.3 t/s**（草稿接受 70% 也没用） |
| `--resident-experts` | 页面锁定 RAM 副本，固定多吃约 1.5 GiB 显存，且受 commit 限制 | 槽 561、RAM 6.62 GiB，**13.3 t/s** |
| `--resident-budget-gib 6` + `STRATA_RESIDENT_PIN=0` | 可分页也挡不住显存损失，commit 只剩 4.2 GiB，有崩溃风险 | 槽 807、RAM 5.73 GiB，**11.5 t/s** |
| `--mmap-experts --resident-cpu-experts` | RAM 副本 14.97 GiB > commit 10.55 − 8 GiB headroom | 直接启动失败 |
| 默认 arena（`--ram-keep-gib 4`，去 mmap） | arena 只建到 2.94 GiB，文件层 unbuffered 读，比 OS 缓存还慢 | **12.5–13.7 t/s** |
| 官方 `--kv q8_0` | 官方引擎没这个取值 | exit 2：`must be fp16, int8, fp8, q4_0 or k8v4` |
| 去掉 `--spec` | native IQ pack 强制要求 | exit 2：`it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK` |
| `--prefill-head-alias` | 发布说明写独立优化，实际依赖 MTP | exit 2：`needs --short-read 0`，补上又报 `needs --mtp` |
| `--aux-cpus auto` | 只在 Linux 有效 | 日志：`strata aux cpus: not available on this system` |
| `--ram-experts-mib` / `--stage-ring` / `--threads` / `--tail-skip` 给官方引擎 | 都是 poly 专有，二进制里 0 次出现 | 直接不认 |
| **B 路：给官方引擎补 RAM 专家层** | 等于在闭源二进制上重写内存管理，工作量远超收益 | 放弃 |
| **A 路：把官方 Loop 移植进 poly** | 前置结论（Loop 不稳定）已经否掉了这个目标 | 不做 |
| 后台/命令行起服务 | 会话结束会连带回收，或留下孤儿进程占 6+ GB 显存 | 必须双击 bat |
| `medium` 当 reasoning_effort | Qwen4 模板只认 `xhigh/high/low/off` | HTTP 400 |
| **alesha `--kv-grow`** | 要求 `!resident_cpu_experts`，而 `--ram-experts-gb` 正好置位它 → 与常驻专家互斥；关掉常驻后专家全走文件缓存 | decode **19.6 t/s**（6.6K）。Poly 的 `--vram-pool` 在 Strata 里没有等价物 |
| **MTP 草稿头（alesha，已转 rt）** | 引擎加载吃 **1991 MiB**（不是文档说的 0.9 GiB） | 槽 1195、decode **36.7**、接受率 **38%**。DFlash2 只要 409+170 MiB |
| **双神经草稿（MTP + DFlash2 同挂）** | serve 层 `drafting.py` 强制 one drafter per run；引擎的 `--draft auto` 会两个都加载 | 显存 = 1991 + 579 MiB，8GB 上不可行。现行"双草稿"是 DFlash2 + 文本 lookup，不是两个神经网络 |
| **指望草稿头提 prefill** | 草稿只在 decode 的 verify 窗口里跑，prefill 阶段完全不参与 | 同 6.6K prompt：所有配置的 prefill 差异都能被 KV 存储格式解释（fp16 1304 / fp8 1396 / int8 1957），与草稿开关无关 |
| **拿 int8 KV 换速度** | attention 走非 tensor-core 路径 | 同 prompt：int8 49.0 vs fp16 59.7；省下的 KV 带宽被算力吃掉 |
| **`--vram-reserve-mib` 压到 512 以下** | 0–4 MiB 空闲触发 Windows WDDM 换页 | 3000 槽/4 MiB 空闲只跑 72.4，且 `LOW: requests may stall` |
| **`--expert-cache` 显存吃满（降 reserve 到 300）** | 槽多但 0 MiB 空闲 | 3778 槽 → decode **50.2**（比 3299 槽还慢），命中率抖到 46% |
| **`--prefill auto:2048`（auto 放大到 8192）** | auto 按「32K prompt」规划并挑 8192，不把 verify 窗口 + draft head 算进余量；8 GB 卡装完只剩 324 MiB | 引擎**直接退出**：`prefill: host buffers or events for a chunk of 8192 tokens`，exit 1，服务起不来。实测边界：6144 ✔ / 7168 ✔ / 8192 ✘。6144 与 7168 的 prefill 同为 **1400 tok/s**（6144 已是 fused kernel 门槛，再大只多切 chunk 不加速），故固定 **6144** |

---

## 6. 一句话总结

**质量靠精度（KV 别降），速度靠专家槽的分布而不是数量。**

2026-12-07 的定论：8GB 卡上真正决定 decode 的不是 KV 精度、不是草稿头数量，而是 **GPU 专家命中率**。
默认槽分配策略把大半槽给了位置 0 的专家，`--expert-cache-per-layer` 一开，命中率 46% → 87%，
decode 49 → 72.8（同机同日同 prompt，三次复现）。

下一件值得做的事：`--expert-profile-save` 让分层按真实路由重排，或按真实上下文长度把
`--kv-resident` 定点（6.6K 用 8192 已够，12K 以上需重测）。
