# Qwen4-35B-A3B / 8GB 部署手册 —— 正面清单 · 负面清单 · 结论

日期：2026-12-06（终稿）
机器：RTX 4060 Laptop 8GB（8188 MiB）/ Ryzen 7 8845H 8C16T / 32 GB DDR5 / Windows
模型：`Qwen4-35B-A3B-UD-IQ4_XS`（trunk40 pack），上下文 128K

---

## 0. 结论（先看这四条）

1. **量化精度是第一变量。** Qwen4-35B-A3B 对权重量化极其敏感（HF 讨论区的说法在本机复现）：
   IQ2_XXS 这一档输出不可用，IQ4_XS 是质量可用的下限。想真正保质量只有**往上抬精度**（Q5/Q6/Q8），
   靠 Loop、靠采样参数、靠引擎调优都补不回来。
2. **poly 更快。** 同模型、同 KV 口径下 poly 专家槽更多（2215 vs 2001），且 `--ram-experts-mib`
   是零显存代价的 RAM 专家池 —— 官方引擎没有这一层，只能拿 1.5 GiB 显存换（净亏）。
3. **Loop 至今不能稳定输出。** 官方 `strata_dual_coda_loop_v1` 和 poly 的 MLX T=3 都试过：输出里
   `</think` 标记错乱、重复、漏行，时好时坏。两者张量结构不同、不可互换。→ 停止投入。
4. **所以现行主线 = poly + IQ4_XS + q8_0 KV + 6 GB RAM 专家，无 Loop、无 MTP。**
   官方 0.1.74 那份配置冻结保留作备胎，随时可切。

---

## 1. 主用配置（poly，`llmserver.bat` 指向它）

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

## 2. 备胎配置（官方 0.1.74，冻结不动）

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

## 3. 正面清单（已生效，逐项保留）

| 项 | 做法 | 依据 / 实测 |
|---|---|---|
| RAM 专家池 | poly `--ram-experts-mib 6000` | 纯 RAM 池，**零显存代价**。poly 峰值 31–33 t/s 就来自这个 + 大槽位 + 草稿命中 |
| 专家槽拉满 | `--vram-reserve-mib 300`（默认 700） | 官方 1526 → **1772**（无 Loop 2001）；poly 到 **2215** |
| KV 8bit | poly `--kv q8_0` / 官方 `--kv int8` | Qwen4 下 544 bytes/行。官方引擎不认 `q8_0`，只接受 `fp16,int8,fp8,q4_0,k8v4` |
| 关对话缓存 | `--conversation-cache-min-free-mib 0`（官方另加 `--conversation-cache-mib 0`） | 禁掉误释放引擎缓冲的路径（`illegal memory access` 的来源之一） |
| 关近似 | env 三个 `=0` | 修掉路由/预填的近似算法，算错就掉质量 |
| 线程/流水 | poly `--threads 8 --stage-ring 1` | 8845H 是 8 物理核，超线程不帮忙 |
| 不挂 Loop | 去掉 `--loop-adapter/passes/coda`、`--q4-loop-*` | 质量不稳定（见结论 3）；且让出 229 个专家槽 |
| 不挂 MTP | 不传 `--mtp` | 草稿层实测 2504 MiB，槽位 2001→226 |
| 采样单一来源 | 只在服务端 JSON 配 | 客户端全 null，避免 llmchat/agent 两处各配一套互相打架 |

### 速度口径（同机器，别跨口径比）

| 组合 | KV | 特殊开关 | decode |
|---|---|---|---:|
| poly IQ2_XXS | q4_0 | `--tail-skip 4 --defer-rank 4` | 59–67 t/s（**拿精度换的，不可用**） |
| poly IQ4_XS + Loop T=3 | q8_0 | 共享 pass KV、12 GB RAM 专家 | 37.0 t/s（输出不稳定，弃） |
| 官方 IQ4_XS | int8 | mmap + reserve 300 + spec 2 | 21.9–24.1 t/s |
| poly IQ4_XS（现行） | q8_0 | ram-experts 6000、无 Loop | 20.1 t/s（411 token 冷启动短跑，仅供参考） |

> 37 → 20 的落差不是回归：前者带 Loop 的多 pass 共享 KV + 12 GB RAM 专家，后者是刚加载完的短跑。
> 要拿准数据必须同口径重跑，别拿这两行下结论。

---

## 4. 还能动的（唯一有意义的杠杆：抬精度）

1. **上 Q5_K_M / Q6_K**：这是"真正保质量"的正路，不是调参。代价是权重体积和 RAM 压力，
   要实测槽位与 t/s 的跌幅。IQ4_XS→Q5 的体积涨幅若超过 RAM 池余量，就先落 `--ram-experts-mib` 再谈速度。
2. **`STRATA_ADAPT_OVERLAP=1`**：官方实测 A4000 类 +5.9%，RTX 5090 Laptop 有 −21% 记录，需本机 A/B。
3. **`--lookup-max-t` 提到 12–16**（仅官方引擎）：代码类草稿命中会升，每个窗口 +20–35 MiB 显存。
4. **抬 Windows 页面文件到 24–32 GB**：当前 commit 上限 40.3 GiB、已用 31.2、页面文件仅 9 GB，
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

---

## 6. 一句话总结

**质量靠精度，速度靠 poly 的 RAM 专家池，Loop 和 MTP 都是负收益。**
下一件值得做的事只有一件：把权重精度往上抬一档，然后重测槽位和 t/s。
