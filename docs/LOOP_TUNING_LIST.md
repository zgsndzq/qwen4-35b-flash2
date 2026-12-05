# Qwen4 Loop 优化清单（正 / 负面）

最后更新：2026-12-05 18:25。**改之前先看这张表**，每条都标了「技术 / 参数 / 改在哪 / 实测值」。
硬件：RTX 4060 Laptop 8GB（标称 8188，**实际可用 7188**，Windows/WDDM 占 ~1GB）、31.3GB RAM。

---

## 0. 度量口径（先统一，否则数字对不上）

| 事实 | 值 | 说明 |
|---|---|---|
| 标称显存 | 8188 MiB | `nvidia-smi` 的 total，**不能用来做预算** |
| 实际可用 | **7188 MiB** | 引擎日志 `dxgi=…/7188`；差值是 Windows/WDDM |
| 引擎自动留的余量 | ~1024 MiB | sizing 后的 `1024 MiB left`，压 `--vram-reserve-mib` 改不动 |
| 速度口径 | `predicted_per_second` | **不含 prefill**；含思考 token。客户端看到的慢常是思考 token 被算进去 |

---

## 1. Loop 实现层（我们自研，上游没有）

| 技术 | 参数 / 位置 | 实测 |
|---|---|---|
| 桥接 kernel 搬上 GPU | `engine/src/poly/qwen4_loop.cu`：每桥 3 个 kernel（grouped RMSNorm → rank128 投影 → in-place 更新），全跑层流 | 4K 下 **23 → 44 tok/s**（对照 host 桥接 `--no-q4-loop-gpu`） |
| 桥接按 token 批量 | kernel 网格改 `dim3(stream, token)`、带 row stride；`q4loop_dev_rows()` 按 `rows` 分配 | 修掉“prompt 只处理第 1 个 token”（长 prompt 直接崩质量） |
| 三处数学对齐参考实现 | `qwen4_loop.hpp/.cu`：anchor = prelude 输出；投影用**未缩放** `norm_s`；`delta_rms_match` + `tanh(gm)` | 修掉复读（"Expl Expl…"） |
| 共享一套 KV/状态 | `--no-q4-loop-pass-kv` | 对齐官方 `q4lite/q4_loop.cu`；常驻专家 2090 → 4123 |
| Loop 下关 graph | `--q4-loop-nograph`（引擎侧也强制） | graph 重放会焊死 pass 0 指针；官方同样 `graphs=false` |
| prompt 分块 | 引擎内 `kLoopBatchRows=128`（`qwen4.cpp`） | 桥接 scratch 按 128 token 分配，约 25 MiB |

---

## 2. 显存与专家调度（本轮最大收益来源）

| 技术 | 参数 | 实测 |
|---|---|---|
| **专家常驻 RAM**（我们独创那条） | `--ram-experts-mib 12000` | 2400-token 长生成 **30.2 → 39.8 tok/s（+32%）**；默认只自动钉 ~1549 MiB，13.4 GiB 专家大半走文件缓存 |
| 静态 VRAM 专家缓存 | `--expert-swaps 0` | 修掉 `router: illegal memory access`（7/7 发全对）；`--expert-swaps 2` 不崩但会算错（5 发 2 错） |
| 压低预留 | `--vram-reserve-mib 300`（原 512） | 专家缓存多 ~500 个 |
| 分阶段换入 | `--stage-ring 1` | 与静态缓存配合稳定，prefill 更顺 |
| 关闭全部近似 | `--tail-skip 0`、`--defer-rank 0`、`STRATA_ROUTE_TAIL_SKIP=0`、`STRATA_ROUTE_PRIOR=0`、`STRATA_PREFILL_CPU_SHARE=0` | 修掉算错（A 报 123、C 报 65） |
| mmap 专家（RAM 装不下时常开） | `--mmap-experts` | q4lite 时代必需：16.25 GiB 常驻 + 13 GiB pinned 会报 `embedding buffer failed` |
| IQ2 的 down kernel | `engine/src/kernels/cuda/iq_kernels.cu` 的 `STRATA_D_FMTS` 加 `X(16) X(17) X(22) X(29)` | 上游不含 IQ2_XXS，本机补丁；IQ2 实测 prefill 769.7 / decode 34.9 |

---

## 3. KV / 上下文

| 技术 | 参数 | 实测 |
|---|---|---|
| KV 8bit | `--kv q8_0` | 同题 600 token：27 → 37 tok/s（对 q4_0），专家 3767 → 4123 |
| 共享 KV（Loop） | `--no-q4-loop-pass-kv` | 专家翻倍，见上 |
| 上下文大小 | `--max-context` | **对显存无影响**：32768 与 131072 实测都是 6889 MiB / 专家 4123（KV 按需 map） |
| 128K 上限 | `131072` | 生产值；真正吃显存的是长会话本身，不是预留 |

---

## 4. 采样 / 请求

| 技术 | 参数 | 实测 |
|---|---|---|
| 投机草稿（内置 lookup） | 默认开，上限 `--window 8` | `--window 1` **-15%**（证明内置猜测在赚钱） |
| 关思考再测速 | 请求带 `chat_template_kwargs {"enable_thinking": false}` | 思考 token 也计入 tok/s，读数会看起来只有一半 |
| 丢专家换速度（有损，未采用） | `--route-top 6` + `STRATA_ROUTE_TAIL_RENORM=1` | Inkling 上 +7.3%，但丢排名 7–8 专家，与 tail-skip 同类，**不要** |

---

## 5. 负面清单（试过无效或倒退，别再碰）

| 做法 | 结果 |
|---|---|
| `--ram-experts-mib -1` | 无收益（11-29 记录）；必须**显式给数字** |
| `--vram-reserve-mib 256` / `128` | 专家数与速度都不变，白降安全性 |
| `--max-context 16384` / `32768` | 不腾显存（KV 按需映射） |
| `--threads 16` | 无收益 |
| `--cache-bias 0.5` | +1 tok/s 但掉质量 |
| `--kv fp8` | 噪声内 |
| `--lookup 0` | 净损失 |
| per-pass KV 三套槽 | 专家腰斩 2090、命中率 18%（已由 `--no-q4-loop-pass-kv` 取代） |
| CUDA graph | 稳态只 +1.4%（43.1 → 43.7）；Loop 下必须关 |
| `--tail-skip N` / `--defer-rank N` | 拿精度换速度，直接算错 |
| 按标称 8188 做预算 | 必踩线换页（WDDM 已占 1GB） |
| `-cmoe` / `-ncmoe` 按张量切（llama.cpp 时代） | scratch 涨到 5–6 GiB、decode 掉到 13 t/s；**按层切才对**（`-ot "blk\.(1[89]\|2[0-3])\..*=CPU"`，scratch 980 MiB、25 t/s） |
| `-fit on`（llama.cpp） | 腾出显存但首请求崩 |

---

## 6. 生产配置速查（2026-12-05）

`llmserver-qwen4-poly-iq2-loop.json` → 18080

```
模型   E:/qwen-models/Qwen4-35B-A3B-UD-IQ2_XXS/...-00001-of-00002.gguf
引擎   E:/qwen27b-strata/engine-loop/strata-poly.exe（CUDA13 自编，源码 E:/polystrata-src @ df2c3ff3）
适配器 E:/qwen-models/Qwen4-35B-A3B-Loop-t3/loop_adapter_t3_mlx.safetensors（22.8MB，sha256 c589e2b9…）
args   --max-context 131072 --kv q8_0 --vram-pool --vram-reserve-mib 300 --threads 8
       --stage-ring 1 --expert-swaps 0 --ram-experts-mib 12000
       --q4-loop-adapter … --q4-loop-passes 3 --q4-loop-nograph --no-q4-loop-pass-kv
env    STRATA_ROUTE_TAIL_SKIP=0 STRATA_ROUTE_PRIOR=0 STRATA_PREFILL_CPU_SHARE=0
```

现状：显存 6889/7188 MiB，常驻专家 4254 + RAM 12 GiB，短问答 30–40 tok/s，**2400-token 长生成 39.8 tok/s**。
对照：同配置 IQ4_XS 只有 15 tok/s（20GB 权重塞 8GB，专家必然走 RAM/文件）。
