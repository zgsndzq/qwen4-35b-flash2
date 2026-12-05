# Loop 调优清单（正 / 负面）— 2026-12-05

一条一条都是实测过的，改之前先看这张表，别再重蹈覆辙。
基准：RTX 4060 Laptop 8GB（标称 8188，**实际可用 7188**，Windows/WDDM 占 ~1GB，改不回来）、
31.3GB RAM、Qwen4-35B-A3B UD-IQ2_XXS + Loop T=3。

## 正面：有效，已进生产配置

| 技术 | 参数 / 位置 | 效果 |
|---|---|---|
| 桥接搬到 GPU | `qwen4_loop.cpp/.cu`：每桥 3 个 kernel，跑在层流上 | 23 → 44 tok/s（4K，对照 host 桥接），省掉每桥 ~1ms 的 D2H/H2D |
| 共享一套 KV/状态 | `--no-q4-loop-pass-kv` | 对齐官方 `q4lite/q4_loop.cu`；常驻专家 2090 → 4123 |
| 静态专家缓存 | `--expert-swaps 0` | 修掉 `router: illegal memory access`（连续 7 发不崩、全对）；动态换入 `--expert-swaps 2` 会算错 |
| KV 缓存 8bit | `--kv q8_0` | 同题 600 token：27 → 37 tok/s，专家 3767 → 4123 |
| 压低显存预留 | `--vram-reserve-mib 300`（原 512） | 专家缓存多 ~500 个 |
| 分阶段换入 | `--stage-ring 1` | 与静态缓存配合稳定 |
| 关掉所有近似 | `--tail-skip 0`、`--defer-rank 0`、`STRATA_ROUTE_PRIOR=0`、`STRATA_PREFILL_CPU_SHARE=0` | 修掉“算错”（A 报 123、C 报 65） |
| **专家常驻 RAM** | `--ram-experts-mib 12000`（默认自动只钉 ~1.5 GiB） | 2400-token 长生成 **30.2 → 39.8 tok/s（+32%）**；剩下的才走文件缓存 |
| 按行批量过桥 | `qwen4_loop.cu` 的 `(token, stream)` 网格 | prompt 里除第 1 个 token 外都不注入的 bug，长 prompt 直接崩质量 |
| 三处数学修正 | anchor=prelude 输出；投影用未缩放 `ns`；`delta_rms_match` + `tanh(gm)` | 修掉复读 |

## 负面：试过无效或倒退，别再碰

| 做法 | 结果 |
|---|---|
| `--ram-experts-mib -1` | 无收益（11-29 记录）；**显式给 12000 才有用**，不要用 -1 |
| `--vram-reserve-mib 256`（甚至 128） | 专家数不变、速度不变，白降安全性 |
| `--max-context 16384` / `32768` | KV 按需映射，**不腾显存**（实测专家仍 4123、占用仍 6889 MiB） |
| `--threads 16` | 无收益 |
| per-pass KV 三套槽 | 吃显存，专家腰斩到 2090，命中率掉到 18% |
| CUDA graph | 稳态只 +1.4%（43.1 → 43.7）；Loop 下必须关（官方也是 `graphs = false`） |
| `--tail-skip N` / `--defer-rank N` | 拿精度换速度，直接算错 |
| 按 nvidia-smi 标称 8188 算预算 | 实际可用 7188，按标称算必然踩线换页 |

## 现状速查

- 生产：`llmserver-qwen4-poly-iq2-loop.json`，T=3、128K、`--kv q8_0`、`--vram-reserve-mib 300`、`--expert-swaps 0`、`--stage-ring 1`、`--no-q4-loop-pass-kv`、`--q4-loop-nograph`，env 四个近似全 0
- 显存 6889/7188 MiB，常驻专家 4123–4254
- 速度：短问答 30–40 tok/s；2400 token 长生成 30.2 tok/s（草稿接受 464/742）
- IQ4_XS 同配置只有 15 tok/s：20GB 权重塞 8GB，大部分专家走 RAM/文件，是硬墙
