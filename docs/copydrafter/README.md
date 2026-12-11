# Copy-paste drafter — 证据与配置

2026-12-11 实测，RTX 4060 Laptop 8 GB / 32 GB RAM，Qwen4-35B-A3B IQ3_XXS。

## 证据（本目录三张图）

| 文件 | 内容 |
|---|---|
| `300k-ctx-247k-decode-111.png` | 247,855 tok（307200 的 80%），prefill 650.5 t/s，decode **111.5 t/s**，`slot saved 250383 tok / 5583 MB` |
| `300k-decode-111-hit-71pct.png` | 同一轮 decode 逐段 120→112 t/s，`done: 2529 tokens in 27 s`，**GPU expert cache 71.6% hit** |
| `chess-300k-render.png` | 同一配置下生成的象棋棋盘 HTML，布局完整、可渲染 |

结论：300K 上下文实跑 247K、decode 111.5 t/s、专家命中 71.6%，没有 stall、没有 OOM。
300K 配置完全撑住。

## 这次改了什么

1. **验证窗口**：`WIN_MAX_T 64→16`（回退）。WIN64 让 `kVerifyMaxT=64`，每个窗口的 per-row buffer ×4，
   free VRAM 从 ~400 掉到 266 MiB，卡死 prefill super-chunk（需 464+96 MiB）。16 足够，也够跑 lookup 16。
2. **lookup 窗口**：`--lookup-max-t 8→16`，`--lookup-sizes 4,8,12,16`。
   这是 copy 加速的决定性杠杆：真实代码编辑 edit 128.9 → 200.3 t/s。
3. **匹配长度**：按 qwen27b 实战（`ngram_n_match/min/max=24`）设 24-gram。
   匹配长度（host 侧，不占显存）与验证窗口是**两个独立维度**，之前把 max_match 设 128 是错的方向。
4. **KV**：`--kv fp16 --kv-resident 4096`（流式）。int8 KV 实测 decode 慢一倍（反量化开销），证伪；
   `--kv-grow` 在 Windows 不生效（VMM 不支持）。
5. **env 开关**（`features.ini` 注册，代码在 `engine/src/spec/{suffix_drafter,draft_policy}.cpp`）：
   `QWEN4_SUFFIX_WAYS=16 / MIN_MATCH=24 / MAX_MATCH=24 / DRAFT_BUCKETS=0`。
   不设 env 即上游行为，可随时回退。

## 两份配置

| 文件 | 上下文 | 用途 |
|---|---|---|
| `llmserver.json` | 307200（300K） | 主力，247K 实测 111.5 t/s |
| `llmserver512k.json` | 524288（512K） | 长上下文；参数与 300K 同一套优化 |

两份只差 `--max-context`，其余（KV/窗口/24-gram/专家）一致。

## 实测数据（chess.html，259 行 / 3646 tok，temperature 0）

| 配置 | fresh | edit | 加速 |
|---|---:|---:|---:|
| lookup 8 / kv 8192 | 90.6 | 128.9 | 1.42× |
| lookup 12 / kv 8192 | 85.7 | 182.3 | 2.13× |
| **lookup 16 / kv 4096（定稿）** | **91.8** | **200.3** | **2.18×** |
| int8 KV | 37.5 | 80.7 | 崩（反量化） |

## 边界

200 t/s 接近这张 8 GB 卡跑 35B MoE 的上限：专家 11.3 GB，GPU 只能装 ~3 GB，其余靠 10.9 GB RAM + PCIe。
Dense 27B 能到几百是因为全驻显存、零 PCIe，不可直接类比。
