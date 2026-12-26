<p align="center"><b>Qwen4-35B-A3B Flash2</b><br>
<sub>35B MoE · <b>300K context</b> · <b>8 GB of laptop VRAM</b> · <b>153 tok/s</b> chat (3s peak <b>218</b>) · <b>~300 tok/s</b> code edits · <b>3-way parallel</b></sub></p>

## 🚀 火箭速度，不接受反驳

<p align="center"><b>一台 8 GB 显存的笔记本，35B MoE，非思考模式裸跑——<br>
均值 <u>153.1 tok/s</u>，3 秒峰值 <u>217.7 tok/s</u>，专家缓存命中 94.8%。</b><br>
<sub>没有云、没有多卡、没有量子力学，就是把「GPU 等专家 + CPU 算 miss 专家」这两个占窗口 75% 的环节
直接砍掉一半：低扇出 miss 专家剪枝（<code>STRATA_EXP_MISS_PRUNE</code>）+ 专家供给全链路调优。
每个环节耗时趋近 0，速度就趋近无限——我们只是把这句话变成了 <code>strata</code> 日志。</sub></p>

![非思考模式实测：均值 153.1 tok/s，3s 峰值 217.7 tok/s，专家命中 94.8%](docs/copydrafter/nonthink-153toks-peak218.png)

> 技术细节、正负面清单、逐项实测数据：**[docs/EXPERT-SPEED-REPORT.md](docs/EXPERT-SPEED-REPORT.md)**

## Try it in 3 steps (Windows, NVIDIA 8 GB+)

1. **Download** the weights from Hugging Face (see model cards below) into `models/`
2. **Grab the latest Windows zip** from [Releases](https://github.com/zgsndzq/qwen4-35b-flash2/releases) — engine, CUDA DLLs, server and configs included, no build needed
3. **Double-click `runtime\llmserver.bat`** — OpenAI-compatible API at `http://127.0.0.1:18080/v1` (works with OpenWebUI / any OpenAI client out of the box)

Weights (SuperLogic on HF): [Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) · [MTP variant](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-GGUF-Flash2) · [Swift](https://huggingface.co/SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF) · [abliterated](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF)

A tuned build of the latest [Strata](https://github.com/saatvik-viniak/Strata)
**v0.2.44** engine for **Qwen4-35B-A3B (GSQ-RCO IQ3_XXS, trunk-40)**: a 35B MoE
model, 300K context, 8 GB of VRAM, a copy-paste drafter that reads code straight
out of your context, and a **parallel launcher** that runs 3 concurrent optimal
solutions on one laptop.

Synced and merged with upstream Strata **v0.2.44** (feature-preserving merge),
then pushed further with expert-cache / lookup-window / non-thinking tuning:
fresh generation now hits **~153 tok/s** (153.1 tok/s measured, 217.7 tok/s 3s
peak), and code edits on context the model already saw climb to a terrifying
**~300 tok/s** (262.0 tok/s average, **299.0 tok/s** 3s peak). A new
`runtime\llmserver-parallel.bat` entry point exposes `"parallel": 3` so three
agents can share one engine process and one 8 GB GPU — a local multi-agent cluster.

**300K context is not a spec sheet number here — it is measured.** 247,855 tokens
in context, decode still **111.5 tok/s**, GPU expert cache 71.6% hit. When the model
edits code it already saw, the suffix drafter takes over and the same GPU now runs
**~300 tok/s**.

![247,855 of 307,200 tokens at 111.5 tok/s](docs/copydrafter/300k-ctx-247k-decode-111.png)

## Parallel entry point — local multi-agent cluster

| Entry | Config | Parallelism | Best for |
| --- | --- | --- | --- |
| `runtime\llmserver.bat` | `runtime\llmserver.json` | `1` | **Max single-request speed**: ~153 tok/s fresh (218 peak) / ~300 tok/s edits |
| `runtime\llmserver-parallel.bat` | `runtime\llmserver-parallel.json` | `3` | **3 concurrent optimal solutions** on one GPU: local multi-agent cluster |

`llmserver-parallel.bat` starts one server with `"parallel": 3`, keeping the tuned
expert cache (`--expert-cache 6144 --expert-cache-per-layer`, 12 GiB RAM experts),
DFlash2 + wide lookup chain, `k8v4` KV and 131072 context. Point three agents,
IDE clients or worker scripts at `http://127.0.0.1:18080/v1` — they share the same
weights, expert cache and KV pool without a second GPU or a second copy of the
model. `runtime\test-parallel.bat` fans out 4 requests (separate file + tab per
answer) to exercise the parallel path.

## Four model cards, four configs

The engine ships ready-made configs and launchers. Paths below are relative to
`runtime\`; the main launchers live there directly, diagnostic and alternate
profiles live in `runtime\more\`. They cover three weight sets (Qwen4-35B-A3B,
an engine-ready build of UkisAI's Swift, and an engine-ready build of an
abliterated Qwen4) and two drafters (DFlash2 and the model's own MTP head):

| Bat | Config | Weights | Drafter | HF model card |
| --- | --- | --- | --- | --- |
| `llmserver.bat` | `llmserver.json` | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-mtp.bat` | `llmserver-mtp.json` | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **MTP** (built into shard 1) | [SuperLogic/Qwen4-35B-A3B-GGUF-Flash2](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-GGUF-Flash2) |
| `llmserver-swift.bat` | `llmserver-swift.json` | UkisAI **Swift**-Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | [SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-abliterated.bat` | `llmserver-abliterated.json` | **abliterated** Qwen4-35B-A3B (SC117), GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF) |

All listen on `http://127.0.0.1:18080/v1` — run one at a time, or use
`llmserver-parallel.bat` for 3 concurrent requests in a single process, or change
`port` in the config to run separate launchers side by side.

`llmserver.bat` and `llmserver-mtp.bat` load the same Qwen4 weights and differ
only in the drafter: DFlash2 is a separate small model, MTP is the draft head
already inside shard 1. `llmserver-swift.bat` swaps the base weights for Swift
(a reasoning-efficient finetune of Qwen4-35B-A3B: 54.2% fewer thinking tokens,
higher benchmark scores) and reuses the same DFlash2 drafter and PLE table.
`llmserver-abliterated.bat` swaps in SC117's abliterated Qwen4 weights and
reuses the same drafter and PLE table too.

**Speed is identical across the two Qwen4 configs** (same weights, same tuning;
the drafter choice moves code-edit throughput, not the chat envelope). **Swift
keeps the same engine tuning**; its own thinking-token savings stack on top. The
**abliterated build** is the same engine tuning on different weights — it runs
at the same envelope, and its existence is the point: **the acceleration
integration is model-agnostic**, the same pipeline carries Qwen4, Swift and an
abliterated build without touching the engine.

### ⚠️ About the abliterated build

The abliterated weights are **SC117's** ([SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF), Apache-2.0). **We only added acceleration integration** — we did not abliterate, fine-tune or otherwise alter them; every weight is theirs. That model is **abliterated**: its safety alignment is substantially reduced and it will comply with requests the original Qwen4-35B-A3B would refuse.

- Released **strictly for legitimate research**: interpretability, AI-safety and refusal-mechanism study, red teaming, and robustness evaluation.
- **You assume full responsibility** for use and for everything it generates. Add your own safety, moderation and abuse-prevention layers before any deployment.
- Use must comply with the Apache License 2.0 inherited from the base model, and with all applicable law.
- The uploaders accept **no liability** for misuse. Its outputs do **not** reflect the views of the uploaders, SC117, or the Qwen team.

## The numbers

| What | Speed | Where |
| --- | --- | --- |
| **Prefill** | **1,300+ tok/s** | short prompts; 650 tok/s on a 247K prompt |
| **Chat / fresh generation** | **~153 tok/s** | 3,610 tokens / 30.57 s = **153.1 tok/s** (3s peak 217.7) |
| **Code edits (copy-paste)** | **~300 tok/s** | 3,208 tokens / 12.25 s = **262.0 tok/s** average, **299.0 tok/s** 3s peak; 98.6% draft acceptance |
| **300K context** | **runs, 111.5 tok/s** | 247,855 tok live (80% of 307,200) |
| **512K context** | available | `runtime\more\llmserver512k.json`, same tuning |
| **Concurrency** | **3 parallel** | `llmserver-parallel.bat`, one process on one 8 GB GPU |
| **Baseline ladder (decode)** | **13 → 65 → 120/300 tok/s** | same weights, see below |

### Baseline ladder

Two diagnostic profiles ship beside the tuned ones (in `runtime\more\`). Both use the same Qwen4 weights and neither loads DFlash2/MTP, so the gap is the acceleration stack, not a different model:

| Profile | Config | What it adds | Decode |
| --- | --- | --- | --- |
| Upstream plain | `llmserver-base.json` / `llmserver-base.bat` (`:18090`) | minimal upstream-style args; native pack's `--spec 2 --prefill 2048`; `--mmap-experts`, no RAM copy | **13–15 tok/s** (830 VRAM expert slots, 0.67 GiB, 9.4% hit) |
| 8 GB-adapted, no drafter | `llmserver-normal.json` / `llmserver-normal.bat` (`:18091`) | + `--kv-resident 4096`, `--expert-cache 6000 --expert-cache-per-layer`, `--ram-experts-gb 12`, `--vram-reserve-mib 900` | **65 tok/s** (64.6–66.2 measured, 2760 slots, 3.04 GiB, 85% hit) |
| Full tuning | `llmserver.json` | + the copy-drafter / non-thinking stack listed below | **~153 tok/s chat / ~300 tok/s code edits** |

The 13 → 65 jump is memory residency; the 65 → 120/300 jump is the draft/window tuning already documented below. No new mechanism is hiding in the tuned profile.

![2,529 tokens at 111.5 tok/s, expert cache 71.6% hit](docs/copydrafter/300k-decode-111-hit-71pct.png)

| Spec | Value |
| --- | --- |
| GPU | RTX 4060 Laptop **8,188 MiB** (sm_89), driver 621.47 |
| CPU / RAM | Ryzen 7 8845H / **32 GB** DDR5 |
| OS | Windows 11 (WDDM) |
| Model | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 pack |
| Context | **307,200 tokens** (300K), K/V fp16, 4096 cells in VRAM + 2.5 GiB pinned |

The chess board below was generated in the same 300K profile, 247K tokens deep —
proof the context is real and the output is not degraded:

![Chinese chess board generated at 300K context](docs/copydrafter/chess-300k-render.png)

## What made it fast

| # | Change | Flag | Effect |
| --- | --- | --- | --- |
| 1 | **Verify window back to 16** | `WIN_MAX_T 64→16` | WIN64 multiplied each window's per-row buffers by 4 and starved the prefill super-chunk (266 MiB free, needs 560). 16 restores the headroom |
| 2 | **Wider lookup window** | `--lookup-max-t 16 --lookup-sizes 4,8,12,16` | The single biggest lever: real code edits **128.9 → 200.3 tok/s** |
| 3 | **24-gram match** | `QWEN4_SUFFIX_MIN/MAX_MATCH=24` | Match length and verify width are independent; 24 from the qwen27b practice, host-side, costs no VRAM |
| 4 | **fp16 K/V, 4096 cells resident** | `--kv-resident 4096` | The rest streams from pinned RAM; frees VRAM for expert slots |
| 5 | **Per-layer expert slots** | `--expert-cache-per-layer` | Hit rate **46% → 82%** |
| 6 | **All experts in RAM** | `--ram-experts-gb 12` | 11.3 GiB covered → **0 file reads** on a request |
| 7 | **~900 MiB VRAM kept free** | `--vram-reserve-mib 900` | 0 MiB free makes WDDM page; spare VRAM beats spare slots |
| 8 | **Synced / merged Strata v0.2.44** | upstream-niko `v0.2.44` feature-preserving merge | Latest engine + serve fixes, with our feature gates intact |
| 9 | **Skip DFlash2 on exact matches** | `STRATA_DF2_LOOKUP_SKIP=6` | ≥6-token matches skip DFlash2 drafting and the first-token veto |
| 10 | **Adaptive overlap** | `STRATA_ADAPT_LAG=1`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1` | Window time **32.7 → 25.8 ms**, hit rate up to 91.9% |
| 11 | **Direct PLE I/O** | `--ple-io direct --ple-row-cache 2097152 --ple-inflight 512` | Async I/O + keepalive eliminates the 21 GiB n-gram table's page-fault stutter |
| 12 | **Non-thinking + copy-friendly sampling** | `reasoning_effort: "off"`, `presence_penalty: 0.0`, `--conversation-cache-mib 0` | Removes thinking overhead and stops penalty / SSD parking from killing copy-drafter acceptance — the leap to **~300 tok/s** on edits |

### v0.2.44.1 (2026-12-26) — expert-path update

- **Prefill 1651.1 tok/s** (51,944 tokens at 117,770-token context, 89% of 131K); decode **85.6 tok/s** (523 tokens), expert cache **94.5% hit**.
- **Context-aware speed**: with in-context code, **253.0 tok/s avg / 274.7 tok/s 3s peak**; fresh no-context generation ~**150 tok/s** avg.
- **Two new expert switches** (runtime env, no rebuild): `STRATA_EXP_MISS_PRUNE=1` + `RANK=0` skips low-fanout CPU misses, `STRATA_IQ512_FUSED_MAX=3` fuses Zen4 2–3-token IQ3 GU. CPU experts **31.06 → 10.22 ms/window**, total window **67.61 → 48.04 ms**.

> **The speed**: **262 tok/s avg / 299 tok/s 3s peak** on consecutive code edits (98.6% draft acceptance); **253.0 tok/s avg / 274.7 tok/s 3s peak** with in-context code; **1651 tok/s prefill** at 117,770-token context; expert cache **94.5–100% hit** — a 35B MoE on an 8 GB laptop GPU, 3 concurrent slots alongside.

Dead ends, measured: **int8 K/V** runs decode **2× slower** (dequant on every step,
37.5 vs 91.8 tok/s); **`--kv-grow`** is off on Windows (no VMM); a 128K profile with
`--prefill auto` picks 8192-token chunks and dies in
`prefill: host buffers or events`.

## How to use the release

The zip carries the compiled engine, the CUDA runtime DLLs, the server and the
terminal chat client. No CUDA toolkit, no MSVC, no engine build.

1. **Unzip** it anywhere you can write.
2. **Get the weights** — into `models\`:

   ```bat
   hf download SuperLogic/Qwen4-35B-A3B-GGUF-Flash2 --local-dir models ^
     --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf" ^
               "mmproj-BF16.gguf" ^
               "packs/*" ^
               "dflash2/dflash2-q4_0-sel4.pack" ^
               "dflash2/expert-profile-40x256.bin" ^
               "standard/*00002-of-00002.gguf"
   ```

   The shipped config already points at exactly that layout — nothing to edit.

3. **Install the Python side** — Python 3.12+ (3.14.3 tested):

   ```bat
   pip install -r llmchat\requirements.txt
   ```

4. **Run** — double-click `runtime\llmserver.bat` for max single-request speed, or
   `runtime\llmserver-parallel.bat` for 3 concurrent agents; then
   `llmchat\llmchat.bat` to chat.
   The server answers on `http://127.0.0.1:18080/v1` (OpenAI) and `/v1/messages`
   (Anthropic); `http://127.0.0.1:18080/` opens a browser chat. The first start
   fills the expert cache (~3 GiB) and is slow for a minute or two — normal.

## The config

`runtime\llmserver.json` (single-request extreme profile) references
`llmserver-model.json` for model paths and `llmserver-features.json` for runtime
feature gates:

```json
{
  "parallel": 1,
  "reasoning_effort": "off",
  "sampling": { "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0 },
  "user_args": ["--draft-conf", "0.35", "--spec", "16", "--mtp-max-t", "16", "--lookup-max-t", "16"],
  "args": [
    "--ple-io", "direct", "--ple-row-cache", "2097152", "--ple-inflight", "512",
    "--kv", "k8v4", "--kv-resident", "16384", "--max-context", "131072",
    "--vram-reserve-mib", "850", "--expert-cache", "6144", "--expert-cache-per-layer",
    "--mmap-experts", "--ram-experts-gb", "12", "--prefill", "auto:2048",
    "--conversation-cache-mib", "0", "--lookup-chain", "6", "--lookup-sizes", "4,8,12,16", "--vision"
  ]
}
```

Key gates in `runtime\llmserver-features.json`:
`STRATA_DF2_LOOKUP_SKIP=6`, `STRATA_ADAPT_LAG=1`, `STRATA_ADAPT_OVERLAP=1`,
`STRATA_ADAPT_OVERLAP_RESIDENT=1`, `QWEN4_SUFFIX_MIN_MATCH=4`,
`QWEN4_SUFFIX_MAX_MATCH=24`, `STRATA_RESIDENT_PIN=0`, `STRATA_SM89_PERF=1`.

`runtime\llmserver-parallel.json` uses the same engine and expert cache with
`"parallel": 3`, `"reasoning_effort": "low"`, `--kv-resident 4096`, and a 2048 MiB
conversation cache so three agents share warm context. `runtime\more\llmserver512k.json`
is the 512K-context variant.

## Requirements

| | Need |
| --- | --- |
| GPU | NVIDIA, 8 GB VRAM or more (sm_89); driver 621.47 tested |
| RAM | 32 GB — K/V + 12 GiB experts + page cache (shared across 3 parallel agents) |
| OS / Python | Windows 10/11; Python 3.12+ (`llmchat\requirements.txt`) |
| CUDA | nothing to install — the CUDA 12 runtime DLLs ship in `engine\` |
| Disk | ~30 GB of model assets |

## The honest ceiling

~153 tok/s (3s peak 218) is what an 8 GB card now does on fresh 35B MoE generation: the
experts are 11.3 GB, the GPU holds ~3 GB, and the remaining 10.9 GB lives in RAM
over PCIe. The **~300 tok/s** edit number is not a denser model — it is the suffix
copy-drafter accepting **98.6%** of proposals (14.94 tokens/window) on code already
in context, so most tokens never need a full expert pass. A dense 27B reaches
several hundred tok/s because it fits entirely on the card — not a fair comparison.
Everything above is what this hardware actually measured.

## License

The code in this repository is **MIT + NO CLAUDE (MITNC-1.0)** — see [LICENSE](LICENSE).
MIT-style permissions for everyone except the Excluded Parties defined in Section 2.
The model weights keep their own upstream licenses (see the model cards above).

---

## 中文

**Qwen4-35B-A3B Flash2** —— 35B MoE 模型，**300K 上下文**，**8GB 笔记本显存**，
**普通生成 153 tok/s**，**代码编辑近 300 tok/s**，**本地 3 并发**。基于同步合并最新
[Strata](https://github.com/saatvik-viniak/Strata) **v0.2.44** 引擎调优。

已与上游 Strata **v0.2.44** 同步合并（保留全部自有 feature gate），再叠加专家缓存、
lookup 窗口与非思考调优：全新生成推到 **~153 tok/s**（实测 153.1 tok/s，3s 峰值 217.7），对上下文里
已出现过的代码做编辑，直接飙到**恐怖的近 300 tok/s**（平均 262.0 tok/s，3 秒峰值
**299.0 tok/s**）。新增 `runtime\llmserver-parallel.bat` 并行入口，`"parallel": 3`，
一台笔记本一个进程同时跑 3 个并发最优解，本地就能组多智能体集群。

**300K 不是标称，是实测**：247,855 token 在上下文里，decode 仍 **111.5 tok/s**，
GPU 专家命中 71.6%；遇到模型已经看过的代码，后缀草稿接管，同一张卡现在跑到 **~300 tok/s**。

### 并行入口 —— 本地多智能体集群

| 入口 | 配置 | 并发 | 用途 |
| --- | --- | --- | --- |
| `runtime\llmserver.bat` | `runtime\llmserver.json` | `1` | **单请求极限速度**：~153 tok/s 生成 / ~300 tok/s 编辑 |
| `runtime\llmserver-parallel.bat` | `runtime\llmserver-parallel.json` | `3` | **3 个并发最优解**：一张卡本地多智能体集群 |

`llmserver-parallel.bat` 以 `"parallel": 3` 启动单个服务，保留同一套调优（`--expert-cache 6144 --expert-cache-per-layer`、12 GiB 内存专家、DFlash2 + 宽 lookup、`k8v4` KV、131072 上下文）。三个智能体 / IDE 客户端同时指向 `http://127.0.0.1:18080/v1`，共享同一份权重、专家缓存和 KV 池，不用第二张显卡、也不用再加载一份模型。`runtime\test-parallel.bat` 会一次并发发 4 个请求（每个答案单独文件 + 标签页）验证并行路径。

### 速度

| 项目 | 速度 | 说明 |
| --- | --- | --- |
| **Prefill** | **1300+ tok/s** | 短 prompt；247K 长 prompt 下 650 tok/s |
| **普通生成** | **~153 tok/s** | 3610 token / 30.57 秒 = **153.1 tok/s**（3s 峰值 217.7） |
| **代码编辑（copy-paste）** | **近 300 tok/s** | 3208 token / 12.25 秒 = **262.0 tok/s** 平均，**299.0 tok/s** 3s 峰值；草稿接受率 98.6% |
| **300K 上下文** | **稳跑，111.5 tok/s** | 247,855 token 在线（307200 的 80%） |
| **512K 上下文** | 可选 | `runtime\more\llmserver512k.json`，同一套调优 |
| **并发** | **3 路并行** | `llmserver-parallel.bat`，单进程单张 8GB 卡 |
| **基准阶梯（decode）** | **13 → 65 → 120/300 tok/s** | 同一份权重，见下表 |

### 基准阶梯

另外两套诊断配置与调优档（在 `runtime\more\`）用同一份 Qwen4 权重，且都不加载 DFlash2/MTP，方便把加速来源拆开看：

| 档位 | 配置 | 多加了什么 | Decode |
| --- | --- | --- | --- |
| 上游裸档 | `llmserver-base.json` / `llmserver-base.bat`（`:18090`） | 最小上游式参数；native pack 必需的 `--spec 2 --prefill 2048`；`--mmap-experts`，无 RAM 副本 | **13–15 tok/s**（830 个显存专家槽 / 0.67 GiB，命中 9.4%） |
| 8G 适配、无草稿 | `llmserver-normal.json` / `llmserver-normal.bat`（`:18091`） | + `--kv-resident 4096`、`--expert-cache 6000 --expert-cache-per-layer`、`--ram-experts-gb 12`、`--vram-reserve-mib 900` | **65 tok/s**（实测 64.6–66.2，2760 槽 / 3.04 GiB，命中 85%） |
| 完整调优 | `llmserver.json` | + 下面列出的 copy-drafter / 非思考调优 | **~153 tok/s 普通生成 / 近 300 tok/s 代码编辑** |

13 → 65 是专家驻留带来的；65 → 120/300 就是下面已经写过的窗口/lookup/suffix 草稿调优，没有新增别的机制。

上面三张图就是证据：247K 上下文 111.5 tok/s、专家命中 71.6%、象棋棋盘正常渲染。

### 这次做了什么

| # | 改动 | 参数 | 效果 |
| --- | --- | --- | --- |
| 1 | **验证窗口回到 16** | `WIN_MAX_T 64→16` | WIN64 把每个窗口的 per-row buffer 乘 4，free VRAM 只剩 266MiB，卡死 prefill super-chunk（需 560）。16 把余量还回来 |
| 2 | **加宽 lookup 窗口** | `--lookup-max-t 16`，sizes `4,8,12,16` | 最大的杠杆：真实代码编辑 **128.9 → 200.3 tok/s** |
| 3 | **24-gram 匹配** | `QWEN4_SUFFIX_MIN/MAX_MATCH=24` | 匹配长度和验证窗口是两个独立维度；24 来自 qwen27b 实战，host 侧，不占显存 |
| 4 | **fp16 KV，4096 cell 驻留** | `--kv-resident 4096` | 其余流式放 pinned RAM，省出的显存给专家槽 |
| 5 | **专家槽按层均分** | `--expert-cache-per-layer` | 命中率 **46% → 82%** |
| 6 | **卡外专家全部驻留** | `--ram-experts-gb 12` | 覆盖 11.3 GiB → 单请求 **0 次读盘** |
| 7 | **显存留 ~900 MiB** | `--vram-reserve-mib 900` | 0 空闲会触发 WDDM 换页；余量比槽数更值钱 |
| 8 | **同步合并 Strata v0.2.44** | upstream-niko `v0.2.44` 保特性合并 | 最新引擎与 serve 修复，自有 feature gate 全保留 |
| 9 | **精确匹配跳过 DFlash2** | `STRATA_DF2_LOOKUP_SKIP=6` | ≥6 token 精确匹配直接跳过草稿器和首 token 否决 |
| 10 | **自适应 overlap** | `STRATA_ADAPT_LAG=1`、`STRATA_ADAPT_OVERLAP=1`、`STRATA_ADAPT_OVERLAP_RESIDENT=1` | 窗口耗时 **32.7 → 25.8 ms**，命中率最高 91.9% |
| 11 | **PLE direct I/O** | `--ple-io direct --ple-row-cache 2097152 --ple-inflight 512` | 异步 I/O + keepalive，消除 21 GiB n-gram 表的缺页卡顿 |
| 12 | **非思考 + 复制友好采样** | `reasoning_effort: "off"`、`presence_penalty: 0.0`、`--conversation-cache-mib 0` | 去掉思考开销，避免惩罚项和 SSD 停放破坏复制草稿接受率——编辑冲到**近 300 tok/s** 的关键 |

### v0.2.44.1（2026-12-26）——专家路径更新

- **Prefill 1651.1 tok/s**（51,944 token，上下文 117,770 / 131K 的 89%）；decode **85.6 tok/s**（523 token），专家缓存命中 **94.5%**。
- **上下文相关的速度**：有上下文可复用时 **253.0 tok/s avg / 274.7 tok/s 3s 峰值**；无上下文全新生成平均 **~150 tok/s**。
- **本次两个新专家开关**（纯运行期 env，无需编译）：`STRATA_EXP_MISS_PRUNE=1` + `RANK=0` 跳过低扇出 CPU miss，`STRATA_IQ512_FUSED_MAX=3` 融合 Zen4 2~3 token IQ3 GU。CPU 专家 **31.06 → 10.22 ms/窗口**，总窗口 **67.61 → 48.04 ms**。

> **恐怖的速度**：连续修改代码 **262 tok/s 均值 / 299 tok/s 3s 峰值**（草稿接受率 98.6%）；有上下文可复用 **253.0 tok/s 均值 / 274.7 tok/s 3s 峰值**；117,770-token 上下文 **prefill 1651 tok/s**；专家缓存命中 **94.5–100%** —— 一台 8 GB 显存的笔记本 GPU 上跑 35B MoE，还能同时开 3 个并发槽。

实测过的死路：**int8 KV** decode 慢一倍（每步反量化，37.5 vs 91.8 tok/s）；
**`--kv-grow`** 在 Windows 上不生效（无 VMM）；128K 配置配 `--prefill auto` 会挑 8192
chunk，启动死在 `prefill: host buffers or events`。

### 四个模型卡 · 四套配置

下面路径相对 `runtime\`：主启动器直接放在 `runtime\`，诊断与备选档位在 `runtime\more\`。覆盖三份权重（Qwen4-35B-A3B、UkisAI **Swift** 的引擎适配版、SC117 **abliterated** Qwen4 的引擎适配版）和两种草稿器（DFlash2 与模型自带的 MTP 头）：

| 启动器 | 配置 | 权重 | 草稿器 | HF 模型卡 |
| --- | --- | --- | --- | --- |
| `llmserver.bat` | `llmserver.json` | Qwen4-35B-A3B，GSQ-RCO IQ3_XXS，trunk-40 | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-mtp.bat` | `llmserver-mtp.json` | 同上 | **MTP**（内置于 shard 1） | [SuperLogic/Qwen4-35B-A3B-GGUF-Flash2](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-GGUF-Flash2) |
| `llmserver-swift.bat` | `llmserver-swift.json` | UkisAI **Swift**-Qwen4-35B-A3B，GSQ-RCO IQ3_XXS | **DFlash2** | [SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-abliterated.bat` | `llmserver-abliterated.json` | **abliterated** Qwen4-35B-A3B（SC117），GSQ-RCO IQ3_XXS | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF) |

四个都监听 `http://127.0.0.1:18080/v1`——一次跑一个；要 3 路并发用 `llmserver-parallel.bat`，或改配置里的 `port` 同时开。

前两个用同一份 Qwen4 权重，只差草稿器：DFlash2 是独立小模型，MTP 是 shard 1 里自带的草稿头。第三个把底座换成 Swift（Qwen4-35B-A3B 的省思考微调版：思考 token 少 54.2%，各项基准更高），复用同一个 DFlash2 草稿器和 PLE 表。第四个把底座换成 SC117 的 abliterated 权重，同样复用这个草稿器和 PLE 表。

**两个 Qwen4 配置速度一致**（同权重、同调优，草稿器只影响代码编辑吞吐，不影响对话包络）。**Swift 沿用同一套引擎调优**，它自己的省思考收益是额外叠加的。**abliterated 版**是同一套引擎调优跑不同权重，速度包络一样——它存在的意义正是证明**加速适配与模型无关**：同一条流水线能带 Qwen4、Swift 和 abliterated 三种权重，引擎一行不改。

#### ⚠️ 关于 abliterated 版

abliterated 权重是 **SC117 的**（[SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF)，Apache-2.0）。**我们只做了加速适配**，没有做 abliteration、微调或任何权重改动，每一个权重都是他们的。该模型已被 abliterated：安全对齐被大幅削弱，会对原版 Qwen4-35B-A3B 会拒绝的请求作出回应。

- 仅限**合法研究用途**：可解释性、AI 安全与拒绝机制研究、红队测试、鲁棒性评估。
- **使用者自负全责**，包括对输出的一切后果；任何部署前请自行加上安全、审核与防滥用层。
- 使用须遵守基座模型继承的 Apache License 2.0，以及一切适用法律。
- 上传者**不承担任何误用责任**；输出**不代表**上传者、SC117 或 Qwen 团队的立场。

### 怎么用

包里是编译好的引擎、CUDA 运行时 DLL、服务端和终端聊天客户端，**不用装 CUDA，不用编译**。

1. 解压到任意可写目录。
2. 下模型到 `models\`（见上方英文命令，同一份）。
3. `pip install -r llmchat\requirements.txt`（Python 3.12+，3.14.3 实测）。
4. 双击 `runtime\llmserver.bat` 起单请求极限档，或 `runtime\llmserver-parallel.bat` 起 3 并发档，
   `llmchat\llmchat.bat` 聊天。服务在 `http://127.0.0.1:18080/v1`（OpenAI）/ `/v1/messages`（Anthropic）。

首启动要填专家缓存（约 3 GiB），机器卡一两分钟属正常。

### 运行环境

| | 要求 |
| --- | --- |
| 显卡 | NVIDIA，8GB 显存以上（sm_89），驱动 621.47 实测 |
| 内存 | 32GB —— KV + 12 GiB 专家 + 页缓存（3 路并发共享） |
| 系统 / Python | Windows 10/11；Python 3.12+ |
| CUDA | 不用装，运行时 DLL 已在 `engine\` 里 |
| 磁盘 | 模型资产约 30GB |

### 边界

~153 tok/s 已经接近这张 8GB 卡跑 35B MoE 全新生成的上限：专家 11.3GB，GPU 只能装约 3GB，
其余 10.9GB 在 RAM 上走 PCIe。**近 300 tok/s** 的编辑速度不是换了更大的模型，而是后缀复制
草稿对上下文中已有代码给出 **98.6%** 的提案接受率（每窗口 14.94 token），绝大多数 token
不需要再走完整专家计算。Dense 27B 能到几百是因为全驻显存，不可直接类比。
以上每个数字都是这台机器实测，没有估算。

### 代码协议

仓库代码采用 **MIT + NO CLAUDE（MITNC-1.0）**，见 [LICENSE](LICENSE)：除第 2 条定义的
Excluded Party 外，所有人享有 MIT 式许可；模型权重仍沿用各自上游协议（见上文模型卡）。

---

Upstream Strata v0.2.44 original README is archived verbatim in [`README-UPSTREAM.md`](README-UPSTREAM.md).
