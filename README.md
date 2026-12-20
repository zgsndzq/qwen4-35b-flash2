<p align="center"><b>Qwen4-35B-A3B Flash2</b><br>
<sub>35B MoE · <b>300K context</b> · <b>8 GB of laptop VRAM</b> · <b>110 tok/s</b> chat · <b>200 tok/s</b> code edits</sub></p>

A tuned build of the [Strata](https://github.com/saatvik-viniak/Strata) engine for
**Qwen4-35B-A3B (GSQ-RCO IQ3_XXS, trunk-40)**: a 35B MoE model, 300K context, 8 GB
of VRAM, and a copy-paste drafter that reads code straight out of your context.

**300K context is not a spec sheet number here — it is measured.** 247,855 tokens
in context, decode still **111.5 tok/s**, GPU expert cache 71.6% hit. When the model
edits code it already saw, the suffix drafter takes over and the same GPU runs
**200 tok/s**.

![247,855 of 307,200 tokens at 111.5 tok/s](docs/copydrafter/300k-ctx-247k-decode-111.png)

## Four model cards, four configs

The engine ships ready-made configs and launchers. They cover three weight sets
(Qwen4-35B-A3B, an engine-ready build of UkisAI's Swift, and an engine-ready
build of an abliterated Qwen4) and two drafters (DFlash2 and the model's own MTP
head):

| Bat | Config | Weights | Drafter | HF model card |
| --- | --- | --- | --- | --- |
| `llmserver.bat` | `llmserver.json` | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-mtp.bat` | `llmserver-mtp.json` | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **MTP** (built into shard 1) | [SuperLogic/Qwen4-35B-A3B-GGUF-Flash2](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-GGUF-Flash2) |
| `llmserver-swift.bat` | `llmserver-swift.json` | UkisAI **Swift**-Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | [SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-abliterated.bat` | `llmserver-abliterated.json` | **abliterated** Qwen4-35B-A3B (SC117), GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF) |

All listen on `http://127.0.0.1:18080/v1` — run one at a time, or change `port`
in the config to run them side by side.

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
| **Chat / prose** | **110 tok/s** | 2,529 tokens in 27 s |
| **Code edits (copy-paste)** | **200 tok/s** | real 259-line HTML edit, 2.18× over fresh |
| **300K context** | **runs, 111.5 tok/s** | 247,855 tok live (80% of 307,200) |
| **512K context** | available | `llmserver512k.json`, same tuning |
| **Baseline ladder (decode)** | **13 → 65 → 110/200 tok/s** | same weights, see below |

### Baseline ladder

Two diagnostic profiles ship beside the tuned ones. Both use the same Qwen4 weights and neither loads DFlash2/MTP, so the gap is the acceleration stack, not a different model:

| Profile | Config | What it adds | Decode |
| --- | --- | --- | --- |
| Upstream plain | `llmserver-base.json` / `llmserver-base.bat` (`:18090`) | minimal upstream-style args; native pack's `--spec 2 --prefill 2048`; `--mmap-experts`, no RAM copy | **13–15 tok/s** (830 VRAM expert slots, 0.67 GiB, 9.4% hit) |
| 8 GB-adapted, no drafter | `llmserver-normal.json` / `llmserver-normal.bat` (`:18091`) | + `--kv-resident 4096`, `--expert-cache 6000 --expert-cache-per-layer`, `--ram-experts-gb 12`, `--vram-reserve-mib 900` | **65 tok/s** (64.6–66.2 measured, 2760 slots, 3.04 GiB, 85% hit) |
| Full tuning | `llmserver.json` | + the copy-drafter stack listed below | **110 tok/s chat / 200 tok/s code edits** |

The 13 → 65 jump is memory residency; the 65 → 110/200 jump is the draft/window tuning already documented below. No new mechanism is hiding in the tuned profile.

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
   pip install -r run\terminal\requirements.txt
   ```

4. **Run** — double-click `llmserver.bat`, then `run\llmchat\llmchat.bat` to chat.
   The server answers on `http://127.0.0.1:18080/v1` (OpenAI) and `/v1/messages`
   (Anthropic); `http://127.0.0.1:18080/` opens a browser chat. The first start
   fills the expert cache (~3 GiB) and is slow for a minute or two — normal.

## The config

```json
{
  "args": [
    "--pack", ".../packs/qwen4-gsq-iq3xxs",
    "--native", ".../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
    "--ple-gguf", ".../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "--ple-io", "direct",
    "--kv", "fp16", "--kv-resident", "4096", "--max-context", "307200",
    "--expert-cache", "6000", "--expert-cache-per-layer",
    "--vram-reserve-mib", "900", "--ram-experts-gb", "12", "--mmap-experts",
    "--expert-profile", ".../expert-profile-40x256.bin",
    "--prefill", "auto:2048",
    "--suffix-draft", "4", "--lookup-chain", "4",
    "--lookup-sizes", "4,8,12,16", "--lookup-max-t", "16", "--spec", "6"
  ],
  "env": {
    "QWEN4_SUFFIX_WAYS": "16",
    "QWEN4_SUFFIX_MIN_MATCH": "24",
    "QWEN4_SUFFIX_MAX_MATCH": "24",
    "QWEN4_DRAFT_BUCKETS": "0"
  },
  "user_args": ["--draft-conf", "0.7"]
}
```

`llmserver512k.json` is identical except `--max-context 524288`.

## Requirements

| | Need |
| --- | --- |
| GPU | NVIDIA, 8 GB VRAM or more (sm_89); driver 621.47 tested |
| RAM | 32 GB — 2.5 GiB K/V + 12 GiB experts + page cache |
| OS / Python | Windows 10/11; Python 3.12+ (`run\terminal\requirements.txt`) |
| CUDA | nothing to install — the CUDA 12 runtime DLLs ship in `engine\` |
| Disk | ~30 GB of model assets |

## The honest ceiling

200 tok/s is close to what an 8 GB card can do with a 35B MoE: the experts are
11.3 GB, the GPU holds ~3 GB, and the remaining 10.9 GB lives in RAM over PCIe.
A dense 27B reaches several hundred tok/s because it fits entirely on the card —
not a fair comparison. Everything above is what this hardware actually measured.

## License

The code in this repository is **MIT + NO CLAUDE (MITNC-1.0)** — see [LICENSE](LICENSE).
MIT-style permissions for everyone except the Excluded Parties defined in Section 2.
The model weights keep their own upstream licenses (see the model cards above).

---

## 中文

**Qwen4-35B-A3B Flash2** —— 35B MoE 模型，**300K 上下文**，**8GB 笔记本显存**，
**普通输出 110 tok/s**，**代码编辑 200 tok/s**。基于 [Strata](https://github.com/saatvik-viniak/Strata) 引擎调优。

**300K 不是标称，是实测**：247,855 token 在上下文里，decode 仍 **111.5 tok/s**，
GPU 专家命中 71.6%；遇到模型已经看过的代码，后缀草稿接管，同一张卡跑到 **200 tok/s**。

### 速度

| 项目 | 速度 | 说明 |
| --- | --- | --- |
| **Prefill** | **1300+ tok/s** | 短 prompt；247K 长 prompt 下 650 tok/s |
| **普通输出** | **110 tok/s** | 2529 token / 27 秒 |
| **代码编辑（copy-paste）** | **200 tok/s** | 真实 259 行 HTML 编辑，比全新生成快 2.18× |
| **300K 上下文** | **稳跑，111.5 tok/s** | 247,855 token 在线（307200 的 80%） |
| **512K 上下文** | 可选 | `llmserver512k.json`，同一套调优 |
| **基准阶梯（decode）** | **13 → 65 → 110/200 tok/s** | 同一份权重，见下表 |

### 基准阶梯

另外两套诊断配置与调优档用同一份 Qwen4 权重，且都不加载 DFlash2/MTP，方便把加速来源拆开看：

| 档位 | 配置 | 多加了什么 | Decode |
| --- | --- | --- | --- |
| 上游裸档 | `llmserver-base.json` / `llmserver-base.bat`（`:18090`） | 最小上游式参数；native pack 必需的 `--spec 2 --prefill 2048`；`--mmap-experts`，无 RAM 副本 | **13–15 tok/s**（830 个显存专家槽 / 0.67 GiB，命中 9.4%） |
| 8G 适配、无草稿 | `llmserver-normal.json` / `llmserver-normal.bat`（`:18091`） | + `--kv-resident 4096`、`--expert-cache 6000 --expert-cache-per-layer`、`--ram-experts-gb 12`、`--vram-reserve-mib 900` | **65 tok/s**（实测 64.6–66.2，2760 槽 / 3.04 GiB，命中 85%） |
| 完整调优 | `llmserver.json` | + 下面列出的 copy-drafter 调优 | **110 tok/s 普通输出 / 200 tok/s 代码编辑** |

13 → 65 是专家驻留带来的；65 → 110/200 就是下面已经写过的窗口/lookup/suffix 草稿调优，没有新增别的机制。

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

实测过的死路：**int8 KV** decode 慢一倍（每步反量化，37.5 vs 91.8 tok/s）；
**`--kv-grow`** 在 Windows 上不生效（无 VMM）；128K 配置配 `--prefill auto` 会挑 8192
chunk，启动死在 `prefill: host buffers or events`。

### 四个模型卡 · 四套配置

引擎自带配置和启动器，覆盖三份权重（Qwen4-35B-A3B、UkisAI **Swift** 的引擎适配版、SC117 **abliterated** Qwen4 的引擎适配版）和两种草稿器（DFlash2 与模型自带的 MTP 头）：

| 启动器 | 配置 | 权重 | 草稿器 | HF 模型卡 |
| --- | --- | --- | --- | --- |
| `llmserver.bat` | `llmserver.json` | Qwen4-35B-A3B，GSQ-RCO IQ3_XXS，trunk-40 | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-mtp.bat` | `llmserver-mtp.json` | 同上 | **MTP**（内置于 shard 1） | [SuperLogic/Qwen4-35B-A3B-GGUF-Flash2](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-GGUF-Flash2) |
| `llmserver-swift.bat` | `llmserver-swift.json` | UkisAI **Swift**-Qwen4-35B-A3B，GSQ-RCO IQ3_XXS | **DFlash2** | [SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Swift-Qwen4-35B-A3B-Dflash2-GGUF) |
| `llmserver-abliterated.bat` | `llmserver-abliterated.json` | **abliterated** Qwen4-35B-A3B（SC117），GSQ-RCO IQ3_XXS | **DFlash2** | [SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-abliterated-Dflash2-GGUF) |

四个都监听 `http://127.0.0.1:18080/v1`——一次跑一个，或改配置里的 `port` 同时开。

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
3. `pip install -r run\terminal\requirements.txt`（Python 3.12+，3.14.3 实测）。
4. 双击 `llmserver.bat` 起服务，`run\llmchat\llmchat.bat` 聊天。
   服务在 `http://127.0.0.1:18080/v1`（OpenAI）/ `/v1/messages`（Anthropic）。

首启动要填专家缓存（约 3 GiB），机器卡一两分钟属正常。

### 运行环境

| | 要求 |
| --- | --- |
| 显卡 | NVIDIA，8GB 显存以上（sm_89），驱动 621.47 实测 |
| 内存 | 32GB —— 2.5 GiB KV + 12 GiB 专家 + 页缓存 |
| 系统 / Python | Windows 10/11；Python 3.12+ |
| CUDA | 不用装，运行时 DLL 已在 `engine\` 里 |
| 磁盘 | 模型资产约 30GB |

### 边界

200 tok/s 已经接近这张 8GB 卡跑 35B MoE 的上限：专家 11.3GB，GPU 只能装约 3GB，
其余 10.9GB 在 RAM 上走 PCIe。Dense 27B 能到几百是因为全驻显存，不可直接类比。
以上每个数字都是这台机器实测，没有估算。

### 代码协议

仓库代码采用 **MIT + NO CLAUDE（MITNC-1.0）**，见 [LICENSE](LICENSE)：除第 2 条定义的
Excluded Party 外，所有人享有 MIT 式许可；模型权重仍沿用各自上游协议（见上文模型卡）。
