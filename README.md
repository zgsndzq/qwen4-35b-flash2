<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#8gb-qwen4">8 GB · Qwen4 35B</a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

<a id="8gb-qwen4"></a>

## Qwen4 35B on 8 GB of VRAM — 91 tok/s on a laptop

> **Humanity's fallback has been cut off.** An ordinary laptop — 8 GB of VRAM, 32 GB of RAM — runs Qwen4 35B at a **128K context with a full-precision K/V cache**, prefill around **1,300 tok/s** and decode **above 90 tok/s**. At this intelligence and speed, every ordinary computer is beyond the human.

Measured on the machine below: **10,974 tokens in 121 s = 91.5 tok/s**, GPU expert cache at **88.2%** hit.

![Strata terminal: 10974 tokens at 91.5 tok/s, GPU expert cache 88.2% hit](docs/images/qwen4-35b-a3b-rtx4060-8gb-91tps.png)

| Spec | Value |
| --- | --- |
| GPU | RTX 4060 Laptop, **8,188 MiB** (sm_89), driver 621.47 |
| CPU / RAM | Ryzen 7 8845H (8C/16T) / **32 GB** DDR5 |
| OS | Windows 11, WDDM |
| Model | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 pack (35B total, 3B active) |
| Context | **131,072 tokens**, K/V at fp16, 2.5 GiB of it in pinned RAM |

| Workload | Prefill | Decode |
| --- | ---: | ---: |
| short prompt → 10,974-token answer (the screenshot) | — | **91.5** |
| 6,600-token prompt → 512-token answer | **1,328–1,359** | 70.9–72.8 |
| long session, 128K window | ~1,300 | ~65 |

Decode falls off with context depth; prefill stays near 1.3K tok/s because the prompt path costs the same at any depth.

### What actually made it fast

Seven changes, ordered by contribution. All numbers are from this card, same prompt, same 512-token answer.

| # | Change | Flag | Effect |
| --- | --- | --- | --- |
| 1 | **Per-layer expert slots** | `--expert-cache-per-layer` | The default policy fills slots in arrival order, so the experts of position 0 take most of them and the GPU hit rate sits at **46%**. Spread evenly — 68 slots × 40 layers — it reaches **87%**: decode **49 → 72.8 tok/s** |
| 2 | **K/V body in pinned RAM** | `--kv-resident 8192` | Only 8,192 cells per QSA layer stay in VRAM (173 MiB); the other 2.5 GiB lives in host memory. Expert slots go **845 → 3,169** |
| 3 | **Keep K/V at fp16** | `--kv fp16` | int8 K/V runs attention off the fp16 tensor cores, so the bandwidth it saves costs more in math: **59.7 vs 49.0 tok/s** on the same prompt |
| 4 | **Cover every off-GPU expert in RAM** | `--ram-experts-gb 12` | All 11.3 GiB of experts fit in the RAM copy → **0 blob reads from the file**, no SSD grinding |
| 5 | **Leave ~300 MiB of VRAM free** | `--vram-reserve-mib 812` | 0 MiB free makes WDDM page: 3,778 slots with nothing left measured **50.2 tok/s**, 3,299 slots with 288 MiB left measured **56.7–58.7** |
| 6 | **Pin draft confidence at 0.7** | `user_args: ["--draft-conf", "0.7"]` | DFlash2 drifts on Qwen4; 0.7 rejects the bad windows at no speed cost. 0.5 is worse, 0.8+ trades speed for quality. It must live in `user_args`: `drafting.apply` strips `--draft-conf` from `args` and refills it from a table that reads total VRAM (≥7,500 slots → 0.5), not the ~2,700 slots the run really holds |
| 7 | **Two-level drafting** | DFlash2 + `--suffix-draft 4 --lookup-chain 4 --lookup-sizes 4,8` | A neural drafter proposes the next block, suffix and lookup guesses fill it in. Acceptance **60–68%** |

Two dead ends, so you don't repeat them: `--kv-grow` requires `!resident_cpu_experts` and therefore cannot coexist with `--ram-experts-gb` (without the RAM copy decode collapses to **19.6 tok/s**), and the MTP head costs **1,991 MiB** of VRAM here (not the 0.9 GiB the docs suggest), which drops expert slots to 1,195 and decode to **36.7 tok/s**.

### The config

`llmserver-qwen4-alesha.json`, the part that matters:

```json
{
  "args": [
    "--pack",         ".../alesha-pack/packs/qwen4-gsq-iq3xxs",
    "--native",       ".../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
    "--ple-gguf",     ".../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "--ple-io",       "direct",
    "--kv",           "fp16",
    "--kv-resident",  "8192",
    "--max-context",  "131072",
    "--expert-cache", "6000",
    "--expert-cache-per-layer",
    "--vram-reserve-mib", "812",
    "--ram-experts-gb",   "12",
    "--mmap-experts",
    "--expert-profile",   ".../expert-profile-40x256.bin",
    "--prefill",      "auto:2048",
    "--suffix-draft", "4",
    "--lookup-chain", "4",
    "--lookup-sizes", "4,8",
    "--lookup-max-t", "8",
    "--spec",         "6"
  ],
  "user_args": ["--draft-conf", "0.7"]
}
```

### Build and run

```bash
# engine (Windows, from a VS + CUDA shell; Linux is the same)
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata -j8

# server
python terminal/serve/server.py --engine strata \
       --config llmserver-qwen4-alesha.json --port 18080
```

`llmserver.bat` does the same thing and clears the port plus any stray engine first. Then point any OpenAI-compatible client at `http://127.0.0.1:18080/v1`, or open `http://127.0.0.1:18080/` in a browser.

On the first start the engine fills the GPU expert cache (~2.8 GiB) and the machine gets slow for a minute or two. That is normal.

Check these lines in the startup log:

```
KV streaming: 8192 of 131072 cells ... in 2.5 GiB of pinned RAM
expert cache 2720 slots, 2.94 GiB of VRAM
PER-LAYER: each layer owns 68 slots
GPU expert cache 87% hit
```

If the slot count is much lower, or the hit rate sits near 46%, `--expert-cache-per-layer` did not take effect.

### Requirements

| | Need | Tested |
| --- | --- | --- |
| GPU | NVIDIA with ≥8 GB VRAM (sm_89 or newer for the fast path) | RTX 4060 Laptop, 8,188 MiB |
| RAM | 32 GB — 2.5 GiB K/V + 12 GiB experts + room for the page cache | 32 GB DDR5 |
| OS | Windows 10/11 (WDDM) or Linux | Windows 11 |
| Driver | current NVIDIA | 621.47 |
| Python | 3.12+ with `terminal/requirements.txt` | 3.14.3 |
| CUDA runtime | `cublas64_12.dll` on `lib_dirs`, or the pip cu12/cu13 wheels | cu12 runtime + cu13 wheels |
| Build tools | CMake 4, Ninja, MSVC 14.4x, CUDA 12.6 | the same |
| Disk | ~30 GB for the model assets | 31 GB |

Model assets: the trunk-40 GGUF (15 GB), PLE table shard 2 (11 GB), the pack directory (1.8 GB), the DFlash2 pack (213 MB) with its expert profile (84 MB), and optionally `mmproj-BF16.gguf` (861 MB) for images.

---

## 8GB 显存跑 Qwen4 35B —— 笔记本上 91 tok/s

> **人类最后的退路已经被切断了。** 一台普通笔记本——8GB 显存、32GB 内存——把 Qwen4 35B 优化到了 **128K 上下文、全精度 KV**，填充 **1300 t/s**、解码 **90 t/s 以上**。这样的智能和这样的速度，让每一台普通电脑都超出了人类的范畴。

下面是实测数据：**10974 token / 121 秒 = 91.5 tok/s**，GPU 专家缓存命中 **88.2%**。

![Strata 终端：10974 token，91.5 tok/s，GPU 专家缓存命中 88.2%](docs/images/qwen4-35b-a3b-rtx4060-8gb-91tps.png)

| 项目 | 配置 |
| --- | --- |
| 显卡 | RTX 4060 Laptop **8188 MiB**（sm_89），驱动 621.47 |
| CPU / 内存 | Ryzen 7 8845H（8C16T）/ **32 GB** DDR5 |
| 系统 | Windows 11，WDDM |
| 模型 | Qwen4-35B-A3B，GSQ-RCO IQ3_XXS，trunk-40 打包（35B 总参数，3B 激活） |
| 上下文 | **131072 token**，KV 为 fp16，其中 2.5 GiB 在 pinned RAM |

| 负载 | 填充 | 解码 |
| --- | ---: | ---: |
| 短 prompt → 10974 token 长回答（截图） | — | **91.5** |
| 6600 token prompt → 512 token 回答 | **1328–1359** | 70.9–72.8 |
| 长会话，128K 窗口 | ~1300 | ~65 |

上下文越深解码越慢；填充基本不受影响，因为 prompt 通路的开销和窗口深度无关。

### 真正让它快的七处改动

按贡献排序，全部是同卡、同 prompt、同 512 token 输出的实测值。

| # | 改动 | 参数 | 效果 |
| --- | --- | --- | --- |
| 1 | **专家槽按层均分** | `--expert-cache-per-layer` | 默认策略按到达顺序发槽，位置 0 的专家吃掉大半，命中率只有 **46%**；改成每层 68 槽 × 40 层后到 **87%**，解码 **49 → 72.8** |
| 2 | **KV 主体放进 pinned RAM** | `--kv-resident 8192` | 每个 QSA 层只留 8192 个 cell 在显存（173 MiB），2.5 GiB 的主体在内存；专家槽 **845 → 3169** |
| 3 | **KV 保持 fp16** | `--kv fp16` | int8 的 attention 不走 fp16 tensor core，省下的带宽被算力吃回去：同 prompt **59.7 vs 49.0** |
| 4 | **卡外专家全部驻留内存** | `--ram-experts-gb 12` | 11.3 GiB 专家全覆盖 → **0 次从文件读**，不再听到读盘声 |
| 5 | **显存留 ~300 MiB 余量** | `--vram-reserve-mib 812` | 0 MiB 空闲会触发 WDDM 换页：3778 槽 0 余量只有 **50.2**，3299 槽留 288 MiB 是 **56.7–58.7** |
| 6 | **草稿置信度钉 0.7** | `user_args: ["--draft-conf", "0.7"]` | DFlash2 在 Qwen4 上会偏离，0.7 把坏窗口拒掉且不掉速度；0.5 更差，0.8+ 质量更好但掉速。必须写进 `user_args`，因为 `drafting.apply` 会把 `args` 里的 `--draft-conf` 剥掉，再按\"显存总量估算的槽数\"（≥7500 → 0.5）重填，与真实的 2700 槽不符 |
| 7 | **文本级双草稿** | DFlash2 + `--suffix-draft 4 --lookup-chain 4 --lookup-sizes 4,8` | 一个神经草稿头出候选块，块内再用后缀/查表猜；接受率 **60–68%** |

两条死路，别再走：`--kv-grow` 要求 `!resident_cpu_experts`，和 `--ram-experts-gb` 互斥（去掉内存副本解码塌到 **19.6**）；MTP 头在这张卡上实吃 **1991 MiB**（不是文档写的 0.9 GiB），专家槽掉到 1195、解码 **36.7**。

### 配置

上面的 JSON 就是完整配置。压成一行便于对照：

```
--kv fp16 --kv-resident 8192 --max-context 131072
--expert-cache 6000 --expert-cache-per-layer
--vram-reserve-mib 812 --ram-experts-gb 12 --mmap-experts
--prefill auto:2048
--suffix-draft 4 --lookup-chain 4 --lookup-sizes 4,8 --lookup-max-t 8 --spec 6
user_args: --draft-conf 0.7
```

### 启动与运行

```bash
# 引擎（Windows 的 VS + CUDA 命令行里；Linux 同理）
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target strata -j8

# 服务
python terminal/serve/server.py --engine strata \
       --config llmserver-qwen4-alesha.json --port 18080
```

或者直接双击 `llmserver.bat`：它会先清掉占用 18080 的进程和残留的 `strata.exe`，再拉起服务。启动后把任意 OpenAI 兼容客户端指向 `http://127.0.0.1:18080/v1`，或浏览器打开 `http://127.0.0.1:18080/`。

首次启动要填 GPU 专家缓存（约 2.8 GiB），机器会卡一两分钟，属正常现象。

启动日志里核对这四行：

```
KV streaming: 8192 of 131072 cells ... in 2.5 GiB of pinned RAM
expert cache 2720 slots, 2.94 GiB of VRAM
PER-LAYER: each layer owns 68 slots
GPU expert cache 87% hit
```

槽数明显偏低、或命中率停在 46% 附近，就说明 `--expert-cache-per-layer` 没生效。

### 运行环境需求

| | 要求 | 本机实测 |
| --- | --- | --- |
| 显卡 | NVIDIA，≥8 GB 显存（sm_89 以上才走快通路） | RTX 4060 Laptop，8188 MiB |
| 内存 | 32 GB —— 2.5 GiB KV + 12 GiB 专家 + 页缓存余量 | 32 GB DDR5 |
| 系统 | Windows 10/11（WDDM）或 Linux | Windows 11 |
| 驱动 | 较新的 NVIDIA 驱动 | 621.47 |
| Python | 3.12+，装 `terminal/requirements.txt` | 3.14.3 |
| CUDA 运行库 | `lib_dirs` 里的 `cublas64_12.dll`，或 pip 的 cu12/cu13 wheel | cu12 运行库 + cu13 wheel |
| 编译工具 | CMake 4、Ninja、MSVC 14.4x、CUDA 12.6 | 同上 |
| 磁盘 | 模型资产约 30 GB | 31 GB |

模型资产清单：trunk-40 GGUF（15 GB）、PLE 表 shard 2（11 GB）、pack 目录（1.8 GB）、DFlash2 pack（213 MB）及其 expert profile（84 MB），图片功能另需 `mmproj-BF16.gguf`（861 MB）。

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.25-windows-x64-setup.exe` · `Strata-0.2.25-linux-x86_64.AppImage` · `Strata-0.2.25-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

