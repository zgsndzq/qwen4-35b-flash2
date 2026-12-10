<p align="center"><b>Qwen4-35B-A3B Flash2</b><br>
<sub>Qwen4 35B · 128K context · 8 GB of VRAM · 91+ tok/s on a laptop</sub></p>

A tuned build of the [Strata](https://github.com/saatvik-viniak/Strata) engine for
**Qwen4-35B-A3B (GSQ-RCO IQ3_XXS, trunk-40)**: 128K context, fp16 K/V, per-layer
expert cache, DFlash2 plus text-level lookup drafting.

**[Download the Windows runtime →](https://github.com/zgsndzq/qwen4-35b-flash2/releases)**
`Qwen4-35B-A3B-Flash2-Windows-x64-0.1.75.7.zip` · 476 MB ·
sha256 `ce46f02a9936e0b9ae19d11bb9b4b938f36654ae2870ad69a5f961ccedacf357`

---

## English

### Measured, not projected

10,974 tokens in 121 s → **91.5 tok/s**, prefill **1,300+ tok/s**, GPU expert cache
**88.2%** hit.

![10,974 tokens at 91.5 tok/s, GPU expert cache 88.2% hit](docs/images/qwen4-35b-a3b-rtx4060-8gb-91tps.png)

| Spec | Value |
| --- | --- |
| GPU | RTX 4060 Laptop **8,188 MiB** (sm_89), driver 621.47 |
| CPU / RAM | Ryzen 7 8845H / **32 GB** DDR5 |
| OS | Windows 11 (WDDM) |
| Model | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 pack |
| Context | **131,072 tokens**, K/V at fp16, 2.5 GiB in pinned RAM |

### Two context profiles

Two launch profiles ship, and they differ in one number: `--max-context`.

| profile | context | decode | measured |
| --- | --- | --- | --- |
| `configs\llmserver-qwen4.json` (default) | **307,200** tokens | **~100 tok/s** | full speed, no reserve |
| `llmserver512k.json` (spare) | **524,288** tokens | **51.5 tok/s** | 464,177 tokens in context (88%), prefill **261.3 tok/s**, slot saved 467,638 tokens / 10,312 MB in 7.7 s |

![464,177 of 524,288 tokens at 51.5 tok/s](docs/images/qwen4-512k-context-51tps.png)

512K costs about half the decode speed; 300K does not. Same weights, same
engine -- only the KV reserve moves.

### How to use the release

The zip carries the compiled engine, the CUDA runtime DLLs, the picture reader,
the server and the terminal chat client. No CUDA toolkit, no MSVC, no engine
build.

1. **Unzip** it anywhere you can write.
2. **Get the weights** — 28.7 GB, one repository, into `models\`:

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

`--prefill 6144` is a number, not `auto`, on purpose. The auto planner sizes the
chunk for a 32K prompt and picked 7168-8192 here; with a 2760-slot expert cache
that leaves the 8 GB card short of VRAM and the start dies in
`prefill: host buffers or events for a chunk of 7168 tokens`. 6144 is the
fused-kernel threshold (39 of 40 layers run fused) and measures the same prefill
speed as 7168, so nothing is lost by pinning it.

### The config

```json
{
  "args": [
    "--pack", ".../packs/qwen4-gsq-iq3xxs",
    "--native", ".../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
    "--ple-gguf", ".../Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
    "--ple-io", "direct",
    "--kv", "fp16", "--kv-resident", "8192", "--max-context", "131072",
    "--expert-cache", "6000", "--expert-cache-per-layer",
    "--vram-reserve-mib", "900", "--ram-experts-gb", "12", "--mmap-experts",
    "--expert-profile", ".../expert-profile-40x256.bin",
    "--prefill", "6144",
    "--suffix-draft", "4", "--lookup-chain", "4",
    "--lookup-sizes", "4,8", "--lookup-max-t", "8", "--spec", "6"
  ],
  "user_args": ["--draft-conf", "0.7"]
}
```

### What made it fast

| # | Change | Flag | Effect |
| --- | --- | --- | --- |
| 1 | Per-layer expert slots | `--expert-cache-per-layer` | Hit rate **46% → 87%** (the default feeds slots in arrival order, so the experts of position 0 take most of them) |
| 2 | K/V body in pinned RAM | `--kv-resident 8192` | 173 MiB stays in VRAM, 2.5 GiB in host RAM; slots **845 → 3,169** |
| 3 | K/V stays fp16 | `--kv fp16` | int8 runs attention off the tensor cores: **59.7 vs 49.0** on the same prompt |
| 4 | All experts in RAM | `--ram-experts-gb 12` | 11.3 GiB covered → **0 disk reads** |
| 5 | ~900 MiB of VRAM kept free | `--vram-reserve-mib 900` | 0 MiB free makes WDDM page; spare VRAM beats spare slots. At 812 the cache grew to 2760 slots and the 7168-token prefill ring no longer fitted |
| 6 | Draft confidence 0.7 | `user_args: ["--draft-conf", "0.7"]` | DFlash2 drifts on Qwen4; 0.7 rejects the bad windows at no speed cost. It must sit in `user_args` — `drafting.apply` strips `--draft-conf` from `args` and refills it from a VRAM-based table |
| 7 | Two-level drafting | DFlash2 + `--suffix-draft 4 --lookup-chain 4 --lookup-sizes 4,8` | Acceptance **60–68%** |

Dead ends: `--kv-grow` cannot coexist with `--ram-experts-gb`; the MTP head costs
**1,991 MiB** of VRAM here; an 8192-token prompt chunk does not fit.

### Requirements

| | Need |
| --- | --- |
| GPU | NVIDIA, 8 GB VRAM or more (sm_89); driver 621.47 tested |
| RAM | 32 GB — 2.5 GiB K/V + 12 GiB experts + page cache |
| OS / Python | Windows 10/11; Python 3.12+ (`run\terminal\requirements.txt`), 3.14.3 tested |
| CUDA | nothing to install — the CUDA 12 runtime DLLs ship in `engine\` |
| Disk | ~30 GB of model assets |

---

## 中文

### 实测，不是估算

10974 token / 121 秒 → **91.5 tok/s**，填充 **1300+ t/s**，GPU 专家缓存命中 **88.2%**。

| 项目 | 配置 |
| --- | --- |
| 显卡 | RTX 4060 Laptop **8188 MiB**（sm_89），驱动 621.47 |
| CPU / 内存 | Ryzen 7 8845H / **32 GB** DDR5 |
| 系统 | Windows 11（WDDM） |
| 模型 | Qwen4-35B-A3B，GSQ-RCO IQ3_XXS，trunk-40 打包 |
| 上下文 | **131072 token**，KV 为 fp16，2.5 GiB 在 pinned RAM |

### 两档上下文

包里带两个启动配置，差别只在 `--max-context`：

| 配置 | 上下文 | 解码 | 实测 |
| --- | --- | --- | --- |
| `configs\llmserver-qwen4.json`（默认） | **307200** token | **~100 tok/s** | 满速，不预留 |
| `llmserver512k.json`（备用） | **524288** token | **51.5 tok/s** | 上下文占 464177 token（88%），填充 **261.3 tok/s**，槽位保存 467638 token / 10312 MB / 7.7 s |

![524288 token 上下文下 51.5 tok/s](docs/images/qwen4-512k-context-51tps.png)

512K 大约要付一半的解码速度，300K 不用。权重和引擎都是同一份，区别只有 KV 预留。

### 这个 release 怎么用

包里是编译好的引擎、CUDA 运行时 DLL、服务端和终端聊天客户端。**不用装 CUDA，不用装
VS，不用编译**，只差模型和 Python 依赖。

1. **解压**到任意可写目录。
2. **下模型**（28.7 GB，两个仓库）：

   ```bat
   hf download SuperLogic/Qwen4-35B-A3B-GGUF-Flash2 --local-dir models\qwen4 ^
     --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf" ^
               "packs/*" ^
               "dflash2/dflash2-q4_0-sel4.pack" ^
               "dflash2/expert-profile-40x256.bin" ^
               "mmproj-BF16.gguf"

   hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF --local-dir models\qwen4\standard ^
     --include "*00002-of-00002.gguf"
   ```

3. **改配置** `configs\llmserver-qwen4.json` 里这 6 处路径：

   ```
   --pack            <模型目录>\packs\qwen4-gsq-iq3xxs
   --native          <模型目录>\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf
   --ple-gguf        <模型目录>\standard\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
   --expert-profile  <模型目录>\dflash2\expert-profile-40x256.bin
   "tokenizer"       <模型目录>\packs\qwen4-gsq-iq3xxs\tokenizer
   "dflash2.pack"    <模型目录>\dflash2\dflash2-q4_0-sel4.pack
   ```

4. **装 Python 依赖**（Python 3.12+，3.14.3 实测）：

   ```bat
   pip install -r run\terminal\requirements.txt
   ```

5. **双击两个 bat**：`llmserver.bat` 起服务，`run\llmchat\llmchat.bat` 聊天。服务在
   `http://127.0.0.1:18080/v1`（OpenAI 协议）、`/v1/messages`（Anthropic 协议），
   浏览器打开 `http://127.0.0.1:18080/` 直接聊。首次启动要填专家缓存（约 3 GiB），
   机器会卡一两分钟，属正常。

`--prefill 6144` 是写死的数字，不是 `auto`。auto 按 32K prompt 规划，在这张卡上会挑
7168-8192；配上 2760 槽的专家缓存，8GB 显存不够，启动死在
`prefill: host buffers or events for a chunk of 7168 tokens`。6144 是 fused kernel 的门槛
（40 层里 39 层走融合内核），填充速度与 7168 实测相同，压住它不损失什么。

### 关键改动

| # | 改动 | 参数 | 效果 |
| --- | --- | --- | --- |
| 1 | 专家槽按层均分 | `--expert-cache-per-layer` | 命中率 **46% → 87%**（默认按到达顺序发槽，位置 0 的专家吃掉大半） |
| 2 | KV 主体进 pinned RAM | `--kv-resident 8192` | 显存只留 173 MiB，2.5 GiB 在内存；槽 **845 → 3169** |
| 3 | KV 保持 fp16 | `--kv fp16` | int8 不走 tensor core：同 prompt **59.7 vs 49.0** |
| 4 | 卡外专家全部驻留 | `--ram-experts-gb 12` | 覆盖 11.3 GiB → **0 次读盘** |
| 5 | 显存留 ~900 MiB | `--vram-reserve-mib 900` | 0 空闲会触发 WDDM 换页；余量比槽数更值钱。812 时槽涨到 2760，7168 token 的 prefill 环就放不下了 |
| 6 | 草稿置信度 0.7 | `user_args: ["--draft-conf", "0.7"]` | DFlash2 在 Qwen4 上会偏离，0.7 拒掉坏窗口且不掉速。必须放 `user_args`——`drafting.apply` 会把 `args` 里的值剥掉，再按显存估算重填 |
| 7 | 文本级双草稿 | DFlash2 + `--suffix-draft 4 --lookup-chain 4 --lookup-sizes 4,8` | 接受率 **60–68%** |

死路：`--kv-grow` 不能和 `--ram-experts-gb` 共存；MTP 头在这张卡上实吃 **1991 MiB**；
`auto` 会把 prefill chunk 放大到 7168-8192，8 GB 卡上 prefill 环形缓冲装不下，必须写死 `--prefill 6144`。

### 运行环境需求

| | 要求 |
| --- | --- |
| 显卡 | NVIDIA，8 GB 显存以上（sm_89 以上），驱动 621.47 实测 |
| 内存 | 32 GB —— 2.5 GiB KV + 12 GiB 专家 + 页缓存 |
| 系统 / Python | Windows 10/11；Python 3.12+（`run\terminal\requirements.txt`），3.14.3 实测 |
| CUDA | 不用装，CUDA 12 运行时 DLL 已在 `engine\` 里 |
| 磁盘 | 模型资产约 30 GB |

---

## License

MIT, inherited from Strata. The engine is
[saatvik-viniak/Strata](https://github.com/saatvik-viniak/Strata); this repository
carries the Qwen4 tuning, the runtime packaging and the measured numbers above.
