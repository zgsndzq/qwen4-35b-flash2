# Qwen4-35B-A3B Flash2 — Windows x64

Portable Windows build of the Strata Flash2 engine behind the measured
**111.5 tok/s at 247K context on an RTX 4060 Laptop 8 GB**, and
**~200 tok/s on real code edits**. One runtime, **four model cards**.

You install **Python 3.12+** yourself (`pip install -r terminal\requirements.txt`);
everything else is here: the engine and the CUDA 12 DLLs in `bin\`, the HTTP
server and chat client in `terminal\` and `llmchat\`. No CUDA toolkit, no Visual
Studio, no compiler.

## What is in the archive

```
bin\          strata.exe, the CUDA 12 + MSVC DLLs it loads, BUILD.json
runtime\      the launchers, the four configs and test.bat — all in one folder
terminal\     serve (HTTP server), strata_cli, strata_control, data, tools
llmchat\      the terminal chat client
models\       empty; put the weights here (models\qwen4\...)
README.md  VERSION  SHA256SUMS.txt
```

Each config names its model folder **once**, in `model_root`; every model path
inside it is a bare name relative to that root. Moving the weights means editing
`model_root` only.

## Four model cards, one engine

Every card uses the same engine and accelerator; only the weights and the
drafter change. Start one with the matching launcher in `runtime\`:

| Launcher | Config | Weights | Drafter | Speed |
| --- | --- | --- | --- | --- |
| `llmserver.bat` | `llmserver.json` | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | 111 tok/s chat · 200 tok/s edits |
| `llmserver-mtp.bat` | `llmserver-mtp.json` | the same Qwen4 weights | **MTP** (draft head inside shard 1) | chat envelope, no extra drafter download |
| `llmserver-swift.bat` | `llmserver-swift.json` | UkisAI **Swift**-Qwen4-35B-A3B (engine-adapted) | DFlash2 | reasoning-efficient finetune |
| `llmserver-abliterated.bat` | `llmserver-abliterated.json` | SC117 **abliterated** Qwen4-35B-A3B (engine-adapted) | DFlash2 | same tuning, uncensored weights |

All four share the 300K context / fp16 KV / WIN16 / copy-drafter tuning. Only one
server holds port 18080 at a time; each launcher stops the previous one.

> ⚠️ The abliterated weights are **SC117's**; we only added acceleration
> integration. That build has substantially reduced safety alignment and will
> comply with requests the original Qwen4-35B-A3B refuses.

## Requirements

| | Need |
| --- | --- |
| GPU | NVIDIA **sm_89 (RTX 40 series)**, 8 GB VRAM or more |
| RAM | 32 GB |
| OS | Windows 10/11 x64 |
| Driver | 621.47 tested; a recent CUDA 12 driver is required |
| Disk | about 30 GB for one set of weights, plus this archive |
| CPU | AVX2 (the engine is the AVX build) |

This binary is compiled for **sm_89 only**. It will not start on RTX 30
(sm_86), RTX 50 (sm_120), GTX 10/16 or datacenter cards.

## 1. Install the Python side, once

```bat
pip install -r terminal\requirements.txt
```

## 2. Download the weights for the card you want

Weights are not in the archive. The default Qwen4 + DFlash2 card:

```bat
hf download SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF --local-dir models\qwen4 ^
  --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf" ^
            "alesha-pack/*" ^
            "dflash2/dflash2-q4_0-sel4.pack" ^
            "dflash2/expert-profile-40x256.bin" ^
            "standard/*00002-of-00002.gguf"
```

About 28.7 GB. The MTP card reuses the same Qwen4 weights (draft head is inside
shard 1, nothing extra). Swift and abliterated have their own repos — see the
model-card table in the project README. Keep the layout the download makes
(`alesha-pack\`, `dflash2\`, `standard\`, ...) under `models\qwen4\`: the configs
name those subfolders, so nothing else needs editing.

## 3. Run

```bat
runtime\llmserver.bat
```

The server listens on `http://127.0.0.1:18080`:

- Web chat: `http://127.0.0.1:18080/`
- OpenAI-compatible API: `http://127.0.0.1:18080/v1`
- Anthropic-compatible API: `http://127.0.0.1:18080/v1/messages`
- Health: `http://127.0.0.1:18080/health`

The first start fills the GPU expert cache and takes a minute or two. The log is
`runtime\logs\llmserver.log` (or `llmserver-<card>.log`).

## 4. Chat from a terminal

```bat
llmchat\llmchat.bat
```

`--once "question"` answers once and exits.

## License

The engine and server are MIT licensed; see `LICENSE`.
CUDA and the MSVC runtime are redistributed under their own terms; see
`licenses\CUDA.txt` and `licenses\MSVC.txt`.
The Qwen4 / Swift / abliterated weights keep the licence of their repositories.
