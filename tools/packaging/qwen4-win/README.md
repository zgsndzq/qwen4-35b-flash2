# Qwen4-35B-A3B Flash2 — Windows x64

Portable Windows build of the Strata Flash2 engine behind the measured
**111.5 tok/s at 247K context on an RTX 4060 Laptop 8 GB**, and
**~200 tok/s on real code edits**. One runtime, **four model cards**.

You install **Python 3.12+** yourself (`pip install -r runtime/terminal/requirements.txt`);
everything else is here: the engine, the CUDA 12 DLLs it loads, the HTTP server
and the terminal client. No CUDA toolkit, Visual Studio or compiler needed.

## Four model cards, one engine

Every card uses the same engine and accelerator; only the weights and the
drafter change. Double-click the launcher, then `llmchat\llmchat.bat`.

| Launcher | Config | Weights | Drafter | Speed |
| --- | --- | --- | --- | --- |
| `llmserver.bat` | `llmserver.json` | Qwen4-35B-A3B, GSQ-RCO IQ3_XXS, trunk-40 | **DFlash2** | 111 tok/s chat · 200 tok/s edits |
| `llmserver-mtp.bat` | `llmserver-mtp.json` | the same Qwen4 weights | **MTP** (draft head inside shard 1) | chat envelope, no extra drafter download |
| `llmserver-swift.bat` | `llmserver-swift.json` | UkisAI **Swift**-Qwen4-35B-A3B (engine-adapted) | DFlash2 | reasoning-efficient finetune |
| `llmserver-abliterated.bat` | `llmserver-abliterated.json` | SC117 **abliterated** Qwen4-35B-A3B (engine-adapted) | DFlash2 | same tuning, uncensored weights |

All four share the 300K context / fp16 KV / WIN16 / copy-drafter tuning.
The engine integration is model-agnostic: Qwen4, Swift and abliterated weights
run through the same verification and drafting pipeline without touching the
engine. Only one server can hold port 18080 at a time — stop one before
starting another (the launcher does this for you).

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

## 1. Download the model files

Weights are not in the archive. Each card has its own Hugging Face repo;
download the one you want, e.g. for the default Qwen4 + DFlash2 card:

```bat
hf download SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF --local-dir E:\models\qwen4 ^
  --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf" ^
            "packs/*" ^
            "dflash2/dflash2-q4_0-sel4.pack" ^
            "dflash2/expert-profile-40x256.bin" ^
            "standard/*00002-of-00002.gguf"
```

About 28.7 GB. For the other cards, see the model-card table in the project
README (`README.md` next to this package's source): Swift and abliterated
repos are listed there. The MTP card reuses the Qwen4 weights — no second
download, the draft head is already in shard 1.

## 2. Point the config at them

Each launcher in `runtime\` loads its matching config in `runtime\configs\`.
Open the one you use with Notepad and set the model paths to where you
downloaded them; nothing else needs editing. The defaults point at
`models\qwen4\...` in the package root, which also works if you put the
weights there.

First install the Python side once:

```bat
pip install -r runtime\terminal\requirements.txt
```

## 3. Run

```bat
runtime\llmserver.bat
```

The server listens on `http://127.0.0.1:18080`:

- Web chat: `http://127.0.0.1:18080/`
- OpenAI-compatible API: `http://127.0.0.1:18080/v1`
- Anthropic-compatible API: `http://127.0.0.1:18080/v1/messages`
- Health: `http://127.0.0.1:18080/health`

The first start fills the GPU expert cache and takes about a minute. The log
is `runtime\logs\strata-*.log`.

## 4. Chat from a terminal

```bat
runtime\llmchat\llmchat.bat
```

Streaming output, session slots, `/help` for commands. `--once "question"`
answers once and exits.

## What is inside

| Path | What it is |
| --- | --- |
| `engine\strata.exe` | Flash2 engine, {{ENGINE_VERSION}}, CUDA 12, sm_89 |
| `engine\*.dll` | CUDA 12 and MSVC runtime the engine loads |
| `runtime\configs\llmserver*.json` | four engine configs — Qwen4 / MTP / Swift / abliterated |
| `runtime\llmserver*.bat` | four launchers, one per model card, all on port 18080 |
| `runtime\terminal\serve\` | Strata's OpenAI-compatible HTTP server |
| `runtime\llmchat\` | terminal chat client, `llmchat.bat` starts it |
| `runtime\terminal\` + `runtime\data\` | CLI, control code, runtime data, tools |

Python 3.12+ is not bundled — install it yourself and run the one `pip install`
line in section 2.

Model files are intentionally separate: licensed by their authors.

## License

The engine and server are MIT licensed; see `LICENSE`.
CUDA and the MSVC runtime are redistributed under their own terms; see
`licenses\CUDA.txt` and `licenses\MSVC.txt`.
The Qwen4 / Swift / abliterated weights keep the licence of their repositories.
