# Quickstart (Windows, NVIDIA 8 GB+ VRAM)

This zip is a ready-to-run engine: `strata.exe`, CUDA 12 DLLs, the Python
API server and all tuned configs. No build, no CUDA toolkit install.

## 1. Get the weights (~21 GB total)

Download from Hugging Face into a `models\` folder **next to this zip's
`runtime\` folder** (keep the folder structure):

| File | Where it goes under `models\` |
|---|---|
| [Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) | `alesha-pack\` |
| tokenizer + pack (same HF repo, `packs\qwen4-gsq-iq3xxs\`) | `alesha-pack\packs\qwen4-gsq-iq3xxs\` |
| DFlash2 drafter pack (`dflash2-q4_0-sel4.pack`) | `dflash2\` |
| expert profile (`expert-profile-40x256.bin`) | `dflash2\` |
| ngram Q8_0 PLE gguf | `ngram\` |

Tip: `huggingface-cli download SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF --local-dir models`

## 2. Point the config at your models folder

Open `runtime\llmserver-model.json` and set `"model_root"` to your `models\`
folder (absolute path, or leave `models` for relative-to-repo):

```json
"model_root": "models"
```

## 3. Start

Double-click `runtime\llmserver.bat` (first start maps ~15 GB of expert
blobs and fills the GPU cache — the console says when it is ready).

- OpenAI-compatible API: `http://127.0.0.1:18080/v1/chat/completions`
- Any OpenAI client / OpenWebUI: just point it at `http://127.0.0.1:18080/v1`
- 3-slot parallel server: `runtime\llmserver-parallel.bat`

Measured on an RTX 4060 Laptop 8 GB: **153 tok/s** average, **218 tok/s**
3-second peak, 94.8% expert cache hit (non-thinking, real session).
Full report: [docs/EXPERT-SPEED-REPORT.md](docs/EXPERT-SPEED-REPORT.md).

## Requirements

- Windows 10/11 x64, NVIDIA GPU sm_89 or newer (RTX 30/40/50), 8 GB+ VRAM
- 32 GB system RAM recommended (10.9 GiB of expert blobs stay in RAM)
- ~35 GB free disk for weights
