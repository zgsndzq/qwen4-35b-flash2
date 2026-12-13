# Qwen4 Flash2 Windows x64 — portable build, four model cards

The engine behind the Qwen4-35B-A3B 8 GB result (**111 tok/s at 247K context**,
**~200 tok/s on real code edits**), packaged with the whole run tree so the
environment matches the machine it was tuned on.

## Included

- Flash2 engine **{{ENGINE_VERSION}}**, CUDA 12, built for **sm_89 (RTX 40 series)**, in `bin\`
- CUDA runtime DLLs and the MSVC runtime, so no toolkit or Visual Studio is needed
- the program files in `terminal\` and `llmchat\`; the launchers and configs in one `runtime\` folder
- the configs name the model folder **once** (`model_root`); every model path is a bare name under it
- **four configs + four launchers on one engine**:
  - `llmserver.bat` / `llmserver.json` — Qwen4-35B-A3B + DFlash2 (the measured config)
  - `llmserver-mtp.bat` / `llmserver-mtp.json` — same weights, model's built-in MTP drafter
  - `llmserver-swift.bat` / `llmserver-swift.json` — UkisAI Swift-Qwen4 finetune + DFlash2
  - `llmserver-abliterated.bat` / `llmserver-abliterated.json` — SC117 abliterated Qwen4 + DFlash2

## Three steps

1. `pip install -r terminal\requirements.txt` (Python 3.12+, installed by you)
2. `hf download` the weights for the card you want into `models\qwen4\` (see `README.md`)
3. `runtime\llmserver.bat`, then `llmchat\llmchat.bat`

## Measured on the reference laptop

RTX 4060 Laptop 8,188 MiB, Ryzen 7 8845H, 32 GB DDR5, Windows 11, 300K config:

- 247K context: **111.5 tok/s** decode, 71.6% GPU expert hit
- real code edits (chess.html): **~200 tok/s**, 2.2× vs fresh generation
- prefill about **1,300 tok/s**

These are the reference numbers. Speed on another machine depends on the
card, RAM and SSD.

## Not included

Model weights. About 28.7 GB per set, from the model's own Hugging Face repo;
see `README.md`.

## Limits

- sm_89 binary only: RTX 40 series. Other architectures need another build.
- 8 GB VRAM minimum; 32 GB RAM for the 300K configuration.
- Windows only in this release. One card at a time on port 18080.
