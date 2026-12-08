# Qwen4 Flash2 Windows x64 — portable build

The engine behind the Qwen4-35B-A3B 8 GB result, packaged with the whole run
tree so the environment matches the machine it was tuned on.

## Included

- Flash2 engine **{{ENGINE_VERSION}}**, CUDA 12, built for **sm_89 (RTX 40 series)**
- CUDA runtime DLLs and the MSVC runtime, so no toolkit or Visual Studio is needed
- self-contained Python 3.12 runtime, the Strata HTTP server and the `strata` CLI
- the whole run tree: `serve\`, `strata_cli\`, `strata_control\`, `tools\`,
  `docs\`, `app\`, `bench\`, `smoke\`, `terminal\`, `engine-src\`
- `llmchat\`, the terminal chat client
- `llmserver-qwen4.json`: the engine config, model paths in one place
- `llmserver.bat`: starts the server on port 18080

## Three steps

1. `hf download SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF --local-dir E:\models\qwen4 ...`
2. Edit the six paths in `llmserver-qwen4.json`
3. `llmserver.bat`, then `llmchat\llmchat.bat`

`README.md` has the exact download line and the six lines to edit.

## Measured on the reference laptop

RTX 4060 Laptop 8,188 MiB, Ryzen 7 8845H, 32 GB DDR5, Windows 11:

- 10,974 tokens in 121 s: **91.5 tok/s**
- prefill about **1,300 tok/s**
- GPU expert cache hit **88.2%**
- context **131,072** tokens, fp16 K/V, 2.5 GiB in pinned RAM

These are the reference numbers for this configuration. Speed on another
machine depends on the card, RAM and SSD.

## Not included

Model weights. About 28.7 GB of engine-specific files from
`SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF`; see `README.md`.

## Limits

- sm_89 binary only: RTX 40 series. Other architectures need another build.
- 8 GB VRAM minimum; 32 GB RAM for the 128K configuration.
- Windows only in this release. Linux and other CUDA architectures are not
  part of this asset.
