# Qwen4-35B-A3B Flash2 — Windows x64

Portable Windows build of the Strata Flash2 engine used for the measured
**91.5 tok/s on an RTX 4060 Laptop 8 GB** result: Qwen4-35B-A3B IQ3_XXS,
128K context, fp16 K/V in pinned RAM, per-layer expert cache and DFlash2.

No Python, CUDA toolkit, Visual Studio or compiler is needed: the archive
carries its own Python runtime, the engine, the CUDA 12 DLLs it loads, the
server and the terminal client.

## Requirements

| | Need |
| --- | --- |
| GPU | NVIDIA **sm_89 (RTX 40 series)**, 8 GB VRAM or more |
| RAM | 32 GB |
| OS | Windows 10/11 x64 |
| Driver | 621.47 tested; a recent CUDA 12 driver is required |
| Disk | about 30 GB for the model files, plus this archive |
| CPU | AVX2 (the engine is the AVX build) |

This binary is compiled for **sm_89 only**. It will not start on RTX 30
(sm_86), RTX 50 (sm_120), GTX 10/16 or datacenter cards.

## 1. Download the model files

The weights are not in this archive. Download them anywhere, for example to
`E:\models\qwen4`:

```bat
hf download SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF --local-dir E:\models\qwen4 ^
  --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf" ^
            "packs/*" ^
            "dflash2/dflash2-q4_0-sel4.pack" ^
            "dflash2/expert-profile-40x256.bin" ^
            "standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"
```

That is about 28.7 GB: trunk-40 15.0 GB, pack 1.9 GB, PLE / n-gram table
11.5 GB, DFlash2 pack 213 MB and expert profile 84 MB.

## 2. Point `llmserver-qwen4.json` at them

Open `llmserver-qwen4.json` with Notepad and change the six paths; nothing
else in the file has to be touched:

```json
  "dflash2": { "pack": "E:/models/qwen4/dflash2/dflash2-q4_0-sel4.pack" },
  "tokenizer": "E:/models/qwen4/packs/qwen4-gsq-iq3xxs/tokenizer",
  "args": [ "--pack",           "E:/models/qwen4/packs/qwen4-gsq-iq3xxs",
            "--native",         "E:/models/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-trunk40.gguf",
            "--ple-gguf",       "E:/models/qwen4/standard/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf",
            "--expert-profile", "E:/models/qwen4/dflash2/expert-profile-40x256.bin" ]
```

Use `/` or `\\`, absolute or relative to this folder — both work. If the file
still holds the default `models/qwen4/...` paths, those mean "the weights sit
inside this package", which also works.

## 3. Run

```bat
llmserver.bat
```

The server listens on `http://127.0.0.1:18080`:

- Web chat: `http://127.0.0.1:18080/`
- OpenAI-compatible API: `http://127.0.0.1:18080/v1`
- Health: `http://127.0.0.1:18080/health`

The first start fills the GPU expert cache and takes about a minute. The log
is `logs\strata-qwen4.log`.

## 4. Chat from a terminal

```bat
llmchat\llmchat.bat
```

Streaming output, session slots, `/help` for the commands. It reads
`llmchat\config.json`, where `base_url` is already
`http://127.0.0.1:18080`. `--once "question"` answers one question and
exits, `--no-tui` gives plain line input.

## What is inside

| Path | What it is |
| --- | --- |
| `engine\strata.exe` | Flash2 engine, {{ENGINE_VERSION}}, CUDA 12, sm_89 |
| `engine\*.dll` | CUDA 12 and MSVC runtime the engine loads |
| `llmserver-qwen4.json` | engine config: model paths, 128K, fp16 KV, DFlash2, draft-conf 0.7 |
| `llmserver.bat` | starts the server on port 18080 |
| `llmchat\` | terminal chat client, `llmchat.bat` starts it |
| `python\` | bundled CPython 3.12 and runtime packages |
| `serve\` | Strata's OpenAI-compatible HTTP server |
| `strata_cli\`, `strata_control\` | the `strata` command line and its control code |
| `docs\`, `app\`, `bench\`, `tools\`, `smoke\` | the rest of the run tree, unchanged |
| `engine-src\` | engine C++ sources |

Model files are intentionally separate: 28.7 GB, licensed by their authors.

## License

The engine and server are MIT licensed; see `LICENSE`.
CUDA and the MSVC runtime are redistributed under their own terms; see
`licenses\CUDA.txt` and `licenses\MSVC.txt`.
The Qwen4 weights keep the licence of the model and quantization
repositories they come from.
