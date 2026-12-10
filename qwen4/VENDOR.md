# qwen4-local vendor record

- Upstream: `Niko1221/Strata`
- Base commit: `3c18849d` (main, 2026-12-08)
- Engine version: `0.1.75.2`
- Local branch: `qwen4-local`
- Golden fallback: `E:/qwen4/artifacts/strata-0.1.75.2-avx-golden-20261207.exe`
  (known good: 76.6 tok/s at 32K, fp16 KV, DFlash2)

## What we take from side branches

**Nothing right now.** Niko main already carries the equivalent code:

- The `far` local and the KV-lend block from alesha PR #20 do not exist on this
  base; only its `/STACK:33554432` is useful, and `build_qwen4.py` sets that
  itself (`QWEN4_BUILD_STACK_MB`).
- Niko main already has the DFlash2 `--prefill-head-alias` path and a stricter
  head guard than alesha PR #18, so there is no patch to apply.

`#19` (IQ4XS fused down) waits until we switch to UD-IQ4_XS.
`#21` (split taps) is not used: one GPU.
`sm86` gating is not used: sm_89.

The patch switches stay in `features.ini` at `0` so `check_features.py` keeps
tracking them; flip one to `1` only when a patch is actually applied.

## Build

```bat
cd E:\qwen4\strata
python qwen4\tools\check_features.py --verbose
python qwen4\tools\build_qwen4.py
```

The build script sets the MSVC/SDK/CUDA environment itself. It writes the
artifact and a `.BUILD.json` manifest to `E:/qwen4/artifacts/`.

## Update rule

1. `git fetch origin && git log --oneline main..origin/main`
2. Only follow `engine/src/program/generate.cpp`, `engine/src/prefill/*`,
   `engine/src/kernels/cuda/*`, `engine/CMakeLists.txt`.
3. Rebase `qwen4-local` on the pinned commit, or cherry-pick the two patches
   above if they are still outside main.
4. Run `check_features.py --verbose`; every switch must still have a reader.
5. Build, then compare 3K / 45K / 128K prefill and decode against the golden
   binary. Do not overwrite the golden binary.

## Launch numbers

They do not live here. `E:/qwen4/run/llmserver-qwen4-alesha.json` is the
current profile; `llmserver-qwen4-poly-iq4.json` is the frozen no-draft
fallback.
