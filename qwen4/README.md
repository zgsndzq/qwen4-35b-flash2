# qwen4-local

Our overlay on `Niko1221/Strata`. The engine checkout stays as close to upstream
as possible; everything ours lives here.

```
src/qwen4/                   this directory, our code
  README.md                  this file
  VENDOR.md                  base commit, patches, update rules
  features.ini               our build / patch switches
  patches/                   only real source patches, if any
  tools/
    features.py              INI reader (env vars + argv)
    check_features.py        every key must still have a reader
    build_qwen4.py           features.ini -> CMake -> artifact

strata/                      Niko1221/Strata checkout, branch qwen4-local
  engine/                    upstream engine source, the build input
```

The two are separate on purpose: the fork can be reset, re-cloned or rebased
without touching a line of ours. `build_qwen4.py` and `check_features.py` find
the engine through `QWEN4_FORK` (default `E:/qwen4/strata`), so a checkout
anywhere else works with `--fork D:/path/to/Strata`.

## Build

```bat
cd E:\qwen4
python src\qwen4\tools\check_features.py --verbose
python src\qwen4\tools\build_qwen4.py
```

Artifacts go to `E:/qwen4/artifacts/strata-qwen4-<commit>-avx.exe` with a
`.BUILD.json` manifest recording the engine commit, branch and every switch.
The build script does not start the server.

## Update

1. `git -C E:/qwen4/strata fetch origin`
2. Inspect only engine-relevant commits (generate, prefill, CUDA kernels, CMake).
3. Rebase `qwen4-local` onto the new pinned `origin/main`.
4. `check_features.py --verbose` must report 0 dead switches.
5. Build and compare 3K / 45K / 128K prefill+decode against the golden binary.
6. Keep the previous artifact; never overwrite the golden binary.

Launch numbers are **not** here. They live in
`E:/qwen4/run/llmserver-qwen4-alesha.json` (current) and
`E:/qwen4/run/llmserver-qwen4-poly-iq4.json` (frozen no-draft fallback, needs
the deleted `run/engine-loop/` binary).
