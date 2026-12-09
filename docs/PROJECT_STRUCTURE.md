# qwen4 project structure

```
E:/qwen4/
  strata/        our fork of Niko1221/Strata, branch qwen4-local
  run/           runtime: server.py, launch scripts, llmserver-*.json, logs
  models/        model packs, DFlash2 pack, expert profile, PLE shards
  artifacts/     frozen binaries + build manifests (never overwrite golden)
  reference/     side-branch sources and external notes, not built
  archive/       retired sources/builds kept for rollback
  build/         CMake build trees (generated, safe to delete)
  src/           unrelated experiments (loopedqwen)
  docs/          project notes
```

## What is the mainline

`strata/` is a fork of **Niko1221/Strata main**, pinned to `3c18849d`
(engine 0.1.75.2). Our work lives on `qwen4-local`; side branches
(alesha-pro, saatvik, PolyStrata) are patch/reference sources only.

- `strata/features.ini` — build and patch switches
- `strata/qwen4/VENDOR.md` — base commit, update rules, what is ours
- `strata/qwen4/tools/build_qwen4.py` — features.ini -> CMake -> artifact
- `strata/qwen4/tools/check_features.py` — a switch with no reader is a dead feature

## What runs today

Current profile: `run/llmserver-qwen4-alesha.json`
(Fork/mmap pack, DFlash2, 128K, fp16 KV, 12GB RAM experts, `prefill auto:2048`).
It points at the frozen golden binary:

`artifacts/strata-0.1.75.2-avx-golden-20261207.exe`
(known good: 76.6 tok/s at 32K, 8GB profile).

No-draft fallback: `run/llmserver-qwen4-poly-iq4.json` (frozen PolyStrata binary).

## Update workflow

1. In `strata/`: `git fetch origin`, inspect only engine-relevant commits.
2. Rebase `qwen4-local` onto the new pinned `origin/main`.
3. `python qwen4/tools/check_features.py --verbose` -> must be 0 dead.
4. `python qwen4/tools/build_qwen4.py` -> artifact in `artifacts/`.
5. Compare 3K / 45K / 128K against the golden binary.
6. Change the `exe` in the run json only after the comparison passes.

## Rollback

Keep `artifacts/strata-0.1.75.2-avx-golden-20261207.exe` untouched. To roll
back, point the run json's `exe` at it and restart. Old sources are in
`archive/src-20261209/`; the PolyStrata reference is in `reference/poly-strata/`.
