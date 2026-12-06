# Qwen4 35B-A3B recurrent depth (Loop T=3)

A 22.8 MB sidecar from `sliderforthewin/Looped-Qwen4-35B-A3B` (`sushi/default_t3`,
sha256 `c589e2b9…`) turns the frozen model's core (L12..L27) into a recurrence: three passes over the
core, a 4-stream workspace entry from the L27 exit back into L12, and four cross-pass mixers at
L15/19/23/27.  Nothing in the base weights changes, so the adapter is small and the engine needs no
retraining.

Reference: `jasontitus/loopedqwen` — `plugins/looped_qwen38/plugin.zig` (mlx-serve) is the runtime this
port follows; `loop_math.py` is the torch reference.

## Engine

`engine-loop/strata-poly.exe` is our own build of PolyStrata `main` (not the 0.2.20 release package):
CUDA 13.0.88, sm_89, MSVC 14.44, 54 MB.

Recipe:

1. `F:/qwen27b/cuda13toolkit/root/nvidia/cu13` holds the CUDA 13.0 toolkit (compiler, headers, cudart)
   but no cuBLAS.  cuBLAS 13 headers and DLLs come from the `nvidia-cublas-cu13` wheel in
   `F:/qwen27b/strata-poly/terminal/.venv/Lib/site-packages/nvidia/cu13`.
2. Import libraries are generated from the shipped DLLs (`E:/cuda13-implib/`):
   `dumpbin /exports cublas64_13.dll` → `.def` (name = last column) → `lib /def:… /machine:x64`.
   Copy `cublas.lib` / `cublasLt.lib` into the toolkit's `lib/x64`.
3. `cmake -S engine -B build-loop13 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl.exe
   -DCMAKE_CUDA_COMPILER=…/cu13/bin/nvcc.exe -DCUDAToolkit_ROOT=…/cu13 -DSTRATA_ENABLE_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_POLY=ON -DSTRATA_PORTABLE=ON`

Runtime needs `cublas64_13.dll` + `cublasLt64_13.dll` (`E:/qwen4/vendor/strata-0174/engine`) and `cudart64_13.dll`
(`…/cu13/bin/x86_64`) on PATH — both are in the config's `lib_dirs`.

## The bridges (what the port had to match)

Per extra pass `p`, with `anchor` = the **prelude's** output for this token (captured once, before pass 0
runs — not the residual as a pass begins) and `m_prev` = the pass before's exit:

- workspace entry at L12: `out = anchor + gs_p·(ŝ − anchor) + tanh(gm_p)·D`, where
  `D = rms_match(cat(ns, norm_a(anchor)) · A · B, anchor)` and `ns = norm_s(m_prev)` is the **unscaled**
  norm (only `ŝ` is RMS-matched).  The sidecar sets `delta_rms_match`, so `D` is matched to the anchor's
  RMS and the gate goes through tanh; `--no-q4-loop-delta-rms` is the mlx plugin's plain `gm_p·delta`.
- mixer before each of L15/19/23/27: `out = one_plus_dκ_p · x + γ_p · (norm(m_prev) · A · B)`,
  using **the same `m_prev`** for all four (sidecar key `mixer_source = core_exit`).
- `gs_p`, `gm_p`, `γ_p`, `one_plus_dκ_p` are **per pass** (`pass.1.*`, `pass.2.*`) — summing them across
  passes garbles T=3 outright.  Rank 128, cotangent 4 × 2048 floats.

Each bridge is three CUDA kernels on the layer's stream (`engine/src/poly/qwen4_loop.cu`): grouped
RMSNorm, rank-128 projection, in-place apply.  The host implementation in `qwen4_loop.hpp` is the
reference (`--no-q4-loop-gpu`); it is ~1.9× slower because of the 2 × 4 × 2048 float round trips.

## The official engine's own Loop (public source)

`Niko1221/Strata` ships `engine/src/q4lite/q4_loop.cu` and `q4_engine.cu` — the Loop that `strata launch --loop`
runs (a different adapter, `strata_dual_coda_loop_v1`).  Two facts from it matter here:

- the extra passes **reuse pass 0's KV cache and recurrent state**; there is no per-pass slot set;
- the engine turns its decode graphs off while the Loop runs (`I.graphs = false`).

Its mixer is `h += sigmoid(gate)·up(silu(down(rms(m_prev − h)·(1+norm))))` per core layer with one RMS over the
whole `hc·D` vector, and it works on `[N, hc·D]` — every token of a call, as ours now does.

Following it, our configs pass `--no-q4-loop-pass-kv`: the three slot sets halved the resident experts (2090 of
10496) and cost the hit rate; one set restores it (4200 -> 3767 experts on IQ2).

## Pass state

`loopedqwen` gives every pass of the core its own KV and GatedDeltaNet slots (80 for T=2, 96 for T=3).
We do the same (`--no-q4-loop-pass-kv` reverts to one shared set):

- recurrent state: extra slots carved out of `state_` (so snapshot / conversation-cache offsets stay
  valid), counted by `recurrent_floats()`;
- attention: one extra `kv_alloc()` set a pass for q4_0 / q8_0 / f16, mapped only as the sequence
  grows, so a 4K conversation pays ~16 MB a pass and 128K pays ~0.5 GB;
- CUDA graphs are forced off while the slots differ (a replay would bake pass 0's pointers).

## Flags

```
--q4-loop-adapter FILE        sidecar (.safetensors)
--q4-loop-passes 1|2|3        1 = stock
--no-q4-loop-workspace        drop the L27→L12 entry
--no-q4-loop-mixers           drop the L15/19/23/27 mixers
--no-q4-loop-pass-kv          one KV / state set for all passes
--no-q4-loop-gpu              host bridge (reference path)
--q4-loop-nograph             keep graphs off (default off anyway with per-pass slots)
--no-q4-loop-verbose
```

## Measured (RTX 4060 Laptop 8 GB, 31.3 GB RAM, Qwen4 UD-IQ2_XXS, 4K)

| config | decode |
|---|---|
| no Loop (PolyStrata 0.1.66 package, tuned) | 68.8 tok/s |
| Loop T=3, host bridge | 23.0 tok/s |
| Loop T=3, GPU bridge (before per-pass KV) | 44.3 tok/s |
| Loop T=3, GPU bridge + per-pass KV | 34–40 tok/s |
| Loop T=2, official 0.1.74 + coda-LoRA sidecar | 25.1 tok/s |

Same prompt gives 391 throughout; the sky question stays coherent.  No quality benchmark (LCB / AIME)
has been run here, so the published gains (+18.3pp LiveCodeBench v6, +5.7pp on 8 suites) are the
author's, not ours.

## Fixed after the first runs (the output degenerated into repetition)

Three real errors, each enough to make the recurrence feed itself instead of the model's own states:

1. the anchor was the residual *as the pass began* (i.e. the previous pass's exit) instead of the
   prelude's output — pass 2 mixed the recurrence against its own previous result;
2. the rank projection read the RMS-matched `ns` instead of the raw `norm_s(m_prev)`;
3. `delta_rms_match` was ignored, so the injected delta had the wrong magnitude;
4. **the bridges ran on the first token of a call only**.  One engine call covers a whole prompt chunk
   (`prompt_batch` defaults to 1024), so every token past the first went through the core three times with
   no workspace and no mixer injection.  The kernels are now `(token, stream)` shaped and the scratch is
   `rows` wide; `prompt_batch` is clamped to 128 tokens while the loop runs (~25 MiB of bridge scratch).

## The crash: dynamic expert swapping

With the bridges in place, a call sequence died after a few requests with `router: an illegal memory
access`.  It was not the loop: it was the async expert swap path (`--expert-swaps`, the default) merging
into a layer whose KV/state pointers change every pass.  `--expert-swaps 0` (a static VRAM expert cache)
plus `--stage-ring 1` is stable: 7 of 7 runs on the warehouse prompt giving the right totals.  With
`--expert-swaps 2` it no longer dies but two of five runs got a total wrong, so the swap merge is also
what was costing accuracy.  The production config therefore runs the static cache and no approximations
(`--tail-skip`, `--defer-rank`, `STRATA_ROUTE_PRIOR`, `STRATA_PREFILL_CPU_SHARE` all off).

## Gaps

- On the warehouse-arithmetic prompt the looped model put Rack C at 68 kg where stock says 64 kg (A and B
  agree).  One sample, but the first sign that T=3 on IQ4 shifts arithmetic a little; no benchmark yet.

- Attention KV growth and the per-pass slots are only tested at 4K; 128K conversations are untested.
- With thinking on, this sidecar sometimes never emits the closing think token, so `reasoning_content` comes
  back empty and the thinking text lands in `content`
  (`chat_template_kwargs: {"enable_thinking": false}` gives clean answers).
- `--no-q4-loop-pass-kv` plus `--q4-loop-nograph` off is untested (graphs + shared slots).
- The engine source lives in `E:/qwen4/src/poly` (a tarball, not a git tree); only the exe and this doc are
  in the repository.
