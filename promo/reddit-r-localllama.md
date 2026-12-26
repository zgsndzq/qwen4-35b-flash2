# r/LocalLLaMA post (copy-paste ready)

**Title:**
I run Qwen4-35B-A3B at 153 tok/s on an 8GB laptop GPU (RTX 4060, IQ3_XXS + speculative decoding) — engine + weights released

**Body:**

I've been tuning a MoE inference engine for low-VRAM laptops and got Qwen4-35B-A3B (35B total / 3B active, IQ3_XXS experts) to **153 tok/s average, 217 tok/s 3-second peak** on an RTX 4060 Laptop 8GB — measured in a real session, not a synthetic loop:

![153 tok/s](https://raw.githubusercontent.com/zgsndzq/qwen4-35b-flash2/main/docs/copydrafter/nonthink-153toks-peak218.png)

**What it is:** a tuned Strata v0.2.40 build with DFlash2 speculative decoding + a 16-wide lookup chain (suffix drafter replays accepted history), plus a new low-fanout miss pruning pass that skips missed experts serving only 1 token of a verify window (+13% decode, 72.5 → 83 tok/s on the bench). Code edits on context the model already saw hit **~300 tok/s** (suffix drafter accepts 98.6% of proposals).

**Where the time goes (why this works):** one decode window spends ~75% waiting on experts — GPU-reach wait (29%) + CPU computing missed experts from DRAM (46%, ~1.38 MiB per miss). So the tuning is all about expert supply: 3200-slot VRAM expert cache, 10.9 GiB RAM copy, adaptive overlap, and skipping the experts that contribute almost nothing.

**Honest caveats:** IQ3_XXS experts (quality trade vs Q8), the 153 number is non-thinking mode with a warm context, and it's Windows-first (NVIDIA sm_89+). Cold start maps ~15GB of blobs and takes a couple of minutes. For comparison, Berkeley's FreeToken hits 39 tok/s on the same laptop GPU without speculative decoding — different weight format and no drafter, so not apples-to-apples, but it shows what the memory wall does on this hardware.

**Repo (Windows zip in Releases, OpenAI-compatible API, 3-step setup):**
https://github.com/zgsndzq/qwen4-35b-flash2

**Weights (GGUF, 4 variants incl. abliterated):**
https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF

Bench script is in the repo (`_exp_bench.py`) — happy to share raw logs. AMA about the expert cache design; the low-fanout pruning writeup is in docs/EXPERT-SPEED-REPORT.md.
