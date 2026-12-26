# r/LocalLLaMA post (copy-paste ready)

**Title:**
I run Qwen4-35B-A3B at 153 tok/s on an 8GB laptop GPU (RTX 4060) — engine + weights released

**Body:**

I've been tuning a MoE inference engine for low-VRAM laptops and got Qwen4-35B-A3B (35B total / 3B active, IQ3_XXS experts) to **153 tok/s average, 217 tok/s 3-second peak** on an RTX 4060 Laptop 8GB — measured in a real session, not a synthetic loop:

Screenshot: https://raw.githubusercontent.com/zgsndzq/qwen4-35b-flash2/main/docs/copydrafter/nonthink-153toks-peak218.png

**What it is:** a tuned engine with DFlash2 speculative decoding + a 16-wide lookup chain (suffix drafter replays accepted history), plus a low-fanout miss pruning pass that skips missed experts serving only 1 token of a verify window (+13% decode). Code edits on context the model already saw hit **~300 tok/s** (suffix drafter accepts 98.6% of proposals). 300K context: still 111 tok/s.

**Where the time goes (why this works):** one decode window spends ~75% waiting on experts — GPU-reach wait (29%) + CPU computing missed experts from DRAM (46%, ~1.38 MiB per miss). So the tuning is all about expert supply: 3200-slot VRAM expert cache, 10.9 GiB RAM copy, adaptive overlap, and skipping the experts that contribute almost nothing.

**Honest limits:** IQ3_XXS experts (quantization trade), 153 is non-thinking mode with a warm context, Windows-first (NVIDIA sm_89+), cold start maps ~15GB of blobs and takes a couple of minutes.

**Repo (Windows zip in Releases, OpenAI-compatible API, 3-step setup):**
https://github.com/zgsndzq/qwen4-35b-flash2

**Weights (GGUF, 4 variants incl. abliterated):**
https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF

Bench script is in the repo — happy to share raw logs. AMA about the expert cache design; the pruning writeup is in docs/EXPERT-SPEED-REPORT.md.
