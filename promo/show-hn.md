# Show HN (copy-paste ready)

**Title:**
Show HN: Qwen4-35B-A3B at 153 tok/s on an 8 GB laptop GPU (Windows zip, OpenAI API)

**Text:**

I packaged a tuned MoE inference engine so that a 35B model (Qwen4-35B-A3B, 3B active) runs at **153 tok/s average / 218 tok/s peak on an 8 GB laptop GPU** (RTX 4060), serving an OpenAI-compatible API on localhost. Windows zip is in Releases — no build, no CUDA toolkit, weights from Hugging Face.

Repo: https://github.com/zgsndzq/qwen4-35b-flash2
Weights: https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF
Bench screenshot (real session): https://raw.githubusercontent.com/zgsndzq/qwen4-35b-flash2/main/docs/copydrafter/nonthink-153toks-peak218.png

How it gets there:

- DFlash2 speculative decoding and a 16-wide lookup chain that replays accepted history, so most tokens never need a full forward pass
- A 3200-slot VRAM expert cache backed by a 10.9 GiB RAM copy, with adaptive overlap of expert swaps
- A pruning pass: missed experts that serve only one token of a verify window are skipped (+13% decode) — a decode window spends ~75% of its time waiting on experts, so expert supply is the bottleneck, not kernels

Also measured: ~300 tok/s code edits on context the model already saw, 111 tok/s at 300K context.

Limitations: Windows/NVIDIA (sm_89+) first, cold start takes a couple of minutes to map expert blobs, and quality is traded for speed via quantization. Bench script and raw numbers are in the repo, including the failures (zero-smem trellis kernels, generational cache scoring — no measurable gain).

Happy to answer questions about the expert cache design.
