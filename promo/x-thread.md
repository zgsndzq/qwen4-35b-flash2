# X thread (copy-paste ready, post as a thread with the screenshot on tweet 1)

**Tweet 1:**
35B MoE at 153 tok/s on an 8 GB laptop GPU. Real session, not a loop. Open source, Windows zip, OpenAI-compatible API. 🧵
[attach: docs/copydrafter/nonthink-153toks-peak218.png]

**Tweet 2:**
The model: Qwen4-35B-A3B (3B active), IQ3_XXS experts. The trick isn't kernels — a decode window spends ~75% of its time waiting on experts (GPU-reach wait 29% + CPU miss experts 46%). Tune the expert supply, not the matmul.

**Tweet 3:**
Three things that moved the needle: DFlash2 speculative decoding + 16-wide lookup replay (most tokens never need a full pass), a 3200-slot VRAM expert cache with adaptive overlap, and low-fanout miss pruning (+13% decode: skip missed experts that serve only 1 token of a window).

**Tweet 4:**
Code edits on context the model already saw: ~300 tok/s (suffix drafter, 98.6% acceptance). 300K context: still 111 tok/s.

**Tweet 5:**
Engine + Windows zip (no build, no CUDA toolkit): https://github.com/zgsndzq/qwen4-35b-flash2
Weights: https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF
Full writeup incl. what did NOT work: docs/EXPERT-SPEED-REPORT.md
