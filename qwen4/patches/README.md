# patches

Our fork keeps as few source edits as possible. Prefer cherry-picks from an
upstream branch over hand edits; a hand edit has no commit message to find
after the next merge.

Current state: **no source patch is applied**. Niko main already has the code
the two alesha PRs were adding; only the linker stack size is ours, and that is
a build flag (`QWEN4_BUILD_STACK_MB`), not a patch.

| Switch | Source | State |
|---|---|---|
| `QWEN4_PATCH_MSVC_FAR_STACK` | alesha #20 | 0: base has no `far`/KV-lend block; `/STACK` is a build flag |
| `QWEN4_PATCH_DFLASH2_PREFILL_ALIAS` | alesha #18 | 0: Niko main already has it |
| `QWEN4_PATCH_IQ4XS_FUSED_DOWN` | alesha #19 | 0: only when the model becomes UD-IQ4_XS |
| `QWEN4_PATCH_DFLASH2_SPLIT_TAPS` | alesha #21 | 0: single GPU |

When a patch is actually applied, keep its switch `1` and make
`check_features.py` pass. When upstream absorbs it, flip to `0` and delete the
local patch; do not keep a duplicate edit.
