import io

p = 'docs/QWEN4_LOOP_T3.md'
s = open(p, encoding='utf-8').read()

old = """Per extra pass `p`, with `anchor` = the pass's core input and `m_prev` = the pass before's exit:

- workspace entry at L12: `out = anchor + gs_p·(ŝ − anchor) + gm_p·(cat(ŝ, norm_a(anchor)) · A · B)`,
  where `ŝ` is `norm_s(m_prev)` scaled per stream to the anchor's RMS (`rms_match`)."""
new = """Per extra pass `p`, with `anchor` = the **prelude's** output for this token (captured once, before pass 0
runs — not the residual as a pass begins) and `m_prev` = the pass before's exit:

- workspace entry at L12: `out = anchor + gs_p·(ŝ − anchor) + tanh(gm_p)·D`, where
  `D = rms_match(cat(ns, norm_a(anchor)) · A · B, anchor)` and `ns = norm_s(m_prev)` is the **unscaled**
  norm (only `ŝ` is RMS-matched).  The sidecar sets `delta_rms_match`, so `D` is matched to the anchor's
  RMS and the gate goes through tanh; `--no-q4-loop-delta-rms` is the mlx plugin's plain `gm_p·delta`."""

old2 = """## Gaps

- Attention KV growth and the per-pass slots are only tested at 4K; 128K conversations are untested.
- `delta_rms_match = true` in the sidecar metadata is not applied (the mlx plugin does not apply it
  either; `loop_math.py` does).  If the mlx numbers do not reproduce, that is the first knob.
- `--no-q4-loop-pass-kv` plus `--q4-loop-nograph` off is untested (graphs + shared slots)."""
new2 = """## Fixed after the first runs (the output degenerated into repetition)

Three real errors, each enough to make the recurrence feed itself instead of the model's own states:

1. the anchor was the residual *as the pass began* (i.e. the previous pass's exit) instead of the
   prelude's output — pass 2 mixed the recurrence against its own previous result;
2. the rank projection read the RMS-matched `ns` instead of the raw `norm_s(m_prev)`;
3. `delta_rms_match` was ignored, so the injected delta had the wrong magnitude.

## Gaps

- Attention KV growth and the per-pass slots are only tested at 4K; 128K conversations are untested.
- With thinking on, this sidecar sometimes never emits the closing think token, so `reasoning_content` comes
  back empty and the thinking text lands in `content`
  (`chat_template_kwargs: {"enable_thinking": false}` gives clean answers).
- `--no-q4-loop-pass-kv` plus `--q4-loop-nograph` off is untested (graphs + shared slots).
- The engine source lives in `E:/polystrata-src` (a tarball, not a git tree); only the exe and this doc are
  in the repository."""

assert old in s, 'bridges paragraph missing'
s = s.replace(old, new, 1)
assert old2 in s, 'gaps paragraph missing'
s = s.replace(old2, new2, 1)
open(p, 'w', encoding='utf-8').write(s)
print('doc updated')
