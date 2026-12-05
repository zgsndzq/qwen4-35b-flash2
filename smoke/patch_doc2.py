import re

p = 'docs/QWEN4_LOOP_T3.md'
s = open(p, encoding='utf-8').read()

old = """1. the anchor was the residual *as the pass began* (i.e. the previous pass's exit) instead of the
   prelude's output — pass 2 mixed the recurrence against its own previous result;
2. the rank projection read the RMS-matched `ns` instead of the raw `norm_s(m_prev)`;
3. `delta_rms_match` was ignored, so the injected delta had the wrong magnitude."""
new = """1. the anchor was the residual *as the pass began* (i.e. the previous pass's exit) instead of the
   prelude's output — pass 2 mixed the recurrence against its own previous result;
2. the rank projection read the RMS-matched `ns` instead of the raw `norm_s(m_prev)`;
3. `delta_rms_match` was ignored, so the injected delta had the wrong magnitude;
4. **the bridges ran on the first token of a call only**.  One engine call covers a whole prompt chunk
   (`prompt_batch` defaults to 1024), so every token past the first went through the core three times with
   no workspace and no mixer injection.  The kernels are now `(token, stream)` shaped and the scratch is
   `rows` wide; `prompt_batch` is clamped to 128 tokens while the loop runs (~25 MiB of bridge scratch)."""
assert old in s
s = s.replace(old, new, 1)

old2 = """## Gaps
"""
new2 = """## Gaps

- On the warehouse-arithmetic prompt the looped model put Rack C at 68 kg where stock says 64 kg (A and B
  agree).  One sample, but the first sign that T=3 on IQ4 shifts arithmetic a little; no benchmark yet.
"""
assert old2 in s
s = s.replace(old2, new2, 1)
open(p, 'w', encoding='utf-8').write(s)
print('ok')
