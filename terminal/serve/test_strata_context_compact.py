"""STRATA_CONTEXT_COMPACT (P1): over the watermark, old assistant reasoning_content is cut until the prompt is
back under it - and never silently: the prefix stays put, the newest blocks stay whole, and with the switch off
nothing is compressed at all.

Run from terminal/:  python -m unittest serve.test_strata_context_compact
"""
import os
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.server import Service, CTX_SLACK


MARKER = "characters of earlier reasoning omitted"


def conversation(n_old=5, reasoning_len=2000):
    """system, user, then n_old assistant turns (long reasoning, short answer) each after a user turn."""
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "first"}]
    for i in range(n_old):
        msgs.append({"role": "assistant", "content": f"answer {i}", "reasoning_content": "R" * reasoning_len})
        msgs.append({"role": "user", "content": f"next {i}"})
    return msgs


def count_msgs(msgs, per_token=0):
    n = per_token
    for m in msgs:
        r = m.get("reasoning_content") if isinstance(m, dict) else None
        if isinstance(r, str):
            n += len(r)
    return n


def fake_service(compact=True, limit=200000, ctx=0, per_token=0):
    """A Service-shaped stand-in: encode_prompt counts the base plus the reasoning lengths, so cutting really
    lowers it; records the store flags.  Service's methods are bound onto it unbound."""
    svc = types.SimpleNamespace()
    svc.context_compact = compact
    svc.compact_token_limit = limit
    svc.reported_ctx = lambda: ctx
    svc.stores = []

    def encode_prompt(messages, tools=None, kwargs=None, store=True):
        svc.stores.append(store)
        return ["t"] * count_msgs(messages, per_token)

    svc.encode_prompt = encode_prompt
    svc.compress_watermark = lambda messages, tools, kw: Service.compress_watermark(svc, messages, tools, kw)
    svc.compress_old_reasoning = Service.compress_old_reasoning
    svc.compact_limit = lambda: Service.compact_limit(svc)
    return svc


class CompressWatermarkTests(unittest.TestCase):
    def test_switch_off_no_compression(self):
        """Off: the messages come back untouched and nothing is even counted."""
        svc = fake_service(compact=False)
        msgs = conversation()
        before = [dict(m) for m in msgs]

        def boom(*a, **k):
            raise AssertionError("encode_prompt must not run with the switch off")

        svc.encode_prompt = boom
        out = svc.compress_watermark(msgs, None, {})
        self.assertIs(out, msgs)
        self.assertEqual(msgs, before)

    def test_under_watermark_no_compression(self):
        """Under the watermark: nothing is cut, the list is the same object."""
        svc = fake_service(compact=True, limit=100000)
        msgs = conversation()
        before = count_msgs(msgs)
        out = svc.compress_watermark(msgs, None, {})
        self.assertIs(out, msgs)
        self.assertEqual(count_msgs(msgs), before)
        self.assertNotIn(MARKER, msgs[2]["reasoning_content"])

    def test_over_watermark_cuts_until_under(self):
        """Over the watermark: the oldest blocks are cut, and the result is back under it."""
        svc = fake_service(compact=True, limit=9500, per_token=0)
        msgs = conversation(n_old=6, reasoning_len=2000)      # 12000 tokens of reasoning, watermark 8000
        out = svc.compress_watermark(msgs, None, {})
        self.assertIs(out, msgs)
        self.assertLess(count_msgs(msgs), 9500)               # under the watermark
        self.assertIn(MARKER, msgs[4]["reasoning_content"])   # the oldest candidate cut
        self.assertIn(MARKER, msgs[6]["reasoning_content"])   # ... and the next, until under
        self.assertNotIn(MARKER, msgs[8]["reasoning_content"])  # the newest 3 stay whole (keep=3)
        self.assertNotIn(MARKER, msgs[10]["reasoning_content"])
        self.assertNotIn(MARKER, msgs[12]["reasoning_content"])
        self.assertTrue(svc.stores)
        self.assertTrue(all(s is False for s in svc.stores))  # trial encodes never pollute the kept slots

    def test_prefix_untouched(self):
        """msgs[0], the first user message and the first assistant after them are never cut."""
        svc = fake_service(compact=True, limit=1000, per_token=0)
        msgs = conversation(n_old=5, reasoning_len=2000)
        msgs[0]["reasoning_content"] = "SYS-THINK-SENTINEL"
        msgs[2]["reasoning_content"] = "FIRST-ASST-SENTINEL"
        svc.compress_watermark(msgs, None, {})
        self.assertEqual(msgs[0]["reasoning_content"], "SYS-THINK-SENTINEL")
        self.assertEqual(msgs[2]["reasoning_content"], "FIRST-ASST-SENTINEL")
        self.assertEqual(msgs[1]["content"], "first")
        self.assertIn(MARKER, msgs[4]["reasoning_content"])   # later ones are cut

    def test_oldest_first_retention(self):
        """The oldest candidates are cut first; with a watermark only the very oldest needs one cut."""
        svc = fake_service(compact=True, limit=9500, per_token=0)
        msgs = conversation(n_old=5, reasoning_len=2000)      # 10000; one cut (~1400 saved) brings it under
        svc.compress_watermark(msgs, None, {})
        cut = [i for i, m in enumerate(msgs) if MARKER in m.get("reasoning_content", "")]
        self.assertEqual(cut, [4])

    def test_no_cuttable_blocks_leaves_all(self):
        """With fewer than keep+1 candidates there is nothing to cut - even far over the watermark."""
        svc = fake_service(compact=True, limit=10, per_token=0)
        msgs = conversation(n_old=2, reasoning_len=2000)      # candidates: 2, 4 -> keep=3 protects both
        out = svc.compress_watermark(msgs, None, {})
        self.assertIs(out, msgs)
        self.assertNotIn(MARKER, msgs[2]["reasoning_content"])
        self.assertNotIn(MARKER, msgs[4]["reasoning_content"])

    def test_cut_is_once_and_reversible_shape(self):
        """A cut happens at most once per block; the head, tail and the omitted count survive."""
        msgs = conversation(n_old=5, reasoning_len=3000)
        counter = lambda: 1 << 60                             # always over the watermark
        cut = Service.compress_old_reasoning(msgs, counter, 0)
        self.assertEqual(cut, [4])                             # oldest first; the newest 3 stay whole
        text = msgs[4]["reasoning_content"]
        self.assertIn(MARKER, text)
        self.assertTrue(text.startswith("R" * 400))           # head kept
        self.assertTrue(text.endswith("R" * 150))             # tail kept
        again = Service.compress_old_reasoning(msgs, counter, 0)
        self.assertEqual(again, [])                           # never cut twice
        self.assertEqual(len(msgs[4]["reasoning_content"]), len(text))


class CompactLimitTests(unittest.TestCase):
    def test_limit_capped_by_context(self):
        """The watermark never sits above the line prepare() refuses at: ctx - CTX_SLACK."""
        svc = fake_service(compact=True, limit=200000, ctx=100000)
        self.assertEqual(Service.compact_limit(svc), 100000 - CTX_SLACK)

    def test_limit_below_context_stands(self):
        svc = fake_service(compact=True, limit=50000, ctx=200000)
        self.assertEqual(Service.compact_limit(svc), 50000)

    def test_zero_context_no_cap(self):
        """Before the engine's context is known, the configured number stands."""
        svc = fake_service(compact=True, limit=200000, ctx=0)
        self.assertEqual(Service.compact_limit(svc), 200000)


if __name__ == "__main__":
    unittest.main()
