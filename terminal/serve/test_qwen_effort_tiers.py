"""STRATA_EFFORT_TIERS: per-reasoning_effort thinking budgets for the Qwen family, and the effort guidance at the
end of the system block (KV prefix invariance).

Off (default) the server and the template behave exactly as before.  On, an unset budget falls back to the table
(QWEN_BUDGET_BY_EFFORT) and the rendered prompt keeps its start fixed across effort levels.

    python -m unittest serve.test_qwen_effort_tiers
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import Service  # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"


def svc_with(**over):
    """The attributes reasoning_budget() reads; everything unset means 'no value from the request or the config'."""
    ns = types.SimpleNamespace(reasoning_budget_tokens=0, reasoning_budget_configured=False,
                               inkling=False, effort_tiers=True)
    ns.__dict__.update(over)
    return ns


class QwenTierBudgets(unittest.TestCase):
    def test_the_table_is_used_when_nothing_else_says(self):
        for effort, want in (("low", 2048), ("medium", 4096), ("high", 16384), ("xhigh", 16384)):
            self.assertEqual(Service.reasoning_budget(svc_with(), {"strata_effort": effort}), want, effort)

    def test_an_unknown_level_gets_no_default(self):
        self.assertIsNone(Service.reasoning_budget(svc_with(), {"strata_effort": "minimal"}))
        self.assertIsNone(Service.reasoning_budget(svc_with(), {}))

    def test_the_request_still_wins(self):
        self.assertEqual(Service.reasoning_budget(svc_with(), {"strata_effort": "low", "thinking_budget": 512}), 512)
        self.assertEqual(Service.reasoning_budget(svc_with(reasoning_budget_configured=True,
                                                            reasoning_budget_tokens=777), {"strata_effort": "low",
                                                                                            "thinking_budget": 512}), 512)

    def test_the_level_beats_the_config_default(self):
        # STRATA_EFFORT_TIERS=1 makes the per-level budget authoritative over a global reasoning_budget_tokens
        # (otherwise llmserver.json's 4096 would mask every level and the switch would be a no-op).
        self.assertEqual(Service.reasoning_budget(svc_with(reasoning_budget_configured=True,
                                                            reasoning_budget_tokens=4096), {"strata_effort": "low"}), 2048)
        self.assertEqual(Service.reasoning_budget(svc_with(reasoning_budget_configured=True,
                                                            reasoning_budget_tokens=4096), {"strata_effort": "high"}), 16384)

    def test_unknown_level_falls_back_to_config(self):
        self.assertEqual(Service.reasoning_budget(svc_with(reasoning_budget_configured=True,
                                                            reasoning_budget_tokens=4096), {"strata_effort": "minimal"}), 4096)

    def test_inkling_keeps_its_own_default(self):
        ns = svc_with(inkling=True)
        ns.inkling_default_budget = lambda word: 4096
        self.assertEqual(Service.reasoning_budget(ns, {"strata_effort": "low"}), 4096)

    def test_off_means_untouched(self):
        self.assertIsNone(Service.reasoning_budget(svc_with(effort_tiers=False), {"strata_effort": "low"}))

    def test_inkling_still_wins_when_both_are_on(self):
        ns = svc_with(inkling=True)
        ns.inkling_default_budget = lambda word: 4096
        self.assertEqual(Service.reasoning_budget(ns, {"strata_effort": "low"}), 4096)


class EffortAtEnd(unittest.TestCase):
    def render(self, effort):
        tpl = ChatTemplate(TEMPLATE)
        msgs = [{"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"}]
        return tpl.render(msgs, reasoning_effort=effort)

    def test_off_keeps_the_guidance_first(self):
        os.environ.pop("STRATA_EFFORT_TIERS", None)
        out = self.render("low")
        self.assertLess(out.index("Reasoning effort"), out.index("You are helpful."))

    def test_on_moves_the_guidance_after_the_system_message(self):
        os.environ["STRATA_EFFORT_TIERS"] = "1"
        try:
            lo, xh, me = self.render("low"), self.render("xhigh"), self.render("medium")
            # the start of the prompt is identical across levels: the same tokens are cached whatever the effort
            self.assertEqual(lo[:lo.index("Reasoning effort")], xh[:xh.index("Reasoning effort")])
            self.assertGreater(lo.index("Reasoning effort"), lo.index("You are helpful."))
            # medium used to render nothing; it now carries its instruction, like low and xhigh
            self.assertIn("Reasoning effort is set to medium.", me)
        finally:
            os.environ.pop("STRATA_EFFORT_TIERS", None)


if __name__ == "__main__":
    unittest.main()
