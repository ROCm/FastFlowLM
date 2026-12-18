# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for npu_test/suites/chat.py: python3 .github/script/ci/test_chat_suite.py

The token budget of a model that always reasons: the cases that pass on
reasoning alone (stream-two-turns, non-stream) get less on the pr tier, but
not for a model the change touches or adds, and the answer case and the
full tier keep the whole budget."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.client import ChatResult  # noqa: E402
from npu_test.harness import FAIL, Context  # noqa: E402
from npu_test.plan import Model, Plan  # noqa: E402
from npu_test.suites import chat  # noqa: E402

CATALOG = {m.id: m for m in (
    Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
    Model(id="nanbeige4.1:3b", family="nanbeige", size=3e9),
    Model(id="qwen3-tk:4b", family="qwen3-tk", size=4e9),
    Model(id="deepseek-r1:8b", family="deepseek-r1", size=8e9),
)}


class FakeClient:
    """Answers every chat request as a model that ends on "Paris." would,
    recording (stream, max_tokens) per request."""

    def __init__(self) -> None:
        self.requests: list[tuple[bool, int]] = []

    def chat(self, model, messages, *, stream=True, **extra) -> ChatResult:
        self.requests.append((stream, extra["max_tokens"]))
        return ChatResult(content="Paris.", reasoning="Let me think.", finish_reason="stop",
                          usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


class ReasoningOnlyBudget(unittest.TestCase):
    def ctx(self, tier="pr", families=(), **kw) -> Context:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Context(flm_bin="flm", label="t", tier=tier, plan=Plan(CATALOG, tier, list(families), **kw),
                       out_dir=Path(tmp.name), request_timeout=1)

    def budget(self, model_id: str, tier="pr", **kw) -> int:
        return chat.reasoning_only_tokens(self.ctx(tier, **kw), CATALOG[model_id])

    def test_the_pr_tier_cuts_a_model_the_change_neither_touches_nor_adds(self):
        self.assertEqual(self.budget("nanbeige4.1:3b"), chat.PR_REASONING_ONLY_TOKENS)
        self.assertEqual(chat.PR_REASONING_ONLY_TOKENS, 64)
        # Another family touched or added changes nothing for this one.
        self.assertEqual(self.budget("nanbeige4.1:3b", families=["qwen3-tk"], required=["deepseek-r1:8b"]), 64)

    def test_a_touched_family_or_an_added_model_keeps_the_pr_budget(self):
        touched = chat.PR_TOUCHED_REASONING_ONLY_TOKENS
        self.assertEqual(touched, 256)
        self.assertEqual(self.budget("qwen3-tk:4b", families=["qwen3-tk"]), touched)
        # Touched through its frontend alone (--one-model-families) counts too.
        self.assertEqual(self.budget("qwen3-tk:4b", one_model_families=["qwen3-tk"]), touched)
        self.assertEqual(self.budget("deepseek-r1:8b", required=["deepseek-r1:8b"]), touched)
        # A kernel pick (--kernel-models) is a required model.
        self.assertEqual(self.budget("qwen3-tk:4b", kernel_models=["qwen3-tk:4b"]), touched)

    def test_the_stand_in_panel_cuts_none_of_the_models_it_runs(self):
        """--panel model (a model change beside code no family owns) runs the
        stand-in, which does not always reason, beside the touched families'
        and the added models, which keep the touched budget: the cap reaches
        none of the models its chat suite runs."""
        cat = dict(CATALOG, **{m.id: m for m in (Model(id="gemma4-it:e2b", family="gemma4e", size=2e9),
                                                 Model(id="flint1.1:40b-a2.5b", family="flint1.1", size=24e9))})
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        plan = Plan(cat, "pr", ["nanbeige"], required=["flint1.1:40b-a2.5b"], panel="model")
        ctx = Context(flm_bin="flm", label="t", tier="pr", plan=plan, out_dir=Path(tmp.name), request_timeout=1)
        models = [plan.model(m) for m in plan.chat()]
        self.assertEqual([m.id for m in models], ["gemma4-it:e2b", "nanbeige4.1:3b", "flint1.1:40b-a2.5b"])
        thinking = [m for m in models if m.always_thinks]
        self.assertEqual([m.id for m in thinking], ["nanbeige4.1:3b", "flint1.1:40b-a2.5b"])
        for model in thinking:
            with self.subTest(model=model.id):
                self.assertEqual(chat.reasoning_only_tokens(ctx, model), chat.PR_TOUCHED_REASONING_ONLY_TOKENS)

    def test_other_tiers_keep_the_whole_budget(self):
        for tier in ("full", "install"):
            for kw in ({}, {"families": ["nanbeige"]}):
                with self.subTest(tier=tier, **kw):
                    self.assertEqual(self.budget("nanbeige4.1:3b", tier, **kw), chat.THINKING_TOKENS)

    def requests(self, model_id: str, tier="pr", **kw) -> list[tuple[bool, int]]:
        """The (stream, max_tokens) of each request _model_cases sends."""
        client = FakeClient()
        server = SimpleNamespace(client=client, restarts=0, alive=lambda: True, died=lambda grace=0.0: False)
        ctx = self.ctx(tier, **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            # Both kinds rejected already: the reject sweep sends no chat request.
            chat._model_cases(ctx, server, ctx.plan.model(model_id), {"text", "vision"})
        self.assertFalse([r for r in ctx.results if r.status == FAIL], ctx.results)
        return client.requests

    def test_the_budget_reaches_the_requests(self):
        """answer, the two turns of stream-two-turns, non-stream."""
        thinking = chat.THINKING_TOKENS
        for model_id, kw, budget in (
            ("nanbeige4.1:3b", {}, 64),
            ("nanbeige4.1:3b", {"families": ["nanbeige"]}, 256),
            ("deepseek-r1:8b", {"required": ["deepseek-r1:8b"]}, 256),
        ):
            with self.subTest(model=model_id, **kw):
                self.assertEqual(self.requests(model_id, **kw),
                                 [(True, thinking), (True, budget), (True, budget), (False, budget)])
        # A model that does not always reason keeps its own short budgets.
        self.assertEqual(self.requests("qwen3:0.6b"),
                         [(True, chat.ANSWER_TOKENS), (True, chat.TURN_TOKENS), (True, chat.TURN_TOKENS),
                          (False, chat.TURN_TOKENS)])


if __name__ == "__main__":
    unittest.main()
