# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for npu_test/suites/decision.py: python3 .github/script/ci/test_decision_suite.py

The d3 checks pin d3's reply (key order, error texts, images). A d1 model
answers its own contract, so it gets the checks any decision model passes;
these run them against a stand-in for /v1/systemone that answers as
src/common/decision/d1_contract.cpp does."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.harness import FAIL, PASS, SKIP, WARN, Context  # noqa: E402
from npu_test.plan import Model, Plan  # noqa: E402
from npu_test.suites import decision  # noqa: E402

SERVER = SimpleNamespace(name="decision-test", alive=lambda: True, died=lambda grace=0.0: False)


def d1_post(server, body):
    """/v1/systemone as d1 answers it: its own key order, 422 {"detail"} for
    a body that is not JSON and for a question it refuses."""
    if isinstance(body, bytes):
        return 422, {"detail": "could not read the body as JSON (parse error)"}
    answers = {}
    for name, q in body.get("questions", {}).items():
        # Question by question, the type before the instructions (Contract::ask).
        if q.get("type") not in ("choice", "noul", "score"):
            return 422, {"detail": f"question '{name}': \"type\" is one of noul, choice, score, not "
                                   f"'{q.get('type')}'"}
        if not q.get("instructions"):
            return 422, {"detail": f"question '{name}': \"instructions\" is the question as text"}
        if q["type"] == "choice":
            keys = list(q["criteria"])
            answers[name] = {"type": "choice", "choice": keys[0], "confidence": 0.6,
                             "probabilities": {k: 1 / len(keys) for k in keys}}
        elif q["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 0.7}
        else:
            answers[name] = {"type": "score", "score": 1.0, "confidence": 0.5,
                             "probabilities": {"0": 0.2, "1": 0.5, "2": 0.3},
                             "legend": {str(i): c for i, c in enumerate(q["criteria"])}}
    return 200, {"answers": answers, "usage": {"input_tokens": 42, "output_tokens": 0}}


def run(model: str, tier: str = "pr", post=d1_post, **selection) -> dict:
    """check_model's results, case -> status; selection as harness.Context takes it."""
    catalog = {m.id: m for m in (Model(id="d1:2b", family="d1", labels=["decision"]),
                                 Model(id="d3:lite", family="d3", labels=["decision"]))}
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(flm_bin="flm", label="test", tier=tier, plan=Plan(catalog, tier, []),
                      out_dir=Path(tmp), request_timeout=1, **selection)
        with mock.patch.object(decision, "post", post), contextlib.redirect_stdout(io.StringIO()):
            decision.check_model(ctx, SERVER, model)
    return {r.case: r.status for r in ctx.results}


class D1Contract(unittest.TestCase):
    def test_a_d1_model_gets_the_contract_checks(self):
        self.assertEqual(run("d1:2b"), {"goldens": WARN, "types": PASS, "invalid": PASS, "not-json": PASS})

    def test_install_runs_goldens_and_types(self):
        self.assertEqual(run("d1:2b", "install"), {"goldens": WARN, "types": PASS})

    def test_variant_cases_leave_a_secondary_variant_once_the_merge_queue_is_live(self):
        """invalid and not-json are variant; goldens and types core (harness.py)."""
        self.assertEqual(run("d1:2b", mq_live=True), {"goldens": WARN, "types": PASS})
        self.assertEqual(run("d1:2b", mq_live=True, primary=True),
                         {"goldens": WARN, "types": PASS, "invalid": PASS, "not-json": PASS})

    def test_a_wrong_reply_fails(self):
        def no_usage(server, body):
            status, reply = d1_post(server, body)
            if status == 200:
                reply["usage"]["output_tokens"] = 3
                reply["answers"]["urgent"] = {"type": "noul"}
            return status, reply
        self.assertEqual(run("d1:2b", post=no_usage)["types"], FAIL)

    def test_invalid_reaches_the_type_check(self):
        """The invalid case fails when the type check is broken, not only when
        a question lacks its instructions."""
        def accepts_rank(server, body):
            if isinstance(body, dict):
                body = {"questions": {k: (dict(q, type="noul") if q.get("type") == "rank" else q)
                                      for k, q in body.get("questions", {}).items()}}
            return d1_post(server, body)

        def refuses_without_naming(server, body):
            status, reply = d1_post(server, body)
            if status == 422 and isinstance(body, dict):
                reply = {"detail": "bad request"}
            return status, reply
        self.assertEqual(run("d1:2b", post=accepts_rank)["invalid"], FAIL)
        self.assertEqual(run("d1:2b", post=refuses_without_naming)["invalid"], FAIL)

    def test_d3_checks_would_reject_d1_replies(self):
        """Why d1 needs its own checks: d3's pin its key order."""
        _, reply = d1_post(None, {"questions": decision.ANY_QUESTIONS})
        self.assertFalse(decision.answer_shape_ok(reply["answers"]["route"]))
        self.assertTrue(decision.answer_shape_ok(reply["answers"]["urgent"]))

    def test_d3_models_keep_the_d3_checks(self):
        ctx = SimpleNamespace(plan=Plan({"d3:lite": Model(id="d3:lite", family="d3")}, "pr", []))
        self.assertTrue(decision.is_d3(ctx, "d3:lite"))
        self.assertTrue(decision.is_d3(ctx, "d3:edge"))
        self.assertFalse(decision.is_d3(ctx, "d1:2b"))


class PrefixTiers(unittest.TestCase):
    """d3:turbo's own checks are variant: a pull request that changes d3 runs
    them on every job until the merge queue is live, then on the primary
    variant. track (FFmpeg through LoadLibraryA) is variant too, and
    os-sensitive, so --sensitive os also keeps it. FFmpeg is per machine, not
    per job, so any job may pass it; these runs have none and it skips."""

    def run_prefix(self, tier: str, **selection) -> dict:
        listing = {"data": [{"question_types": ["box", "track"], "assets": True,
                             "long_context": False}]}
        server = SimpleNamespace(name="decision-test", alive=lambda: True,
                                 died=lambda grace=0.0: False,
                                 client=SimpleNamespace(get_json=lambda path, timeout=0: listing))

        def no_ffmpeg(server, body):
            return 422, {"detail": "decoding backend not available"}

        with tempfile.TemporaryDirectory() as tmp:
            ctx = Context(flm_bin="flm", label="test", tier=tier, plan=None, out_dir=Path(tmp),
                          request_timeout=1, **selection)
            with mock.patch.object(decision, "post", no_ffmpeg), \
                    contextlib.redirect_stdout(io.StringIO()):
                decision.prefix_bidirectional(ctx, server, "d3:turbo")
        return {r.case: r.status for r in ctx.results}

    OWN = {"models", "box", "state-once-usage", "box-image", "assets", "track", "long-context"}

    def test_pr_tier(self):
        self.assertEqual(set(self.run_prefix("pr")), self.OWN)
        self.assertEqual(set(self.run_prefix("pr", sensitive=("os",))), self.OWN)
        self.assertEqual(self.run_prefix("pr")["track"], SKIP)

    def test_pr_tier_once_the_merge_queue_is_live(self):
        self.assertEqual(self.run_prefix("pr", mq_live=True), {"models": PASS})
        self.assertEqual(set(self.run_prefix("pr", mq_live=True, primary=True)), self.OWN)
        # The Windows XRT job keeps the os-sensitive track and drops the rest.
        self.assertEqual(self.run_prefix("pr", mq_live=True, sensitive=("os",)),
                         {"models": PASS, "track": SKIP})

    def test_full_tier(self):
        self.assertEqual(set(self.run_prefix("full")), self.OWN)


if __name__ == "__main__":
    unittest.main()
