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
from npu_test.harness import FAIL, PASS, WARN, Context  # noqa: E402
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


def run(model: str, tier: str = "pr", post=d1_post) -> dict:
    """check_model's results, case -> status."""
    catalog = {m.id: m for m in (Model(id="d1:2b", family="d1", labels=["decision"]),
                                 Model(id="d3:lite", family="d3", labels=["decision"]))}
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(flm_bin="flm", label="test", tier=tier, plan=Plan(catalog, tier, []),
                      out_dir=Path(tmp), request_timeout=1)
        with mock.patch.object(decision, "post", post), contextlib.redirect_stdout(io.StringIO()):
            decision.check_model(ctx, SERVER, model)
    return {r.case: r.status for r in ctx.results}


class D1Contract(unittest.TestCase):
    def test_a_d1_model_gets_the_contract_checks(self):
        self.assertEqual(run("d1:2b"), {"goldens": WARN, "types": PASS, "invalid": PASS, "not-json": PASS})

    def test_install_runs_goldens_and_types(self):
        self.assertEqual(run("d1:2b", "install"), {"goldens": WARN, "types": PASS})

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


if __name__ == "__main__":
    unittest.main()
