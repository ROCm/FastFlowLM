# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for the NPU tests' known failures (npu_test/harness.py KnownFailures)
and a check of npu_test/known_failures.json itself."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.harness import FAIL, PASS, WARN, Context, KnownFailures, Result  # noqa: E402

# An entry is a promise someone fixes the failure soon: at most this far out
# when it is written, and at most this many at once, so the list cannot
# become where failures go to be forgotten.
MAX_DAYS = 31
MAX_ENTRIES = 10
TODAY = date(2026, 12, 13)


def entry(**kw):
    e = {"suite": "api", "case": "test_reasoning.*", "models": ["lfm2.5-tk:1.2b"],
         "owner": "someone", "issue": "https://github.com/ROCm/FastFlowLM/issues/1",
         "expires": "2026-12-20", "why": "</think> leaks"}
    e.update(kw)
    return e


class Matching(unittest.TestCase):
    def test_match(self):
        k = KnownFailures([entry()], TODAY)
        self.assertTrue(k.match(Result("api", "test_reasoning.think_on_stream", FAIL, "lfm2.5-tk:1.2b"), "x"))
        self.assertFalse(k.match(Result("api", "test_reasoning.think_on_stream", FAIL, "qwen3:4b"), "x"))
        self.assertFalse(k.match(Result("api", "test_tool_calls.a", FAIL, "lfm2.5-tk:1.2b"), "x"))
        self.assertFalse(k.match(Result("chat", "test_reasoning.a", FAIL, "lfm2.5-tk:1.2b"), "x"))

    def test_labels(self):
        k = KnownFailures([entry(labels=["windows-*"])], TODAY)
        r = Result("api", "test_reasoning.a", FAIL, "lfm2.5-tk:1.2b")
        self.assertTrue(k.match(r, "windows-xrt"))
        self.assertFalse(k.match(r, "linux-xrt-portable"))

    def test_expired_entries_are_ignored(self):
        self.assertEqual(KnownFailures([entry(expires="2026-12-12")], TODAY).entries, [])
        self.assertEqual(len(KnownFailures([entry(expires="2026-12-13")], TODAY).entries), 1)

    def test_record_turns_a_known_fail_into_a_warn_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Context(flm_bin="flm", label="linux-xrt-portable", tier="pr", plan=None,
                          out_dir=Path(tmp), request_timeout=1)
            ctx.known = KnownFailures([entry()], TODAY)
            original = Result("api", "test_reasoning.think_on_stream", FAIL, "lfm2.5-tk:1.2b", "leaked")
            ctx.record(original)
            ctx.record(Result("api", "test_tool_calls.x", FAIL, "lfm2.5-tk:1.2b", "other"))
            ctx.record(Result("api", "test_reasoning.y", PASS, "lfm2.5-tk:1.2b"))
            self.assertEqual(original.status, FAIL)  # RunAllParser counts the original
            self.assertEqual([r.status for r in ctx.results], [WARN, FAIL, PASS])
            self.assertIn("known failure until 2026-12-20", ctx.results[0].detail)
            self.assertTrue(ctx.failed)


class TheFile(unittest.TestCase):
    """known_failures.json as it is in the repository."""

    def setUp(self):
        self.path = HERE.parent / "npu_test" / "known_failures.json"
        self.entries = json.loads(self.path.read_text(encoding="utf-8"))

    def test_shape(self):
        self.assertIsInstance(self.entries, list)
        self.assertLessEqual(len(self.entries), MAX_ENTRIES,
                             f"more than {MAX_ENTRIES} known failures: fix some before adding more")
        for e in self.entries:
            with self.subTest(entry=e):
                for f in KnownFailures.FIELDS:
                    self.assertTrue(str(e.get(f, "")).strip(), f"{f} is required")
                self.assertTrue(set(e) <= set(KnownFailures.FIELDS) | {"models", "labels"},
                                f"unknown keys {set(e) - set(KnownFailures.FIELDS) - {'models', 'labels'}}")
                self.assertRegex(e["issue"], r"^https://github\.com/ROCm/FastFlowLM/issues/\d+$")
                self.assertRegex(e["owner"], r"^[A-Za-z0-9-]+$")
                self.assertNotIn(e["case"], ("*", ""), "a known failure names its case")
                for key in ("models", "labels"):
                    self.assertIsInstance(e.get(key, []), list)

    def test_expiry_is_near(self):
        for e in self.entries:
            with self.subTest(entry=e):
                expires = date.fromisoformat(e["expires"])
                self.assertLessEqual(expires, date.today() + timedelta(days=MAX_DAYS),
                                     f"expires more than {MAX_DAYS} days out")


if __name__ == "__main__":
    unittest.main()
