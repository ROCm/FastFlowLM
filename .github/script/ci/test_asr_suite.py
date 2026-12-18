# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for npu_test/suites/asr.py's clips: python3 .github/script/ci/test_asr_suite.py

Which clips of the evaluation set (assets/asr_eval/manifest.json) each tier
sends each transcription model: on the full tier, a subset for a model whose
rates expected.json does not hold, which nothing judges."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.harness import Context  # noqa: E402
from npu_test.plan import TRANSCRIBE_FAMILIES, Model, Plan  # noqa: E402
from npu_test.suites import asr  # noqa: E402

MANIFEST = json.loads((HERE.parent / "npu_test" / "assets" / "asr_eval" / "manifest.json")
                      .read_text(encoding="utf-8"))["items"]

CATALOG = {m.id: m for m in (
    Model(id="whisper-v3:turbo", family="whisper-v3", asr=True),
    Model(id="whisper:medium", family="whisper", asr=True),
    Model(id="cohere-transcribe2:nano", family="cohere-transcribe2", asr=True),
    Model(id="parakeet-tdt-v2:0.6b", family="parakeet-tdt-v2", asr=True),
    Model(id="parakeet-tdt-v3:0.6b", family="parakeet-tdt-v3", asr=True),
)}


def sets(items: list[dict]) -> dict[str, int]:
    return dict(Counter(i["set"] for i in items))


class Clips(unittest.TestCase):
    def ctx(self, tier="full", asr_full=None, **plan_kw) -> Context:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = Context(flm_bin="flm", label="t", tier=tier, plan=Plan(CATALOG, tier, [], **plan_kw),
                      out_dir=Path(tmp.name), request_timeout=1)
        # As run.py sets it: --asr-full, or the full tier (where CI always passes --asr-full).
        ctx.asr_full = tier == "full" if asr_full is None else asr_full
        return ctx

    def items(self, model: str, tier="full", **kw) -> list[dict]:
        ctx = self.ctx(tier, **kw)
        return asr.model_items(ctx, model, asr.select_items(MANIFEST, ctx.tier, ctx.asr_full), MANIFEST)

    FLEURS = [s for s in dict.fromkeys(i["set"] for i in MANIFEST) if s.endswith("-fleurs")]

    def test_the_manifest(self):
        self.assertEqual(len(MANIFEST), 84)
        self.assertEqual(sets(MANIFEST), {"en-short": 20, "en-long": 3, "en-longform": 1,
                                          **{s: 10 for s in self.FLEURS}})
        self.assertEqual(len(self.FLEURS), 6)

    def test_whisper_v3_keeps_every_clip(self):
        """expected.json judges its rates: the full tier sends it all 84."""
        self.assertEqual(self.items("whisper-v3:turbo"), MANIFEST)

    def test_a_model_whose_rates_nothing_judges_sends_a_subset(self):
        subset = {"en-short": 20, "en-long": 3, **{s: asr.PR_CLIPS_PER_SET for s in self.FLEURS}}
        medium = self.items("whisper:medium")
        self.assertEqual((sets(medium), len(medium)), (subset, 41))
        # Cohere keeps the long-form clip, which alone caught its #1319 race.
        cohere = self.items("cohere-transcribe2:nano")
        self.assertEqual((sets(cohere), len(cohere)), ({**subset, "en-longform": 1}, 42))
        # In manifest order, each FLEURS set's first clips: those the
        # forced-language checks probe (WhisperRun.language).
        self.assertEqual([i for i in MANIFEST if i in cohere], cohere)
        for name in self.FLEURS:
            with self.subTest(set=name):
                self.assertEqual([i["file"] for i in medium if i["set"] == name],
                                 [i["file"] for i in MANIFEST if i["set"] == name][:asr.PR_CLIPS_PER_SET])

    def test_parakeet_keeps_its_whole_english_set(self):
        english = [i for i in MANIFEST if i["language"] == "en"]
        for model in ("parakeet-tdt-v2:0.6b", "parakeet-tdt-v3:0.6b"):
            with self.subTest(model=model):
                self.assertEqual([i for i in self.items(model) if i["language"] == "en"], english)
        self.assertEqual(len(english), 24)

    def test_an_added_model_and_a_run_that_names_its_models_send_every_clip(self):
        self.assertEqual(self.items("whisper:medium", required=["whisper:medium"]), MANIFEST)
        self.assertEqual(self.items("cohere-transcribe2:nano", only_models=["cohere-transcribe2:nano"]), MANIFEST)
        # Another model's addition changes nothing for this one.
        self.assertEqual(len(self.items("whisper:medium", required=["cohere-transcribe2:nano"])), 41)

    def test_the_pr_and_install_tiers_are_unchanged(self):
        for model in CATALOG:
            with self.subTest(model=model):
                self.assertEqual(sets(self.items(model, "pr", asr_full=False)),
                                 {"en-short": 20, "en-long": 3, "zh-fleurs": asr.PR_CLIPS_PER_SET})
                self.assertEqual(self.items(model, "pr", asr_full=True), MANIFEST)
                self.assertEqual(sets(self.items(model, "install", asr_full=False)),
                                 {"en-short": asr.INSTALL_CLIPS})

    def test_expected_rates_bring_every_clip_back(self):
        """A family that gets expected.json rates is judged, and so sent the whole set."""
        self.assertEqual(asr.EXPECTED_RATES_FAMILIES, {"whisper-v3"})
        self.assertLessEqual(asr.EXPECTED_RATES_FAMILIES, TRANSCRIBE_FAMILIES)
        with mock.patch.object(asr, "EXPECTED_RATES_FAMILIES", {"whisper-v3", "cohere-transcribe2"}):
            self.assertEqual(self.items("cohere-transcribe2:nano"), MANIFEST)

    def test_compare_expected_judges_those_families_alone(self):
        ctx = self.ctx()
        ctx.asr_expected_key = "linux"
        for model, judged in (("whisper-v3:turbo", True), ("whisper:medium", False),
                              ("cohere-transcribe2:nano", False)):
            with self.subTest(model=model), contextlib.redirect_stdout(io.StringIO()):
                run = asr.WhisperRun(ctx, SimpleNamespace(client=None), model, MANIFEST, MANIFEST)
                run.results["items"] = {MANIFEST[0]["file"]: {"set": "en-short", "edits": 1, "length": 10}}
                run.results["overall"] = {"error_rate": 0.1}
                before = len(ctx.results)
                run.compare_expected()
                self.assertEqual([r.case for r in ctx.results[before:]], ["wer-expected"] if judged else [])

    def test_each_model_says_how_many_clips_it_sends(self):
        ctx = self.ctx()
        for model, count in (("whisper-v3:turbo", 84), ("whisper:medium", 41),
                             ("cohere-transcribe2:nano", 42), ("parakeet-tdt-v2:0.6b", 24)):
            with self.subTest(model=model):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    run = asr.WhisperRun(ctx, SimpleNamespace(client=None), model,
                                         asr.model_items(ctx, model, MANIFEST, MANIFEST), MANIFEST)
                self.assertEqual(len(run.items), count)
                self.assertIn(f"[asr] {model}: {count} of 84 clips", out.getvalue())


if __name__ == "__main__":
    unittest.main()
