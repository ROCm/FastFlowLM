# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""A pull request's Test models line (changes.py "The Test models line"):
how changes.py reads it from the description, what it outputs with and
without it (nothing changes without one), its report of what the usual
selection would test that no listed model covers, the comment
test-models-comment.yml renders from that report (main's code, the report
anyone's), the merge queue's check against the pull request's last run,
the shadow selector's agreement, what npu_test runs for the listed models
(and changes.py's copy of it: each suite's own models, the suites a listed
model loads in), what devkit_stage.py reports of its selection, and the
wiring in build-and-test.yml, detect-changes and the comment workflow,
evaluated as GitHub would (the comment workflow's scripts run with a fake
gh).

    python3 .github/script/ci/test_models_line.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import changes  # noqa: E402
import ci_select  # noqa: E402
import devkit_stage  # noqa: E402
import test_devkit_stage as tds  # noqa: E402
import test_merge_queue as tmq  # noqa: E402
from npu_test.plan import PANELS, Model, Plan  # noqa: E402

SCRIPT = HERE / "changes.py"
REPO = changes.REPO_ROOT
WORKFLOW = REPO / ".github/workflows/build-and-test.yml"
COMMENT = REPO / ".github/workflows/test-models-comment.yml"
DETECT = REPO / ".github/actions/detect-changes/action.yml"
HEAD = "f" * 40


def model_list(**entries) -> str:
    """model_list.json text: id (name__tag) -> (family, size GB, extra fields)."""
    models: dict = {}
    for mid, (family, size, *extra) in entries.items():
        base, tag = mid.split("__")
        entry = {"name": f"{base}-{tag}", "size": size * 1e9, "details": {"family": family}}
        for more in extra:
            entry.update(more)
        models.setdefault(base, {})[tag] = entry
    return json.dumps({"model_path": "models", "models": models})


ENTRIES = {
    "qwen3__0.6b": ("qwen3", 0.6), "qwen3__4b": ("qwen3", 4),
    "qwen3.5__0.8b": ("qwen3.5", 0.8), "qwen3.5__2b": ("qwen3.5", 2), "qwen3.5__4b": ("qwen3.5", 4),
    "qwen3.5-dflash2__9b": ("qwen3.5-dflash2", 1, {"base_model": "qwen3.5:9b"}),
    "qwen3.5__9b": ("qwen3.5", 9),
    "d3__edge": ("d3", 0.6, {"label": ["decision"]}), "d3__lite": ("d3", 0.8, {"label": ["decision"]}),
    "whisper-v3__turbo": ("whisper-v3", 0.6, {"label": ["transcription"], "asr": True}),
    "gemma4-it__e2b": ("gemma4e", 3, {"asr": True}), "gemma4-it__e4b": ("gemma4e", 5, {"asr": True}),
    "lfm3__1.7b": ("lfm3", 1.7),
    "qwen3.5-oga-hipep__9b": ("qwen3.5", 7.5),
    "minicpm-v-4.7-oga-hipep__1b": ("minicpm-v-4.7", 1),
    "qwen3-core__0.6b": ("qwen3", 0.6, {"supported_platforms": ["dev04"]})}
CATALOG = model_list(**ENTRIES)
# With the models of the suites' own lists, and a family of two kinds of
# drafter (TWO_DRAFTER_FAMILIES).
WIDE = model_list(**ENTRIES, **{
    "llama3.2__1b": ("llama3", 1), "embed-gemma__300m": ("embed-gemma", 0.3, {"label": ["embeddings"]}),
    "d1-omni__600m": ("d1", 0.6, {"label": ["decision"]}), "gemma4-it__12b": ("gemma4-12b", 12, {"asr": True}),
    "gemma4e-flash__e2b": ("gemma4e-flash", 3.5, {"asr": True}),
    "gemma4-mtp__e4b": ("gemma4e-dflash", 0.16, {"base_model": "gemma4-it:e4b",
                                                 "files": ["config.json", "mtp_weight.q4nx"]}),
    "nemotron3.5-bolt-dflash__e4b": ("gemma4e-dflash", 0.27, {"base_model": "gemma4-it:e4b",
                                                              "files": ["config.json", "dflash_weight.q4nx"]})})


def decision(**fields) -> changes.Decision:
    """A pull request's decision with these fields (suites: every one)."""
    d = changes.Decision(suites=None, pull_request=True)
    for key, value in fields.items():
        setattr(d, key, value)
    return d


def with_line(d: changes.Decision, body: str, catalog: str = CATALOG) -> changes.Decision:
    changes.apply_models_line(d, body, catalog)
    return d


def cli(*args: str, check: bool = True, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=check,
                          env={**os.environ, **(env or {})})


def outputs_of(text: str) -> dict:
    return dict(l.split("=", 1) for l in text.splitlines() if "=" in l and ":" not in l.split("=")[0])


class Line(unittest.TestCase):
    """What counts as the line, and which models it names."""

    def tags(self, body: str):
        return changes.models_line_tags(body)

    def test_markdown_decoration_and_case(self):
        for line in ("Test models: qwen3:0.6b, d3:edge",
                     "test MODELS:qwen3:0.6b d3:edge",
                     "- Test models: `qwen3:0.6b`, `d3:edge`",
                     "* **Test models:** qwen3:0.6b,d3:edge.",
                     "1. **Test models**: _qwen3:0.6b_ d3:edge",
                     "> `Test models:` (qwen3:0.6b), [d3:edge]",
                     "   __Test models__:   qwen3:0.6b ,, d3:edge;"):
            with self.subTest(line=line):
                got = self.tags(f"Intro\n\n{line}\r\nOutro")
                self.assertEqual(got[:2], ["qwen3:0.6b", "d3:edge"])
        # Punctuation around a tag goes, inside it stays.
        self.assertEqual(self.tags("Test models: qwen3.6-moe:35b-a3b."), ["qwen3.6-moe:35b-a3b"])

    def test_every_line_counts_in_order_without_repeats(self):
        body = "Test models: b:1, a:1\nsome text\n- test models: a:1, c:1\n"
        self.assertEqual(self.tags(body), ["b:1", "a:1", "c:1"])

    def test_what_does_not_show_does_not_count(self):
        for body in ("<!-- Test models: qwen3:0.6b -->",
                     "<!--\nTest models: qwen3:0.6b\n-->",
                     "<!-- never closed\nTest models: qwen3:0.6b",
                     "```\nTest models: qwen3:0.6b\n```",
                     "~~~~md\nTest models: qwen3:0.6b\n~~~~",
                     "Run with Test models: qwen3:0.6b in a sentence",
                     "## Test models: qwen3:0.6b",
                     "Test-models: qwen3:0.6b", "Test models qwen3:0.6b", ""):
            with self.subTest(body=body):
                self.assertIsNone(self.tags(body))
        # Text after a closed comment or fence counts again.
        self.assertEqual(self.tags("<!-- x -->\n```\ncode\n```\nTest models: a:1"), ["a:1"])
        # A shorter fence of the same kind does not close a longer one.
        self.assertIsNone(self.tags("````\n```\nTest models: a:1\n````"))

    def test_no_code_block_counts(self):
        for body in (
                # An indented code block: four columns in (a tab is four)
                # after a blank line, or at the top, as the README shows it.
                "The README says:\n\n    Test models: qwen3:0.6b, d3:edge\n",
                "    Test models: a:1", "x\n\n\tTest models: a:1",
                # A fence at any indentation (a list item's), or in a quote.
                "- item\n\n      ```\n      Test models: a:1\n      ```\n",
                "  ```\n  Test models: a:1\n  ```", "> ```\n> Test models: a:1\n> ```",
                # A quote's indented code block.
                ">\n>     Test models: a:1",
                # A list item's paragraph indented four columns after a blank
                # line counts as code too: no line rather than one not meant.
                "1. item\n\n    Test models: a:1",
                # A fence indented four columns further closes nothing.
                "```\n       ```\nTest models: a:1\n```"):
            with self.subTest(body=body):
                self.assertIsNone(self.tags(body))
        for body in (
                # A paragraph's indented line goes on with it (no blank line).
                "Some text\n    Test models: a:1", "- a\n    - Test models: a:1",
                "> x\n>     Test models: a:1", "1. item\n\n   Test models: a:1",
                # A fence a quote opened ends with the quote.
                "> ```\n> Test models: b:1\n\nTest models: a:1", "> ```\n> code\nTest models: a:1",
                # Three backticks with one after them are inline code, no fence.
                "```inline``` text\nTest models: a:1",
                # After a fence, a longer one of its kind closing it.
                "```\ncode\n````\nTest models: a:1"):
            with self.subTest(body=body):
                self.assertEqual(self.tags(body), ["a:1"])

    def test_any_description_reads_in_linear_time(self):
        # Every pull request's and merge queue entry's changes job reads its
        # description, line or none: runs of decoration, quote markers,
        # bullets or white space that a backtracking pattern could split
        # many ways (40 underscores once took hours), and long tags. In a
        # process of its own, so that a pattern that backtracks fails the
        # test instead of hanging it.
        script = """
import sys, time
sys.path.insert(0, sys.argv[1])
import changes
bodies = ["*" * 100000, "_" * 100000, "`" * 100000, "~" * 100000, "> " + "`" * 100000,
          " " * 100000 + "x", "\\t" * 100000 + "x", "> " * 50000 + "x", ">" + " " * 100000 + "x",
          "- " * 50000, "* " * 50000, "1." * 50000, "<!--" * 25000, "```\\n" * 30000,
          "**Test models" + "*" * 100000, "Test models" + " " * 100000 + "x",
          "\\n".join(["_" * 40] * 2000), "Test models: a" + "!" * 100000 + "b",
          "Test models:" + " ," * 50000 + " a:1"]
start = time.perf_counter()
tags = [changes.models_line_tags(body) for body in bodies]
print(time.perf_counter() - start, tags[-2] == ["a" + "!" * 100000 + "b"], tags[-1])
"""
        res = subprocess.run([sys.executable, "-c", script, str(HERE)], capture_output=True, text=True, timeout=60,
                             check=True)
        seconds, long_tag, last = res.stdout.split(" ", 2)
        self.assertLess(float(seconds), 5)
        self.assertEqual((long_tag, last.strip()), ("True", "['a:1']"))

    def test_a_full_api_mark(self):
        """"(full api)" after a tag marks it: its model keeps the whole api
        contract wherever it stands on the line (line_api_table)."""
        items = changes.models_line_marked_tags
        self.assertEqual(items("Test models: qwen3.5:2b, qwen3.5:4b (full api), qwen3.5:9b (Full-API)"),
                         [("qwen3.5:2b", False), ("qwen3.5:4b", True), ("qwen3.5:9b", True)])
        for line in ("- **Test models:** `qwen3.5:2b`, `qwen3.5:4b` (full api)",
                     "Test models: qwen3.5:2b qwen3.5:4b(full api)",
                     "Test models: qwen3.5:2b, qwen3.5:4b ( FULL_API )",
                     "Test models: qwen3.5:2b, **qwen3.5:4b (full api)**",
                     "> Test models: qwen3.5:2b, qwen3.5:4b, (fullapi).",
                     "Test models: qwen3.5:2b, qwen3.5:4b (full\tapi)"):
            with self.subTest(line=line):
                self.assertEqual(items(f"Intro\n\n{line}\nOutro"), [("qwen3.5:2b", False), ("qwen3.5:4b", True)])
        # The tags are as without the marks; a tag marked at one of its places is marked.
        self.assertEqual(self.tags("Test models: a:1 (full api), b:1"), ["a:1", "b:1"])
        self.assertEqual(items("Test models: a:1, b:1\n- Test models: c:1, a:1 (full api)"),
                         [("a:1", True), ("b:1", False), ("c:1", False)])
        self.assertIsNone(items("<!-- Test models: a:1 (full api) -->"))
        # A mark that follows no model of its line is an error.
        for body in ("Test models: (full api) a:1", "Test models: a:1 (full api) (full api)",
                     "Test models: (full api)", "Test models: a:1\nTest models: (full api), b:1"):
            with self.subTest(body=body):
                with self.assertRaises(changes.ModelsLineError) as cm:
                    items(body)
                self.assertEqual(cm.exception.kind, "mark")
                self.assertIn('qwen3.5:2b, qwen3.5:4b (full api)"', str(cm.exception))
        # Any other words in brackets are tags, as before: no model of the catalog.
        self.assertEqual(items("Test models: a:1 (full), b:1 (api)"),
                         [("a:1", False), ("full", False), ("b:1", False), ("api", False)])

    def test_marks_read_in_linear_time(self):
        script = """
import sys, time
sys.path.insert(0, sys.argv[1])
import changes
bodies = ["Test models: a:1 " + "(" * 100000, "Test models: a:1 " + "( " * 50000,
          "Test models: a:1 (" + " " * 100000 + "full" + "_" * 100000 + "apix",
          "Test models: a:1 " + "(full" * 30000, "Test models: " + "a:1 (full api) " * 20000]
start = time.perf_counter()
items = [changes.models_line_marked_tags(body) for body in bodies]
print(time.perf_counter() - start, items[-1])
"""
        res = subprocess.run([sys.executable, "-c", script, str(HERE)], capture_output=True, text=True, timeout=60,
                             check=True)
        seconds, last = res.stdout.split(" ", 1)
        self.assertLess(float(seconds), 5)
        self.assertEqual(last.strip(), "[('a:1', True)]")

    def test_a_line_without_models_is_an_error(self):
        for body in ("Test models:", "Test models: `` , ;", "Test models: a:1\n**Test models:**"):
            with self.subTest(body=body):
                with self.assertRaises(changes.ModelsLineError) as cm:
                    self.tags(body)
                self.assertEqual(cm.exception.kind, "empty")

    def test_catalog_models_only_with_the_closest_named(self):
        cat = changes.load_catalog(CATALOG)
        self.assertEqual(changes.check_line_models(["QWEN3:0.6B", "d3:edge", "qwen3:0.6b"], cat),
                         ["qwen3:0.6b", "d3:edge"])
        with self.assertRaises(changes.ModelsLineError) as cm:
            changes.check_line_models(["qwen3:0.6", "d3:edge", "nope<b>:1"], cat)
        message = str(cm.exception)
        self.assertEqual(cm.exception.kind, "unknown")
        self.assertIn("`qwen3:0.6` (closest: qwen3:0.6b", message)
        # Anyone's text: shown only in a safe spelling.
        self.assertIn("`nope?b?:1`", message)
        self.assertIn("qwen3:0.6b", cm.exception.suggestions)
        # The first ten unknown tags are named, the rest counted.
        with self.assertRaises(changes.ModelsLineError) as cm:
            changes.check_line_models([f"x{i}:1" for i in range(6000)], cat)
        self.assertIn("`x9:1`; and 5990 more:", str(cm.exception))
        self.assertNotIn("`x10:1`", str(cm.exception))
        # An NPU entry no test runner's platform runs.
        with self.assertRaises(changes.ModelsLineError) as cm:
            changes.check_line_models(["qwen3-core:0.6b"], cat)
        self.assertEqual(cm.exception.kind, "unrunnable")
        self.assertIn("dev04", str(cm.exception))

    def test_only_a_pull_request_and_its_merge_queue_entry_read_it(self):
        body = "Test models: qwen3:0.6b, qwen3.5-oga-hipep:9b"
        for event, want in (("pull_request", ["qwen3:0.6b", "qwen3.5-oga-hipep:9b"]),
                            ("merge_group", ["qwen3:0.6b", "qwen3.5-oga-hipep:9b"]),
                            ("push", None), ("schedule", None), ("", None)):
            with self.subTest(event=event):
                d = changes.Decision(suites=None, pull_request=event == "pull_request",
                                     merge_group=event == "merge_group", push=event == "push")
                with_line(d, body)
                self.assertEqual(d.test_models, want)
        d = with_line(decision(), body)
        self.assertEqual(d.test_gpu, ["qwen3.5-oga-hipep:9b"])
        # No description read, or none with the line: nothing.
        self.assertIsNone(with_line(decision(), "No line here").test_models)
        d = decision()
        changes.apply_models_line(d, None, CATALOG)
        self.assertIsNone(d.test_models)


class Outputs(unittest.TestCase):
    """The outputs: the usual ones as they are, and the list's for the jobs."""

    def test_without_a_line_every_output_is_as_before(self):
        cat = changes.load_catalog(CATALOG)
        for files in (["src/server/server.cpp"], ["docs/x.md"], ["src/model_list.json"], None, []):
            for body in (None, "no line", "<!-- Test models: qwen3:0.6b -->"):
                with self.subTest(files=files, body=body):
                    plain = changes.decide(files, None, CATALOG, pull_request=True)
                    plain.pull_request = True
                    d = changes.decide(files, None, CATALOG, pull_request=True)
                    d.pull_request = True
                    changes.apply_models_line(d, body, CATALOG)
                    out = d.outputs()
                    self.assertEqual(out, plain.outputs())
                    self.assertEqual({k: v for k, v in out.items() if k.startswith("test_models")},
                                     dict.fromkeys(("test_models_list", "test_models", "test_models_api",
                                                    "test_models_hipep", "test_models_source",
                                                    "test_models_bench"), ""))
        self.assertTrue(cat)

    def test_with_a_line(self):
        d = decision(new_models=["qwen3.5-dflash2:9b"], gpu_models={"minicpm-v-4.7-oga-hipep:1b"})
        with_line(d, "Test models: gemma4-it:e4b, qwen3.5-oga-hipep:9b, qwen3:0.6b, qwen3.5-dflash2:9b")
        out = d.outputs()
        self.assertEqual(out["test_models_list"], "gemma4-it:e4b,qwen3.5-oga-hipep:9b,qwen3:0.6b,qwen3.5-dflash2:9b")
        # The line's NPU models, then those the change adds it does not name.
        self.assertEqual(out["test_models"], "gemma4-it:e4b,qwen3:0.6b,qwen3.5-dflash2:9b")
        self.assertEqual(out["test_models_hipep"], "qwen3.5-oga-hipep:9b,minicpm-v-4.7-oga-hipep:1b")
        self.assertEqual(out["test_models_source"], "gemma4-it:e4b")
        self.assertEqual(d.models_added(), ["minicpm-v-4.7-oga-hipep:1b"])
        self.assertIn("Test models line: 4 model(s) listed, 1 added for their new weights", out["summary"])
        # The usual selection's outputs stay as they were: the jobs leave them out.
        plain = decision(new_models=["qwen3.5-dflash2:9b"], gpu_models={"minicpm-v-4.7-oga-hipep:1b"})
        for key, value in plain.outputs().items():
            if key != "summary" and not key.startswith("test_models"):
                self.assertEqual(out[key], value, key)

    def test_the_marks_and_the_api_line(self):
        """test_models_list holds the line's marks (the merge queue's check
        compares them); test_models_api marks the NPU models that keep the
        whole api contract wherever they stand: marked, new, or with an
        edited catalog entry."""
        d = decision(new_models=["qwen3.5-dflash2:9b"])
        with_line(d, "Test models: qwen3.5:2b, QWEN3.5:4b (full api), qwen3.5:9b, qwen3.5-oga-hipep:9b (full api)")
        out = d.outputs()
        self.assertEqual(d.test_full_api, ["qwen3.5:4b", "qwen3.5-oga-hipep:9b"])
        self.assertEqual(out["test_models_list"], "qwen3.5:2b,qwen3.5:4b+api,qwen3.5:9b,qwen3.5-oga-hipep:9b+api")
        self.assertEqual(out["test_models"], "qwen3.5:2b,qwen3.5:4b,qwen3.5:9b,qwen3.5-dflash2:9b")
        self.assertEqual(out["test_models_api"], "qwen3.5:2b,qwen3.5:4b+api,qwen3.5:9b,qwen3.5-dflash2:9b+api")
        self.assertIn("names qwen3.5:2b, qwen3.5:4b (full api), qwen3.5:9b, qwen3.5-oga-hipep:9b (full api), and "
                      "qwen3.5-dflash2:9b comes with new weights", " ".join(d.reasons))
        # A new model the line names is marked there too, but not in the list.
        d = with_line(decision(new_models=["qwen3.5:9b"]), "Test models: qwen3.5:2b, qwen3.5:9b")
        self.assertEqual((d.outputs()["test_models_list"], d.outputs()["test_models_api"]),
                         ("qwen3.5:2b,qwen3.5:9b", "qwen3.5:2b,qwen3.5:9b+api"))
        # So is one whose catalog entry the change edits (its tools, thinking
        # or context fields are what api checks); an edited one it does not
        # list adds nothing.
        d = with_line(decision(edited_models={"qwen3.5:9b", "qwen3:0.6b", "qwen3.5-oga-hipep:9b"}),
                      "Test models: qwen3.5:2b, qwen3.5:9b, qwen3.5:4b, qwen3.5-oga-hipep:9b")
        self.assertEqual((d.outputs()["test_models_list"], d.outputs()["test_models_api"]),
                         ("qwen3.5:2b,qwen3.5:9b,qwen3.5:4b,qwen3.5-oga-hipep:9b",
                          "qwen3.5:2b,qwen3.5:9b+api,qwen3.5:4b"))

    def test_the_marks_mirror_npu_test(self):
        from npu_test.plan import API_LINE_FULL_MARK, SUITE_MODELS
        self.assertEqual(changes.FULL_API_MARK, API_LINE_FULL_MARK)
        self.assertEqual(list(changes.NIGHTLY_API_MODELS), SUITE_MODELS["api"]["full"])
        # No model id can hold the mark.
        self.assertFalse(changes.MODEL_ID.fullmatch("qwen3.5:4b" + changes.FULL_API_MARK))

    def test_the_benches_bench_the_listed_picks(self):
        class Sel:
            known, bench, shared, reasons = True, ["qwen3.5:4b", "qwen3:0.6b"], [], []
        d = with_line(decision(bench_selection=Sel()), "Test models: qwen3:0.6b")
        self.assertEqual(d.outputs()["test_models_bench"], '["qwen3:0.6b"]')
        d = with_line(decision(bench_selection=Sel()), "Test models: d3:edge")
        self.assertEqual(d.outputs()["test_models_bench"], "")

    def test_a_new_model_never_goes_untested(self):
        d = with_line(decision(new_models=["qwen3.5:9b"]), "Test models: d3:edge")
        self.assertEqual(d.models_npu(), ["d3:edge", "qwen3.5:9b"])


class Report(unittest.TestCase):
    """What the usual selection tests that no listed model covers."""

    def report(self, d: changes.Decision, body: str, engines=None, catalog: str = CATALOG) -> dict:
        with_line(d, body, catalog)
        return changes.models_line_report(d, changes.load_catalog(catalog), engines)

    def items(self, report: dict) -> dict:
        return {(i["kind"], i["subject"]): (i["cover"], i["via"]) for i in report["items"]}

    def test_families_kernels_and_the_panel(self):
        d = decision(families={"qwen3.5-dflash2", "d3"}, code_families={"lfm3", "qwen3"},
                     kernel_models={"qwen3.5:0.8b": "qwen3.5", "qwen3.5:4b": "qwen3.5"},
                     kernel_outputs={"xclbins-a": {"qwen3.5:0.8b": "qwen3.5"},
                                     "xclbins-b": {"qwen3.5:4b": "qwen3.5", "qwen3.5:2b": "qwen3.5"}},
                     kernel_sizes={"qwen3.5:0.8b": (0.8e9, 0.8e9, True), "qwen3.5:4b": (4e9, 4e9, True)},
                     unconfined="src/common/x.cpp belongs to no model family", unconfined_kinds={"shared"},
                     panel_kinds={"server"})
        report = self.report(d, "Test models: qwen3.5:2b, qwen3:4b")
        self.assertEqual(self.items(report), {
            # Every model of a family in full: any of it covers it; the
            # smallest would.
            ("family", "d3"): (["d3:edge"], []),
            ("family", "qwen3.5-dflash2"): (["qwen3.5-dflash2:9b"], []),
            # A family reached through code: one model; qwen3:4b covers qwen3.
            ("one-model", "lfm3"): (["lfm3:1.7b"], []),
            # A kernel output: any model that loads it covers it.
            ("kernel", "xclbins-a"): (["qwen3.5:0.8b"], ["qwen3.5:0.8b"]),
            # A panel: only all of its models.
            ("panel", "model"): (["qwen3:0.6b"], ["src/common/x.cpp"])})
        self.assertEqual(report["list"], ["qwen3.5:2b", "qwen3:4b"])
        self.assertEqual(report["jobs"]["npu"], ["qwen3.5:2b", "qwen3:4b"])

    def test_engines_hipep_source_and_untested_models(self):
        engines = changes.DevkitEngines({"d3_npu": {"families": ["d3"], "models": [], "uses": ["qwen3_5vl_npu"]},
                                         "qwen3_5vl_npu": {"families": ["qwen3.5"], "models": [], "uses": []}},
                                        frozenset())
        d = decision(devkit_families={"d3", "qwen3.5"}, devkit_build={"d3_npu", "qwen3_5vl_npu"},
                     devkit_areas={"dll"}, hipep=True, source_build=True, gpu_smallest={})
        items = self.items(self.report(d, "Test models: qwen3.5:2b", engines))
        self.assertEqual(items[("engine", "d3")], (["d3:edge"], ["d3_npu", "qwen3_5vl_npu"]))
        self.assertNotIn(("engine", "qwen3.5"), items)
        self.assertEqual(items[("hipep", "oga-hipep")], ([changes.HIPEP_SMOKE_MODEL], []))
        self.assertEqual(items[("source", "models-from-source")], (list(changes.SOURCE_TEST_MODELS), []))
        self.assertEqual(items[("extension", changes.EXTENSION_TEST_MODEL)], ([], []))
        # An oga-hipep model with no HIPEP job, an NPU one with no NPU suite.
        d = decision(suites=set(), run_tests=True, hipep=False)
        d.build_only = ["debian/control"]
        items = self.items(self.report(d, "Test models: qwen3.5-oga-hipep:9b, qwen3:0.6b"))
        self.assertEqual(items, {("untested", "qwen3.5-oga-hipep:9b"): ([], ["hipep"]),
                                 ("untested", "qwen3:0.6b"): ([], ["npu"])})

    def test_the_whole_tier_and_unmapped_kernels(self):
        d = decision(tier_block="src/model_list.json", kernel_outputs=None,
                     kernel_models={"qwen3.5:0.8b": "qwen3.5", "qwen3.5:4b": "qwen3.5"})
        items = self.items(self.report(d, "Test models: d3:edge"))
        # The whole tier's chat suite, and each suite's own models (of the
        # catalog's: no llama3.2:1b here).
        self.assertEqual(items, {("tier", "pr"): ([], ["src/model_list.json"]),
                                 ("kernel-family", "qwen3.5"): (["qwen3.5:0.8b"], []),
                                 ("suite", "serving"): (["qwen3:0.6b"], []),
                                 ("suite", "prefix_cache"): (["qwen3:0.6b", "gemma4-it:e2b"], []),
                                 ("suite", "api"): (["gemma4-it:e2b", "qwen3:0.6b"], []),
                                 ("suite", "decision"): (["d3:lite"], []),
                                 ("suite", "asr"): (["whisper-v3:turbo", "gemma4-it:e2b", "gemma4-it:e4b"], [])})
        # Everything covered: no item.
        self.assertEqual(self.report(decision(families={"d3"}, suites={"decision"}), "Test models: d3:lite")["items"],
                         [])

    def test_each_selected_suites_own_models(self):
        # Code no family owns (the server panel): beside the panel in chat,
        # every other suite the change selects runs its own models, which
        # the panel's models do not cover (they did not show before).
        def panel_change(**fields):
            return decision(unconfined="src/server/rest_handler.cpp belongs to no model family",
                            unconfined_kinds={"shared"}, panel_kinds={"server"}, **fields)

        body = "Test models: qwen3:0.6b, qwen3.5:0.8b, lfm3:1.7b, gemma4-it:e2b"
        want = {("suite", "serving"): (["llama3.2:1b"], ["server"]),
                ("suite", "embedding"): (["embed-gemma:300m"], ["server"]),
                ("suite", "decision"): (["d3:lite", "d1-omni:600m"], ["server"]),
                ("suite", "asr"): (["whisper-v3:turbo"], ["server"])}
        self.assertEqual(self.items(self.report(panel_change(), body, catalog=WIDE)), want)
        # Speech code: asr_chat's speech models too.
        got = self.items(self.report(panel_change(asr_full=True), body, catalog=WIDE))
        self.assertEqual(got[("suite", "asr")], (["whisper-v3:turbo", "gemma4-it:e4b", "gemma4-it:12b"], ["server"]))
        # A model the panel names is its row's, not a suite's again.
        got = self.items(self.report(panel_change(), "Test models: d3:lite", catalog=WIDE))
        self.assertEqual(got[("panel", "server")][0], ["qwen3:0.6b", "qwen3.5:0.8b", "lfm3:1.7b", "gemma4-it:e2b"])
        self.assertNotIn(("suite", "api"), got)
        self.assertEqual(got[("suite", "serving")], (["llama3.2:1b"], ["server"]))
        self.assertEqual(got[("suite", "decision")], (["d1-omni:600m"], ["server"]))
        # The stand-in panel runs its model in api and prefix_cache only.
        stand_in = decision(families={"lfm3"}, unconfined="src/include/minja/minja.hpp belongs to no model family",
                            unconfined_kinds={"shared"}, panel_kinds={"server"})
        self.assertEqual(self.items(self.report(stand_in, "Test models: lfm3:1.7b", catalog=WIDE)),
                         {("panel", "model"): (["qwen3:0.6b"], ["src/include/minja/minja.hpp"])})

    def test_a_suite_the_change_does_not_select(self):
        # A change to the asr suite's test: the jobs run asr alone, so no
        # chat (no panel row), and a chat model of the list loads nowhere.
        d = decision(suites={"asr"}, unconfined=".github/script/npu_test/suites/asr.py is a test",
                     unconfined_kinds={"tests"}, panel_kinds={"server"})
        report = self.report(d, "Test models: qwen3:0.6b", catalog=WIDE)
        self.assertEqual(self.items(report), {("suite", "asr"): (["whisper-v3:turbo", "gemma4-it:e2b"], ["server"]),
                                              ("untested", "qwen3:0.6b"): ([], ["kind"])})
        text = changes.render_models_report(changes.check_models_report(json.loads(json.dumps(report)), "changes"))
        self.assertIn("| NPU test jobs (Linux, Windows; XRT, HRX) | no listed model: it tests nothing |", text)
        self.assertIn("| listed model `qwen3:0.6b` | no suite the change selects runs a model of its kind", text)
        self.assertIn("| none: take it off the line |", text)
        # A listed model of the right kind covers its suite's own model.
        self.assertEqual(self.items(self.report(d, "Test models: whisper-v3:turbo", catalog=WIDE)),
                         {("suite", "asr"): (["gemma4-it:e2b"], ["server"])})
        # While the dev kit may stage more suites, devkit_stage.py says what
        # of the list loads nowhere.
        d = decision(suites={"asr"}, devkit_families={"d3"}, devkit_areas={"dll"})
        self.assertNotIn(("untested", "qwen3:0.6b"), self.items(self.report(d, "Test models: qwen3:0.6b")))

    def test_every_engine_rebuilt_names_no_engine(self):
        # A shared dev-kit header: the jobs run the panel and no model per
        # engine (devkit_stage.py), which reports what they run.
        d = decision(run_tests=False, suites=set(), devkit_everything=True, devkit_areas={"dll"},
                     devkit_families={"d3", "qwen3.5", "lfm3", "gemma4e"})
        self.assertEqual(self.report(d, "Test models: qwen3:0.6b")["items"], [])
        d = decision(run_tests=False, suites=set(), devkit_areas={"dll"}, devkit_families={"d3", "lfm3"})
        self.assertEqual(self.items(self.report(d, "Test models: qwen3:0.6b")),
                         {("engine", "d3"): (["d3:edge"], []), ("engine", "lfm3"): (["lfm3:1.7b"], [])})

    def test_an_edited_entry_runs_itself(self):
        # Another model of its family does not cover a catalog entry the
        # change edits.
        d = decision(families={"qwen3.5"}, suites={"chat", "api", "prefix_cache"}, edited_models={"qwen3.5:9b"})
        self.assertEqual(self.items(self.report(d, "Test models: qwen3.5:0.8b")),
                         {("entry", "qwen3.5:9b"): (["qwen3.5:9b"], [])})
        self.assertEqual(self.report(d, "Test models: qwen3.5:9b")["items"], [])
        # One with new weights joins the list anyway.
        d = decision(families={"qwen3.5"}, suites={"chat", "api", "prefix_cache"}, edited_models={"qwen3.5:9b"},
                     new_models=["qwen3.5:9b"])
        self.assertEqual(self.report(d, "Test models: qwen3.5:0.8b")["items"], [])

    def test_the_edited_entries_of_the_catalog(self):
        # add_catalog_files records the entries model_list.json edits.
        head = json.loads(CATALOG)
        base = json.loads(CATALOG)
        base["models"]["qwen3.5"]["9b"]["footprint"] = 7.6
        head["models"]["qwen3.5"]["9b"]["footprint"] = 7.7
        head["models"]["qwen3.5"]["27b"] = {"name": "qwen3.5-27b", "size": 27e9, "details": {"family": "qwen3.5"}}

        class Git:
            def show(self, side, path):
                return json.dumps(base) if side == "base" else json.dumps(head)

        d = changes.Decision(pull_request=True)
        text = json.dumps(head)
        changes.add_catalog_files(d, [changes.MODEL_LIST], Git(), text, changes.load_catalog(text))
        self.assertEqual(d.edited_models, {"qwen3.5:9b"})
        self.assertEqual(d.new_models, ["qwen3.5:27b"])

    def test_a_family_its_kernel_pick_does_not_cover(self):
        # gemma4e is reached through its frontend (one model) and through a
        # kernel output gemma4e-flash:e2b loads too: listing that model
        # covers the output, not gemma4e.
        d = decision(families=set(), frontend_families={"gemma4e"}, suites={"chat", "api", "prefix_cache", "asr"},
                     kernel_models={"gemma4-it:e2b": "gemma4e"},
                     kernel_outputs={"out-a": {"gemma4-it:e2b": "gemma4e", "gemma4e-flash:e2b": "gemma4e-flash"}},
                     kernel_sizes={"gemma4-it:e2b": (3e9, 3e9, True), "gemma4e-flash:e2b": (3.5e9, 3.5e9, True)})
        self.assertEqual(self.items(self.report(d, "Test models: gemma4e-flash:e2b", catalog=WIDE)),
                         {("one-model", "gemma4e"): (["gemma4-it:e2b"], [])})
        # When the kernel's row names a model of the family, it is its row.
        self.assertEqual(self.items(self.report(d, "Test models: qwen3:0.6b", catalog=WIDE)),
                         {("kernel", "out-a"): (["gemma4-it:e2b"], ["gemma4-it:e2b", "gemma4e-flash:e2b"])})

    def test_two_kinds_of_drafter(self):
        # One frontend serves an MTP assistant and a DFlash draft: a model
        # of each kind covers the family.
        d = decision(families={"gemma4e-dflash"}, suites={"chat", "api", "prefix_cache", "asr"})
        items = self.items(self.report(d, "Test models: nemotron3.5-bolt-dflash:e4b", catalog=WIDE))
        self.assertEqual(items, {("family", "gemma4e-dflash"): (["gemma4-mtp:e4b"], [])})
        items = self.items(self.report(d, "Test models: d3:edge", catalog=WIDE))
        self.assertEqual(items[("family", "gemma4e-dflash")], (["gemma4-mtp:e4b", "nemotron3.5-bolt-dflash:e4b"], []))
        self.assertEqual(self.report(d, "Test models: gemma4-mtp:e4b, nemotron3.5-bolt-dflash:e4b",
                                     catalog=WIDE)["items"], [])

    def test_the_hipep_smoke_test_model_by_model(self):
        # The smoke model, and the smallest oga-hipep model of each family
        # the change touches on the GPU path, each covered on its own (the
        # smoke model by itself): a model with new weights joins the list.
        d = decision(hipep=True, gpu_path_families={"qwen3.5"}, families={"qwen3"},
                     suites={"chat", "api", "prefix_cache"},
                     gpu_smallest={"qwen3.5": "qwen3.5-oga-hipep:9b", "minicpm-v-4.7": changes.HIPEP_SMOKE_MODEL},
                     gpu_models={changes.HIPEP_SMOKE_MODEL})
        self.assertEqual(self.items(self.report(d, "Test models: qwen3:0.6b")),
                         {("hipep", "oga-hipep"): (["qwen3.5-oga-hipep:9b"], [])})
        d.gpu_models = set()
        self.assertEqual(self.items(self.report(d, "Test models: qwen3.5-oga-hipep:9b, qwen3:0.6b")),
                         {("hipep", "oga-hipep"): ([changes.HIPEP_SMOKE_MODEL], [])})
        # Reached in a way not known file by file: the whole GPU panel.
        d.hipep_full = True
        self.assertEqual(self.items(self.report(d, "Test models: qwen3.5-oga-hipep:9b, qwen3:0.6b")),
                         {("hipep-panel", "oga-hipep"): ([], [])})

    def test_one_row_per_family(self):
        # A family one model of which runs for its code and whose engine is
        # rebuilt: one row, with both reasons.
        report = {"items": [{"kind": "one-model", "subject": "lfm3", "via": [], "cover": ["lfm3:1.7b"]},
                            {"kind": "engine", "subject": "lfm3", "via": ["lfm3_npu"], "cover": ["lfm3:1.7b"]}]}
        text = changes.render_models_report(None, report)
        rows = [l for l in text.splitlines() if l.startswith("| family `lfm3`")]
        self.assertEqual(len(rows), 1)
        self.assertIn("one model of it runs; the dev-kit engines it runs are rebuilt", rows[0])
        self.assertTrue(rows[0].endswith("| `lfm3:1.7b` |"))


    def test_api_on_a_familys_later_models(self):
        """line_api_table: of each family on the line (models_npu, in its
        order), the first, the marked, the new and the edited models run the
        whole api contract and the later ones its core cases (one of the
        nightly's api list the response shape), draft models, models of no
        chat suite and oga-hipep ones aside; only where the XRT jobs run
        api."""
        cat = model_list(**ENTRIES, **{
            "nemotron3.5-bolt__e4b": ("gemma4e", 4, {"asr": True}),
            "gemma4-mtp__e4b": ("gemma4e-dflash", 0.16, {"base_model": "gemma4-it:e4b",
                                                         "files": ["config.json", "mtp_weight.q4nx"]}),
            "nemotron3.5-bolt-dflash__e4b": ("gemma4e-dflash", 0.27, {"base_model": "gemma4-it:e4b",
                                                                      "files": ["dflash_weight.q4nx"]}),
            "qwen3.5-dflash2__4b": ("qwen3.5-dflash2", 0.6, {"base_model": "qwen3.5:4b"})})
        body = ("Test models: gemma4-it:e4b, gemma4-it:e2b, gemma4-mtp:e4b, nemotron3.5-bolt:e4b, "
                "nemotron3.5-bolt-dflash:e4b, qwen3.5:2b, qwen3.5:4b (full api), qwen3.5:0.8b, d3:edge, d3:lite, "
                "qwen3.5-oga-hipep:9b")
        report = self.report(decision(new_models=["qwen3.5:9b"]), body, catalog=cat)
        self.assertEqual(report["api_line"], [
            {"family": "gemma4e", "full": ["gemma4-it:e4b"], "core": ["nemotron3.5-bolt:e4b"],
             "shape": ["gemma4-it:e2b"]},
            {"family": "qwen3.5", "full": ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"], "core": ["qwen3.5:0.8b"],
             "shape": []}])
        self.assertEqual(report["full_api"], ["qwen3.5:4b"])
        # An oga-hipep model listed first stands for nothing on the XRT jobs.
        report = self.report(decision(), "Test models: qwen3.5-oga-hipep:9b, qwen3.5:4b, qwen3.5:9b")
        self.assertEqual(report["api_line"], [{"family": "qwen3.5", "full": ["qwen3.5:4b"], "core": ["qwen3.5:9b"],
                                               "shape": []}])
        # Drafts of one kind each draft for their own target, and keep it all.
        self.assertEqual(self.report(decision(), "Test models: qwen3.5-dflash2:4b, qwen3.5-dflash2:9b",
                                     catalog=cat)["api_line"], [])
        # A later model whose catalog entry the change edits keeps it too.
        report = self.report(decision(edited_models={"qwen3.5:9b"}), "Test models: qwen3.5:2b, qwen3.5:9b, qwen3.5:4b")
        self.assertEqual(report["api_line"], [{"family": "qwen3.5", "full": ["qwen3.5:2b", "qwen3.5:9b"],
                                               "core": ["qwen3.5:4b"], "shape": []}])
        self.assertEqual(self.report(decision(edited_models={"qwen3.5:9b"}),
                                     "Test models: qwen3.5:2b, qwen3.5:9b")["api_line"], [])
        # No family with two models, no api suite, a verified swap: no rows.
        self.assertEqual(self.report(decision(), "Test models: qwen3.5:4b, gemma4-it:e2b")["api_line"], [])
        self.assertEqual(self.report(decision(suites={"chat"}), "Test models: qwen3.5:2b, qwen3.5:4b")["api_line"],
                         [])
        d = with_line(decision(), "Test models: qwen3.5:2b, qwen3.5:4b")
        d.skip_for_swap()
        self.assertEqual(changes.models_line_report(d, changes.load_catalog(CATALOG), None)["api_line"], [])
        # The dev kit stages: its suites may add api.
        d = decision(suites={"chat"}, devkit_areas={"dll"}, devkit_families={"qwen3.5"})
        self.assertTrue(d.devkit_stage())
        self.assertEqual(self.report(d, "Test models: qwen3.5:2b, qwen3.5:4b")["api_line"],
                         [{"family": "qwen3.5", "full": ["qwen3.5:2b"], "core": ["qwen3.5:4b"], "shape": []}])

    def test_how_to_keep_a_later_models_contract(self):
        """full_api_example: the line in the form its author writes it, the
        first model the table caps (in the line's order: a core one or the
        response shape's) marked "(full api)" too, the line's own marks
        kept; for a family's row alone, that family's first; nothing when
        none is capped."""
        tokens = ["qwen3.5:2b", "gemma4-it:e4b", "qwen3.5:4b", "gemma4-it:e2b", "qwen3.5:9b+api"]
        rows = [{"family": "qwen3.5", "full": ["qwen3.5:2b", "qwen3.5:9b"], "core": ["qwen3.5:4b"], "shape": []},
                {"family": "gemma4e", "full": ["gemma4-it:e4b"], "core": [], "shape": ["gemma4-it:e2b"]}]
        self.assertEqual(changes.full_api_example(tokens, rows),
                         "Test models: qwen3.5:2b, gemma4-it:e4b, qwen3.5:4b (full api), gemma4-it:e2b, "
                         "qwen3.5:9b (full api)")
        self.assertEqual(changes.full_api_example(tokens, rows[1:]),
                         "Test models: qwen3.5:2b, gemma4-it:e4b, qwen3.5:4b, gemma4-it:e2b (full api), "
                         "qwen3.5:9b (full api)")
        self.assertEqual(changes.full_api_example(tokens, []), "")
        # The line that says how (full_api_how): in code spans for the
        # report, plain for the log and the notices; none for no cap.
        self.assertEqual(changes.full_api_how(tokens, rows[1:], code=True),
                         "To keep a later model's whole api contract (the one the change targets, or the only one a "
                         "changed kernel loads in), write `(full api)` after it on the line, as in `Test models: "
                         "qwen3.5:2b, gemma4-it:e4b, qwen3.5:4b, gemma4-it:e2b (full api), qwen3.5:9b (full api)`.")
        self.assertIn('write "(full api)" after it on the line, as in Test models: qwen3.5:2b,',
                      changes.full_api_how(tokens, rows))
        self.assertEqual(changes.full_api_how(tokens, []), "")
        # What it shows is a line the parser reads back with the mark.
        line = changes.full_api_example(tokens, rows)
        self.assertEqual(changes.models_line_marked_tags(line),
                         [("qwen3.5:2b", False), ("gemma4-it:e4b", False), ("qwen3.5:4b", True),
                          ("gemma4-it:e2b", False), ("qwen3.5:9b", True)])

    def test_the_table_is_what_each_job_caps(self):
        """changes.py's table (line_api_table) is what npu_test's plan caps
        on each XRT job (Plan.line_api_caps, from test_models_api), on the
        real catalog: #1726's, #1727's and #1708's lines and others."""
        import test_plan
        text = (REPO / changes.MODEL_LIST).read_text(encoding="utf-8")
        catalog = changes.load_catalog(text)
        models = test_plan.runner_catalog(catalog)
        for body, new, edited in (
                ("Test models: gemma4-it:e4b, gemma4-it:e2b, gemma4-mtp:e4b, nemotron3.5-bolt:e4b", [], set()),
                ("Test models: gemma4-it:e2b, gemma4-it:e4b", [], set()),
                ("Test models: qwen3.5:2b, qwen3.5:4b, qwen3.5:9b", [], set()),
                ("Test models: qwen3.5:2b, qwen3.5:4b, qwen3.5:9b", [], {"qwen3.5:9b"}),
                ("Test models: qwen3.5:2b, qwen3.5:4b (full api), qwen3.5:9b (full api)", [], set()),
                ("Test models: qwen3.5-oga-hipep:9b, qwen3.5:9b, qwen3.5:0.8b, qwen3.5:2b", ["qwen3.5:0.8b"], set()),
                ("Test models: qwen3.5:4b, qwen3.5-dflash2:4b, qwen3.5-dflash2:9b, qwen4-dflash2:35b-a3b, "
                 "qwen4-lowmem-dflash2:35b-a3b", [], set()),
                ("Test models: qwen4-lowmem:35b-a3b, qwen4:35b-a3b, d3:edge, d3:lite, qwen3:0.6b, qwen3:4b", [], set())):
            d = with_line(decision(new_models=new, edited_models=edited), body, text)
            table = changes.line_api_table(d.models_npu(), d.models_full_api(), catalog)
            want = {m: depth for row in table for depth in ("core", "shape") for m in row[depth]}
            for host in ("linux", "windows"):
                with self.subTest(body=body, host=host):
                    p = Plan(models, "pr", [], only_models=d.models_npu(), required=d.models_npu(), host_os=host,
                             api_line=d.models_api())
                    self.assertEqual(p.line_api_caps(), want)
        self.assertEqual(want, {"qwen4:35b-a3b": "core", "qwen3:4b": "shape"})


class CheckReport(unittest.TestCase):
    """The comment renders a pull request run's artifact: anyone's."""

    def good(self) -> dict:
        d = decision(families={"d3"}, unconfined="src/x.cpp", unconfined_kinds={"shared"}, panel_kinds={"server"})
        with_line(d, "Test models: qwen3:0.6b")
        return json.loads(json.dumps(changes.models_line_report(d, changes.load_catalog(CATALOG), None)))

    def test_its_own_reports_pass(self):
        report = self.good()
        self.assertEqual(changes.check_models_report(report, "changes")["list"], ["qwen3:0.6b"])
        error = changes.models_line_error_report(changes.ModelsLineError("x", "unknown", ["qwen3:0.6b"]))
        self.assertEqual(changes.check_models_report(error, "changes"),
                         {"error": {"kind": "unknown", "suggestions": ["qwen3:0.6b"]}})
        staged = {"version": 1, "source": "devkit-stage",
                  "items": [{"kind": "staged-kernel", "subject": "blob " + "a" * 40, "via": ["qwen3:0.6b"],
                             "cover": ["qwen3:0.6b"]}]}
        self.assertEqual(len(changes.check_models_report(staged, "devkit-stage")["items"]), 1)

    def test_the_marks_and_the_api_table(self):
        d = decision()
        with_line(d, "Test models: qwen3.5:2b, qwen3.5:9b (full api), qwen3.5:4b, gemma4-it:e4b, gemma4-it:e2b")
        report = changes.check_models_report(json.loads(json.dumps(
            changes.models_line_report(d, changes.load_catalog(CATALOG), None))), "changes")
        self.assertEqual(report["full_api"], ["qwen3.5:9b"])
        self.assertEqual(report["api_line"], [
            {"family": "qwen3.5", "full": ["qwen3.5:2b", "qwen3.5:9b"], "core": ["qwen3.5:4b"], "shape": []},
            {"family": "gemma4e", "full": ["gemma4-it:e4b"], "core": [], "shape": ["gemma4-it:e2b"]}])
        # A report of a branch from before them holds neither.
        older = self.good()
        del older["full_api"], older["api_line"]
        self.assertEqual({k: v for k, v in changes.check_models_report(older, "changes").items()
                          if k in ("full_api", "api_line")}, {"full_api": [], "api_line": []})

    def test_anything_else_fails(self):
        def bad(change):
            report = self.good()
            change(report)
            with self.assertRaises(ValueError):
                changes.check_models_report(report, "changes")

        for name, change in {
            "version": lambda r: r.update(version=2),
            "source": lambda r: r.update(source="devkit-stage"),
            "html in a model": lambda r: r["list"].append("<img src=x>:1"),
            "a mention": lambda r: r["added"].append("@someone:1"),
            "a link in a subject": lambda r: r["items"][0].update(subject="[x](https://e.example)"),
            "a newline": lambda r: r["items"][0].update(subject="a\n| forged | row |"),
            # A final newline too: Python's $ matches before one, fullmatch not.
            "a final newline in a subject": lambda r: r["items"][0].update(subject="evil\n"),
            "a final newline in a model": lambda r: r["list"].append("qwen3:0.6b\n"),
            "a final newline in a via": lambda r: r["items"][0]["via"].append("https://evil.example/x\n"),
            "a final newline in a cover": lambda r: r["items"][0]["cover"].append("qwen3:0.6b\n"),
            "carried not a bool": lambda r: r.update(carried="yes"),
            "a pipe": lambda r: r["items"][0]["via"].append("a|b"),
            "a kind": lambda r: r["items"][0].update(kind="script"),
            "a field": lambda r: r["items"][0].update(note="hi"),
            "a job": lambda r: r["jobs"].update(evil=[]),
            "not a bool": lambda r: r["runs"].update(npu="yes"),
            "too many": lambda r: r.update(list=["a:1"] * 101),
            "an untested reason": lambda r: r["items"].append(
                {"kind": "untested", "subject": "qwen3:0.6b", "via": ["text"], "cover": []}),
            "an error kind": lambda r: r.update(error={"kind": "boom", "suggestions": []}),
            "a mark in full_api": lambda r: r.update(full_api=["qwen3:0.6b+api"]),
            "html in full_api": lambda r: r.update(full_api=["<b>:1"]),
            "api_line not a list": lambda r: r.update(api_line="qwen3.5"),
            "html in an api_line family": lambda r: r.update(api_line=[
                {"family": "<b>x</b>", "full": [], "core": [], "shape": []}]),
            "a newline in an api_line family": lambda r: r.update(api_line=[
                {"family": "qwen3.5\n| x |", "full": [], "core": [], "shape": []}]),
            "a field in an api_line row": lambda r: r.update(api_line=[
                {"family": "qwen3.5", "full": [], "core": [], "shape": [], "note": "hi"}]),
            "a model in an api_line row": lambda r: r.update(api_line=[
                {"family": "qwen3.5", "full": ["@x:1"], "core": [], "shape": []}]),
            "too many api_line rows": lambda r: r.update(api_line=[
                {"family": "f", "full": [], "core": [], "shape": []}] * 101),
        }.items():
            with self.subTest(case=name):
                bad(change)


class Comment(unittest.TestCase):
    """The comment: the marker, the record of the list, and this file's text."""

    def body(self, changes_report, devkit_report=None, attempt="1", previous=None) -> str:
        return changes.models_line_comment(changes_report, devkit_report, "123", HEAD, "ROCm/FastFlowLM", attempt,
                                           previous)

    def test_a_run_with_the_line(self):
        d = decision(families={"d3"}, new_models=["qwen3.5:9b"])
        with_line(d, "Test models: qwen3:0.6b, qwen3.5:2b")
        report = changes.check_models_report(
            json.loads(json.dumps(changes.models_line_report(d, changes.load_catalog(CATALOG), None))), "changes")
        staged = changes.check_models_report(
            {"version": 1, "source": "devkit-stage", "items": [
                {"kind": "staged-kernel", "subject": "xclbins-k", "via": ["qwen3.5:0.8b"], "cover": ["qwen3.5:0.8b"]},
                {"kind": "family", "subject": "d3", "via": [], "cover": ["d3:edge"]}]}, "devkit-stage")
        body = self.body(report, staged)
        lines = body.splitlines()
        self.assertEqual(lines[0], changes.TEST_MODELS_MARKER)
        record = changes.TEST_MODELS_RECORD.search(body)
        self.assertEqual(record.groups(), (HEAD, "123", "1", "qwen3:0.6b,qwen3.5:2b"))
        # The attempt of the run that completed: a re-run of failed jobs
        # keeps the changes job that read the line.
        self.assertEqual(changes.comment_record(self.body(report, staged, attempt="2")),
                         {"head": HEAD, "run": "123", "attempt": "2", "models": ["qwen3:0.6b", "qwen3.5:2b"]})
        self.assertIn("run 123](https://github.com/ROCm/FastFlowLM/actions/runs/123) (attempt 2) for",
                      self.body(report, staged, attempt="2"))
        self.assertIn("| Added for their new weights | `qwen3.5:9b` |", body)
        self.assertIn("| family `d3` |", body)
        self.assertIn("| staged kernel `xclbins-k` |", body)
        # The same item from both reports is one row.
        self.assertEqual(body.count("| family `d3` |"), 1)
        # No HTML but the two comment lines; links only to the run.
        self.assertEqual([l for l in lines if "<" in l], lines[:2])
        self.assertEqual(re.findall(r"\]\((\S+)\)", body), ["https://github.com/ROCm/FastFlowLM/actions/runs/123"])

    def test_the_marks_and_the_api_table(self):
        d = with_line(decision(), "Test models: qwen3.5:2b, qwen3.5:4b, qwen3.5:9b (full api)")
        report = changes.check_models_report(
            json.loads(json.dumps(changes.models_line_report(d, changes.load_catalog(CATALOG), None))), "changes")
        body = self.body(report)
        # The record holds the line as test_models_list does: its order, its marks.
        self.assertEqual(changes.comment_record(body)["models"], ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b+api"])
        self.assertIn("| Listed | `qwen3.5:2b`, `qwen3.5:4b`, `qwen3.5:9b` (full api) |", body)
        self.assertIn("**api on a family's later models.**", body)
        self.assertIn("| `qwen3.5` | `qwen3.5:2b`, `qwen3.5:9b` | `qwen3.5:4b` | none |", body)
        # After the table, one line says how to keep a later model's whole
        # contract: the mark after it, on this run's own line.
        self.assertIn("| `qwen3.5` | `qwen3.5:2b`, `qwen3.5:9b` | `qwen3.5:4b` | none |\n\nTo keep a later model's "
                      "whole api contract (the one the change targets, or the only one a changed kernel loads in), "
                      "write `(full api)` after it on the line, as in `Test models: qwen3.5:2b, qwen3.5:4b (full api), "
                      "qwen3.5:9b (full api)`.\n", body)
        self.assertEqual(body.count("To keep a later model's whole api contract"), 1)
        self.assertIn("in its order or its (full api) marks too", body)
        # No HTML but the two comment lines; links only to the run.
        lines = body.splitlines()
        self.assertEqual([l for l in lines if "<" in l], lines[:2])
        self.assertEqual(re.findall(r"\]\((\S+)\)", body), ["https://github.com/ROCm/FastFlowLM/actions/runs/123"])
        # A verified swap's run carries the record before it, marks and all,
        # and says so when the line now differs in order or marks.
        d.skip_for_swap()
        carried = changes.check_models_report(
            json.loads(json.dumps(changes.models_line_report(d, changes.load_catalog(CATALOG), None))), "changes")
        swap = self.body(carried, previous=body)
        self.assertEqual(changes.comment_record(swap)["models"], ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b+api"])
        self.assertIn("that run tested `qwen3.5:2b`, `qwen3.5:4b`, `qwen3.5:9b` (full api).", swap)
        self.assertNotIn("The description now names", swap)
        swap = self.body(carried, previous=body.replace("qwen3.5:9b+api", "qwen3.5:9b"))
        self.assertIn("The description now names `qwen3.5:2b`, `qwen3.5:4b`, `qwen3.5:9b` (full api), which no run",
                      swap)

    def test_no_line_and_a_line_that_cannot_be_used(self):
        body = self.body(None)
        self.assertEqual(changes.TEST_MODELS_RECORD.search(body).group(4), "")
        self.assertIn("tested no Test models list: the description has no **Test models** line, or the run did "
                      "not get as far as reading it", body)
        error = changes.check_models_report(changes.models_line_error_report(
            changes.ModelsLineError("Test models: `x`", "unknown", ["qwen3:0.6b"])), "changes")
        body = self.body(error)
        self.assertEqual(changes.TEST_MODELS_RECORD.search(body).group(4), "")
        self.assertIn("a tag of it is no model of src/model_list.json", body)
        self.assertIn("Close matches: `qwen3:0.6b`", body)

    def test_a_verified_swap_records_the_list_it_carries(self):
        # The run of a verified dev-kit swap tests nothing: its record is the
        # list of the run before it, whose verdict it carries, whatever the
        # description names now.
        d = decision(families={"d3"})
        with_line(d, "Test models: qwen3:0.6b")
        d.skip_for_swap()
        report = changes.check_models_report(
            json.loads(json.dumps(changes.models_line_report(d, changes.load_catalog(CATALOG), None))), "changes")
        self.assertEqual((report["carried"], report["items"]), (True, []))
        previous = self.body(changes.check_models_report(json.loads(json.dumps(changes.models_line_report(
            with_line(decision(), "Test models: d3:edge"), changes.load_catalog(CATALOG), None))), "changes"))
        body = self.body(report, previous=previous)
        self.assertEqual(changes.comment_record(body)["models"], ["d3:edge"])
        self.assertIn("built and tested nothing", body)
        self.assertIn("that run tested `d3:edge`", body)
        self.assertIn("The description now names `qwen3:0.6b`, which no run of this pull request tested", body)
        self.assertNotIn("The description now names", self.body(report, previous=previous.replace("d3:edge",
                                                                                                  "qwen3:0.6b")))
        # With no record before it, none.
        body = self.body(report)
        self.assertEqual(changes.comment_record(body)["models"], [])
        self.assertIn("that run tested no Test models list", body)
        self.assertIn("builds and tests nothing", changes.render_models_report(report))

    def test_the_cli_reads_the_downloaded_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = with_line(decision(families={"d3"}), "Test models: qwen3:0.6b")
            changes.write_models_report(root / "changes" / "report.json",
                                        changes.models_line_report(d, changes.load_catalog(CATALOG), None))
            out = cli("--test-models-comment", str(root), "--run-id", "77", "--head-sha", HEAD)
            body = json.loads(out.stdout)["body"]
            self.assertTrue(body.startswith(changes.TEST_MODELS_MARKER + "\n"))
            self.assertIn(" run=77 attempt=1 models=qwen3:0.6b -->", body)
            # A verified swap's run, with the comment it replaces.
            d.skip_for_swap()
            changes.write_models_report(root / "changes" / "report.json",
                                        changes.models_line_report(d, changes.load_catalog(CATALOG), None))
            (root / "previous.md").write_text(body.replace("qwen3:0.6b", "d3:edge"), encoding="utf-8")
            out = cli("--test-models-comment", str(root), "--run-id", "78", "--run-attempt", "2", "--head-sha", HEAD,
                      "--previous-comment", str(root / "previous.md"))
            self.assertIn(" run=78 attempt=2 models=d3:edge -->", json.loads(out.stdout)["body"])
            # A report this file did not write as it is: no comment.
            (root / "changes" / "report.json").write_text('{"version": 1, "source": "changes", "list": "x"}')
            res = cli("--test-models-comment", str(root), "--run-id", "77", "--head-sha", HEAD, check=False)
            self.assertEqual((res.returncode, res.stdout), (1, ""))
            self.assertIn("cannot be used", res.stderr)


class FakeApi:
    """The GitHub reads models_line_guard makes: the pull request's head,
    its runs of Build and Test on it (runs: one answer per look, the last
    repeats) and its comments (comments: one answer per page read, the last
    repeats)."""

    def __init__(self, head: str, comments: list, runs: list | None = None):
        self.head = head
        self.answers = comments
        self.runs = runs if runs is not None else [[run_of(head)]]
        self.calls = 0
        self.run_calls = 0

    def get(self, path, params=None):
        if path.startswith("pulls/"):
            return {"head": {"sha": self.head}}
        if path.startswith("actions/workflows/"):
            assert params["event"] == "pull_request" and params["head_sha"] == self.head, params
            self.run_calls += 1
            return {"workflow_runs": self.runs[min(self.run_calls, len(self.runs)) - 1]}
        self.calls += 1
        return self.answers[min(self.calls, len(self.answers)) - 1]


def run_of(head: str, run: str = "9", attempt: int = 1, status: str = "completed", conclusion: str = "success",
           created: str = "2026-12-18T09:00:00Z") -> dict:
    return {"id": int(run), "event": "pull_request", "head_sha": head, "run_attempt": attempt, "status": status,
            "conclusion": conclusion if status == "completed" else None, "created_at": created}


def comment(head: str, models: str, run: str = "9", login: str = changes.TEST_MODELS_BOT,
            updated: str = "2026-12-18T10:00:00Z", attempt: str = "1") -> dict:
    body = (f"{changes.TEST_MODELS_MARKER}\n<!-- flm-test-models-record head={head} run={run} attempt={attempt} "
            f"models={models} -->\n### Test models\n")
    return {"user": {"login": login}, "body": body, "updated_at": updated}


class Guard(unittest.TestCase):
    """A merge queue entry tests its list only when its pull request's last
    run on its head tested the same one."""

    REF = "refs/heads/gh-readonly-queue/main/pr-1551-" + "b" * 40
    LEAD = "the test list changed after the last PR run; re-run the PR"

    def guard(self, api, models, wait=60):
        sleeps = []
        clock = iter(range(0, 10000, 20))
        why = changes.models_line_guard(api, self.REF, models, wait=wait, pause=20,
                                        sleep=sleeps.append, clock=lambda: next(clock))
        return why, sleeps

    def test_the_same_list_in_the_same_order_with_the_same_marks(self):
        api = FakeApi(HEAD, [[comment(HEAD, "qwen3.5:2b,qwen3.5-dflash2:9b")]])
        self.assertEqual(self.guard(api, ["qwen3.5:2b", "qwen3.5-dflash2:9b"]), (None, []))
        api = FakeApi(HEAD, [[comment(HEAD, "qwen3.5:2b,qwen3.5:4b+api")]])
        self.assertEqual(self.guard(api, ["qwen3.5:2b", "qwen3.5:4b+api"]), (None, []))
        # The order and the marks pick the models whose whole api contract
        # runs (line_api_table): another order, a mark more or less, is
        # another list (the record of a run before the marks has none).
        for record, now in (("qwen3.5:2b,qwen3.5:4b", ["qwen3.5:4b", "qwen3.5:2b"]),
                            ("qwen3.5:2b,qwen3.5:4b", ["qwen3.5:2b", "qwen3.5:4b+api"]),
                            ("qwen3.5:2b,qwen3.5:4b+api", ["qwen3.5:2b", "qwen3.5:4b"])):
            with self.subTest(record=record, now=now):
                why, _ = self.guard(FakeApi(HEAD, [[comment(HEAD, record)]]), now)
                self.assertTrue(why.startswith(self.LEAD))
                self.assertIn("the order and the (full api) marks count", why)
        why, _ = self.guard(FakeApi(HEAD, [[comment(HEAD, "qwen3.5:2b,qwen3.5:4b")]]), ["qwen3.5:2b", "qwen3.5:4b+api"])
        self.assertIn("tested qwen3.5:2b, qwen3.5:4b, and its description now names qwen3.5:2b, qwen3.5:4b (full api)",
                      why)

    def test_another_list(self):
        api = FakeApi(HEAD, [[comment(HEAD, "qwen3.5:2b")]])
        why, _ = self.guard(api, ["qwen3.5:2b", "d3:edge"])
        self.assertTrue(why.startswith(self.LEAD))
        self.assertIn("tested qwen3.5:2b, and its description now names qwen3.5:2b, d3:edge", why)
        # A run with no line recorded none.
        why, _ = self.guard(FakeApi(HEAD, [[comment(HEAD, "")]]), ["d3:edge"])
        self.assertIn("tested with no Test models line", why)

    def test_it_waits_for_the_record_of_the_run_on_its_head(self):
        # The comment of the run on the head comes once that run completes.
        old = comment("c" * 40, "qwen3.5:2b", run="8", updated="2026-12-18T09:00:00Z")
        api = FakeApi(HEAD, [[old], [old], [old, comment(HEAD, "d3:edge", updated="2026-12-18T11:00:00Z")]])
        self.assertEqual(self.guard(api, ["d3:edge"]), (None, [20, 20]))
        # Never: it fails after the wait.
        why, sleeps = self.guard(FakeApi(HEAD, [[old]]), ["qwen3.5:2b"])
        self.assertIn("records run 8 (attempt 1) on cccccccccc, not its last run on its head ffffffffff, run 9 "
                      "(attempt 1)", why)
        self.assertEqual(sleeps, [20, 20])
        why, _ = self.guard(FakeApi(HEAD, [[]]), ["qwen3.5:2b"])
        self.assertIn("has no Test models comment", why)

    def test_only_the_record_of_the_last_run_and_attempt_counts(self):
        # The line edited, then Re-run all jobs: attempt 2 tested d3:edge;
        # until its comment comes, the record is attempt 1's.
        first = comment(HEAD, "qwen3.5:2b", updated="2026-12-18T09:00:00Z")
        second = comment(HEAD, "d3:edge", attempt="2", updated="2026-12-18T11:00:00Z")
        runs = [[run_of(HEAD, attempt=2)]]
        self.assertEqual(self.guard(FakeApi(HEAD, [[first], [second]], runs), ["d3:edge"]), (None, [20]))
        why, _ = self.guard(FakeApi(HEAD, [[first]], runs), ["qwen3.5:2b"])
        self.assertIn("records run 9 (attempt 1) on ffffffffff, not its last run on its head ffffffffff, run 9 "
                      "(attempt 2)", why)
        # A newer run's: the older run's record is not its list.
        runs = [[run_of(HEAD, "10", created="2026-12-18T10:00:00Z"), run_of(HEAD)]]
        why, _ = self.guard(FakeApi(HEAD, [[first]], runs), ["qwen3.5:2b"])
        self.assertIn("not its last run on its head ffffffffff, run 10 (attempt 1)", why)

    def test_which_run_is_the_last(self):
        record = [[comment(HEAD, "d3:edge")]]
        # A newer run at its first attempt (a draft marked ready) is passed
        # over, and so is one that ended otherwise than passing or failing.
        for newer in (run_of(HEAD, "10", status="in_progress", created="2026-12-18T10:00:00Z"),
                      run_of(HEAD, "10", conclusion="cancelled", created="2026-12-18T10:00:00Z")):
            with self.subTest(newer=newer):
                self.assertEqual(self.guard(FakeApi(HEAD, record, [[newer, run_of(HEAD)]]), ["d3:edge"]), (None, []))
        # A run being re-run: its record is still to come.
        rerun = [[run_of(HEAD, attempt=2, status="in_progress")], [run_of(HEAD, attempt=2)]]
        api = FakeApi(HEAD, [[comment(HEAD, "d3:edge", attempt="2")]], rerun)
        self.assertEqual(self.guard(api, ["d3:edge"]), (None, [20]))
        why, _ = self.guard(FakeApi(HEAD, record, [[run_of(HEAD, attempt=2, status="in_progress")]]), ["d3:edge"])
        self.assertIn("has no run on its head ffffffffff whose Test models record counts (run 9 on ffffffffff is "
                      "being re-run (attempt 2))", why)
        why, _ = self.guard(FakeApi(HEAD, record, [[run_of("c" * 40)]]), ["d3:edge"])
        self.assertIn("no pull_request run of Build and Test on ffffffffff has passed or failed", why)

    def test_only_the_bots_comment_counts(self):
        forged = comment(HEAD, "d3:edge", login="someone", updated="2026-12-18T12:00:00Z")
        api = FakeApi(HEAD, [[comment(HEAD, "qwen3.5:2b"), forged]])
        why, _ = self.guard(api, ["d3:edge"])
        self.assertIn("tested qwen3.5:2b", why)

    def test_pages_and_a_bad_ref(self):
        page = [comment(HEAD, "x:1", updated="2026-12-18T00:00:00Z")] + [{"user": {"login": "a"}, "body": "hi"}] * 99
        api = FakeApi(HEAD, [page, [comment(HEAD, "d3:edge")]])
        self.assertEqual(self.guard(api, ["d3:edge"])[0], None)
        self.assertIn("names no pull request", changes.models_line_guard(FakeApi(HEAD, [[]]), "refs/heads/x", ["a:1"]))

    def test_the_cli(self):
        res = cli("--test-models-guard", "d3:edge", check=False)
        self.assertEqual(res.returncode, 2)
        self.assertIn("--test-models-guard needs --queue-ref", res.stderr)
        res = cli("--queue-ref", self.REF, "--files", "x", check=False)
        self.assertIn("--queue-ref is for --queue-judge or --test-models-guard", res.stderr)


class Cli(unittest.TestCase):
    """changes.py with --pr-body-file, as the changes job runs it."""

    def run_cli(self, body: str, *args: str, check: bool = True):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "body.md"
            path.write_text(body, encoding="utf-8")
            report = Path(tmp) / "out" / "report.json"
            res = cli("--files", "src/server/server.cpp", "--pr-body-file", str(path),
                      "--test-models-report", str(report), *args, check=check)
            return res, (json.loads(report.read_text()) if report.is_file() else None)

    def test_a_line(self):
        res, report = self.run_cli("Test models: qwen3:0.6b", "--event", "pull_request")
        out = outputs_of(res.stdout)
        self.assertEqual((out["test_models_list"], out["test_models"]), ("qwen3:0.6b", "qwen3:0.6b"))
        self.assertEqual(report["list"], ["qwen3:0.6b"])
        self.assertIn("changes: Test models: not covered: | panel `server`", res.stdout)

    def test_a_line_with_marks(self):
        res, report = self.run_cli("Test models: qwen3.5:2b, qwen3.5:4b, qwen3.5:9b (full api), gemma4-it:e2b",
                                   "--event", "pull_request")
        out = outputs_of(res.stdout)
        self.assertEqual((out["test_models_list"], out["test_models_api"]),
                         ("qwen3.5:2b,qwen3.5:4b,qwen3.5:9b+api,gemma4-it:e2b",
                          "qwen3.5:2b,qwen3.5:4b,qwen3.5:9b+api,gemma4-it:e2b"))
        self.assertEqual(out["test_models"], "qwen3.5:2b,qwen3.5:4b,qwen3.5:9b,gemma4-it:e2b")
        self.assertEqual((report["full_api"], report["api_line"]),
                         (["qwen3.5:9b"], [{"family": "qwen3.5", "full": ["qwen3.5:2b", "qwen3.5:9b"],
                                            "core": ["qwen3.5:4b"], "shape": []}]))
        how = ("o keep a later model's whole api contract (the one the change targets, or the only one a changed "
               "kernel loads in), write \"(full api)\" after it on the line, as in Test models: qwen3.5:2b, "
               "qwen3.5:4b (full api), qwen3.5:9b (full api), gemma4-it:e2b.\n")
        # The log names each family's whole-contract and capped models, then
        # says in one line how to keep a capped one's whole contract.
        self.assertIn("changes: Test models: api on the qwen3.5 family: the whole contract on qwen3.5:2b, "
                      "qwen3.5:9b; core cases on qwen3.5:4b\n", res.stdout)
        self.assertIn("changes: Test models: t" + how, res.stdout)
        self.assertEqual(res.stdout.count("keep a later model's whole api contract"), 2)
        # An annotation too, which the run's checks show before the comment.
        self.assertIn("::notice title=Test models::api on the qwen3.5 family: the whole contract on qwen3.5:2b, "
                      "qwen3.5:9b; core cases on qwen3.5:4b. T" + how, res.stdout)
        self.assertEqual(res.stdout.count("::notice title=Test models::"), 1)
        # In the step summary too, after the table.
        self.assertIn("write `(full api)` after it on the line", changes.render_models_report(report))
        res, report = self.run_cli("Test models: qwen3.5:2b (full api) (full api)", "--event", "pull_request",
                                   check=False)
        self.assertEqual((res.returncode, report["error"]["kind"]), (1, "mark"))
        self.assertIn("a (full api) mark of it follows no model", changes.render_models_report(
            changes.check_models_report(report, "changes")))

    def test_the_cap_switch(self):
        """--api-line-cap off (CI_API_LINE_CAP, through detect-changes): no
        test_models_api, so the XRT jobs run the whole api contract on every
        listed model, and the report shows no cap; the list and its marks,
        which the merge queue's check compares, are as with it on."""
        body = "Test models: qwen3.5:2b, qwen3.5:4b, qwen3.5:9b (full api)"
        on, on_report = self.run_cli(body, "--event", "pull_request", "--api-line-cap", "on")
        self.assertEqual(outputs_of(on.stdout), outputs_of(self.run_cli(body, "--event", "pull_request")[0].stdout))
        off, report = self.run_cli(body, "--event", "pull_request", "--api-line-cap", "off")
        out = outputs_of(off.stdout)
        self.assertEqual((out["test_models_list"], out["test_models"], out["test_models_api"]),
                         ("qwen3.5:2b,qwen3.5:4b,qwen3.5:9b+api", "qwen3.5:2b,qwen3.5:4b,qwen3.5:9b", ""))
        self.assertEqual((report["full_api"], report["api_line"], on_report["api_line"][0]["core"]),
                         (["qwen3.5:9b"], [], ["qwen3.5:4b"]))
        self.assertNotIn("changes: Test models: api on the", off.stdout)
        self.assertNotIn("::notice title=Test models::", off.stdout)
        self.assertNotIn("keep a later model's whole api contract", off.stdout)
        self.assertNotIn("keep a later model's whole api contract", changes.render_models_report(report))
        self.assertIn("every case of api too (the api line cap is off", off.stdout)
        self.assertEqual({k: v for k, v in out.items() if k not in ("test_models_api", "summary")},
                         {k: v for k, v in outputs_of(on.stdout).items() if k not in ("test_models_api", "summary")})
        self.assertNotEqual(cli("--api-line-cap", "maybe", check=False).returncode, 0)

    def test_off_a_pull_request_the_line_is_not_read(self):
        res, report = self.run_cli("Test models: qwen3:0.6b", "--event", "push")
        self.assertEqual(outputs_of(res.stdout)["test_models_list"], "")
        self.assertIsNone(report)

    def test_a_line_that_cannot_be_used_fails(self):
        res, report = self.run_cli("Test models: qwen3:0.66b", "--event", "merge_group", check=False)
        self.assertEqual(res.returncode, 1)
        self.assertIn("::error title=Test models::Test models: no model of src/model_list.json is `qwen3:0.66b`",
                      res.stdout)
        self.assertEqual(report["error"]["kind"], "unknown")
        self.assertIn("qwen3:0.6b", report["error"]["suggestions"])

    def test_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary, output = Path(tmp) / "summary.md", Path(tmp) / "out.txt"
            body = Path(tmp) / "body.md"
            body.write_text("Test models: qwen3:0.6b")
            cli("--files", "src/server/server.cpp", "--event", "pull_request", "--pr-body-file", str(body),
                "--github-output", env={"GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output)})
            text = summary.read_text()
            self.assertIn("### Test models", text)
            self.assertIn("| Listed | `qwen3:0.6b` |", text)
            self.assertIn("test_models_list=qwen3:0.6b\n", output.read_text())


class Selectors(unittest.TestCase):
    """ci_select.py applies the line as changes.py does: the same outputs."""

    def test_both_selectors_agree(self):
        for files, body in ((["src/server/server.cpp"], "Test models: qwen3:0.6b, d3:edge"),
                            (["src/model_list.json"], "Test models: qwen3.5-oga-hipep:9b"),
                            (["docs/a.md"], "Test models: qwen3:0.6b"),
                            (["src/server/server.cpp"], "no line")):
            for event in ("pull_request", "merge_group", "push"):
                with self.subTest(files=files, body=body, event=event):
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "b.md"
                        path.write_text(body)
                        args = ci_select.argparse.Namespace(
                            base="", head="HEAD", files=files, repo=REPO, swap_verified="", swap_carried="",
                            event=event, pr_body_file=str(path))
                        inp = ci_select.gather(args)
                        inp.head_catalog = CATALOG
                        manifest = ci_select.Manifest.load(REPO / ci_select.MANIFEST)
                        ours = ci_select.select_outputs(inp, manifest)[0]
                        legacy = ci_select.legacy_outputs(inp)
                        self.assertEqual({k: v for k, v in legacy.items() if k != "summary"},
                                         {k: v for k, v in ours.items()
                                          if k not in ("summary", "windows", "windows_variants")})
                        listed = event != "push" and "Test models" in body
                        self.assertEqual(bool(legacy["test_models_list"]), listed)


def runner_plan(listed: list, host: str, part_suites=None) -> Plan:
    cat = {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9), Model(id="llama3.2:1b", family="llama3", size=1e9),
        Model(id="gemma4-it:e2b", family="gemma4e", size=3e9, asr=True),
        Model(id="d3:edge", family="d3", size=0.6e9, labels=["decision"]),
        Model(id="d3:lite", family="d3", size=0.8e9, labels=["decision"]),
        Model(id="whisper-v3:turbo", family="whisper-v3", size=0.6e9, asr=True),
        Model(id="embed-gemma:300m", family="embed-gemma", size=0.3e9, labels=["embeddings"]),
        Model(id="qwen3.5:2b", family="qwen3.5", size=2e9),
        Model(id="qwen3.5-oga-hipep:9b", family="qwen3.5", size=7.5e9, backend="oga-hipep"))}
    return Plan(cat, "pr", [], only_models=list(listed), required=list(listed), host_os=host)


class NpuTestPlan(unittest.TestCase):
    """What npu_test runs for a list (the jobs pass it as --models and as
    --required-models, and no family, panel or kernel pick): each listed
    model in every suite of its kind, and nothing else."""

    def test_each_model_in_every_suite_of_its_kind(self):
        listed = ["qwen3.5:2b", "gemma4-it:e2b", "d3:edge", "whisper-v3:turbo", "qwen3.5-oga-hipep:9b"]
        for host in ("linux", "windows"):
            p = runner_plan(listed, host)
            with self.subTest(host=host):
                self.assertEqual(p.chat(), ["qwen3.5:2b", "gemma4-it:e2b"])
                self.assertEqual(set(p.suite("api")), {"qwen3.5:2b", "gemma4-it:e2b"})
                self.assertEqual(set(p.suite("prefix_cache")), {"qwen3.5:2b", "gemma4-it:e2b"})
                self.assertEqual(p.suite("asr_chat"), ["gemma4-it:e2b"])
                self.assertEqual(p.suite("whisper"), ["whisper-v3:turbo"])
                self.assertEqual(p.suite("decision"), ["d3:edge"])
                for name in ("serving", "embedding", "rerank", "tts"):
                    self.assertEqual(p.suite(name), [], name)
                # Nothing but the listed NPU models loads, the oga-hipep one
                # being Test Windows HIPEP's.
                self.assertEqual(set(p.planned(["chat", "serving", "prefix_cache", "api", "embedding", "rerank",
                                                "decision", "asr"])), set(listed) - {"qwen3.5-oga-hipep:9b"})
        # A fixed list's model runs its suite when listed.
        self.assertEqual(runner_plan(["qwen3:0.6b"], "linux").suite("serving"), ["qwen3:0.6b"])
        self.assertEqual(runner_plan(["d3:lite"], "linux").chat(), [])


class Staging(tds.StageCase):
    """devkit_stage.py --test-models: the staged kernels no listed model loads."""

    def setUp(self):
        super().setUp()
        assignment, catalog = json.loads(json.dumps(tds.ASSIGNMENT)), json.loads(json.dumps(tds.CATALOG))
        assignment["models"]["big:8b"] = {"folder": "Big-8B-NPU2",
                                          "kernels": {"attn.xclbin": "xclbins-a", "layer.xclbin": "xclbins-b"}}
        catalog["models"]["qwen3"]["0.6b"]["size"] = 6e8
        catalog["models"]["big"] = {"8b": {"name": "Big-8B-NPU2", "size": 8e9, "details": {"family": "big"}}}
        self.write_json("flm-dev-kit/FLM_Xclbin/kernel_assignment.json", assignment)
        self.write_json("src/model_list.json", catalog)
        for rel, text in (("Big-8B-NPU2/attn.xclbin", "attn"), ("Big-8B-NPU2/layer.xclbin", "layer")):
            self.write(f"src/xclbins/{rel}", f"old {text}")
            p = self.xclbins / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"new {text}", encoding="utf-8")

    def items(self, listed: str, report: Path) -> tuple[dict, str, dict]:
        code, text, out = self.stage("--test-models", listed, "--test-models-report", str(report),
                                     families="", kernels=["qwen3:0.6b", "big:8b"])
        self.assertEqual(code, 0, text)
        data = json.loads(report.read_text())
        changes.check_models_report(data, "devkit-stage")
        return {i["subject"]: (i["kind"], i["cover"], i["via"]) for i in data["items"]}, text, out

    def test_the_staged_kernels_no_listed_model_loads(self):
        report = self.tmp / "report" / "report.json"
        # xclbins-a, staged into both folders, is loaded by qwen3:0.6b and
        # big:8b; xclbins-b by big:8b alone.
        items, text, out = self.items("qwen3:0.6b", report)
        self.assertEqual(items, {"xclbins-b": ("staged-kernel", ["big:8b"], ["big:8b"])})
        self.assertIn("#### Test models", text)
        self.assertIn("| staged kernel `xclbins-b` |", text)
        # d3:lite loads in no suite the jobs run (the staged kernels' chat
        # suites): it covers nothing, and is a listed model no job loads.
        items, _, _ = self.items("d3:lite", report)
        self.assertEqual(items, {"xclbins-a": ("staged-kernel", ["qwen3:0.6b"], ["qwen3:0.6b", "big:8b"]),
                                 "xclbins-b": ("staged-kernel", ["big:8b"], ["big:8b"]),
                                 "d3:lite": ("untested", [], ["kind"])})
        # An empty list (no NPU model of the line): every staged kernel.
        items, _, _ = self.items("", report)
        self.assertEqual(set(items), {"xclbins-a", "xclbins-b"})
        self.assertEqual(self.items("big:8b", report)[0], {})
        # The usual selection stays in the outputs (the jobs leave it out),
        # and without a line nothing is reported.
        report.unlink()
        code, text, plain = self.stage(families="", kernels=["qwen3:0.6b", "big:8b"])
        self.assertEqual(out, plain)
        self.assertNotIn("Test models", text)
        self.assertFalse(report.exists())


class CheckoutKernels(unittest.TestCase):
    """The kernel items on the checkout's catalog and kernel_assignment.json,
    in changes.py's report (kernel_outputs) and devkit_stage.py
    --test-models' (staged_outputs) alike, go by the rule kernel_models and
    devkit-stage's kernel-models pick by (changes.py kernel_loads,
    slot_outputs): a verify kernel is its draft package's alone, which
    neither its base nor an alias that is no draft package loads
    (ornith1.5:9b runs the Qwen3.5-9B engine from qwen3.5:9b's folder,
    without one), and each design of an artifact of several is an output of
    its own (parakeet_tdt/dec_loop's: v2's dec_loop.xclbin, v3's
    dec_loop_v3.xclbin)."""

    NINE_B = ("Qwen3.5-9B-NPU2/verify.xclbin", "Qwen3.5-9B-NPU2/layer.xclbin")
    VERIFY_9B = "xclbins-Qwen3_5_verify_switches_9b/verify.xclbin"
    PARAKEET = ("Parakeet-TDT-0.6B-v2-NPU2/dec_loop.xclbin", "Parakeet-TDT-0.6B-v3-NPU2/dec_loop_v3.xclbin")
    DEC_LOOP_V3 = "xclbins-parakeet_tdt_dec_loop_g1/dec_loop_v3.xclbin"

    def setUp(self):
        self.text = (REPO / changes.MODEL_LIST).read_text(encoding="utf-8")
        self.assignment = changes.load_assignment(
            (REPO / changes.KERNEL_ASSIGNMENT).read_text(encoding="utf-8")) or {}
        catalog = changes.load_catalog(self.text)
        missing = [m for m in ("qwen3.5:9b", "qwen3.5-dflash2:9b", "ornith1.5:9b", "parakeet-tdt-v2:0.6b",
                               "parakeet-tdt-v3:0.6b") if m not in catalog]
        if missing:
            self.skipTest(f"the checkout's catalog lacks {missing}")

    def reported(self, files: tuple, listed: str, event: str, text: str = "", git=None,
                 engines: changes.DevkitEngines | None = None) -> tuple[dict, str]:
        """(changes.py's report items, kernel_models) for a change to files;
        text, git and engines: the head's catalog, files and engines.json,
        else the checkout's."""
        text = text or self.text
        d = changes.decide([f"src/xclbins/{f}" for f in files], git, text, engines, repo=REPO, pull_request=True)
        d.pull_request, d.merge_group = event == "pull_request", event == "merge_group"
        report = changes.models_line_report(with_line(d, f"Test models: {listed}", text),
                                            changes.load_catalog(text), None)
        return {(i["kind"], i["subject"]): (i["cover"], i["via"]) for i in report["items"]}, d.kernel_models_value()

    def staged(self, files: tuple, listed: str, suites: str, catalog: dict | None = None,
               assignment: dict | None = None, engines: changes.DevkitEngines | None = None) -> dict:
        """devkit_stage.py's items for files staged, the jobs running suites;
        catalog, assignment and engines: the staging's NPU catalog,
        kernel_assignment.json and engines.json, else the checkout's."""
        plan = devkit_stage.Plan(files={("linux", "xrt"): [
            devkit_stage.Staged("kernel", f"src/xclbins/{f}", Path(f), "devkit-xclbins", f) for f in files]})
        plan.outputs = {"staged": "true", "suites": suites}
        got = devkit_stage.models_line_items(plan, catalog or devkit_stage.devkit_overlay.npu_catalog(REPO / "src"),
                                             assignment or self.assignment, [], [listed],
                                             engines=engines or changes.load_devkit_engines())
        return {(i["kind"], i["subject"]): (i["cover"], i["via"]) for i in got}

    def test_a_verify_kernel_is_its_draft_packages(self):
        verify = {("kernel", self.VERIFY_9B): (["ornith1.5-dflash:9b"], ["ornith1.5-dflash:9b", "qwen3.5-dflash2:9b"])}
        for event in ("pull_request", "merge_group"):
            with self.subTest(event=event):
                # ornith1.5:9b, the pick for the 9B's layer, and qwen3.5:9b load it but not
                # the verify kernel; the draft packages load both, the smaller is the pick.
                self.assertEqual(self.reported(self.NINE_B, "ornith1.5:9b", event),
                                 (verify, "ornith1.5-dflash:9b,ornith1.5:9b"))
                self.assertEqual(self.reported(self.NINE_B, "qwen3.5:9b", event)[0], verify)
                self.assertEqual(self.reported(self.NINE_B, "qwen3.5-dflash2:9b", event)[0], {})
        staged = {("staged-kernel", self.VERIFY_9B): verify[("kernel", self.VERIFY_9B)]}
        self.assertEqual(self.staged(self.NINE_B, "ornith1.5:9b", "chat,prefix_cache,api"), staged)
        self.assertEqual(self.staged(self.NINE_B, "qwen3.5-dflash2:9b", "chat,prefix_cache,api"), {})

    def test_each_design_is_an_output(self):
        v3 = (["parakeet-tdt-v3:0.6b"], ["parakeet-tdt-v3:0.6b"])
        for event in ("pull_request", "merge_group"):
            with self.subTest(event=event):
                self.assertEqual(self.reported(self.PARAKEET, "parakeet-tdt-v2:0.6b", event),
                                 ({("kernel", self.DEC_LOOP_V3): v3}, "parakeet-tdt-v2:0.6b,parakeet-tdt-v3:0.6b"))
        self.assertEqual(self.staged(self.PARAKEET, "parakeet-tdt-v2:0.6b", "asr"),
                         {("staged-kernel", self.DEC_LOOP_V3): v3})

    def test_a_model_of_another_family_its_drafting_engine_runs(self):
        """A model of a family of its own with a folder and an entry of its
        own copied from qwen3.5:9b's, whose family engines.json puts on the
        Qwen3.5 engine (as ornith1.5's), loads its folder's verify kernels
        no more than the 9B does (changes.kernel_loads goes by the engine's
        families): with the 9B's verify artifact rebuilt into both folders,
        a line naming qwen3.5:9b gets a verify row per design covered by the
        smallest draft package over the 9B's folder (ornith1.5-dflash:9b), in
        both reports, not by the model, which downloads less."""
        cat = json.loads(self.text)
        entry = dict(cat["models"]["qwen3.5"]["9b"], name="Tuned-9B-NPU2", size=5e9, details={"family": "tuned"})
        entry.pop("xclbin_folder", None)
        cat["models"]["tuned"] = {"9b": entry}
        text = json.dumps(cat)
        assignment = dict(self.assignment, **{"tuned:9b": dict(self.assignment["qwen3.5:9b"], folder="Tuned-9B-NPU2")})
        data = json.loads((REPO / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        unit = next(e for e in data["engines"].values() if "qwen3.5" in e["families"])
        unit["families"].append("tuned")
        unit["models"].append("tuned:9b")
        engines = changes.DevkitEngines.parse(json.dumps(data))
        head = {changes.MODEL_LIST: text, changes.KERNEL_ASSIGNMENT: json.dumps({"models": assignment})}

        class Git:
            def show(self, side, path):
                return head.get(path) if side == "head" else None

            def changed_lines(self, paths):
                return ""

            def head_blobs(self, paths):
                return None

        files = tuple(f"{folder}/{slot}" for folder in ("Qwen3.5-9B-NPU2", "Tuned-9B-NPU2")
                      for slot in ("verify.xclbin", "qwen3_5_verify.switches"))
        draft = (["ornith1.5-dflash:9b"], ["ornith1.5-dflash:9b", "qwen3.5-dflash2:9b"])
        rows = [f"{self.VERIFY_9B.split('/')[0]}/{slot}" for slot in ("verify.xclbin", "qwen3_5_verify.switches")]
        for event in ("pull_request", "merge_group"):
            with self.subTest(event=event):
                self.assertEqual(self.reported(files, "qwen3.5:9b", event, text, Git(), engines),
                                 ({("kernel", row): draft for row in rows}, "ornith1.5-dflash:9b"))
        npu = devkit_stage.devkit_overlay.npu_catalog(REPO / "src")
        npu["tuned:9b"] = dict(npu["qwen3.5:9b"], name="Tuned-9B-NPU2", size=5e9, details={"family": "tuned"})
        npu["tuned:9b"].pop("xclbin_folder", None)
        self.assertEqual(self.staged(files, "qwen3.5:9b", "chat,prefix_cache,api", npu, assignment, engines),
                         {("staged-kernel", row): draft for row in rows})


class StagedSelection(unittest.TestCase):
    """devkit_stage.py --test-models beyond the staged kernels: the panel and
    the suites' own models of the suites a staged run adds, the models it
    requires so that each staged engine loads once, and the listed models no
    product test job loads (devkit_stage.models_line_items)."""

    def items(self, outputs: dict, listed: list, panel: str = "", product: str = "none",
              unpicked: tuple = (), every: bool = False) -> dict:
        catalog = changes.load_catalog(WIDE)
        catalog["r2t2:1.7b"] = {"name": "R2T2-1.7B-NPU2", "size": 1.7e9, "details": {"family": "r2t2"}}
        plan = devkit_stage.Plan()
        plan.outputs = outputs
        plan.every, plan.unpicked = every, list(unpicked)
        got = devkit_stage.models_line_items(plan, catalog, {}, [], listed, panel, product)
        return {(i["kind"], i["subject"]): (i["cover"], i["via"]) for i in got}

    def test_every_engine_staged_runs_the_panel(self):
        staged = {"staged": "true", "suites": "chat,prefix_cache,api,decision,asr"}
        # The panel in chat; decision's and asr's own models; api's and
        # prefix_cache's, and gemma4-it:e2b in asr, are the panel's.
        self.assertEqual(self.items(staged, ["qwen3:0.6b"], "server"), {
            ("panel", "server"): (["qwen3.5:0.8b", "lfm3:1.7b", "gemma4-it:e2b"], []),
            ("suite", "decision"): (["d3:lite", "d1-omni:600m"], ["server"]),
            ("suite", "asr"): (["whisper-v3:turbo"], ["server"])})
        # A listed model of a suite the jobs do not run.
        listed = ["qwen3:0.6b", "qwen3.5:0.8b", "lfm3:1.7b", "gemma4-it:e2b", "d3:lite", "d1-omni:600m",
                  "whisper-v3:turbo", "embed-gemma:300m"]
        self.assertEqual(self.items(staged, listed, "server"), {("untested", "embed-gemma:300m"): ([], ["kind"])})
        # No panel (the whole tier): its item, the suites' own models, and
        # the engines the tier loads no model of.
        tier = {("tier", "pr"): ([], []), ("suite", "serving"): (["qwen3:0.6b", "llama3.2:1b"], []),
                ("suite", "prefix_cache"): (["qwen3:0.6b", "gemma4-it:e2b"], []),
                ("suite", "api"): (["gemma4-it:e2b", "qwen3:0.6b"], []),
                ("suite", "decision"): (["d3:lite", "d1-omni:600m"], []),
                ("suite", "asr"): (["whisper-v3:turbo", "gemma4-it:e2b", "gemma4-it:e4b", "gemma4-it:12b"], [])}
        listed = ["qwen3:0.6b", "llama3.2:1b", "gemma4-it:e2b", "d3:lite", "d1-omni:600m", "whisper-v3:turbo",
                  "gemma4-it:e4b", "gemma4-it:12b"]
        self.assertEqual(self.items({**staged, "suites": "all"}, ["d3:edge"], unpicked=("r2t2:1.7b",), every=True),
                         {**tier, ("suite", "embedding"): (["embed-gemma:300m"], []),
                          ("engine", "r2t2"): (["r2t2:1.7b"], [])})
        self.assertEqual(self.items(staged, listed + ["r2t2:1.7b"], unpicked=("r2t2:1.7b",), every=True),
                         {("tier", "pr"): ([], [])})
        # Some engines staged, no panel: those are changes.py's engine items.
        self.assertEqual(self.items(staged, ["qwen3:0.6b"]), {})

    def test_nothing_staged(self):
        # The jobs run the product's suites, which changes.py reports: only
        # the listed models that load in none of them.
        self.assertEqual(self.items({"staged": "false", "suites": "none"}, ["qwen3:0.6b", "whisper-v3:turbo"],
                                    "server", product="asr"),
                         {("untested", "qwen3:0.6b"): ([], ["kind"])})
        self.assertEqual(self.items({"staged": "false", "suites": "none"}, ["qwen3:0.6b"]),
                         {("untested", "qwen3:0.6b"): ([], ["npu"])})


class SuiteModels(unittest.TestCase):
    """changes.py's copy of what npu_test runs, which it cannot import: each
    suite's own models (fixed_suite_models), and the suites a listed model
    loads in (listed_suites), against npu_test's Plan on the catalog as a
    runner lists it."""

    def setUp(self):
        import test_plan
        self.catalog = changes.load_catalog((REPO / changes.MODEL_LIST).read_text(encoding="utf-8"))
        self.models = test_plan.runner_catalog(self.catalog)

    def test_each_suites_own_models(self):
        for panel in ("", "server", "http", "model"):
            for asr_full in (False, True):
                for suite in changes.SUITES:
                    if suite == "chat":
                        continue
                    want: list = []
                    for host in ("linux", "windows"):
                        want += Plan(self.models, "pr", [], host_os=host, panel=panel, asr_full=asr_full).planned(
                            [suite])
                    with self.subTest(panel=panel, asr_full=asr_full, suite=suite):
                        self.assertEqual(list(changes.fixed_suite_models(suite, panel, asr_full)),
                                         list(dict.fromkeys(want)))

    def test_the_suites_a_listed_model_loads_in(self):
        from npu_test.plan import GPU_BACKENDS
        suites = ("chat", "serving", "prefix_cache", "api", "embedding", "rerank", "tts", "decision", "asr")
        for model_id, model in self.models.items():
            if model.backend in GPU_BACKENDS:
                continue
            loads: set = set()
            for host in ("linux", "windows"):
                plan = Plan(self.models, "pr", [], only_models=[model_id], required=[model_id], host_os=host)
                loads |= {s for s in suites if model_id in plan.planned([s])}
            with self.subTest(model=model_id):
                self.assertEqual(changes.listed_suites(model_id, self.catalog[model_id]), loads)


def job(name: str) -> str:
    return tmq.job(tmq.read(WORKFLOW), name)


def step_with(block: str, key: str) -> str:
    """The expression of a `key: ${{ ... }}` line of a job (the first)."""
    m = re.search(rf"^ +{re.escape(key)}: (\$\{{\{{.*\}}\}})$", block, re.M)
    return m.group(1)


def ctx(outputs: dict, staged: dict | None = None, part: str = "chat", event: str = "pull_request") -> dict:
    c = tmq.context(event, outputs=outputs)
    if staged is not None:
        c["needs"]["devkit-stage"] = {"result": "success", "outputs": {"staged": "true", **staged}}
    c["matrix"] = {"part": part}
    return c


PORTABLE = ("test-lin-xrt-portable", "test-win-xrt", "test-lin-hrx-portable", "test-win-hrx")
# The test step's inputs before the Test models line, which a run without
# one must still evaluate to.
BEFORE = {
    "required-models": "${{ needs.devkit-stage.outputs.staged == 'true' && needs.devkit-stage.outputs.{req} "
                       "|| needs.changes.outputs.new-models }}",
    "families": "${{ needs.devkit-stage.outputs.staged == 'true' && needs.devkit-stage.outputs.families "
                "|| needs.changes.outputs.families }}",
    "one-model-families": "${{ needs.devkit-stage.outputs.staged == 'true' && "
                          "needs.devkit-stage.outputs.one-model-families "
                          "|| needs.changes.outputs.one-model-families }}",
    "kernel-models": "${{ needs.devkit-stage.outputs.staged == 'true' && needs.devkit-stage.outputs.kernel-models "
                     "|| needs.changes.outputs.kernel-models }}",
    "families-only": "${{ needs.changes.outputs.families-only }}",
    "panel": "${{ needs.changes.outputs.panel }}",
    "models": "${{ inputs.models }}",
}
SELECTION = {"new-models": "qwen3.5-dflash2:9b", "families": "qwen3.5-dflash2", "one-model-families": "d3",
             "kernel-models": "qwen3.5:0.8b", "families-only": "false", "panel": "model"}
STAGED = {"required": "qwen3.5-dflash2:9b", "hrx-required": "qwen3.5-dflash2:9b", "families": "qwen3.5-dflash2",
          "one-model-families": "d3,qwen3.5", "kernel-models": "qwen3.5:0.8b,qwen3.8-mtp:27b",
          "suites": "all", "hrx-suites": "chat"}
LIST = {"test-models-list": "qwen3.5-dflash2:9b,qwen3.5:2b", "test-models": "qwen3.5-dflash2:9b,qwen3.5:2b"}


class Workflow(unittest.TestCase):
    """build-and-test.yml with and without a line, as GitHub evaluates it."""

    def test_without_a_line_the_test_inputs_are_as_before(self):
        for jid in PORTABLE:
            block = job(jid)
            req = "hrx-required" if "hrx" in jid else "required"
            for staged in (None, STAGED):
                for outputs in ({}, SELECTION, {**SELECTION, "test-models-list": ""}):
                    for key, before in BEFORE.items():
                        with self.subTest(job=jid, staged=bool(staged), outputs=outputs, key=key):
                            c = ctx(outputs, staged)
                            self.assertEqual(tmq.text(tmq.evaluate(step_with(block, key), c)),
                                             tmq.text(tmq.evaluate(before.replace("{req}", req), c)))

    def test_with_a_line_the_list_and_nothing_else(self):
        for jid in PORTABLE:
            block = job(jid)
            for staged in (None, STAGED):
                with self.subTest(job=jid, staged=bool(staged)):
                    c = ctx({**SELECTION, **LIST}, staged)
                    got = {key: tmq.text(tmq.evaluate(step_with(block, key), c)) for key in BEFORE}
                    self.assertEqual(got, {"required-models": LIST["test-models"], "models": LIST["test-models"],
                                           "families": "", "one-model-families": "", "kernel-models": "",
                                           "families-only": "", "panel": ""})
                    # The listed models are required: downloaded whatever their size.
                    minutes = tmq.value(block, "timeout-minutes", 4)
                    self.assertEqual(tmq.text(tmq.evaluate(minutes, ctx(LIST))), "600")
                    self.assertEqual(tmq.text(tmq.evaluate(minutes, ctx({}))), "120")

    def part_runs(self, jid: str) -> str:
        source = job(jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
        return " ".join(l.strip() for l in source.splitlines()).strip()[3:-2]

    def test_the_xrt_jobs_hand_the_line_to_the_api_suite(self):
        """test-models-api reaches the api suite of the jobs that run it,
        the XRT ones, as their api-line; the HRX jobs run no api."""
        for jid in PORTABLE:
            block = job(jid)
            with self.subTest(job=jid):
                if "hrx" in jid:
                    self.assertNotIn("api-line:", block)
                    continue
                expr = step_with(block, "api-line")
                self.assertEqual(expr, "${{ needs.changes.outputs.test-models-api }}")
                listed = {**LIST, "test-models-api": "qwen3.5-dflash2:9b+api,qwen3.5:2b"}
                self.assertEqual(tmq.text(tmq.evaluate(expr, ctx(listed))), "qwen3.5-dflash2:9b+api,qwen3.5:2b")
                self.assertEqual(tmq.text(tmq.evaluate(expr, ctx({}))), "")
        self.assertEqual(tmq.read(WORKFLOW).count("api-line: ${{ needs.changes.outputs.test-models-api }}"), 2)
        self.assertIn("      test-models-api: ${{ steps.detect.outputs.test-models-api }}\n", job("changes"))
        self.assertIn("  test-models-api:\n", tmq.read(DETECT))

    @unittest.skipUnless(tmq.BASH, "needs bash")
    def test_the_api_line_cap_switch(self):
        """CI_API_LINE_CAP reaches changes.py through detect-changes as
        --api-line-cap off when the variable is "off", and not otherwise:
        changes.py then leaves test-models-api empty."""
        expr = step_with(tmq.step(job("changes"), "Detect changes"), "api-line-cap")
        self.assertEqual(expr, "${{ vars.CI_API_LINE_CAP }}")
        action = tmq.read(DETECT)
        self.assertIn("  api-line-cap:\n", action)
        self.assertIn("API_LINE_CAP: ${{ inputs.api-line-cap }}", action)
        line = 'if [ "${API_LINE_CAP}" = "off" ]; then extra+=(--api-line-cap off); fi'
        self.assertIn(f"        {line}\n", action)
        for value, want in ((None, ""), ("", ""), ("on", ""), ("off", "--api-line-cap off"), ("OFF", "")):
            with self.subTest(value=value):
                c = tmq.context("pull_request", variables={} if value is None else {"CI_API_LINE_CAP": value})
                cap = tmq.text(tmq.evaluate(expr, c))
                res = subprocess.run([tmq.BASH, "-e", "-c", f'extra=(); {line}; echo "${{extra[*]}}"'],
                                     env={**os.environ, "API_LINE_CAP": cap}, capture_output=True, text=True,
                                     check=True)
                self.assertEqual(res.stdout.strip(), want)
        self.assertIn("    value: ${{ steps.changes.outputs.test_models_api }}\n", tmq.read(DETECT))

    def test_a_part_runs_with_a_listed_model_and_without_the_panels_split(self):
        from npu_test.run import part_suites
        for jid in PORTABLE:
            output = "hrx-suites" if "hrx" in jid else "suites"
            expr = self.part_runs(jid)
            for part in ("chat", "rest"):
                # A line with no NPU model, and the change adds none: nothing.
                with self.subTest(job=jid, part=part):
                    c = ctx({output: "all", "test-models-list": "qwen3.5-oga-hipep:9b", "test-models": ""}, part=part)
                    self.assertEqual(tmq.text(tmq.evaluate(expr, c)), "false")
                # With one, the split run.py makes without a panel (the
                # test step passes none).
                for suites in ("api,asr", "chat", "decision", "all"):
                    with self.subTest(job=jid, part=part, suites=suites):
                        c = ctx({output: suites, "panel": "server", **LIST}, part=part)
                        names = list(changes.SUITES) if suites == "all" else suites.split(",")
                        self.assertEqual(tmq.text(tmq.evaluate(expr, c)), str(bool(part_suites(names, part))).lower())

    def test_the_models_from_source_and_extension_jobs(self):
        wf = tmq.read(WORKFLOW)
        for jid in ("test-lin-source-portable", "test-win-source"):
            block = job(jid)
            with self.subTest(job=jid):
                self.assertTrue(tmq.runs(wf, jid, tmq.context("pull_request")))
                self.assertFalse(tmq.runs(wf, jid, tmq.context("pull_request", outputs=LIST)))
                listed = {**LIST, "test-models-source": "gemma4-it:e4b"}
                self.assertTrue(tmq.runs(wf, jid, tmq.context("pull_request", outputs=listed)))
                self.assertEqual(tmq.evaluate(step_with(block, "models"), ctx(listed)), "gemma4-it:e4b")
                self.assertEqual(tmq.evaluate(step_with(block, "models"), ctx({})), "gemma4-it:e2b,gemma4-it:e4b")
                # The literal is changes.py's SOURCE_TEST_MODELS.
                self.assertIn(f"|| '{','.join(changes.SOURCE_TEST_MODELS)}' }}}}", step_with(block, "models"))
        for jid in ("test-lin-extension-xrt", "test-lin-extension-hrx", "test-win-extension-xrt",
                    "test-win-extension-hrx"):
            with self.subTest(job=jid):
                self.assertIn(f"          models: {changes.EXTENSION_TEST_MODEL}\n", job(jid))
                self.assertTrue(tmq.runs(wf, jid, tmq.context("pull_request")))
                self.assertFalse(tmq.runs(wf, jid, tmq.context("pull_request", outputs=LIST)))

    def test_test_windows_hipep(self):
        block = job("test-win-hipep")
        plain = {"hipep-families": "qwen3.5", "hipep-smoke": changes.HIPEP_SMOKE_MODEL,
                 "hipep-core-only": changes.HIPEP_SMOKE_MODEL}
        listed = {**plain, **LIST, "test-models-hipep": "qwen3.5-oga-hipep:9b"}
        for key, without, with_list in (("families", "qwen3.5", ""),
                                        ("models", changes.HIPEP_SMOKE_MODEL, "qwen3.5-oga-hipep:9b"),
                                        ("core-only-models", changes.HIPEP_SMOKE_MODEL, "")):
            with self.subTest(key=key):
                self.assertEqual(tmq.text(tmq.evaluate(step_with(block, key), ctx(plain))), without)
                self.assertEqual(tmq.text(tmq.evaluate(step_with(block, key), ctx(listed))), with_list)

    def test_pick_hipep_machines(self):
        step = tmq.step(job("changes"), "Pick HIPEP machines")
        run = step.split("        run: |\n", 1)[1]
        script = "\n".join(l[10:] for l in run.splitlines())
        script = script.replace("python3 .github/script/ci/hipep_machines.py", "echo hipep_machines")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            for listed, models, want_out, want_args in (
                    ("false", "", "", "--models " + changes.HIPEP_SMOKE_MODEL),
                    ("true", "", "machines=[]", None),
                    ("true", "qwen3.5-oga-hipep:9b", "", "--models qwen3.5-oga-hipep:9b")):
                with self.subTest(listed=listed, models=models):
                    out.write_text("")
                    env = {**os.environ, "GITHUB_OUTPUT": str(out), "LISTED": listed, "LISTED_MODELS": models,
                           "MODELS": changes.HIPEP_SMOKE_MODEL, "FAMILIES": "qwen3.5", "TIER": "pr",
                           "CHANGED": "", "ONLY": "", "MERGE_QUEUE": "false", "QUEUE_TESTED": "false"}
                    res = subprocess.run([tmq.BASH, "-c", script], env=env, capture_output=True, text=True,
                                         check=True)
                    self.assertEqual(out.read_text().strip(), want_out)
                    if want_args:
                        # The list leaves the touched families out.
                        families = "--families qwen3.5 " if listed == "false" else "--families  "
                        self.assertIn(families + want_args, res.stdout)
                    self.assertNotIn("--cadence-due", res.stdout)
            # The nightly's HIPEP full-tier cadence (CADENCE_DUE, empty on
            # every other event): only "false" passes the flag, with the
            # cadence step's note as one argument.
            for due in ("", "true", "false"):
                with self.subTest(due=due):
                    out.write_text("")
                    env = {**os.environ, "GITHUB_OUTPUT": str(out), "LISTED": "false", "LISTED_MODELS": "",
                           "MODELS": "", "FAMILIES": "", "TIER": "full", "CHANGED": "", "ONLY": "",
                           "MERGE_QUEUE": "false", "QUEUE_TESTED": "false", "CADENCE_DUE": due,
                           "CADENCE_NOTE": "stx-halo: last full run x; not due"}
                    res = subprocess.run([tmq.BASH, "-c", script.replace("echo hipep_machines", "printf '[%s]'")],
                                         env=env, capture_output=True, text=True, check=True)
                    flag = "[--cadence-due][false][--cadence-note][stx-halo: last full run x; not due][--github-output]"
                    self.assertEqual(flag in res.stdout, due == "false", res.stdout)
                    self.assertEqual("--cadence" in res.stdout, due == "false")

    def test_the_changes_job(self):
        block = job("changes")
        body = tmq.step(block, "Read the pull request's description")
        # The description goes from the API to a file, never into a command
        # or an expression: the pull request is read once, as JSON, into a
        # file, its body from that into another (the labels too, for the NPU
        # scope's opt-in: test_npu_scope.py Workflow).
        self.assertIn('if ! gh api "repos/${GITHUB_REPOSITORY}/pulls/${pr}" > "${pull}"', body)
        self.assertIn("|| ! jq -r '.body // \"\"' \"${pull}\" > \"${file}\"; then", body)
        self.assertNotIn("pull_request.body", tmq.read(WORKFLOW))
        self.assertNotIn("steps.pr-body.outputs.body", tmq.read(WORKFLOW))
        detect = tmq.step(block, "Detect changes")
        self.assertIn("          pr-body-file: ${{ steps.pr-body.outputs.file }}\n", detect)
        self.assertIn("--pr-body-file \"${PR_BODY_FILE}\"", tmq.step(block, "Manifest selector (shadow)"))
        action = tmq.read(DETECT)
        self.assertIn('extra+=(--pr-body-file "${PR_BODY_FILE}")', action)
        self.assertIn("PR_BODY_FILE: ${{ inputs.pr-body-file }}", action)
        # The guard runs on a merge queue entry with a line that tests
        # something: not one main's copy judges to need no NPU test, nor one
        # that runs nothing (and after that judge).
        guard = tmq.step(block, "Check the Test models line against the pull request's run")
        steps = [l.strip()[len("- name: "):] for l in block.splitlines() if l.startswith("      - name: ")]
        self.assertGreater(steps.index("Check the Test models line against the pull request's run"),
                           steps.index("Judge the NPU tests from main's copy"))
        cond = tmq.value(guard, "if", 8)
        line = {"test-models-list": "a:1", "run": "true"}
        for event, found, npu, want in (("merge_group", line, None, True), ("merge_group", line, "true", True),
                                        ("merge_group", line, "false", False),
                                        ("merge_group", {**line, "run": "false"}, None, False),
                                        ("merge_group", {"run": "true"}, None, False),
                                        ("pull_request", line, None, False)):
            c = tmq.context(event)
            c["steps"] = {"detect": {"outputs": found}, "npu-judge": {"outputs": {"npu": npu} if npu else {}}}
            self.assertEqual(tmq.truthy(tmq.evaluate(cond, c)), want, (event, found, npu))
        self.assertIn('--test-models-guard "${MODELS}" --queue-ref "${QUEUE_REF}"', guard)
        # The report is uploaded where the comment workflow looks for it.
        upload = tmq.step(block, "Upload the Test models report")
        self.assertIn("name: test-models\n", upload)
        self.assertIn("test-models/changes/report.json", upload)
        self.assertIn("test-models-report: ${{ runner.temp }}/test-models/changes/report.json", detect)
        stage = job("devkit-stage")
        self.assertIn("name: test-models-devkit\n", stage)
        self.assertIn('--test-models-report "${RUNNER_TEMP}/test-models/devkit/report.json"', stage)

    def test_the_comment_workflow(self):
        text = tmq.read(COMMENT)
        cond = tmq.value(tmq.job(text, "comment"), "if", 4)
        for path, repo, event, conclusion, want in (
                (".github/workflows/build-and-test.yml", "ROCm/FastFlowLM", "pull_request", "success", True),
                (".github/workflows/build-and-test.yml", "ROCm/FastFlowLM", "pull_request", "failure", True),
                (".github/workflows/build-and-test.yml", "ROCm/FastFlowLM", "pull_request", "cancelled", False),
                (".github/workflows/build-and-test.yml", "ROCm/FastFlowLM", "merge_group", "success", False),
                (".github/workflows/build-and-test.yml", "fork/FastFlowLM", "pull_request", "success", False),
                (".github/workflows/other.yml", "ROCm/FastFlowLM", "pull_request", "success", False)):
            c = {"github": {"repository": "ROCm/FastFlowLM", "event": {"workflow_run": {
                "path": path, "repository": {"full_name": repo}, "event": event, "conclusion": conclusion}}}}
            self.assertEqual(tmq.truthy(tmq.evaluate(cond, c)), want, (path, repo, event, conclusion))
        name = re.search(r"^name: (.+)$", tmq.read(WORKFLOW), re.M).group(1)
        self.assertIn(f'    workflows: ["{name}"]\n', text)
        self.assertIn(f"      MARKER: '{changes.TEST_MODELS_MARKER}'\n", text)
        self.assertIn('select(.user.login == "github-actions[bot]"', text)
        self.assertEqual(changes.TEST_MODELS_BOT, "github-actions[bot]")
        # The default branch's script renders it, isolated; the artifacts
        # are read as data, never run.
        self.assertIn("python3 -I .github/script/ci/changes.py --test-models-comment", text)
        self.assertIn("persist-credentials: false", text)
        self.assertNotIn("ref:", text)
        self.assertIn('[ "${entries}" != "report.json" ]', text)
        # Write access on the job alone, each grant said what for.
        self.assertIn("\npermissions: {}\n", text)
        block = tmq.job(text, "comment")
        for grant in ("actions: read  # ", "contents: read  # ", "pull-requests: write  # "):
            self.assertIn(f"      {grant}", block)
        # Each artifact, by the job that uploads it, which has no display
        # name: the jobs API lists it by its id.
        wf = tmq.read(WORKFLOW)
        for sub, artifact, jid in (("changes", "test-models", "changes"),
                                   ("devkit", "test-models-devkit", "devkit-stage")):
            self.assertIn(f"{sub}={artifact}={jid}", text)
            self.assertIn(f"          name: {artifact}\n", job(jid))
            self.assertNotRegex(tmq.job(wf, jid), r"^    name:", jid)
        self.assertIn("--run-attempt \"${RUN_ATTEMPT}\"", text)
        self.assertIn("      RUN_ATTEMPT: ${{ github.event.workflow_run.run_attempt }}\n", text)
        self.assertNotIn("run_started_at", text)

    def comment_step(self, name: str, gh: dict, env: dict) -> tuple[subprocess.CompletedProcess, Path]:
        """A step of the comment workflow, run as the runner runs it, in
        this checkout, with a fake gh: gh maps a path pattern (bash case) to
        the JSON the API answers, which --jq filters with jq, or None for a
        call that fails. Returns the result and RUNNER_TEMP."""
        tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, tmp, True)
        bindir, data = tmp / "bin", tmp / "data"
        bindir.mkdir()
        data.mkdir()
        lines = ["#!/usr/bin/env bash", 'jqf=""; path=""', "while [ $# -gt 0 ]; do", '  case "$1" in',
                 "    api|--paginate) shift ;;", '    --jq) jqf="$2"; shift 2 ;;',
                 "    -X|-f|--input) shift 2 ;;", '    *) path="$1"; shift ;;', "  esac", "done", 'case "$path" in']
        for i, (pattern, answer) in enumerate(gh.items()):
            if answer is None:
                lines.append(f"  {pattern}) exit 1 ;;")
                continue
            target = data / str(i)
            target.write_bytes(answer if isinstance(answer, bytes) else json.dumps(answer).encode())
            lines.append(f'  {pattern}) file="{target}" ;;')
        lines += ["  *) echo \"unexpected gh api $path\" >&2; exit 2 ;;", "esac",
                  'if [ -n "$jqf" ]; then jq -rc "$jqf" < "$file"; else cat "$file"; fi', ""]
        (bindir / "gh").write_text("\n".join(lines), encoding="utf-8")
        (bindir / "gh").chmod(0o755)
        # No pause between tries.
        (bindir / "sleep").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
        (bindir / "sleep").chmod(0o755)
        block = tmq.step(tmq.job(tmq.read(COMMENT), "comment"), name)
        script = "\n".join(line[10:] for line in block.split("        run: |\n", 1)[1].splitlines())
        (tmp / "output").write_text("")
        full = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp),
                "GITHUB_OUTPUT": str(tmp / "output"), "GITHUB_STEP_SUMMARY": str(tmp / "summary"),
                "GITHUB_REPOSITORY": "ROCm/FastFlowLM", "RUN_ID": "77", "RUN_ATTEMPT": "2", "HEAD_SHA": HEAD,
                "MARKER": changes.TEST_MODELS_MARKER, **env}
        return subprocess.run([tmq.BASH, "-c", script], env=full, capture_output=True, text=True, cwd=REPO), tmp

    @unittest.skipUnless(tmq.BASH and shutil.which("jq") and shutil.which("unzip"),
                         "needs bash, jq and unzip")
    def test_the_reports_of_the_latest_runs_of_their_jobs(self):
        report = json.dumps(changes.models_line_report(with_line(decision(), "Test models: qwen3:0.6b"),
                                                       changes.load_catalog(CATALOG), None)).encode()
        zipped = io.BytesIO()
        with zipfile.ZipFile(zipped, "w") as z:
            z.writestr("report.json", report)

        def art(name, created):
            return {"artifacts": [{"id": 5, "name": name, "expired": False, "created_at": created,
                                   "size_in_bytes": len(zipped.getvalue())}]}

        def jobs(started):
            return {"jobs": [{"name": "devkit-stage", "started_at": "2026-12-18T09:05:00Z"},
                             {"name": "changes", "started_at": started}]}

        for case, created, started, kept in (
                # The run's own changes job made it.
                ("first attempt", "2026-12-18T09:01:00Z", "2026-12-18T09:00:00Z", True),
                # Re-run failed jobs: attempt 2 reuses the changes job of
                # attempt 1 that passed, and its artifact counts.
                ("re-run failed jobs", "2026-12-18T09:01:00Z", "2026-12-18T09:00:00Z", True),
                # Re-run all jobs: the changes job ran again and uploaded
                # nothing (no line now): attempt 1's report is not this run's.
                ("re-run all jobs", "2026-12-18T09:01:00Z", "2026-12-18T11:00:00Z", False)):
            with self.subTest(case=case):
                res, tmp = self.comment_step("Fetch the reports", {
                    '*"/artifacts?name=test-models&"*': art("test-models", created),
                    '*"/artifacts?name=test-models-devkit&"*': {"artifacts": []},
                    '*"/jobs?filter=latest&per_page=30"': jobs(started),
                    '*"/actions/artifacts/5/zip"': zipped.getvalue()}, {})
                self.assertEqual(res.returncode, 0, res.stderr)
                got = tmp / "reports" / "changes" / "report.json"
                self.assertEqual(got.is_file(), kept, res.stdout)
                if kept:
                    self.assertEqual(got.read_bytes(), report)
                else:
                    self.assertIn("predates the latest run of changes (2026-12-18T11:00:00Z): an earlier attempt's",
                                  res.stdout)
                self.assertIn("The run uploaded no test-models-devkit.", res.stdout)
        # The API failing three times fails the step: whether the run read a
        # line cannot be told.
        res, _ = self.comment_step("Fetch the reports", {'*"/artifacts?name=test-models&"*': None}, {})
        self.assertNotEqual(res.returncode, 0)

    @unittest.skipUnless(tmq.BASH and shutil.which("jq"), "needs bash and jq")
    def test_the_comment_of_a_run(self):
        mine = {"id": 31, "user": {"login": changes.TEST_MODELS_BOT},
                "body": changes.models_line_comment(None, None, "70", HEAD, "ROCm/FastFlowLM")}
        listing = '*"/issues/12/comments?per_page=100"'
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as reports:
            env = {"PR": "12", "REPORTS": reports}
            # No report: comments listed once nothing failed; none, none made.
            res, tmp = self.comment_step("Post or update the comment", {listing: []}, env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("has no Test models comment: not commenting", (tmp / "summary").read_text())
            # An earlier one: updated to record that this run tested no list.
            res, tmp = self.comment_step("Post or update the comment", {
                listing: [{"id": 30, "user": {"login": "someone"}, "body": changes.TEST_MODELS_MARKER}, mine],
                '*"/issues/comments/31"': {}}, env)
            self.assertEqual(res.returncode, 0, res.stderr)
            body = json.loads((tmp / "body.json").read_text())["body"]
            self.assertEqual(changes.comment_record(body), {"head": HEAD, "run": "77", "attempt": "2", "models": []})
            self.assertIn("Updated comment 31 on #12.", (tmp / "summary").read_text())
            # The comments cannot be listed: a run with no report warns and
            # passes (the record stays an earlier run's, which the merge
            # queue's check does not take for this one); one with fails.
            res, _ = self.comment_step("Post or update the comment", {listing: None}, env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("::warning::cannot list the comments of #12", res.stdout)
            (Path(reports) / "changes").mkdir()
            changes.write_models_report(Path(reports) / "changes" / "report.json", changes.models_line_report(
                with_line(decision(), "Test models: qwen3:0.6b"), changes.load_catalog(CATALOG), None))
            res, _ = self.comment_step("Post or update the comment", {listing: None}, env)
            self.assertEqual(res.returncode, 1)
            # A verified swap's run carries the record of the comment it replaces.
            d = with_line(decision(), "Test models: qwen3:0.6b")
            d.skip_for_swap()
            changes.write_models_report(Path(reports) / "changes" / "report.json",
                                        changes.models_line_report(d, changes.load_catalog(CATALOG), None))
            before = {**mine, "body": mine["body"].replace("models= -->", "models=d3:edge -->")}
            res, tmp = self.comment_step("Post or update the comment", {listing: [before],
                                                                       '*"/issues/comments/31"': {}}, env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(changes.comment_record(json.loads((tmp / "body.json").read_text())["body"])["models"],
                             ["d3:edge"])

    def test_the_panels_are_npu_tests(self):
        self.assertEqual({k: list(v) for k, v in changes.PANEL_MODELS.items()}, PANELS)


if __name__ == "__main__":
    unittest.main()
