# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for the dev-kit bench scripts (.github/script/devkit-bench): scoring,
the gate, report rendering, comparisons and soft gates, machine kinds, model
selection, the plan (Build and Test's inputs, or a dispatched run's
artifacts), run and baseline lookup, and the bench and comment workflows'
invariants.

Here rather than beside the scripts so the changes job's
`unittest discover -s ci` runs them.
"""
from __future__ import annotations

import fnmatch
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "devkit-bench"
sys.path.insert(0, str(BENCH))

import acc_common as ac  # noqa: E402
import compare  # noqa: E402
import docvqa_fetch  # noqa: E402
import gsm8k_run  # noqa: E402
import machine  # noqa: E402
import report  # noqa: E402
import resolve  # noqa: E402
import score_anls  # noqa: E402
import select_models  # noqa: E402
import devkit_bench_select  # noqa: E402  (.github/script/ci, on the path through select_models)

REPO = Path(__file__).resolve().parents[3]
SHA_A = "a" * 40
SHA_B = "b" * 40


def quiet(fn, *args, **kwargs):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return fn(*args, **kwargs)


class Gsm8k(unittest.TestCase):
    def test_extract_answer(self):
        self.assertEqual(gsm8k_run.extract_answer("work...\n#### 1,234"), 1234)
        self.assertEqual(gsm8k_run.extract_answer("#### $18.50"), 18.5)
        self.assertEqual(gsm8k_run.extract_answer("so 3 then 7"), 7)
        self.assertIsNone(gsm8k_run.extract_answer("no number"))
        self.assertEqual(gsm8k_run.extract_answer("<think>#### 5</think>#### 6"), 6)
        self.assertIsNone(gsm8k_run.extract_answer("<think>12 and 13"))

    def test_numbers_equal(self):
        self.assertTrue(gsm8k_run.numbers_equal(18, 18.00001))
        self.assertFalse(gsm8k_run.numbers_equal(None, 1))
        self.assertFalse(gsm8k_run.numbers_equal(1, 2))

    def test_dataset(self):
        rows = [json.loads(l) for l in (BENCH / "data" / "gsm8k_100.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 100)
        self.assertEqual([r["id"] for r in rows], list(range(100)))
        self.assertTrue(all(isinstance(r["answer"], (int, float)) and r["question"] for r in rows))


class Anls(unittest.TestCase):
    def test_scores(self):
        self.assertEqual(score_anls.anls_one("Hello  World", ["hello world"]), 1.0)
        self.assertEqual(score_anls.anls_one("abc", ["xyz"]), 0.0)
        self.assertAlmostEqual(score_anls.anls_one("abcd", ["abce"]), 0.75)
        # Below the 0.5 threshold scores 0; the best answer counts.
        self.assertEqual(score_anls.anls_one("ab", ["abcde"]), 0.0)
        self.assertEqual(score_anls.anls_one("abcde", ["x", "abcde"]), 1.0)
        self.assertEqual(score_anls.anls_one("", [""]), 1.0)

    def test_levenshtein(self):
        self.assertEqual(score_anls.levenshtein("kitten", "sitting"), 3)
        self.assertEqual(score_anls.levenshtein("", "abc"), 3)


class AccCommon(unittest.TestCase):
    def rows(self):
        return [
            {"id": 1, "pred": 3, "pred_raw": "#### 3", "finish_reason": "stop", "latency_s": 2.0,
             "completion_tokens": 10},
            {"id": 2, "pred": None, "pred_raw": "no", "finish_reason": "stop"},
            {"id": 3, "pred": None, "error": "timeout", "error_detail": "t"},
            {"id": 4, "pred": None, "pred_raw": "<think>x", "reasoning_only": True, "finish_reason": "length"},
        ]

    def test_outcomes_and_tally(self):
        rows = self.rows()
        self.assertEqual([ac.outcome(r) for r in rows], ["answered", "unparsed", "failed", "reasoning_only"])
        t = ac.tally(rows)
        self.assertEqual((t["total"], t["unanswered"], t["failed"], t["unparsed"], t["reasoning_only"],
                          t["truncated"]), (4, 2, 1, 1, 1, 1))
        self.assertEqual(t["failures"], {"timeout": 1})

    def test_strip_think_and_reasoning_only(self):
        self.assertEqual(ac.strip_think("<think>a</think> b"), "b")
        self.assertEqual(ac.strip_think("a</think>b"), "b")
        self.assertEqual(ac.strip_think("x<think>cut"), "x")
        self.assertTrue(ac.reasoning_only({"content": "", "finish_reason": "length"}, None))
        self.assertFalse(ac.reasoning_only({"content": "", "finish_reason": "stop"}, None))
        self.assertTrue(ac.reasoning_only({"content": "<think>only"}, None))

    def test_gate(self):
        s = dict(ac.tally(self.rows()))
        self.assertEqual(quiet(ac.gate, "x", "accuracy", 25.0, s, 5), 0)
        self.assertTrue(s["usable"])
        s = dict(ac.tally(self.rows()))
        self.assertEqual(quiet(ac.gate, "x", "accuracy", 25.0, s, 1), 1)
        self.assertFalse(s["usable"])
        self.assertIn("over --max-unanswered=1", s["problems"][0])
        # A score of 0 only warns; no predictions fails.
        s = dict(ac.tally(self.rows()[:1]))
        self.assertEqual(quiet(ac.gate, "x", "accuracy", 0.0, s, 5), 0)
        self.assertIn("warnings", s)
        s = dict(ac.tally([]))
        self.assertEqual(quiet(ac.gate, "x", "accuracy", 0.0, s, 5), 1)

    def test_report_escapes(self):
        rows = self.rows()
        rows[1]["pred_raw"] = "<script>| `x`"
        s = {**ac.tally(rows), "server": "v", "config": {"n": 4}}
        with tempfile.TemporaryDirectory() as d:
            text = Path(ac.write_report(d, "T", "Accuracy 25%", s, rows, "id", "gt")).read_text(encoding="utf-8")
        self.assertIn("&lt;script&gt;", text)
        self.assertNotIn("<script>", text)
        self.assertIn("3 question(s) worth a look", text)

    def test_resume_drops_failures(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in self.rows():
                    f.write(json.dumps(r) + "\n")
            kept = ac.load_resumable(path, "id")
        self.assertEqual(kept, {"1", "2", "4"})

    def test_time_budget(self):
        asker = ac.Asker("http://x", 64, 10, time_budget_s=0.0)
        self.assertTrue(asker.time_left())
        asker = ac.Asker("http://x", 64, 10, time_budget_s=1e-9)
        asker.deadline -= 1
        self.assertFalse(asker.time_left())
        self.assertTrue(asker.stats()["out_of_time"])


class Machine(unittest.TestCase):
    def test_kind(self):
        self.assertEqual(machine.kind_from("NPU Strix"), "strix")
        self.assertEqual(machine.kind_from("NPU Strix Halo"), "strix-halo")
        self.assertEqual(machine.kind_from("NPU Krackan"), "krackan")
        self.assertEqual(machine.kind_from("NPU Krackan 1"), "krackan")
        # Older or in-kernel amdxdna names the generation: the same kinds.
        self.assertEqual(machine.kind_from("RyzenAI-npu4"), "strix")
        self.assertEqual(machine.kind_from("RyzenAI-npu5"), "strix-halo")
        self.assertEqual(machine.kind_from("RyzenAI-npu6"), "krackan")
        self.assertEqual(machine.kind_from("RyzenAI-npu1"), "ryzenai-npu1")
        self.assertEqual(machine.kind_from("", "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"), "strix-halo")
        self.assertEqual(machine.kind_from("", "AMD Ryzen AI 9 HX 370 w/ Radeon 890M"), "strix")
        self.assertEqual(machine.kind_from("", "AMD Ryzen AI 7 350 w/ Radeon 860M"), "krackan")
        self.assertEqual(machine.kind_from("", "AMD Ryzen AI 5 340"), "krackan")
        self.assertEqual(machine.kind_from("", "Intel Core i9"), "unknown")
        self.assertFalse(machine.valid_kind("unknown"))
        self.assertFalse(machine.valid_kind("a b"))
        self.assertTrue(machine.valid_kind("strix-halo"))


CSV = ("context_length_k,ttft_avg_s,ttft_std_s,ttft_min_s,ttft_max_s,prefill_avg_toks_per_s,prefill_std_toks_per_s,"
       "prefill_min_toks_per_s,prefill_max_toks_per_s,decoding_avg_toks_per_s,decoding_std_toks_per_s,"
       "decoding_min_toks_per_s,decoding_max_toks_per_s\n"
       "1,0.5,0,0,0,{p1},0,0,0,{d1},0,0,0\n2,0.9,0,0,0,{p2},0,0,0,{d2},0,0,0\n")


class Compare(unittest.TestCase):
    def test_parse_perf_csv_validates(self):
        pts = compare.parse_perf_csv(CSV.format(p1=1000, d1=20, p2=900, d2=19) + "x,1,1\n4,nan,0,0,0,inf\n")
        self.assertEqual(sorted(pts), [1.0, 2.0, 4.0])
        self.assertEqual(pts[1.0]["decoding_avg_toks_per_s"], 20.0)
        self.assertEqual(pts[4.0], {})

    def test_perf_ab_warns_past_threshold(self):
        new = compare.parse_perf_csv(CSV.format(p1=1000, d1=18.0, p2=900, d2=18.9))
        old = compare.parse_perf_csv(CSV.format(p1=1000, d1=20.0, p2=900, d2=19.0))
        res = compare.compare_perf(new, old, warn=True)
        self.assertEqual(len(res["warnings"]), 1)
        self.assertIn("decode at 1k is -10.0%", res["warnings"][0])
        self.assertEqual(compare.compare_perf(new, old, warn=False)["warnings"], [])
        self.assertEqual(compare.compare_perf(new, {}, warn=True)["rows"][0]["decode"], (None, 18.0, None))

    def test_perf_rows_roundtrip(self):
        pts = compare.parse_perf_csv(CSV.format(p1=1000, d1=20, p2=900, d2=19))
        self.assertEqual(compare.perf_rows_from_json(compare.perf_rows_to_json(pts)), pts)
        self.assertEqual(compare.perf_rows_from_json("x"), {})

    def summary(self, **kw):
        base = {"accuracy": 80.0, "total": 50, "unanswered": 0, "failed": 0, "failures": {}, "unparsed": 0,
                "reasoning_only": 0, "truncated": 0, "usable": True, "server": '{"version":"1"}',
                "config": {"n": 50, "asked": 50}}
        base.update(kw)
        return base

    def test_clean_acc_summary(self):
        s = compare.clean_acc_summary(self.summary(failures={"timeout": 2, "evil<b>": 1}), "gsm8k")
        self.assertEqual(s["failures"], {"timeout": 2})
        self.assertIsNone(compare.clean_acc_summary(self.summary(accuracy="NaN"), "gsm8k"))
        self.assertIsNone(compare.clean_acc_summary(self.summary(accuracy=101), "gsm8k"))
        self.assertIsNone(compare.clean_acc_summary([], "gsm8k"))
        self.assertTrue(compare.clean_acc_summary(self.summary(config={"n": 50, "asked": 20}), "gsm8k")["partial"])
        self.assertIsNotNone(compare.clean_acc_summary({"anls": 70, "total": 50}, "docvqa"))

    def test_acc_delta_and_soft_gate(self):
        pr = compare.clean_acc_summary(self.summary(accuracy=60.0, unanswered=7, failed=7,
                                                    failures={"timeout": 7}, usable=False), "gsm8k")
        base = compare.clean_acc_summary(self.summary(server='{"version":"0"}'), "gsm8k")
        res = compare.compare_acc(pr, base)
        self.assertEqual(res["delta"], -20.0)
        self.assertEqual(len(res["warnings"]), 1)
        notes = "; ".join(res["notes"])
        self.assertIn("failed the bench gate", notes)
        self.assertIn("⚠️ 7 unanswered (timeout ×7)", notes)
        self.assertIn("FLM version differs", notes)
        ok = compare.compare_acc(compare.clean_acc_summary(self.summary(accuracy=75.0), "gsm8k"), base)
        self.assertEqual(ok["warnings"], [])
        self.assertIsNone(compare.compare_acc(pr, None)["delta"])


def write_result(root: Path, key: str, model: str, *, kind="NPU Strix", devkit=None, base=None,
                 gsm8k=None, status="ok", vlm=False):
    d = root / f"devkit-bench-result-{key}-{model.replace(':', '_')}"
    (d / "perf").mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"key": key, "model": model, "vlm": vlm}))
    (d / "machine.json").write_text(json.dumps({"kind": machine.kind_from(kind)}))
    variants = {"devkit": {"status": status}}
    if devkit:
        (d / "perf" / "devkit.csv").write_text(devkit)
    if base:
        (d / "perf" / "base.csv").write_text(base)
        variants["base"] = {"status": "ok"}
    (d / "perf" / "status.json").write_text(json.dumps({"variants": variants}))
    if gsm8k:
        (d / "gsm8k").mkdir()
        (d / "gsm8k" / "summary.json").write_text(json.dumps(gsm8k))
    return d


class Report(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def gsm(self, acc, **kw):
        return {"accuracy": acc, "total": 50, "unanswered": 0, "failed": 0, "failures": {}, "unparsed": 0,
                "reasoning_only": 0, "truncated": 0, "usable": True, "config": {"n": 50, "asked": 50}, **kw}

    def test_render_and_upsert(self):
        write_result(self.root, "lin-xrt", "qwen3:0.6b", devkit=CSV.format(p1=900, d1=18, p2=800, d2=17),
                     base=CSV.format(p1=1000, d1=20, p2=820, d2=17.5), gsm8k=self.gsm(40.0))
        write_result(self.root, "lin-hrx", "qwen3:0.6b", status="failed (exit 3)",
                     gsm8k=self.gsm(10.0, usable=False, unanswered=9, failed=9, failures={"timeout": 9}))
        # Junk an attacker could upload is ignored.
        bad = self.root / "devkit-bench-result-lin-xrt-x"
        bad.mkdir()
        (bad / "meta.json").write_text(json.dumps({"key": "lin-xrt", "model": "<img src=x>"}))
        results = report.load_results(self.root)
        self.assertEqual(len(results), 2)
        old = report.parse_baseline({"schema": 1, "sha": SHA_A, "run_id": 7, "updated": "2026-11-19", "entries": {
            "lin-xrt": {"qwen3:0.6b": {"gsm8k": {"score": 55.0, "total": 50, "n": 50},
                                       "perf": {"strix": {"rows": [{"context_length_k": 1,
                                                                    "decoding_avg_toks_per_s": 19}]}}},
                        "llama3.2:1b": {"gsm8k": {"score": 30.0, "total": 50}}},
            "lin-hrx": {"qwen3:0.6b": {"gsm8k": {"score": 50.0, "total": 50}}},
            "bogus": {}, }})
        matrix = [{"key": "lin-xrt", "model": "qwen3:0.6b"}, {"key": "lin-hrx", "model": "qwen3:0.6b"},
                  {"key": "lin-hrx", "model": "gemma3:1b"}]
        # A dispatch is the one comparison left (a pull request's compares
        # nothing for now: test_pr_reports_numbers_only).
        text = report.render(results, old, matrix, mode="dispatch", head_sha=SHA_B, build_run_id=12,
                             baseline_run_id=7)
        self.assertIn("## Dev-kit bench (dispatch) on `bbbbbbbbbb`", text)
        self.assertIn("nightly baseline: run 7 on `aaaaaaaaaa` (2026-11-19)", text)
        self.assertIn("Linux XRT qwen3:0.6b: decode at 1k is -10.0%", text)
        self.assertIn("gsm8k: -15.0 points", text)
        self.assertIn("Linux HRX qwen3:0.6b gsm8k: failed the bench gate", text)
        self.assertIn("no results from the bench job of gemma3:1b", text)
        self.assertIn("| qwen3:0.6b | strix | 1k | 20.0 → 18.0 | -10.0% |", text)
        self.assertIn("| -5.3% |", text)  # decode vs the nightly's 19 for strix
        self.assertNotIn("<img", text)
        new = report.upsert_baseline(old, results, SHA_B, 99)
        xrt = new["entries"]["lin-xrt"]
        self.assertEqual(xrt["qwen3:0.6b"]["gsm8k"]["score"], 40.0)
        self.assertEqual(xrt["qwen3:0.6b"]["gsm8k"]["sha"], SHA_B)
        self.assertEqual(xrt["qwen3:0.6b"]["perf"]["strix"]["rows"][0]["decoding_avg_toks_per_s"], 18.0)
        self.assertEqual(xrt["llama3.2:1b"]["gsm8k"]["score"], 30.0)
        # Unusable results keep the old numbers.
        self.assertEqual(new["entries"]["lin-hrx"]["qwen3:0.6b"]["gsm8k"]["score"], 50.0)
        self.assertNotIn("bogus", new["entries"])
        self.assertEqual(report.parse_baseline(json.loads(json.dumps(new)))["entries"], new["entries"])

    def test_refresh_reports_numbers_only(self):
        write_result(self.root, "lin-xrt", "qwen3:0.6b", devkit=CSV.format(p1=900, d1=18, p2=800, d2=17),
                     gsm8k=self.gsm(40.0))
        results = report.load_results(self.root)
        text = report.render(results, report.parse_baseline(None), [{"key": "lin-xrt", "model": "qwen3:0.6b"}],
                             mode="refresh", head_sha=SHA_B, build_run_id=12, baseline_run_id=None)
        self.assertIn("## Dev-kit bench (refresh)", text)
        self.assertIn("this run's numbers only, no comparison", text)
        self.assertNotIn("no nightly baseline yet", text)
        self.assertIn("No hard-gate failure and no soft-gate warning", text)

    def test_pr_reports_numbers_only(self):
        # A pull request benches its staged packages alone: no base package
        # (no base.csv) and no nightly baseline; its own numbers, no warning.
        write_result(self.root, "lin-xrt", "qwen3:0.6b", devkit=CSV.format(p1=900, d1=18, p2=800, d2=17),
                     gsm8k=self.gsm(40.0))
        results = report.load_results(self.root)
        text = report.render(results, report.parse_baseline(None), [{"key": "lin-xrt", "model": "qwen3:0.6b"}],
                             mode="pr", head_sha=SHA_B, build_run_id=12, baseline_run_id=None)
        self.assertIn("## Dev-kit bench (pr)", text)
        self.assertIn("this run's numbers only, no comparison (to be designed later)", text)
        self.assertNotIn("no nightly baseline yet", text)
        self.assertIn("| qwen3:0.6b | strix | 1k | — → 18.0 | — |", text)
        self.assertIn("| qwen3:0.6b | — | 40.0 | — |", text)
        self.assertIn("No hard-gate failure and no soft-gate warning", text)

    def test_hard_gate_output(self):
        # Only an accuracy run failing acc_common's gate is a hard-gate failure:
        # a job that gave no results, or perf without a CSV, is not.
        write_result(self.root, "lin-xrt", "qwen3:0.6b", status="no CSV", gsm8k=self.gsm(40.0))
        out = self.root / "out.txt"
        summary = self.root / "s" / "summary.md"
        args = ["--results", str(self.root), "--mode", "pr", "--head-sha", SHA_A, "--summary", str(summary),
                "--outputs", str(out)]
        self.assertEqual(quiet(report.main, args), 0)
        self.assertEqual(out.read_text(encoding="utf-8"), "hard-gate=pass\n")
        write_result(self.root, "lin-hrx", "qwen3:0.6b",
                     gsm8k=self.gsm(10.0, usable=False, unanswered=9, failed=9, failures={"timeout": 9}))
        out.unlink()
        self.assertEqual(quiet(report.main, args), 0)
        self.assertEqual(out.read_text(encoding="utf-8"), "hard-gate=fail\n")
        self.assertEqual(report.hard_gate_failures(report.load_results(self.root)), ["lin-hrx qwen3:0.6b gsm8k"])

    def test_no_predictions_fail_the_hard_gate(self):
        # flm serve did not start (or recorded nothing): run_acc.py writes an
        # unusable summary.json, so the hard gate fails instead of seeing no
        # accuracy result at all and passing.
        import run_acc
        d = write_result(self.root, "lin-xrt", "qwen3:0.6b", status="no CSV")
        (d / "gsm8k").mkdir()
        run_acc.write_unusable(d / "gsm8k", "gsm8k", "qwen3:0.6b", 50, "flm serve did not start")
        results = report.load_results(self.root)
        acc = results[0]["acc"]["gsm8k"]
        self.assertEqual((acc["score"], acc["usable"]), (0.0, False))
        self.assertEqual(report.hard_gate_failures(results), ["lin-xrt qwen3:0.6b gsm8k"])
        out = self.root / "out.txt"
        args = ["--results", str(self.root), "--mode", "pr", "--head-sha", SHA_A,
                "--summary", str(self.root / "s" / "summary.md"), "--outputs", str(out)]
        self.assertEqual(quiet(report.main, args), 0)
        self.assertEqual(out.read_text(encoding="utf-8"), "hard-gate=fail\n")

    def test_run_acc_score_keys_match_compare(self):
        import run_acc
        self.assertEqual(run_acc.SCORE_KEYS, compare.ACC_KEYS)

    def test_cap(self):
        text = report.cap("line\n" * 30000, limit=1000)
        self.assertLessEqual(len(text.encode()), 1000)
        self.assertIn("cut", text)
        self.assertEqual(report.cap("short\n"), "short\n")

    def test_parse_baseline_rejects_garbage(self):
        self.assertEqual(report.parse_baseline("x")["entries"], {})
        self.assertEqual(report.parse_baseline({"schema": 2})["entries"], {})
        b = report.parse_baseline({"schema": 1, "sha": "nope", "entries": {"lin-xrt": {
            "bad model|": {"gsm8k": {"score": 1}}, "ok:1b": {"gsm8k": {"score": "x"}, "perf": {"a b": {}}}}}})
        self.assertEqual(b["sha"], "")
        self.assertEqual(b["entries"], {})


CATALOG = {"models": {
    "qwen3": {"0.6b": {"size": 6e8, "details": {"family": "qwen3"}, "supported_platforms": ["aie2p"]},
              "8b": {"size": 8e9, "details": {"family": "qwen3"}}},
    "qwen3-it": {"4b": {"size": 4e9, "details": {"family": "qwen3-it"}}},
    "llama3.2": {"1b": {"size": 1e9, "details": {"family": "llama3"}}},
    "embed-gemma": {"300m": {"size": 3e8, "details": {"family": "embed-gemma"}}},
    "qwen3.5-oga-hipep": {"9b": {"size": 9e9, "details": {"family": "qwen3.5"}}},
    "gemma3": {"4b": {"size": 4e9, "details": {"family": "gemma3"}}},
}}
ENGINES = {"shared": ["gemm"], "engines": {
    "qwen3_npu": {"families": ["qwen3", "qwen3-it"], "models": ["qwen3:0.6b", "qwen3:8b", "qwen3-it:4b"]},
    "llama_npu": {"families": ["llama3"], "models": ["llama3.2:1b"]},
    "gemma_embedding": {"families": ["embed-gemma"], "models": ["embed-gemma:300m"]},
    "gemma_npu": {"families": ["gemma3"], "models": ["gemma3:4b"]},
}}
ASSIGNMENT = {"models": {"qwen3:0.6b": {}, "qwen3:8b": {}, "qwen3-it:4b": {}, "llama3.2:1b": {},
                         "embed-gemma:300m": {}, "gemma3:4b": {"vlm": True}, "smolvla:500m": {}}}


class SelectModels(unittest.TestCase):
    def select(self, **kw):
        engines = select_models.changes.DevkitEngines.parse(json.dumps(ENGINES))
        catalog = select_models.changes.load_catalog(json.dumps(CATALOG))
        return select_models.select(catalog=catalog, engines=engines, assignment=ASSIGNMENT, **kw)

    def names(self, res):
        return [m["model"] for m in res["models"]]

    def test_pr_engine_families(self):
        res = self.select(mode="pr", families=["qwen3"])
        self.assertEqual(self.names(res), ["qwen3:0.6b", "qwen3:8b"])
        res = self.select(mode="pr", families=["qwen3", "qwen3-it"], cap=2)
        self.assertEqual(self.names(res), ["qwen3:0.6b", "qwen3-it:4b"])
        self.assertEqual(res["dropped"], ["qwen3:8b"])

    def test_pr_every_family_one_per_engine(self):
        res = self.select(mode="pr", families=["qwen3", "qwen3-it", "llama3", "embed-gemma", "gemma3"])
        self.assertEqual(self.names(res), ["qwen3:0.6b", "llama3.2:1b", "gemma3:4b"])

    def test_pr_kernels_and_engines_take_turns(self):
        res = self.select(mode="pr", families=["qwen3", "qwen3-it"], xclbin_models=["gemma3:4b"],
                          xclbin_bench_models=["gemma3:4b"], cap=2)
        self.assertEqual(self.names(res), ["gemma3:4b", "qwen3:0.6b"])
        self.assertEqual(res["dropped"], ["qwen3-it:4b", "qwen3:8b"])

    def test_pr_kernels_worth_benching(self):
        res = self.select(mode="pr", xclbin_models=["gemma3:4b", "llama3.2:1b", "smolvla:500m"],
                          xclbin_bench_models=["gemma3:4b", "smolvla:500m"])
        self.assertEqual(res["models"], [{"model": "gemma3:4b", "vlm": True}])
        self.assertEqual(res["skipped"], ["smolvla:500m"])

    def test_pr_models_from_changes(self):
        # changes.py's selection, in its order (new tags first), capped; the
        # families and kernels are then not looked at.
        res = self.select(mode="pr", pr_models=["qwen3:8b", "qwen3:0.6b", "embed-gemma:300m", "llama3.2:1b",
                                                "gemma3:4b", "qwen3-it:4b"],
                          families=["qwen3", "qwen3-it", "llama3", "gemma3"], xclbin_models=["gemma3:4b"])
        self.assertEqual(self.names(res), ["qwen3:8b", "qwen3:0.6b", "llama3.2:1b", "gemma3:4b"])
        self.assertEqual(res["dropped"], ["qwen3-it:4b"])
        self.assertEqual(res["skipped"], ["embed-gemma:300m"])
        self.assertTrue(res["models"][3]["vlm"])
        # Shared code alone: changes.py picked nothing, so nothing (not the
        # smallest model of every engine).
        res = self.select(mode="pr", pr_models=[], families=["qwen3", "qwen3-it", "llama3", "gemma3"])
        self.assertEqual((res["models"], res["dropped"]), ([], []))

    def test_nightly_after_a_shared_change(self):
        engines = select_models.changes.DevkitEngines.parse(json.dumps(ENGINES))
        catalog = select_models.changes.load_catalog(json.dumps(CATALOG))
        firsts = select_models.engine_firsts(engines, catalog, ASSIGNMENT["models"])
        # One benchable model per engine, smallest first; embedding is not benched.
        self.assertEqual(firsts, ["qwen3:0.6b", "llama3.2:1b", "gemma3:4b"])
        res = self.select(mode="nightly", cap=2, rotation=1, priority=firsts)
        # The engines' firsts take the night, in turns when they are more
        # than the cap; the rotation fills nothing here.
        self.assertEqual(self.names(res), ["gemma3:4b", "qwen3:0.6b"])
        res = self.select(mode="nightly", cap=4, rotation=0, priority=firsts)
        self.assertEqual(self.names(res)[:3], firsts)
        self.assertEqual(len(res["models"]), 4)
        # Without a priority the rotation is as before.
        self.assertEqual(self.names(self.select(mode="nightly", cap=2, rotation=1)), ["gemma3:4b", "qwen3-it:4b"])

    def test_nightly_and_dispatch(self):
        res = self.select(mode="nightly")
        self.assertEqual(self.names(res), ["qwen3:0.6b", "llama3.2:1b", "gemma3:4b", "qwen3-it:4b", "qwen3:8b"])
        self.assertIn("embed-gemma:300m", res["skipped"])
        # In turns: two a night, every model within three nights.
        seen = set()
        for day in range(3):
            res = self.select(mode="nightly", cap=2, rotation=day)
            self.assertEqual(len(res["models"]), 2)
            seen |= set(self.names(res))
        self.assertEqual(len(seen), 5)
        res = self.select(mode="dispatch", requested=["qwen3:8b", "qwen3.5-oga-hipep:9b", "qwen3:0.6b"])
        self.assertEqual(self.names(res), ["qwen3:8b", "qwen3:0.6b"])
        self.assertEqual(res["skipped"], ["qwen3.5-oga-hipep:9b"])

    def test_refresh_benches_the_whole_assigned_set(self):
        res = self.select(mode="refresh")
        self.assertEqual(self.names(res), ["qwen3:0.6b", "llama3.2:1b", "gemma3:4b", "qwen3-it:4b", "qwen3:8b"])
        self.assertEqual(res["dropped"], [])
        self.assertIn("embed-gemma:300m", res["skipped"])

    def test_smallest_is_by_footprint(self):
        # A draft package lists a small download but runs in its base model's
        # memory: the footprint (GB) orders it, the size only without one.
        catalog = select_models.changes.load_catalog(json.dumps({"models": {
            "draft": {"e4b": {"size": 2.7e8, "footprint": 8.7, "details": {"family": "draft"}}},
            "tiny": {"1b": {"size": 6e8, "footprint": 0.65, "details": {"family": "tiny"}}},
            "nofoot": {"2b": {"size": 2e9, "details": {"family": "nofoot"}}},
        }}))
        self.assertEqual(select_models.ordered(["draft:e4b", "tiny:1b", "nofoot:2b"], catalog),
                         ["tiny:1b", "nofoot:2b", "draft:e4b"])
        self.assertEqual(select_models.size_of("draft:e4b", catalog), 8.7e9)
        self.assertEqual(select_models.size_of("nofoot:2b", catalog), 2e9)
        self.assertEqual(select_models.size_of("nosuch:1b", catalog), 0.0)

    def test_real_maps_load(self):
        engines = select_models.changes.DevkitEngines.parse(
            (REPO / "flm-dev-kit/FLM_DLL/engines.json").read_text(encoding="utf-8"))
        catalog = select_models.changes.load_catalog((REPO / "src/model_list.json").read_text(encoding="utf-8"))
        assignment = json.loads((REPO / "flm-dev-kit/FLM_Xclbin/kernel_assignment.json").read_text(encoding="utf-8"))
        res = select_models.select(mode="nightly", catalog=catalog, engines=engines, assignment=assignment)
        self.assertGreater(len(res["models"]), 10)
        self.assertLessEqual(len(res["models"]), select_models.NIGHTLY_CAP)
        res = select_models.select(mode="pr", catalog=catalog, engines=engines, assignment=assignment,
                                   families=engines.all_families())
        self.assertLessEqual(len(res["models"]), select_models.PR_CAP)
        # Shared code samples the engines' smallest models, by what they run
        # in: no 8.7 GB dflash draft ahead of the sub-1 GB models.
        footprints = [float(catalog[m["model"]].get("footprint") or 0) for m in res["models"]]
        self.assertLess(max(footprints), 2.0, res["models"])


SEL_CATALOG = {"models": {
    "lfm3": {"1.7b": {"footprint": 1.7, "details": {"family": "lfm3"}}},
    "lfm3-dspark": {"1.7b": {"footprint": 2.0, "details": {"family": "lfm3-dspark"}}},
    "d1": {"2b": {"footprint": 2.0, "details": {"family": "d1"}}},
    "qwen3": {"0.6b": {"footprint": 0.6, "details": {"family": "qwen3"}},
              "8b": {"footprint": 8.0, "details": {"family": "qwen3"}}},
    "qwen3-it": {"4b": {"footprint": 4.0, "details": {"family": "qwen3-it"}}},
    "d3": {"nano": {"footprint": 1.0, "details": {"family": "d3"}}},
    "llama3.2": {"1b": {"footprint": 1.0, "details": {"family": "llama3"}}},
}}
SEL_ENGINES = {"shared": ["gemm"], "engines": {
    "lfm3_npu": {"families": ["lfm3", "lfm3-dspark", "d1"], "models": ["lfm3:1.7b", "lfm3-dspark:1.7b", "d1:2b"]},
    "qwen3_npu": {"families": ["qwen3", "qwen3-it"], "models": ["qwen3:0.6b", "qwen3:8b", "qwen3-it:4b"]},
    "d3_npu": {"families": ["d3"], "models": ["d3:nano"], "uses": ["qwen3_npu"]},
    "llama_npu": {"families": ["llama3"], "models": ["llama3.2:1b"]},
}}
SEL_UNITS = {"units": {
    "LiquidAI/lfm3_layer": {"model_types": [], "artifacts": ["xclbins-LiquidAI_lfm3_layer"]},
    "LiquidAI/d1_switches": {"model_types": [], "artifacts": ["xclbins-LiquidAI_d1_switches"]},
    "Qwen3/layer": {"model_types": ["A", "B"]},
    "MM/host7": {"model_types": [], "artifacts": ["xclbins-MM_host7"]},
}}
SEL_ASSIGNMENT = {"models": {
    "lfm3:1.7b": {"kernels": {"layer.xclbin": "xclbins-LiquidAI_lfm3_layer", "mm.xclbin": "xclbins-MM_host7"}},
    "lfm3-dspark:1.7b": {"kernels": {"layer.xclbin": "xclbins-LiquidAI_lfm3_layer"}},
    "d1:2b": {"kernels": {"sw.xclbin": "xclbins-LiquidAI_d1_switches"}},
    "qwen3:0.6b": {"kernels": {"layer.xclbin": "xclbins-Qwen3_layer_A", "mm.xclbin": "xclbins-MM_host7"}},
    "qwen3:8b": {"kernels": {"layer.xclbin": "xclbins-Qwen3_layer_A"}},
    "d3:nano": {"kernels": {"layer.xclbin": "xclbins-Qwen3_layer_B"}},
    "llama3.2:1b": {"kernels": {"mm.xclbin": "xclbins-MM_host7"}},
}}
LFM3_MAKEFILE = """SPEC_SOURCES := verify/lfm3_verify.cpp speculate/dspark_draft.cpp
SOURCES = $(wildcard *.cpp)

all: directories $(TARGET)
\tcp $(TARGET) $(FINAL_LIB_DIR)

$(TARGET): $(SOURCES) $(SPEC_OBJECTS) | directories
\t$(CXX) $(LIB_FLAGS) -o $@ $^ $(LDFLAGS)

# Host harness (tools/lfm3_engine_run.cpp)
harness: all
\t$(CXX) $(CXX_FLAGS) -o $(BIN_DIR)/lfm3_engine_run tools/lfm3_engine_run.cpp \\
\t\t-L$(LIB_DIR) -llfm3_npu $(LDFLAGS)
\t$(CXX) $(CXX_FLAGS) -o $(BIN_DIR)/d1_engine_run tools/d1_engine_run.cpp \\
\t\t-L$(LIB_DIR) -llfm3_npu $(LDFLAGS)

.PHONY: all clean harness
"""


class SelGit:
    """Stands in for changes.Git: base and head file contents and one
    file's -U0 diff."""

    def __init__(self, base=None, head=None, diffs=None):
        self.sides = {"base": base or {}, "head": head or {}}
        self.diffs = diffs or {}

    def show(self, side, path):
        return self.sides[side].get(path)

    def diff_u0(self, path):
        return self.diffs.get(path)


class BenchSelect(unittest.TestCase):
    """devkit_bench_select.py: a model's own code benches that model; shared
    code alone benches nothing."""

    DLL = "flm-dev-kit/FLM_DLL/"
    XCL = "flm-dev-kit/FLM_Xclbin/"

    def maps(self, **over) -> dict:
        maps = {"src/model_list.json": SEL_CATALOG, f"{self.DLL}engines.json": SEL_ENGINES,
                f"{self.XCL}build_units.json": SEL_UNITS, f"{self.XCL}kernel_assignment.json": SEL_ASSIGNMENT}
        maps.update(over)
        return {k: v if isinstance(v, str) else json.dumps(v) for k, v in maps.items()}

    def select(self, *files, base=None, head=None, diffs=None):
        git = SelGit(base=self.maps(**(base or {})), head=self.maps(**(head or {})), diffs=diffs)
        return devkit_bench_select.select(list(files), devkit_bench_select.Sources(git))

    def test_shared_code_alone_benches_nothing(self):
        s = self.select(f"{self.DLL}detail/gemm/gemm.cpp", f"{self.DLL}include/npu_utils/npu_cmd.hpp",
                        f"{self.DLL}build.sh", f"{self.XCL}MM/host7/kernel.cc")
        self.assertTrue(s.known)
        self.assertEqual((s.bench, s.metric_ts), ([], set()))
        self.assertTrue(s.shared_only())
        self.assertIn("MM/host7", s.shared)

    def test_own_engine_code_benches_one_model_per_family(self):
        s = self.select(f"{self.DLL}detail/qwen3_npu/qwen3_npu.cpp")
        self.assertEqual(s.bench, ["qwen3:0.6b", "qwen3-it:4b"])
        # Beside shared code too; engines using qwen3_npu (d3_npu) are not benched.
        s = self.select(f"{self.DLL}detail/qwen3_npu/qwen3_npu.cpp", f"{self.DLL}detail/gemm/gemm.cpp")
        self.assertEqual(s.bench, ["qwen3:0.6b", "qwen3-it:4b"])
        self.assertFalse(s.shared_only())
        self.assertEqual(s.metric_ts, set())

    def test_family_files_and_speculative_dirs(self):
        s = self.select(f"{self.DLL}detail/lfm3_npu/speculate/dspark_draft.cpp")
        self.assertEqual(s.bench, ["lfm3-dspark:1.7b"])
        s = self.select(f"{self.DLL}detail/lfm3_npu/d1_npu.cpp")
        self.assertEqual((s.bench, s.metric_ts), ([], {"d1"}))
        self.assertFalse(s.shared_only())
        s = self.select(f"{self.DLL}detail/lfm3_npu/lfm3_npu.cpp")
        self.assertEqual((s.bench, s.metric_ts), (["lfm3:1.7b", "lfm3-dspark:1.7b"], {"d1"}))

    def test_headers(self):
        s = self.select(f"{self.DLL}include/models/d1/d1_npu.hpp")
        self.assertEqual((s.bench, s.metric_ts), ([], {"d1"}))
        s = self.select(f"{self.DLL}include/models/qwen3/qwen3_npu.hpp")
        self.assertEqual(s.bench, ["qwen3:0.6b", "qwen3-it:4b"])
        # A header directory no engine owns: an error, not "every engine".
        with self.assertRaisesRegex(select_models.changes.ConfigError, "include/models/nova.*HEADERS"):
            self.select(f"{self.DLL}include/models/nova/nova.hpp")

    def test_engines_json_names_added_tags_only(self):
        path = f"{self.DLL}engines.json"
        base = json.loads(json.dumps(SEL_ENGINES))
        base["engines"]["qwen3_npu"]["models"].remove("qwen3:8b")
        s = self.select(path, base={path: base})
        self.assertEqual(s.bench, ["qwen3:8b"])
        base = json.loads(json.dumps(SEL_ENGINES))
        base["engines"]["d3_npu"]["uses"] = []
        self.assertEqual(self.select(path, base={path: base}).bench, [])
        git = SelGit(base={}, head=self.maps())
        self.assertFalse(devkit_bench_select.select([path], devkit_bench_select.Sources(git)).known)

    def test_kernels_by_lineage(self):
        # Only lfm3_npu's models use it: the smallest of each family.
        s = self.select(f"{self.XCL}LiquidAI/lfm3_layer/kernel.cc")
        self.assertEqual(s.bench, ["lfm3:1.7b", "lfm3-dspark:1.7b"])
        # d1 only: no bench, its suite's metrics.
        s = self.select(f"{self.XCL}LiquidAI/d1_switches/sw.cc")
        self.assertEqual((s.bench, s.metric_ts), ([], {"d1"}))
        # qwen3_npu and d3_npu (which uses it) are one lineage.
        s = self.select(f"{self.XCL}Qwen3/layer/kernel.cc")
        self.assertEqual((s.bench, s.metric_ts), (["qwen3:0.6b"], {"d3"}))
        # A directory above the units: every unit below; across lineages, shared.
        s = self.select(f"{self.XCL}LiquidAI/common.mk")
        self.assertEqual(s.bench, ["lfm3:1.7b", "lfm3-dspark:1.7b"])
        self.assertEqual(s.metric_ts, {"d1"})
        # Documentation, host-only code and the RTP lock count as nothing.
        s = self.select(f"{self.XCL}host_common/x.cpp", f"{self.XCL}rtp_addresses.lock.txt")
        self.assertEqual((s.bench, s.shared), ([], []))

    def test_assignment_and_build_units(self):
        ka, bu = f"{self.XCL}kernel_assignment.json", f"{self.XCL}build_units.json"
        base = json.loads(json.dumps(SEL_ASSIGNMENT))
        base["models"]["qwen3:8b"]["kernels"]["layer.xclbin"] = "xclbins-Qwen3_layer_B"
        self.assertEqual(self.select(ka, base={ka: base}).bench, ["qwen3:8b"])
        base = json.loads(json.dumps(SEL_UNITS))
        base["units"]["MM/host7"]["model_types"] = ["X"]
        base["units"]["LiquidAI/lfm3_layer"]["model_types"] = ["X"]
        s = self.select(bu, base={bu: base})
        self.assertEqual(s.bench, ["lfm3:1.7b", "lfm3-dspark:1.7b"])
        self.assertEqual(s.shared, ["MM/host7"])

    def test_new_catalog_tags_first(self):
        head = json.loads(json.dumps(SEL_CATALOG))
        head["models"]["qwen3"]["4b"] = {"footprint": 4.0, "details": {"family": "qwen3"}}
        head["models"]["d1"]["9b"] = {"footprint": 9.0, "details": {"family": "d1"}}
        s = self.select("src/model_list.json", f"{self.DLL}detail/llama_npu/llama.cpp",
                        head={"src/model_list.json": head})
        self.assertEqual(s.new, ["qwen3:4b", "d1:9b"])
        self.assertEqual(s.bench, ["qwen3:4b", "llama3.2:1b"])
        self.assertEqual(s.metric_ts, {"d1"})

    def test_named_tag_replaces_its_family_representative(self):
        # The engine changed and a kernel names qwen3's 8b: 8b, not 0.6b.
        ka = f"{self.XCL}kernel_assignment.json"
        base = json.loads(json.dumps(SEL_ASSIGNMENT))
        base["models"]["qwen3:8b"]["kernels"] = {}
        s = self.select(f"{self.DLL}detail/qwen3_npu/qwen3_npu.cpp", ka, base={ka: base})
        self.assertEqual(s.bench, ["qwen3-it:4b", "qwen3:8b"])

    def make_diff(self, path, hunks):
        return "".join(f"@@ -{o},{len(minus)} +{n},{len(plus)} @@\n" + "".join(f"-{l}\n" for l in minus)
                       + "".join(f"+{l}\n" for l in plus) for o, n, minus, plus in hunks)

    def test_build_file_lines(self):
        path = f"{self.DLL}detail/lfm3_npu/Makefile"
        head = {path: LFM3_MAKEFILE}
        lines = LFM3_MAKEFILE.splitlines()
        base_text = "\n".join(lines[:12] + lines[14:]) + "\n"
        # A build line added to the harness rule (tools/): nothing to bench.
        diff = self.make_diff(path, [(12, 13, [], lines[12:14])])
        s = self.select(path, base={path: base_text}, head=head, diffs={path: diff})
        self.assertEqual((s.bench, s.metric_ts, s.engines), ([], set(), {"lfm3_npu": set()}))
        # .PHONY and comments: nothing.
        diff = self.make_diff(path, [(16, 16, [".PHONY: all clean"], [lines[16]]), (9, 9, ["# Harness"], [lines[8]])])
        s = self.select(path, head=head, diffs={path: diff})
        self.assertEqual(s.bench, [])
        # The speculative sources: the speculative family only.
        diff = self.make_diff(path, [(1, 1, ["SPEC_SOURCES := verify/lfm3_verify.cpp"], [lines[0]])])
        self.assertEqual(self.select(path, head=head, diffs={path: diff}).bench, ["lfm3-dspark:1.7b"])
        # A d1_ source: d1 only.
        diff = self.make_diff(path, [(1, 1, [], ["D1_SOURCES := d1_npu.cpp d1_audio.cpp"])])
        s = self.select(path, head=head, diffs={path: diff})
        self.assertEqual((s.bench, s.metric_ts), ([], {"d1"}))
        # Anything else (the library's sources, flags): every family.
        diff = self.make_diff(path, [(2, 2, ["SOURCES = a.cpp"], [lines[1]])])
        s = self.select(path, head=head, diffs={path: diff})
        self.assertEqual((s.bench, s.metric_ts), (["lfm3:1.7b", "lfm3-dspark:1.7b"], {"d1"}))
        # No diff: every family.
        s = self.select(path, head=head)
        self.assertEqual(s.bench, ["lfm3:1.7b", "lfm3-dspark:1.7b"])

    def test_without_git_reads_the_checkout(self):
        s = devkit_bench_select.select(["flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_decode.cpp"],
                                       devkit_bench_select.Sources(None, REPO))
        self.assertTrue(s.known)
        self.assertEqual(set(s.bench), {"qwen4-lowmem:35b-a3b", "qwen4-lowmem-dflash2:35b-a3b"})

    def test_the_repositorys_headers_and_family_files_have_owners(self):
        engines = select_models.changes.DevkitEngines.parse(
            (REPO / "flm-dev-kit/FLM_DLL/engines.json").read_text(encoding="utf-8"))
        models = REPO / "flm-dev-kit/FLM_DLL/include/models"
        for d in sorted(p.name for p in models.iterdir() if p.is_dir()):
            with self.subTest(header=d):
                owner = devkit_bench_select.HEADERS.get(d, (engines.header_owner(d), ()))[0]
                self.assertIn(owner, engines.engines, f"include/models/{d}: add it to HEADERS")
        for engine, rules in devkit_bench_select.FAMILY_FILES.items():
            for pattern, fams in rules:
                with self.subTest(engine=engine, pattern=pattern):
                    self.assertTrue(set(fams) <= engines.families(engine))
                    files = [p.name for p in (REPO / "flm-dev-kit/FLM_DLL/detail" / engine).iterdir()]
                    self.assertTrue(any(fnmatch.fnmatchcase(f, pattern) for f in files))

    def test_cli(self):
        out = subprocess.run([sys.executable, str(Path(devkit_bench_select.__file__)), "--files",
                              "flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp"], capture_output=True, text=True, check=True)
        res = json.loads(out.stdout)
        self.assertEqual((res["bench"], res["shared_only"]), ([], True))


def bench_comment_sanitize():
    """sanitize() from devkit-bench-comment.yml's inline script (the
    workflow checks nothing out, so the code lives there): the part above
    its "--- main" line."""
    text = (REPO / ".github/workflows/devkit-bench-comment.yml").read_text(encoding="utf-8")
    block = text.split("python3 - <<'EOF'\n", 1)[1].split("\n          EOF\n", 1)[0]
    lines = [l[10:] if l.startswith(" " * 10) else l.strip() for l in block.splitlines()]
    code = "\n".join(lines).split("# --- main", 1)[0]
    namespace: dict = {}
    exec(compile(code, "devkit-bench-comment.yml", "exec"), namespace)  # noqa: S102 - our own workflow's code
    return namespace["sanitize"]


class BenchComment(unittest.TestCase):
    """The PR comment renders the summary as Markdown (its tables), with
    everything that acts taken out: the summary is an artifact a pull
    request's code writes."""

    sanitize = staticmethod(bench_comment_sanitize())

    def test_tables_headings_and_code_render_as_they_are(self):
        summary = ("## Dev-kit bench (pr) on `1e02187951`\n\n✅ No hard-gate failure.\n\n### Linux XRT\n\n"
                   "| Model | Machine | Context | Decode base → dev-kit | Δ |\n|---|---|---|---|---|\n"
                   "| qwen3:0.6b | ryzenai-npu4 | 1k | 20.0 → 18.0 | -10.0% |\n\n- Linux XRT qwen3:0.6b: decode -10.0%\n")
        self.assertEqual(self.sanitize(summary), summary)

    def test_nothing_acts(self):
        zw = "\u200b"
        cases = {
            "</details><!-- devkit-bench-comment -->": "&lt;/details&gt;&lt;!-- devkit-bench-comment --&gt;",
            '<img src="https://x/t.png">': '&lt;img src="https:/' + zw + '/x/t.png"&gt;',
            "[click](https://evil.example)": "\\[click\\](https:/" + zw + "/evil.example)",
            # An input backslash must not cancel the added one.
            "\\[x\\](//evil.example)": "\\\\\\[x\\\\\\](/" + zw + "/evil.example)",
            "github.com/o/r/pull/1 and /issues/4": "github" + zw + ".com/o/r/pull/" + zw + "1 and /issues/" + zw + "4",
            "![pixel](http://t/x.gif)": "!\\[pixel\\](http:/" + zw + "/t/x.gif)",
            "[ref]: https://evil.example": "\\[ref\\]: https:/" + zw + "/evil.example",
            "see www.evil.example": "see www" + zw + ".evil.example",
            "cc @someone @org/team": "cc @" + zw + "someone @" + zw + "org/team",
            "fixes #12 and GH-34, gh-5": "fixes #" + zw + "12 and GH-" + zw + "34, gh-" + zw + "5",
            "a & b": "a &amp; b",
            "safe\u202eevil\x07": "safeevil",
        }
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.sanitize(raw), want)
        # A heading's # stays a heading.
        self.assertEqual(self.sanitize("### Linux XRT"), "### Linux XRT")

    def test_long_summary_is_cut_at_a_line(self):
        out = self.sanitize("| a | b |\n" * 10000)
        self.assertLessEqual(len(out), 60000 + 100)
        self.assertTrue(out.endswith("(cut: see the run's bench-summary artifact)"))
        self.assertIn("| a | b |\n\n(cut", out)

    def test_workflow_renders_markdown_not_a_code_block(self):
        text = (REPO / ".github/workflows/devkit-bench-comment.yml").read_text(encoding="utf-8")
        self.assertIn("text = sanitize(raw.decode(", text)
        self.assertNotIn("{fence}text", text)


def run(**kw):
    base = {"id": 5, "run_number": 3, "run_attempt": 1, "path": resolve.BUILD_WORKFLOW,
            "repository": {"full_name": "ROCm/FastFlowLM"}, "head_repository": {"full_name": "ROCm/FastFlowLM"},
            "head_sha": SHA_A, "event": "pull_request", "head_branch": "feature", "status": "completed",
            "conclusion": "success"}
    base.update(kw)
    return base


class Resolve(unittest.TestCase):
    REPO = "ROCm/FastFlowLM"

    def test_pick_build_run_pins_everything(self):
        # Dispatch: this repository's Build and Test, its own branch, this commit.
        runs = [run(id=1, run_number=1), run(id=2, run_number=9, path=".github/workflows/evil.yml"),
                run(id=3, run_number=8, head_repository={"full_name": "fork/FastFlowLM"}),
                run(id=4, run_number=7, repository={"full_name": "fork/FastFlowLM"}),
                run(id=6, run_number=6, head_sha=SHA_B), run(id=7, run_number=5, event="push"),
                run(id=8, run_number=2, event="workflow_dispatch")]
        self.assertEqual(resolve.pick_build_run(runs, repo=self.REPO, head_sha=SHA_A)["id"], 7)
        self.assertIsNone(resolve.pick_build_run(runs[1:5], repo=self.REPO, head_sha=SHA_A))
        self.assertFalse(resolve.run_matches(run(head_sha="bad"), repo=self.REPO, head_sha="bad"))

    def test_pick_baseline(self):
        good = run(id=10, event="schedule", head_branch="main")
        runs = {10: good, 11: {**good, "id": 11, "conclusion": "cancelled"},
                12: {**good, "id": 12, "head_repository": {"full_name": "fork/FastFlowLM"}},
                13: {**good, "id": 13, "path": ".github/workflows/copy.yml"},
                14: {**good, "id": 14, "event": "workflow_dispatch"},
                15: {**good, "id": 15, "head_branch": "feature"},
                16: {**good, "id": 16, "path": resolve.BENCH_WORKFLOW, "conclusion": "failure"}}

        def art(i, run_id, when, **kw):
            return {"id": i, "name": resolve.BASELINE_ARTIFACT, "expired": False, "created_at": when,
                    "workflow_run": {"id": run_id}, **kw}
        arts = [art(1, 10, "2026-11-01"), art(2, 11, "2026-11-05"), art(3, 12, "2026-11-06"),
                art(4, 13, "2026-11-07"), art(5, 14, "2026-11-08"), art(6, 10, "2026-11-09", expired=True),
                art(7, 15, "2026-11-10")]
        self.assertEqual(resolve.pick_baseline(arts, runs, self.REPO)["artifact_id"], 1)
        self.assertIsNone(resolve.pick_baseline(arts[1:], runs, self.REPO))
        # A nightly of devkit-bench.yml from before Build and Test called it.
        legacy = arts + [art(8, 16, "2026-10-30")]
        self.assertEqual(resolve.pick_baseline(legacy[1:], runs, self.REPO)["run_id"], 16)

    def test_write_plan(self):
        builds = {"lin-xrt": "success", "lin-hrx": "failure", "win-xrt": "success", "win-hrx": "skipped"}
        p = resolve.parse_plan(resolve.write_plan(
            head_sha=SHA_A, package_sha=SHA_B, builds=builds, engines="success", families="qwen3",
            xclbin_models='["gemma3:4b"]', bench_models="", xclbins="devkit-xclbins"))
        self.assertTrue(p["bench"])
        self.assertEqual(p["builds"]["lin-xrt"], {"ok": True, "package": "portable", "libs": "devkit-libs-lin-xrt"})
        self.assertFalse(p["builds"]["lin-hrx"]["ok"])
        self.assertEqual(p["builds"]["win-xrt"]["package"], f"fastflowlm-windows-{SHA_B}")
        self.assertFalse(p["builds"]["win-hrx"]["ok"])
        self.assertIsNone(p["bench_models"])
        self.assertIsNone(p["pr_models"])
        p = resolve.parse_plan(resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, builds=builds,
                                                  engines="success", pr_models='["qwen3:0.6b"]'))
        self.assertEqual(p["pr_models"], ["qwen3:0.6b"])
        self.assertEqual(resolve.parse_plan(resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, builds=builds,
                                                               engines="success", pr_models="[]"))["pr_models"], [])
        with self.assertRaises(resolve.PlanError):
            resolve.parse_plan(resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, builds=builds,
                                                  engines="success", pr_models='["$(x)"]'))
        # Engines not asked for: packages bench without libraries; failed: nothing benches.
        p = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, builds=builds, engines="skipped")
        self.assertEqual((p["builds"]["lin-xrt"]["ok"], p["builds"]["lin-xrt"]["libs"]), (True, ""))
        p = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, builds=builds, engines="failure")
        self.assertFalse(any(b["ok"] for b in p["builds"].values()))
        for bad in ({"lin-arm": "success"}, {"lin-xrt": "$(x)"}):
            with self.subTest(bad=bad), self.assertRaises(resolve.PlanError):
                resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, builds=bad, engines="success")

    def test_write_plan_cli(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "plan.json")
            args = ["write-plan", "--out", out, "--head-sha", SHA_A, "--package-sha", SHA_B,
                    "--builds", "lin-xrt=success,lin-hrx=success,win-xrt=skipped,win-hrx=skipped",
                    "--engines", "success", "--families", "qwen3"]
            self.assertEqual(quiet(resolve.main, args), 0)
            plan = resolve.parse_plan(json.loads(Path(out).read_text(encoding="utf-8")))
            self.assertEqual(plan["families"], ["qwen3"])
            self.assertEqual(quiet(resolve.main, args[:-2] + ["--families", "a b"]), 2)
            self.assertEqual(quiet(resolve.main, [a if a != SHA_A else "HEAD" for a in args]), 2)

    def test_plan_from_artifacts(self):
        index = resolve.artifact_index([
            {"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"},
            {"id": 3, "name": "HRX-portable", "expired": True}, {"id": 4, "name": f"fastflowlm-windows-{SHA_B}"},
            {"id": 5, "name": "devkit-xclbins"}, {"id": 6, "name": "fastflowlm-windows-evil"}])
        p = resolve.parse_plan(resolve.plan_from_artifacts(index, SHA_A, "success"))
        self.assertEqual(p["head_sha"], SHA_A)
        self.assertEqual(p["builds"]["lin-xrt"], {"ok": True, "package": "portable", "libs": "devkit-libs-lin-xrt"})
        self.assertFalse(p["builds"]["lin-hrx"]["ok"])
        # Engines built but this runtime's libraries are missing: not the
        # unmodified package benched as the dev-kit build.
        self.assertEqual(p["builds"]["win-xrt"], {"ok": False, "package": f"fastflowlm-windows-{SHA_B}",
                                                  "libs": "devkit-libs-win-xrt"})
        self.assertNotIn("win-hrx", p["builds"])
        self.assertEqual(p["xclbins"], "devkit-xclbins")
        self.assertEqual((p["families"], p["xclbin_models"]), ([], []))
        # Engines not asked for (a kernel-only change): packages bench without libraries.
        p = resolve.parse_plan(resolve.plan_from_artifacts(index, SHA_A, "skipped"))
        self.assertEqual(p["builds"]["win-xrt"], {"ok": True, "package": f"fastflowlm-windows-{SHA_B}", "libs": ""})
        self.assertEqual(p["builds"]["lin-xrt"]["libs"], "")
        # The XRT engine jobs skipped (an HRX pin change): its packages bench as built.
        built = resolve.engines_built([{"name": "devkit-engines / lin-xrt", "conclusion": "skipped"},
                                       {"name": "devkit-engines / lin-hrx", "conclusion": "success"},
                                       {"name": "devkit-engines / win-hrx", "conclusion": "success"}])
        self.assertEqual(built, {"lin-hrx", "win-hrx"})
        self.assertIsNone(resolve.engines_built([{"name": "devkit-engines", "conclusion": "success"}]))
        # The same jobs under devkit-engines-check (a run that stages no
        # engine builds them there): read as before the two callers split.
        built = resolve.engines_built([{"name": "devkit-engines", "conclusion": "skipped"},
                                       {"name": "devkit-engines-check / lin-xrt", "conclusion": "skipped"},
                                       {"name": "devkit-engines-check / lin-hrx", "conclusion": "success"},
                                       {"name": "devkit-engines-check / win-hrx", "conclusion": "success"}])
        self.assertEqual(built, {"lin-hrx", "win-hrx"})
        p = resolve.parse_plan(resolve.plan_from_artifacts(index, SHA_A, "success", built))
        self.assertEqual(p["builds"]["win-xrt"], {"ok": True, "package": f"fastflowlm-windows-{SHA_B}", "libs": ""})
        self.assertEqual(p["builds"]["lin-xrt"]["libs"], "")
        # A pull request run that staged its engines into the packages
        # (devkit-stage-<key>, even expired): they bench as built, since
        # its devkit-libs-* hold only the engines it staged and their users.
        staged = resolve.artifact_index([
            {"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"},
            {"id": 3, "name": "devkit-stage-lin-xrt", "expired": True}, {"id": 4, "name": "HRX-portable"},
            {"id": 5, "name": "devkit-libs-lin-hrx"}])
        p = resolve.parse_plan(resolve.plan_from_artifacts(staged, SHA_A, "success"))
        self.assertEqual(p["builds"]["lin-xrt"], {"ok": True, "package": "portable", "libs": ""})
        self.assertEqual(p["builds"]["lin-hrx"]["libs"], "devkit-libs-lin-hrx")
        # Engines failed: nothing benches, as write_plan.
        p = resolve.parse_plan(resolve.plan_from_artifacts(index, SHA_A, "failure"))
        self.assertFalse(any(b["ok"] for b in p["builds"].values()))

    def test_engines_result(self):
        def job(name, conclusion):
            return {"name": name, "conclusion": conclusion}
        self.assertEqual(resolve.engines_result([job("build-win-xrt", "failure")]), "skipped")
        self.assertEqual(resolve.engines_result([job("devkit-engines", "skipped")]), "skipped")
        ok = [job("devkit-engines / Build (linux)", "success"), job("devkit-engines / Build (windows)", "success")]
        self.assertEqual(resolve.engines_result(ok), "success")
        self.assertEqual(resolve.engines_result(ok + [job("devkit-engines / x", "cancelled")]), "failure")
        self.assertEqual(resolve.engines_result(ok + [job("devkit-engines / x", None)]), "failure")
        self.assertEqual(resolve.engines_result([job("devkit-engines-other", "failure")] + ok), "success")
        # devkit-engines-check, the caller of a run that stages no engine:
        # its build counts as the pull request's engine build.
        check = [job("devkit-engines", "skipped"), job("devkit-engines-check / lin-xrt", "success"),
                 job("devkit-engines-check / win-xrt (shard 1 of 6)", "success")]
        self.assertEqual(resolve.engines_result(check), "success")
        self.assertEqual(resolve.engines_result(check + [job("devkit-engines-check / win-hrx", "failure")]),
                         "failure")
        self.assertEqual(resolve.engines_result([job("devkit-engines", "skipped"),
                                                 job("devkit-engines-check", "skipped")]), "skipped")

    def find_build(self, *, run_obj, artifacts, jobs, run_id="5", ref="refs/heads/feature",
                   ancestors=(SHA_B,)):
        """cmd_find_build with the GitHub API and git stubbed (ancestors: the
        commits before SHA_A, the dispatched one); (rc, outputs, plan or None)."""
        saved = resolve.api_get, resolve.list_artifacts, resolve.list_jobs, resolve.is_ancestor
        resolve.api_get = lambda path, params=None: (run_obj if path.endswith(f"/runs/{run_id}")
                                                     else {"workflow_runs": [run_obj]})
        resolve.list_artifacts = lambda repo, rid: artifacts
        resolve.list_jobs = lambda repo, rid: jobs
        resolve.is_ancestor = lambda root, a, b: b == SHA_A and (a == SHA_A or a in ancestors)
        try:
            with tempfile.TemporaryDirectory() as d:
                out, plan = os.path.join(d, "out"), os.path.join(d, "plan.json")
                os.environ["GITHUB_OUTPUT"] = out
                try:
                    rc = quiet(resolve.main, ["find-build", "--repo", self.REPO, "--head-sha", SHA_A,
                                              "--ref", ref, "--run-id", run_id, "--wait-minutes", "0", "--poll-seconds", "0",
                                              "--plan-out", plan, "--artifacts-out", os.path.join(d, "a.json")])
                finally:
                    del os.environ["GITHUB_OUTPUT"]
                values = dict(line.split("=", 1) for line in Path(out).read_text(encoding="utf-8").splitlines())
                written = json.loads(Path(plan).read_text(encoding="utf-8")) if Path(plan).exists() else None
        finally:
            resolve.api_get, resolve.list_artifacts, resolve.list_jobs, resolve.is_ancestor = saved
        return rc, values, written

    def test_find_build(self):
        arts = [{"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"}]
        built = [{"name": "devkit-engines / Build", "conclusion": "success"}]
        rc, out, plan = self.find_build(run_obj=run(), artifacts=arts, jobs=built)
        self.assertEqual((rc, out["ok"], out["run-id"], out["head-sha"]), (0, "true", "5", SHA_A))
        self.assertEqual(resolve.parse_plan(plan)["builds"]["lin-xrt"]["libs"], "devkit-libs-lin-xrt")
        # Another workflow's run, another commit's, a fork's: refused.
        for bad in (run(path=".github/workflows/evil.yml"), run(head_sha=SHA_B),
                    run(head_repository={"full_name": "fork/FastFlowLM"})):
            with self.subTest(bad=bad):
                rc, out, plan = self.find_build(run_obj=bad, artifacts=arts, jobs=built)
                self.assertEqual((rc, out["ok"], plan), (0, "false", None))
        rc, out, plan = self.find_build(run_obj=run(conclusion="cancelled"), artifacts=arts, jobs=built)
        self.assertEqual((out["ok"], plan), ("false", None))
        self.assertIn("cancelled", out["reason"])
        rc, out, plan = self.find_build(run_obj=run(), artifacts=arts[1:], jobs=built)
        self.assertIn("no portable package", out["reason"])
        # A product-only run: no dev-kit engines or kernels to bench.
        rc, out, plan = self.find_build(run_obj=run(), artifacts=arts[:1],
                                        jobs=[{"name": "devkit-engines", "conclusion": "skipped"}])
        self.assertEqual((out["ok"], plan), ("false", None))
        self.assertIn("no dev-kit engines or kernels", out["reason"])
        # Still running and no time to wait.
        rc, out, plan = self.find_build(run_obj=run(status="in_progress"), artifacts=arts, jobs=built)
        self.assertEqual((out["ok"], plan), ("false", None))

    def test_find_build_earlier_push_run_on_main(self):
        # main moved on (SHA_B, then SHA_A dispatched): SHA_B's push run.
        arts = [{"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"},
                {"id": 3, "name": f"fastflowlm-windows-{SHA_B}"}, {"id": 4, "name": "devkit-xclbins"}]
        built = [{"name": "devkit-engines / Build", "conclusion": "success"}]
        main_run = run(event="push", head_branch="main", head_sha=SHA_B)
        for conclusion in ("success", "failure"):
            with self.subTest(conclusion=conclusion):
                rc, out, plan = self.find_build(run_obj={**main_run, "conclusion": conclusion}, artifacts=arts,
                                                jobs=built, ref="refs/heads/main")
                self.assertEqual((rc, out["ok"], out["run-id"], out["head-sha"]), (0, "true", "5", SHA_B))
                self.assertIn(SHA_B[:10], out["reason"])
                # The plan names the run's commit, not the dispatched one.
                plan = resolve.parse_plan(plan)
                self.assertEqual(plan["head_sha"], SHA_B)
                self.assertEqual(plan["builds"]["win-xrt"]["package"], f"fastflowlm-windows-{SHA_B}")
        # Its own commit's push run on main is fine too.
        rc, out, plan = self.find_build(run_obj={**main_run, "head_sha": SHA_A}, artifacts=arts, jobs=built,
                                        ref="refs/heads/main")
        self.assertEqual((out["ok"], out["head-sha"]), ("true", SHA_A))
        refused = {
            # The same run, dispatched on another branch: exactly this commit only.
            "another branch": dict(run_obj=main_run, ref="refs/heads/feature"),
            # Not an ancestor of the dispatched commit (a later or unrelated one).
            "not an ancestor": dict(run_obj=main_run, ref="refs/heads/main", ancestors=()),
            # Not a push run on main: a pull request's, a branch's push, a dispatch's.
            "pull request": dict(run_obj={**main_run, "event": "pull_request"}, ref="refs/heads/main"),
            "branch push": dict(run_obj={**main_run, "head_branch": "feature"}, ref="refs/heads/main"),
            "dispatch": dict(run_obj={**main_run, "event": "workflow_dispatch"}, ref="refs/heads/main"),
            "fork": dict(run_obj={**main_run, "head_repository": {"full_name": "fork/FastFlowLM"}},
                         ref="refs/heads/main"),
            "other workflow": dict(run_obj={**main_run, "path": ".github/workflows/evil.yml"},
                                   ref="refs/heads/main"),
        }
        for why, kw in refused.items():
            with self.subTest(why=why):
                rc, out, plan = self.find_build(artifacts=arts, jobs=built, **kw)
                self.assertEqual((rc, out["ok"], plan), (0, "false", None))
                self.assertIn("is not this repository's Build and Test run", out["reason"])
        # Still strict about how the run ended and what it holds.
        rc, out, plan = self.find_build(run_obj={**main_run, "conclusion": "cancelled"}, artifacts=arts,
                                        jobs=built, ref="refs/heads/main")
        self.assertEqual((out["ok"], plan), ("false", None))
        # A push run on main that built no dev-kit engines or kernels (a docs
        # or server change: devkit-xclbins-main skipped): its package as built.
        rc, out, plan = self.find_build(run_obj=main_run, artifacts=arts[:1] + arts[2:3], ref="refs/heads/main",
                                        jobs=[{"name": "devkit-engines", "conclusion": "skipped"},
                                              {"name": "devkit-xclbins-main", "conclusion": "skipped"}])
        self.assertEqual((out["ok"], out["head-sha"]), ("true", SHA_B))
        plan = resolve.parse_plan(plan)
        self.assertEqual(plan["xclbins"], "")
        self.assertEqual(plan["builds"]["win-xrt"], {"ok": True, "package": f"fastflowlm-windows-{SHA_B}", "libs": ""})
        self.assertEqual(plan["builds"]["lin-xrt"], {"ok": True, "package": "portable", "libs": ""})
        # Still no package: nothing.
        rc, out, plan = self.find_build(run_obj=main_run, artifacts=arts[3:], ref="refs/heads/main",
                                        jobs=[{"name": "devkit-engines", "conclusion": "skipped"}])
        self.assertEqual((out["ok"], plan), ("false", None))
        self.assertIn("no portable package", out["reason"])
        # Without a run id only a run of exactly this commit is taken.
        rc, out, plan = self.find_build(run_obj=main_run, artifacts=arts, jobs=built, run_id="",
                                        ref="refs/heads/main")
        self.assertEqual((out["ok"], plan), ("false", None))

    def test_is_ancestor(self):
        with tempfile.TemporaryDirectory() as d:
            def git(*args):
                return subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.com",
                                       "-c", "commit.gpgsign=false", *args],
                                      capture_output=True, text=True, check=True).stdout.strip()
            git("init", "-q", "-b", "main")
            git("commit", "-q", "--allow-empty", "-m", "a")
            first = git("rev-parse", "HEAD")
            git("commit", "-q", "--allow-empty", "-m", "b")
            second = git("rev-parse", "HEAD")
            self.assertTrue(resolve.is_ancestor(Path(d), first, second))
            self.assertTrue(resolve.is_ancestor(Path(d), second, second))
            self.assertFalse(resolve.is_ancestor(Path(d), second, first))
            self.assertFalse(resolve.is_ancestor(Path(d), SHA_B, second))

    def plan_cli(self, plan, *extra, changed=False, shared=False, rc=0, baseline=None, shared_since=None):
        """cmd_plan with source_changed stubbed (shared_since: base -> its
        devkit_bench_shared, else shared); its outputs."""
        saved = resolve.source_changed
        calls = []
        since = shared_since or {}
        resolve.source_changed = lambda root, base, head: (calls.append((base, head))
                                                           or (changed, "x", since.get(base, shared)))
        try:
            with tempfile.TemporaryDirectory() as d:
                path, base = os.path.join(d, "plan.json"), os.path.join(d, "baseline.json")
                Path(path).write_text(json.dumps(plan), encoding="utf-8")
                Path(base).write_text(json.dumps(baseline or {"sha": SHA_B}), encoding="utf-8")
                out = os.path.join(d, "out")
                os.environ["GITHUB_OUTPUT"] = out
                try:
                    self.assertEqual(quiet(resolve.main, ["plan", "--plan", path, "--runtimes", "lin-xrt",
                                                          "--baseline", base, *extra]), rc)
                finally:
                    del os.environ["GITHUB_OUTPUT"]
                values = dict(line.split("=", 1) for line in Path(out).read_text(encoding="utf-8").splitlines())
        finally:
            resolve.source_changed = saved
        values["calls"] = calls
        return values

    def test_plan_baseline_gate(self):
        # A dispatch reads the benched commit's maps; SHA_A's are this checkout's here.
        real = resolve.load_maps
        resolve.load_maps = lambda root, ref="": real(root)
        try:
            self.check_plan_baseline_gate()
        finally:
            resolve.load_maps = real

    def check_plan_baseline_gate(self):
        index = resolve.artifact_index([{"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"}])
        plan = resolve.plan_from_artifacts(index, SHA_A, "success")
        nightly = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_A, engines="success",
                                     builds={"lin-xrt": "success"})
        # Nightly: nothing changed since the baseline, the baseline stands.
        v = self.plan_cli(nightly, "--mode", "nightly")
        self.assertEqual((v["bench"], v["calls"]), ("false", [(SHA_B, SHA_A)]))
        self.assertIn("previous baseline stands", v["reason"])
        self.assertEqual(self.plan_cli(nightly, "--mode", "nightly", changed=True)["bench"], "true")
        # The nightly ignores force.
        self.assertEqual(self.plan_cli(nightly, "--mode", "nightly", "--force")["bench"], "false")
        # A dispatch benches by default, and with models even with force off.
        v = self.plan_cli(plan, "--mode", "dispatch")
        self.assertEqual((v["bench"], v["calls"]), ("true", []))
        v = self.plan_cli(plan, "--mode", "dispatch", "--no-force", "--models", "qwen3:0.6b")
        self.assertEqual((v["bench"], v["calls"]), ("true", []))
        self.assertEqual({e["model"] for e in json.loads(v["matrix"])}, {"qwen3:0.6b"})
        # Force off and no models: the nightly rule.
        v = self.plan_cli(plan, "--mode", "dispatch", "--no-force")
        self.assertEqual((v["bench"], v["calls"]), ("false", [(SHA_B, SHA_A)]))
        # Called for a pull request: never the baseline rule.
        v = self.plan_cli(nightly, "--mode", "pr")
        self.assertEqual(v["calls"], [])
        # The dev-kit full refresh: never the baseline rule, every engine.
        v = self.plan_cli(nightly, "--mode", "refresh")
        self.assertEqual((v["bench"], v["calls"]), ("true", []))
        matrix = json.loads(v["matrix"])
        self.assertTrue(matrix)
        self.assertTrue(all(e["families"] for e in matrix))

    def test_plan_cli_pr_models(self):
        # changes.py's selection replaces the families' (qwen3 here).
        plan = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, engines="success", families="qwen3",
                                  builds={"lin-xrt": "success"}, pr_models='["llama3.2:1b"]')
        v = self.plan_cli(plan, "--mode", "pr")
        self.assertEqual([e["model"] for e in json.loads(v["matrix"])], ["llama3.2:1b"])
        plan = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, engines="success", families="qwen3",
                                  builds={"lin-xrt": "success"}, pr_models="[]")
        self.assertEqual(self.plan_cli(plan, "--mode", "pr")["bench"], "false")

    def test_nightly_after_a_shared_change_benches_every_engine_first(self):
        nightly = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_A, engines="success",
                                     builds={"lin-xrt": "success"})
        real = resolve.load_maps
        resolve.load_maps = lambda root, ref="": real(root)
        try:
            v = self.plan_cli(nightly, "--mode", "nightly", changed=True, shared=True)
        finally:
            resolve.load_maps = real
        self.assertEqual(v["bench"], "true")
        self.assertIn("one model of each such engine first", v["reason"])
        catalog, engines, assignment = real(REPO)
        firsts = select_models.engine_firsts(engines, catalog, assignment["models"])
        models = [e["model"] for e in json.loads(v["matrix"])]
        self.assertTrue(set(models) <= set(firsts) or set(firsts) <= set(models), (models, firsts))

    def test_engines_left_out_stay_owed_the_next_night(self):
        # Night 1 (baseline SHA_C, a shared change since): two engine firsts
        # benched at SHA_B. Night 2 (baseline SHA_B, nothing changed since):
        # only the firsts whose numbers are older than the change are benched.
        sha_c = "c" * 40
        nightly = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_A, engines="success",
                                     builds={"lin-xrt": "success"})
        real = resolve.load_maps
        catalog, engines, assignment = real(REPO)
        firsts = select_models.engine_firsts(engines, catalog, assignment["models"])
        done, old = firsts[:2], firsts[2:5]
        entries = {m: {"gsm8k": {"score": 0.5, "sha": SHA_B}} for m in done}
        entries.update({m: {"perf": {"strix": {"rows": [], "sha": sha_c}}} for m in old})
        baseline = {"schema": 1, "sha": SHA_B, "entries": {"lin-xrt": entries}}
        resolve.load_maps = lambda root, ref="": real(root)
        try:
            v = self.plan_cli(nightly, "--mode", "nightly", baseline=baseline,
                              shared_since={SHA_B: False, sha_c: True})
            # Nothing owed (no numbers older than a shared change): the baseline stands.
            w = self.plan_cli(nightly, "--mode", "nightly", baseline=baseline, shared_since={SHA_B: False})
        finally:
            resolve.load_maps = real
        self.assertEqual(v["bench"], "true")
        self.assertEqual({e["model"] for e in json.loads(v["matrix"])}, set(old))
        self.assertIn("still owed", v["reason"])
        self.assertEqual(sorted(set(v["calls"])), [(SHA_B, SHA_A), (sha_c, SHA_A)])
        self.assertEqual(w["bench"], "false")
        self.assertIn("previous baseline stands", w["reason"])

    def test_benched_shas(self):
        sha_c = "c" * 40
        baseline = {"entries": {"lin-xrt": {"m": {"gsm8k": {"sha": SHA_A}, "perf": {"k": {"sha": SHA_B}}}},
                                "lin-hrx": {"m": {"docvqa": {"sha": sha_c}}, "n": {"gsm8k": {"sha": "x"}}},
                                "bad": "garbage"}}
        self.assertEqual(resolve.benched_shas(baseline, "m"), {SHA_A, SHA_B, sha_c})
        self.assertEqual(resolve.benched_shas(baseline, "n"), set())
        self.assertEqual(resolve.benched_shas({}, "m"), set())

    def test_source_changed_reads_the_source_output(self):
        # The nightly keys on devkit_bench_source (any engine or kernel
        # source), not on whether a pull request would bench it.
        script = (BENCH.parent / "ci/changes.py").read_text(encoding="utf-8")
        self.assertIn('"devkit_bench_source"', script)
        self.assertIn('"devkit_bench_shared"', script)
        text = Path(resolve.__file__).read_text(encoding="utf-8")
        self.assertIn('key = "devkit_bench_source" if "devkit_bench_source" in out else "devkit_bench"', text)

    def test_plan_cli_pr(self):
        # Called from Build and Test: this run's artifacts, no index.
        plan = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, engines="success", families="qwen3",
                                  builds={"lin-xrt": "success", "lin-hrx": "failure"})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "plan.json")
            Path(path).write_text(json.dumps(plan), encoding="utf-8")
            out = os.path.join(d, "out")
            os.environ["GITHUB_OUTPUT"] = out
            try:
                self.assertEqual(quiet(resolve.main, ["plan", "--plan", path, "--mode", "pr",
                                                      "--runtimes", "lin-xrt,lin-hrx"]), 0)
            finally:
                del os.environ["GITHUB_OUTPUT"]
            values = dict(line.split("=", 1) for line in Path(out).read_text(encoding="utf-8").splitlines())
        self.assertEqual(values["bench"], "true")
        matrix = json.loads(values["matrix"])
        self.assertTrue(matrix)
        self.assertEqual({e["key"] for e in matrix}, {"lin-xrt"})
        self.assertTrue(all(e["families"] == "qwen3" and e["libs"] == "devkit-libs-lin-xrt" for e in matrix))
        self.assertEqual(values["head-sha"], SHA_A)

    def head_maps_with_new_model(self):
        """The repository's maps plus a model family only the pull request's
        head has: nova:1b, served by a new engine nova_npu."""
        catalog, _, assignment = resolve.load_maps(REPO)
        entry = json.loads(json.dumps(catalog["llama3.2:1b"]))
        entry["name"] = "Nova-1B-NPU2"
        entry.setdefault("details", {})["family"] = "nova"
        catalog["nova:1b"] = entry
        engines = json.loads((REPO / select_models.changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        engines["engines"]["nova_npu"] = {"families": ["nova"], "models": ["nova:1b"], "uses": []}
        return catalog, select_models.changes.DevkitEngines.parse(json.dumps(engines)), assignment

    def test_pr_selects_a_new_model_from_the_heads_maps(self):
        plan = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, engines="success", families="nova",
                                  builds={"lin-xrt": "success"})
        real, refs = resolve.load_maps, []
        head = self.head_maps_with_new_model()

        def stub(root, ref=""):
            refs.append(ref)
            return head if ref == SHA_A else real(root)
        resolve.load_maps = stub
        try:
            # The base's maps do not know nova:1b: the gap this option closes.
            v = self.plan_cli(plan, "--mode", "pr")
            self.assertEqual(refs, [""])
            self.assertNotIn("nova:1b", {e["model"] for e in json.loads(v.get("matrix") or "[]")})
            refs.clear()
            v = self.plan_cli(plan, "--mode", "pr", "--data-from-head")
            self.assertEqual(refs, [SHA_A])
            self.assertEqual(v["bench"], "true")
            self.assertIn("nova:1b", {e["model"] for e in json.loads(v["matrix"])})
        finally:
            resolve.load_maps = real

    def test_dispatch_selects_from_the_benched_runs_maps(self):
        # On main a dispatch may bench an earlier push run (SHA_A) while the
        # checkout is the dispatched commit, whose maps differ: the selection
        # and the engines overlaid are the benched commit's.
        index = resolve.artifact_index([{"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"}])
        plan = resolve.plan_from_artifacts(index, SHA_A, "success")
        real, refs = resolve.load_maps, []
        head = self.head_maps_with_new_model()

        def stub(root, ref=""):
            refs.append(ref)
            return head if ref == SHA_A else real(root)
        resolve.load_maps = stub
        try:
            v = self.plan_cli(plan, "--mode", "dispatch", "--models", "nova:1b")
        finally:
            resolve.load_maps = real
        self.assertEqual(refs, [SHA_A])
        self.assertEqual(v["head-sha"], SHA_A)
        self.assertEqual({e["model"] for e in json.loads(v["matrix"])}, {"nova:1b"})

    def test_dispatch_never_selects_from_another_commits_maps(self):
        index = resolve.artifact_index([{"id": 1, "name": "portable"}, {"id": 2, "name": "devkit-libs-lin-xrt"}])
        plan = resolve.plan_from_artifacts(index, SHA_A, "success")
        real, refs = resolve.load_maps, []

        def stub(root, ref=""):
            refs.append(ref)
            if ref:
                raise OSError("not fetched")
            return real(root)
        resolve.load_maps = stub
        try:
            v = self.plan_cli(plan, "--mode", "dispatch", rc=1)
        finally:
            resolve.load_maps = real
        self.assertEqual(refs, [SHA_A])
        self.assertEqual(v["bench"], "false")
        self.assertIn(SHA_A[:10], v["reason"])

    def test_bench_overlays_the_benched_runs_engines(self):
        # The overlay's engines.json is the benched commit's on a dispatch:
        # resolve reads it with git show and uploads it, and the bench job
        # downloads it. No bench job checks out a computed commit (a checkout
        # of needs.resolve.outputs.head-sha there is what code scanning flags
        # as cache poisoning).
        text = workflow("devkit-bench.yml")
        resolve_job = text.split("\n  resolve:\n", 1)[1].split("\n  npu-gate:\n", 1)[0]
        read = resolve_job.split("- name: Engine map of the benched commit\n", 1)[1].split("\n\n")[0]
        self.assertIn("git show \"${HEAD_SHA}:flm-dev-kit/FLM_DLL/engines.json\"", read)
        self.assertIn("HEAD_SHA: ${{ steps.plan.outputs.head-sha }}", read)
        self.assertIn("name: devkit-bench-engines", resolve_job)
        bench = text.split("\n  bench:\n", 1)[1].split("\n  report:\n", 1)[0]
        download = bench.split("- name: Download the benched commit's engine map\n", 1)[1].split("\n\n")[0]
        self.assertIn("name: devkit-bench-engines", download)
        self.assertIn("if: ${{ !inputs.mode }}", download)
        self.assertNotIn("needs.resolve.outputs.head-sha", bench.replace(
            "head-sha: ${{ needs.resolve.outputs.head-sha }}", ""))
        overlay = bench.split("- name: Overlay\n", 1)[1].split("\n\n")[0]
        self.assertIn("engines: ${{ !inputs.mode && 'bench-run/engines.json' || '' }}", overlay)
        action = (REPO / ".github/actions/devkit-overlay-package/action.yml").read_text(encoding="utf-8")
        self.assertIn('args+=(--engines "${ENGINES}")', action)
        self.assertIn('$cmdArgs += "--engines=$env:ENGINES"', action)

    def test_unreadable_head_maps_fall_back_to_the_base(self):
        plan = resolve.write_plan(head_sha=SHA_A, package_sha=SHA_B, engines="success", families="qwen3",
                                  builds={"lin-xrt": "success"})
        real, refs = resolve.load_maps, []

        def stub(root, ref=""):
            refs.append(ref)
            if ref:
                raise OSError("not fetched")
            return real(root)
        resolve.load_maps = stub
        try:
            v = self.plan_cli(plan, "--mode", "pr", "--data-from-head")
        finally:
            resolve.load_maps = real
        self.assertEqual(refs, [SHA_A, ""])
        self.assertEqual(v["bench"], "true")
        self.assertTrue(json.loads(v["matrix"]))

    def test_read_data_from_a_commit(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            def git(*a):
                return subprocess.run(["git", "-C", d, *a], check=True, capture_output=True,
                                      text=True).stdout.strip()
            git("init", "-q")
            git("config", "user.email", "t@example.com")
            git("config", "user.name", "t")
            Path(d, "data.json").write_text('{"v": 1}', encoding="utf-8")
            git("add", "data.json")
            git("commit", "-qm", "one")
            first = git("rev-parse", "HEAD")
            Path(d, "data.json").write_text('{"v": 2}', encoding="utf-8")
            root = Path(d)
            self.assertEqual(json.loads(resolve.read_data(root, "data.json")), {"v": 2})
            self.assertEqual(json.loads(resolve.read_data(root, "data.json", first)), {"v": 1})
            with self.assertRaises(OSError):
                resolve.read_data(root, "data.json", "not-a-sha")
            with self.assertRaises(OSError):
                resolve.read_data(root, "data.json", "c" * 40)
            with self.assertRaises(OSError):
                resolve.read_data(root, "missing.json", first)

    def test_workflows_pass_the_selection(self):
        bench, build = workflow("devkit-bench.yml"), workflow("build-and-test.yml")
        # Passed only to a base whose resolve.py knows the option.
        self.assertIn("grep -q -- '--pr-models' .github/script/devkit-bench/resolve.py", bench)
        self.assertIn("PR_MODELS: ${{ inputs.pr-models }}", bench)
        # A Test models line's picks instead (changes test-models-bench), and
        # no bench without one (test_models_line.py).
        self.assertIn("pr-models: ${{ github.event_name == 'pull_request' "
                      "&& (needs.changes.outputs.test-models-bench || needs.changes.outputs.devkit-bench-models) "
                      "|| '' }}", build)
        self.assertIn("&& (needs.changes.outputs.test-models-list == '' || needs.changes.outputs.test-models-bench "
                      "!= '')\n", build)
        self.assertIn("devkit-bench-models: ${{ steps.detect.outputs.devkit-bench-models }}", build)
        # A new catalog tag alone stages nothing and still benches (once re-enabled:
        # the benches are off in Build and Test for now, `&& false`).
        self.assertIn("&& (needs.devkit-stage.outputs.staged == 'true' "
                      "|| needs.changes.outputs.devkit-stage != 'true')))\n      && false }}", build)
        action = (REPO / ".github/actions/detect-changes/action.yml").read_text(encoding="utf-8")
        self.assertIn("value: ${{ steps.changes.outputs.devkit_bench_models }}", action)

    def test_workflow_selects_from_the_head_only_on_a_pr(self):
        text = workflow("devkit-bench.yml")
        self.assertIn("[ \"${MODE}\" = pr ] && grep -q -- '--data-from-head'", text)
        self.assertIn("args+=(--data-from-head)", text)

    def plan(self, **kw):
        p = {"schema": 1, "bench": "true", "head_sha": SHA_A, "families": "qwen3",
             "xclbin_models": '["gemma3:4b"]', "bench_models": '["gemma3:4b"]', "xclbins": "devkit-xclbins",
             "builds": {"lin-xrt": {"ok": "true", "package": "portable", "libs": "devkit-libs-lin-xrt"},
                        "lin-hrx": {"ok": "false", "package": "HRX-portable", "libs": ""}}}
        p.update(kw)
        return p

    def test_parse_plan(self):
        p = resolve.parse_plan(self.plan())
        self.assertTrue(p["bench"])
        self.assertEqual(p["xclbin_models"], ["gemma3:4b"])
        for bad in ({"schema": 2}, {"head_sha": "x"}, {"families": "a b"}, {"xclbin_models": '["$(x)"]'},
                    {"builds": {"lin-arm": {}}}, {"xclbins": "../x"},
                    {"builds": {"lin-xrt": {"ok": True, "package": "a/b", "libs": ""}}}):
            with self.subTest(bad=bad):
                with self.assertRaises(resolve.PlanError):
                    resolve.parse_plan(self.plan(**bad))

    def test_build_matrix(self):
        p = resolve.parse_plan(self.plan())
        index = {"portable": {"expired": False}, "devkit-libs-lin-xrt": {"expired": False},
                 "devkit-xclbins": {"expired": False}}
        models = [{"model": "qwen3:0.6b", "vlm": False}]
        entries, notes = resolve.build_matrix(p, index, ["lin-xrt", "lin-hrx", "win-xrt"], models,
                                              {"qwen3", "llama3"}, overlay_all=False)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["families"], "qwen3")
        self.assertEqual(entries[0]["safe"], "qwen3_0.6b")
        self.assertEqual(len(notes), 2)
        entries, _ = resolve.build_matrix(p, index, ["lin-xrt"], models, {"qwen3", "llama3"}, overlay_all=True)
        self.assertEqual(entries[0]["families"], "llama3,qwen3")
        index["devkit-xclbins"]["expired"] = True
        entries, notes = resolve.build_matrix(p, index, ["lin-xrt"], models, set(), overlay_all=False)
        self.assertEqual(entries, [])
        self.assertIn("expired", notes[0])


class DocVqa(unittest.TestCase):
    def test_pinned(self):
        self.assertRegex(docvqa_fetch.REVISION, r"^[0-9a-f]{40}$")
        self.assertIn(f"/resolve/{docvqa_fetch.REVISION}/", docvqa_fetch.shard_url())
        self.assertEqual(docvqa_fetch.sample([str(i) for i in range(10)], 3),
                         docvqa_fetch.sample([str(i) for i in range(10)], 3))

    def test_verify(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f")
            Path(path).write_bytes(b"abc")
            self.assertIn("bytes", docvqa_fetch.verify(path, sha256="0" * 64, size=4))
            self.assertIn("SHA-256", docvqa_fetch.verify(path, sha256="0" * 64, size=3))
            self.assertEqual(docvqa_fetch.verify(
                path, sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", size=3), "")


def workflow(name: str) -> str:
    return (REPO / ".github/workflows" / name).read_text(encoding="utf-8")


class Workflows(unittest.TestCase):
    """The comment workflow runs with a write token on artifacts a fork can
    write: hold it to its invariants (devkit_check.py checks them too)."""

    def test_comment_workflow_invariants(self):
        import devkit_check
        errors: list = []
        devkit_check.check_bench_workflows(REPO, errors)
        self.assertEqual(errors, [])

    def test_bench_job_runs_in_every_called_mode(self):
        # Called, npu-gate here is skipped and Build and Test's gate holds the
        # run, so the bench job must let every called mode through: the full
        # refresh's benches were skipped when 'refresh' was missing.
        text = workflow("devkit-bench.yml")
        bench = text[text.index("\n  bench:\n"):]
        cond = bench[:bench.index("runs-on:")]
        for mode in ("pr", "nightly", "refresh"):
            self.assertIn(f"inputs.mode == '{mode}'", cond)

    def test_check_catches_violations(self):
        import devkit_check
        bench, comment, build = (workflow("devkit-bench.yml"), workflow("devkit-bench-comment.yml"),
                                 workflow("build-and-test.yml"))
        caller = "    uses: ./.github/workflows/devkit-bench.yml\n"
        # devkit-bench (pull requests, the full refresh) and devkit-bench-nightly.
        self.assertEqual(build.count(caller), 2)
        nightly_if = "    if: ${{ github.event_name == 'schedule' && "
        self.assertEqual(build.count(nightly_if), 1)
        cases = {
            "renamed": (bench, comment, build.replace("name: Build and Test\n", "name: Build and Tests\n", 1)),
            "write": (bench, comment.replace("  actions: read\n", "  actions: read\n  contents: write\n", 1), build),
            "job perms": (bench, comment.replace("    runs-on: ubuntu-latest", "    permissions: {}\n"
                                                 "    runs-on: ubuntu-latest", 1), build),
            "checkout": (bench, comment + "      - uses: actions/checkout@" + "0" * 40 + "\n", build),
            "path": (bench, comment.replace("github.event.workflow_run.path == '.github/workflows/build-and-test.yml'",
                                            "true", 1), build),
            "inline": (bench, comment.replace('echo "number=$(jq', 'echo "${{ github.event.workflow_run.head_branch }}"\n'
                                              '          echo "number=$(jq', 1), build),
            "bench write": (bench.replace("  actions: read\n", "  actions: read\n  pull-requests: write\n", 1),
                            comment, build),
            "bench inline input": (bench.replace('--engines "${ENGINES}"', '--engines "${{ inputs.engines }}"', 1),
                                   comment, build),
            "not called": (bench, comment, build.replace(caller, "    uses: ./.github/workflows/other.yml\n")),
            "nightly on every event": (bench, comment, build.replace(nightly_if, "    if: ${{ ", 1)),
            "renamed caller": (bench, comment, build.replace("  devkit-bench-nightly:\n", "  devkit-bench-night:\n", 1)),
            "caller secrets": (bench, comment, build.replace(caller, caller + "    secrets: inherit\n", 1)),
            "caller perms": (bench, comment, build.replace(
                "      actions: read\n" + caller, "      actions: read\n      pull-requests: write\n" + caller, 1)),
        }
        for name, (b, c, w) in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                self.assertTrue(b != bench or c != comment or w != build, name)
                (Path(d) / ".github/workflows").mkdir(parents=True)
                (Path(d) / devkit_check.BENCH_WORKFLOW).write_text(b, encoding="utf-8")
                (Path(d) / devkit_check.BENCH_COMMENT_WORKFLOW).write_text(c, encoding="utf-8")
                (Path(d) / devkit_check.BUILD_WORKFLOW).write_text(w, encoding="utf-8")
                errors: list = []
                devkit_check.check_bench_workflows(Path(d), errors)
                self.assertTrue(errors, name)

    def test_build_and_test_calls_the_bench(self):
        build = workflow("build-and-test.yml")
        # The summary no longer hands a plan to another run.
        self.assertNotIn("devkit-bench-plan", build)
        self.assertIn("      - devkit-bench\n", build)
        # Nightly, the bench does not wait for the full-tier product tests.
        jobs = __import__("devkit_check")._jobs(build)
        nightly = "\n".join(jobs["devkit-bench-nightly"])
        self.assertNotIn("- test-", nightly)
        self.assertIn("mode: nightly", nightly)
        # A pull request's bench does not wait for the product tests either: it
        # reads the packages, and waiting cost the whole test time (#1470).
        pr_bench = "\n".join(jobs["devkit-bench"]) + "\n"
        self.assertNotIn("- test-", pr_bench)
        self.assertIn("      - devkit-stage\n", pr_bench)
        self.assertIn("      - build-win-hrx\n", pr_bench)
        self.assertNotIn("devkit-bench-plan", workflow("devkit-bench.yml"))
        # Called and dispatched only: Build and Test's own triggers run it.
        on = "\n".join(__import__("devkit_check")._top_block(workflow("devkit-bench.yml"), "on"))
        self.assertNotRegex(on, r"(?m)^  (pull_request|schedule|push):")

    def test_only_the_hard_gate_fails_summary(self):
        bench, build = workflow("devkit-bench.yml"), workflow("build-and-test.yml")
        self.assertIn("value: ${{ jobs.report.outputs.hard-gate }}", bench)
        self.assertIn("hard-gate: ${{ steps.report.outputs.hard-gate }}", bench)
        self.assertIn('--outputs "${GITHUB_OUTPUT}"', bench)
        self.assertIn("DEVKIT_BENCH_GATE: ${{ needs.devkit-bench.outputs.hard-gate }}", build)
        self.assertNotRegex(build, r'case "\$\{DEVKIT_BENCH\}".*rc=1')
        # A rerun of report replaces its uploads rather than failing on them.
        for step in ("Upload the summary", "Upload the baseline"):
            block = bench.split(f"- name: {step}\n", 1)[1].split("\n\n")[0]
            self.assertIn("overwrite: true", block, step)

    def test_dispatch_ancestor_check_has_the_history(self):
        # find-build on main checks ancestry in the resolve job's checkout.
        job = workflow("devkit-bench.yml").split("\n  resolve:\n", 1)[1].split("\n  npu-gate:\n", 1)[0]
        self.assertIn('--ref "${GITHUB_REF}"', job)
        checkout = job.split("- name: Checkout\n", 1)[1].split("\n\n")[0]
        self.assertIn("fetch-depth: 0", checkout)

    def test_bench_workflow_has_no_secrets_or_writes(self):
        text = workflow("devkit-bench.yml")
        self.assertNotIn("secrets.", text)
        self.assertNotRegex(text, r"(?m)^\s+(contents|pull-requests|issues|packages): write")
        self.assertNotIn("GITHUB_ENV", text)
        for line in text.splitlines():
            if "uses:" in line and "./" not in line:
                self.assertRegex(line, r"@[0-9a-f]{40}", line)


if __name__ == "__main__":
    unittest.main()
