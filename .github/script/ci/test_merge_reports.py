"""Tests for merge_reports.py: python3 .github/script/ci/test_merge_reports.py

Build and Test's summary job runs merge_reports.py on every run, before its
Verdict step (what release.yml waits for), so a crash there blocks a release.
A change to it alone runs no NPU test (changes.py), so these tests are what
checks it: the formatting, and the reports as the npu_test harness writes
them (Context.write_report)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import merge_reports  # noqa: E402
from npu_test.harness import FAIL, PASS, SKIP, WARN, Context, Result  # noqa: E402


def report(label="Linux XRT", suites=("chat",), results=(), seconds=60.0, tier="pr", version="1.0.0") -> dict:
    return {"label": label, "tier": tier, "flm_version": version, "suites": list(suites), "seconds": seconds,
            "counts": {}, "results": [dict({"model": "", "detail": "", "seconds": 0.0, "data": {}}, **r)
                                      for r in results]}


def res(suite, status, case="c", model="m:1b", detail="") -> dict:
    return {"suite": suite, "case": case, "status": status, "model": model, "detail": detail}


class Merge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        # Build and Test's own CI_MQ_LIVE would decide whether budgets are checked.
        env = mock.patch.dict(os.environ, {"CI_MQ_LIVE": ""})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name: str, data) -> None:
        path = self.dir / name / "results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")

    def run_merge(self, *extra: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = merge_reports.main([str(self.dir), *extra])
        return rc, out.getvalue(), err.getvalue()

    def table(self, text: str) -> list[list[str]]:
        rows = [l for l in text.splitlines() if l.startswith("| ") and not l.startswith("| Package | Suite")]
        return [[c.strip() for c in l.strip().strip("|").split("|")] for l in rows]

    def test_no_reports(self):
        for setup in (lambda: None, lambda: self.put("npu-test-x", "{not json")):
            with self.subTest():
                setup()
                rc, text, _ = self.run_merge()
                self.assertEqual(rc, 0)
                self.assertIn("## NPU tests", text)
                self.assertIn("No test reports were uploaded", text)
        # A missing directory too: the download step found no artifact.
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(merge_reports.main([str(self.dir / "absent")]), 0)
        self.assertIn("No test reports were uploaded", out.getvalue())

    def test_columns_are_the_union_of_suites(self):
        self.put("a", report("A", ["chat", "api"], [res("chat", PASS), res("api", PASS)]))
        self.put("b", report("B", ["chat", "asr"], [res("chat", PASS), res("asr", PASS)]))
        _, text, _ = self.run_merge()
        rows = self.table(text)
        self.assertEqual(rows[0], ["Package", "Tier", "flm", "api", "asr", "chat", "Time"])
        a, b = rows[1], rows[2]
        self.assertEqual((a[0], a[3:6]), ("A", ["✅", "", "✅"]))
        self.assertEqual((b[0], b[3:6]), ("B", ["", "✅", "✅"]))

    def test_cell_states(self):
        self.put("a", report("A", ["chat", "api", "asr", "decision", "serving"], [
            res("chat", FAIL), res("chat", FAIL), res("chat", PASS),
            res("api", WARN), res("api", PASS),
            res("asr", PASS),
            res("serving", SKIP)]))
        _, text, _ = self.run_merge()
        row = self.table(text)[1]
        cells = dict(zip(["api", "asr", "chat", "decision", "serving"], row[3:8]))
        self.assertEqual(cells, {"chat": "❌ 2", "api": "⚠️", "asr": "✅", "decision": "–", "serving": "✅"})

    def test_time(self):
        self.put("a", report("A", seconds=89.9))
        self.put("b", report("B", seconds=29))
        _, text, _ = self.run_merge()
        self.assertEqual([r[-1] for r in self.table(text)[1:]], ["1 min", "0 min"])

    def test_failure_details(self):
        self.put("a", report("A", ["chat"], [res("chat", FAIL, detail="a|b\nc"),
                                             res("chat", FAIL, case="long", detail="x" * 300)]))
        _, text, _ = self.run_merge()
        self.assertIn("<details><summary>Failed cases</summary>", text)
        self.assertIn("| A | chat | c | m:1b | a\\|b c |", text)
        self.assertIn("| A | chat | long | m:1b | " + "x" * 200 + " |", text)

    def test_failures_are_capped(self):
        for n, more in ((0, None), (200, None), (201, "| | | | | 1 more not shown |")):
            with self.subTest(n=n):
                self.put("a", report("A", ["chat"], [res("chat", FAIL, case=f"c{i}") for i in range(n)]
                                     + [res("chat", PASS)]))
                _, text, _ = self.run_merge()
                self.assertEqual("<details>" in text, n > 0)
                self.assertEqual(text.count("| A | chat | c"), min(n, 200))
                if more:
                    self.assertIn(more, text)
                else:
                    self.assertNotIn("more not shown", text)

    def test_unreadable_report_is_skipped(self):
        self.put("a", report("A", ["chat"], [res("chat", PASS)]))
        self.put("b", "{broken")
        rc, text, err = self.run_merge()
        self.assertEqual(rc, 0)
        self.assertIn("skipping", err)
        self.assertEqual([r[0] for r in self.table(text)[1:]], ["A"])

    def test_output_file(self):
        self.put("a", report("A"))
        out = self.dir / "summary.md"
        _, text, _ = self.run_merge("--output", str(out))
        # print() adds one newline after the text written to the file.
        self.assertEqual(out.read_text(encoding="utf-8") + "\n", text)

    def test_reports_the_harness_writes(self):
        # The contract: merge_reports reads what Context.write_report writes.
        for i, (label, suites, results) in enumerate((
                ("Linux XRT portable", ["chat", "api"],
                 [Result("chat", "basic", PASS, "qwen3:0.6b", seconds=1.5),
                  Result("api", "tools", FAIL, "qwen3:0.6b", "HTTP 500: k_proj_run failed | timeout"),
                  Result("api", "shape", WARN, "qwen3:0.6b", "slow")]),
                ("Windows HRX", ["chat", "asr"],
                 [Result("chat", "basic", PASS, "gemma3:1b"), Result("asr", "wav", SKIP, "whisper-v3:turbo")])), 1):
            ctx = Context(flm_bin="flm", label=label, tier="pr", plan=None,
                          out_dir=self.dir / f"npu-test-{i}", request_timeout=1.0)
            with contextlib.redirect_stdout(io.StringIO()):
                for r in results:
                    ctx.record(r)
            ctx.version = "1.2.3"
            ctx.write_report(suites, 125.0)
        rc, text, err = self.run_merge()
        self.assertEqual((rc, err), (0, ""))
        rows = self.table(text)
        self.assertEqual(rows[0], ["Package", "Tier", "flm", "api", "asr", "chat", "Time"])
        self.assertEqual(rows[1], ["Linux XRT portable", "pr", "1.2.3", "❌ 1", "", "✅", "2 min"])
        self.assertEqual(rows[2], ["Windows HRX", "pr", "1.2.3", "", "✅", "✅", "2 min"])
        self.assertIn("| Linux XRT portable | api | tools | qwen3:0.6b | HTTP 500: k_proj_run failed \\| timeout |",
                      text)


class Budgets(unittest.TestCase):
    """The suite time budgets of .github/ci/budgets.yml: a warning, never a failure."""

    setUp, tearDown, put, run_merge, table = (Merge.setUp, Merge.tearDown, Merge.put, Merge.run_merge,
                                              Merge.table)

    def timed(self, suite, *seconds, model="m:1b") -> list:
        return [dict(res(suite, PASS, case=f"c{i}", model=model), seconds=s) for i, s in enumerate(seconds)]

    def run_merge(self, *extra: str) -> tuple[int, str, str]:
        return Merge.run_merge(self, "--check-budgets", *extra)

    def test_checked_only_once_the_merge_queue_is_live(self):
        self.put("a", report("A", ["chat"], self.timed("chat", 900)))
        for live, checked in (("", False), ("false", False), ("true", True)):
            with self.subTest(live=live), mock.patch.dict(os.environ, {"CI_MQ_LIVE": live}):
                rc, text, err = Merge.run_merge(self)
                self.assertEqual(rc, 0)
                self.assertEqual("### Suite time budgets" in text, checked)
                self.assertEqual("::warning" in err, checked)

    def test_a_scripts_own_cases_are_not_counted_twice(self):
        """api records run_all.py's lines (no tier) inside openai_api_test's time."""
        api = [dict(res("api", PASS, case="load"), seconds=2, tier="core"),
               dict(res("api", PASS, case="openai_api_test"), seconds=80, tier="core"),
               dict(res("api", PASS, case="test_x.case_a"), seconds=40),
               dict(res("api", PASS, case="test_x.case_b"), seconds=40),
               dict(res("api", PASS, case="openai_usage"), seconds=3, tier="core")]
        self.put("a", report("A", ["api"], api))
        _, text, _ = self.run_merge()
        self.assertIn("| A | api | 85 s per model (1 models) | 90 s | 94% near |", text)

    def test_left_out_cases(self):
        """asr_chat's chat-audio is recorded under asr; the asr budget is whisper's."""
        asr = [dict(res("asr", PASS, case="wer"), seconds=50, tier="core"),
               dict(res("asr", PASS, case="chat-audio", model="g:4b"), seconds=300, tier="variant")]
        self.put("a", report("A", ["asr"], asr))
        _, text, err = self.run_merge()
        self.assertNotIn("budget", text)
        self.assertEqual(err, "")

    def test_the_budgets_file(self):
        budgets = merge_reports.load_budgets(merge_reports.BUDGETS)
        self.assertEqual(budgets["warn_at"], 0.9)
        self.assertEqual(budgets["suites"], {"chat": {"seconds": 150},
                                             "asr": {"seconds": 120, "leave_out": "chat-audio"},
                                             "api": {"seconds_per_model": 90}})
        self.assertEqual(budgets["shards"], {"api-one-variant": 180, "win-xrt-os-sensitive": 75})
        self.assertIsNone(budgets["shard_max"])

    def test_parser(self):
        path = self.dir / "b.yml"
        path.write_text("# c\nwarn_at: 0.5  # half\nsuites:\n  chat:\n    seconds: 10\n"
                        "  api:\n    seconds_per_model: 2.5\nother: text\nnone: null\n", encoding="utf-8")
        self.assertEqual(merge_reports.load_budgets(path),
                         {"warn_at": 0.5, "suites": {"chat": {"seconds": 10}, "api": {"seconds_per_model": 2.5}},
                          "other": "text", "none": None})
        path.write_text("suites:\n  - chat\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            merge_reports.load_budgets(path)

    def test_warns_at_90_percent_and_over(self):
        self.put("a", report("A", ["chat", "asr"], self.timed("chat", 100, 35) + self.timed("asr", 100)))
        self.put("b", report("B", ["chat"], self.timed("chat", 200)))
        rc, text, err = self.run_merge()
        self.assertEqual(rc, 0)
        self.assertIn("### Suite time budgets", text)
        self.assertIn("| A | chat | 135 s | 150 s | 90% near |", text)
        self.assertIn("| B | chat | 200 s | 150 s | 133% ⚠️ over |", text)
        self.assertNotIn("| A | asr |", text)  # 83%
        self.assertEqual(err.count("::warning title=NPU time budget::"), 2)

    def test_per_model_and_tier(self):
        api = self.timed("api", 80, 20, model="a:1b") + self.timed("api", 50, model="b:1b")
        self.put("a", report("A", ["api"], api))  # 150 s over 2 models: 75 s, 83%
        self.put("b", report("B", ["api"], self.timed("api", 85, model="a:1b")))  # 94%
        self.put("c", report("C", ["chat"], self.timed("chat", 900), tier="full"))
        _, text, err = self.run_merge()
        self.assertIn("| B | api | 85 s per model (1 models) | 90 s | 94% near |", text)
        self.assertNotIn("| A | api", text)
        self.assertNotIn("| C |", text.split("### Suite time budgets")[1])
        self.assertEqual(err.count("::warning"), 1)

    def test_nothing_near_budget_adds_nothing(self):
        self.put("a", report("A", ["chat"], self.timed("chat", 10)))
        _, text, err = self.run_merge()
        self.assertNotIn("budget", text)
        self.assertEqual(err, "")

    def test_a_broken_or_missing_file_does_not_cost_the_summary(self):
        self.put("a", report("A", ["chat"], self.timed("chat", 900)))
        broken = self.dir / "broken.yml"
        broken.write_text("suites: [chat]\nnot yaml we read\n", encoding="utf-8")
        rc, text, err = self.run_merge("--budgets", str(broken))
        self.assertEqual(rc, 0)
        self.assertIn("cannot read broken.yml", err)
        self.assertEqual(self.table(text)[1][0], "A")
        rc, text, err = self.run_merge("--budgets", str(self.dir / "absent.yml"))
        self.assertEqual((rc, err), (0, ""))


class Pressure(unittest.TestCase):
    """The pressure suite's Windows vs Linux comparison: a warning, never a failure."""

    setUp, tearDown, put, run_merge = Merge.setUp, Merge.tearDown, Merge.put, Merge.run_merge

    def readings(self, os_, cpu="AMD Ryzen AI 7 350", runtime="xrt", texts=None, model="gemma4-it:e2b",
                 **perf) -> list:
        """A model's pressure cases as one job records them; texts=None
        leaves the texts out, as answers alone are always there."""
        where = {"os": os_, "cpu": cpu, "runtime": runtime}
        perf = {"ttft_s": 0.5, "decode_tps": 20.0, "prefill_tps": 1000.0, **perf}
        texts = texts or {"gsm": "So 72 clips.", "code": "def fib(n):"}
        reference = dict(where, answers={k: v[::-1] for k, v in texts.items()}, texts=texts)
        return [dict(res("pressure", PASS, case="reference", model=model), data=reference),
                dict(res("pressure", PASS, case="perf", model=model), data=dict(where, **perf)),
                dict(res("pressure", PASS, case="hammer", model=model), data={"counts": {}})]

    def put_pair(self, lin: dict | None = None, win: dict | None = None) -> None:
        self.put("lin", report("Linux XRT portable chat", ["pressure"], self.readings("linux", **(lin or {}))))
        self.put("win", report("Windows XRT chat", ["pressure"], self.readings("windows", **(win or {}))))

    def section(self, text: str) -> str:
        return text.split("### Pressure: Windows vs Linux", 1)[1]

    def test_alike_is_a_tick(self):
        self.put_pair(win={"decode_tps": 18.0})
        rc, text, err = self.run_merge()
        self.assertEqual((rc, err), (0, ""))
        row = self.section(text).splitlines()[6]
        self.assertTrue(row.startswith("| gemma4-it:e2b | xrt | ✅ | answers match; TTFT 0.5 vs 0.5; "
                                       "decode 20 vs 18 (Windows 11% worse)"), row)

    def test_a_gap_over_25_percent_on_one_machine_kind_warns(self):
        self.put_pair(win={"ttft_s": 0.7, "prefill_tps": 700.0})
        rc, text, err = self.run_merge()
        self.assertEqual(rc, 0)
        self.assertIn("| ⚠️ | TTFT 0.5 vs 0.7 (Windows 40% worse); prefill 1000 vs 700 (Windows 43% worse); "
                      "answers match", self.section(text))
        self.assertIn("::warning title=Pressure Windows vs Linux::gemma4-it:e2b (xrt): TTFT", err)

    def test_answers_apart_from_the_start_warn(self):
        self.put_pair(win={"texts": {"gsm": "So 72 clips.", "code": "```python\ndef fib(n):"}})
        _, text, err = self.run_merge()
        self.assertIn("| ⚠️ | greedy answers start apart: code at 0 of 21;", self.section(text))
        self.assertIn("greedy answers start apart: code at 0 of 21", err)

    def test_answers_parting_later_are_listed(self):
        """Linux's and Windows's numerics differ: a near tie goes either way."""
        self.put_pair(lin={"texts": {"gsm": "So 72 clips.", "code": "def fib(n):\n    a, b = 0, 1"}},
                      win={"texts": {"gsm": "So 72 clips.", "code": "def fib(n):\n    a = 0"}})
        _, text, err = self.run_merge()
        self.assertEqual(err, "")
        self.assertIn("| ✅ | greedy answers part (numerics): code at 17 of 27;", self.section(text))

    def test_answers_without_their_texts_warn(self):
        lin, win = self.readings("linux"), self.readings("windows")
        for case in lin[:1] + win[:1]:
            del case["data"]["texts"]
        win[0]["data"]["answers"]["code"] = "other"
        self.put("lin", report("Linux XRT portable chat", ["pressure"], lin))
        self.put("win", report("Windows XRT chat", ["pressure"], win))
        _, text, err = self.run_merge()
        self.assertIn("| ⚠️ | greedy answers start apart: code;", self.section(text))

    def test_different_machines_are_not_compared(self):
        self.put_pair(win={"cpu": "AMD Ryzen AI 9 HX 370", "decode_tps": 10.0})
        _, text, err = self.run_merge()
        self.assertEqual(err, "")
        section = self.section(text)
        self.assertIn("| ✅ | answers match;", section)
        self.assertIn("decode 20 vs 10 (Windows 100% worse)", section)
        self.assertIn("perf not compared: different machines (AMD Ryzen AI 7 350 vs AMD Ryzen AI 9 HX 370)",
                      section)

    def test_pairs_by_model_and_runtime(self):
        self.put("lin", report("Linux HRX portable chat", ["pressure"], self.readings("linux", runtime="hrx")))
        self.put("win", report("Windows XRT chat", ["pressure"], self.readings("windows", decode_tps=1.0)))
        _, text, err = self.run_merge()
        self.assertNotIn("### Pressure", text)
        self.assertEqual(err, "")

    def test_the_first_report_per_os_counts(self):
        self.put_pair()
        self.put("win2", report("Windows XRT chat 2", ["pressure"], self.readings("windows", decode_tps=1.0)))
        _, text, err = self.run_merge()
        self.assertEqual(err, "")
        self.assertEqual(len(merge_reports.pressure_rows(
            [json.loads(p.read_text()) for p in sorted(self.dir.glob("*/results.json"))])), 1)

    def test_a_suite_without_readings_adds_nothing(self):
        self.put("lin", report("Linux XRT", ["pressure"], [res("pressure", WARN, case="not-hammered")]))
        _, text, err = self.run_merge()
        self.assertNotIn("### Pressure", text)
        self.assertEqual(err, "")


if __name__ == "__main__":
    unittest.main()
