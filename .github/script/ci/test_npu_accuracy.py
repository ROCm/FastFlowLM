"""Tests for npu_test's opt-in accuracy suite: python3 .github/script/ci/test_npu_accuracy.py

Checks that accuracy stays out of --suites all, that it scores the same
chat models as the bench suite, the run_acc.py command it builds (with the
per-model context cap), that a failed or hung run is a warning, and the
summary table. Most tests stub the run; one runs the real run_acc.py (and
gsm8k_run.py, gsm8k_score.py) against a fake flm that serves canned
answers, so no NPU is needed."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "devkit-bench"))
import run_acc  # noqa: E402
from npu_test import bench  # noqa: E402
from npu_test import run as npu_run  # noqa: E402
from npu_test.harness import PASS, SKIP, WARN, Context  # noqa: E402
from npu_test.plan import Model, Plan  # noqa: E402
from npu_test.server import ServerError  # noqa: E402
from npu_test.suites import OPT_IN, ORDER, SUITES  # noqa: E402
from npu_test.suites import accuracy  # noqa: E402

BIG = "qwen3.6-moe:35b-a3b"


def npu3_catalog() -> dict[str, Model]:
    """What flm lists on an npu3 machine: three chat models."""
    models = [
        Model(BIG, family="qwen3.6-moe", size=20e9, installed=True),
        Model("qwen3.5:4b", family="qwen3.5", size=3e9, installed=True),
        Model("qwen3.5:2b", family="qwen3.5", size=1.5e9, installed=False),
    ]
    return {m.id: m for m in models}


def mixed_catalog() -> dict[str, Model]:
    """NPU chat models, an NPU embedding model and a GPU chat model."""
    models = [
        Model("qwen3:0.6b", family="qwen3", size=1e9, installed=True),
        Model("llama3.2:1b", family="llama3.2", size=2e9, installed=True),
        Model("embed-gemma:300m", family="embed-gemma", size=0.6e9, installed=True),
        Model("small-oga-hipep:4b", family="gemma3", size=4e9, backend="oga-hipep", installed=True),
    ]
    return {m.id: m for m in models}


class OptIn(unittest.TestCase):
    def test_accuracy_is_not_in_all(self):
        self.assertNotIn("accuracy", ORDER)
        self.assertIn("accuracy", OPT_IN)
        self.assertIs(SUITES["accuracy"], accuracy)
        self.assertEqual(npu_run.suite_names("all"), (ORDER, []))

    def test_all_is_unchanged(self):
        self.assertEqual(ORDER, ["chat", "serving", "prefix_cache", "api", "embedding", "rerank",
                                 "decision", "asr", "shutdown"])

    def test_runs_last_and_after_bench(self):
        self.assertEqual(npu_run.suite_names("accuracy,chat,bench"),
                         (["chat", "bench", "accuracy"], []))
        self.assertEqual(npu_run.suite_names("bench,accuracy"), (["bench", "accuracy"], []))
        self.assertEqual(npu_run.suite_names("accuracy"), (["accuracy"], []))

    def test_options_default(self):
        args = npu_run.parse_args(["--label", "x"])
        self.assertEqual((args.accuracy_n, args.accuracy_budget_minutes), (50, 50.0))
        args = npu_run.parse_args(["--label", "x", "--accuracy-n", "10",
                                   "--accuracy-budget-minutes", "20"])
        self.assertEqual((args.accuracy_n, args.accuracy_budget_minutes), (10, 20.0))

    def test_same_settings_as_the_devkit_bench(self):
        # .github/actions/devkit-bench-acc: n 50, max-unanswered 5.
        self.assertEqual((accuracy.N, accuracy.MAX_UNANSWERED), (50, 5))
        self.assertTrue(accuracy.RUN_ACC.is_file())


class ModelSelection(unittest.TestCase):
    def test_plans_the_chat_models_so_they_are_pulled(self):
        plan = Plan(mixed_catalog(), "full", [])
        self.assertEqual(plan.planned(["accuracy"]), plan.planned(["bench"]))
        self.assertEqual(sorted(plan.planned(["accuracy"])), ["llama3.2:1b", "qwen3:0.6b"])

    def test_npu3_catalog_pulls_the_missing_one(self):
        plan = Plan(npu3_catalog(), "full", [])
        self.assertEqual(len(plan.planned(["accuracy"])), 3)
        self.assertEqual(plan.missing(["accuracy"]), ["qwen3.5:2b"])

    def test_command(self):
        cmd = accuracy.command("m:1b", "/x/flm", Path("/out/m"), 50, 50.0, 0)
        self.assertEqual(cmd[:2], [sys.executable, str(accuracy.RUN_ACC)])
        self.assertEqual(cmd[2:], ["--bench", "gsm8k", "--flm-bin", "/x/flm", "--model", "m:1b",
                                   "--out-dir", str(Path("/out/m")), "--n", "50",
                                   "--max-unanswered", "5", "--time-budget-s", "3000"])
        cmd = accuracy.command(BIG, "/x/flm", Path("/out/m"), 50, 50.0, 4096)
        self.assertEqual(cmd[-2:], ["--ctx-len", "4096"])


class RunAccCtxLen(unittest.TestCase):
    """run_acc.py passes --ctx-len to flm serve as -c."""

    def serve_args(self, extra: list[str]) -> list[str]:
        seen = []

        class FakeServer:
            def __init__(self, flm_bin, *, name, log_dir, args, ready_timeout):
                seen.extend(args)

            def start(self):
                raise ServerError("no NPU here")

            def stop(self):
                pass

            def log_tail(self, lines):
                return ""

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run_acc, "FlmServer", FakeServer), \
                mock.patch.dict(os.environ), mock.patch("builtins.print"):
            code = run_acc.main(["--bench", "gsm8k", "--flm-bin", "flm", "--model", "m:1b",
                                 "--out-dir", tmp, *extra])
            summary = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((code, summary["usable"]), (1, False))
        return seen

    def test_no_ctx_len_is_unchanged(self):
        self.assertEqual(self.serve_args([]), ["m:1b", "-r", "0"])

    def test_ctx_len(self):
        self.assertEqual(self.serve_args(["--ctx-len", "4096"]), ["m:1b", "-r", "0", "-c", "4096"])


def gsm8k_summary(accuracy_pct: float, correct: int, total: int, usable: bool = True,
                  asked: int | None = None, problems: list[str] | None = None) -> dict:
    summary = {"accuracy": accuracy_pct, "correct": correct, "total": total,
               "unanswered": total - correct if not usable else 0, "failed": 0,
               "usable": usable, "config": {"n": 50, "asked": total if asked is None else asked}}
    if problems:
        summary["problems"] = problems
    return summary


def fake_run_one(outcomes: dict[str, tuple], calls: list[tuple[str, int]]):
    """A run_one that writes what outcomes says for each model: (exit code
    or None for a timeout, summary.json content or None), and then lets the
    real code read it."""

    def run_one(flm_bin, model, out_dir, questions, budget_minutes, ctx_len):
        calls.append((model.id, ctx_len))
        code, summary = outcomes[model.id]
        out = out_dir / "accuracy" / bench.safe_name(model.id)
        out.mkdir(parents=True, exist_ok=True)
        if summary is not None:
            (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        entry = {"model": model.id, "family": model.family,
                 "size_gb": round(model.size / 1e9, 1), "seconds": 120.0, "ctx_len": ctx_len}
        read = accuracy.read_summary(out)
        entry.update({key: read.get(key) for key in ("accuracy", "correct", "total", "unanswered")})
        if code is None:
            entry.update(status=accuracy.TIMEOUT, detail="did not end after 80 min, and was killed")
            return entry
        entry["status"], entry["detail"] = accuracy.outcome(code, read)
        return entry

    return run_one


class SuiteRun(unittest.TestCase):
    def run_suite(self, catalog, outcomes, caps=None):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ctx = Context(flm_bin="flm", label="windows-xrt-npu3", tier="full",
                          plan=Plan(catalog, "full", []), out_dir=out, request_timeout=60)
            ctx.version = "v1.0.17"
            ctx.bench_ctx_caps = caps or {}
            calls: list[tuple[str, int]] = []
            with mock.patch.object(accuracy, "run_one", fake_run_one(outcomes, calls)), \
                    mock.patch("builtins.print"):
                accuracy.run(ctx)
                ctx.write_report(["accuracy"], 1.0)
            text = (out / "summary.md").read_text(encoding="utf-8")
            report = json.loads((out / "results.json").read_text(encoding="utf-8"))
        return ctx, calls, text, report

    def all_ok(self):
        return {"qwen3.5:2b": (0, gsm8k_summary(62.0, 31, 50)),
                "qwen3.5:4b": (0, gsm8k_summary(80.0, 40, 50)),
                BIG: (0, gsm8k_summary(90.0, 45, 50))}

    def test_one_pass_per_model_smallest_first(self):
        ctx, calls, _, report = self.run_suite(npu3_catalog(), self.all_ok())
        self.assertEqual([model_id for model_id, _ in calls], ["qwen3.5:2b", "qwen3.5:4b", BIG])
        self.assertEqual([(r.suite, r.case, r.status) for r in ctx.results],
                         [("accuracy", "gsm8k", PASS)] * 3)
        self.assertEqual(ctx.results[0].detail, "62.0% (31/50 correct)")
        self.assertEqual(report["results"][2]["data"]["accuracy"], 90.0)
        self.assertFalse(ctx.failed)

    def test_the_cap_reaches_only_the_big_model(self):
        caps = bench.parse_ctx_caps(f"{BIG}=4096")
        _, calls, text, _ = self.run_suite(npu3_catalog(), self.all_ok(), caps)
        self.assertEqual(calls, [("qwen3.5:2b", 0), ("qwen3.5:4b", 0), (BIG, 4096)])
        self.assertIn(f"Capped context on this machine: `{BIG}` -c 4096.", text)

    def test_an_unusable_run_is_a_warning_and_the_rest_still_run(self):
        outcomes = self.all_ok()
        outcomes["qwen3.5:2b"] = (1, gsm8k_summary(0.0, 0, 0, usable=False,
                                                    problems=["no predictions were recorded"]))
        ctx, calls, _, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual(len(calls), 3)
        self.assertEqual([r.status for r in ctx.results], [WARN, PASS, PASS])
        self.assertIn("failed", ctx.results[0].detail)
        self.assertIn("no predictions were recorded", ctx.results[0].detail)
        self.assertFalse(ctx.failed)

    def test_no_summary_is_a_warning(self):
        outcomes = self.all_ok()
        outcomes["qwen3.5:4b"] = (1, None)
        ctx, _, _, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual(ctx.results[1].status, WARN)
        self.assertIn("wrote no summary.json", ctx.results[1].detail)

    def test_a_timeout_stops_the_rest(self):
        outcomes = self.all_ok()
        outcomes["qwen3.5:4b"] = (None, None)
        ctx, calls, text, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual([model_id for model_id, _ in calls], ["qwen3.5:2b", "qwen3.5:4b"])
        self.assertEqual([r.status for r in ctx.results], [PASS, WARN, WARN])
        self.assertIn("not run", ctx.results[2].detail)
        self.assertIn(f"| `{BIG}` |  |  |  | 0.0 min | skipped |", text)
        self.assertFalse(ctx.failed)

    def test_a_partial_run_passes_with_a_note(self):
        outcomes = self.all_ok()
        outcomes[BIG] = (0, gsm8k_summary(90.0, 27, 30, asked=30))
        ctx, _, _, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual(ctx.results[2].status, PASS)
        self.assertIn("partial", ctx.results[2].detail)

    def test_no_chat_model_is_a_skip(self):
        catalog = {"embed-gemma:300m": Model("embed-gemma:300m", family="embed-gemma", size=1e9)}
        ctx, calls, text, _ = self.run_suite(catalog, {})
        self.assertEqual(calls, [])
        self.assertEqual([r.status for r in ctx.results], [SKIP])
        self.assertNotIn("GSM8K accuracy", text)

    def test_summary_table(self):
        _, _, text, _ = self.run_suite(npu3_catalog(), self.all_ok())
        self.assertIn("### GSM8K accuracy: windows-xrt-npu3", text)
        self.assertIn("The first 50 GSM8K test questions", text)
        self.assertIn("3 of 3 scored", text)
        self.assertIn("| Model | Accuracy | Correct | Unanswered | Time | Status | Detail |", text)
        self.assertIn("| `qwen3.5:2b` | 62.0% | 31/50 | 0 | 2.0 min | ok |  |", text)
        self.assertNotIn("Capped context", text)


FAKE_FLM = textwrap.dedent('''\
    """A fake `flm serve`: /v1/version, and a chat reply of "#### <answer>"
    for every GSM8K question in the data file (the real answer for even
    ids, a wrong one for odd ids). Records its argv in argv.json."""
    import http.server, json, sys
    from pathlib import Path

    HERE = Path(__file__).resolve().parent
    argv = sys.argv[1:]
    (HERE / "argv.json").write_text(json.dumps(argv))
    port = int(argv[argv.index("--port") + 1])
    answers = {}
    for line in open(HERE / "data.jsonl", encoding="utf-8"):
        row = json.loads(line)
        answers[row["question"]] = (row["id"], row["answer"])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply({"version": "v0.0.0-fake"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            question = prompt.split("Question: ", 1)[1]
            qid, answer = answers[question]
            index = int(str(qid).split("_")[-1]) if not isinstance(qid, int) else qid
            value = answer if index % 2 == 0 else answer + 1
            self.reply({"choices": [{"message": {"content": "Work.\\n#### %s" % value},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10}})

    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
''')


@unittest.skipIf(os.name == "nt", "the fake flm is a shell script")
class DryRun(unittest.TestCase):
    """The real run_acc.py, gsm8k_run.py and gsm8k_score.py against a fake flm."""

    def test_end_to_end(self):
        data = Path(run_acc.HERE) / "data" / "gsm8k_100.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = tmp / "fake"
            fake.mkdir()
            (fake / "data.jsonl").write_text(data.read_text(encoding="utf-8"), encoding="utf-8")
            (fake / "server.py").write_text(FAKE_FLM, encoding="utf-8")
            flm = fake / "flm"
            flm.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake / "server.py"}" "$@"\n')
            flm.chmod(0o755)
            catalog = {"tiny:1b": Model("tiny:1b", family="tiny", size=1e9, installed=True),
                       BIG: Model(BIG, family="qwen3.6-moe", size=20e9, installed=True)}
            out = tmp / "out"
            ctx = Context(flm_bin=str(flm), label="dry-run", tier="full",
                          plan=Plan(catalog, "full", []), out_dir=out, request_timeout=60)
            ctx.bench_ctx_caps = {BIG: 4096}
            ctx.accuracy_n = 10
            with mock.patch("builtins.print"):
                accuracy.run(ctx)
                ctx.write_report(["accuracy"], 1.0)
            self.assertEqual([r.status for r in ctx.results], [PASS, PASS],
                             [r.detail for r in ctx.results])
            entry = ctx.results[1].data
            self.assertEqual((entry["model"], entry["total"], entry["correct"]), (BIG, 10, 5))
            self.assertEqual(entry["accuracy"], 50.0)
            argv = json.loads((fake / "argv.json").read_text())
            self.assertEqual(argv[-2:], ["-c", "4096"])
            self.assertTrue((out / "accuracy" / "qwen3.6-moe_35b-a3b" / "report.md").is_file())
            self.assertTrue((out / "accuracy" / "qwen3.6-moe_35b-a3b.log").is_file())
            text = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("| `qwen3.6-moe:35b-a3b` | 50.0% | 5/10 | 0 |", text)


if __name__ == "__main__":
    unittest.main()
