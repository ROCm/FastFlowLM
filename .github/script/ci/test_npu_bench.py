"""Tests for npu_test's opt-in bench suite: python3 .github/script/ci/test_npu_bench.py

No flm is run. Checks that bench stays out of --suites all, that an NPU
bench picks only the chat models the NPU serves, the npu3 catalog's three
models on the full tier, the per-model context caps, that main's GPU bench
is unchanged, and the suite's cases with bench_one stubbed."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test import bench  # noqa: E402
from npu_test import run as npu_run  # noqa: E402
from npu_test.harness import PASS, SKIP, WARN, Context  # noqa: E402
from npu_test.plan import Model, Plan  # noqa: E402
from npu_test.suites import OPT_IN, ORDER, SUITES  # noqa: E402
from npu_test.suites import bench as bench_suite  # noqa: E402

HEADER = ["context_length_k", "ttft_avg_s", "prefill_avg_toks_per_s", "decoding_avg_toks_per_s"]


def npu3_catalog() -> dict[str, Model]:
    """What flm lists on an npu3 machine: three chat models."""
    models = [
        Model("qwen3.6-moe:35b-a3b", family="qwen3.6-moe", size=20e9, installed=True),
        Model("qwen3.5:4b", family="qwen3.5", size=3e9, installed=True),
        Model("qwen3.5:2b", family="qwen3.5", size=1.5e9, installed=False),
    ]
    return {m.id: m for m in models}


def mixed_catalog() -> dict[str, Model]:
    """NPU chat models, an NPU embedding model and GPU chat models."""
    models = [
        Model("qwen3:0.6b", family="qwen3", size=1e9, installed=True),
        Model("llama3.2:1b", family="llama3.2", size=2e9, installed=True),
        Model("embed-gemma:300m", family="embed-gemma", size=0.6e9, installed=True),
        Model("small-oga-hipep:4b", family="gemma3", size=4e9, backend="oga-hipep", installed=True),
        Model("big-oga-hipep:120b", family="gpt-oss", size=69e9, backend="oga-hipep", installed=True),
    ]
    return {m.id: m for m in models}


class SuiteNames(unittest.TestCase):
    def test_bench_is_not_in_all(self):
        self.assertNotIn("bench", ORDER)
        self.assertIn("bench", OPT_IN)
        self.assertIn("bench", SUITES)
        names, unknown = npu_run.suite_names("all")
        self.assertEqual((names, unknown), (ORDER, []))

    def test_bench_runs_after_the_other_suites(self):
        self.assertEqual(npu_run.suite_names("bench,chat,shutdown"),
                         (["chat", "shutdown", "bench"], []))
        self.assertEqual(npu_run.suite_names("bench"), (["bench"], []))

    def test_other_lists_are_unchanged(self):
        self.assertEqual(npu_run.suite_names("api, chat"), (["api", "chat"], []))
        self.assertEqual(npu_run.suite_names("chat,nope"), (["chat", "nope"], ["nope"]))

    def test_bench_options_default(self):
        args = npu_run.parse_args(["--label", "x"])
        self.assertEqual((args.bench_timeout_minutes, args.bench_ctx_len), (bench.TIMEOUT_MIN, 0))
        args = npu_run.parse_args(["--label", "x", "--bench-timeout-minutes", "60",
                                   "--bench-ctx-len", "16384"])
        self.assertEqual((args.bench_timeout_minutes, args.bench_ctx_len), (60.0, 16384))


class CtxCaps(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(bench.parse_ctx_caps(""), {})
        self.assertEqual(bench.parse_ctx_caps("qwen3.6-moe:35b-a3b=4096"),
                         {"qwen3.6-moe:35b-a3b": 4096})
        self.assertEqual(bench.parse_ctx_caps(" a:1b=2048 , b:2b=8192,"),
                         {"a:1b": 2048, "b:2b": 8192})

    def test_parse_rejects_bad_pairs(self):
        for bad in ("qwen3.5:4b", "=4096", "m:1b=", "m:1b=4k", "m:1b=0"):
            with self.assertRaises(ValueError, msg=bad):
                bench.parse_ctx_caps(bad)

    def test_run_py_option(self):
        args = npu_run.parse_args(["--label", "x"])
        self.assertEqual(args.bench_ctx_caps, {})
        args = npu_run.parse_args(["--label", "x", "--bench-ctx-caps", "qwen3.6-moe:35b-a3b=4096"])
        self.assertEqual(args.bench_ctx_caps, {"qwen3.6-moe:35b-a3b": 4096})
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            npu_run.parse_args(["--label", "x", "--bench-ctx-caps", "nope"])

    def test_apply(self):
        caps = {"big:35b": 4096}
        # flm's own context (0) becomes the cap; a lower -c is kept.
        self.assertEqual(bench.capped_ctx_len("big:35b", 0, caps), 4096)
        self.assertEqual(bench.capped_ctx_len("big:35b", 32768, caps), 4096)
        self.assertEqual(bench.capped_ctx_len("big:35b", 2048, caps), 2048)
        # Other models are untouched.
        self.assertEqual(bench.capped_ctx_len("small:2b", 0, caps), 0)
        self.assertEqual(bench.capped_ctx_len("small:2b", 16384, caps), 16384)
        self.assertEqual(bench.command("flm", "big:35b", bench.capped_ctx_len("big:35b", 0, caps)),
                         ["flm", "bench", "big:35b", "-c", "4096"])


class NpuSelection(unittest.TestCase):
    def test_npu_bench_picks_only_served_chat_models(self):
        models, skipped = bench.select(mixed_catalog(), "")
        self.assertEqual((models, skipped), (["qwen3:0.6b", "llama3.2:1b"], {}))

    def test_bench_plans_the_chat_models_so_they_are_pulled(self):
        plan = Plan(mixed_catalog(), "full", [])
        self.assertEqual(plan.planned(["bench"]), plan.chat())
        self.assertEqual(sorted(plan.planned(["bench"])), ["llama3.2:1b", "qwen3:0.6b"])

    def test_npu3_catalog_gives_three_on_the_full_tier(self):
        plan = Plan(npu3_catalog(), "full", [])
        self.assertEqual(len(plan.planned(["bench"])), 3)
        # The one not on the machine is pulled before the suites.
        self.assertEqual(plan.missing(["bench"]), ["qwen3.5:2b"])
        # Standalone bench.py downloads nothing, so it skips that one.
        models, skipped = bench.select(npu3_catalog(), "")
        self.assertEqual(models, ["qwen3.5:4b", "qwen3.6-moe:35b-a3b"])
        self.assertEqual(list(skipped), ["qwen3.5:2b"])

    def test_bench_py_takes_the_npu_and_a_tier(self):
        args = bench.parse_args(["--label", "x", "--backend", "", "--tier", "pr"])
        self.assertEqual((args.backend, args.tier), ("", "pr"))


class GpuPathUnchanged(unittest.TestCase):
    """main's nightly HIPEP call: python -m npu_test.bench --label ... --output-dir ..."""

    def test_defaults(self):
        args = bench.parse_args(["--label", "windows-hipep-stx-halo"])
        self.assertEqual((args.backend, args.tier, args.ctx_len, args.timeout_minutes),
                         ("oga-hipep", "full", 0, bench.TIMEOUT_MIN))

    def test_picks_the_gpu_models_only(self):
        models, skipped = bench.select(mixed_catalog(), "oga-hipep")
        self.assertEqual((models, skipped), (["small-oga-hipep:4b", "big-oga-hipep:120b"], {}))

    def test_summary_still_says_hipep(self):
        report = {"label": "windows-hipep-stx-halo", "backend": "oga-hipep", "flm_version": "v1",
                  "seconds": 60.0, "machine": {"platform": "Windows-11", "cpu": "CPU"},
                  "parameters": {"ctx_len": 0, "iterations": 0}, "models": []}
        text = bench.summary(report)
        self.assertTrue(text.startswith("### HIPEP bench: windows-hipep-stx-halo"))
        self.assertIn("`flm bench` of the oga-hipep models", text)
        report["backend"] = ""
        text = bench.summary(report)
        self.assertTrue(text.startswith("### NPU bench: windows-hipep-stx-halo"))
        self.assertIn("`flm bench` of the NPU models", text)


def fake_bench_one(outcomes: dict[str, str], calls: list[str]):
    """A bench_one that returns what outcomes says for each model: ok,
    failed or timeout."""

    def bench_one(flm_bin, model, out, ctx_len, iterations, timeout, budget_minutes=0.0):
        calls.append((model.id, ctx_len))
        status = outcomes[model.id]
        rows = []
        if status == bench.OK:
            rows = [{"context_length_k": "1", "ttft_avg_s": "0.5",
                     "prefill_avg_toks_per_s": "1900.5", "decoding_avg_toks_per_s": "40.0"}]
        detail = {bench.OK: "", bench.FAILED: "flm bench exited with 1",
                  bench.TIMEOUT: "no results after 45 min"}[status]
        entry = {"model": model.id, "family": model.family, "size_gb": round(model.size / 1e9, 1),
                 "status": status, "detail": detail, "seconds": 12.0,
                 "rows": [bench.numbers(row) for row in rows]}
        return entry, rows, HEADER if rows else []

    return bench_one


class SuiteRun(unittest.TestCase):
    def run_suite(self, catalog: dict[str, Model], outcomes: dict[str, str],
                  caps: dict[str, int] | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = Plan(catalog, "full", [])
            ctx = Context(flm_bin="flm", label="windows-xrt-npu3", tier="full", plan=plan,
                          out_dir=out, request_timeout=60)
            ctx.bench_timeout_minutes = 60
            ctx.bench_ctx_caps = caps or {}
            calls: list[tuple[str, int]] = []
            with mock.patch.object(bench, "bench_one", fake_bench_one(outcomes, calls)), \
                    mock.patch.object(bench, "machine", lambda: {"platform": "Windows-11", "cpu": "CPU"}), \
                    mock.patch("builtins.print"):
                bench_suite.run(ctx)
                ctx.write_report(["bench"], 1.0)
            table = []
            if (out / "bench.csv").is_file():
                with open(out / "bench.csv", newline="", encoding="utf-8") as f:
                    table = list(csv.reader(f))
            summary = (out / "summary.md").read_text(encoding="utf-8")
            return ctx.results, [model_id for model_id, _ in calls], table, summary, calls

    def test_one_pass_per_model_smallest_first(self):
        outcomes = {m: bench.OK for m in npu3_catalog()}
        results, calls, table, summary, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual(calls, ["qwen3.5:2b", "qwen3.5:4b", "qwen3.6-moe:35b-a3b"])
        self.assertEqual([(r.suite, r.case, r.status) for r in results],
                         [("bench", "flm-bench", PASS)] * 3)
        self.assertEqual(results[0].data["rows"][0]["prefill_avg_toks_per_s"], 1900.5)
        self.assertEqual(table[0], ["model", *HEADER])
        self.assertEqual(len(table), 4)
        self.assertIn("### NPU bench: windows-xrt-npu3", summary)

    def test_a_failure_is_a_warning_and_the_rest_still_run(self):
        outcomes = {"qwen3.5:2b": bench.FAILED, "qwen3.5:4b": bench.OK,
                    "qwen3.6-moe:35b-a3b": bench.OK}
        results, calls, _, _, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual(len(calls), 3)
        self.assertEqual([r.status for r in results], [WARN, PASS, PASS])
        self.assertIn("failed", results[0].detail)

    def test_a_timeout_stops_the_rest(self):
        outcomes = {"qwen3.5:2b": bench.OK, "qwen3.5:4b": bench.TIMEOUT,
                    "qwen3.6-moe:35b-a3b": bench.OK}
        results, calls, table, summary, _ = self.run_suite(npu3_catalog(), outcomes)
        self.assertEqual(calls, ["qwen3.5:2b", "qwen3.5:4b"])
        self.assertEqual([r.status for r in results], [PASS, WARN, WARN])
        self.assertIn("not benched", results[2].detail)
        self.assertEqual(len(table), 2)
        self.assertIn("| `qwen3.6-moe:35b-a3b` | skipped |", summary)

    def test_the_npu3_cap_reaches_only_the_35b_model(self):
        outcomes = {m: bench.OK for m in npu3_catalog()}
        caps = bench.parse_ctx_caps("qwen3.6-moe:35b-a3b=4096")
        _, _, _, summary, calls = self.run_suite(npu3_catalog(), outcomes, caps)
        self.assertEqual(calls, [("qwen3.5:2b", 0), ("qwen3.5:4b", 0),
                                 ("qwen3.6-moe:35b-a3b", 4096)])
        self.assertIn("Capped context on this machine: `qwen3.6-moe:35b-a3b` -c 4096.", summary)

    def test_no_chat_model_is_a_skip(self):
        catalog = {"embed-gemma:300m": Model("embed-gemma:300m", family="embed-gemma", size=1e9)}
        results, calls, table, _, _ = self.run_suite(catalog, {})
        self.assertEqual((calls, table), ([], []))
        self.assertEqual([r.status for r in results], [SKIP])

    def test_no_notes_keep_the_summary_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Context(flm_bin="flm", label="x", tier="pr", plan=Plan({}, "pr", []),
                          out_dir=Path(tmp), request_timeout=60)
            ctx.write_report(["chat"], 1.0)
            text = (Path(tmp) / "summary.md").read_text(encoding="utf-8")
        self.assertNotIn("bench", text)
        self.assertTrue(text.endswith("Suites: chat.\n"))


if __name__ == "__main__":
    unittest.main()
