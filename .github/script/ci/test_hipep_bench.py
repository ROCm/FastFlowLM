"""Tests for npu_test/bench.py: python3 .github/script/ci/test_hipep_bench.py

Here rather than beside npu_test so the changes job runs them with the
change-detection tests. No flm is run: the model choice, the command, and the
files written from a bench's rows."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test import bench  # noqa: E402
from npu_test.plan import Model  # noqa: E402

HEADER = ["context_length_k", "ttft_avg_s", "ttft_std_s", "prefill_avg_toks_per_s",
          "decoding_avg_toks_per_s"]


def catalog() -> dict[str, Model]:
    models = [
        Model("big-oga-hipep:120b", family="gpt-oss", size=69e9, backend="oga-hipep", installed=True),
        Model("small-oga-hipep:4b", family="gemma3", size=4e9, backend="oga-hipep", installed=True),
        Model("absent-oga-hipep:9b", family="qwen3.5", size=7e9, backend="oga-hipep", installed=False),
        Model("unsaid-oga-hipep:9b", family="qwen3.5", size=8e9, backend="oga-hipep"),
        Model("embed-oga-hipep:300m", family="embed-gemma", size=1e9, backend="oga-hipep", installed=True),
        Model("qwen3:0.6b", family="qwen3", size=1e9, installed=True),
    ]
    return {m.id: m for m in models}


class Select(unittest.TestCase):
    def test_the_backends_chat_models_smallest_first(self):
        models, skipped = bench.select(catalog(), "oga-hipep")
        self.assertEqual(models, ["small-oga-hipep:4b", "unsaid-oga-hipep:9b", "big-oga-hipep:120b"])
        # Nothing is downloaded here; an NPU or non-chat model is not this bench's.
        self.assertEqual(list(skipped), ["absent-oga-hipep:9b"])
        self.assertIn("not on this machine", skipped["absent-oga-hipep:9b"])

    def test_a_model_larger_than_the_machine_holds(self):
        models, skipped = bench.select(catalog(), "oga-hipep", max_model_gb=32)
        self.assertEqual(models, ["small-oga-hipep:4b", "unsaid-oga-hipep:9b"])
        self.assertIn("--max-model-gb 32", skipped["big-oga-hipep:120b"])

    def test_named_models_only(self):
        models, skipped = bench.select(catalog(), "oga-hipep",
                                       ["big-oga-hipep:120b", "qwen3:0.6b", "nowhere:1b"])
        self.assertEqual((models, skipped), (["big-oga-hipep:120b"], {}))


class Command(unittest.TestCase):
    def test_flms_defaults_unless_asked(self):
        self.assertEqual(bench.command("flm", "m:1b"), ["flm", "bench", "m:1b"])
        self.assertEqual(bench.command("flm", "m:1b", 8192, 3),
                         ["flm", "bench", "m:1b", "-c", "8192", "--bench-iterations", "3"])


class Files(unittest.TestCase):
    def report(self, entries: list[dict]) -> dict:
        return {"label": "windows-hipep-stx-halo", "backend": "oga-hipep", "flm_version": "v1.0.0",
                "seconds": 600.0, "machine": {"os": "windows", "platform": "Windows-11", "cpu": "CPU"},
                "parameters": {"ctx_len": 0, "iterations": 0}, "models": entries}

    def test_reads_flms_csv_and_writes_the_three_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "bench_m_1b.csv"
            source.write_text(",".join(HEADER) + "\n1,0.500000,0.01,1900.50,78.43\n"
                              "2,0.900000,0.02,2100.25,64.65\n", encoding="utf-8")
            header, rows = bench.read_csv(source)
            self.assertEqual(header, HEADER)
            self.assertEqual(bench.numbers(rows[1]),
                             {"context_length_k": 2, "ttft_avg_s": 0.9, "ttft_std_s": 0.02,
                              "prefill_avg_toks_per_s": 2100.25, "decoding_avg_toks_per_s": 64.65})
            entries = [
                {"model": "m:1b", "size_gb": 4.0, "status": bench.OK, "detail": "",
                 "rows": [bench.numbers(r) for r in rows]},
                {"model": "n:9b", "size_gb": 7.0, "status": bench.TIMEOUT,
                 "detail": "no results after 45 min", "rows": []},
            ]
            bench.write(self.report(entries), {"m:1b": rows}, header, out)

            with open(out / "bench.csv", newline="", encoding="utf-8") as f:
                table = list(csv.reader(f))
            # flm's own figures, as it wrote them, behind the model.
            self.assertEqual(table, [["model", *HEADER],
                                     ["m:1b", "1", "0.500000", "0.01", "1900.50", "78.43"],
                                     ["m:1b", "2", "0.900000", "0.02", "2100.25", "64.65"]])
            self.assertEqual(len(json.loads((out / "results.json").read_text(encoding="utf-8"))["models"]), 2)
            text = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("1 of 2 benched in 10 min", text)
            self.assertIn("| Model | 1k | 2k |", text)
            self.assertIn("| `m:1b` | 0.50 | 0.90 |", text)        # TTFT
            self.assertIn("| `m:1b` | 1900.5 | 2100.2 |", text)    # prefill
            self.assertIn("| `n:9b` | timeout | no results after 45 min |", text)

    def test_a_summary_with_nothing_benched(self):
        entry = {"model": "n:9b", "size_gb": 7.0, "status": bench.SKIPPED,
                 "detail": "not on this machine (`flm pull` it first)", "rows": []}
        text = bench.summary(self.report([entry]))
        self.assertIn("0 of 1 benched", text)
        self.assertNotIn("TTFT", text)
        self.assertIn("| `n:9b` | skipped |", text)


if __name__ == "__main__":
    unittest.main()
