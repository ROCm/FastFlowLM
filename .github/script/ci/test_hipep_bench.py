"""Tests for npu_test/bench.py: python3 .github/script/ci/test_hipep_bench.py

Here rather than beside npu_test so the changes job runs them with the
change-detection tests. No flm is run: the model choice, the command, the
files written from a bench's rows, and one bench's verdict with a script in
flm's place."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


# In flm's place: says where it runs, writes flm bench's CSV there (bar
# "nocsv" and "hang"), then ends as its first argument says.
FAKE_FLM = """
import os, sys, time
mode = sys.argv[1]
print("[FLM]  OGA device: AMDGPU (fake)", flush=True)
print("cwd=" + os.getcwd(), flush=True)
if mode == "hang":
    time.sleep(120)
if mode != "nocsv":
    with open("bench_m_1b_20260101_CPU.csv", "w", encoding="utf-8") as f:
        f.write("%s\\n1,0.500000,0.01,1900.50,78.43\\n")
if mode == "hang-after":
    time.sleep(120)
print("[ERROR]  something went wrong" if mode in ("crash", "nocsv") else "done", flush=True)
sys.exit(3 if mode == "crash" else 0)
""" % ",".join(HEADER)


class BenchOne(unittest.TestCase):
    """bench_one, with FAKE_FLM as the command."""

    def run_one(self, mode: str, timeout: float = 60, budget_minutes: float = 0.0):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            script = Path(tmp) / "fake_flm.py"
            script.write_text(FAKE_FLM, encoding="utf-8")
            with mock.patch.object(bench, "command", lambda *_: [sys.executable, str(script), mode]), \
                    mock.patch("builtins.print"):
                entry, rows, header = bench.bench_one("flm", Model("m:1b", family="f", size=4e9), out,
                                                      0, 0, timeout, budget_minutes)
            log = (out / "logs" / "m_1b.log").read_text(encoding="utf-8")
            # None when the script was killed before it said (the "hang" cases).
            cwd = next((line[4:] for line in log.splitlines() if line.startswith("cwd=")), None)
            work = Path(cwd) if cwd else None
            kept = sorted(p.name for p in (out / "csv").iterdir()) if (out / "csv").is_dir() else []
            return entry, rows, header, work, kept, out

    def test_a_bench_that_ends_well(self):
        entry, rows, header, work, kept, out = self.run_one("ok")
        self.assertEqual((entry["status"], entry["detail"], entry["exit_code"]), (bench.OK, "", 0))
        self.assertEqual(header, HEADER)
        self.assertEqual(entry["rows"][0]["prefill_avg_toks_per_s"], 1900.5)
        self.assertEqual(entry["device"], "AMDGPU (fake)")
        # flm's CSV under its own name, kept; none of the bookkeeping in the entry.
        self.assertEqual(kept, ["bench_m_1b_20260101_CPU.csv"])
        self.assertEqual(entry["csv"], "csv/bench_m_1b_20260101_CPU.csv")
        self.assertNotIn("stuck", entry)

    def test_flm_runs_outside_the_output_directory(self):
        # flm.exe opens no path of 260 characters, and its CSV's name is about
        # 100: below a runner's workspace the long model ids went past that.
        _, _, _, work, _, out = self.run_one("ok")
        self.assertNotIn(out.resolve(), [work.resolve(), *work.resolve().parents])
        self.assertTrue(work.name.startswith("flm-bench-"))
        self.assertFalse(work.exists(), "the working directory is removed after the bench")

    def test_a_csv_survives_a_crash_on_the_way_out(self):
        entry, rows, _, _, kept, _ = self.run_one("crash")
        self.assertEqual((entry["status"], entry["exit_code"]), (bench.OK, 3))
        self.assertEqual(entry["detail"], "flm wrote its results, then exited with 3")
        self.assertEqual((len(rows), kept), (1, ["bench_m_1b_20260101_CPU.csv"]))

    def test_a_csv_survives_an_flm_that_does_not_end(self):
        entry, rows, _, _, kept, _ = self.run_one("hang-after", timeout=8)
        self.assertEqual((entry["status"], entry["exit_code"], len(rows)), (bench.OK, None, 1))
        self.assertIn("had not ended", entry["detail"])
        self.assertEqual(kept, ["bench_m_1b_20260101_CPU.csv"])

    def test_no_csv_is_a_failure_whatever_the_exit_code(self):
        # flm exits 0 when it cannot open its CSV.
        entry, rows, _, _, kept, _ = self.run_one("nocsv")
        self.assertEqual((entry["status"], rows, kept), (bench.FAILED, [], []))
        self.assertEqual(entry["detail"], "flm bench wrote no results: [ERROR]  something went wrong")

    def test_out_of_its_own_time_is_a_timeout(self):
        entry, rows, _, _, _, _ = self.run_one("hang", timeout=1)
        self.assertEqual((entry["status"], entry["exit_code"], rows), (bench.TIMEOUT, None, []))
        self.assertIn("no results after", entry["detail"])

    def test_out_of_the_time_for_all_models_is_a_skip(self):
        # The budget cut it short, not the model: no timeout in the summary.
        entry, rows, _, _, _, _ = self.run_one("hang", timeout=1, budget_minutes=165)
        self.assertEqual((entry["status"], rows), (bench.SKIPPED, []))
        self.assertIn("the 165 minutes for all models ran out", entry["detail"])


class CsvName(unittest.TestCase):
    def test_flms_name_unless_the_path_gets_too_long(self):
        original = "bench_nemotron3.5-lightning-oga-hipep_30b-a3b_20261215_AMD_RYZEN_AI_MAX__395_w__Radeon_8060S.csv"
        short = Path("C:/w/hipep-bench-results/windows-hipep-stx-halo/csv")
        self.assertEqual(bench.csv_name(short, original, "nemotron3.5-lightning-oga-hipep_30b-a3b"), original)
        deep = Path("C:/" + "d" * 170 + "/hipep-bench-results/windows-hipep-stx-halo/csv")
        self.assertEqual(bench.csv_name(deep, original, "nemotron3.5-lightning-oga-hipep_30b-a3b"),
                         "nemotron3.5-lightning-oga-hipep_30b-a3b.csv")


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
