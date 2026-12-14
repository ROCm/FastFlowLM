# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for devkit_engine_shards.py:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devkit_engine_shards as des  # noqa: E402

REPO = HERE.parents[2]


def all_plan(max_shards: int = 6, runtimes: str = "xrt,hrx") -> dict:
    return des.plan("all", runtimes, max_shards)


class Planner(unittest.TestCase):
    def test_priority_units_match_the_build_scripts(self):
        sh = (REPO / des.DLL / "build.sh").read_text(encoding="utf-8")
        ps = (REPO / des.DLL / "build.ps1").read_text(encoding="utf-8")
        self.assertEqual(tuple(re.search(r"^priority_dirs=\(([^)]*)\)", sh, re.M).group(1).split()), des.PRIORITY)
        self.assertEqual(tuple(re.findall(r'"(\w+)"', re.search(r"^\$priority = @\(([^)]*)\)", ps, re.M).group(1))),
                         des.PRIORITY)

    def test_every_engine_exactly_once(self):
        result = all_plan()
        for key, p in result["keys"].items():
            with self.subTest(key=key):
                flat = [n for s in p["shards"] for n in s]
                self.assertEqual(len(flat), len(set(flat)))
                self.assertEqual(sorted(flat), des.engines_for("all", REPO, key.split("-")[0]))
                self.assertFalse(set(flat) & set(des.PRIORITY))
                self.assertTrue(all(p["shards"]))

    def test_deterministic(self):
        self.assertEqual(json.dumps(all_plan()), json.dumps(all_plan()))
        a = des.outputs(all_plan(), "all")
        self.assertEqual(a, des.outputs(all_plan(), "all"))

    def test_lpt(self):
        self.assertEqual(des.lpt({"a": 5, "b": 4, "c": 3, "d": 3, "e": 3}, 2), [["a", "d"], ["b", "c", "e"]])
        # Ties: by name, then onto the lowest shard.
        self.assertEqual(des.lpt({"y": 1, "x": 1, "z": 1}, 2), [["x", "z"], ["y"]])
        # The LPT bound: no shard over 4/3 of the best split's longest.
        weights = des.unit_seconds(des.load_seconds(), "win-xrt")
        names = des.engines_for("all", REPO, "win")
        w = {n: weights.get(n, weights[None]) for n in names}
        shards = des.lpt(w, 6)
        loads = [sum(w[n] for n in s) for s in shards]
        lower = max(sum(w.values()) / 6, max(w.values()))
        self.assertLessEqual(max(loads), lower * 4 / 3)

    def test_every_engine_is_split_by_measured_time(self):
        # 14-24 minutes of engines: 4 to 6 shards of about 4 minutes.
        counts = {k: len(p["shards"]) for k, p in all_plan()["keys"].items()}
        self.assertEqual((counts["win-xrt"], counts["win-hrx"]), (6, 6))
        self.assertTrue(all(c >= 4 for c in counts.values()), counts)
        for key, p in all_plan()["keys"].items():
            with self.subTest(key=key):
                # The sharded estimate is at most 9 minutes, a quarter of the single job's or less.
                self.assertLessEqual(p["estimate"]["sharded"], 9 * 60)
                self.assertLessEqual(p["estimate"]["sharded"] * 2.5, p["estimate"]["single"])

    def test_short_closures_stay_one_job(self):
        # One engine and its users (gemma4e_npu's), and a single engine.
        for engines in ("gemma4e_npu,gemma4e_dflash,gemma4e_dflash_flash,gemma4e_flash", "qwen3_npu"):
            with self.subTest(engines=engines):
                result = des.plan(engines, "xrt,hrx", 6)
                self.assertTrue(all(len(p["shards"]) == 1 for p in result["keys"].values()))
                out = des.outputs(result, engines)
                self.assertEqual(out["assemble-needed"], "false")
                self.assertEqual(json.loads(out["lin-xrt"]), {"include": [{"name": "lin-xrt", "shard": "",
                                                                          "engines": engines}]})
                self.assertEqual([(e["name"], e["shard"], e["engines"], e["runtime"])
                                  for e in json.loads(out["win"])["include"]],
                                 [("win-xrt", "", engines, "XRT"), ("win-hrx", "", engines, "HRX")])

    def test_one_shard_is_todays_single_job(self):
        out = des.outputs(all_plan(1), "all")
        self.assertEqual(out["assemble-needed"], "false")
        self.assertEqual(json.loads(out["assemble"]), {"include": []})
        for key in ("lin-xrt", "lin-hrx"):
            self.assertEqual(json.loads(out[key]), {"include": [{"name": key, "shard": "", "engines": "all"}]})
        self.assertEqual(len(json.loads(out["win"])["include"]), 2)

    def test_sharded_outputs(self):
        out = des.outputs(all_plan(), "all")
        win = json.loads(out["win"])["include"]
        self.assertEqual([e["name"] for e in win][:2], ["win-xrt (shard 1 of 6)", "win-xrt (shard 2 of 6)"])
        self.assertEqual({e["runtime"] for e in win}, {"XRT", "HRX"})
        self.assertEqual([e["shard"] for e in win if e["runtime"] == "HRX"], [str(n) for n in range(1, 7)])
        self.assertTrue(all(e["engines"] and e["engines"] != "all" for e in win))
        assemble = json.loads(out["assemble"])["include"]
        self.assertEqual([a["key"] for a in assemble], list(des.KEYS))
        self.assertEqual({a["sparse"] for a in assemble}, {des.DLL})
        self.assertEqual(json.loads(out["plan"]), all_plan())

    def test_one_runtime(self):
        out = des.outputs(all_plan(runtimes="hrx"), "all")
        self.assertEqual({e["runtime"] for e in json.loads(out["win"])["include"]}, {"HRX"})
        self.assertEqual([a["key"] for a in json.loads(out["assemble"])["include"]], ["lin-hrx", "win-hrx"])
        # The skipped XRT job keeps a single entry.
        self.assertEqual(json.loads(out["lin-xrt"])["include"][0]["shard"], "")

    def test_a_long_list_is_split_and_its_linux_check_reads_src_lib(self):
        names = des.engines_for("all", REPO, "win")[:20]
        result = des.plan(",".join(names), "xrt", 6)
        out = des.outputs(result, ",".join(names))
        self.assertGreater(len(result["keys"]["win-xrt"]["shards"]), 1)
        sparse = {a["key"]: a["sparse"] for a in json.loads(out["assemble"])["include"]}
        self.assertEqual(sparse.get("lin-xrt", "src/lib/xrt"), "src/lib/xrt")
        self.assertEqual(sparse["win-xrt"], des.DLL)

    def test_unknown_engine_counts_as_the_median(self):
        seconds = des.load_seconds()
        known = des.plan("qwen3_npu", "xrt", 6, seconds=seconds)["keys"]["win-xrt"]["estimate"]["single"]
        measured = seconds["win-xrt"]["units"]["qwen3_npu"]
        seconds = json.loads(json.dumps(seconds))
        del seconds["win-xrt"]["units"]["qwen3_npu"]
        median = des.unit_seconds(seconds, "win-xrt")[None]
        unknown = des.plan("qwen3_npu", "xrt", 6, seconds=seconds)["keys"]["win-xrt"]["estimate"]["single"]
        # The estimates are whole seconds.
        self.assertAlmostEqual(unknown - known, median - measured, delta=1)

    def test_rejects(self):
        for engines, runtimes, shards in (("no_such_engine", "xrt", 6), ("a;b", "xrt", 6), ("all", "cuda", 6),
                                          ("all", "xrt", 0), ("all", "xrt", 17)):
            with self.subTest(engines=engines, runtimes=runtimes, shards=shards):
                with self.assertRaises(des.ShardError):
                    des.plan(engines, runtimes, shards)
        with self.assertRaises(des.ShardError):
            des.max_shards_of("six")

    def test_the_knob(self):
        # budgets.yml's engine_shards is the default; CI_ENGINE_SHARDS overrides it.
        self.assertEqual(des.budget_shards(), 6)
        self.assertEqual(des.max_shards_of(""), 6)
        self.assertEqual(des.max_shards_of("1"), 1)
        self.assertTrue(1 <= des.budget_shards() <= des.MAX_SHARDS_LIMIT)

    def test_seconds_file(self):
        seconds = des.load_seconds()
        for key in des.KEYS:
            with self.subTest(key=key):
                self.assertTrue(all(isinstance(v, int) and v > 0 for v in seconds[key]["units"].values()))
                self.assertGreater(seconds[key]["setup"], 0)
                # Measured on today's units: every priority unit is there.
                self.assertLessEqual(set(des.PRIORITY), set(seconds[key]["units"]))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            summary = Path(tmp) / "summary"
            env = {"GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary)}
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(des.main(["plan", "--engines", "all", "--max-shards", "6",
                                               "--github-output"]), 0)
                    self.assertEqual(des.main(["plan", "--engines", "nope", "--max-shards", "6"]), 1)
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
            lines = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
            self.assertEqual(set(lines), {"lin-xrt", "lin-hrx", "win", "assemble", "assemble-needed", "plan"})
            count = len(des.engines_for("all", REPO, "win"))
            self.assertIn(f"| win-xrt | {count} | 6 |", summary.read_text(encoding="utf-8"))


class Assemble(unittest.TestCase):
    """The shards back into the devkit-libs-<key> layout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.plan = all_plan()

    def tearDown(self):
        self.tmp.cleanup()

    def shards(self, key: str) -> Path:
        src = self.root / "shards"
        for n, names in enumerate(self.plan["keys"][key]["shards"], 1):
            folder = src / des.SHARD_ARTIFACT.format(key=key, n=n)
            folder.mkdir(parents=True)
            for name in des.expected_files(key, list(des.PRIORITY) + names, REPO):
                (folder / name).write_bytes(f"{key}:{n}:{name}".encode())
        return src

    def run_assemble(self, key: str, src: Path) -> tuple[list, Path]:
        out = self.root / "out"
        with redirect_stdout(io.StringIO()):
            return des.assemble(key, self.plan, src, out, REPO), out

    def test_layout_is_a_single_jobs(self):
        for key in des.KEYS:
            with self.subTest(key=key):
                self.tearDown()
                self.setUp()
                errors, out = self.run_assemble(key, self.shards(key))
                self.assertEqual(errors, [])
                units = list(des.PRIORITY) + des.engines_for("all", REPO, key.split("-")[0])
                got = sorted(p.name for p in out.iterdir())
                self.assertEqual(got, sorted(des.expected_files(key, units, REPO)))
                self.assertTrue(all(p.is_file() for p in out.iterdir()))
                if key.startswith("lin-"):
                    self.assertTrue(all(re.fullmatch(r"lib\w+\.so", n) for n in got))
                    self.assertEqual(len(got), len(units))
                else:
                    self.assertEqual(len(got), 2 * len(units))
                # The priority units come from shard 1, each engine from its own shard.
                q4 = "libq4_npu_eXpress.so" if key.startswith("lin-") else "q4_npu_eXpress.dll"
                self.assertEqual((out / q4).read_bytes(), f"{key}:1:{q4}".encode())
                last = self.plan["keys"][key]["shards"][-1][0]
                lib = next(iter(des.expected_files(key, [last], REPO)))
                n = len(self.plan["keys"][key]["shards"])
                self.assertEqual((out / lib).read_bytes(), f"{key}:{n}:{lib}".encode())

    def test_missing_extra_and_absent_shards(self):
        src = self.shards("win-xrt")
        second = src / des.SHARD_ARTIFACT.format(key="win-xrt", n=2)
        victim = sorted(second.iterdir())[0]
        victim.unlink()
        (second / "stray.dll").write_bytes(b"x")
        third = src / des.SHARD_ARTIFACT.format(key="win-xrt", n=3)
        for p in third.iterdir():
            p.unlink()
        third.rmdir()
        errors, out = self.run_assemble("win-xrt", src)
        self.assertIn(f"{second.name}: {victim.name} is missing", errors)
        self.assertIn(f"{second.name}: stray.dll is not a library of its units", errors)
        self.assertTrue(any(e.startswith(f"{third.name}: not downloaded") for e in errors))
        self.assertFalse(out.exists())

    def test_an_engine_in_the_wrong_shard(self):
        src = self.shards("lin-xrt")
        one, two = self.plan["keys"]["lin-xrt"]["shards"][:2]
        lib = next(iter(des.expected_files("lin-xrt", [two[0]], REPO)))
        (src / des.SHARD_ARTIFACT.format(key="lin-xrt", n=1) / lib).write_bytes(b"x")
        errors, _ = self.run_assemble("lin-xrt", src)
        self.assertEqual(errors, [f"devkit-engine-shard-lin-xrt-1: {lib} is not a library of its units"])

    def test_unsplit_build(self):
        self.plan = all_plan(1)
        errors, _ = self.run_assemble("win-hrx", self.root)
        self.assertEqual(errors, ["win-hrx was not split into shards: nothing to assemble"])

    def test_shard_artifacts_are_not_devkit_libs(self):
        # devkit-stage downloads pattern devkit-libs-* and reads <os>-<runtime> from each name.
        name = des.SHARD_ARTIFACT.format(key="lin-xrt", n=1)
        self.assertFalse(name.startswith("devkit-libs-"))
        self.assertEqual(des.ARTIFACT.format(key="lin-xrt"), "devkit-libs-lin-xrt")


if __name__ == "__main__":
    unittest.main()
