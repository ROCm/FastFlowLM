# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for devkit_engine_shards.py and its wiring in devkit-engines.yml:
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
sys.path.insert(0, str(HERE.parent / "devkit-bench"))
import devkit_engine_shards as des  # noqa: E402
import resolve  # noqa: E402  (devkit-bench: reads the engine jobs by name)

REPO = HERE.parents[2]
WORKFLOW = REPO / ".github/workflows/devkit-engines.yml"
ACTIONS = REPO / ".github/actions"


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
        # ENGINE_SHARDS is the default; CI_ENGINE_SHARDS overrides it.
        self.assertEqual(des.ENGINE_SHARDS, 6)
        self.assertEqual(des.max_shards_of(""), 6)
        self.assertEqual(des.max_shards_of("1"), 1)
        self.assertTrue(1 <= des.ENGINE_SHARDS <= des.MAX_SHARDS_LIMIT)

    def test_knob_change_runs_the_devkit_builds(self):
        # The knob lives in the planner, CI the dev-kit jobs run (budgets.yml,
        # outside Build and Test, would run nothing). The planner is engine
        # build CI (ENGINE_BUILD_CI): alone it builds every engine, so the
        # split it makes runs on its own pull request, as in the nightly; the
        # smoke plan below is what the rest of the dev-kit CI gets.
        import changes
        path = ".github/script/ci/devkit_engine_shards.py"
        self.assertTrue(changes.DEVKIT_CI.match(path) and changes.ENGINE_BUILD_CI.match(path))
        self.assertEqual(changes.decide([path]).outputs()["devkit_engines"], "all")
        self.assertEqual(des.outputs(des.plan("smoke", "xrt,hrx", des.ENGINE_SHARDS), "smoke")["assemble-needed"],
                         "true")
        self.assertNotIn("engine_shards", (REPO / ".github/ci/budgets.yml").read_text(encoding="utf-8"))

    def test_smoke_takes_both_shapes_of_a_build(self):
        # On each OS the XRT build is one job of the fastest engine, as an
        # engines closure builds, and the HRX build two shards of the two
        # fastest, one each, and their assembly, as every engine builds: a
        # change that breaks either shape fails its own pull request.
        self.assertEqual(des.SMOKE_SHARDS, {"xrt": 1, "hrx": 2})
        seconds = des.load_seconds()
        shared = des.shared_units(REPO)
        self.assertIn("vision_common", shared)
        result = des.plan("smoke", "xrt,hrx", 6, seconds=seconds)
        for key, p in result["keys"].items():
            with self.subTest(key=key):
                count = des.SMOKE_SHARDS[key.split("-")[1]]
                secs = des.unit_seconds(seconds, key)
                engines = [e for e in des.engines_for("all", REPO, key.split("-")[0]) if e not in shared]
                fastest = sorted(secs.get(e, secs[None]) for e in engines)[:count]
                self.assertEqual([len(s) for s in p["shards"]], [1] * count)
                names = sorted(n for s in p["shards"] for n in s)
                self.assertEqual(p["engines"], ",".join(names))
                self.assertFalse(set(names) & (shared | set(des.PRIORITY)))
                self.assertEqual(sorted(secs.get(n, secs[None]) for n in names), fastest)
                # A few minutes a job, against 14-24 of engines for all.
                self.assertLess(p["estimate"]["sharded"], 5 * 60)
        out = des.outputs(result, "smoke")
        # The HRX builds are assembled; the Linux one's check reads the other engines from src/lib.
        self.assertEqual(out["assemble-needed"], "true")
        self.assertEqual(json.loads(out["assemble"])["include"], [{"key": "lin-hrx", "sparse": "src/lib/hrx"},
                                                                  {"key": "win-hrx", "sparse": des.DLL}])
        jobs = json.loads(out["lin-xrt"])["include"] + json.loads(out["lin-hrx"])["include"] \
            + json.loads(out["win"])["include"]
        self.assertEqual([(j["name"], j["shard"]) for j in jobs],
                         [("lin-xrt", ""), ("lin-hrx (shard 1 of 2)", "1"), ("lin-hrx (shard 2 of 2)", "2"),
                          ("win-xrt", ""), ("win-hrx (shard 1 of 2)", "1"), ("win-hrx (shard 2 of 2)", "2")])
        # Each job gets the engines the plan picked: build.sh and build.ps1 know no "smoke".
        for job in jobs:
            shards = result["keys"][job["name"].split(" ")[0]]["shards"]
            self.assertEqual(job["engines"], ",".join(shards[int(job["shard"] or 1) - 1]))
        # CI_ENGINE_SHARDS 1, the rollback: one job per build, the smoke build's too.
        one = des.plan("smoke", "xrt,hrx", 1, seconds=seconds)
        self.assertEqual([len(p["shards"]) for p in one["keys"].values()], [1, 1, 1, 1])
        self.assertEqual(one["keys"]["win-hrx"]["engines"], result["keys"]["win-hrx"]["engines"])
        self.assertEqual(des.outputs(one, "smoke")["assemble-needed"], "false")

    def test_smoke_follows_the_timings(self):
        # Picked from the measured seconds, not by name: the fastest engines
        # of the build (ties by name), an unmeasured one as the median.
        seconds = json.loads(json.dumps(des.load_seconds()))
        shared = des.shared_units(REPO)
        for key in ("win-xrt", "lin-hrx"):
            with self.subTest(key=key):
                units = seconds[key]["units"]
                slowest = max((n for n in units if n not in des.PRIORITY and n not in shared),
                              key=lambda n: units[n])
                units[slowest] = 1
                picked = des.plan("smoke", key.split("-")[1], 6, seconds=seconds)["keys"][key]
                self.assertIn(slowest, picked["engines"].split(","))
                # A shared unit is never a smoke engine, however fast.
                units["vision_common"] = 0
                again = des.plan("smoke", key.split("-")[1], 6, seconds=seconds)["keys"][key]
                self.assertEqual(again["engines"], picked["engines"])
        self.assertEqual(des.smoke_engines(["b", "a", "c"], {"b": 1.0, "a": 1.0, None: 0.5}, 1), ["c"])
        self.assertEqual(des.smoke_engines(["b", "a"], {"b": 1.0, "a": 1.0, None: 9.0}, 1), ["a"])
        self.assertEqual(des.smoke_engines(["d", "c", "b", "a"], {"a": 2.0, "b": 1.0, "c": 1.0, None: 9.0}, 2),
                         ["b", "c"])
        # One runtime: the other's skipped job keeps the input.
        out = des.outputs(des.plan("smoke", "hrx", 6), "smoke")
        self.assertEqual(json.loads(out["lin-xrt"])["include"][0]["engines"], "smoke")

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


class Wiring(unittest.TestCase):
    """devkit-engines.yml and its actions as the planner and the readers of
    the jobs and artifacts expect them."""

    @classmethod
    def setUpClass(cls):
        cls.workflow = WORKFLOW.read_text(encoding="utf-8")
        cls.lin = (ACTIONS / "devkit-build-lib-lin/action.yml").read_text(encoding="utf-8")
        cls.win = (ACTIONS / "devkit-build-lib-win/action.yml").read_text(encoding="utf-8")
        cls.assemble = (ACTIONS / "devkit-build-lib-assemble/action.yml").read_text(encoding="utf-8")
        cls.check = (ACTIONS / "devkit-build-lib-check/action.yml").read_text(encoding="utf-8")

    def job(self, name: str) -> str:
        m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", self.workflow, re.M | re.S)
        self.assertIsNotNone(m, name)
        return m.group(1)

    def test_plan_job(self):
        plan = self.job("plan")
        self.assertIn("MAX_SHARDS: ${{ vars.CI_ENGINE_SHARDS }}", plan)
        self.assertIn("devkit_engine_shards.py plan", plan)
        for out in ("lin-xrt", "lin-hrx", "win", "assemble", "assemble-needed", "plan"):
            self.assertIn(f"{out}: ${{{{ steps.plan.outputs.{out} }}}}", plan)
        # The sparse checkout has what the planner reads, and no .github/ci:
        # the shard count lives in devkit_engine_shards.py, and .github/ci is
        # data no build reads (changes.py NO_BINARY).
        for path in (".github/script/ci", des.DLL):
            self.assertRegex(plan, rf"\n\s+{re.escape(path)}\n")
        self.assertNotRegex(plan, r"\n\s+\.github/ci\n")

    def test_build_jobs(self):
        for job, output in (("lin-xrt", "lin-xrt"), ("lin-hrx", "lin-hrx"), ("win", "win")):
            with self.subTest(job=job):
                text = self.job(job)
                self.assertIn("name: ${{ matrix.name }}", text)
                self.assertIn("needs: plan", text)
                self.assertIn(f"matrix: ${{{{ fromJSON(needs.plan.outputs.{output}) }}}}", text)
                self.assertIn("fail-fast: false", text)
                self.assertIn("engines: ${{ matrix.engines }}", text)
                self.assertIn("shard: ${{ matrix.shard }}", text)
                self.assertNotIn("inputs.engines", text)

    def test_assemble_job(self):
        text = self.job("assemble")
        self.assertIn("name: ${{ matrix.key }}", text)
        self.assertIn("needs: [plan, lin-xrt, lin-hrx, win]", text)
        self.assertIn("!cancelled() && needs.plan.outputs.assemble-needed == 'true'", text)
        self.assertIn("matrix: ${{ fromJSON(needs.plan.outputs.assemble) }}", text)
        self.assertIn("${{ matrix.sparse }}", text)
        self.assertIn("uses: ./.github/actions/devkit-build-lib-assemble", text)
        self.assertIn("runs-on: ubuntu-latest", text)
        # Nothing here runs on a self-hosted runner.
        self.assertNotRegex(self.workflow, r"runs-on:.*(self-hosted|npu|sweep)")

    def test_artifact_names(self):
        for text, os_name in ((self.lin, "lin"), (self.win, "win")):
            with self.subTest(os=os_name):
                self.assertIn(f"format('devkit-libs-{os_name}-{{0}}', inputs.runtime)", text)
                self.assertIn(f"format('devkit-engine-shard-{os_name}-{{0}}-{{1}}', inputs.runtime, inputs.shard)",
                              text)
                self.assertEqual(des.SHARD_ARTIFACT.format(key=f"{os_name}-xrt", n=2),
                                 f"devkit-engine-shard-{os_name}-xrt-2")
        self.assertIn("pattern: devkit-engine-shard-${{ inputs.key }}-*", self.assemble)
        self.assertIn("name: devkit-libs-${{ inputs.key }}", self.assemble)
        self.assertIn("retention-days: 7", self.assemble)
        # A shard is kept as long as devkit-libs-*: re-running a failed shard
        # re-runs the assemble jobs, which read every shard of the earlier attempt.
        for text in (self.lin, self.win):
            self.assertEqual(re.findall(r"retention-days: (.*)", text), ["7"])

    def test_only_shard_one_saves_a_cache(self):
        for text in (self.lin, self.win):
            saves = re.findall(r"if: (.*)\n\s+uses: actions/cache@", text)
            restores = re.findall(r"if: (.*)\n\s+uses: actions/cache/restore@", text)
            self.assertTrue(saves)
            self.assertEqual(len(saves), len(restores))
            for cond in saves:
                self.assertIn("inputs.shard == '' || inputs.shard == '1'", cond)
            for cond in restores:
                self.assertIn("inputs.shard != '' && inputs.shard != '1'", cond)

    def test_whole_set_checks(self):
        # A single job checks its own libraries; a shard leaves them to assemble, which checks Linux.
        self.assertRegex(self.lin, r"if: inputs.shard == ''\n\s+uses: ./.github/actions/devkit-build-lib-check")
        self.assertRegex(self.assemble, r"if: startsWith\(inputs.key, 'lin-'\)\n\s+uses: ./.github/actions/"
                                        r"devkit-build-lib-check")
        self.assertIn("devkit_symbol_clash.py", self.check)
        self.assertIn("readelf -d", self.check)
        self.assertNotIn("devkit_symbol_clash.py", self.lin)

    def test_a_smoke_assembly_checks_against_src_lib(self):
        # The assemble job passes the build's engines input on, "smoke" for a
        # smoke build; the Linux check takes anything but "all" as some
        # engines and reads the others from src/lib/<runtime>, which the
        # plan's sparse checks out for it.
        self.assertIn("engines: ${{ inputs.engines || 'all' }}", self.job("assemble"))
        self.assertIn("engines: ${{ inputs.engines || 'all' }}", self.assemble)
        self.assertIn('if [ "${ENGINES}" != all ]; then', self.check)
        self.assertIn('cp src/lib/"${RUNTIME}"/lib*.so', self.check)
        sparse = {a["key"]: a["sparse"] for a in json.loads(des.outputs(des.plan("smoke", "xrt,hrx", 6),
                                                                         "smoke")["assemble"])["include"]}
        self.assertEqual(sparse["lin-hrx"], "src/lib/hrx")

    def test_assembly_is_swap_ci(self):
        # They build, check or write the devkit-libs-* a swap takes: a change
        # to any of them carries no verified swap.
        import devkit_swap
        for path in (".github/script/ci/devkit_engine_shards.py", ".github/actions/devkit-build-lib-assemble/action.yml",
                     ".github/actions/devkit-build-lib-lin/action.yml", ".github/actions/devkit-build-lib-win/action.yml",
                     ".github/actions/devkit-build-lib-check/action.yml"):
            with self.subTest(path=path):
                self.assertTrue(any(path.startswith(p) for p in devkit_swap.SWAP_CI_PATHS), path)

    def test_resolve_reads_a_sharded_run(self):
        # devkit-bench's resolve.py: the assemble jobs carry the single jobs' names.
        jobs = [{"name": "devkit-engines / plan", "conclusion": "success"}]
        for key in des.KEYS:
            jobs += [{"name": f"devkit-engines / {key} (shard {n} of 6)", "conclusion": "success"}
                     for n in range(1, 7)]
            jobs.append({"name": f"devkit-engines / {key}", "conclusion": "success"})
        self.assertEqual(resolve.engines_built(jobs), set(resolve.PACKAGES))
        self.assertEqual(resolve.engines_result(jobs), "success")
        jobs[3]["conclusion"] = "failure"
        self.assertEqual(resolve.engines_result(jobs), "failure")
        # One runtime asked for: the other's jobs skipped, its assemble entry absent.
        hrx = [{"name": "devkit-engines / plan", "conclusion": "success"},
               {"name": "devkit-engines / ${{ matrix.name }}", "conclusion": "skipped"},
               {"name": "devkit-engines / lin-hrx (shard 1 of 5)", "conclusion": "success"},
               {"name": "devkit-engines / lin-hrx", "conclusion": "success"},
               {"name": "devkit-engines / win-hrx", "conclusion": "success"}]
        self.assertEqual(resolve.engines_built(hrx), {"lin-hrx", "win-hrx"})


if __name__ == "__main__":
    unittest.main()
