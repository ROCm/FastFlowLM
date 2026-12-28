# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for run_unit_tests.py and its step in build-and-test.yml:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_alert  # noqa: E402
import run_unit_tests as rut  # noqa: E402

REPO = HERE.parents[2]
WORKFLOW = REPO / ".github/workflows/build-and-test.yml"
STEP = "Test change detection and the test plan"


def ci_checks() -> str:
    text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")
    return re.search(r"^  ci-checks:\n(.*?)(?=^  [\w-]+:\n|\Z)", text, re.M | re.S).group(1)


def step(job: str, name: str) -> str:
    lines = job[job.index(f"      - name: {name}\n"):].split("\n")
    out = [lines[0]]
    for line in lines[1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= 6:
            break
        out.append(line)
    return "\n".join(out)


class Pack(unittest.TestCase):
    ITEMS = ["m.A", "m.B", "m.C", "m.D", "m.E"]
    SECONDS = {"m.A": 5, "m.B": 4, "m.C": 3, "m.D": 3, "m.E": 1}

    def test_longest_first_onto_the_least_loaded(self):
        # A (5) and B (4) open the buckets; C (3) joins B (4 < 5), D (3)
        # then A (5 < 7), E (1) the lighter of 8 and 7.
        self.assertEqual(rut.pack(self.ITEMS, self.SECONDS, [], 2), [["m.A", "m.D"], ["m.B", "m.C", "m.E"]])

    def test_the_plan_is_the_same_every_time(self):
        want = rut.pack(self.ITEMS, self.SECONDS, [], 3)
        for seed in range(20):
            seconds = list(self.SECONDS.items())
            random.Random(seed).shuffle(seconds)
            with self.subTest(seed=seed):
                self.assertEqual(rut.pack(self.ITEMS, dict(seconds), [], 3), want)

    def test_ties_go_by_class_id_and_bucket_number(self):
        # All weigh DEFAULT_SECONDS: m.A, m.B, m.C by id, onto buckets 1, 2, 1;
        # each bucket keeps the discovered order.
        self.assertEqual(rut.pack(["m.B", "m.A", "m.C"], {}, [], 2), [["m.A", "m.C"], ["m.B"]])

    def test_every_class_once(self):
        rng = random.Random(7)
        items = [f"m{i % 9}.C{i}" for i in range(200)]
        for jobs in (1, 2, 3, 4, 8):
            seconds = {c: rng.choice([0, 0.5, 1, 3, 40]) for c in items if rng.random() < 0.8}
            plan = rut.pack(items, seconds, [], jobs)
            with self.subTest(jobs=jobs):
                self.assertEqual(sorted(c for b in plan for c in b), sorted(items))
                self.assertEqual(len(plan), jobs)
                for bucket in plan:
                    self.assertEqual(bucket, sorted(bucket, key=items.index))

    def test_unknown_classes_weigh_the_default(self):
        plan = rut.pack(["m.A", "m.B", "m.C"], {"m.A": 2 * rut.DEFAULT_SECONDS}, [], 2)
        self.assertEqual(plan, [["m.A"], ["m.B", "m.C"]])

    def test_together_share_a_bucket(self):
        plan = rut.pack(self.ITEMS, self.SECONDS, [["m.E", "m.A"], ["m.Gone"]], 2)
        self.assertEqual(sorted(c for b in plan for c in b), self.ITEMS)
        self.assertTrue(any({"m.A", "m.E"} <= set(b) for b in plan), plan)
        # The group weighs 6, so it goes first: A, E | B, C, then D on 6 < 7.
        self.assertEqual(plan, [["m.A", "m.D", "m.E"], ["m.B", "m.C"]])

    def test_one_job_runs_everything_in_the_discovered_order(self):
        self.assertEqual(rut.pack(self.ITEMS, self.SECONDS, [], 1), [self.ITEMS])
        self.assertEqual(rut.pack(self.ITEMS[:2], self.SECONDS, [], 8), [["m.A"], ["m.B"]])
        self.assertEqual(rut.pack([], self.SECONDS, [], 4), [])


class Names(unittest.TestCase):

    def test_a_module_or_its_class(self):
        test = fake("test_x.A.test_a")
        for names, want in ((["test_x"], True), (["test_x.A"], True), (["test_y", "test_x.A"], True),
                            (["test_x.AB"], False), (["test_xy"], False), (["test_x.A.test_a"], False), ([], False)):
            with self.subTest(names=names):
                self.assertEqual(rut.named(test, names), want)

    def test_a_module_that_failed_to_import(self):
        failed = next(rut.flatten(unittest.TestLoader().loadTestsFromName("no_such_module_anywhere")))
        for names, want in ((["no_such_module_anywhere"], True), (["no_such_module_anywhere.Cls"], True),
                            (["no_such_module"], False), (["unittest"], False)):
            with self.subTest(names=names):
                self.assertEqual(rut.named(failed, names), want)


class Jobs(unittest.TestCase):

    def test_jobs(self):
        cpus = min(rut.MAX_JOBS, rut.cpus())
        self.assertEqual(rut.jobs_wanted(None, None), cpus)
        self.assertEqual(rut.jobs_wanted(None, ""), cpus)
        self.assertEqual(rut.jobs_wanted(None, "3"), 3)
        self.assertEqual(rut.jobs_wanted(None, "64"), rut.MAX_JOBS)
        self.assertEqual(rut.jobs_wanted(None, "0"), 1)
        self.assertEqual(rut.jobs_wanted(2, "5"), 2)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(rut.jobs_wanted(None, "four"), cpus)
        self.assertIn("FLM_CI_UT_JOBS='four' is not a number", out.getvalue())

    def test_the_cpus_this_process_may_use(self):
        if hasattr(os, "sched_getaffinity"):
            self.assertEqual(rut.cpus(), len(os.sched_getaffinity(0)))
            with mock.patch.object(os, "sched_getaffinity", return_value={0, 1}):
                self.assertEqual(rut.jobs_wanted(None, None), 2)
        with mock.patch.object(os, "sched_getaffinity", side_effect=OSError, create=True), \
                mock.patch.object(os, "cpu_count", return_value=3):
            self.assertEqual(rut.cpus(), 3)


class FakeBucket:
    def __init__(self, lines: list):
        self.lines = [line.split("\t") for line in lines]

    def records(self) -> list:
        return self.lines


def fake(tid: str):
    """A stand-in for a discovered test: its id, its class and module."""
    module, cls, _ = tid.split(".")
    return type(cls, (), {"__module__": module, "__qualname__": cls, "id": lambda self: tid})()


class Compare(unittest.TestCase):
    TESTS = [fake("t1.A.test_a"), fake("t1.A.test_b"), fake("t1.B.test_c"), fake("t2.C.test_d")]

    def test_the_same_tests(self):
        buckets = [FakeBucket(["start\tt1.A.test_a", "end\tt1.A.test_a\t0.1", "start\tt1.A.test_b"]),
                   FakeBucket(["start\tt1.B.test_c", "start\tt2.C.test_d"])]
        self.assertEqual(rut.compare(self.TESTS, buckets), [])

    def test_a_test_that_did_not_run(self):
        why = rut.compare(self.TESTS, [FakeBucket(["start\tt1.A.test_a", "start\tt1.A.test_b",
                                                   "start\tt1.B.test_c"])])
        self.assertEqual(len(why), 1)
        self.assertIn("1 discovered test(s) did not run: t2.C.test_d", why[0])

    def test_a_test_run_twice_or_not_discovered(self):
        lines = ["start\t" + t.id() for t in self.TESTS]
        why = rut.compare(self.TESTS, [FakeBucket(lines), FakeBucket(["start\tt1.B.test_c", "start\tt9.Z.test_z"])])
        self.assertEqual(len(why), 1)
        self.assertIn("2 test(s) ran that discovery did not find, or ran twice: t1.B.test_c, t9.Z.test_z", why[0])

    def test_a_class_or_module_skipped_in_its_fixture_counts_as_run(self):
        buckets = [FakeBucket(["skipped\tt1.A", "start\tt1.B.test_c", "skipped\tt2"])]
        self.assertEqual(rut.compare(self.TESTS, buckets), [])
        self.assertIn("did not run: t1.A.test_a, t1.A.test_b",
                      rut.compare(self.TESTS, [FakeBucket(["skipped\tt1.B", "skipped\tt2"])])[0])

    def test_no_test_at_all(self):
        self.assertEqual(rut.compare([], []), ["discovery found no test"])


class Seconds(unittest.TestCase):

    def test_the_committed_file(self):
        data = json.loads(rut.SECONDS.read_text(encoding="utf-8"))
        self.assertEqual(set(data), {"_doc", "together", "seconds", "selector_full"})
        seconds, together = rut.load_seconds()
        self.assertEqual(len(seconds), len(data["seconds"]), "every value is a number of seconds, 0 or more")
        self.assertTrue(seconds)
        # Full mode: test_select's classes alone, each a class quick mode has.
        self.assertTrue(data["selector_full"])
        self.assertLessEqual(set(data["selector_full"]), set(data["seconds"]))
        self.assertEqual({c.split(".")[0] for c in data["selector_full"]}, {rut.SELECTOR_MODULE})
        full, _ = rut.load_seconds(full=True)
        self.assertEqual(set(full), set(seconds))
        self.assertGreater(full["test_select.Coverage"], seconds["test_select.Coverage"])
        # A "together" group names classes that exist: a renamed class would
        # quietly leave its group.
        classes = set()
        for path in HERE.glob("test_*.py"):
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.ClassDef):
                    classes.add(f"{path.stem}.{node.name}")
        for group in together:
            with self.subTest(group=group):
                self.assertGreater(len(group), 1)
                self.assertLessEqual(set(group), classes)

    def test_a_missing_or_broken_file_weighs_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            self.assertEqual(rut.load_seconds(path), ({}, []))
            for text in ("{", "[]", '{"seconds": [1]}'):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text):
                    self.assertEqual(rut.load_seconds(path), ({}, []))
            path.write_text('{"seconds": {"m.A": 2, "m.B": "x", "m.C": -1, "m.D": true}, "together": [["m.A", "m.B"]]}',
                            encoding="utf-8")
            self.assertEqual(rut.load_seconds(path), ({"m.A": 2.0}, [["m.A", "m.B"]]))

    def test_full_mode_weighs_test_selects_full_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            path.write_text(json.dumps({"seconds": {"test_select.Coverage": 0.02, "m.A": 2},
                                        "selector_full": {"test_select.Coverage": 20, "test_select.Bad": "x"}}),
                            encoding="utf-8")
            self.assertEqual(rut.load_seconds(path)[0], {"test_select.Coverage": 0.02, "m.A": 2.0})
            self.assertEqual(rut.load_seconds(path, full=True)[0], {"test_select.Coverage": 20.0, "m.A": 2.0})
        # test_select.py's own rule: anything but "quick", unset included.
        for env, want in (("quick", False), ("full", True), (None, True), ("", True)):
            with self.subTest(env=env):
                self.assertEqual(rut.selector_full(env), want)

    def test_write_keeps_the_doc_and_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            old = {"_doc": "why", "together": [["m.A", "m.B"]], "seconds": {"m.Old": 9},
                   "selector_full": {"test_select.C": 20}}
            path.write_text(json.dumps(old), encoding="utf-8")
            self.assertEqual(rut.write_seconds(path, {"m.B": 0.123, "m.A": 1.0}), "seconds")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                             {**old, "seconds": {"m.A": 1.0, "m.B": 0.12}})

    def test_write_in_full_mode_or_for_some_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.json"
            old = {"_doc": "why", "together": [], "seconds": {"m.A": 1, "test_select.C": 0.1},
                   "selector_full": {"test_select.C": 20, "test_select.Gone": 3}}
            path.write_text(json.dumps(old), encoding="utf-8")
            # Full mode: test_select's classes alone, into selector_full.
            measured = {"m.A": 5.0, "test_select.C": 25.0, "test_select.D": 1.0}
            self.assertEqual(rut.write_seconds(path, measured, full=True), "selector_full")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                             {**old, "selector_full": {"test_select.C": 25.0, "test_select.D": 1.0}})
            # A run of some classes (NAME ...) writes over those it measured.
            path.write_text(json.dumps(old), encoding="utf-8")
            rut.write_seconds(path, {"test_select.C": 30.0}, full=True, partial=True)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["selector_full"],
                             {"test_select.C": 30.0, "test_select.Gone": 3})
            rut.write_seconds(path, {"m.B": 2.0}, partial=True)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["seconds"],
                             {"m.A": 1, "m.B": 2.0, "test_select.C": 0.1})


TEST_OK = """\
import unittest


class Fine(unittest.TestCase):
    def test_one(self):
        print("printed by a test")

    @unittest.skip("not here")
    def test_skipped(self):
        pass


class AlsoFine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.value = 2

    def test_two(self):
        self.assertEqual(self.value, 2)
"""
TEST_BAD = """\
import unittest


class Bad(unittest.TestCase):
    def test_wrong(self):
        self.assertEqual(1, 2, "one is not two")
"""
TEST_IMPORT_ERROR = """\
import no_such_module_anywhere  # noqa: F401
"""
TEST_SKIPPED_CLASS = """\
import unittest


class NotHere(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raise unittest.SkipTest("no git here")

    def test_never(self):
        raise AssertionError("must not run")
"""
TEST_STEP_FILES = """\
import os
import unittest


class Writes(unittest.TestCase):
    def test_writes_its_step_files(self):
        for name in ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "GITHUB_ENV"):
            path = os.environ[name]
            self.assertNotIn(path, os.environ["STEP_FILES_OF_THE_STEP"].split(os.pathsep))
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("### a fixture's section\\n")
        del os.environ["GITHUB_STEP_SUMMARY"]
"""
TEST_HANG = """\
import time
import unittest


class Hang(unittest.TestCase):
    def test_sleeps(self):
        time.sleep(120)

    def test_then(self):
        pass
"""
TEST_CRASH = """\
import os
import signal
import unittest


class Crash(unittest.TestCase):
    def test_exits(self):
        if os.environ["CRASH"] == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        os._exit(0)

    def test_then(self):
        pass
"""


class EndToEnd(unittest.TestCase):
    """The script on a small tree of test modules, as Build and Test runs
    it on ci (--dir: another directory, for these tests only)."""

    def tree(self, seconds: dict = None, **modules: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ci = Path(tmp.name) / "script" / "ci"
        ci.mkdir(parents=True)
        for name, text in modules.items():
            (ci / f"{name}.py").write_text(textwrap.dedent(text), encoding="utf-8")
        (ci / "seconds.json").write_text(json.dumps({"_doc": "", "together": [], "seconds": seconds or {}}),
                                         encoding="utf-8")
        return ci

    def run_tool(self, ci: Path, *args: str, actions: bool = False) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_ACTIONS", "FLM_CI_UT_JOBS")}
        if actions:
            env["GITHUB_ACTIONS"] = "true"
        return subprocess.run([sys.executable, str(HERE / "run_unit_tests.py"), "--dir", str(ci),
                               "--seconds", str(ci / "seconds.json"), *args],
                              capture_output=True, text=True, env=env, cwd=ci.parent, timeout=120)

    def test_passing_tests(self):
        ci = self.tree(test_ok=TEST_OK, test_skip=TEST_SKIPPED_CLASS)
        for jobs in ("1", "2", "8"):
            with self.subTest(jobs=jobs):
                res = self.run_tool(ci, "--jobs", jobs)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn("run_unit_tests: 4 tests in 3 classes", res.stdout)
                # NotHere's setUpClass skipped it: no test of it ended.
                self.assertRegex(res.stdout, r"(?m)^run_unit_tests: \d process\(es\), [\d.]+ s in all; 2 ok, 1 skip$")
                self.assertIn("printed by a test", res.stdout)
                self.assertNotIn("::error::", res.stdout)

    def test_a_failure_fails_the_run_and_the_alert_names_it(self):
        # test_bad.Bad alone in a bucket: it weighs more than the others.
        ci = self.tree({"test_bad.Bad": 5}, test_ok=TEST_OK, test_bad=TEST_BAD)
        res = self.run_tool(ci, "--jobs", "2", actions=True)
        self.assertEqual(res.returncode, 1, res.stdout)
        out = res.stdout
        # unittest's own lines, unprefixed; the failed bucket's not folded.
        self.assertRegex(out, r"(?m)^FAIL: test_wrong \(test_bad\.Bad(\.test_wrong)?\)$")
        self.assertRegex(out, r"(?m)^AssertionError: 1 != 2 : one is not two$")
        self.assertRegex(out, r"(?m)^::group::bucket 2: 2 classes, 3 tests, passed in [\d.]+ s \(estimate 2\.0 s\)$")
        self.assertRegex(out, r"(?m)^run_unit_tests: bucket 1: 1 classes, 1 tests, FAILED in [\d.]+ s "
                              r"\(estimate 5\.0 s\)$")
        self.assertIn("::error::run_unit_tests: bucket(s) 1 failed", out)
        self.assertRegex(out, r"(?m)^run_unit_tests: 2 process\(es\), [\d.]+ s in all; 1 FAIL, 2 ok, 1 skip$")
        failures = ci_alert.parse_log("ci-checks", out, STEP)
        self.assertEqual([(f.suite, f.case) for f in failures], [("job", f"{STEP}: unit tests")])
        self.assertIn("test_bad.Bad.test_wrong", failures[0].detail)

    def test_each_bucket_writes_step_files_of_its_own(self):
        """A test that writes to $GITHUB_STEP_SUMMARY and the like while they
        are set writes into its bucket's files, never the step's."""
        ci = self.tree(test_ok=TEST_OK, test_files=TEST_STEP_FILES)
        real = {name: ci.parent / f"real-{name.lower()}" for name in ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT",
                                                                      "GITHUB_ENV")}
        for path in real.values():
            path.write_text("", encoding="utf-8")
        for jobs in ("1", "3"):
            with self.subTest(jobs=jobs), mock.patch.dict(os.environ, {
                    **{k: str(v) for k, v in real.items()},
                    "STEP_FILES_OF_THE_STEP": os.pathsep.join(str(v) for v in real.values())}):
                res = self.run_tool(ci, "--jobs", jobs)
                self.assertEqual(res.returncode, 0, res.stdout)
                self.assertRegex(res.stdout, r"(?m)^run_unit_tests: \d process\(es\), [\d.]+ s in all; 3 ok, 1 skip$")
                self.assertEqual({k: v.read_text(encoding="utf-8") for k, v in real.items()},
                                 dict.fromkeys(real, ""))

    def test_a_module_that_fails_to_import_fails_the_run(self):
        ci = self.tree(test_ok=TEST_OK, test_broken=TEST_IMPORT_ERROR)
        res = self.run_tool(ci, "--jobs", "2")
        self.assertEqual(res.returncode, 1, res.stdout)
        self.assertRegex(res.stdout, r"(?m)^ERROR: test_broken \(unittest\.loader\._FailedTest(\.test_broken)?\)$")
        self.assertIn("No module named 'no_such_module_anywhere'", res.stdout)
        self.assertNotIn("did not run", res.stdout)

    def errors(self, out: str) -> list:
        return [line for line in out.splitlines() if line.startswith("::error::")]

    def alert(self, out: str) -> list:
        """ci_alert.py's failures for this output as the job's log has it
        (GitHub writes a ::error:: command as a ##[error] line)."""
        return [(f.suite, f.case) for f in ci_alert.parse_log("ci-checks", out.replace("::error::", "##[error]"),
                                                              STEP)]

    def test_a_hang_is_stopped_and_named(self):
        ci = self.tree({"test_hang.Hang": 5}, test_ok=TEST_OK, test_hang=TEST_HANG)
        res = self.run_tool(ci, "--jobs", "2", "--timeout", "3")
        self.assertEqual(res.returncode, 1, res.stdout)
        # The hang first, the test after it that did not run next: the
        # alert names the test that hung.
        self.assertEqual(self.errors(res.stdout), [
            "::error::run_unit_tests: bucket 1 did not end within 3 s; it was in test_hang.Hang.test_sleeps",
            "::error::run_unit_tests: 1 discovered test(s) did not run: test_hang.Hang.test_then",
            "::error::run_unit_tests: bucket(s) 1 failed: see their output above"])
        self.assertIn("bucket 2: 2 classes, 3 tests, passed", res.stdout)
        self.assertEqual(self.alert(res.stdout), [
            ("job", f"{STEP}: run_unit_tests: bucket # did not end within # s; it was in test_hang.Hang.test_sleeps")])

    def test_a_process_that_stops_in_a_test_fails_the_run(self):
        """A test that exits the process, even with 0, or a process killed
        (a crash): the bucket fails, named by the test it was in."""
        ci = self.tree({"test_crash.Crash": 5}, test_ok=TEST_OK, test_crash=TEST_CRASH)
        for crash, how, code, key in (("exit", "exit 0", "0", "exit #"),
                                      ("kill", "killed by signal 9", "-9", "killed by signal #")):
            with self.subTest(crash=crash), mock.patch.dict(os.environ, {"CRASH": crash}):
                res = self.run_tool(ci, "--jobs", "2", actions=True)
                self.assertEqual(res.returncode, 1, res.stdout)
                self.assertEqual(self.errors(res.stdout)[0],
                                 f"::error::run_unit_tests: bucket 1 ended ({how}) before its tests were done; it was "
                                 "in test_crash.Crash.test_exits")
                # Not folded, as a failed bucket's output.
                self.assertRegex(res.stdout, r"(?m)^run_unit_tests: bucket 1: 1 classes, 2 tests, FAILED in ")
                self.assertRegex(res.stdout, rf"(?m)^  bucket 1: +1 classes, +2 tests, .*, exit {code}, stopped early$")
                self.assertEqual(self.alert(res.stdout), [
                    ("job", f"{STEP}: run_unit_tests: bucket # ended ({key}) before its tests were done; it was in "
                            "test_crash.Crash.test_exits")])

    def test_the_classes_it_was_given_are_the_ones_it_runs(self):
        """--child runs the discovered tests of its classes, no other."""
        ci = self.tree(test_ok=TEST_OK, test_bad=TEST_BAD)
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp) / "record.tsv"
            res = subprocess.run([sys.executable, str(HERE / "run_unit_tests.py"), "--dir", str(ci), "--child",
                                  str(record), "test_ok.AlsoFine"], capture_output=True, text=True, timeout=60)
            self.assertEqual(res.returncode, 0, res.stderr)
            records = [r.split("\t") for r in record.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r[:2] for r in records], [["start", "test_ok.AlsoFine.test_two"],
                                                        ["end", "test_ok.AlsoFine.test_two"], ["done", "1"]])
            self.assertEqual(records[1][3], "ok")

    def test_names_run_their_tests_alone(self):
        ci = self.tree(test_ok=TEST_OK, test_bad=TEST_BAD, test_skip=TEST_SKIPPED_CLASS)
        res = self.run_tool(ci, "--jobs", "2", "test_ok.AlsoFine", "test_skip")
        self.assertEqual(res.returncode, 0, res.stdout)
        self.assertIn("run_unit_tests: only test_ok.AlsoFine test_skip\n", res.stdout)
        self.assertIn("run_unit_tests: 2 tests in 2 classes", res.stdout)
        self.assertRegex(res.stdout, r"(?m)^run_unit_tests: 2 process\(es\), [\d.]+ s in all; 1 ok$")

    def test_a_name_that_matches_no_test_fails(self):
        ci = self.tree(test_ok=TEST_OK)
        res = self.run_tool(ci, "test_ok", "test_ok.Gone", "test_gone")
        self.assertEqual(res.returncode, 1, res.stdout)
        self.assertIn("::error::run_unit_tests: no discovered test module or class is test_ok.Gone, test_gone",
                      res.stdout)

    def test_a_named_module_that_fails_to_import_fails(self):
        ci = self.tree(test_ok=TEST_OK, test_broken=TEST_IMPORT_ERROR)
        res = self.run_tool(ci, "test_broken.Wanted")
        self.assertEqual(res.returncode, 1, res.stdout)
        self.assertRegex(res.stdout, r"(?m)^ERROR: test_broken \(unittest\.loader\._FailedTest(\.test_broken)?\)$")

    def test_items_are_classes(self):
        self.assertEqual(rut.item_of(self), "test_run_unit_tests.EndToEnd")
        # A module that fails to import is a test of the loader's, its own item.
        failed = list(rut.flatten(unittest.TestLoader().loadTestsFromName("no_such_module_anywhere")))
        self.assertEqual([rut.item_of(t) for t in failed], ["unittest.loader._FailedTest.no_such_module_anywhere"])


class Workflow(unittest.TestCase):
    """ci-checks runs the CI unit tests through this script, in the step
    the alerts name (ci_alert.py), with the drift check beside them."""

    def test_the_unit_test_step(self):
        block = step(ci_checks(), STEP)
        self.assertIn("python3 ci/run_unit_tests.py", block)
        self.assertNotIn("unittest discover", block)
        self.assertIn("working-directory: .github/script", block)
        self.assertIn("export FLM_CI_SELECTOR_TESTS", block)

    def test_the_drift_check_runs_beside_the_unit_tests(self):
        job = ci_checks()
        start = step(job, "Start the manifest selector drift check")
        report = step(job, "Manifest selector drift (shadow, warns only)")
        self.assertLess(job.index(start), job.index(STEP))
        self.assertLess(job.index(STEP), job.index(report))
        for block in (start, report):
            with self.subTest(step=block.split("\n", 1)[0]):
                self.assertIn("continue-on-error: true", block)
                self.assertIn("${RUNNER_TEMP}/selector-drift", block)
                self.assertRegex(" ".join(block.split()), r"if: (>- )?\$\{\{ vars\.CI_SELECTOR != 'legacy'")
        self.assertIn("FLM_CI_SELECTOR_TESTS=full timeout 600 python3 -m unittest discover -s ci "
                      "-p test_select.py -t ci", start)
        self.assertIn("steps.drift.outcome == 'success'", " ".join(report.split()))
        self.assertIn("timeout-minutes: 10", report)
        self.assertIn('echo "::warning::${msg}"', report)


if __name__ == "__main__":
    unittest.main()
