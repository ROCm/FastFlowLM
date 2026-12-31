# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for early_exit.py, the NPU start gate (its rules, the switch past
its delete_by, its paging, how it fails open, its GitHub API client), and
for its wiring in Build and Test (build-and-test.yml): the two anchored
steps in every NPU test job but the install tests, their permissions, the
switch CI_NPU_EARLY_EXIT and the outage lever CI_PR_FAIL_FAST.

    python -m unittest test_early_exit
"""

from __future__ import annotations

import ast
import base64
import contextlib
import datetime
import http.server
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import ci_select  # noqa: E402
import early_exit as ee  # noqa: E402
import test_merge_queue as tmq  # noqa: E402  (the workflow's text and GitHub's expressions)
import test_switches  # noqa: E402  (how it dates a commit against a delete_by)

REPO = "ROCm/FastFlowLM"
REPO_ROOT = HERE.parents[2]
WORKFLOW = REPO_ROOT / ".github/workflows/build-and-test.yml"
RUN, ATTEMPT = 4242, 1
ATTEMPT_JOBS = f"actions/runs/{RUN}/attempts/{ATTEMPT}/jobs"
MAIN_RUNS = "actions/workflows/build-and-test.yml/runs"
UNIT_TESTS = "Test change detection and the test plan"
# The commit under test (GITHUB_SHA) and the manifest read at it.
SHA = "0123456789abcdef0123456789abcdef01234567"
CONTENTS = "contents/.github/ci/manifest.yml"
UTC = datetime.timezone.utc

# ci-checks' steps as the jobs API lists them (build-and-test.yml's, and
# the runner's own).
CI_STEPS = ("Set up job", "Checkout code", "Decide the CI unit-test scope", "Check npu_test imports on Linux",
            "Start the manifest selector drift check", UNIT_TESTS, "Manifest selector drift (shadow, warns only)",
            "Check for internal references", "Check sampler penalty defaults", "Post Checkout code", "Complete job")
# The steps whose failure stops nothing: the checkout (a runner or the
# network), the continue-on-error ones, the runner's own, and any other.
NOT_TRIGGERS = ("Set up job", "Checkout code", "Decide the CI unit-test scope",
                "Start the manifest selector drift check", "Manifest selector drift (shadow, warns only)",
                "Post Checkout code", "Complete job", "A step added later")
LINUX_JOBS = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-lin-source-portable", "test-lin-extension-xrt",
              "test-lin-extension-hrx")
WINDOWS_JOBS = ("test-win-xrt", "test-win-hipep", "test-win-hrx", "test-win-source", "test-win-extension-xrt",
                "test-win-extension-hrx")
GATE_IF = ("${{ github.event_name == 'pull_request' && github.run_attempt == '1' "
           "&& vars.CI_NPU_EARLY_EXIT != 'off' && env.PART_RUNS != 'false' }}")


def step(name: str, conclusion="success", status: str = "completed") -> dict:
    return {"name": name, "status": status, "conclusion": conclusion, "number": 1}


def ci_job(failed=(), running_from: str | None = None, conclusions: dict | None = None, job_id: int = 2,
           steps: tuple = CI_STEPS) -> dict:
    """ci-checks: each step passed but those failed (later steps skipped,
    as GitHub skips them), or, with running_from, the job still running:
    that step in progress and the ones after it queued."""
    out, after, running = [], False, False
    for name in steps:
        if name == running_from:
            running = True
            out.append(step(name, None, "in_progress"))
            continue
        if running:
            out.append(step(name, None, "queued"))
            continue
        conclusion = (conclusions or {}).get(name)
        if conclusion is None:
            conclusion = "failure" if name in failed else ("skipped" if after and name not in
                                                           ("Post Checkout code", "Complete job") else "success")
        after = after or conclusion == "failure"
        out.append(step(name, conclusion))
    if running:
        return {"id": job_id, "name": "ci-checks", "status": "in_progress", "conclusion": None, "steps": out}
    failed_any = any(s["conclusion"] == "failure" for s in out)
    return {"id": job_id, "name": "ci-checks", "status": "completed",
            "conclusion": "failure" if failed_any else "success", "steps": out}


def npu_job(name: str, job_id: int, conclusion=None, test=None, status: str | None = None) -> dict:
    """An NPU test job: its Test step concluded test (None: not concluded,
    as a lost runner leaves it)."""
    steps = [step("Set up job"), step("Checkout test scripts"), step("NPU start gate"),
             step("Not run (NPU start gate)", "skipped"), step("Download package"), step("Prepare package"),
             step("Test", test, "completed" if test else "in_progress")]
    return {"id": job_id, "name": name, "status": status or ("completed" if conclusion else "in_progress"),
            "conclusion": conclusion, "steps": steps}


def other_job(name: str, job_id: int) -> dict:
    return {"id": job_id, "name": name, "status": "completed", "conclusion": "success",
            "steps": [step("Set up job"), step("Complete job")]}


def attempt(ci: dict | None, *more: dict, filler: int = 0, ci_at: int = 1) -> list:
    """This attempt's jobs: changes, ci-checks at position ci_at (from 0),
    filler builds, then more."""
    jobs = [other_job("changes", 1)] + [other_job(f"Build {n} / build", 100 + n) for n in range(filler)]
    if ci is not None:
        jobs.insert(ci_at, ci)
    return jobs + list(more)


def main_run(run_id: int, event: str = "push", created: str = "2026-12-27T10:00:00Z", status: str = "completed",
             title: str = "a commit", branch: str = "main") -> dict:
    return {"id": run_id, "event": event, "head_branch": branch, "status": status, "created_at": created,
            "display_title": title}


def page(items: list, params: dict) -> dict:
    per, at = int(params["per_page"]), int(params["page"])
    return {"total_count": len(items), "jobs": items[(at - 1) * per:at * per]}


def manifest(**deadlines) -> str:
    """A manifest whose switches: hold these, each with its delete_by (None:
    null), around the other keys a switch and the file have."""
    lines = ["version: 1", "rules:", "  - {paths: [\"x\"], impact: docs}", "# D7: every dual-path switch",
             "switches:"]
    for name, due in deadlines.items():
        lines += [f"  # {name}'s comment", f"  {name}:", "    values: [\"off\", \"on\"]", "    default: \"on\"",
                  f"    delete_by: {json.dumps(due) if due else 'null'}", "    note: \"delete_by: 2000-01-01\"",
                  "    owner: someone"]
    lines += ["", "variables:", "  CI_X: \"a variable\""]
    return "\n".join(lines) + "\n"


# The manifest the fake API answers by default: no switch near its delete_by.
NO_LAPSE = manifest(CI_LATER="2099-01-01", CI_MQ_LIVE=None)


def contents(text: str) -> dict:
    """The contents API's answer for a file: base64, 60 characters a line."""
    data = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return {"type": "file", "path": ".github/ci/manifest.yml", "encoding": "base64", "size": len(text),
            "content": "".join(data[i:i + 60] + "\n" for i in range(0, len(data), 60))}


def at(text: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))


class FakeApi:
    """GitHub's REST API as the gate reads it: this attempt's jobs, main's
    runs by event (main: event -> runs, newest first), each such run's
    latest jobs (main_jobs: run id -> jobs) and the manifest at a commit
    (manifest: its text). fail: path -> an exception to raise. calls: each
    (path, params) asked."""

    def __init__(self, jobs: list, main: dict | None = None, main_jobs: dict | None = None,
                 fail: dict | None = None, manifest: str = NO_LAPSE):
        self.jobs, self.main, self.main_jobs = list(jobs), dict(main or {}), dict(main_jobs or {})
        self.fail = dict(fail or {})
        self.manifest = manifest
        self.calls: list = []

    def get(self, path: str, params: dict | None = None):
        params = dict(params or {})
        self.calls.append((path, params))
        if path in self.fail:
            raise self.fail[path]
        if path == ATTEMPT_JOBS:
            return page(self.jobs, params)
        if path == MAIN_RUNS:
            runs = self.main.get(params.get("event"), [])
            return {"total_count": len(runs), "workflow_runs": runs[:int(params["per_page"])]}
        m = re.fullmatch(r"actions/runs/([0-9]+)/jobs", path)
        if m and params.get("filter") == "latest":
            return page(self.main_jobs.get(int(m.group(1)), []), params)
        if path == CONTENTS and params.get("ref"):
            return contents(self.manifest)
        raise ee.GateError(f"GitHub API {path}: HTTP 404")

    def paths(self) -> list:
        return [path for path, _ in self.calls]


def green_main(step_name: str = UNIT_TESTS) -> tuple:
    """(main, main_jobs): main's newest push run and nightly passed every
    step of ci-checks."""
    return ({"push": [main_run(900)], "schedule": [main_run(800, "schedule")]},
            {900: attempt(ci_job()), 800: attempt(ci_job())})


def gate(api, mode: str = "on", fail_fast: str = "", output: bool = True, argv: list | None = None,
         env: dict | None = None, now: datetime.datetime | None = None) -> tuple:
    """main() on api, with GITHUB_SHA set (env may change it) and now as
    the time (the clock's when None): (its exit code, what it printed, its
    outputs)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "output"
        out.write_text("", encoding="utf-8")
        if argv is None:
            argv = ["--repository", REPO, "--run-id", str(RUN), "--run-attempt", str(ATTEMPT), "--mode", mode,
                    "--fail-fast", fail_fast] + (["--github-output"] if output else [])
        printed = io.StringIO()
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out), "GITHUB_SHA": SHA, **(env or {})}), \
                contextlib.redirect_stdout(printed):
            code = ee.main(argv, api=api, now=now)
        written = out.read_text(encoding="utf-8")
    outputs = dict(line.split("=", 1) for line in written.splitlines())
    return code, printed.getvalue(), outputs


def gate_lines(printed: str) -> list:
    return [line for line in printed.splitlines() if line.startswith(ee.PREFIX)]


class RuleA(unittest.TestCase):
    """A failed check of ci-checks stops the job; nothing else of it does."""

    def stopped(self, jobs: list, **kw) -> tuple:
        main, main_jobs = green_main()
        return gate(FakeApi(jobs, main, main_jobs), **kw)

    def test_each_check_stops(self):
        self.assertEqual(len(ee.TRIGGER_STEPS), 4)
        for name in ee.TRIGGER_STEPS:
            with self.subTest(step=name):
                code, printed, outputs = self.stopped(attempt(ci_job(failed=(name,))))
                self.assertEqual(code, 0)
                self.assertEqual(outputs, {"stop": "true", "reason": f"ci-checks failed its step '{name}'"})
                self.assertEqual(gate_lines(printed), [f"NPU start gate: stop: ci-checks failed its step '{name}'"])

    def test_no_other_step_stops(self):
        # The checkout, the scope and drift steps (which continue on error),
        # the runner's own, and a step no one has named here.
        for name in NOT_TRIGGERS:
            with self.subTest(step=name):
                ci = ci_job(conclusions={name: "failure"}, steps=CI_STEPS + ("A step added later",))
                code, printed, outputs = self.stopped(attempt(ci))
                self.assertEqual((code, outputs), (0, {}))
                self.assertRegex(gate_lines(printed)[0], r"^NPU start gate: no stop: ci-checks \(completed\) has "
                                                         r"failed none of its checks$")

    def test_a_passing_or_skipped_check_stops_nothing(self):
        # A documentation change's scope skips the unit tests; a checkout
        # that failed skips every check after it.
        for ci in (ci_job(), ci_job(conclusions={UNIT_TESTS: "skipped"}), ci_job(failed=("Checkout code",))):
            with self.subTest(ci=[s["conclusion"] for s in ci["steps"]]):
                self.assertEqual(self.stopped(attempt(ci))[2], {})

    def test_while_ci_checks_still_runs(self):
        # The unit tests failed and the scans after them are queued: ci-checks
        # has not concluded yet, and the job stops already.
        ci = ci_job(conclusions={UNIT_TESTS: "failure"}, running_from="Manifest selector drift (shadow, warns only)")
        self.assertEqual(ci["conclusion"], None)
        code, printed, outputs = self.stopped(attempt(ci))
        self.assertEqual(outputs["stop"], "true")
        # A check still running stops nothing yet.
        ci = ci_job(running_from=UNIT_TESTS)
        code, printed, outputs = self.stopped(attempt(ci))
        self.assertEqual(outputs, {})
        self.assertIn("ci-checks (in_progress) has failed none of its checks", printed)

    def test_shadow_never_stops(self):
        for mode in ("shadow", "", "off", "true", "yes"):
            with self.subTest(mode=mode):
                code, printed, outputs = self.stopped(attempt(ci_job(failed=(UNIT_TESTS,))), mode=mode)
                self.assertEqual((code, outputs), (0, {}))
                self.assertIn(f"::notice title=NPU start gate (shadow)::would stop: ci-checks failed its step "
                              f"'{UNIT_TESTS}'\n", printed)
                self.assertEqual(gate_lines(printed), [
                    f"NPU start gate: would stop (shadow, CI_NPU_EARLY_EXIT is not on): ci-checks failed its step "
                    f"'{UNIT_TESTS}'"])
        # "on" in any case, as GitHub compares the variable.
        self.assertEqual(self.stopped(attempt(ci_job(failed=(UNIT_TESTS,))), mode=" On ")[2]["stop"], "true")

    def test_no_output_without_the_flag(self):
        code, printed, outputs = self.stopped(attempt(ci_job(failed=(UNIT_TESTS,))), output=False)
        self.assertEqual((code, outputs), (0, {}))
        self.assertEqual(len(gate_lines(printed)), 1)

    def test_one_line_each_time(self):
        # And a notice when it would stop in shadow, a warning when it fails
        # open (no ci-checks job), nothing else.
        cases = ((attempt(ci_job()), ()), (attempt(ci_job(failed=(UNIT_TESTS,))), ("shadow",)),
                 (attempt(None), ("on", "shadow")))
        for jobs, annotated in cases:
            for mode in ("on", "shadow"):
                with self.subTest(jobs=len(jobs), mode=mode):
                    printed = self.stopped(jobs, mode=mode)[1]
                    self.assertEqual(len(gate_lines(printed)), 1)
                    others = [line for line in printed.splitlines() if not line.startswith(ee.PREFIX)]
                    self.assertEqual(len(others), 1 if mode in annotated else 0, others)
                    self.assertFalse([line for line in others if not line.startswith(
                        ("::notice title=NPU start gate (shadow)::would stop: ", ee.FAILED_OPEN))])

    def test_one_line(self):
        self.assertEqual(ee.one_line("a\nb\r\n  c\td\x00e"), "a b c d e")
        self.assertEqual(len(ee.one_line("x" * 1000)), ee.LINE_CHARS)
        self.assertTrue(ee.one_line("x" * 1000).endswith("..."))
        self.assertEqual(ee.notice_data("50% done\n"), "50%25 done%0A")


class MainRed(unittest.TestCase):
    """A check main's newest push run or nightly failed too stops nothing."""

    def run_gate(self, main: dict, main_jobs: dict, failed=(UNIT_TESTS,)) -> tuple:
        api = FakeApi(attempt(ci_job(failed=failed)), main, main_jobs)
        return api, gate(api)

    def test_the_same_check_red_on_main(self):
        for event in ("push", "schedule"):
            with self.subTest(event=event):
                main, main_jobs = green_main()
                red = 900 if event == "push" else 800
                main_jobs[red] = attempt(ci_job(failed=(UNIT_TESTS,)))
                api, (code, printed, outputs) = self.run_gate(main, main_jobs)
                self.assertEqual((code, outputs), (0, {}))
                kind = "push run" if event == "push" else "nightly"
                self.assertEqual(gate_lines(printed), [
                    f"NPU start gate: no stop: ci-checks failed '{UNIT_TESTS}' (main's {kind} {red} failed it too)"])
                # Main's run said it: the manifest is not read.
                self.assertNotIn(CONTENTS, api.paths())

    def test_the_question_asked(self):
        main, main_jobs = green_main()
        api, (_, _, outputs) = self.run_gate(main, main_jobs)
        self.assertEqual(outputs["stop"], "true")
        asked = [params for path, params in api.calls if path == MAIN_RUNS]
        self.assertEqual(asked, [{"branch": "main", "event": event, "status": "completed", "per_page": 10}
                                 for event in ("push", "schedule")])
        jobs = [(path, params) for path, params in api.calls if path.endswith("/jobs") and path != ATTEMPT_JOBS]
        self.assertEqual(jobs, [(f"actions/runs/{run}/jobs", {"filter": "latest", "per_page": 50, "page": 1})
                                for run in (900, 800)])

    def test_another_check_red_on_main_stops(self):
        main, main_jobs = green_main()
        main_jobs[900] = attempt(ci_job(failed=("Check for internal references",)))
        main_jobs[800] = attempt(ci_job(failed=("Check sampler penalty defaults",)))
        self.assertEqual(self.run_gate(main, main_jobs)[1][2]["stop"], "true")

    def test_each_failed_check_on_its_own(self):
        # Main is red at the first check the pull request failed, not at the
        # second: the second stops it.
        main, main_jobs = green_main()
        main_jobs[900] = attempt(ci_job(failed=("Check npu_test imports on Linux",)))
        failed = ("Check npu_test imports on Linux", "Check for internal references")
        ci = ci_job(conclusions={name: "failure" for name in failed})
        api = FakeApi(attempt(ci), main, main_jobs)
        self.assertEqual(gate(api)[2]["reason"], "ci-checks failed its step 'Check for internal references'")

    def test_walking_back(self):
        # The newest runs say nothing of the step: a documentation change's
        # scope skipped it, a ci-checks that failed at its checkout skipped
        # it, a cancelled run has no ci-checks, a run's ci-checks lacks the
        # step. The first that concluded it decides.
        quiet = {901: attempt(ci_job(conclusions={UNIT_TESTS: "skipped"})),
                 902: attempt(ci_job(failed=("Checkout code",))),
                 903: attempt(None),
                 904: attempt(ci_job(steps=tuple(s for s in CI_STEPS if s != UNIT_TESTS)))}
        for decides, stop in (("failure", None), ("success", "true")):
            with self.subTest(decides=decides):
                runs = [main_run(n, created=f"2026-12-27T1{9 - i}:00:00Z") for i, n in enumerate((901, 902, 903, 904,
                                                                                                    905))]
                main_jobs = dict(quiet)
                main_jobs[905] = attempt(ci_job(conclusions={UNIT_TESTS: decides}))
                main_jobs[800] = attempt(ci_job())
                api, (_, _, outputs) = self.run_gate({"push": runs, "schedule": [main_run(800, "schedule")]},
                                                     main_jobs)
                self.assertEqual(outputs.get("stop"), stop)
                self.assertIn("actions/runs/905/jobs", api.paths())

    def test_at_most_five_runs(self):
        runs = [main_run(901 + i, created=f"2026-12-27T1{9 - i}:00:00Z") for i in range(6)]
        main_jobs = {r["id"]: attempt(ci_job(conclusions={UNIT_TESTS: "skipped"})) for r in runs}
        main_jobs[906] = attempt(ci_job(failed=(UNIT_TESTS,)))  # the sixth: never read
        main_jobs[800] = attempt(ci_job())
        api, (_, _, outputs) = self.run_gate({"push": runs, "schedule": [main_run(800, "schedule")]}, main_jobs)
        self.assertEqual(outputs["stop"], "true")
        self.assertNotIn("actions/runs/906/jobs", api.paths())
        self.assertIn("actions/runs/905/jobs", api.paths())

    def test_newest_first_and_completed_main_runs_only(self):
        # The API's order is not relied on; a run of another branch or event,
        # or one still running, is passed over.
        runs = [main_run(901, created="2026-12-26T10:00:00Z"), main_run(902, created="2026-12-27T10:00:00Z"),
                main_run(903, created="2026-12-28T10:00:00Z", status="in_progress"),
                main_run(904, created="2026-12-28T11:00:00Z", branch="feature"),
                main_run(905, event="pull_request", created="2026-12-28T12:00:00Z")]
        main_jobs = {901: attempt(ci_job(failed=(UNIT_TESTS,))), 902: attempt(ci_job()), 800: attempt(ci_job()),
                     903: attempt(ci_job(failed=(UNIT_TESTS,))), 904: attempt(ci_job(failed=(UNIT_TESTS,))),
                     905: attempt(ci_job(failed=(UNIT_TESTS,)))}
        api, (_, _, outputs) = self.run_gate({"push": runs, "schedule": [main_run(800, "schedule")]}, main_jobs)
        self.assertEqual(outputs["stop"], "true")
        self.assertEqual([p for p in api.paths() if p.startswith("actions/runs/9")], ["actions/runs/902/jobs"])

    def test_the_weekly_run_is_passed_over(self):
        weekly = main_run(801, "schedule", created="2026-12-27T13:43:00Z", title=ee.WEEKLY_TITLE)
        nightlies = [weekly] + [main_run(802 + i, "schedule", created=f"2026-12-2{6 - i}T06:17:00Z")
                                for i in range(5)]
        main_jobs = {r["id"]: attempt(ci_job(conclusions={UNIT_TESTS: "skipped"})) for r in nightlies}
        main_jobs[801] = attempt(ci_job(failed=(UNIT_TESTS,)))
        main_jobs[806] = attempt(ci_job(failed=(UNIT_TESTS,)))  # the fifth nightly but the weekly run
        main_jobs[900] = attempt(ci_job())
        api, (_, printed, outputs) = self.run_gate({"push": [main_run(900)], "schedule": nightlies}, main_jobs)
        self.assertEqual(outputs, {})
        self.assertIn("main's nightly 806 failed it too", printed)
        self.assertNotIn("actions/runs/801/jobs", api.paths())

    def test_no_main_runs(self):
        api, (_, _, outputs) = self.run_gate({}, {})
        self.assertEqual(outputs["stop"], "true")


class Deadline(unittest.TestCase):
    """A switch past its delete_by fails every pull request's unit tests
    (test_switches.py dates the run by its test merge commit) before any
    run of main's: while the manifest at the commit under test has one, the
    unit tests' failure stops nothing."""

    LAPSED = manifest(CI_OLD="2027-01-11", CI_LATER="2027-01-25", CI_MQ_LIVE=None)

    def run_gate(self, now: str, failed=(UNIT_TESTS,), text: str | None = None, main: tuple | None = None,
                 env: dict | None = None) -> tuple:
        main_, main_jobs = main or green_main()
        api = FakeApi(attempt(ci_job(failed=failed)), main_, main_jobs, manifest=text or self.LAPSED)
        return api, gate(api, now=at(now), env=env)

    def test_a_switch_past_its_delete_by(self):
        api, (code, printed, outputs) = self.run_gate("2027-01-12T00:00:00Z")
        self.assertEqual((code, outputs), (0, {}))
        self.assertEqual(gate_lines(printed), [
            f"NPU start gate: no stop: ci-checks failed '{UNIT_TESTS}' (switch CI_OLD is past its delete_by "
            "2027-01-11, which fails every pull request's unit tests)"])
        # The manifest at the commit under test, once main's runs said nothing.
        self.assertEqual([call for call in api.calls if call[0] == CONTENTS], [(CONTENTS, {"ref": SHA})])
        self.assertLess(api.paths().index(MAIN_RUNS), api.paths().index(CONTENTS))
        # In shadow: no notice that it would stop.
        api = FakeApi(attempt(ci_job(failed=(UNIT_TESTS,))), *green_main(), manifest=self.LAPSED)
        printed = gate(api, mode="shadow", now=at("2027-01-12T00:00:00Z"))[1]
        self.assertNotIn("would stop", printed)
        self.assertIn("NPU start gate: no stop: ", printed)

    def test_from_when_it_is_the_next_day_somewhere(self):
        # The day after delete_by begins at UTC+14 at 10:00 UTC.
        for now, stop in (("2027-01-11T09:59:59Z", "true"), ("2027-01-11T10:00:00Z", None),
                          ("2027-01-11T08:00:00-08:00", None), ("2027-01-12T09:00:00+14:00", None),
                          ("2027-01-10T23:00:00Z", "true"), ("2027-02-01T00:00:00Z", None)):
            with self.subTest(now=now):
                self.assertEqual(self.run_gate(now)[1][2].get("stop"), stop)

    def test_whenever_test_switches_fails_the_commit(self):
        # A commit made by now (the run's test merge commit), in any time
        # zone, that test_switches.py dates past a delete_by: the gate sees a
        # switch past it.
        switches = {"CI_OLD": {"delete_by": "2027-01-11"}, "CI_MQ_LIVE": {"delete_by": None}}
        start = datetime.datetime(2027, 1, 10, 0, 0, tzinfo=UTC)
        seen = 0
        for half_hours in range(0, 3 * 48):
            now = start + datetime.timedelta(minutes=30 * half_hours)
            lapsed = ee.lapsed_switch(FakeApi([], manifest=self.LAPSED), SHA, now)
            for back in (0, 59, 601):
                made = now - datetime.timedelta(minutes=back)
                for zone in range(-12 * 60, 14 * 60 + 1, 15):
                    dated = (made + datetime.timedelta(minutes=zone)).date()
                    if test_switches.overdue(switches, dated)[0]:
                        seen += 1
                        self.assertIsNotNone(lapsed, f"now {now}, commit dated {dated}")
        self.assertGreater(seen, 0)

    def test_only_the_unit_tests(self):
        # The other checks run no test_switches.py.
        for name in ee.TRIGGER_STEPS:
            if name == UNIT_TESTS:
                continue
            with self.subTest(step=name):
                api, (_, _, outputs) = self.run_gate("2027-02-01T00:00:00Z", failed=(name,))
                self.assertEqual(outputs["reason"], f"ci-checks failed its step '{name}'")
                self.assertNotIn(CONTENTS, api.paths())
        self.assertEqual(ee.DEADLINE_STEP, UNIT_TESTS)

    def test_no_switch_past_its_delete_by(self):
        for text in (manifest(CI_LATER="2027-01-25", CI_MQ_LIVE=None), manifest(), manifest(CI_MQ_LIVE=None),
                     "version: 1\nswitches: {}\n", "version: 1\n"):
            with self.subTest(text=text):
                self.assertEqual(self.run_gate("2027-01-12T00:00:00Z", text=text)[1][2]["stop"], "true")

    def test_main_red_first(self):
        main, main_jobs = green_main()
        main_jobs[800] = attempt(ci_job(failed=(UNIT_TESTS,)))
        api, (_, printed, outputs) = self.run_gate("2027-01-12T00:00:00Z", main=(main, main_jobs))
        self.assertEqual(outputs, {})
        self.assertIn(f"ci-checks failed '{UNIT_TESTS}' (main's nightly 800 failed it too)", printed)
        self.assertNotIn(CONTENTS, api.paths())

    def test_the_earliest_is_named(self):
        text = manifest(CI_B="2027-01-11", CI_A="2027-01-11", CI_C="2027-01-05", CI_D="2027-03-01")
        reason = self.run_gate("2027-01-12T00:00:00Z", text=text)[1][1]
        self.assertIn("(switch CI_C is past its delete_by 2027-01-05 (and 2 more), which fails", reason)
        reason = self.run_gate("2027-01-12T00:00:00Z", text=manifest(CI_B="2027-01-11", CI_A="2027-01-11"))[1][1]
        self.assertIn("(switch CI_A is past its delete_by 2027-01-11 (and 1 more), which", reason)

    def test_the_commit(self):
        # GITHUB_SHA as the runner sets it (SHA-1, or SHA-256 in such a
        # repository); else it fails open, and asks nothing.
        for sha in (SHA, "f" * 64):
            with self.subTest(sha=sha):
                api, (_, _, outputs) = self.run_gate("2027-01-12T00:00:00Z", env={"GITHUB_SHA": sha})
                self.assertEqual(outputs, {})
                self.assertIn((CONTENTS, {"ref": sha}), api.calls)
        for sha in ("", "main", SHA.upper(), SHA[:-1], SHA + "\n", "../" + SHA[3:]):
            with self.subTest(sha=sha):
                api, (code, printed, outputs) = self.run_gate("2027-01-12T00:00:00Z", env={"GITHUB_SHA": sha})
                self.assertEqual((code, outputs), (0, {}))
                self.assertIn("NPU start gate: failed open: no commit to read .github/ci/manifest.yml at: "
                              "GITHUB_SHA", printed)
                self.assertNotIn(CONTENTS, api.paths())

    def test_the_manifest(self):
        # As test_switches.py reads it (ci_select.parse_yaml), on this
        # repository's manifest and in each form the parse takes.
        self.assertEqual(ee.MANIFEST, ci_select.MANIFEST)
        self.assertEqual(CONTENTS, f"contents/{ee.MANIFEST}")

        def read(text: str) -> dict:
            switches = ci_select.parse_yaml(text).get("switches") or {}
            return {name: test_switches.date(s["delete_by"]) for name, s in switches.items()
                    if s.get("delete_by") is not None}
        real = (REPO_ROOT / ci_select.MANIFEST).read_text(encoding="utf-8")
        self.assertGreater(len(read(real)), 5)
        forms = [real, NO_LAPSE, self.LAPSED,
                 manifest(CI_A="2027-01-11").replace('delete_by: "2027-01-11"', "delete_by: 2027-01-11"),
                 manifest(CI_A="2027-01-11").replace('"2027-01-11"', "'2027-01-11'  # moved once"),
                 manifest(CI_A="2027-01-11").replace("switches:", "switches:  # the D7 registry"),
                 manifest(CI_A="2027-01-11", CI_B=None) + "other:\n  CI_C:\n    delete_by: \"2001-01-01\"\n",
                 manifest(CI_A="2027-01-11").replace("version: 1", "version: 1\nnested:\n  switches:\n"
                                                                   "    CI_Z:\n      delete_by: \"2001-01-01\"")]
        for text in forms:
            with self.subTest(text=text[:200]):
                self.assertEqual(ee.switch_deadlines(text), read(text))
        with self.assertRaisesRegex(ee.GateError, r"CI_A's delete_by 'soon' is no date"):
            ee.switch_deadlines(manifest(CI_A="soon"))

    def test_the_step_runs_test_switches(self):
        # DEADLINE_STEP is the unit tests' step, run_unit_tests.py's
        # discovery runs test_switches.py there, and it checks the deadlines.
        self.assertIn(ee.DEADLINE_STEP, ee.TRIGGER_STEPS)
        block = tmq.step(tmq.job(tmq.read(WORKFLOW), "ci-checks"), ee.DEADLINE_STEP)
        self.assertIn("python3 ci/run_unit_tests.py", block)
        self.assertTrue((HERE / "test_switches.py").is_file())
        self.assertTrue(callable(getattr(test_switches.Switches, "test_deadlines", None)))
        self.assertEqual(ee.AHEAD_OF_UTC, datetime.timedelta(hours=14))


class RuleB(unittest.TestCase):
    """CI_PR_FAIL_FAST: a portable test job's failed Test step stops the
    job too, only with --fail-fast on."""

    def run_gate(self, *jobs: dict, fail_fast: str = "on", ci: dict | None = None) -> tuple:
        api = FakeApi(attempt(ci or ci_job(), *jobs))
        return api, gate(api, fail_fast=fail_fast)

    def test_only_with_fail_fast_on(self):
        failed = npu_job("Test Windows XRT (chat)", 10, "failure", "failure")
        for value, stop in (("on", "true"), (" ON ", "true"), ("", None), ("off", None), ("true", None)):
            with self.subTest(value=value):
                _, (_, printed, outputs) = self.run_gate(failed, fail_fast=value)
                self.assertEqual(outputs.get("stop"), stop)
                if stop:
                    self.assertEqual(outputs["reason"],
                                     "Test Windows XRT (chat) failed its Test step (CI_PR_FAIL_FAST is on)")

    def test_each_portable_job_and_part(self):
        for name in ee.FAIL_FAST_JOBS:
            for part in ("", " (chat)"):
                with self.subTest(job=name + part):
                    self.assertEqual(self.run_gate(npu_job(name + part, 10, "failure", "failure"))[1][2]["stop"],
                                     "true")

    def test_what_never_counts(self):
        cases = {
            # A lost runner: the job failed, its Test step has no conclusion.
            "lost runner": npu_job("Test Linux HRX portable", 10, "failure", None, "completed"),
            "HIPEP": npu_job("Test Windows HIPEP (stx-halo)", 10, "failure", "failure"),
            "models-from-source": npu_job("Test Windows models-from-source", 10, "failure", "failure"),
            "extension": npu_job("Test Linux XRT model extension", 10, "failure", "failure"),
            "install test": npu_job("Install test Windows MSI", 10, "failure", "failure"),
            # A job the gate stopped: its Test step was skipped.
            "stopped": npu_job("Test Windows HRX", 10, "failure", "skipped"),
            "still running": npu_job("Test Windows XRT", 10, None, None),
            "cancelled": npu_job("Test Windows XRT", 10, "cancelled", "failure"),
            "passed": npu_job("Test Linux XRT portable", 10, "success", "success"),
        }
        for why, job in cases.items():
            with self.subTest(why=why):
                _, (_, printed, outputs) = self.run_gate(job)
                self.assertEqual(outputs, {})
                self.assertIn("has failed none of its checks, and no portable test job its Test step", printed)

    def test_no_check_of_main(self):
        api, (_, _, outputs) = self.run_gate(npu_job("Test Linux XRT portable", 10, "failure", "failure"))
        self.assertEqual(outputs["stop"], "true")
        self.assertNotIn(MAIN_RUNS, api.paths())

    def test_rule_a_first(self):
        api, (_, _, outputs) = self.run_gate(npu_job("Test Linux XRT portable", 10, "failure", "failure"),
                                             ci=ci_job(failed=(UNIT_TESTS,)))
        self.assertEqual(outputs["reason"], f"ci-checks failed its step '{UNIT_TESTS}'")
        # Main red at the check: rule b still stops it.
        main, main_jobs = green_main()
        main_jobs[900] = attempt(ci_job(failed=(UNIT_TESTS,)))
        api = FakeApi(attempt(ci_job(failed=(UNIT_TESTS,)), npu_job("Test Windows HRX", 10, "failure", "failure")),
                      main, main_jobs)
        outputs = gate(api, fail_fast="on")[2]
        self.assertEqual(outputs["reason"], "Test Windows HRX failed its Test step (CI_PR_FAIL_FAST is on)")


class Paging(unittest.TestCase):
    """The jobs are read 50 a page as total_count asks; rule a stops at the
    page that lists ci-checks."""

    def pages(self, api: FakeApi, path: str = ATTEMPT_JOBS) -> list:
        return [(params["page"], params["per_page"]) for p, params in api.calls if p == path]

    def test_two_pages_at_50(self):
        failed = npu_job("Test Linux HRX portable (chat)", 10, "failure", "failure")
        jobs = attempt(ci_job(), failed, filler=78)
        self.assertEqual(len(jobs), 81)
        api = FakeApi(jobs)
        self.assertEqual(gate(api, fail_fast="on")[2]["stop"], "true")
        self.assertEqual(self.pages(api), [(1, 50), (2, 50)])
        # Without rule b, the first page (ci-checks is second) is enough.
        api = FakeApi(jobs)
        self.assertEqual(gate(api)[2], {})
        self.assertEqual(self.pages(api), [(1, 50)])

    def test_ci_checks_on_the_second_page(self):
        # A re-run attempt lists ci-checks late; the gate reads on to it.
        jobs = attempt(ci_job(failed=(UNIT_TESTS,)), filler=60, ci_at=55)
        main, main_jobs = green_main()
        api = FakeApi(jobs, main, main_jobs)
        self.assertEqual(gate(api)[2]["stop"], "true")
        self.assertEqual(self.pages(api), [(1, 50), (2, 50)])

    def test_rule_a_stops_reading(self):
        jobs = attempt(ci_job(failed=(UNIT_TESTS,)), filler=120)
        main, main_jobs = green_main()
        api = FakeApi(jobs, main, main_jobs)
        self.assertEqual(gate(api, fail_fast="on")[2]["stop"], "true")
        self.assertEqual(self.pages(api), [(1, 50)])

    def test_total_count_ends_it(self):
        for count, want in ((50, [(1, 50)]), (51, [(1, 50), (2, 50)]), (100, [(1, 50), (2, 50)]), (3, [(1, 50)])):
            with self.subTest(count=count):
                api = FakeApi(attempt(ci_job(), filler=count - 2))
                gate(api, fail_fast="on")
                self.assertEqual(self.pages(api), want)

    def test_a_job_listed_twice(self):
        # A page shifted by a job created meanwhile lists a job again: it
        # counts once, and the reading ends at total_count.
        class Shifted(FakeApi):
            def get(self, path, params=None):
                answer = super().get(path, params)
                if path == ATTEMPT_JOBS and params["page"] == 2:
                    answer = dict(answer, jobs=[self.jobs[49]] + answer["jobs"])
                return answer
        jobs = attempt(ci_job(), npu_job("Test Windows HRX", 10, "failure", "failure"), filler=52)
        api = Shifted(jobs)
        self.assertEqual(gate(api, fail_fast="on")[2]["stop"], "true")
        self.assertEqual(self.pages(api), [(1, 50), (2, 50)])

    def test_main_runs_jobs(self):
        main, main_jobs = green_main()
        main_jobs[900] = attempt(ci_job(failed=(UNIT_TESTS,)), filler=70, ci_at=60)
        api = FakeApi(attempt(ci_job(failed=(UNIT_TESTS,))), main, main_jobs)
        self.assertEqual(gate(api)[2], {})
        self.assertEqual(self.pages(api, "actions/runs/900/jobs"), [(1, 50), (2, 50)])

    def test_at_most_so_many_pages(self):
        class Endless(FakeApi):
            def get(self, path, params=None):
                self.calls.append((path, dict(params)))
                return {"total_count": 10 ** 6, "jobs": [other_job("x", 10 ** 5 + len(self.calls) * 100 + n)
                                                         for n in range(50)]}
        api = Endless([])
        code, printed, outputs = gate(api)
        self.assertEqual((code, outputs), (0, {}))
        self.assertEqual(len(api.calls), ee.MAX_PAGES)
        self.assertIn("failed open: attempt 1 of run 4242 lists no ci-checks job", printed)


class FailOpen(unittest.TestCase):
    """Whatever goes wrong, the job runs: no stop, "failed open", exit 0."""

    def assertFailedOpen(self, result: tuple, why: str):
        code, printed, outputs = result
        self.assertEqual((code, outputs), (0, {}))
        lines = gate_lines(printed)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("NPU start gate: failed open: "), lines[0])
        self.assertIn(why, lines[0])
        # A warning first, so the run's annotations show a gate that could
        # not decide: one line, the same reason.
        warnings = [line for line in printed.splitlines() if line.startswith("::warning")]
        self.assertEqual(warnings, [ee.FAILED_OPEN + ee.notice_data(lines[0][len("NPU start gate: failed open: "):])])
        self.assertLess(printed.index(warnings[0]), printed.index(lines[0]))

    def test_the_warning_is_one_command(self):
        # A reason with a newline, a percent sign or a second command in it.
        api = FakeApi(attempt(ci_job()), fail={ATTEMPT_JOBS: ee.GateError("50% down\n::error::x\r\ny")})
        printed = gate(api)[1]
        self.assertEqual([line for line in printed.splitlines() if line.startswith("::")],
                         [ee.FAILED_OPEN + "50%25 down ::error::x y"])
        self.assertEqual(ee.FAILED_OPEN, "::warning title=NPU start gate::failed open: ")

    def test_no_ci_checks_job(self):
        self.assertFailedOpen(gate(FakeApi(attempt(None, npu_job("Test Windows XRT", 10, "failure", "failure"))),
                                   fail_fast="on"), "lists no ci-checks job")

    def test_unexpected_answers(self):
        failed = attempt(ci_job(failed=(UNIT_TESTS,)))
        main, main_jobs = green_main()
        for why, answer, path in (
                ("no jobs list", {"message": "x"}, ATTEMPT_JOBS),
                ("no jobs list", {"jobs": [], "total_count": "3"}, ATTEMPT_JOBS),
                ("no jobs list", {"jobs": {}, "total_count": 3}, ATTEMPT_JOBS),
                ("no jobs list", [], ATTEMPT_JOBS),
                ("a job that is no object", {"jobs": ["x"], "total_count": 1}, ATTEMPT_JOBS),
                ("no workflow_runs", {"runs": []}, MAIN_RUNS),
                ("no workflow_runs", {"workflow_runs": ["x"]}, MAIN_RUNS),
                ("a run with no id", {"workflow_runs": [dict(main_run(900), id="900")]}, MAIN_RUNS),
                ("no jobs list", {"message": "x"}, "actions/runs/900/jobs"),
                # The manifest: not a file the API gives whole, no base64, no
                # UTF-8, a delete_by that is no date.
                ("no base64 content", {"message": "Not Found"}, CONTENTS),
                ("no base64 content", dict(contents(NO_LAPSE), encoding="none", content=""), CONTENTS),
                ("no base64 content", [contents(NO_LAPSE)], CONTENTS),
                (f"GitHub API {CONTENTS}: Error: ", dict(contents(NO_LAPSE), content="abcde"), CONTENTS),
                ("UnicodeDecodeError", dict(contents(NO_LAPSE), content=base64.b64encode(b"\xff\xfe").decode()),
                 CONTENTS),
                ("CI_A's delete_by '2027-13-01' is no date", contents(manifest(CI_A="2027-13-01")), CONTENTS)):
            with self.subTest(why=why, path=path):
                class Odd(FakeApi):
                    def get(self, p, params=None):
                        return answer if p == path else super().get(p, params)
                self.assertFailedOpen(gate(Odd(failed, main, main_jobs)), why)

    def test_api_errors(self):
        failed = attempt(ci_job(failed=(UNIT_TESTS,)))
        main, main_jobs = green_main()
        for path in (ATTEMPT_JOBS, MAIN_RUNS, "actions/runs/800/jobs", CONTENTS):
            for error in (ee.GateError(f"GitHub API {path}: HTTP 502, 3 tries"), ValueError("boom"),
                          KeyError("id")):
                with self.subTest(path=path, error=repr(error)):
                    api = FakeApi(failed, main, main_jobs, fail={path: error})
                    self.assertFailedOpen(gate(api), str(error) if isinstance(error, ee.GateError)
                                          else type(error).__name__)

    def test_bad_arguments(self):
        good = ["--repository", REPO, "--run-id", "4242", "--run-attempt", "1", "--mode", "on"]
        api = FakeApi(attempt(ci_job(failed=(UNIT_TESTS,))))
        for argv, why in ((good[:4] + good[6:], "bad arguments"),
                          (good + ["--unknown", "x"], "bad arguments"),
                          (["--repository", "x/y/z"] + good[2:], "malformed"),
                          (good[:3] + ["42a"] + good[4:], "malformed"),
                          (good[:5] + ["0"] + good[6:], "malformed"),
                          (good[:5] + ["../1"] + good[6:], "malformed")):
            with self.subTest(argv=argv):
                self.assertFailedOpen(gate(api, argv=argv), why)

    def test_no_token(self):
        argv = ["--repository", REPO, "--run-id", "4242", "--run-attempt", "1", "--mode", "on", "--github-output"]
        with mock.patch.dict(os.environ, {"GH_TOKEN": "", "GITHUB_TOKEN": ""}):
            self.assertFailedOpen(gate(None, argv=argv), "no token in GH_TOKEN")

    def test_no_github_output_file(self):
        main, main_jobs = green_main()
        api = FakeApi(attempt(ci_job(failed=(UNIT_TESTS,))), main, main_jobs)
        argv = ["--repository", REPO, "--run-id", "4242", "--run-attempt", "1", "--mode", "on", "--github-output"]
        with mock.patch.dict(os.environ, {"GITHUB_SHA": SHA}, clear=False):
            os.environ.pop("GITHUB_OUTPUT", None)
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                self.assertEqual(ee.main(argv, api=api), 0)
        self.assertIn("NPU start gate: failed open: --github-output given but $GITHUB_OUTPUT is not set",
                      printed.getvalue())


class ApiServer:
    """A local GitHub API: answer(path, params) -> (status, body bytes,
    seconds to wait first). requests: each (path, params, headers)."""

    def __init__(self, answer):
        self.answer, self.requests = answer, []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                params = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
                outer.requests.append((url.path, params, {k.lower(): v for k, v in self.headers.items()}))
                status, body, wait = outer.answer(url.path, params)
                if wait:
                    time.sleep(wait)
                try:
                    self.send_response(status)
                    if status in (301, 302):
                        self.send_header("Location", "/moved")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # the client gave up first

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self) -> "ApiServer":
        # A short poll: shutdown() waits for the loop to see it.
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def fake_answer(api: FakeApi):
    """A FakeApi as an ApiServer's answer, under /repos/<REPO>/."""
    prefix = f"/repos/{REPO}/"

    def answer(path, params):
        if not path.startswith(prefix):
            return 404, b'{"message": "Not Found"}', 0
        try:
            body = api.get(path[len(prefix):], params)
        except ee.GateError:
            return 404, b'{"message": "Not Found"}', 0
        return 200, json.dumps(body).encode(), 0
    return answer


def no_proxy_env(**more) -> dict:
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    env.update(more)
    return env


class RealApi(unittest.TestCase):
    """Api against a local server: the request, the retries, the budget."""

    def setUp(self):
        # Each try that fails prints a line, as it does in the step's log.
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def api(self, server: ApiServer, **kw) -> ee.Api:
        kw.setdefault("pauses", ())
        return ee.Api(REPO, "token", server.url, **kw)

    def test_the_request(self):
        with ApiServer(lambda p, q: (200, b'{"jobs": [], "total_count": 0}', 0)) as server, \
                mock.patch.dict(os.environ, no_proxy_env(), clear=True):
            self.assertEqual(self.api(server).get(ATTEMPT_JOBS, {"per_page": 50, "page": 1}),
                             {"jobs": [], "total_count": 0})
        path, params, headers = server.requests[0]
        self.assertEqual((path, params), (f"/repos/{REPO}/{ATTEMPT_JOBS}", {"per_page": "50", "page": "1"}))
        self.assertEqual(headers["authorization"], "Bearer token")
        self.assertEqual(headers["accept"], "application/vnd.github+json")
        self.assertEqual(headers["x-github-api-version"], "2022-11-28")

    def test_server_errors_are_tried_three_times(self):
        answers = []

        def answer(path, params):
            answers.append(path)
            return (502, b"{}", 0) if len(answers) < 3 else (200, b'{"ok": 1}', 0)
        with ApiServer(answer) as server, mock.patch.dict(os.environ, no_proxy_env(), clear=True):
            self.assertEqual(self.api(server).get("x"), {"ok": 1})
            self.assertEqual(len(answers), 3)
            answers.clear()
            with ApiServer(lambda p, q: (503, b"{}", 0)) as down:
                with self.assertRaisesRegex(ee.GateError, r"GitHub API x: HTTP 503, 3 tries"):
                    self.api(down).get("x")
                self.assertEqual(len(down.requests), ee.GET_TRIES)

    def test_an_answer_is_final(self):
        # A client error or a redirect is not tried again, and the redirect
        # is not followed (it would carry the token).
        for status in (404, 403, 301):
            with self.subTest(status=status):
                with ApiServer(lambda p, q, s=status: (s, b"{}", 0)) as server, \
                        mock.patch.dict(os.environ, no_proxy_env(), clear=True):
                    with self.assertRaisesRegex(ee.GateError, f"HTTP {status}$"):
                        self.api(server).get("x")
                    self.assertEqual([r[0] for r in server.requests], [f"/repos/{REPO}/x"])

    def test_no_json(self):
        with ApiServer(lambda p, q: (200, b"<html>busy</html>", 0)) as server, \
                mock.patch.dict(os.environ, no_proxy_env(), clear=True):
            with self.assertRaisesRegex(ee.GateError, "JSONDecodeError"):
                self.api(server).get("x")
            self.assertEqual(len(server.requests), 3)

    def test_a_timeout(self):
        with ApiServer(lambda p, q: (200, b"{}", 1.0)) as server, \
                mock.patch.dict(os.environ, no_proxy_env(), clear=True):
            start = time.monotonic()
            with self.assertRaisesRegex(ee.GateError, r"timed out, 3 tries"):
                self.api(server, timeout=0.2).get("x")
            self.assertLess(time.monotonic() - start, 3.0)

    def test_the_budget(self):
        # The whole gate within BUDGET seconds: a try is cut to what is left,
        # and none starts after it.
        clock = [100.0]
        api = ee.Api(REPO, "token", "http://127.0.0.1:9", budget=40, clock=lambda: clock[0],
                     sleep=lambda s: clock.__setitem__(0, clock[0] + s))
        clock[0] += 41
        with self.assertRaisesRegex(ee.GateError, r"out of time \(40 s\) before GitHub API x"):
            api.get("x")
        with ApiServer(lambda p, q: (200, b"{}", 1.0)) as server, \
                mock.patch.dict(os.environ, no_proxy_env(), clear=True):
            api = ee.Api(REPO, "token", server.url, timeout=15, budget=0.5, pauses=())
            start = time.monotonic()
            with self.assertRaises(ee.GateError):
                api.get("x")
            self.assertLess(time.monotonic() - start, 2.0)
        # The step's one minute holds the budget (the pauses within it) and
        # the interpreter's start.
        self.assertLessEqual(ee.BUDGET, 45)
        self.assertEqual((ee.GET_TIMEOUT, ee.GET_TRIES, ee.BUDGET, ee.JOBS_PER_PAGE), (15, 3, 40, 50))

    def test_the_pauses(self):
        slept = []
        with ApiServer(lambda p, q: (500, b"{}", 0)) as server, \
                mock.patch.dict(os.environ, no_proxy_env(), clear=True):
            api = ee.Api(REPO, "token", server.url, sleep=slept.append)
            with self.assertRaises(ee.GateError):
                api.get("x")
        self.assertEqual(slept, list(ee.RETRY_PAUSES))

    def test_as_a_process(self):
        # As the step runs it: python -I (no script directory on sys.path),
        # the token, the commit and the API's address from the environment.
        main, main_jobs = green_main()
        api = FakeApi(attempt(ci_job(failed=(UNIT_TESTS,))), main, main_jobs)
        with ApiServer(fake_answer(api)) as server, tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "output"
            out.write_text("", encoding="utf-8")
            env = no_proxy_env(GITHUB_API_URL=server.url, GH_TOKEN="token", GITHUB_OUTPUT=str(out),
                               GITHUB_SHA=SHA)
            res = subprocess.run([sys.executable, "-I", str(HERE / "early_exit.py"), "--repository", REPO,
                                  "--run-id", str(RUN), "--run-attempt", str(ATTEMPT), "--mode", "on",
                                  "--fail-fast", "", "--github-output"], cwd=tmp, env=env, capture_output=True,
                                 text=True, timeout=60)
            written = out.read_text(encoding="utf-8")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(written, f"stop=true\nreason=ci-checks failed its step '{UNIT_TESTS}'\n")
        self.assertEqual(res.stdout, f"NPU start gate: stop: ci-checks failed its step '{UNIT_TESTS}'\n")
        self.assertTrue(all(h["authorization"] == "Bearer token" for _, _, h in server.requests))
        # The manifest at the commit, after main's runs.
        self.assertEqual([(path, params) for path, params, _ in server.requests][-1],
                         (f"/repos/{REPO}/{CONTENTS}", {"ref": SHA}))

    @unittest.skipUnless(os.name == "posix", "needs POSIX signals")
    def test_interrupted(self):
        # The step cancelled (its minute up): the runner interrupts the
        # script, which fails open with its warning and exits 0.
        with ApiServer(lambda p, q: (200, b"{}", 20)) as server, tempfile.TemporaryDirectory() as tmp:
            env = no_proxy_env(GITHUB_API_URL=server.url, GH_TOKEN="token", GITHUB_SHA=SHA)
            proc = subprocess.Popen([sys.executable, "-I", str(HERE / "early_exit.py"), "--repository", REPO,
                                     "--run-id", str(RUN), "--run-attempt", str(ATTEMPT), "--mode", "on"],
                                    cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic() + 10
                while not server.requests and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(server.requests, "the script never asked")
                proc.send_signal(signal.SIGINT)
                out, err = proc.communicate(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
        self.assertEqual(proc.returncode, 0, err)
        self.assertEqual(out, f"{ee.FAILED_OPEN}interrupted\nNPU start gate: failed open: interrupted\n")

    def test_standard_library_only(self):
        # No import of the scripts beside it: python -I puts no script
        # directory on sys.path, and the Windows jobs download the scripts.
        tree = ast.parse((HERE / "early_exit.py").read_text(encoding="utf-8"))
        imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names}
        imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                     if isinstance(node, ast.ImportFrom) and node.module}
        self.assertEqual(imported & {p.stem for p in HERE.glob("*.py")}, set())
        self.assertLessEqual(imported, set(sys.stdlib_module_names) | {"__future__"})


class Workflow(unittest.TestCase):
    """build-and-test.yml's NPU start gate: two steps anchored in
    test-lin-xrt-portable (after the checkout) and in test-win-xrt (after
    the test scripts' check), used in that place by every other NPU test
    job but the install tests, in the step alias form changes.py's views
    follow."""

    @classmethod
    def setUpClass(cls):
        cls.wf = tmq.read(WORKFLOW)
        cls.blocks = {jid: tmq.job(cls.wf, jid) for jid in LINUX_JOBS + WINDOWS_JOBS}
        cls.npu_view = changes.npu_bat_view(cls.wf)

    def anchored(self, jid: str, anchor: str) -> str:
        """The step anchored as anchor in job jid, up to the next line at the
        steps' indent."""
        lines = self.blocks[jid][self.blocks[jid].index(f"      - &{anchor}\n"):].split("\n")
        out = [lines[0]]
        for line in lines[1:]:
            if line.strip() and len(line) - len(line.lstrip()) <= 6:
                break
            out.append(line)
        return "\n".join(out) + "\n"

    def gate_step(self, os_: str) -> str:
        return self.anchored("test-lin-xrt-portable" if os_ == "lin" else "test-win-xrt", f"npu-start-gate-{os_}")

    def stop_step(self, os_: str) -> str:
        return self.anchored("test-lin-xrt-portable" if os_ == "lin" else "test-win-xrt", f"npu-start-stop-{os_}")

    def test_the_jobs(self):
        # Every self-hosted NPU test job (npu-gate holds them for a draft)
        # but the install tests, which no pull request runs.
        self.assertEqual(set(LINUX_JOBS + WINDOWS_JOBS), set(tmq.SELF_HOSTED))
        npu = changes.npu_bat_jobs(self.wf) - set(changes.NPU_GATE_JOBS)
        self.assertEqual(npu - set(LINUX_JOBS + WINDOWS_JOBS), {"install-lin-xrt-deb", "install-lin-hrx-deb",
                                                                 "install-win-msi"})
        for jid in ("install-lin-xrt-deb", "install-lin-hrx-deb", "install-win-msi"):
            with self.subTest(job=jid):
                self.assertNotIn("npu-start", tmq.job(self.wf, jid))
                self.assertEqual(tmq.value(tmq.job(self.wf, jid), "if", 4).count("install-tests == 'true'"), 1)

    def test_the_steps_and_where_they_are(self):
        for jid in LINUX_JOBS + WINDOWS_JOBS:
            os_ = "lin" if jid in LINUX_JOBS else "win"
            mark = "&" if jid in ("test-lin-xrt-portable", "test-win-xrt") else "*"
            before = ["checkout-tests"] if os_ == "lin" else ["clear-workspace", "download-test-scripts",
                                                               "check-test-scripts"]
            want = [f"{mark}{s}" for s in before + [f"npu-start-gate-{os_}", f"npu-start-stop-{os_}"]]
            steps = self.blocks[jid].split("    steps:\n", 1)[1]
            with self.subTest(job=jid):
                self.assertEqual(re.findall(r"^      - (\S.*)$", steps, re.M)[:len(want) + 1],
                                 want + ["name: Download package"])
                if mark == "*":
                    # The one form changes.py's views follow (STEP_ALIAS).
                    self.assertIn("".join(f"      - {s}\n" for s in want[-2:]), steps)
        for os_ in ("lin", "win"):
            for anchor in (f"npu-start-gate-{os_}", f"npu-start-stop-{os_}"):
                with self.subTest(anchor=anchor):
                    self.assertEqual(self.wf.count(f"      - &{anchor}\n"), 1)
                    self.assertEqual(len(re.findall(rf"\*{anchor}\b", self.wf)),
                                     len(LINUX_JOBS if os_ == "lin" else WINDOWS_JOBS) - 1)
                    self.assertTrue(changes.STEP_ANCHOR.match(f"      - &{anchor}"))
                    self.assertTrue(changes.STEP_ALIAS.match(f"      - *{anchor}"))
        # A merge key would make every view fail closed (and run HIPEP on
        # every pull request).
        self.assertNotIn("<<:", self.wf)

    def test_the_views_resolve_them(self):
        # jobs_view as the HIPEP and models-from-source views take it (not
        # on test-lin-xrt-portable, whose own sparse-checkout: *test-scripts
        # only npu_bat_view resolves), npu_bat_view on every NPU job.
        views = {"jobs_view": changes.jobs_view(self.wf, set(LINUX_JOBS[1:] + WINDOWS_JOBS)),
                 "source": changes.jobs_view(self.wf, changes.source_bat_jobs(self.wf)),
                 "npu_bat_view": changes.npu_bat_view(self.wf),
                 "hipep_bat_view": changes.hipep_bat_view(self.wf)}
        self.assertLessEqual(set(LINUX_JOBS + WINDOWS_JOBS), set(views["npu_bat_view"]))
        self.assertLessEqual({"test-lin-source-portable", "test-lin-extension-xrt", "test-win-source",
                              "test-win-extension-hrx"}, set(views["source"]))
        for kind, view in views.items():
            for jid in LINUX_JOBS + WINDOWS_JOBS:
                if jid not in view:
                    self.assertIn(kind, ("hipep_bat_view", "source", "jobs_view"))
                    continue
                with self.subTest(view=kind, job=jid):
                    lines = view[jid]
                    self.assertEqual(lines.count("        name: NPU start gate"), 1)
                    self.assertEqual(lines.count("        id: start-gate"), 1)
                    self.assertEqual(lines.count("        name: Not run (NPU start gate)"), 1)
                    self.assertEqual(lines.count("        if: steps.start-gate.outputs.stop == 'true'"), 1)
        self.assertIn("test-win-hipep", views["hipep_bat_view"])
        # A change to a step of the gate is a change to every job using it:
        # to Test Windows HIPEP's view for the Windows one, not for Linux's.
        for os_, hipep, npu in (("lin", None, "job test-lin-extension-hrx changed"),
                                ("win", "job test-win-hipep changed", "job test-win-extension-hrx changed")):
            block = self.gate_step(os_)
            head = self.wf.replace(block, block.replace("timeout-minutes: 1", "timeout-minutes: 2"), 1)
            self.assertNotEqual(head, self.wf)
            git = FakeGit(self.wf, head)
            with self.subTest(os=os_):
                self.assertEqual(changes.bat_hipep_change(git), hipep)
                self.assertEqual(changes.bat_npu_change(git), npu)
                before, after = changes.npu_bat_view(self.wf), changes.npu_bat_view(head)
                for jid in LINUX_JOBS + WINDOWS_JOBS:
                    self.assertEqual(before[jid] != after[jid], jid in (LINUX_JOBS if os_ == "lin" else WINDOWS_JOBS))

    def test_the_gate_step(self):
        for os_, shell in (("lin", "bash"), ("win", "powershell")):
            block = self.gate_step(os_)
            with self.subTest(os=os_):
                self.assertIn("        name: NPU start gate\n        id: start-gate\n", block)
                self.assertEqual(tmq.value(block, "if", 8), GATE_IF)
                self.assertEqual(tmq.value(block, "continue-on-error", 8), "true")
                self.assertEqual(tmq.value(block, "timeout-minutes", 8), "1")
                self.assertEqual(tmq.value(block, "shell", 8), shell)
                env = dict(re.findall(r"^          ([A-Z_]+): (.*)$", block.split("        env:\n", 1)[1]
                                      .split("        run:", 1)[0], re.M))
                self.assertEqual(env, {"GH_TOKEN": "${{ github.token }}",
                                       "MODE": "${{ vars.CI_NPU_EARLY_EXIT == 'on' && 'on' || 'shadow' }}",
                                       "FAIL_FAST": "${{ vars.CI_PR_FAIL_FAST }}"})
                # No expression reaches the script itself.
                self.assertNotIn("${{", block.split("        run:", 1)[1])

    def test_when_the_gate_runs(self):
        cond = tmq.value(self.gate_step("lin"), "if", 8)
        for event in tmq.EVENTS:
            for attempt_ in ("1", "2", "3"):
                for switch in (None, "", "shadow", "on", "off", "OFF", "true"):
                    for part in (None, "", "true", "false"):
                        with self.subTest(event=event, attempt=attempt_, switch=switch, part=part):
                            ctx = tmq.context(event, variables={} if switch is None
                                              else {"CI_NPU_EARLY_EXIT": switch})
                            ctx["github"]["run_attempt"] = attempt_
                            ctx["env"] = {} if part is None else {"PART_RUNS": part}
                            want = (event == "pull_request" and attempt_ == "1" and (switch or "").lower() != "off"
                                    and part != "false")
                            self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), want)

    def test_the_mode_and_the_lever(self):
        env = dict(re.findall(r"^          ([A-Z_]+): (.*)$", self.gate_step("lin"), re.M))
        for switch, mode in ((None, "shadow"), ("", "shadow"), ("shadow", "shadow"), ("on", "on"), ("ON", "on"),
                             ("true", "shadow"), ("off", "shadow")):
            with self.subTest(switch=switch):
                ctx = tmq.context("pull_request", variables={} if switch is None else {"CI_NPU_EARLY_EXIT": switch})
                self.assertEqual(tmq.render(env["MODE"], ctx), mode)
        for lever in (None, "", "on"):
            ctx = tmq.context("pull_request", variables={} if lever is None else {"CI_PR_FAIL_FAST": lever})
            self.assertEqual(tmq.text(tmq.render(env["FAIL_FAST"], ctx)), lever or "")
        # Read by the two gate steps alone.
        self.assertEqual(self.wf.count("vars.CI_NPU_EARLY_EXIT"), 4)
        self.assertEqual(self.wf.count("vars.CI_PR_FAIL_FAST"), 2)

    def test_the_stop_step(self):
        for os_ in ("lin", "win"):
            block = self.stop_step(os_)
            with self.subTest(os=os_):
                self.assertIn("        name: Not run (NPU start gate)\n", block)
                cond = tmq.value(block, "if", 8)
                self.assertEqual(cond, "steps.start-gate.outputs.stop == 'true'")
                for stop, want in (("true", True), ("", False), (None, False), ("false", False)):
                    ctx = {"steps": {"start-gate": {"outputs": {} if stop is None else {"stop": stop}}}}
                    self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), want)
                self.assertIn("          REASON: ${{ steps.start-gate.outputs.reason }}\n", block)
                # A failure, never a success or a skip.
                self.assertNotIn("continue-on-error", block)
                self.assertTrue(block.rstrip().endswith("exit 1"))
                self.assertIn("::error title=Not run::Not run: ", block)
                self.assertIn(". Re-run failed jobs runs it.", block)

    def test_the_flags_are_the_scripts(self):
        lin = tmq.value(self.gate_step("lin"), "run", 8)
        win = tmq.value(self.gate_step("win"), "run", 8)
        self.assertTrue(lin.startswith("python3 -I .github/script/ci/early_exit.py "))
        self.assertTrue(win.startswith("python -I .github/script/ci/early_exit.py "))
        lin_flags = dict(re.findall(r'(--[a-z-]+) "\$\{([A-Z_]+)\}"', lin))
        # Windows PowerShell 5.1 drops an empty argument: --opt=value, quoted.
        win_flags = dict(re.findall(r'"(--[a-z-]+)=\$env:([A-Z_]+)"', win))
        self.assertEqual(lin_flags, {"--repository": "GITHUB_REPOSITORY", "--run-id": "GITHUB_RUN_ID",
                                     "--run-attempt": "GITHUB_RUN_ATTEMPT", "--mode": "MODE",
                                     "--fail-fast": "FAIL_FAST"})
        self.assertEqual(win_flags, lin_flags)
        for script in (lin, win):
            self.assertTrue(script.endswith(" --github-output"))
            self.assertEqual(set(re.findall(r"--[a-z-]+", script)), set(lin_flags) | {"--github-output"})
        values = {"--repository": REPO, "--run-id": str(RUN), "--run-attempt": str(ATTEMPT)}
        argv = [a for flag in lin_flags for a in (flag, values.get(flag, "x"))] + ["--github-output"]
        code, printed, _ = gate(FakeApi(attempt(ci_job())), argv=argv)
        self.assertEqual(code, 0)
        self.assertIn("NPU start gate: no stop", printed)

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_linux_steps_as_the_runner_runs_them(self):
        # The gate's step in a workspace holding the checkout's script, on a
        # local GitHub API; then the stop step on its outputs.
        main, main_jobs = green_main()
        api = FakeApi(attempt(ci_job(failed=("Check sampler penalty defaults",))), main, main_jobs)
        gate_script = tmq.value(self.gate_step("lin"), "run", 8)
        stop_script = "\n".join(line[10:] for line in self.stop_step("lin").split("        run: |\n", 1)[1]
                                .splitlines())
        with ApiServer(fake_answer(api)) as server, tempfile.TemporaryDirectory() as tmp:
            work, bindir = Path(tmp) / "work", Path(tmp) / "bin"
            (work / ".github/script/ci").mkdir(parents=True)
            shutil.copy(HERE / "early_exit.py", work / ".github/script/ci/early_exit.py")
            bindir.mkdir()
            (bindir / "python3").symlink_to(sys.executable)
            out = Path(tmp) / "output"
            out.write_text("", encoding="utf-8")
            base = no_proxy_env(PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}", GITHUB_OUTPUT=str(out),
                                GITHUB_REPOSITORY=REPO, GITHUB_RUN_ID=str(RUN), GITHUB_RUN_ATTEMPT="1")
            for mode, fail_fast in (("on", ""), ("shadow", "")):
                out.write_text("", encoding="utf-8")
                env = dict(base, GH_TOKEN="token", MODE=mode, FAIL_FAST=fail_fast, GITHUB_API_URL=server.url)
                res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", gate_script],
                                     cwd=work, env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                outputs = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
                if mode == "shadow":
                    self.assertEqual(outputs, {})
                    self.assertIn("::notice title=NPU start gate (shadow)::would stop: ", res.stdout)
                    continue
                self.assertEqual(outputs["stop"], "true")
                res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", stop_script],
                                     cwd=work, env=dict(base, REASON=outputs["reason"]), capture_output=True,
                                     text=True, timeout=60)
                self.assertEqual(res.returncode, 1)
                self.assertEqual(res.stdout, "::error title=Not run::Not run: ci-checks failed its step 'Check "
                                             "sampler penalty defaults'. Re-run failed jobs runs it.\n")

    def test_the_token_is_the_gate_steps_alone(self):
        # The pull request's code runs on these runners: no job-level token,
        # and in each job's steps only the gate's.
        for jid, block in self.blocks.items():
            head = block.split("    steps:\n", 1)[0]
            view = self.npu_view[jid]
            with self.subTest(job=jid):
                self.assertNotIn("GH_TOKEN", head)
                tokens = [i for i, line in enumerate(view) if "GH_TOKEN" in line]
                self.assertEqual(len(tokens), 1)
                gate_at = view.index("        name: NPU start gate")
                stop_at = view.index("        name: Not run (NPU start gate)")
                self.assertTrue(gate_at < tokens[0] < stop_at)

    def test_permissions(self):
        # actions: read lists the runs; contents: read again, as a job's
        # permissions replace the workflow's (release.yml grants both:
        # test_merge_queue.py ReleaseGrant).
        for jid, block in self.blocks.items():
            with self.subTest(job=jid):
                self.assertEqual(tmq.permissions(block, 4), {"contents": "read", "actions": "read"})

    def test_ci_checks_steps_each_take_a_side(self):
        # Each step of ci-checks is a trigger, its checkout, or one that
        # continues on error: a new step is sorted here before it merges.
        ci = tmq.job(self.wf, "ci-checks")
        self.assertIsNone(tmq.value(ci, "name", 4), "the API names the job by its key: CI_CHECKS_JOB")
        self.assertEqual(ee.CI_CHECKS_JOB, "ci-checks")
        names = re.findall(r"^      - name: (.+)$", ci, re.M)
        self.assertEqual([n for n in names if n in ee.TRIGGER_STEPS], list(ee.TRIGGER_STEPS))
        for name in names:
            block = tmq.step(ci, name)
            with self.subTest(step=name):
                if name in ee.TRIGGER_STEPS:
                    self.assertIsNone(tmq.value(block, "continue-on-error", 8))
                elif name != "Checkout code":
                    self.assertEqual(tmq.value(block, "continue-on-error", 8), "true")

    def test_the_portable_jobs(self):
        # FAIL_FAST_JOBS are the portable test jobs' names (the rest part's;
        # chat adds CHAT_PART) and TEST_STEP their test step's.
        names = {name for name, _, _ in tmq.TestJobParts.JOBS.values()}
        self.assertEqual(set(ee.FAIL_FAST_JOBS), names)
        for jid in tmq.TestJobParts.JOBS:
            block = tmq.job(self.wf, jid)
            self.assertIn(f"{ee.CHAT_PART}' || '' }}}}", tmq.value(block, "name", 4))
            self.assertIn(f"      - name: {ee.TEST_STEP}\n", block)
        self.assertEqual(ee.WEEKLY_TITLE, "Build and Test (weekly packaging)")
        self.assertIn(f"'{ee.WEEKLY_TITLE}'", re.search(r"^run-name: .*$", self.wf, re.M).group(0))
        self.assertEqual(ee.WORKFLOW, WORKFLOW.name)


class FakeGit:
    """changes.py's git, as its views read build-and-test.yml."""

    def __init__(self, base: str, head: str):
        self.texts = {"base": base, "head": head}

    def show(self, side: str, path: str):
        return self.texts[side] if path == changes.BUILD_AND_TEST else None


class Registry(unittest.TestCase):
    """The switch, the lever and the rule early_exit.py takes."""

    @classmethod
    def setUpClass(cls):
        cls.data = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST).data

    def test_the_switch(self):
        s = self.data["switches"]["CI_NPU_EARLY_EXIT"]
        self.assertEqual((s["values"], s["default"], s["legacy"]), (["off", "shadow", "on"], "shadow", "off"))
        for words in ("shadow or unset", "on: it stops at once and fails", "off: no gate", "Re-run failed jobs",
                      "fails open", "Turn it on after 7 days"):
            self.assertIn(words, s["note"])

    def test_the_lever(self):
        self.assertNotIn("CI_PR_FAIL_FAST", self.data["switches"])
        self.assertIn("an outage lever, not an old/new path", self.data["variables"]["CI_PR_FAIL_FAST"])
        self.assertIn("3 or fewer Windows NPU runners", self.data["variables"]["CI_PR_FAIL_FAST"])

    def test_a_change_to_the_script_runs_the_npu_jobs(self):
        path = ".github/script/ci/early_exit.py"
        manifest = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST)
        self.assertEqual(manifest.rule_for(path).impact, "workflow")
        self.assertFalse(changes.OUTSIDE_BUILD_AND_TEST.match(path))
        self.assertIn(path, changes.npu_runs_closure(changes.REPO_ROOT))
        d = changes.decide([path], None, None, None, frozenset(), changes.REPO_ROOT)
        d.pull_request = True
        changes.add_npu(d, [path])
        self.assertEqual((d.run_tests, d.npu), (True, True))
        self.assertEqual(d.outputs()["suites"], "all")


if __name__ == "__main__":
    unittest.main()
