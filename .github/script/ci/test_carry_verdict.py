# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for carry_verdict.py, the carried verdict in shadow:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci

The GitHub API is FakeApi (carry_verdict.Api, whose _get answers its
requests from in-memory runs and the jobs of each attempt of them, and
whose _text a job's log); JobLog tests the real Api's log download
against a local server, and HarnessLines checks FAIL_LINE against what
the npu_test harness prints. git is real, on throwaway repositories with
a bare "origin", where each run's merge commit is made as GitHub makes
refs/pull/<n>/merge. Once main moved since the anchor, the delta is
git's merge of main (git merge-tree --write-tree, git 2.38): those tests
skip on an older git. The workflow tests read build-and-test.yml, its
conditions evaluated with test_merge_queue.py's evaluator."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carry_verdict as cv  # noqa: E402
import changes  # noqa: E402
import ci_select  # noqa: E402
import devkit_swap as ds  # noqa: E402
from test_devkit_swap import MERGE_TREE, NEEDS_MERGE_TREE, rmtree  # noqa: E402
from test_merge_queue import EVENTS, context, evaluate, job, permissions, read, step, truthy, value  # noqa: E402
sys.path.insert(0, str(HERE.parent))
from npu_test import harness  # noqa: E402

REPO_ROOT = HERE.parents[2]
WORKFLOW = REPO_ROOT / ".github/workflows/build-and-test.yml"
REPO = "o/r"
PR = 7
RUN = 200
NOW = datetime(2026, 12, 17, 12, tzinfo=timezone.utc)
PRODUCT = "src/server/x.cpp"
CI_TEST = ".github/script/ci/test_example.py"
KNOWN = cv.KNOWN_FAILURES
LINES = b"".join(b"line %d\n" % i for i in range(1, 9))
# A Build and Test with no job, so the closure is known: a script/ci file
# it does not name is used by no job.
BAT = b"name: Build and Test\non: [pull_request]\njobs: {}\n"


def stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def known(expires: str) -> bytes:
    return json.dumps([{"suite": "api", "case": "test_x.*", "models": ["m:1"], "labels": ["*"], "owner": "o",
                        "issue": "https://github.com/o/r/issues/1", "expires": expires, "why": "w"}]).encode()


def jobs(summary: str = "success", npu: bool = True) -> list:
    """The jobs of a run's attempt as the API lists them: a matrix test job
    skipped as a whole keeps its name template."""
    tests = ["Test Linux XRT portable", "Test Linux XRT portable (chat)", "Test Windows XRT",
             "Test Windows XRT (chat)", "Test Windows HIPEP (npu-runners)"]
    skipped = ["Test Linux XRT portable${{ (((matrix.part == 'chat') && ' (chat)') || '') }}",
               "Test Windows XRT${{ (((matrix.part == 'chat') && ' (chat)') || '') }}",
               "Test Windows HIPEP (${{ matrix.id }})"]
    out = [{"name": "changes", "conclusion": "success"}, {"name": "npu-gate", "conclusion": "success"},
           {"name": "npu-approve", "conclusion": "skipped"},
           {"name": "Linux XRT portable / build (XRT-portable, debian13)", "conclusion": "success"},
           {"name": "MSI smoke test (hosted)", "conclusion": "success"},
           {"name": "summary", "conclusion": summary}]
    return out + ([{"name": n, "conclusion": "success"} for n in tests] if npu
                  else [{"name": n, "conclusion": "skipped"} for n in skipped])


def stopped(name: str, job_id: int, conclusion: str = "cancelled") -> dict:
    """A job the cancel of its run stopped once a runner had taken it, as
    the API lists it: with its runner and its steps. With conclusion
    "success", one that ran to the end, listed the same way."""
    return {"id": job_id, "name": name, "conclusion": conclusion, "runner_name": "npu-runner",
            "steps": [{"name": "Set up job", "conclusion": "success"}, {"name": "Test", "conclusion": conclusion}]}


def logged(*lines: str, end: str = "\n") -> str:
    """A job's log as GitHub serves it: the runner's timestamp before each
    line (end "\r\n" for a Windows runner's)."""
    return "".join(f"2026-12-16T10:00:{i:02d}.1234567Z {line}{end}" for i, line in enumerate(lines))


# Lines of an NPU test job's log: cases the npu_test harness recorded, as it
# prints them (HarnessLines checks they are its own), a known failure as a
# WARN.
CASE_PASS = "  PASS chat/stream-two-turns [qwen3:0.6b] (2.1s)"
CASE_SKIP = "  SKIP chat/vision-photo [qwen3:0.6b] (0.0s): pr tier: the photo case of this family runs nightly"
CASE_WARN = "  WARN asr/wer [whisper-v3:turbo] (12.0s): WER 0.31 above the expected 0.25"
CASE_KNOWN = ("  WARN api/test_reasoning.think_on_nonstream [qwen3:0.6b] (3.4s): known failure until 2026-12-31 "
              "(https://github.com/o/r/issues/1, @o): the model stopped after thinking without an answer")
CASE_FAIL = "  FAIL api/test_tool_calls.parallel [qwen3:0.6b] (5.2s): no tool call in the reply"
FIRST_FAIL = "FAIL api/test_tool_calls.parallel [qwen3:0.6b]"


class FakeApi(cv.Api):
    """carry_verdict.Api whose _get answers its two requests from a list of
    runs and, by run id, the jobs of each attempt (a job's run_attempt, 1
    when unset), and whose _text answers the third, a job's log, from logs
    (job id -> its text, or the error reading it raises; GitHub has no log
    for a job not there). The runs: those of the branch, the newest first,
    whatever their event, workflow or age, which GitHub's filters would
    leave out, so that find_anchor's own checks of them are tested too
    (test_what_it_asks_github checks the filters asked for). A run's jobs,
    as GitHub lists them: of its latest attempt (filter=latest, the
    default: each job's last run) or of every attempt, the oldest first
    (filter=all). Records each request as (path, params) and each call as
    ("runs", branch), ("jobs", run id) or ("log", job id)."""

    def __init__(self):
        super().__init__(REPO, "token")
        self.runs, self.jobs_by_run, self.logs, self.calls, self.requests = [], {}, {}, [], []

    def _text(self, path):
        self.requests.append((path, {}))
        job_id = path.removeprefix("actions/jobs/").removesuffix("/logs")
        if path != f"actions/jobs/{job_id}/logs" or not job_id.isdigit():
            raise AssertionError(f"FakeApi: no text at {path}")
        self.calls.append(("log", int(job_id)))
        text = self.logs.get(int(job_id))
        if isinstance(text, Exception):
            raise text
        if text is None:
            raise ds.SwapError(f"GitHub API {path}: HTTP 404")
        return text

    def _get(self, path, params=None):
        params = dict(params or {})
        self.requests.append((path, params))
        size = params.get("per_page", 30)
        page = slice((params.get("page", 1) - 1) * size, params.get("page", 1) * size)
        run_id = path.removeprefix("actions/runs/").removesuffix("/jobs")
        if path == f"actions/workflows/{cv.WORKFLOW}/runs":
            self.calls.append(("runs", params.get("branch")))
            runs = sorted((r for r in self.runs if r["head_branch"] == params.get("branch")), key=lambda r: -r["id"])
            return {"total_count": len(runs), "workflow_runs": runs[page]}
        if path == f"actions/runs/{run_id}/jobs" and run_id.isdigit():
            self.calls.append(("jobs", int(run_id)))
            every = sorted(self.jobs_by_run.get(run_id, []), key=lambda j: j.get("run_attempt", 1))
            if params.get("filter", "latest") == "latest":
                last = {j["name"]: j for j in every}
                every = [j for j in every if last[j["name"]] is j]
            return {"total_count": len(every), "jobs": every[page]}
        raise AssertionError(f"FakeApi: no answer to {path} {params}")


class Case(unittest.TestCase):
    """A pull request (#7, branch feature) whose head changed the product
    file's first line, and its Build and Test run 100, which passed with
    its NPU tests a day before NOW, of a merge commit made as GitHub makes
    refs/pull/7/merge."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, self.tmp)
        self.origin, self.path = self.tmp / "origin.git", self.tmp / "work"
        hooks = self.tmp / "hooks"
        hooks.mkdir()
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(self.origin)], check=True)
        self.path.mkdir()
        self.git("init", "-q", "-b", "main")
        for key, val in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false"),
                         ("core.autocrlf", "false"), ("core.hooksPath", str(hooks))):
            self.git("config", key, val)
        self.git("remote", "add", "origin", str(self.origin))
        self.base = self.commit({PRODUCT: LINES, CI_TEST: LINES, "docs/guide.md": b"# guide\n", KNOWN: b"[]\n",
                                 ".github/workflows/build-and-test.yml": BAT}, "base")
        self.git("push", "-q", "origin", "main")
        self.git("checkout", "-q", "-b", "feature")
        self.commit({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n")}, "the change")
        self.api = FakeApi()
        self.ran(100)
        self.addCleanup(changes.build_and_test_closure.cache_clear)
        self.addCleanup(changes.build_closure.cache_clear)

    def git(self, *args: str, check: bool = True) -> str:
        res = subprocess.run(["git", *args], cwd=self.path, capture_output=True, text=True)
        if check and res.returncode:
            raise AssertionError(f"git {' '.join(args)}: {res.stderr}")
        return res.stdout.strip()

    def commit(self, files: dict, message: str = "change") -> str:
        for rel, data in files.items():
            p = self.path / rel
            if data is None:
                p.unlink()
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def head(self) -> str:
        return self.git("rev-parse", "feature")

    def on_main(self, files: dict) -> str:
        self.git("checkout", "-q", "main")
        sha = self.commit(files, "main moves on")
        self.git("push", "-q", "origin", "main")
        self.git("checkout", "-q", "feature")
        return sha

    def merge_ref(self) -> str:
        """GitHub's refs/pull/7/merge now: the head merged into main's tip,
        never fast-forwarded, pushed to origin (and kept there under a ref
        of its own, as GitHub keeps the object)."""
        self.git("checkout", "-q", "--detach", "main")
        self.git("merge", "-q", "--no-ff", "--no-edit", "feature")
        sha = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.git("push", "-q", "-f", "origin", f"{sha}:refs/pull/{PR}/merge", f"{sha}:refs/kept/{sha}")
        return sha

    def add_run(self, run_id: int, head: str, merge: str, *, created: timedelta = timedelta(days=1),
                summary: str = "success", npu: bool = True, **fields) -> dict:
        run = {"id": run_id, "path": ds.WORKFLOW_PATH, "event": "pull_request", "head_sha": head,
               "head_branch": "feature", "status": "completed", "conclusion": summary,
               "created_at": stamp(NOW - created), "repository": {"full_name": REPO},
               "head_repository": {"full_name": REPO}, "pull_requests": [], "run_attempt": 1,
               "referenced_workflows": [{"path": f"{REPO}/.github/workflows/{w}@{merge}",
                                         "ref": f"refs/pull/{PR}/merge", "sha": merge}
                                        for w in ("lin-build.yml", "win-build.yml")]}
        run.update(fields)
        self.api.runs.append(run)
        self.api.jobs_by_run[str(run_id)] = jobs(summary, npu)
        return run

    def ran(self, run_id: int, **fields) -> str:
        """A run of the head as it is, of a merge ref made now."""
        merge = self.merge_ref()
        self.add_run(run_id, self.head(), merge, **fields)
        return merge

    def re_ran(self, run_id: int, again: list) -> None:
        """The next attempt of a run: again, the jobs it runs again (all of
        them on Re-run all jobs; the failed ones and those that need them on
        Re-run failed jobs)."""
        run = next(r for r in self.api.runs if r["id"] == run_id)
        run["run_attempt"] += 1
        again = [dict(j, run_attempt=run["run_attempt"]) for j in again]
        self.api.jobs_by_run[str(run_id)] = self.api.jobs_by_run[str(run_id)] + again

    def judge(self, *extra: str, mode: str = "", event: str = "pull_request", head_repo: str = REPO,
              attempt: str = "1", run_id: int = RUN) -> tuple[dict, str]:
        """(the report output, the log) of this run: the head as it is,
        merged into main's tip and checked out, as the carry-verdict job has
        it."""
        merge = self.merge_ref() if event == "pull_request" else ""
        head = self.head()
        if merge:
            self.git("checkout", "-q", "--detach", merge)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                code = cv.main(["--event", event, "--mode", mode, "--repo-root", str(self.path), "--repository",
                                REPO, "--pr", str(PR), "--head", head, "--merge", merge, "--head-ref", "feature",
                                "--head-repo", head_repo, "--run-id", str(run_id), "--run-attempt", attempt,
                                *extra], api=self.api, now=NOW)
        finally:
            self.git("checkout", "-q", "feature")
        self.assertEqual(code, 0)
        log = out.getvalue()
        reports = [json.loads(l.split(": ", 1)[1]) for l in log.splitlines() if l.startswith("carry_verdict: ")]
        self.assertEqual(len(reports), 1, log)
        return reports[0], log

    def assert_carries(self, run_id: int = 100, **kw) -> dict:
        report, log = self.judge(**kw)
        self.assertEqual(report["verdict"], "carry", log)
        self.assertEqual(report["anchor"]["run"], run_id, log)
        self.assertIn(f"would carry the verdict of run {run_id} (head ", log)
        return report

    def assert_no_carry(self, *needles: str, **kw) -> dict:
        report, log = self.judge(**kw)
        self.assertEqual(report["verdict"], "no-carry", log)
        self.assertIn("carried verdict (shadow): would not carry", log)
        for needle in needles:
            self.assertIn(needle, log)
        return report


class Anchor(Case):
    """Which earlier run, if any, is the anchor."""

    def test_the_run_of_the_same_content(self):
        # Reopened, or marked ready: the same head, main where it was.
        report = self.assert_carries()
        self.assertEqual((report["delta"], report["delta_files"], report["main_files"]), ({}, 0, 0))
        self.assertEqual(report["anchor"]["head"], self.head())
        self.assertEqual(self.api.calls, [("runs", "feature"), ("jobs", 100)])

    def test_what_it_asks_github(self):
        # Build and Test's pull_request runs of the head branch created from
        # the day MAX_AGE and one more day before now, and a run's jobs of
        # its latest attempt alone (filter=latest), listed as devkit_swap.py
        # lists them (JOBS_PER_PAGE at a time).
        self.assert_carries()
        self.assertEqual(self.api.requests, [
            (f"actions/workflows/{cv.WORKFLOW}/runs",
             {"event": "pull_request", "branch": "feature", "created": ">=2026-12-09", "per_page": 100, "page": 1}),
            ("actions/runs/100/jobs", {"filter": "latest", "per_page": ds.JOBS_PER_PAGE, "page": 1})])
        # Past a run cancelled while an NPU test job ran, the log of that
        # job too, by its id.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure", conclusion="cancelled")
        self.api.jobs_by_run["150"] = [stopped(j["name"], 1501) if j["name"] == "Test Windows XRT" else j
                                       for j in jobs("failure")]
        self.api.logs[1501] = logged(CASE_PASS)
        self.api.requests.clear()
        self.assert_carries()
        self.assertEqual(self.api.requests[1:], [
            ("actions/runs/150/jobs", {"filter": "latest", "per_page": ds.JOBS_PER_PAGE, "page": 1}),
            ("actions/jobs/1501/logs", {}),
            ("actions/runs/100/jobs", {"filter": "latest", "per_page": ds.JOBS_PER_PAGE, "page": 1})])

    def test_the_newest_earlier_run_that_passed(self):
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150)
        self.add_run(250, self.head(), "f" * 40)  # this run's own and later runs do not count
        self.add_run(RUN, self.head(), "e" * 40)
        self.assertEqual(self.assert_carries(150)["delta"], {})

    def test_a_draft_run_without_npu_tests_is_no_anchor(self):
        # npu-gate held every NPU job of the draft's run; its summary passed.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, npu=False)
        report = self.assert_carries(100)
        self.assertEqual(sorted(report["delta"]), ["docs/notes.md"])
        self.api.runs = [r for r in self.api.runs if r["id"] != 100]
        self.assert_no_carry("no earlier run of the pull request can be the anchor", "run 150 (head ",
                             "ran no NPU test job (a draft without run-npu, a verified swap, or nothing to test)")

    def test_no_verdict_is_carried_past_a_failed_run(self):
        # Run 150 tested this very content and failed: run 100's verdict is
        # not this run's, and its jobs are not read.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure")
        head = self.head()[:10]
        report = self.assert_no_carry(f"would not carry: no earlier run of the pull request can be the anchor (newest "
                                      f"first: run 150 (head {head}) failed its summary job (failure): no older "
                                      "run's verdict is carried past it)")
        self.assertIsNone(report["anchor"])
        self.assertEqual(self.api.calls, [("runs", "feature"), ("jobs", 150)])
        # A time-out fails it too, and so does a draft's run, which ran no
        # NPU test. The steps that failed are named: a pending dev-kit swap
        # fails summary as well.
        steps = [{"name": "Gate and verdict", "conclusion": "success"},
                 {"name": ds.PENDING_STEP, "conclusion": "failure"}, {"name": "CI checks", "conclusion": "skipped"}]
        pending = [dict(j, steps=steps) if j["name"] == "summary" else j for j in jobs("failure")]
        for listed, how in ((jobs("timed_out"), "timed_out"), (jobs("failure", npu=False), "failure"),
                            (pending, f"failure: {ds.PENDING_STEP}")):
            with self.subTest(how=how):
                self.api.jobs_by_run["150"] = listed
                self.assert_no_carry(f"run 150 (head {head}) failed its summary job ({how}): no older run's")
        # Newer runs passed over are named before it.
        self.api.jobs_by_run["150"] = jobs("failure")
        self.ran(180, summary="cancelled")
        self.assert_no_carry(f"(newest first: run 180 (head {head}) did not pass its summary job (cancelled); run 150 "
                             f"(head {head}) failed its summary job (failure)")
        # The summary job's conclusion, not the run's: a failed bench job
        # fails the run, and summary only warns about it.
        self.api.runs[-1]["conclusion"] = "failure"
        self.api.jobs_by_run["180"] = jobs() + [{"name": f"{ds.BENCH_JOB_PREFIX}bench", "conclusion": "failure"}]
        self.assert_carries(180)

    def test_a_failed_run_not_of_the_pull_request_is_passed_over(self):
        # Another pull request's run on the same branch name, and a run of a
        # head force-pushed away, tested something else.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure")
        for w in self.api.runs[-1]["referenced_workflows"]:
            w["ref"] = "refs/pull/8/merge"
        self.assertEqual(self.assert_carries(100)["delta"]["docs/notes.md"],
                         {"since": "changed", "is": "documentation"})
        self.ran(160, summary="failure")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.commit({"docs/notes.md": b"y\n"}, "docs, again")
        self.assert_carries(100)

    def test_a_cancelled_run_is_passed_over(self):
        # A newer push cancels a pull request's run: its summary tells
        # nothing of what it tested, nor does one skipped, unfinished or not
        # listed.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="cancelled")
        for listed, how in ((jobs("cancelled"), "cancelled"), (jobs("skipped"), "skipped"), (jobs(None), "None"),
                            ([j for j in jobs() if j["name"] != "summary"], "not found")):
            with self.subTest(summary=how):
                self.api.jobs_by_run["150"] = listed
                self.assertEqual(self.assert_carries(100)["delta"]["docs/notes.md"],
                                 {"since": "changed", "is": "documentation"})
        self.api.jobs_by_run["100"] = jobs("cancelled")
        self.assert_no_carry(f"(newest first: run 150 (head {self.head()[:10]}) did not pass its summary job (not "
                             "found); run 100 (head ", "did not pass its summary job (cancelled))")

    def test_a_run_cancelled_before_a_job_failed_is_passed_over(self):
        # As GitHub lists a run a newer push cancelled: the run concluded
        # cancelled, its test jobs cancelled, and summary, which runs
        # whatever happens, failed on them.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure", conclusion="cancelled")
        cancelled = [dict(j, conclusion="cancelled") if j["name"].startswith("Test ") else j for j in jobs("failure")]
        self.api.jobs_by_run["150"] = cancelled
        self.assertEqual(self.assert_carries(100)["delta"]["docs/notes.md"],
                         {"since": "changed", "is": "documentation"})
        # A failed bench job does not count: summary only warns about it.
        self.api.jobs_by_run["150"] = cancelled + [{"name": f"{ds.BENCH_JOB_PREFIX}bench", "conclusion": "failure"}]
        self.assert_carries(100)
        # Named among the runs passed over when nothing older qualifies.
        self.api.jobs_by_run["100"] = jobs("cancelled")
        self.assert_no_carry(f"(newest first: run 150 (head {self.head()[:10]}) was cancelled before any job failed "
                             "(its summary job: failure); run 100 (head ")

    def test_a_failed_carry_verdict_job_does_not_count(self):
        # The carry-verdict job continues on error and fails no run, but can
        # still fail outside its steps (Set up job, a lost runner), as
        # devkit_swap.check_jobs has it: a run cancelled with it as the only
        # failed job besides summary was cancelled before any job failed.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure", conclusion="cancelled")
        cancelled = [dict(j, conclusion="cancelled") if j["name"].startswith("Test ") else j for j in jobs("failure")]
        self.api.jobs_by_run["150"] = cancelled + [{"name": ds.CARRY_VERDICT_JOB, "conclusion": "failure"}]
        self.assertEqual(self.assert_carries(100)["delta"]["docs/notes.md"],
                         {"since": "changed", "is": "documentation"})
        self.api.jobs_by_run["100"] = jobs("cancelled")
        self.assert_no_carry(f"(newest first: run 150 (head {self.head()[:10]}) was cancelled before any job failed "
                             "(its summary job: failure); run 100 (head ")

    def test_a_cancelled_run_in_which_a_job_failed_ends_the_search(self):
        # The cancel came after a test job had failed (or timed out): what
        # the run tested failed, so no older run's verdict is carried past
        # it, cancelled or not.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure", conclusion="cancelled")
        head = self.head()[:10]
        for how in ("failure", "timed_out"):
            with self.subTest(job=how):
                self.api.jobs_by_run["150"] = [
                    dict(j, conclusion=how) if j["name"] == "Test Linux XRT portable"
                    else dict(j, conclusion="cancelled") if j["name"].startswith("Test ") else j
                    for j in jobs("failure")]
                self.assert_no_carry(f"run 150 (head {head}) failed its summary job (failure): no older run's")
        # A run that concluded failure, not cancelled, ends it as before.
        self.api.runs[-1]["conclusion"] = "failure"
        self.api.jobs_by_run["150"] = jobs("failure")
        self.assert_no_carry(f"run 150 (head {head}) failed its summary job (failure): no older run's")

    def test_a_run_cancelled_after_its_summary_job_passed(self):
        # The cancel landed once summary had passed, the carry-verdict job
        # still going (summary needs every job but that one): GitHub
        # concludes the run cancelled, but summary waited for every test job
        # and passed, so the run's verdict is a pass. Its summary did not
        # fail, so job_problems judges it: the anchor when an NPU test job
        # passed.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, conclusion="cancelled")
        late = [{"name": ds.CARRY_VERDICT_JOB, "conclusion": "cancelled"}]
        self.api.jobs_by_run["150"] = jobs() + late
        self.assertEqual(self.assert_carries(150)["delta"], {})
        # Passed over when it ran no NPU test, as a draft's run is.
        self.api.jobs_by_run["150"] = jobs(npu=False) + late
        self.assertEqual(sorted(self.assert_carries(100)["delta"]), ["docs/notes.md"])
        self.api.jobs_by_run["100"] = jobs("cancelled")
        self.assert_no_carry(f"(newest first: run 150 (head {self.head()[:10]}) ran no NPU test job (a draft without "
                             "run-npu, a verified swap, or nothing to test); run 100 (head ")

    def cancelled_mid_test(self, logs: dict) -> str:
        """Run 150 of a docs push, cancelled while its Test Linux XRT
        portable (job 1501), Test Windows XRT (job 1502) and MSI smoke test
        (job 1503, no NPU test) ran and before a runner took its Test
        Windows HIPEP, its chat parts done (passed, listed with their
        runner and steps, as the API lists a job that ran: jobs 16xx, no
        log here): its summary failed on them. logs: job id -> its log. The
        head, as the report names it."""
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure", conclusion="cancelled")
        ids = {"Test Linux XRT portable": 1501, "Test Windows XRT": 1502, "MSI smoke test (hosted)": 1503}
        self.api.jobs_by_run["150"] = [
            stopped(j["name"], ids[j["name"]]) if j["name"] in ids
            else dict(j, conclusion="cancelled") if j["name"].startswith("Test Windows HIPEP")
            else stopped(j["name"], 1600 + k, "success") if j["name"].startswith("Test ") else j
            for k, j in enumerate(jobs("failure"))]
        self.api.logs.update(logs)
        return self.head()[:10]

    def test_a_case_failed_before_the_cancel_ends_the_search(self):
        # A test job that had failed a case concludes cancelled when the
        # cancel lands before its last suite ran: the npu_test harness fails
        # its job only once every suite has run. What it tested failed, so
        # no older run's verdict is carried past it. Only the logs of the
        # NPU test jobs the cancel stopped are read, up to the first FAIL.
        second = CASE_FAIL.replace("parallel", "required")
        head = self.cancelled_mid_test({1501: logged(CASE_PASS, CASE_KNOWN, CASE_FAIL, second),
                                        1502: logged(CASE_PASS, end="\r\n")})
        report = self.assert_no_carry(f"(newest first: run 150 (head {head}) was cancelled after its Test Linux XRT "
                                      f"portable (job 1501) had failed a case ({FIRST_FAIL}): no older run's verdict "
                                      "is carried past it)")
        self.assertIsNone(report["anchor"])
        self.assertEqual(self.api.calls, [("runs", "feature"), ("jobs", 150), ("log", 1501)])
        # In a Windows job's log (CRLF), with a case name with spaces and no
        # detail, after a log with none.
        self.api.logs.update({1501: logged(CASE_PASS, CASE_SKIP),
                              1502: logged(CASE_WARN, "  FAIL setup/new model [x:1] (0.0s)", end="\r\n")})
        self.assert_no_carry(f"run 150 (head {head}) was cancelled after its Test Windows XRT (job 1502) had failed a "
                             "case (FAIL setup/new model [x:1]): no older run's verdict is carried past it")

    def test_a_cancelled_run_whose_test_jobs_failed_no_case_is_passed_over(self):
        # PASS, SKIP and WARN lines only, a known failure among them (the
        # harness records it as a WARN): the run was cancelled before
        # anything failed.
        head = self.cancelled_mid_test({1501: logged(CASE_PASS, CASE_KNOWN, CASE_WARN),
                                        1502: logged(CASE_SKIP, CASE_PASS, end="\r\n")})
        self.assertEqual(self.assert_carries(100)["delta"]["docs/notes.md"],
                         {"since": "changed", "is": "documentation"})
        self.assertEqual(self.api.calls, [("runs", "feature"), ("jobs", 150), ("log", 1501), ("log", 1502),
                                          ("jobs", 100)])
        self.api.jobs_by_run["100"] = jobs("cancelled")
        self.assert_no_carry(f"(newest first: run 150 (head {head}) was cancelled before any job failed (its summary "
                             "job: failure; no FAIL in the logs of the 2 NPU test job(s) it stopped); run 100 (head ")

    def test_a_log_that_cannot_be_read_ends_the_search(self):
        # Whether a case had failed is not known: GitHub has no log (it
        # expired), the API failed, or the jobs list gave no job id.
        head = self.cancelled_mid_test({1501: logged(CASE_PASS)})
        self.assert_no_carry(f"(newest first: run 150 (head {head}) was cancelled, and the log of its Test Windows XRT "
                             "(job 1502), which the cancel stopped, cannot be read to tell whether a case had failed "
                             "(GitHub API actions/jobs/1502/logs: HTTP 404): no older run's verdict is carried past "
                             "it)")
        self.api.logs[1502] = ds.SwapError("GitHub API actions/jobs/1502/logs: HTTP 502")
        self.assert_no_carry("(job 1502), which the cancel stopped, cannot be read to tell whether a case had failed "
                             "(GitHub API actions/jobs/1502/logs: HTTP 502): no older run's")
        self.api.logs[1502] = logged(CASE_PASS)
        del next(j for j in self.api.jobs_by_run["150"] if j["name"] == "Test Windows XRT")["id"]
        self.assert_no_carry("the log of its Test Windows XRT (job None), which the cancel stopped, cannot be read to "
                             "tell whether a case had failed (the jobs list gives no id)")

    def test_at_most_twenty_job_logs_are_read(self):
        # Each run cancelled by the next push while eight NPU test jobs ran.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        tests = ["Test Linux XRT portable", "Test Linux XRT portable (chat)", "Test Linux HRX portable",
                 "Test Linux HRX portable (chat)", "Test Windows XRT", "Test Windows XRT (chat)", "Test Windows HRX",
                 "Test Windows HRX (chat)"]
        for run_id in (101, 102, 103):
            self.ran(run_id, summary="failure", conclusion="cancelled")
            self.api.jobs_by_run[str(run_id)] = [j for j in jobs("failure") if not j["name"].startswith("Test ")] + [
                stopped(name, run_id * 10 + i) for i, name in enumerate(tests)]
            self.api.logs.update({run_id * 10 + i: logged(CASE_PASS) for i in range(len(tests))})
        head = self.head()[:10]
        self.assertEqual(cv.MAX_LOGS, 20)
        self.assert_no_carry(f"run 102 (head {head}) was cancelled before any job failed (its summary job: failure; no "
                             f"FAIL in the logs of the 8 NPU test job(s) it stopped); run 101 (head {head}) and older: "
                             "no more than 20 job logs are read (the run's cancel stopped 8 NPU test job(s))")
        self.assertEqual([c for c in self.api.calls if c[0] == "log"],
                         [("log", i) for i in [*range(1030, 1038), *range(1020, 1028)]])
        with mock.patch.object(cv, "MAX_LOGS", 24):
            self.assert_carries(100)

    def test_a_run_that_has_not_completed_ends_the_search(self):
        # A newer run of the pull request cancels it as it starts, and the
        # run completes once its jobs have stopped and its summary job ran,
        # which can be after this run's judge reads it: whether it failed
        # (here a case had) is not known yet, so no older run's verdict is
        # carried past it, and nothing of it is read.
        head = self.cancelled_mid_test({1501: logged(CASE_PASS, CASE_FAIL), 1502: logged(CASE_PASS)})
        self.api.runs[-1].update(status="in_progress", conclusion=None)
        report = self.assert_no_carry(f"(newest first: run 150 (head {head}) has not completed (in_progress; a newer "
                                      "run is cancelling it), so whether it failed is not known yet: no older run's "
                                      "verdict is carried past it)")
        self.assertIsNone(report["anchor"])
        self.assertEqual(self.api.calls, [("runs", "feature")])
        # Once it has completed, it is judged.
        self.api.runs[-1].update(status="completed", conclusion="cancelled")
        self.assert_no_carry(f"run 150 (head {head}) was cancelled after its Test Linux XRT portable (job 1501) had "
                             f"failed a case ({FIRST_FAIL})")
        # One not of the pull request is passed over, completed or not:
        # another pull request's on the branch, or one of a head
        # force-pushed away.
        self.api.runs[-1].update(status="queued", conclusion=None)
        for w in self.api.runs[-1]["referenced_workflows"]:
            w["ref"] = "refs/pull/8/merge"
        self.assert_carries(100)
        for w in self.api.runs[-1]["referenced_workflows"]:
            w["ref"] = f"refs/pull/{PR}/merge"
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.commit({"docs/notes.md": b"y\n"}, "docs, again")
        self.assert_carries(100)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_run_that_failed_with_mains_change(self):
        # Main changes a file the pull request does not touch, and breaks
        # it: run 150, of a docs push, is the one run that tested the pull
        # request with main's change, and it failed. This run, of another
        # docs push, carries nothing; past run 150, run 100 would be the
        # anchor, main's change set aside as main's alone.
        self.on_main({"src/server/y.cpp": b"// main's change\n"})
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150, summary="failure")
        failed = self.head()
        self.commit({"docs/notes.md": b"y\n"}, "docs, again")
        report = self.assert_no_carry(f"run 150 (head {failed[:10]}) failed its summary job (failure): no older run's "
                                      "verdict is carried past it")
        self.assertEqual((report["anchor"], report["delta"]), (None, {}))
        self.api.jobs_by_run["150"] = jobs("cancelled")
        report = self.assert_carries(100)
        self.assertEqual((report["delta"], report["main_files"]),
                         ({"docs/notes.md": {"since": "edited", "is": "documentation"}}, 1))

    def test_a_runs_latest_attempt_is_its_verdict(self):
        # An NPU test job failed, and summary after it.
        red = ("Test Windows XRT", "summary")
        failed = [dict(j, conclusion="failure") if j["name"] in red else j for j in jobs()]
        # Re-run all jobs: run 150 passed, then failed.
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.ran(150)
        self.re_ran(150, failed)
        self.assert_no_carry(f"run 150 (head {self.head()[:10]}) failed its summary job (failure)")

        # Read with the jobs of every attempt, the oldest first, its first
        # summary job, which passed, would make run 150 the anchor.
        def every_attempt(api, run_id):
            return api._paged(f"actions/runs/{run_id}/jobs", "jobs", {"filter": "all"})
        with mock.patch.object(ds.Api, "jobs", every_attempt):
            self.assert_carries(150)
        # Re-run failed jobs: run 160 failed, then passed.
        self.ran(160, summary="failure")
        self.api.jobs_by_run["160"] = failed
        self.assert_no_carry(f"run 160 (head {self.head()[:10]}) failed its summary job (failure)")
        self.re_ran(160, [{"name": n, "conclusion": "success"} for n in red])
        self.assert_carries(160)

    def test_an_anchor_older_than_seven_days(self):
        self.api.runs[0]["created_at"] = stamp(NOW - timedelta(days=7, minutes=1))
        report = self.assert_no_carry("run 100 (head ", "and older: created more than 7 days ago")
        self.assertIsNone(report["anchor"])
        self.assertEqual(self.api.calls, [("runs", "feature")])
        self.api.runs[0]["created_at"] = stamp(NOW - timedelta(days=7))
        self.assert_carries()

    def test_another_pull_requests_run(self):
        # The same branch name, another pull request (an older one, closed).
        self.api.runs[0]["referenced_workflows"][0]["ref"] = "refs/pull/8/merge"
        self.assert_no_carry("did not load its workflows from refs/pull/7/merge (another pull request's run)")
        for w in self.api.runs[0]["referenced_workflows"]:
            w["ref"] = "refs/pull/8/merge"
        self.assert_no_carry("did not load its workflows from refs/pull/7/merge")
        # A run that lists its pull request names it.
        for w in self.api.runs[0]["referenced_workflows"]:
            w["ref"] = f"refs/pull/{PR}/merge"
        self.api.runs[0]["pull_requests"] = [{"number": 8}]
        self.assert_no_carry("is of pull request(s) [8], not #7")
        self.api.runs[0]["pull_requests"] = [{"number": PR}]
        self.assert_carries()

    def test_a_forks_run_is_no_anchor(self):
        self.api.runs[0]["head_repository"] = {"full_name": "x/r"}
        self.assert_no_carry("is not of o/r on a branch of o/r")

    def test_a_forks_pull_request_is_not_applicable(self):
        report, log = self.judge(head_repo="x/r")
        self.assertEqual(report["verdict"], "n/a")
        self.assertIn("carried verdict: not applicable: the pull request is from a fork (x/r)", log)
        self.assertEqual(self.api.calls, [])

    def test_a_force_pushed_head_is_no_anchor(self):
        self.git("reset", "-q", "--hard", self.base)
        self.commit({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n")}, "the change, again")
        self.assert_no_carry("has a head that is no commit of the pull request (force-pushed since)")

    def test_a_run_still_going_or_of_another_kind_is_no_anchor(self):
        self.api.runs[0]["status"] = "in_progress"
        self.assert_no_carry("run 100 (head ", "has not completed (in_progress; a newer run is cancelling it)")
        self.api.runs[0].update(status="completed", event="workflow_dispatch")
        self.assert_no_carry("is a workflow_dispatch run")
        self.api.runs[0].update(event="pull_request", path=".github/workflows/other.yml")
        self.assert_no_carry("is not of .github/workflows/build-and-test.yml")

    def test_no_run_at_all(self):
        self.api.runs.clear()
        report = self.assert_no_carry("no earlier run of the pull request in the last 7 days")
        self.assertIsNone(report["anchor"])

    def test_at_most_ten_runs_have_their_jobs_read(self):
        # Each cancelled by the next push.
        self.api.jobs_by_run["100"] = jobs("cancelled")
        for run_id in range(101, 113):
            self.ran(run_id, summary="cancelled")
        self.assert_no_carry(f"run 108 (head {self.head()[:10]}) did not pass its summary job (cancelled); and 5 more; "
                             f"run 102 (head {self.head()[:10]}) and older: no more than 10 runs' jobs are read")
        self.assertEqual([c for c in self.api.calls if c[0] == "jobs"], [("jobs", i) for i in range(112, 102, -1)])

    def test_its_merge_commit_is_fetched(self):
        # The carry-verdict job's clone has the run's merge commit from no ref.
        other = self.tmp / "other"
        subprocess.run(["git", "clone", "-q", str(self.origin), str(other)], check=True)
        self.git("push", "-q", "origin", "feature")
        config = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                  "-c", f"core.hooksPath={self.tmp / 'hooks'}")
        for args in (("fetch", "-q", "origin"), ("checkout", "-q", "--detach", "origin/main"),
                     ("merge", "-q", "--no-ff", "--no-edit", "origin/feature"),
                     ("push", "-q", "origin", "HEAD:refs/kept/elsewhere")):
            subprocess.run(["git", *config, *args], cwd=other, check=True, capture_output=True)
        merge = subprocess.run(["git", "rev-parse", "HEAD"], cwd=other, capture_output=True, text=True,
                               check=True).stdout.strip()
        self.assertEqual(self.git("cat-file", "-t", merge, check=False), "")
        self.api.runs[0]["referenced_workflows"] = [{"path": f"{REPO}/.github/workflows/lin-build.yml@{merge}",
                                                     "ref": f"refs/pull/{PR}/merge", "sha": merge}]
        self.assert_carries()
        self.assertEqual(self.git("cat-file", "-t", merge), "commit")
        # A merge commit that cannot be had, or that is no merge of the head.
        self.api.runs[0]["referenced_workflows"][0]["sha"] = "0123456789" * 4
        self.assert_no_carry("run 100's merge commit 0123456789 cannot be fetched")
        self.api.runs[0]["referenced_workflows"][0]["sha"] = self.base
        self.assert_no_carry(f"run 100's merge commit {self.base[:10]} is no merge of its head")


class HarnessLines(unittest.TestCase):
    """FAIL_LINE against what the npu_test harness prints for each case it
    records (harness.Context.record), as a job log has it."""

    def printed(self, *results) -> list:
        """The lines the harness prints for results, with one known
        failure: api test_reasoning.* on qwen3:0.6b, until 2026-12-31."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        ctx = harness.Context(flm_bin="flm", label="linux-xrt-portable", tier="pr", plan=None, out_dir=tmp,
                              request_timeout=1)
        ctx.known = harness.KnownFailures([{"suite": "api", "case": "test_reasoning.*", "models": ["qwen3:0.6b"],
                                            "owner": "o", "issue": "https://github.com/o/r/issues/1",
                                            "expires": "2026-12-31", "why": "w"}], date(2026, 12, 17))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for result in results:
                ctx.record(result)
        return out.getvalue().splitlines()

    def test_the_anchor_tests_log_what_the_harness_prints(self):
        Result = harness.Result
        self.assertEqual(self.printed(
            Result("chat", "stream-two-turns", harness.PASS, "qwen3:0.6b", seconds=2.1),
            Result("chat", "vision-photo", harness.SKIP, "qwen3:0.6b",
                   "pr tier: the photo case of this family runs nightly"),
            Result("asr", "wer", harness.WARN, "whisper-v3:turbo", "WER 0.31 above the expected 0.25", 12.0),
            Result("api", "test_reasoning.think_on_nonstream", harness.FAIL, "qwen3:0.6b",
                   "the model stopped after thinking without an answer", 3.4),
            Result("api", "test_tool_calls.parallel", harness.FAIL, "qwen3:0.6b", "no tool call in the reply", 5.2)),
            [CASE_PASS, CASE_SKIP, CASE_WARN, CASE_KNOWN, CASE_FAIL])

    def test_a_known_failure_is_no_fail_line(self):
        # The harness records it as a WARN, and fails nothing.
        lines = self.printed(harness.Result("api", "test_reasoning.think_on_stream", harness.FAIL, "qwen3:0.6b",
                                            "leaked", 1.0), harness.Result("serving", "queue", harness.PASS))
        self.assertEqual([line.split()[0] for line in lines], ["WARN", "PASS"])
        self.assertEqual(cv.first_failure(logged(*lines)), "")

    def test_a_failed_case_is_a_fail_line(self):
        # With or without a model and a detail, a case name with spaces or
        # slashes, a detail over several lines.
        Result, FAIL = harness.Result, harness.FAIL
        for result, want in (
                (Result("api", "test_tool_calls.parallel", FAIL, "qwen3:0.6b", "no tool call"), FIRST_FAIL),
                (Result("setup", "new model", FAIL, "x:1", "not listed"), "FAIL setup/new model [x:1]"),
                (Result("chat", "server-gone", FAIL, detail="could not be restarted"), "FAIL chat/server-gone"),
                (Result("chat", "stream-two-turns", FAIL, "qwen3:0.6b"), "FAIL chat/stream-two-turns [qwen3:0.6b]"),
                (Result("chat", "reject-model:/api/generate:no-such-model:missing", FAIL, "qwen3:0.6b", "HTTP 200"),
                 "FAIL chat/reject-model:/api/generate:no-such-model:missing [qwen3:0.6b]"),
                (Result("api", "test_errors.unknown_model", FAIL, "qwen3:0.6b", "status 500\nTraceback (most recent "
                        "call last):\n  FAIL x"), "FAIL api/test_errors.unknown_model [qwen3:0.6b]")):
            with self.subTest(want=want):
                lines = self.printed(harness.Result("chat", "answer", harness.PASS, "qwen3:0.6b"), result)
                for end in ("\n", "\r\n"):
                    self.assertEqual(cv.first_failure(logged(*lines, end=end)), want)
                self.assertEqual(cv.first_failure("\n".join(lines)), want)


class JobLog(unittest.TestCase):
    """Api.job_log: GitHub answers with a redirect to the log in its
    storage, followed without the token. A local server stands in for the
    API, urlopen for the storage."""

    def serve(self, codes: list, location: str = "https://results.example/log?sig=1") -> tuple:
        """(an Api of a local server, the path and Authorization header of
        each request it got). The server answers each request with the
        next of codes, a redirect with location."""
        import http.server
        import threading
        seen, codes = [], list(codes)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization")))
                code = codes.pop(0)
                self.send_response(code)
                if code in (301, 302, 303, 307, 308):
                    self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        sleep = mock.patch.object(ds.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)
        return cv.Api(REPO, "secret", base=f"http://127.0.0.1:{server.server_port}"), seen

    def storage(self, *answers):
        """urlopen as the storage: each call answers with the next of
        answers, bytes, an exception to raise or a response (sent); the
        requests in .asked."""
        answers = list(answers)

        def urlopen(req, timeout):
            urlopen.asked.append((req.full_url, req.get_header("Authorization")))
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return io.BytesIO(answer) if isinstance(answer, bytes) else answer
        urlopen.asked = []
        return mock.patch.object(cv.urllib.request, "urlopen", urlopen), urlopen

    @staticmethod
    def sent(raw: bytes) -> http.client.HTTPResponse:
        """The storage's response as http.client reads it from a connection
        that closes after raw (its status line, headers and body)."""
        class Connection:
            def makefile(self, mode):
                return io.BytesIO(raw)
        resp = http.client.HTTPResponse(Connection())
        resp.begin()
        return resp

    def test_the_redirect_is_followed_without_the_token(self):
        api, seen = self.serve([302])
        text = logged(CASE_PASS, CASE_FAIL, end="\r\n")
        patch, urlopen = self.storage(("\ufeff" + text).encode())
        with patch:
            self.assertEqual(api.job_log(1501), text)
        self.assertEqual(seen, [(f"/repos/{REPO}/actions/jobs/1501/logs", "Bearer secret")])
        self.assertEqual(urlopen.asked, [("https://results.example/log?sig=1", None)])

    def test_a_server_error_asks_for_the_redirect_again(self):
        # Retried as devkit_swap.Api retries, the redirect asked for again:
        # its address expires.
        api, seen = self.serve([302, 302])
        busy = urllib.error.HTTPError("https://results.example/log?sig=1", 503, "busy", None, None)
        patch, urlopen = self.storage(busy, logged(CASE_PASS).encode())
        with patch, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(api.job_log(1501), logged(CASE_PASS))
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(urlopen.asked), 2)

    def test_a_download_that_broke_off_is_no_log(self):
        # The storage closed the connection short of the Content-Length it
        # sent (http.client's read then ends quietly) or within a chunk
        # (IncompleteRead): part of the log, whose FAIL may be in the rest.
        # Tried again, the redirect asked for again, then a SwapError.
        text = logged(CASE_PASS, CASE_FAIL).encode()
        whole = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(text), text)
        short = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(text), text[:50])
        chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n%x\r\n%s" % (len(text), text[:50])
        api, seen = self.serve([302, 302])
        patch, _ = self.storage(self.sent(short), self.sent(whole))
        with patch, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(api.job_log(1501), text.decode())
        self.assertEqual(len(seen), 2)
        path = "GitHub API actions/jobs/7/logs: "
        for raw, want in ((short, f"the download broke off after 50 of {len(text)} bytes"),
                          (chunked, "the download broke off (IncompleteRead(")):
            with self.subTest(want=want):
                api, seen = self.serve([302] * 4)
                patch, _ = self.storage(*(self.sent(raw) for _ in range(4)))
                with patch, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(ds.SwapError) as raised:
                    api.job_log(7)
                self.assertTrue(str(raised.exception).startswith(path + want), raised.exception)
                self.assertEqual(len(seen), 4)

    def test_what_cannot_be_read(self):
        # An API error, no log in the storage (a job no runner took: the
        # API redirects, and the storage answers 404), no redirect, a
        # redirect elsewhere than https, or more than LOG_LIMIT.
        gone = urllib.error.HTTPError("https://results.example/log?sig=1", 404, "BlobNotFound", None, None)
        path = "GitHub API actions/jobs/7/logs: "
        for codes, location, answer, want in (
                ([410], "", None, "HTTP 410"),
                ([302], "https://results.example/log?sig=1", gone, "HTTP 404"),
                ([200], "", None, "no redirect to the file"),
                ([302], "http://results.example/log", None, "a redirect elsewhere than https"),
                ([302], "https://results.example/log?sig=1", b"x" * ((1 << 20) + 1), "larger than 1 MB")):
            with self.subTest(want=want):
                api, _ = self.serve(codes, location)
                patch, urlopen = self.storage(answer)
                with patch, mock.patch.object(cv, "LOG_LIMIT", 1 << 20), self.assertRaises(ds.SwapError) as raised:
                    api.job_log(7)
                self.assertEqual(str(raised.exception), path + want)


class Delta(Case):
    """What differs from what the anchor tested, and what needs a test."""

    def test_docs_only(self):
        self.commit({"docs/notes.md": b"x\n", "docs/guide.md": None}, "docs")
        report = self.assert_carries()
        self.assertEqual(report["delta"], {"docs/guide.md": {"since": "changed", "is": "documentation"},
                                           "docs/notes.md": {"since": "changed", "is": "documentation"}})

    def test_ci_unit_tests_only(self):
        self.commit({CI_TEST: LINES + b"line 9\n", ".github/script/ci/test_new.py": b"# test\n"}, "tests")
        report, log = self.judge()
        self.assertEqual(report["verdict"], "carry", log)
        self.assertEqual(report["delta"][CI_TEST], {"since": "changed", "is": "used by no Build and Test job"})
        self.assertIn("delta = 2 file(s), none needs a test", log)

    def test_ci_no_job_uses_as_the_checkout_says(self):
        # A script/ci file the checkout's build-and-test.yml does not name
        # is used by no job. Read from --repo-root, never from the judge's
        # own tree (main's .github/script/ci alone); when it cannot be read,
        # every CI file counts as used.
        self.commit({".github/script/ci/brand_new.py": b"# x\n"}, "a script")
        with mock.patch.object(changes, "REPO_ROOT", self.tmp / "judge"):
            self.assertEqual(self.assert_carries()["delta"][".github/script/ci/brand_new.py"]["is"],
                             "used by no Build and Test job")
        with mock.patch.object(changes, "build_and_test_closure", return_value=None):
            report = self.assert_no_carry("need a test: .github/script/ci/brand_new.py (changed since; ")
        # (The checkout has no build workflow either, so it is a build input.)
        self.assertEqual(report["delta"][".github/script/ci/brand_new.py"]["is"], "a build input")

    def test_a_product_edit(self):
        self.commit({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n").replace(b"line 4\n", b"line 4 (fix)\n"),
                     "docs/notes.md": b"x\n"}, "review fix")
        report = self.assert_no_carry(f"1 of the 2 file(s) that differ from what run 100 tested need a test: "
                                      f"{PRODUCT} (changed since; product code)")
        self.assertEqual(report["anchor"]["run"], 100)

    def test_what_is_not_harmless(self):
        self.commit({"src/lib/xrt/README.md": b"x\n", "flm-dev-kit/FLM_DLL/detail/foo/foo.cpp": b"int f();\n",
                     "flm-dev-kit/FLM_DLL/NOTES.md": b"x\n", "debian/control": b"x\n",
                     ".github/script/npu_test/harness.py": b"# x\n", ".github/script/ci/merge_reports.py": b"# x\n"},
                    "many")
        report = self.assert_no_carry("5 of the 6 file(s)")
        self.assertEqual({p: d["is"] for p, d in report["delta"].items()},
                         {"src/lib/xrt/README.md": "a prebuilt binary",
                          "flm-dev-kit/FLM_DLL/detail/foo/foo.cpp": "dev-kit",
                          "flm-dev-kit/FLM_DLL/NOTES.md": "documentation",
                          "debian/control": "a build input",
                          ".github/script/npu_test/harness.py": "used by a Build and Test job",
                          ".github/script/ci/merge_reports.py": "changes a verdict"})

    def test_a_known_failures_change(self):
        # OUTSIDE_BUILD_AND_TEST, but it turns a FAIL into a WARN: dropping
        # an entry the anchor passed with would fail a run now.
        self.commit({KNOWN: known("2027-02-01")}, "a known failure")
        report = self.assert_no_carry(f"{KNOWN} (changed since; changes a verdict)")
        self.assertEqual(report["delta"][KNOWN], {"since": "changed", "is": "changes a verdict"})
        self.assertNotIn("pull request's own", json.dumps(report))

    def test_the_anchor_passed_with_the_pull_requests_known_failure(self):
        self.commit({KNOWN: known("2027-02-01")}, "a known failure")
        self.ran(150)
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        self.assert_no_carry(f"run 150 passed with the pull request's own {KNOWN}: its verdict came from the pull "
                             "request's copy")

    def test_a_known_failure_that_expired_since(self):
        # Main's own entry, which the anchor ran with.
        for expires, carries in (("2026-12-17", False), ("2026-12-15", False), ("2026-12-18", False),
                                 ("2026-12-14", True), ("2026-12-19", True)):
            with self.subTest(expires=expires):
                self.api.runs.clear()
                self.on_main({KNOWN: known(expires)})
                self.ran(100)
                if carries:
                    self.assert_carries()
                else:
                    self.assert_no_carry(f"known failure(s) of {KNOWN} expire between run 100 and now (api test_x.* "
                                         f"({expires})): run 100 may have passed with them")
        self.on_main({KNOWN: b"{not json"})
        self.api.runs.clear()
        self.ran(100)
        self.assert_no_carry(f"{KNOWN} at ")

    def test_a_re_run_of_all_jobs(self):
        self.assert_no_carry("this is attempt 2 of the run: Re-run all jobs asks for every test again", attempt="2")
        self.assertEqual(self.api.calls, [])

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_clean_merge_of_main(self):
        # main adds a product file and edits a doc: its change alone, in
        # GitHub's merge ref, and in the head once it merges main.
        self.on_main({"src/server/y.cpp": b"//\n", "docs/guide.md": b"# guide, again\n"})
        report = self.assert_carries()
        self.assertEqual((report["delta"], report["main_files"]), ({}, 2))
        self.git("merge", "-q", "--no-edit", "main")
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        report, log = self.judge()
        self.assertEqual(report["verdict"], "carry", log)
        self.assertEqual((report["delta"], report["main_files"]),
                         ({"docs/notes.md": {"since": "edited", "is": "documentation"}}, 2))
        self.assertIn("; 2 file(s) only main changed since", log)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_file_both_sides_changed(self):
        # git merges the pull request's line 1 with main's line 8 cleanly,
        # but that file was never built or tested.
        self.on_main({PRODUCT: LINES.replace(b"line 8\n", b"line 8 (main)\n")})
        report = self.assert_no_carry(f"{PRODUCT} (changed on both sides: git's clean merge of main, never tested "
                                      "together; product code)")
        self.assertEqual(report["delta"], {PRODUCT: {"since": "merged", "is": "product code"}})
        # A CI unit test both sides changed needs no test here.
        self.on_main({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n").replace(b"line 8\n", b"line 8 (main)\n")})
        self.git("merge", "-q", "--no-edit", "main")
        self.commit({CI_TEST: LINES.replace(b"line 1\n", b"line 1 (pr)\n")}, "a test")
        self.ran(150)
        self.on_main({CI_TEST: LINES.replace(b"line 8\n", b"line 8 (main)\n")})
        report = self.assert_carries(150)
        self.assertEqual(report["delta"], {CI_TEST: {"since": "merged", "is": "used by no Build and Test job"}})

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_conflict_resolved_by_hand(self):
        self.on_main({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (main)\n")})
        self.assertNotEqual(subprocess.run(["git", "merge", "-q", "main"], cwd=self.path,
                                           capture_output=True).returncode, 0)
        self.commit({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr and main)\n")}, "merge main")
        self.assert_no_carry(f"{PRODUCT} (a conflict merging main, resolved by hand; product code)")

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_change_of_mains_the_merge_drops(self):
        self.on_main({"src/server/y.cpp": b"//\n"})
        self.git("merge", "-q", "--no-edit", "-s", "ours", "main")
        self.assert_no_carry("src/server/y.cpp (main's change to it is dropped; product code)")

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_main_changed_a_verdict_input(self):
        self.on_main({KNOWN: known("2027-02-01")})
        report = self.assert_no_carry(f"main changed {KNOWN} since run 100: it changes a verdict")
        self.assertEqual(report["delta"], {})

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_main_moved_the_dev_kit_under_the_pull_requests(self):
        source = "flm-dev-kit/FLM_DLL/detail/foo/foo.cpp"
        self.commit({source: b"int f();\n"}, "engine")
        self.ran(150)
        later = self.on_main({"flm-dev-kit/FLM_DLL/detail/bar/bar.cpp": b"int g();\n"})
        self.assert_no_carry(f"the pull request changes the dev-kit sources or binaries ({source}) and main gained "
                             f"1 commit(s) touching them since run 150's base (e.g. {later[:10]})")
        # Without dev-kit source of its own, main's is main's.
        self.commit({source: None}, "no engine")
        self.ran(160)
        self.on_main({"flm-dev-kit/FLM_DLL/detail/bar/bar.cpp": b"int g(int);\n"})
        self.assert_carries(160)

    def test_main_that_is_no_descendant_of_the_anchors(self):
        main_then = self.on_main({"docs/other.md": b"x\n"})
        self.ran(150)
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.base)
        self.commit({"docs/other.md": b"y\n"}, "main rewritten")
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.assert_no_carry(f"the main run 150 tested ({main_then[:10]}) is no commit of this run's main")

    def test_git_that_cannot_merge_main(self):
        self.on_main({"src/server/y.cpp": b"//\n"})
        with mock.patch.object(ds.Git, "merge_tree", return_value=None):
            self.assert_no_carry("git cannot merge main", "into run 100's merge commit again")


class Switch(Case):
    """CI_CARRY_VERDICT, the events, the outputs: it only reports."""

    def test_off_judges_nothing(self):
        summary = self.tmp / "summary.md"
        report, log = self.judge("--summary", str(summary), mode="off")
        self.assertEqual(report["verdict"], "off")
        self.assertIn("carried verdict: off: CI_CARRY_VERDICT is off: nothing judged", log)
        self.assertEqual(self.api.calls, [])
        self.assertFalse(summary.exists())

    def test_shadow_by_default(self):
        for mode in ("", "shadow"):
            with self.subTest(mode=mode):
                self.assertEqual(self.judge(mode=mode)[0]["verdict"], "carry")

    def test_another_value_is_judged_in_shadow(self):
        report, log = self.judge(mode="on")
        self.assertEqual(report["verdict"], "carry")
        self.assertIn("::warning::carried verdict: CI_CARRY_VERDICT 'on' is neither shadow nor off: judged in shadow",
                      log)

    def test_another_event_is_not_applicable(self):
        for event in ("push", "merge_group", "schedule", "workflow_dispatch", ""):
            with self.subTest(event=event):
                report, log = self.judge(event=event)
                self.assertEqual(report, {"anchor": None, "delta": {}, "delta_files": 0, "main_files": 0,
                                          "reasons": [report["reasons"][0]], "verdict": "n/a"})
                self.assertIn("only a pull request's run can carry a verdict", log)
        self.assertEqual(self.api.calls, [])

    def test_outputs_and_the_step_summary(self):
        out, summary = self.tmp / "out.txt", self.tmp / "summary.md"
        self.commit({"docs/notes.md": b"x\n"}, "docs")
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
            report, _ = self.judge("--github-output", "--summary", str(summary))
        values = dict(l.split("=", 1) for l in out.read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(values), {"verdict", "run", "head", "report"})
        self.assertEqual((values["verdict"], values["run"], values["head"]), ("carry", "100", report["anchor"]["head"]))
        self.assertEqual(json.loads(values["report"]), report)
        text = summary.read_text(encoding="utf-8")
        self.assertIn("### Carried verdict (shadow): would carry", text)
        self.assertIn("[run 100](https://github.com/o/r/actions/runs/100)", text)
        self.assertIn("- `docs/notes.md`: changed since; documentation", text)
        self.assertIn("In shadow (CI_CARRY_VERDICT): this run builds and tests what it would anyway.", text)
        # Not carried, and n/a.
        out.unlink()
        self.commit({PRODUCT: b"x\n"}, "fix")
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
            self.judge("--github-output", "--summary", str(summary))
            self.judge("--github-output", "--summary", str(summary), event="push")
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual([l for l in lines if l.startswith(("verdict=", "run="))],
                         ["verdict=no-carry", "run=100", "verdict=n/a", "run="])
        self.assertEqual(summary.read_text(encoding="utf-8").count("### Carried verdict (shadow)"), 2)

    def test_never_fails(self):
        class Broken(FakeApi):
            def pr_runs(self, branch, since):
                raise ds.SwapError("GitHub API actions/workflows/build-and-test.yml/runs: HTTP 502")
        self.api = Broken()
        report, log = self.judge()
        self.assertEqual(report["verdict"], "error")
        self.assertIn("carried verdict (shadow): could not judge: GitHub API actions/workflows/build-and-test.yml/"
                      "runs: HTTP 502", log)
        # Read as a compiler's error line by ci_alert.py, were the job to fail.
        self.assertNotIn(": error: ", log)
        self.api = FakeApi()
        with mock.patch.object(cv, "find_anchor", side_effect=KeyError("x")):
            report, log = self.judge()
        self.assertEqual(report["verdict"], "error")
        self.assertIn("could not judge: unexpected KeyError", log)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cv.main(["--event", "pull_request", "--repository", REPO, "--head-repo", REPO,
                                      "--head", "xyz"], api=self.api, now=NOW), 0)
        self.assertIn("could not judge: --head 'xyz' is no commit id", out.getvalue())

    def test_mains_copy_runs_on_its_own(self):
        # As the carry-verdict job runs it: a copy of .github/script/ci (git
        # archive of main's), with python3 -I (no current directory or
        # environment on sys.path).
        judge = self.tmp / "judge" / ".github" / "script" / "ci"
        shutil.copytree(HERE, judge, ignore=shutil.ignore_patterns("test_*", "fixtures", "__pycache__"))
        res = subprocess.run([sys.executable, "-I", str(judge / "carry_verdict.py"), "--event", "push", "--mode", "",
                              "--repo-root", str(self.path), "--repository", REPO],
                             cwd=self.tmp, capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("carried verdict: not applicable: a push run", res.stdout)


def names(template: str) -> list:
    """The display names a job's name: template gives (the test jobs'
    matrix parts and HIPEP's machine kinds)."""
    if "matrix.part" in template:
        base = template.split("${{", 1)[0]
        return [base, base + " (chat)"]
    return [template.replace("${{ matrix.id }}", "npu-runners")]


def git_in(cwd: Path, hooks: Path):
    """git in cwd, as a function: no hook, signing or line-ending
    conversion of the user's."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c",
                               "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c",
                               f"core.hooksPath={hooks}", *args], cwd=cwd, capture_output=True,
                              text=True, check=True).stdout.strip()
    return git


class Workflow(unittest.TestCase):
    """Build and Test's carry-verdict job: main's copy, behind
    CI_CARRY_VERDICT, beside the other jobs and read by none."""

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)
        cls.job = job(cls.wf, "carry-verdict")
        cls.step = step(cls.job, "Carried verdict (shadow)")

    def run_step(self, work: Path, runner: Path) -> subprocess.CompletedProcess:
        """The step's script, run as the runner runs it in work, on a push
        (not applicable: main's copy reports at once)."""
        script = "\n".join(l[10:] for l in self.step.split("        run: |\n", 1)[1].splitlines())
        runner.mkdir()
        (runner / "output").write_text("")
        env = {"PATH": os.environ["PATH"], "HOME": str(runner), "RUNNER_TEMP": str(runner),
               "GITHUB_WORKSPACE": str(work), "GITHUB_REPOSITORY": REPO, "GITHUB_SHA": "d" * 40,
               "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": str(runner / "output"),
               "GITHUB_STEP_SUMMARY": str(runner / "summary"), "EVENT": "push", "MODE": "",
               "PR_NUMBER": "", "HEAD_SHA": "", "HEAD_REF": "", "HEAD_REPO": "", "GH_TOKEN": "token"}
        res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script], cwd=work,
                             env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertNotIn("the checkout copy ran", res.stdout + res.stderr)
        return res

    def test_the_job(self):
        # A hosted job that reads runs, which never fails the run, and whose
        # steps never fail it: the checkout's failure skips the report.
        self.assertEqual(value(self.job, "runs-on", 4), "ubuntu-latest")
        self.assertEqual(permissions(self.job, 4), {"contents": "read", "actions": "read"})
        self.assertEqual(value(self.job, "continue-on-error", 4), "true")
        self.assertEqual(value(self.job, "timeout-minutes", 4), "10")
        checkout = step(self.job, "Checkout code")
        self.assertIn("        id: checkout\n", checkout)
        self.assertEqual(value(checkout, "continue-on-error", 8), "true")
        self.assertIn("        id: carry\n", self.step)
        self.assertEqual(value(self.step, "if", 8), "steps.checkout.outcome == 'success'")
        self.assertEqual(value(self.step, "continue-on-error", 8), "true")
        self.assertEqual(value(self.step, "timeout-minutes", 8), "5")
        # A hung step times out on its own, which its continue-on-error
        # covers, before the job's timeout would fail the job. What fails
        # the job still (Set up job, a lost runner) blocks no dev-kit swap:
        # devkit_swap.py's check_jobs passes over it (test_devkit_swap.py).
        self.assertEqual(value(checkout, "timeout-minutes", 8), "3")
        self.assertLess(sum(int(value(s, "timeout-minutes", 8)) for s in (checkout, self.step)),
                        int(value(self.job, "timeout-minutes", 4)))
        # The run's commit as changes checks it out: the whole history,
        # blob:none, no prebuilt binaries in the work tree.
        changes_checkout = step(job(self.wf, "changes"), "Checkout code")
        self.assertEqual(value(checkout, "uses", 8), value(changes_checkout, "uses", 8))
        self.assertEqual(checkout.split("        with:\n", 1)[1].strip(),
                         changes_checkout.split("        with:\n", 1)[1].strip())

    def test_the_switch(self):
        # A pull request's run only (another event is not applicable),
        # unless CI_CARRY_VERDICT is off.
        cond = value(self.job, "if", 4)
        for event in EVENTS:
            for mode in (None, "", "shadow", "on", "off"):
                with self.subTest(event=event, mode=mode):
                    variables = {} if mode is None else {"CI_CARRY_VERDICT": mode}
                    self.assertEqual(truthy(evaluate(cond, context(event, variables=variables))),
                                     event == "pull_request" and mode != "off")
        self.assertIn('--mode "${MODE}"', self.step)
        self.assertIn("MODE: ${{ vars.CI_CARRY_VERDICT }}", self.step)

    def test_it_runs_mains_copy(self):
        # main's tree of the scripts, not main's commit with their path (see
        # test_it_fetches_no_prebuilt_binary).
        self.assertIn('git archive --prefix=.github/script/ci/ origin/main:.github/script/ci | tar -x -C "${judge}"',
                      self.step)
        self.assertIn('python3 -I "${judge}/.github/script/ci/carry_verdict.py"', self.step)
        self.assertNotRegex(self.wf, r"python3 (-\w+ )*\.github/script/ci/carry_verdict\.py")

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_the_script_of_the_step(self):
        # Run as the runner runs it, in a checkout whose own copy of the
        # script would fail: main's copy reports; a main without the script
        # reports nothing, and neither fails the step.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        work, hooks = tmp / "work", tmp / "hooks"
        hooks.mkdir()
        shutil.copytree(HERE, work / ".github/script/ci", ignore=shutil.ignore_patterns("test_*", "fixtures",
                                                                                        "__pycache__"))
        git = git_in(work, hooks)
        git("init", "-q", "-b", "main")
        git("add", "-A")
        git("commit", "-q", "-m", "main")
        git("update-ref", "refs/remotes/origin/main", "HEAD")
        (work / ".github/script/ci/carry_verdict.py").write_text("raise SystemExit('the checkout copy ran')\n")
        git("commit", "-q", "-am", "the pull request's copy")
        for main_has_it, want in ((True, "carried verdict: not applicable: a push run"),
                                  (False, "carried verdict: main has no .github/script/ci/carry_verdict.py")):
            with self.subTest(main_has_it=main_has_it):
                if not main_has_it:
                    git("rm", "-q", "--cached", ".github/script/ci/carry_verdict.py")
                    git("commit", "-q", "-m", "no script on main")
                    git("update-ref", "refs/remotes/origin/main", "HEAD")
                runner = tmp / f"runner-{main_has_it}"
                res = self.run_step(work, runner)
                self.assertIn(want, res.stdout)
                self.assertEqual((runner / "output").read_text().splitlines()[:1],
                                 ["verdict=n/a"] if main_has_it else [])

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_it_fetches_no_prebuilt_binary(self):
        # In the job's clone (blob:none, a sparse checkout without src/lib
        # and src/xclbins, as actions/checkout makes it) the step fetches
        # main's copy of the scripts the pull request changed, and none of
        # the blobs the checkout left out: git archive of main's commit
        # would fetch them all (about 1 GB in Build and Test), for the index
        # of the whole tree it reads attributes from.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        origin, clone, hooks = tmp / "origin", tmp / "clone", tmp / "hooks"
        hooks.mkdir()
        shutil.copytree(HERE, origin / ".github/script/ci", ignore=shutil.ignore_patterns("test_*", "fixtures",
                                                                                          "__pycache__"))
        (origin / "src/lib/xrt").mkdir(parents=True)
        (origin / "src/lib/xrt/engine_npu.dll").write_bytes(b"\0engine\n" * 4096)
        git = git_in(origin, hooks)
        git("init", "-q", "-b", "main")
        git("config", "uploadpack.allowFilter", "true")
        git("config", "uploadpack.allowAnySHA1InWant", "true")
        git("add", "-A")
        git("commit", "-q", "-m", "main")
        git("checkout", "-q", "-b", "feature")
        (origin / ".github/script/ci/carry_verdict.py").write_text("raise SystemExit('the checkout copy ran')\n")
        git("commit", "-q", "-am", "the pull request's copy")
        script = git("rev-parse", "main:.github/script/ci/carry_verdict.py")
        binary = git("rev-parse", "main:src/lib/xrt/engine_npu.dll")
        git("-c", "protocol.file.allow=always", "clone", "-q", "--filter=blob:none", "--no-checkout",
            origin.as_uri(), str(clone))
        git = git_in(clone, hooks)
        git("config", "protocol.file.allow", "always")
        git("config", "core.sparseCheckout", "true")
        (clone / ".git/info/sparse-checkout").write_text("/*\n!/src/lib/\n!/src/xclbins/\n")
        git("checkout", "-q", "--force", "-B", "feature", "refs/remotes/origin/feature")

        def missing() -> set:
            listed = git("rev-list", "--objects", "--missing=print", "origin/main").splitlines()
            return {line[1:] for line in listed if line.startswith("?")}

        self.assertEqual(missing(), {script, binary})
        self.assertIn("carried verdict: not applicable: a push run", self.run_step(clone, tmp / "runner").stdout)
        self.assertEqual(missing(), {binary})

    def test_its_arguments(self):
        # Every --flag the step passes is the script's, every variable it
        # reads is the step's env or set by the runner.
        script = self.step.split("        run: |\n", 1)[1]
        flags = re.findall(r"(--[a-z-]+)", script.split("carry_verdict.py", 1)[1])
        argv = [a for f in flags for a in ((f,) if f == "--github-output" else (f, "x"))]
        with mock.patch.object(cv, "judged", return_value=cv.Report("n/a", ["x"])), \
                contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.devnull}):
            self.assertEqual(cv.main(argv), 0)
        env = set(re.findall(r"^          ([A-Z_]+):", self.step, re.M))
        used = set(re.findall(r"\$\{([A-Z_]+)\}", script))
        self.assertEqual(sorted(used - env - {"RUNNER_TEMP", "GITHUB_WORKSPACE", "GITHUB_REPOSITORY", "GITHUB_SHA",
                                              "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_STEP_SUMMARY"}), [])
        self.assertEqual(sorted(env - used - {"GH_TOKEN"}), [])

    def test_nothing_waits_for_it_or_reads_it(self):
        # Shadow, beside the other jobs: no job needs it, and no job's
        # selection, skip or verdict (summary's) depends on it.
        self.assertEqual(self.wf.count("steps.carry."), 2)
        outputs = self.job.split("    outputs:\n", 1)[1].split("    steps:\n", 1)[0]
        self.assertIn("verdict: ${{ steps.carry.outputs.verdict }}", outputs)
        self.assertIn("run: ${{ steps.carry.outputs.run }}", outputs)
        mention = r"\bcarry-verdict\b|steps\.carry\b|carry_verdict\.py|CI_CARRY_VERDICT"
        body = self.wf.split("\njobs:\n", 1)[1]
        for name in re.findall(r"(?m)^  ([\w-]+):\n", body):
            if name != "carry-verdict":
                with self.subTest(job=name):
                    code = [l for l in job(self.wf, name).splitlines() if not l.lstrip().startswith("#")]
                    self.assertNotRegex("\n".join(code), mention)
        self.assertNotRegex(read(REPO_ROOT / ".github/actions/detect-changes/action.yml"), mention)

    def test_the_npu_test_jobs(self):
        # NPU_TEST_JOB names exactly the self-hosted jobs (npu-gate holds
        # them for a draft); a job that calls a workflow has jobs of its own.
        body = self.wf.split("\njobs:\n", 1)[1]
        for name in re.findall(r"(?m)^  ([\w-]+):\n", body):
            block = job(self.wf, name)
            runs_on = value(block, "runs-on", 4) or ""
            self_hosted = "self-hosted" in runs_on or "matrix.runs-on" in runs_on
            for shown in names(value(block, "name", 4) or name):
                with self.subTest(job=name, name=shown):
                    self.assertEqual(bool(cv.NPU_TEST_JOB.match(shown)), self_hosted)
        self.assertTrue(cv.NPU_TEST_JOB.match("Test Windows HIPEP (stx-halo)"))
        self.assertFalse(cv.NPU_TEST_JOB.match("MSI smoke test (hosted)"))
        self.assertFalse(cv.NPU_TEST_JOB.match("Windows XRT MSI / msi"))

    def test_the_switch_is_registered(self):
        data = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST).data
        s = data["switches"]["CI_CARRY_VERDICT"]
        self.assertEqual((s["values"], s["default"], s["legacy"]), (["off", "shadow"], "shadow", "off"))
        self.assertEqual(cv.MODES, ("shadow", "off"))

    def test_the_script_tests_nothing_of_its_own(self):
        # main's copy runs, never the pull request's: a change to it runs
        # the CI unit tests alone, in changes.py and the manifest.
        path = ".github/script/ci/carry_verdict.py"
        self.assertTrue(changes.OUTSIDE_BUILD_AND_TEST.match(path))
        out = changes.decide([path], None, None, None, frozenset(), REPO_ROOT).outputs()
        self.assertEqual((out["run_tests"], out["devkit"], out["suites"]), ("false", "false", "none"))
        manifest = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST)
        self.assertEqual(manifest.rule_for(path).impact, "ci-unit")

    def test_the_inputs_it_reads_are_outside(self):
        # Each verdict input is a file changes.py tests nothing for, which is
        # why it never counts as harmless here.
        for path in cv.VERDICT_INPUTS:
            with self.subTest(path=path):
                self.assertTrue((REPO_ROOT / path).is_file())
                self.assertTrue(changes.OUTSIDE_BUILD_AND_TEST.match(path))


if __name__ == "__main__":
    unittest.main()
