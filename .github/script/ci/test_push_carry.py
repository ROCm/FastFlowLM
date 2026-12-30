# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for push_carry.py, the carried push and the nightly net:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci

The GitHub API is FakeApi: test_devkit_swap.py's (pull requests, runs and
their jobs and artifacts by id, artifact downloads) with the calls
push_carry.py adds (a commit's pull requests, a branch's pull request runs,
Build and Test's runs). RealApi checks what push_carry.Api asks of GitHub.
git is real, on throwaway repositories with a bare "origin": a pull request
whose run 100 staged dev-kit files and passed but for the pending swap, its
swap commit (run 101 verified it and ran no NPU test), the merge commit
GitHub tested (refs/pull/7/merge) and the squash merge pushed to main. The
nightly and notice tests read results.json files as the npu_test harness
writes them (Context.write_report). The workflow tests read
build-and-test.yml, its conditions evaluated with test_merge_queue.py's
evaluator, and run its steps' scripts."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carry_verdict as cv  # noqa: E402
import changes  # noqa: E402
import ci_alert  # noqa: E402
import ci_select  # noqa: E402
import devkit_swap as ds  # noqa: E402
import push_carry as pc  # noqa: E402
import test_devkit_swap as tds  # noqa: E402
import test_merge_queue as tmq  # noqa: E402
from test_carry_verdict import git_in  # noqa: E402

REPO_ROOT = HERE.parents[2]
WORKFLOW = REPO_ROOT / ".github/workflows/build-and-test.yml"
REPO = tds.REPO
PR = tds.PR
NOW = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
PRODUCT = "src/server/x.cpp"
LINES = b"".join(b"line %d\n" % i for i in range(1, 9))
KNOWN = cv.KNOWN_FAILURES
SOURCE_FILE = "flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp"
# Test Windows HIPEP's matrix as "Pick HIPEP machines" writes it.
NPU_RUNNERS = '[{"id":"npu-runners","runs-on":["self-hosted","windows"],"minutes":120}]'
BOTH_KINDS = '[{"id":"npu-runners","minutes":120},{"id":"stx-halo","minutes":120}]'


def stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


@contextlib.contextmanager
def in_temp_dir():
    """A fresh working directory, for a run whose dummy arguments name files
    (--report x, --summary x): they land there, not in the checkout."""
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            yield Path(tmp)
        finally:
            os.chdir(old)


def known(expires: str) -> bytes:
    return json.dumps([{"suite": "api", "case": "test_x.*", "models": ["m:1"], "labels": ["*"], "owner": "o",
                        "issue": "https://github.com/o/r/issues/1", "expires": expires, "why": "w"}]).encode()


def test_job(name: str, ran: bool = True, conclusion: str = "success") -> dict:
    """A test job as the jobs API lists it: its Test step ran, or was
    skipped (a part with nothing to run)."""
    return {"name": name, "conclusion": conclusion, "runner_name": "runner",
            "steps": [{"name": "Set up job", "conclusion": "success"},
                      {"name": pc.TEST_STEP, "conclusion": conclusion if ran else "skipped"}]}


WINDOWS_SKIPPED = {"xrt": "Test Windows XRT${{ (((matrix.part == 'chat') && ' (chat)') || '') }}",
                   "hrx": "Test Windows HRX${{ (((matrix.part == 'chat') && ' (chat)') || '') }}",
                   "hipep": "Test Windows HIPEP (${{ matrix.id }})",
                   "source": "Test Windows models-from-source"}


def anchor_jobs(windows: tuple = ("xrt", "hrx"), pending: bool = True, staged: bool = True) -> list:
    """The jobs of a pull request's run that ran its NPU tests: the Linux
    and the given Windows jobs passed (HIPEP on npu-runners), every other
    Windows job skipped, summary passed or failed at PENDING_STEP alone."""
    jobs = [{"name": "changes", "conclusion": "success"}, {"name": "npu-gate", "conclusion": "success"},
            {"name": "npu-approve", "conclusion": "skipped"},
            {"name": ds.STAGE_JOB, "conclusion": "success" if staged else "skipped"},
            {"name": "Windows XRT / build (XRT)", "conclusion": "success"},
            tds.summary_job(pending)]
    for name in ("Test Linux XRT portable", "Test Linux HRX portable"):
        jobs += [test_job(name), test_job(f"{name} (chat)")]
    for key in ("xrt", "hrx", "hipep", "source"):
        if key not in windows:
            jobs.append({"name": WINDOWS_SKIPPED[key], "conclusion": "skipped"})
        elif key == "hipep":
            jobs.append(test_job("Test Windows HIPEP (npu-runners)"))
        else:
            jobs += [test_job(n) for n in pc.WINDOWS_JOBS[key][1]]
    return jobs


def untested_jobs() -> list:
    """The jobs of a run that ran no NPU test (a verified swap commit's)."""
    return [{"name": "changes", "conclusion": "success"}, {"name": "ci-checks", "conclusion": "success"},
            tds.summary_job(False)] + [{"name": n, "conclusion": "skipped"} for n in WINDOWS_SKIPPED.values()]


class FakeApi(tds.FakeApi):
    """test_devkit_swap's FakeApi with the calls push_carry.py adds: a
    commit's pull requests (commits), a branch's pull request runs and
    Build and Test's runs (both from runs, filtered as GitHub would). Each
    call is recorded in calls; raises: method -> the exception it raises."""

    def __init__(self):
        super().__init__()
        self.commits: dict = {}
        self.calls: list = []
        self.raises: dict = {}
        # (run id, attempt) -> that attempt's jobs (an earlier one's).
        self.attempts: dict = {}

    def _call(self, name: str, *args) -> None:
        self.calls.append((name, *args))
        if name in self.raises:
            raise self.raises[name]

    def commit_pulls(self, sha):
        self._call("commit_pulls", sha)
        return list(self.commits.get(sha, []))

    def pull(self, number):
        self._call("pull", number)
        return super().pull(number)

    def run(self, run_id):
        self._call("run", str(run_id))
        return super().run(run_id)

    def jobs(self, run_id):
        self._call("jobs", str(run_id))
        return super().jobs(run_id)

    def artifacts(self, run_id):
        self._call("artifacts", str(run_id))
        return super().artifacts(run_id)

    def attempt_jobs(self, run_id, attempt):
        self._call("attempt_jobs", str(run_id), attempt)
        return list(self.attempts.get((str(run_id), attempt), []))

    def pr_runs(self, branch, since):
        self._call("pr_runs", branch)
        return sorted((r for r in self.runs.values() if r["event"] == "pull_request" and r["head_branch"] == branch
                       and cv.parse_time(r["created_at"]).date() >= since.date()), key=lambda r: -r["id"])

    def workflow_runs(self, params, limit):
        self._call("workflow_runs", params.get("event"))
        # created: ">=<time>" or "<time>..<time>" (both ends included).
        created = params.get("created", "")
        since, until = created.split("..") if ".." in created else (created[2:], "")
        since, until = cv.parse_time(since), cv.parse_time(until)
        return sorted((r for r in self.runs.values() if r["event"] == params.get("event")
                       and ("branch" not in params or r.get("head_branch") == params["branch"])
                       and ("head_sha" not in params or r.get("head_sha") == params["head_sha"])
                       and (since is None or cv.parse_time(r["created_at"]) >= since)
                       and (until is None or cv.parse_time(r["created_at"]) <= until)),
                      key=lambda r: -r["id"])[:limit]


class PushCase(unittest.TestCase):
    """A pull request (#7, branch feature) that changed product code and
    dev-kit source; its Build and Test run 100 (head G) staged the Linux and
    Windows XRT builds' files (test_devkit_swap's NEW), passed every job
    and failed summary at PENDING_STEP alone; its swap commit S (run 101
    verified it, so ran no NPU test); and its squash merge pushed to main,
    sha on before."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(tds.rmtree, self.tmp)
        self.repo = tds.Repo(self.tmp)
        self.base = self.repo.commit({**tds.DEVKIT_DATA, **tds.OLD, PRODUCT: LINES, KNOWN: b"[]\n",
                                      "docs/guide.md": b"# guide\n"}, "base")
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "-b", "feature")
        self.head = self.repo.commit({SOURCE_FILE: b"int f();\n",
                                      PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n")}, "the change")
        self.api = FakeApi()
        self.merge = self.ran(100, anchor_jobs())
        self.swap = self.swap_commit(100)
        self.ran(101, untested_jobs(), staged=())
        self.sha, self.before = self.push()

    # -- the repository ------------------------------------------------------

    def git(self, *args: str) -> str:
        return self.repo.git(*args)

    def merge_ref(self) -> str:
        """GitHub's refs/pull/7/merge now: the head merged into main's tip,
        never fast-forwarded, pushed to origin (and kept under a ref of its
        own, as GitHub keeps the object)."""
        self.git("checkout", "-q", "--detach", "main")
        self.git("merge", "-q", "--no-ff", "--no-edit", "feature")
        sha = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.git("push", "-q", "-f", "origin", f"{sha}:refs/pull/{PR}/merge", f"{sha}:refs/kept/{sha}")
        return sha

    def swap_commit(self, run_id: int, files: dict | None = None) -> str:
        """devkit_swap.py fetch's commit on the feature branch: the files and
        the trailers naming the run and its head."""
        tested = self.git("rev-parse", "feature")
        self.repo.write(tds.NEW if files is None else files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", f"devkit: swap in the binaries run {run_id} tested\n\n"
                 f"{ds.TRAILER_RUN}: {run_id}\n{ds.TRAILER_TESTED}: {tested}")
        return self.git("rev-parse", "HEAD")

    def on_main(self, files: dict, message: str = "main moves on") -> str:
        self.git("checkout", "-q", "main")
        sha = self.repo.commit(files, message)
        self.git("push", "-q", "origin", "main")
        self.git("checkout", "-q", "feature")
        return sha

    def push(self, subject: str = f"perf: the change (#{PR})", merged: bool = True) -> tuple[str, str]:
        """The pull request's squash merge onto main's tip, pushed: (sha,
        before). merged: GitHub lists it as the pull request's merge."""
        self.git("checkout", "-q", "main")
        before = self.git("rev-parse", "HEAD")
        self.git("merge", "-q", "--squash", "feature")
        self.git("commit", "-q", "-m", subject)
        sha = self.git("rev-parse", "HEAD")
        self.git("push", "-q", "origin", "main")
        self.git("checkout", "-q", "feature")
        pull = self.pull(sha)
        self.api.pulls[PR] = pull
        self.api.commits[sha] = [pull] if merged else []
        return sha, before

    def pull(self, sha: str, **fields) -> dict:
        p = {"number": PR, "state": "closed", "merged_at": stamp(NOW - timedelta(hours=1)), "merge_commit_sha": sha,
             "base": {"ref": "main", "repo": {"full_name": REPO}},
             "head": {"ref": "feature", "sha": self.git("rev-parse", "feature"), "repo": {"full_name": REPO}}}
        p.update(fields)
        return p

    # -- the runs ------------------------------------------------------------

    def ran(self, run_id: int, jobs: list, *, staged: tuple = (("linux", "xrt"), ("windows", "xrt")),
            age: timedelta | None = None, new: dict | None = None, **fields) -> str:
        """A pull_request run of the feature branch as it is now, of a merge
        commit made now (returned), with these jobs and, when staged names
        systems, the staging manifests of new (test_devkit_swap's NEW)."""
        merge = self.merge_ref()
        head = self.git("rev-parse", "feature")
        run = {"id": run_id, "path": ds.WORKFLOW_PATH, "event": "pull_request", "head_sha": head,
               "head_branch": "feature", "status": "completed", "conclusion": "failure",
               "created_at": stamp(NOW - (age or timedelta(hours=30 - run_id % 100))),
               "repository": {"full_name": REPO}, "head_repository": {"full_name": REPO}, "pull_requests": [],
               "run_attempt": 1,
               "referenced_workflows": [{"path": f"{REPO}/.github/workflows/{w}@{merge}",
                                         "ref": f"refs/pull/{PR}/merge", "sha": merge}
                                        for w in ("lin-build.yml", "win-build.yml")]}
        run.update(fields)
        self.api.runs[str(run_id)] = run
        self.api.jobs_by_run[str(run_id)] = jobs
        if staged:
            new = tds.NEW if new is None else new
            for os_name, runtime in ds.TEST_JOBS:
                mine = {p: d for p, d in new.items() if (os_name, runtime) in staged and (
                    p.startswith("src/xclbins/")
                    or (p.startswith(f"src/lib/{runtime}/") and (p.endswith(".so") == (os_name == "linux"))))}
                m = tds.manifest(os_name, runtime, mine, head=head, base=self.base, run_id=str(run_id))
                self.api.add_artifact(str(run_id), ds.manifest_artifact(os_name, runtime),
                                      tds.zip_of({ds.MANIFEST_FILE: json.dumps(m).encode()}))
        return merge

    def reported(self, run_id: int, label: str, results: list) -> None:
        """A run's npu-test-<label> report, as the npu-test action uploads it."""
        self.api.add_artifact(str(run_id), f"npu-test-{label}", report_zip(label, results))

    def queued(self, run_id: int, jobs: list, pr: int = PR, **fields) -> None:
        """A merge_group run of Build and Test for pull request pr's queue
        entry, created 3 hours ago (after run 100), with these jobs."""
        run = {"id": run_id, "path": ds.WORKFLOW_PATH, "event": "merge_group", "head_sha": "e" * 40,
               "head_branch": f"gh-readonly-queue/main/pr-{pr}-{'f' * 40}", "status": "completed",
               "conclusion": "failure", "created_at": stamp(NOW - timedelta(hours=3)), "run_attempt": 1,
               "repository": {"full_name": REPO}, "head_repository": {"full_name": REPO}}
        run.update(fields)
        self.api.runs[str(run_id)] = run
        self.api.jobs_by_run[str(run_id)] = jobs

    # -- judging -------------------------------------------------------------

    def judge(self, *extra: str, sha: str | None = None, before: str | None = None, attempt: str = "1",
              suites: str = "all", hrx: str = "chat", source: str = "false", hipep: str = "false",
              machines: str = NPU_RUNNERS, new: str = "") -> tuple[dict, dict, str]:
        """(the report, the outputs, the log) of the push's changes job."""
        out = self.tmp / "github_output"
        out.write_text("", encoding="utf-8")
        report = self.tmp / "report" / "report.json"
        log = io.StringIO()
        with contextlib.redirect_stdout(log), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
            code = pc.main(["judge", "--repository", REPO, "--sha", sha or self.sha, "--before", before or self.before,
                            "--run-attempt", attempt, "--repo-root", str(self.repo.path), "--suites", suites,
                            "--hrx-suites", hrx, "--source", source, "--hipep", hipep, "--hipep-machines", machines,
                            "--new-models", new, "--report", str(report), "--github-output", *extra],
                           api=self.api, now=NOW)
        self.assertEqual(code, 0)
        outputs = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(outputs), {"xrt", "hrx", "hipep", "source", "anchor", "pr"})
        data = json.loads(report.read_text(encoding="utf-8"))
        lines = [l for l in log.getvalue().splitlines() if l.startswith("push_carry: ")]
        self.assertEqual([json.loads(lines[0][len("push_carry: "):])], [data])
        return data, outputs, log.getvalue()

    def assert_carries(self, keys: tuple = ("xrt", "hrx"), **kw) -> dict:
        data, outputs, log = self.judge(**kw)
        self.assertEqual(data["verdict"], "carry", log)
        self.assertEqual({k: v for k, v in outputs.items() if k in pc.WINDOWS_JOBS},
                         {k: "true" if k in keys else "" for k in pc.WINDOWS_JOBS}, log)
        self.assertEqual((outputs["anchor"], outputs["pr"]), ("100", str(PR)))
        self.assertEqual(data["anchor"]["run"], 100)
        return data

    def assert_no_carry(self, *needles: str, **kw) -> dict:
        data, outputs, log = self.judge(**kw)
        self.assertNotEqual(data["verdict"], "carry", log)
        self.assertEqual(set(outputs.values()), {""}, log)
        for needle in needles:
            self.assertIn(needle, log)
        return data


class Carry(PushCase):
    """What a push may carry."""

    def test_the_tree_its_run_tested_and_the_swap(self):
        data = self.assert_carries()
        self.assertEqual((data["pr"], data["swap"], data["staged"], data["delta_swapped"], data["delta_docs"]),
                         (PR, self.swap, 4, 4, 0))
        self.assertEqual(sorted(data["delta"]), sorted(tds.NEW))
        self.assertEqual(data["anchor"]["merge"], self.merge)
        self.assertEqual(data["jobs"]["xrt"], {"carried": True,
                                               "why": "run 100 passed Test Windows XRT and Test Windows XRT (chat)"})
        self.assertEqual(data["jobs"]["source"], {"carried": False, "why": "this push does not run it"})

    def test_a_documentation_commit_on_main_since(self):
        # The four bypass pushes 12-21..12-28 whose main moved by .md files only.
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.on_main({"docs/other.md": b"# other\n", "src/notes.md": b"notes\n"}, "docs")
        self.sha, self.before = self.push()
        data = self.assert_carries()
        self.assertEqual((data["delta_files"], data["delta_docs"], data["delta_swapped"]), (6, 2, 4))

    def test_main_moved_with_code_since(self):
        # #1725's push: main gained #1728 and #1727 since its run.
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.on_main({"src/other.cpp": b"int g();\n"})
        self.sha, self.before = self.push()
        self.assert_no_carry("are neither documentation nor a file it staged: src/other.cpp")

    def test_a_product_change_that_staged_nothing(self):
        # No dev-kit source: the run staged nothing, and no swap is needed.
        self.setUpProduct()
        data = self.assert_carries()
        self.assertEqual((data["swap"], data["staged"], data["delta_files"]), ("", 0, 0))

    def setUpProduct(self):
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.base)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("branch", "-q", "-D", "feature")
        self.git("checkout", "-q", "-b", "feature")
        self.repo.commit({PRODUCT: LINES.replace(b"line 2\n", b"line 2 (pr)\n")}, "product")
        self.api = FakeApi()
        self.ran(100, anchor_jobs(staged=False, pending=False), staged=())
        self.sha, self.before = self.push()

    def test_each_job_on_its_own(self):
        # The anchor ran XRT alone: HRX still runs.
        self.api.jobs_by_run["100"] = anchor_jobs(windows=("xrt",))
        data = self.assert_carries(keys=("xrt",))
        self.assertEqual(data["jobs"]["hrx"], {"carried": False,
                                               "why": "run 100 did not run Test Windows HRX (chat)"})
        # Test Windows HIPEP and models-from-source, on the kinds of machine the push runs.
        self.api.jobs_by_run["100"] = anchor_jobs(windows=("xrt", "hrx", "hipep", "source"))
        self.assert_carries(keys=("xrt", "hrx", "hipep", "source"), hipep="true", source="true")
        data = self.assert_carries(keys=("xrt", "hrx", "source"), hipep="true", source="true", machines=BOTH_KINDS)
        self.assertEqual(data["jobs"]["hipep"]["why"], "run 100 did not run Test Windows HIPEP (stx-halo)")
        data = self.assert_carries(hipep="false", machines=NPU_RUNNERS)
        self.assertEqual(data["jobs"]["hipep"]["why"], "this push does not run it")
        data = self.assert_carries(hipep="true", machines="[]")
        self.assertEqual(data["jobs"]["hipep"]["why"], "this push does not run it")
        # A push that runs no HRX job: nothing to carry there.
        data = self.assert_carries(keys=("xrt",), hrx="")
        self.assertEqual(data["jobs"]["hrx"]["why"], "this push does not run it")

    def test_a_part_that_tested_nothing(self):
        # A Test models line naming no model the job runs: its parts passed
        # with their Test steps skipped, and vouch for none of the push's.
        jobs = [j for j in anchor_jobs() if not j["name"].startswith("Test Windows HRX")]
        jobs += [test_job("Test Windows HRX", ran=False), test_job("Test Windows HRX (chat)", ran=False)]
        self.api.jobs_by_run["100"] = jobs
        data = self.assert_carries(keys=("xrt",))
        self.assertEqual(data["jobs"]["hrx"]["why"], "run 100's Test Windows HRX (chat) had nothing to test (no Test "
                                                     "step passed), and this push's has")
        # The chat part tested and the rest did not: a push that runs the
        # chat part alone carries the job, one that runs both does not.
        jobs[-1] = test_job("Test Windows HRX (chat)")
        self.assert_carries()
        data = self.assert_carries(keys=("xrt",), hrx="all")
        self.assertEqual(data["jobs"]["hrx"]["why"], "run 100's Test Windows HRX had nothing to test (no Test step "
                                                     "passed), and this push's has")
        # The other way round (#1641's anchor 51141211564: its XRT and HRX
        # chat parts tested nothing): the push's chat part is not carried
        # on its rest part's word, whatever the push runs beside it.
        self.api.jobs_by_run["100"] = [j for j in anchor_jobs() if j["name"] != "Test Windows XRT (chat)"] + [
            test_job("Test Windows XRT (chat)", ran=False)]
        for suites in ("all", "chat", "chat,api"):
            with self.subTest(suites=suites):
                data = self.assert_carries(keys=("hrx",), suites=suites)
                self.assertIn("run 100's Test Windows XRT (chat) had nothing to test", data["jobs"]["xrt"]["why"])
        # A push whose suites select no chat runs the rest part alone.
        data = self.assert_carries(suites="api,prefix_cache")
        self.assertEqual(data["jobs"]["xrt"]["why"], "run 100 passed Test Windows XRT")

    def test_which_parts_the_push_runs(self):
        def args(**kw):
            return mock.Mock(**{**dict(suites="all", hrx_suites="all", source="true", hipep="true"), **kw})
        xrt, xrt_chat = pc.WINDOWS_JOBS["xrt"][1]
        hrx, hrx_chat = pc.WINDOWS_JOBS["hrx"][1]
        self.assertEqual(pc.push_parts(args(), ["npu-runners"]), {
            "xrt": [xrt, xrt_chat], "hrx": [hrx, hrx_chat], "hipep": ["Test Windows HIPEP (npu-runners)"],
            "source": ["Test Windows models-from-source"]})
        for suites, want in (("chat", [xrt_chat]), ("chat,api", [xrt, xrt_chat]), ("api", [xrt]), ("none", []),
                             ("", []), (None, [xrt, xrt_chat])):
            with self.subTest(suites=suites):
                self.assertEqual(pc.push_parts(args(suites=suites), [])["xrt"], want)
        self.assertEqual(pc.push_parts(args(hrx_suites=""), [])["hrx"], [])
        self.assertEqual(pc.push_parts(args(source="false", hipep="false"), ["npu-runners"]),
                         {"xrt": [xrt, xrt_chat], "hrx": [hrx, hrx_chat], "hipep": [], "source": []})

    def test_a_new_models_windows_hammer(self):
        # #1728's push added exaone3.5-q80:2.4b (changes new-models). The
        # pr tier's Windows pressure rule skips the hammer on a pull
        # request's Windows HRX chat part and leaves a new model's to the
        # push: HRX runs there, and XRT, whose chat part hammered it, is
        # carried.
        skip = pc.WINDOWS_HAMMER_SKIP + ": on a pull request and a push to main Linux hammers the chat models"
        self.reported(100, "windows-xrt-chat", hammers("n:1", "o:1"))
        self.reported(100, "windows-xrt", apis("o:1", "p:1"))
        self.reported(100, "windows-hrx-chat", hammers("n:1", "o:1", status="skip", detail=skip))
        data = self.assert_carries(keys=("xrt",), new="n:1,bad name")
        self.assertEqual(data["jobs"]["hrx"]["why"], "run 100's Test Windows HRX (chat) skipped the pressure hammer "
                                                     "of n:1 (the Windows pressure rule), which this push adds or "
                                                     "republishes and hammers there: their Windows load test is the "
                                                     "push's")
        self.assertEqual(data["new_models"], ["n:1"])
        # What the anchor tested on Windows, for the nightly net.
        self.assertEqual(data["anchor_windows"], {"hammered": ["n:1", "o:1"], "api": ["o:1", "p:1"]})
        # No new model, or one whose hammer no Windows rule skipped (not a
        # chat model, so hammered nowhere): both carried.
        for new in ("", "q:1"):
            with self.subTest(new=new):
                self.assert_carries(new=new)
        # A push whose HRX job runs no chat part hammers nothing there.
        data = self.assert_carries(new="n:1", hrx="prefix_cache")
        self.assertEqual(data["jobs"]["hrx"]["why"], "run 100 passed Test Windows HRX")
        # The report cannot be read: a doubt, with new models alone.
        self.api.artifacts_by_run["100"] = [a for a in self.api.artifacts_by_run["100"]
                                            if a["name"] != "npu-test-windows-hrx-chat"]
        data = self.assert_carries(keys=("xrt",), new="n:1")
        self.assertEqual(data["jobs"]["hrx"]["why"], "run 100's report of Test Windows HRX (chat) "
                                                     "(npu-test-windows-hrx-chat) cannot be read to tell whether it "
                                                     "hammered n:1, which this push adds or republishes and hammers "
                                                     "there")
        data = self.assert_carries()
        self.assertEqual(data["anchor_windows"], {"hammered": ["n:1", "o:1"], "api": ["o:1", "p:1"]})
        # A push that runs Windows HRX alone: the verdict says why none is carried.
        data = self.assert_no_carry("no Windows job this push runs is carried (Test Windows HRX: run 100's report of "
                                    "Test Windows HRX (chat)", new="n:1", suites="none")
        self.assertEqual(data["verdict"], "no-carry")

    def test_what_it_asks_github(self):
        self.assert_carries()
        calls = [c[0] for c in self.api.calls]
        self.assertEqual(calls[:6], ["commit_pulls", "pr_runs", "jobs", "jobs", "workflow_runs", "artifacts"])
        self.assertEqual(self.api.calls[2:5], [("jobs", "101"), ("jobs", "100"), ("workflow_runs", "merge_group")])
        # verify_swap's own reads of run 100 (its run, jobs, artifacts).
        self.assertIn(("run", "100"), self.api.calls)


class NoCarry(PushCase):
    """What carries nothing, and why."""

    def test_the_switch_is_the_workflows(self):
        # judge has no off mode: the step does not run while the switch is off.
        self.assertNotIn("--mode", pc.__doc__)

    def test_a_merge_without_its_swap(self):
        # The vacuous rule: what the run staged is in neither tree.
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.sha, self.before = self.push()
        data = self.assert_no_carry("staged 4 dev-kit file(s) its head lacked (e.g. ", "has no swap commit")
        self.assertEqual(data["delta_files"], 0)

    def test_a_push_without_every_staged_file(self):
        # Part of the swap lost on the way (a merge that took main's bytes).
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.repo.commit({tds.KERNEL: tds.OLD[tds.KERNEL]}, "back to main's kernel")
        self.sha, self.before = self.push()
        # The newest swap commit still verifies; the push lacks a staged file.
        self.assert_no_carry("the push does not hold 1 of the 4 file(s) run 100 staged byte for byte (e.g. "
                             f"{tds.KERNEL})")

    def test_a_partial_swap(self):
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.swap = self.swap_commit(100, {tds.XRT_LIN: tds.NEW[tds.XRT_LIN]})
        self.sha, self.before = self.push()
        self.assert_no_carry("does not verify: run 100 tested 3 file(s)")

    def test_a_swap_of_another_run(self):
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.swap = self.swap_commit(99)
        self.sha, self.before = self.push()
        self.assert_no_carry("names run 99, not run 100")

    def test_a_swap_with_the_ci_that_checks_it(self):
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.git("reset", "-q", "--hard", "HEAD~2")
        self.repo.commit({SOURCE_FILE: b"int f();\n", ".github/script/npu_test/x.py": b"x = 1\n"}, "with CI")
        self.api = FakeApi()
        self.merge = self.ran(100, anchor_jobs())
        self.swap = self.swap_commit(100)
        self.sha, self.before = self.push()
        self.assert_no_carry("changes the CI that checks a swap (.github/script/npu_test/x.py)")

    def test_not_one_commit_on_main(self):
        # event.before is not its parent: more than one commit was pushed.
        self.assert_no_carry(f"the push is not one commit on {self.head[:10]}", before=self.head)
        # A merge commit (two parents) is not one either.
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("merge", "-q", "--no-ff", "--no-edit", "feature")
        sha = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.assert_no_carry("is not one commit", sha=sha, before=self.before)

    def test_the_pull_request_by_its_subject(self):
        # GitHub lists none: the subject's last (#N) must be the merged one.
        self.api.commits[self.sha] = []
        self.git("checkout", "-q", "main")
        self.git("commit", "-q", "--amend", "-m", f"fix: the thing (#5) (#{PR})")
        sha = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.api.pulls[PR] = self.pull(sha)
        self.api.commits[sha] = []
        self.assert_carries(sha=sha)
        self.assertIn(("pull", PR), self.api.calls)
        # The first (#N) is another pull request's (or an issue's).
        self.git("checkout", "-q", "main")
        self.git("commit", "-q", "--amend", "-m", f"fix: the thing (#{PR}) (#5)")
        other = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.api.pulls[5] = self.pull(sha, number=5)
        self.assert_no_carry("pull request #5, the last its subject names, is not one of o/r merged into main as",
                             sha=other)
        # No number at all.
        self.git("checkout", "-q", "main")
        self.git("commit", "-q", "--amend", "-m", "fix: the thing")
        bare = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.assert_no_carry("GitHub associates no merged pull request with", sha=bare)

    def test_two_pull_requests_or_one_of_elsewhere(self):
        self.api.commits[self.sha] = [self.pull(self.sha), self.pull(self.sha, number=8)]
        self.assert_no_carry("GitHub associates 2 merged pull requests with")
        for name, fields in (("unmerged", {"merged_at": None}), ("another commit", {"merge_commit_sha": "e" * 40}),
                             ("into another branch", {"base": {"ref": "dev", "repo": {"full_name": REPO}}}),
                             ("of another repository", {"base": {"ref": "main", "repo": {"full_name": "x/y"}}})):
            with self.subTest(name):
                self.api.commits[self.sha] = [self.pull(self.sha, **fields)]
                self.api.pulls[PR] = self.pull(self.sha, **fields)
                self.assert_no_carry("is not one of o/r merged into main as")

    def test_a_fork(self):
        for repo in ("someone/r", None):
            with self.subTest(repo=repo):
                head = {"ref": "feature", "sha": self.swap, "repo": {"full_name": repo} if repo else None}
                self.api.commits[self.sha] = [self.pull(self.sha, head=head)]
                self.assert_no_carry(f"pull request #{PR} is from a fork ({repo or 'deleted'})")

    def test_a_re_run(self):
        self.assert_no_carry("this is attempt 2 of the run: Re-run all jobs asks for every test again", attempt="2")

    def test_a_newer_run_that_failed(self):
        # The swap's run failed beyond the pending swap: no carry past it.
        jobs = untested_jobs()
        jobs[2] = {"name": "summary", "conclusion": "failure",
                   "steps": [{"name": "CI checks", "conclusion": "failure"}]}
        self.api.jobs_by_run["101"] = jobs
        self.assert_no_carry("run 101 (head ", "ran no NPU test job and did not pass its summary job (failure)")

    def test_the_anchor_must_have_passed(self):
        for name, jobs, needle in (
                ("an NPU test job failed", [test_job("Test Windows XRT", conclusion="failure")],
                 "did not pass 1 NPU test job(s): Test Windows XRT (failure)"),
                ("an NPU test job was cancelled", [test_job("Test Windows HRX", conclusion="cancelled")],
                 "did not pass 1 NPU test job(s): Test Windows HRX (cancelled)"),
                ("summary failed beyond the swap", [{"name": "summary", "conclusion": "failure", "steps": [
                    {"name": "Dev-kit checks", "conclusion": "failure"},
                    {"name": ds.PENDING_STEP, "conclusion": "failure"}]}],
                 "did not pass its summary job (failure: Dev-kit checks"),
                ("summary cancelled", [{"name": "summary", "conclusion": "cancelled", "steps": []}],
                 "did not pass its summary job (cancelled)")):
            with self.subTest(name):
                changed = {j["name"] for j in jobs}
                self.api.jobs_by_run["100"] = [j for j in anchor_jobs() if j["name"] not in changed] + jobs
                self.assert_no_carry("run 100 (head ", needle, "no older run's verdict is carried past it")

    def test_a_run_that_has_not_completed(self):
        self.api.runs["101"]["status"] = "in_progress"
        self.assert_no_carry("run 101 (head ", "has not completed (in_progress)")

    def test_the_pull_requests_merge_queue_runs(self):
        # The queue failed it after run 100 passed, and an admin merged it
        # around the queue: no older verdict is carried past the queue's.
        name = "merge_group run 150 of pull request #7, newer than run 100,"
        xrt = [j for j in anchor_jobs(pending=False) if not j["name"].startswith("Test Windows XRT")]
        failed = xrt + [test_job("Test Windows XRT", conclusion="failure"), test_job("Test Windows XRT (chat)")]
        self.queued(150, failed)
        self.assert_no_carry(f"{name} did not pass 1 NPU test job(s): Test Windows XRT (failure): no older run's "
                             "verdict is carried past it")
        # Cancelled mid-test (its entry left the queue), or still running.
        self.queued(150, xrt + [test_job("Test Windows XRT", conclusion="cancelled"),
                                test_job("Test Windows XRT (chat)")], conclusion="cancelled")
        self.assert_no_carry(f"{name} did not pass 1 NPU test job(s): Test Windows XRT (cancelled)")
        self.queued(150, failed, status="in_progress", conclusion=None)
        self.assert_no_carry(f"{name} has not completed (in_progress): whether the queue passed it is not known")
        # One the queue passed, one cancelled before any NPU test job ran,
        # another pull request's and one older than run 100 do not count.
        self.queued(150, anchor_jobs(pending=False), conclusion="success")
        self.queued(151, [{"name": "changes", "conclusion": "success"},
                          {"name": "Test Windows XRT", "conclusion": "cancelled"},
                          {"name": "summary", "conclusion": "failure", "steps": []}], conclusion="cancelled")
        self.queued(152, failed, pr=8)
        self.queued(99, failed, created_at=stamp(NOW - timedelta(days=2)))
        self.assert_carries()
        self.assertNotIn(("jobs", "152"), self.api.calls)
        # Too many merge_group runs since run 100 to tell.
        with mock.patch.object(pc, "MAX_QUEUE_RUNS", 3):
            self.assert_no_carry("3 merge_group runs or more were created since run 100: whether the queue failed "
                                 "pull request #7 since is not known")

    def test_a_merge_commit_that_is_no_merge_of_its_head(self):
        # referenced_workflows names main's commit (one parent), or one
        # GitHub no longer has.
        for sha, needle in ((self.before, f"run 100's merge commit {self.before[:10]} is no merge of its head"),
                            ("b" * 40, "run 100's merge commit bbbbbbbbbb cannot be fetched")):
            with self.subTest(sha=sha[:10]):
                for w in self.api.runs["100"]["referenced_workflows"]:
                    w["sha"] = sha
                    w["path"] = w["path"].rsplit("@", 1)[0] + f"@{sha}"
                self.assert_no_carry(needle)

    def test_a_merge_of_another_branch(self):
        # The head merged into a commit that is not main's: what it tested
        # is no main the push came from.
        self.git("checkout", "-q", "-b", "other", self.base)
        self.repo.commit({"src/elsewhere.cpp": b"int e();\n"}, "elsewhere")
        self.git("merge", "-q", "--no-ff", "--no-edit", self.head)
        merge = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "feature")
        self.git("push", "-q", "-f", "origin", f"{merge}:refs/kept/{merge}")
        for w in self.api.runs["100"]["referenced_workflows"]:
            w["sha"] = merge
        main_then = self.git("rev-parse", f"{merge}^1")
        self.assert_no_carry(f"the main run 100 tested ({main_then[:10]}) is no commit of main before the push")

    def test_a_verdict_input_changed_on_main_since(self):
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.on_main({KNOWN: known("2027-03-01")}, "a known failure on main")
        self.sha, self.before = self.push()
        self.assert_no_carry(f"{KNOWN} changed since run 100: it changes a verdict")

    def test_runs_past_the_candidates_cap(self):
        # Eleven newer runs that tested nothing: no more than ten runs' jobs
        # are read, so run 100 is never reached.
        for run_id in range(102, 112):
            self.api.runs[str(run_id)] = dict(self.api.runs["101"], id=run_id,
                                              created_at=stamp(NOW - timedelta(hours=112 - run_id)))
            self.api.jobs_by_run[str(run_id)] = untested_jobs()
        self.assert_no_carry("run 101 (head ", f"and older: no more than {cv.MAX_CANDIDATES} runs' jobs are read")

    def test_a_pull_request_without_its_head(self):
        for head, needle in (("", f"pull request #{PR} names no head commit"),
                             ("a" * 40, f"pull request #{PR}'s head aaaaaaaaaa cannot be fetched")):
            with self.subTest(head=head[:10]):
                self.api.commits[self.sha] = [self.pull(self.sha, head={"ref": "feature", "sha": head,
                                                                        "repo": {"full_name": REPO}})]
                self.assert_no_carry(needle)

    def test_runs_that_tested_nothing_are_passed_over(self):
        # A draft's run, and one cancelled before any NPU test job ran, beside the swap's.
        self.api.runs["102"] = dict(self.api.runs["101"], id=102, created_at=stamp(NOW - timedelta(hours=2)))
        self.api.jobs_by_run["102"] = untested_jobs()
        self.api.runs["103"] = dict(self.api.runs["101"], id=103, conclusion="cancelled",
                                    created_at=stamp(NOW - timedelta(hours=1)))
        self.api.jobs_by_run["103"] = [{"name": "changes", "conclusion": "success"},
                                       {"name": "Test Windows XRT", "conclusion": "cancelled"},
                                       {"name": "summary", "conclusion": "failure", "steps": []}]
        self.assert_carries()
        # Another pull request's run on the branch, and a fork's, are not its.
        self.api.runs["104"] = dict(self.api.runs["101"], id=104, referenced_workflows=[])
        self.api.runs["105"] = dict(self.api.runs["101"], id=105, head_repository={"full_name": "someone/r"})
        for run_id in ("104", "105"):
            self.api.jobs_by_run[run_id] = anchor_jobs(windows=())
        data, _, log = self.judge()
        self.assertEqual(data["verdict"], "carry", log)
        self.assertNotIn(("jobs", "104"), self.api.calls)
        self.assertNotIn(("jobs", "105"), self.api.calls)

    def test_what_the_anchor_staged_must_be_known(self):
        for name, change, needle in (
                ("its staging failed", lambda: self.api.jobs_by_run["100"].__setitem__(
                    3, {"name": ds.STAGE_JOB, "conclusion": "failure"}), "its devkit-stage job did not pass (failure)"),
                ("its manifests expired", lambda: self.api.artifacts_by_run["100"].clear(),
                 "devkit-stage-manifest-linux-hrx is missing, expired or too large")):
            with self.subTest(name):
                self.setUp()
                change()
                self.assert_no_carry("what run 100 staged is not known: ", needle)

    def test_an_anchor_older_than_seven_days(self):
        self.api.runs["100"]["created_at"] = stamp(NOW - timedelta(days=7, hours=1))
        self.assert_no_carry("run 100 (head ", "created more than 7 days ago")

    def test_a_known_failure_that_expires(self):
        # Expiring tomorrow (the day after today counts): the anchor may have
        # passed with it, a run now may not.
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.base)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.on_main({KNOWN: known("2026-12-29")}, "a known failure")
        self.git("merge", "-q", "--no-edit", "main")
        self.api = FakeApi()
        self.merge = self.ran(100, anchor_jobs())
        self.swap = self.swap_commit(100)
        self.sha, self.before = self.push()
        self.assert_no_carry("known failure(s) of .github/script/npu_test/known_failures.json expire between run "
                             "100 and now (api test_x.* (2026-12-29))")

    def test_known_failures_that_cannot_be_read(self):
        # In the tree but not shown (a blob the blob:none clone cannot fetch):
        # a doubt, not "none expire".
        real = ds.Git.run

        def run(git, *args, **kw):
            if args[:1] == ("show",) and args[1].endswith(f":{KNOWN}"):
                return None
            return real(git, *args, **kw)

        with mock.patch.object(ds.Git, "run", run):
            self.assert_no_carry(f"{KNOWN} at {self.merge[:10]} cannot be read")

    def test_the_pull_requests_own_known_failure(self):
        self.git("checkout", "-q", "main")
        self.git("reset", "-q", "--hard", self.before)
        self.git("push", "-q", "-f", "origin", "main")
        self.git("checkout", "-q", "feature")
        self.git("reset", "-q", "--hard", "HEAD~1")
        self.repo.commit({KNOWN: known("2027-02-01")}, "own known failure")
        self.api = FakeApi()
        self.merge = self.ran(100, anchor_jobs())
        self.swap = self.swap_commit(100)
        self.sha, self.before = self.push()
        self.assert_no_carry("run 100 passed with the pull request's own .github/script/npu_test/known_failures.json")

    def test_any_error_carries_nothing(self):
        self.api.raises["commit_pulls"] = ds.SwapError("GitHub API commits/x/pulls: HTTP 502")
        data = self.assert_no_carry("carried push: nothing carried, it cannot be judged: GitHub API commits/x/pulls: "
                                    "HTTP 502")
        self.assertEqual(data["verdict"], "error")
        self.api.raises = {"jobs": KeyError("id")}
        data = self.assert_no_carry("unexpected KeyError")
        self.assertEqual(data["verdict"], "error")
        self.api.raises = {}
        self.assert_no_carry("--sha 'x' is no commit id", sha="x")


class Outputs(PushCase):
    """The outputs, the report, the log and the step summary."""

    def test_a_carry(self):
        summary = self.tmp / "summary.md"
        _, outputs, log = self.judge("--summary", str(summary))
        self.assertEqual(outputs, {"xrt": "true", "hrx": "true", "hipep": "", "source": "", "anchor": "100",
                                   "pr": str(PR)})
        self.assertIn(f"carried push: pull request #{PR}'s run 100 (head {self.head[:10]}) vouches for Test Windows "
                      "XRT, Test Windows HRX: what differs from what it tested is 0 documentation file(s) and 4 of "
                      f"the 4 file(s) it staged, from swap commit {self.swap[:10]}", log)
        text = summary.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("### Carried push: Test Windows XRT, Test Windows HRX skipped\n"), text)
        self.assertIn("[run 100](https://github.com/o/r/actions/runs/100)", text)
        self.assertIn("- Test Windows HRX: skipped: run 100 passed Test Windows HRX (chat)\n", text)
        self.assertIn("- Test Windows models-from-source: not run by this push\n", text)
        self.assertNotIn("still runs", log)
        # A job the push runs and the anchor did not: "runs", in both.
        self.api.jobs_by_run["100"] = anchor_jobs(windows=("xrt",))
        _, _, log = self.judge("--summary", str(summary))
        self.assertIn("; still runs Test Windows HRX (run 100 did not run Test Windows HRX (chat))", log)
        self.assertIn("- Test Windows HRX: runs: run 100 did not run Test Windows HRX (chat)\n",
                      summary.read_text(encoding="utf-8"))
        self.assertIn('Re-run all jobs runs the Windows jobs too; CI_PUSH_WIN_CARRY "off"', text)

    def test_no_carry(self):
        summary = self.tmp / "summary.md"
        data, _, _ = self.judge("--summary", str(summary), attempt="3")
        self.assertEqual(data["verdict"], "no-carry")
        self.assertEqual(data["jobs"], {})
        self.assertEqual(summary.read_text(encoding="utf-8"),
                         "### Carried push: nothing carried\n\n- this is attempt 3 of the run: Re-run all jobs asks "
                         "for every test again\n\nEvery Windows NPU test job this push selects runs.\n")

    def test_unwritable_files_do_not_fail(self):
        log = io.StringIO()
        (self.tmp / "a-file").write_text("", encoding="utf-8")
        with contextlib.redirect_stdout(log), mock.patch.dict(os.environ, {}, clear=True):
            code = pc.main(["judge", "--repository", REPO, "--sha", self.sha, "--before", self.before,
                            "--repo-root", str(self.repo.path), "--report", str(self.tmp / "a-file" / "report.json"),
                            "--github-output"], api=self.api, now=NOW)
        self.assertEqual(code, 0)
        self.assertIn("::warning::carried push: cannot write the report", log.getvalue())


# ── the nightly net ──────────────────────────────────────────────────────────

def result(suite: str, case: str, model: str, status: str = "pass", detail: str = "") -> dict:
    """One result as the npu_test harness records it (harness.Result)."""
    return {"suite": suite, "case": case, "status": status, "model": model, "detail": detail, "seconds": 1.0,
            "data": {}, "tier": "core"}


def hammers(*models: str, status: str = "pass", detail: str = "") -> list:
    out = []
    for m in models:
        out += [result("pressure", "reference", m), result("pressure", "perf", m),
                result("pressure", "hammer", m, status, detail), result("pressure", "reference-after", m)]
    return out


def apis(*models: str) -> list:
    return [result("setup", "pull", m) for m in models] + [
        r for m in models for r in (result("api", "test_tool_calls.function_nested", m),
                                    result("api", "test_logprobs.top", m, "warn"))]


def report_zip(label: str, results: list) -> bytes:
    """An npu-test-<label> artifact: the harness's results.json beside its
    summary and server logs."""
    report = {"label": label, "tier": "pr", "flm_version": "v1", "suites": ["chat", "pressure"], "seconds": 1.0,
              "counts": {}, "selection": {}, "results": results, "deselected": []}
    return tds.zip_of({"results.json": json.dumps(report).encode(), "summary.md": b"#", "server-chat.log": b"x"})


def carry_zip(*carried: str, anchor: dict | None = None) -> bytes:
    """A push's win-carry artifact: judge's report, the jobs it carried and
    what their anchor tested on Windows."""
    jobs = {k: {"carried": k in carried, "why": "w"} for k in pc.WINDOWS_JOBS}
    return tds.zip_of({pc.REPORT_FILE: json.dumps({"verdict": "carry" if carried else "no-carry", "jobs": jobs,
                                                   "anchor_windows": anchor}).encode()})


class NightlyCase(unittest.TestCase):
    """The nightly 500 (created at NOW), the previous one 400 a day before,
    the weekly packaging run 450 between them, and push runs of main."""

    def setUp(self):
        self.api = FakeApi()
        self.schedule(500, NOW)
        self.schedule(400, NOW - timedelta(days=1))
        self.schedule(450, NOW - timedelta(hours=17), title=pc.WEEKLY_TITLE)

    def schedule(self, run_id: int, when: datetime, title: str = "Build and Test") -> None:
        self.api.runs[str(run_id)] = {"id": run_id, "event": "schedule", "head_branch": "main",
                                      "display_title": title, "created_at": stamp(when)}

    def pushed(self, run_id: int, when: datetime, reports: dict, carried: tuple | None = None,
               anchor: dict | None = None, took: timedelta | None = timedelta(hours=1)) -> None:
        """A push run created at when that completed took later (None:
        still running), its reports and its win-carry report."""
        self.api.runs[str(run_id)] = {"id": run_id, "event": "push", "head_branch": "main", "head_sha": "c" * 40,
                                      "created_at": stamp(when), "status": "in_progress" if took is None else
                                      "completed", "updated_at": stamp(when + (took or timedelta()))}
        self.api.artifacts_by_run[str(run_id)] = []
        if carried is not None:
            self.api.add_artifact(str(run_id), pc.REPORT_ARTIFACT, carry_zip(*carried, anchor=anchor))
        for label, results in reports.items():
            self.api.add_artifact(str(run_id), f"npu-test-{label}", report_zip(label, results))

    def net(self) -> tuple[dict, str, str]:
        """(the outputs, the log, the step summary) of the nightly's changes job."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "out").write_text("", encoding="utf-8")
        log = io.StringIO()
        with contextlib.redirect_stdout(log), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(tmp / "out")}):
            code = pc.main(["nightly", "--repository", REPO, "--run-id", "500", "--summary", str(tmp / "summary"),
                            "--github-output"], api=self.api)
        self.assertEqual(code, 0)
        outputs = dict(line.split("=", 1) for line in (tmp / "out").read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(outputs), {"pressure-first", "api-extra-core"})
        return outputs, log.getvalue(), (tmp / "summary").read_text(encoding="utf-8")


class Nightly(NightlyCase):

    def test_what_pushes_left_untested_on_windows(self):
        # The oldest: a carried push (its Windows chat jobs did not run).
        self.pushed(410, NOW - timedelta(hours=20), {
            "linux-xrt-portable-chat": hammers("a:1", "b:1"), "linux-hrx-portable-chat": hammers("a:1"),
            "linux-xrt-portable": apis("gemma4-it:e2b", "lfm2:1.2b", "lfm2.5-tk:1.2b")},
            carried=("xrt", "hrx"))
        # The pr tier's Windows hammer skip.
        skip = "windows hammer skipped: hammered on Linux XRT and HRX"
        self.pushed(420, NOW - timedelta(hours=10), {
            "linux-xrt-portable-chat": hammers("c:1"),
            "windows-xrt-chat": hammers("c:1", status="skip", detail=skip),
            "windows-hrx-chat": hammers("c:1", status="skip", detail=skip),
            "linux-xrt-portable": apis("x:1")}, carried=())
        # Hammered on Windows too (a failure is a hammer that ran).
        self.pushed(430, NOW - timedelta(hours=5), {
            "linux-xrt-portable-chat": hammers("d:1"), "windows-hrx-chat": hammers("d:1", status="fail")})
        # Outside the window: completed before the previous nightly, and
        # created after this one.
        self.pushed(390, NOW - timedelta(days=1, hours=2), {"linux-xrt-portable-chat": hammers("old:1")})
        self.pushed(510, NOW + timedelta(minutes=5), {"linux-xrt-portable-chat": hammers("new:1")})
        outputs, log, summary = self.net()
        # Newest push first; the nightly's own api models (lfm2.5-tk, gemma4-it:e2b) left out.
        self.assertEqual(outputs, {"pressure-first": "c:1,a:1", "api-extra-core": "lfm2:1.2b"})
        self.assertIn("nightly net: Windows pressure first: c:1, a:1; api core on Windows XRT: lfm2:1.2b "
                      "(3 push run(s) read)", log)
        self.assertIn("Push runs of main that completed since the previous nightly (2026-12-27 12:00 UTC) and were "
                      "created before this one (2026-12-28 12:00 UTC): 3 read.", summary)
        self.assertIn("- push run 420 (cccccccccc): hammered on Linux, not on Windows: c:1 (skipped on Windows)",
                      summary)
        self.assertIn("- push run 410 (cccccccccc): hammered on Linux, not on Windows: a:1 (Windows chat carried), "
                      "b:1 (Windows chat carried); Windows jobs carried: Test Windows XRT, Test Windows HRX; Linux "
                      "XRT api models: gemma4-it:e2b, lfm2:1.2b, lfm2.5-tk:1.2b", summary)
        # A push whose XRT was not carried gives no api models, whatever Linux ran.
        self.assertNotIn("x:1", outputs["api-extra-core"])

    def test_a_re_runs_report_is_the_one_read(self):
        # Two uploads of one name (a re-run of the job): the newer counts.
        self.pushed(410, NOW - timedelta(hours=1), {"linux-xrt-portable-chat": hammers("old:1")})
        self.api.add_artifact("410", "npu-test-linux-xrt-portable-chat",
                              report_zip("linux-xrt-portable-chat", hammers("new:1")))
        self.api.artifacts_by_run["410"].reverse()
        outputs, _, _ = self.net()
        self.assertEqual(outputs["pressure-first"], "new:1")

    def test_the_caps(self):
        models = [f"m{i}:1" for i in range(9)]
        self.pushed(410, NOW - timedelta(hours=1), {"linux-xrt-portable-chat": hammers(*models),
                                                    "linux-xrt-portable": apis(*models)}, carried=("xrt",))
        outputs, _, _ = self.net()
        self.assertEqual(outputs, {"pressure-first": "m0:1,m1:1", "api-extra-core": ",".join(models[:6])})

    def test_the_window_is_by_completion(self):
        # Created minutes before the previous nightly and completed after it
        # read the pushes (push 50453609333 at 06:19Z on 12-19, nightly
        # 50454370889 at 06:27Z, its chat jobs done from 06:30Z): this
        # nightly reads it.
        self.pushed(395, NOW - timedelta(days=1, minutes=8), {"linux-xrt-portable-chat": hammers("late:1")},
                    took=timedelta(minutes=40))
        # Still running: left to the next nightly.
        self.pushed(440, NOW - timedelta(minutes=10), {"linux-xrt-portable-chat": hammers("running:1")}, took=None)
        # Created more than RUN_SLACK before the previous nightly: not listed.
        self.pushed(380, NOW - timedelta(days=2, hours=1), {"linux-xrt-portable-chat": hammers("older:1")},
                    took=timedelta(days=1, hours=2))
        outputs, log, summary = self.net()
        self.assertEqual(outputs["pressure-first"], "late:1")
        self.assertIn("1 push run(s) still running, left to the next nightly: 440", log)
        self.assertIn("\n- 1 push run(s) still running, left to the next nightly: 440\n", summary)
        # The next nightly reads 440 once it completed, and not 395 again.
        self.api.runs["440"].update(status="completed", updated_at=stamp(NOW + timedelta(hours=1)))
        self.schedule(600, NOW + timedelta(days=1))
        net = pc.nightly(self.api, "600")
        self.assertEqual(([p.run["id"] for p in net.pushes], net.pressure_first), ([440], ["running:1"]))

    def test_the_ranks(self):
        # One model of a family before a second, the newest push first;
        # after the skipped and carried ones, those no Windows chat job
        # has a result for, and last those the carried push's anchor
        # tested on Windows on the same tree.
        family = {"g1:1": "g", "g2:1": "g", "g3:1": "g", "h1:1": "h", "k1:1": "k", "n1:1": "n"}.get
        skip = pc.WINDOWS_HAMMER_SKIP + ": on a pull request and a push to main Linux hammers the chat models"
        self.pushed(410, NOW - timedelta(hours=20), {
            "linux-xrt-portable-chat": hammers("k1:1", "h1:1"), "linux-xrt-portable": apis("g3:1", "h1:1", "k1:1")},
            carried=("xrt", "hrx"), anchor={"hammered": ["k1:1", "bad name"], "api": ["g3:1"]})
        # A newer push cancelled this one's Windows chat jobs.
        self.pushed(420, NOW - timedelta(hours=10), {"linux-xrt-portable-chat": hammers("n1:1")})
        self.pushed(430, NOW - timedelta(hours=5), {
            "linux-xrt-portable-chat": hammers("g1:1", "g2:1"),
            "windows-hrx-chat": hammers("g1:1", "g2:1", status="skip", detail=skip),
            "linux-xrt-portable": apis("g1:1", "g2:1", "n1:1")}, carried=("xrt",))
        with mock.patch.object(pc, "families", return_value=family), mock.patch.object(pc, "API_EXTRA_CORE", 5):
            outputs, _, summary = self.net()
        self.assertEqual(outputs, {"pressure-first": "g1:1,h1:1", "api-extra-core": "g1:1,n1:1,h1:1,k1:1,g2:1"})
        self.assertIn("- push run 410 (cccccccccc): hammered on Linux, not on Windows: k1:1 (Windows chat carried), "
                      "h1:1 (Windows chat carried); Windows jobs carried: Test Windows XRT, Test Windows HRX; Linux "
                      "XRT api models: g3:1, h1:1, k1:1; its pull request's run tested on Windows: g3:1, k1:1\n",
                      summary)
        self.assertIn("- push run 420 (cccccccccc): hammered on Linux, not on Windows: n1:1 (no Windows chat "
                      "result)\n", summary)
        # Without the anchor's report (a push before this change), nothing is ranked last for it.
        self.api.artifacts_by_run["410"] = [a for a in self.api.artifacts_by_run["410"]
                                            if a["name"] != pc.REPORT_ARTIFACT]
        self.api.add_artifact("410", pc.REPORT_ARTIFACT, carry_zip("xrt", "hrx"))
        with mock.patch.object(pc, "families", return_value=family):
            outputs, _, _ = self.net()
        self.assertEqual(outputs, {"pressure-first": "g1:1,k1:1", "api-extra-core": "g1:1,n1:1,h1:1,k1:1,g2:1,g3:1"})

    def test_a_pinned_queue_tested_push(self):
        """A push the merge queue tested that ran its Linux NPU test jobs
        for a pull request's Test models line (its mq-pinned report): what
        it hammered on Linux ranks as a push whose Windows chat jobs left
        no result (its Windows jobs ran in the queue entry, on the entry's
        selection), and last what its merge_group run hammered on Windows."""
        family = {"a:1": "a", "b:1": "b", "c:1": "c"}.get
        skip = pc.WINDOWS_HAMMER_SKIP + ": on a pull request and a push to main Linux hammers the chat models"
        self.pushed(410, NOW - timedelta(hours=20), {"linux-xrt-portable-chat": hammers("c:1"),
                                                     "windows-xrt-chat": hammers("c:1", status="skip", detail=skip)})
        self.pushed(420, NOW - timedelta(hours=10), {"linux-xrt-portable-chat": hammers("a:1", "b:1"),
                                                     "linux-hrx-portable-chat": hammers("b:1")})
        self.api.add_artifact("420", pc.PINNED_ARTIFACT, tds.zip_of({pc.REPORT_FILE: json.dumps(
            {"pinned": True, "mq_run": 300, "reasons": ["r"], "pulls": []}).encode()}))
        self.api.add_artifact("300", "npu-test-windows-xrt-chat", report_zip("windows-xrt-chat", hammers("b:1")))
        with mock.patch.object(pc, "families", return_value=family), mock.patch.object(pc, "PRESSURE_FIRST", 3):
            outputs, _, summary = self.net()
        self.assertEqual(outputs["pressure-first"], "c:1,a:1,b:1")
        self.assertIn("- push run 420 (cccccccccc): hammered on Linux, not on Windows: a:1 (queue-tested push), b:1 "
                      "(queue-tested push); queue-tested, its pull request pinned by a Test models line; its "
                      "merge_group run tested on Windows: b:1\n", summary)
        # A report that says it is not pinned is none: the models are no
        # Windows chat result's, as before.
        self.api.artifacts_by_run["420"] = [a for a in self.api.artifacts_by_run["420"]
                                            if a["name"] != pc.PINNED_ARTIFACT]
        self.api.add_artifact("420", pc.PINNED_ARTIFACT, tds.zip_of({pc.REPORT_FILE: json.dumps(
            {"pinned": False, "mq_run": 300}).encode()}))
        with mock.patch.object(pc, "families", return_value=family), mock.patch.object(pc, "PRESSURE_FIRST", 3):
            outputs, _, summary = self.net()
        self.assertEqual(outputs["pressure-first"], "c:1,a:1,b:1")
        self.assertIn("a:1 (no Windows chat result), b:1 (no Windows chat result)\n", summary)

    def test_the_families_are_the_catalogs(self):
        catalog = changes.load_catalog((REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        mid, entry = next((m, e) for m, e in catalog.items() if changes.family_of(e))
        family = pc.families()
        self.assertEqual(family(mid), changes.family_of(entry))
        self.assertEqual(family("nowhere-x:1b"), "nowhere-x")
        self.assertEqual(pc.spread(["a:1", "a:2", "b:1", "a:3", "c:1", "b:2"], lambda m: m[0]),
                         ["a:1", "b:1", "c:1", "a:2", "b:2", "a:3"])
        self.assertEqual(pc.ranked({"a:1": 1, "b:1": 0, "a:2": 0}, lambda m: m[0]), ["b:1", "a:2", "a:1"])

    def test_no_window_or_no_answer_gives_nothing(self):
        self.pushed(410, NOW - timedelta(hours=1), {"linux-xrt-portable-chat": hammers("a:1")})
        for name, change, needle in (
                ("no earlier nightly", lambda: self.api.runs.pop("400"), "no earlier nightly is among the last 30"),
                ("an API error", lambda: self.api.raises.update(artifacts=ds.SwapError("HTTP 502")), "HTTP 502"),
                ("a crash", lambda: self.api.raises.update(workflow_runs=KeyError("x")), "unexpected KeyError")):
            with self.subTest(name):
                self.setUp()
                self.pushed(410, NOW - timedelta(hours=1), {"linux-xrt-portable-chat": hammers("a:1")})
                change()
                outputs, log, summary = self.net()
                self.assertEqual(outputs, {"pressure-first": "", "api-extra-core": ""})
                self.assertIn(needle, log)
                self.assertIn("- no nightly net: ", summary)

    def test_unreadable_reports_and_names(self):
        self.pushed(410, NOW - timedelta(hours=1), {
            "linux-xrt-portable-chat": hammers("a:1", "bad name", "x\ny:1"), "linux-hrx-portable-chat": []})
        self.api.zips[next(a["id"] for a in self.api.artifacts_by_run["410"]
                           if a["name"] == "npu-test-linux-hrx-portable-chat")] = b"not a zip"
        self.api.add_artifact("410", "npu-test-windows-xrt-chat", tds.zip_of({"results.json": b"{"}))
        outputs, _, summary = self.net()
        self.assertEqual(outputs["pressure-first"], "a:1")
        self.assertIn("a:1 (no Windows chat result)", summary)

    def test_out_of_time(self):
        self.pushed(410, NOW - timedelta(hours=2), {"linux-xrt-portable-chat": hammers("a:1")})
        self.pushed(420, NOW - timedelta(hours=1), {"linux-xrt-portable-chat": hammers("b:1")})
        net = pc.nightly(self.api, "500", deadline=time.monotonic() - 1)
        self.assertEqual((net.pressure_first, net.notes), ([], ["out of time: 2 older push run(s) not read"]))


class Pinned(unittest.TestCase):
    """push_carry.py pinned: whether a push the merge queue tested merged a
    pull request with a Test models line, read from the merge_group run of
    each commit of the push: the line its selection record holds (the one
    that entry tested), else its pull request's description now; any doubt
    runs the Linux tests (pinned "true")."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(tds.rmtree, self.tmp)
        self.repo = tds.Repo(self.tmp)
        self.before = self.repo.commit({"README.md": b"main\n"}, "main")
        self.api = FakeApi()

    def entry(self, pr: int, body: str | None, run_id: int) -> str:
        """A queue merge: a commit on main, the merge_group run whose head it
        is, and its pull request with this description."""
        sha = self.repo.commit({f"f{pr}.txt": b"x\n"}, f"change (#{pr})")
        self.api.runs[str(run_id)] = {"id": run_id, "event": "merge_group", "head_sha": sha, "status": "completed",
                                      "head_branch": f"gh-readonly-queue/main/pr-{pr}-{'a' * 40}",
                                      "created_at": stamp(NOW)}
        if body is not None:
            self.api.pulls[pr] = {"number": pr, "body": body}
        return sha

    def recorded(self, run_id: int, line: str, event: str = "merge_group", **fields) -> None:
        """The merge_group run's npu-scope report: its selection record,
        whose Test models line (test-models-list, marked) is line."""
        record = {**scope_record(event, **{"test-models-list": line,
                                           "test-models": line.replace(changes.FULL_API_MARK, "")}), **fields}
        self.api.add_artifact(str(run_id), pc.SCOPE_ARTIFACT,
                              tds.zip_of({pc.SCOPE_FILE: json.dumps({"selection": record}).encode()}))

    def pinned(self, sha: str, before: str | None = None) -> tuple[dict, dict, str]:
        """(the report, the outputs, the log) of the step."""
        out, report = self.tmp / "out", self.tmp / "pinned" / "report.json"
        out.write_text("", encoding="utf-8")
        log = io.StringIO()
        with contextlib.redirect_stdout(log), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
            code = pc.main(["pinned", "--repository", REPO, "--sha", sha, "--before", before or self.before,
                            "--mq-run", "301", "--repo-root", str(self.repo.path), "--report", str(report),
                            "--summary", str(self.tmp / "summary"), "--github-output"], api=self.api)
        self.assertEqual(code, 0)
        outputs = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(outputs), {"pinned"})
        return json.loads(report.read_text(encoding="utf-8")), outputs, log.getvalue()

    def test_a_pull_request_with_a_line(self):
        sha = self.entry(7, "Fixes it.\n\nTest models: qwen3:0.6b, qwen3.5:2b (full api)\n", 301)
        self.recorded(301, "qwen3:0.6b,qwen3.5:2b+api")
        data, outputs, log = self.pinned(sha)
        self.assertEqual(outputs, {"pinned": "true"})
        self.assertEqual((data["pinned"], data["mq_run"], data["sha"]), (True, 301, sha))
        self.assertEqual(data["pulls"], [{"commit": sha, "pr": 7, "run": 301, "line": ["qwen3:0.6b", "qwen3.5:2b"],
                                          "from": "record"}])
        self.assertIn("pull request #7 (merged as", log)
        self.assertIn("(as merge_group run 301 recorded the line it tested): Test models: qwen3:0.6b, qwen3.5:2b", log)
        self.assertNotIn("::notice", log)
        summary = (self.tmp / "summary").read_text(encoding="utf-8")
        self.assertIn("This push runs the Linux NPU test jobs (the whole pr tier)", summary)
        # What its entry ran, as the merge queue's scope cuts it: the chat
        # suite alone only where the record held the entry's selection.
        self.assertIn("A merge queue entry with a Test models line runs the listed models alone, and their chat suite "
                      "alone where its pull request's run's selection record holds its selection (CI_MQ_SCOPE).",
                      summary)

    def test_the_line_its_entry_tested(self):
        """#1739's review: the line counts as the merge queue entry tested it
        (its merge_group run's selection record), not as the description
        reads at the push: one deleted after the entry ran still pins the
        push, and one added after it does not (the entry ran the pull
        request's selection)."""
        sha = self.entry(7, "Fixes it.", 301)
        self.recorded(301, "qwen3:0.6b")
        data, outputs, log = self.pinned(sha)
        self.assertEqual((outputs, data["pulls"][0]["line"], data["pulls"][0]["from"]),
                         ({"pinned": "true"}, ["qwen3:0.6b"], "record"))
        self.api.pulls[7]["body"] = "Test models: qwen3:0.6b"
        self.api.artifacts_by_run.clear()
        self.recorded(301, "")
        data, outputs, log = self.pinned(sha)
        self.assertEqual((outputs, data["pulls"][0]["line"], data["pulls"][0]["from"]),
                         ({"pinned": "false"}, None, "record"))
        self.assertIn("This push runs no NPU test job: no pull request of the push's 1 commit(s) has a Test models "
                      "line (as its merge queue entry recorded it, else its description)",
                      (self.tmp / "summary").read_text(encoding="utf-8"))
        # The description is not read at all then.
        self.assertNotIn(("pull", 7), self.api.calls)

    def test_a_record_that_does_not_read(self):
        """No record of the entry's run (it tested nothing, or its NPU scope
        step failed), or one that does not read: the description now tells,
        as before this record, and a notice and the report say so."""
        cases = (("no record", None, "merge_group run {run} has no npu-scope artifact"),
                 ("schema 1", dict(schema=1), "holds no selection record of schema 2"),
                 ("a pull request run's record", dict(event="pull_request"),
                  "merge_group run {run}'s selection record is of a pull_request run"),
                 ("a line that does not read", dict(line="qwen3:0.6b,<b>"), "holds a Test models line that does "
                                                                             "not read"),
                 ("the API fails", dict(raises=ds.SwapError("GitHub API x: HTTP 502")),
                  "merge_group run {run}'s selection record cannot be read (GitHub API x: HTTP 502)"))
        for i, (name, how, needle) in enumerate(cases):
            with self.subTest(name):
                pr, run = 20 + i, 400 + i
                needle = needle.format(run=run)
                self.api = FakeApi()
                before = self.repo.git("rev-parse", "HEAD").strip()
                sha = self.entry(pr, "Test models: qwen3:0.6b", run)
                how = dict(how or {})
                if "raises" in how:
                    self.api.raises = {"artifacts": how.pop("raises")}
                if name != "no record":
                    if "event" in how:
                        self.recorded(run, "qwen3:0.6b", event=how.pop("event"))
                    else:
                        self.recorded(run, how.pop("line", "qwen3:0.6b"), **how)
                data, outputs, log = self.pinned(sha, before)
                self.assertEqual(outputs, {"pinned": "true"}, log)
                self.assertEqual((data["pulls"][0]["line"], data["pulls"][0]["from"]), (["qwen3:0.6b"], "description"))
                notice = next(l for l in log.splitlines() if l.startswith("::notice title=Queue-merged Test models "
                                                                          "lines::"))
                self.assertIn(needle, notice)
                self.assertIn(f"so pull request #{pr}'s description, read now, tells its Test models line", notice)
                self.assertIn("(as its description reads now): Test models: qwen3:0.6b", log)
                self.assertIn(needle, " ".join(data["reasons"]))
        # Without a line there either: not pinned, and still said.
        self.api = FakeApi()
        before = self.repo.git("rev-parse", "HEAD").strip()
        sha = self.entry(30, "No line.", 410)
        data, outputs, log = self.pinned(sha, before)
        self.assertEqual(outputs, {"pinned": "false"})
        self.assertIn("::notice title=Queue-merged Test models lines::merge_group run 410 has no npu-scope", log)

    def test_none_without_a_line(self):
        sha = self.entry(7, "Fixes it.\n\n```\nTest models: qwen3:0.6b\n```\n", 301)
        data, outputs, _ = self.pinned(sha)
        self.assertEqual((outputs, data["pinned"]), ({"pinned": "false"}, False))
        self.assertIn("This push runs no NPU test job", (self.tmp / "summary").read_text(encoding="utf-8"))

    def test_a_push_of_several_entries(self):
        """7 of 68 queue merges shared a push (#1625 and #1675): each commit
        of it on main's first-parent history is read, each by its own
        record, or description where it has none."""
        first = self.entry(8, "No line here.", 302)
        second = self.entry(9, "Test models: qwen3:0.6b", 303)
        self.recorded(302, "")
        data, outputs, _ = self.pinned(second)
        self.assertEqual(outputs, {"pinned": "true"})
        self.assertEqual([(p["commit"], p["pr"], p["line"], p["from"]) for p in data["pulls"]],
                         [(first, 8, None, "record"), (second, 9, ["qwen3:0.6b"], "description")])
        self.api.pulls[9]["body"] = "No line either."
        self.assertEqual(self.pinned(second)[1], {"pinned": "false"})

    def test_a_line_of_gpu_models_alone(self):
        # #1644: its NPU jobs tested no model of the tier.
        sha = self.entry(7, "Test models: qwen3.5-oga-hipep:9b", 301)
        self.assertEqual(self.pinned(sha)[1], {"pinned": "true"})

    def test_any_doubt_runs_the_tests(self):
        sha = self.entry(7, "No line.", 301)
        stray = self.repo.commit({"x.txt": b"x\n"}, "no queue run")
        cases = (("a commit no merge_group run claims", stray, None, "no merge queue entries"),
                 ("a line that does not read", sha, ("body", "Test models: ,"), "does not read"),
                 ("no commit before", sha, ("before", "0" * 40), "has no commit before it"),
                 ("not on the push's history", self.before, ("before", sha), "no descendant"),
                 ("the API fails", sha, ("raises", ds.SwapError("GitHub API x: HTTP 502")), "HTTP 502"),
                 ("a pull request the API does not give", sha, ("drop", 7), "HTTP 404"))
        for name, head, how, needle in cases:
            with self.subTest(name):
                self.api.pulls[7] = {"number": 7, "body": "No line."}
                self.api.raises = {}
                before = None
                if how and how[0] == "body":
                    self.api.pulls[7]["body"] = how[1]
                elif how and how[0] == "before":
                    before = how[1]
                elif how and how[0] == "raises":
                    self.api.raises = {"workflow_runs": how[1]}
                elif how and how[0] == "drop":
                    del self.api.pulls[7]
                data, outputs, log = self.pinned(head, before)
                self.assertEqual(outputs, {"pinned": "true"}, log)
                self.assertTrue(data["pinned"])
                self.assertIn(needle, log)
                self.assertIn("so the Linux NPU test jobs run", log)
        with mock.patch.object(pc, "MAX_PINNED_COMMITS", 1):
            first = self.entry(8, "No line.", 302)
            second = self.entry(9, "No line.", 303)
            self.assertIn("more than the merge queue merges at once", self.pinned(second, sha)[2])
            self.assertEqual(self.pinned(second, first)[1], {"pinned": "false"})

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_the_step_runs_mains_copy_before_the_push(self):
        """The changes job's step: main before the push judges (its copy of
        push_carry.py, with the subcommand), never the pushed one; without
        one, or without main before, pinned is "true"."""
        changes_job = tmq.job(tmq.read(WORKFLOW), "changes")
        block = tmq.step(changes_job, "Queue-merged Test models lines")
        script = "\n".join(l[10:] for l in block.split("        run: |\n", 1)[1].splitlines())
        self.assertNotIn("${{", script)
        stub = (b"import sys\ndef cmd_pinned(): pass\nprint('judged by main before the push:', ' '.join(sys.argv[1:4]))\n"
                b"open(__import__('os').environ['GITHUB_OUTPUT'], 'a').write('pinned=false\\n')\n")
        without = self.repo.commit({"README.md": b"y\n"}, "no script")
        old = self.repo.commit({".github/script/ci/push_carry.py": b"print('an older copy')\n"}, "no subcommand")
        with_it = self.repo.commit({".github/script/ci/push_carry.py": stub}, "the script")
        self.repo.commit({".github/script/ci/push_carry.py": b"raise SystemExit('the pushed copy ran')\n"}, "pushed")
        for name, before, want, pinned in (
                ("main had it", with_it, "judged by main before the push: pinned --repository o/r", "false"),
                ("main lacked it", without, "cannot tell: the Linux NPU test jobs run", "true"),
                ("main had no subcommand", old, "cannot tell: the Linux NPU test jobs run", "true"),
                ("no main before", "0" * 40, "cannot tell: the Linux NPU test jobs run", "true")):
            with self.subTest(name):
                runner = self.tmp / f"runner-{name.replace(' ', '-')}"
                runner.mkdir()
                env = {"PATH": os.environ["PATH"], "HOME": str(runner), "RUNNER_TEMP": str(runner),
                       "GITHUB_WORKSPACE": str(self.repo.path), "GITHUB_REPOSITORY": "o/r",
                       "GITHUB_SHA": "d" * 40, "GITHUB_OUTPUT": str(runner / "output"),
                       "GITHUB_STEP_SUMMARY": str(runner / "summary"), "BEFORE": before, "MQ_RUN": "301",
                       "GH_TOKEN": "token"}
                res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                                     cwd=self.repo.path, env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(want, res.stdout)
                self.assertNotIn("the pushed copy ran", res.stdout + res.stderr)
                self.assertEqual((runner / "output").read_text(encoding="utf-8"), f"pinned={pinned}\n")
        # Its flags are the subcommand's.
        flags = re.findall(r"(--[a-z-]+)", script.split('push_carry.py" pinned', 1)[1])
        argv = ["pinned"] + [a for f in flags for a in ((f,) if f == "--github-output" else (f, "x"))]
        with mock.patch.object(pc, "pinned", return_value=pc.Pinned(False, ["x"])), in_temp_dir(), \
                contextlib.redirect_stdout(io.StringIO()), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.devnull}):
            self.assertEqual(pc.main(argv), 0)


# ── the merge queue carry ────────────────────────────────────────────────────

BUILDS = ("Linux XRT portable / build (XRT-portable, debian13)", "Linux HRX portable / build (HRX-portable, debian13)",
          "Windows XRT / build (XRT)", "Windows HRX / build (HRX)")
SOURCE_JOBS = ("Test Linux models-from-source portable", "Test Windows models-from-source")


def queue_anchor_jobs(staged: bool = False, pending: bool = False, hipep=("npu-runners",),
                      windows: tuple = ("xrt", "hrx")) -> list:
    """A pull request's run that tested it: every test part passed (the
    Windows ones given), HIPEP on its kinds, both source jobs, the four
    portable builds."""
    jobs = [j for j in anchor_jobs(windows=windows, pending=pending, staged=staged)
            if not j["name"].startswith(("Windows XRT / build", "Test Windows models-from-source",
                                         "Test Windows HIPEP"))]
    jobs = [j for j in jobs if j["name"] != pc.WINDOWS_JOBS["hipep"][0]]
    jobs += [{"name": n, "conclusion": "success"} for n in BUILDS]
    jobs += [test_job(n) for n in SOURCE_JOBS]
    jobs += [test_job(pc.HIPEP_JOB.format(k)) for k in hipep]
    return jobs


# The NPU scope's selection record (npu_scope.py selection_record) of a pull
# request's run that selected every suite, and of its merge queue entry
# under the merge queue's scope (CI_MQ_SCOPE unset: chat alone, no source
# test, no Linux hammer).
RECORD_OUTPUTS = {"suites": "all", "source": "true", "new-models": "", "families": "qwen3", "one-model-families": "",
                  "kernel-models": "", "families-only": "false", "test-models-list": "", "test-models": "",
                  "test-models-source": "", "asr-full": "false", "devkit-stage": "false", "panel": "",
                  "api-modules": "", "test-models-api": "", "test-models-hipep": "", "hipep": "true",
                  "hipep-smoke": "qwen3.5-oga-hipep:0.8b", "hipep-core-only": "", "hipep-families": "",
                  "hipep-models": "", "tier": "pr", "hrx-suites": "chat,prefix_cache", "win-hrx-runs": "true",
                  "win-xrt-suites": "", "win-xrt-runs": "true", "lin-xrt-api-extra": "", "source-tests": "true",
                  "lin-xrt-suites": "", "lin-xrt-hammer": "", "lin-hrx-hammer": ""}
SCOPED = {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat", "source-tests": "false",
          "lin-xrt-hammer": "off", "lin-hrx-hammer": "off"}


def scope_record(event: str = "pull_request", switches: dict | None = None, **outputs) -> dict:
    import npu_scope
    return {"schema": pc.RECORD_SCHEMA, "event": event,
            "switches": {var: "" for var, _ in npu_scope.RECORD_SWITCHES} | (switches or {}),
            "outputs": {**RECORD_OUTPUTS, **outputs}}


class QueueCase(PushCase):
    """A pull request (#7, branch feature, open) that changed product code;
    its Build and Test run 100 tested it (every job passed, its packages
    and its NPU scope record uploaded); its merge queue entry: GitHub's
    squash of it onto main's tip, one commit on the entry's base, whose own
    run (900) asks. The helpers of PushCase make the runs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(tds.rmtree, self.tmp)
        self.repo = tds.Repo(self.tmp)
        self.base = self.repo.commit({**tds.DEVKIT_DATA, **tds.OLD, PRODUCT: LINES, KNOWN: b"[]\n",
                                      "docs/guide.md": b"# guide\n"}, "base")
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "-b", "feature")
        self.head = self.repo.commit({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n")}, "the change")
        self.api = FakeApi()
        self.anchor_record = scope_record()
        self.entry_record = scope_record("merge_group", **SCOPED)
        self.merge = self.anchored(100, queue_anchor_jobs(), age=timedelta(hours=3))
        self.sha, self.entry_base = self.enqueue()
        self.api.pulls[PR] = self.open_pull()

    def anchored(self, run_id: int, jobs: list, staged: tuple = (), record: dict | None = None, **kw) -> str:
        """The pull request's run, with its packages and its NPU scope record."""
        merge = self.ran(run_id, jobs, staged=staged, **kw)
        self.packages(run_id, merge)
        rec = self.anchor_record if record is None else record
        self.api.add_artifact(str(run_id), pc.SCOPE_ARTIFACT,
                              tds.zip_of({pc.SCOPE_FILE: json.dumps({"selection": rec}).encode()}))
        return merge

    def packages(self, run_id: int, merge: str, days: float = 5) -> None:
        import reuse_main
        for pattern in reuse_main.ARTIFACTS:
            self.api.add_artifact(str(run_id), pattern.format(sha=merge), b"pkg")
            self.api.artifacts_by_run[str(run_id)][-1]["expires_at"] = stamp(NOW + timedelta(days=days))

    def open_pull(self, **fields) -> dict:
        p = {"number": PR, "state": "open", "merged_at": None, "merge_commit_sha": None,
             "base": {"ref": "main", "repo": {"full_name": REPO}},
             "head": {"ref": "feature", "sha": self.git("rev-parse", "feature"), "repo": {"full_name": REPO}}}
        p.update(fields)
        return p

    def enqueue(self) -> tuple[str, str]:
        """The entry's commit: the pull request squashed onto main's tip, on
        its queue branch (main does not move). (its sha, its base)"""
        self.git("checkout", "-q", "--detach", "main")
        base = self.git("rev-parse", "HEAD")
        self.git("merge", "-q", "--squash", "feature")
        self.git("commit", "-q", "-m", f"the change (#{PR})")
        sha = self.git("rev-parse", "HEAD")
        self.git("push", "-q", "-f", "origin", f"{sha}:refs/heads/gh-readonly-queue/main/pr-{PR}-{base}")
        self.git("checkout", "-q", "feature")
        return sha, base

    def queue(self, *extra: str, attempt: str = "1", machines: str = NPU_RUNNERS, msi: str = "false",
              source: str = "false", record: dict | None = None, sha: str | None = None,
              base: str | None = None) -> tuple[dict, dict, str]:
        """(the report, the outputs, the log) of the entry's changes job."""
        out = self.tmp / "queue_output"
        out.write_text("", encoding="utf-8")
        report = self.tmp / "queue" / "report.json"
        scope = self.tmp / "scope.json"
        scope.write_text(json.dumps({"selection": self.entry_record if record is None else record}),
                         encoding="utf-8")
        log = io.StringIO()
        ref = f"refs/heads/gh-readonly-queue/main/pr-{PR}-{base or self.entry_base}"
        with contextlib.redirect_stdout(log), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
            code = pc.main(["judge", "--event", "merge_group", "--repository", REPO, "--sha", sha or self.sha,
                            "--base", base or self.entry_base, "--queue-ref", ref, "--run-id", "900",
                            "--run-attempt", attempt, "--repo-root", str(self.repo.path),
                            "--scope-report", str(scope), "--hipep-machines", machines, "--msi", msi,
                            "--source", source, "--report", str(report), "--github-output", *extra],
                           api=self.api, now=NOW)
        self.assertEqual(code, 0)
        outputs = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(outputs), {*pc.QUEUE_PARTS, *pc.QUEUE_SINGLES, *pc.QUEUE_JOBS, "anchor", "pr",
                                        "reuse-run", "reuse-sha"})
        data = json.loads(report.read_text(encoding="utf-8"))
        return data, outputs, log.getvalue()

    def carried(self, outputs: dict) -> set:
        return {k for k, v in outputs.items() if v == "true"}

    def assert_nothing(self, *needles: str, **kw) -> dict:
        data, outputs, log = self.queue(**kw)
        self.assertEqual(set(outputs.values()), {""}, log)
        for needle in needles:
            self.assertIn(needle, log)
        return data


class QueueCarry(QueueCase):
    """What an entry carries."""

    def test_the_tree_its_run_tested(self):
        """Under the merge queue's scope the entry runs the Linux chat parts
        (no hammer), the Windows chat parts and HIPEP: it carries the Linux
        ones and HIPEP, never the Windows chat parts, and tests the run's
        packages."""
        data, outputs, log = self.queue()
        self.assertEqual(data["verdict"], "carry", log)
        self.assertEqual(self.carried(outputs), {"lin-xrt-chat", "lin-hrx-chat", "win-hipep", "lin-xrt", "lin-hrx"})
        self.assertEqual((outputs["anchor"], outputs["pr"], outputs["reuse-run"], outputs["reuse-sha"]),
                         ("100", str(PR), "100", self.merge))
        self.assertEqual(data["parts"]["win-xrt-chat"]["carried"], False)
        self.assertIn("Windows pressure hammer", data["parts"]["win-xrt-chat"]["why"])
        # What the entry does not run is not judged.
        self.assertNotIn("lin-xrt-rest", data["parts"])
        self.assertNotIn("lin-source", data["parts"])
        self.assertIn("queue carry: pull request #7's run 100 vouches for lin-xrt-chat, lin-hrx-chat, win-hipep; "
                      "the entry tests run 100's packages", log)

    def test_the_pull_requests_selection(self):
        """CI_MQ_SCOPE "pr": every part but the Windows chat parts carries."""
        record = scope_record("merge_group", switches={})
        data, outputs, _ = self.queue(record=record)
        self.assertEqual(self.carried(outputs), {*pc.QUEUE_PARTS, *pc.QUEUE_SINGLES, "lin-xrt", "lin-hrx"})
        # A Windows job with its chat part still to run is not carried whole.
        self.assertEqual({k: v for k, v in data["jobs"].items() if not v}, {})

    def test_documentation_since(self):
        self.on_main({"docs/guide.md": b"# guide, edited\n"}, "docs")
        sha, base = self.enqueue()
        data, outputs, _ = self.queue(sha=sha, base=base)
        self.assertEqual(data["verdict"], "carry")
        self.assertEqual((data["delta_docs"], data["delta_files"]), (1, 1))
        self.assertIn("lin-xrt-chat", self.carried(outputs))

    def test_a_subset_of_a_gated_pull_requests_run(self):
        """D4: a pull request whose Windows XRT the NPU scope left out ran
        Linux XRT's rest part with Windows' api stand-in, more than its
        entry; its entry runs Windows XRT, which that run did not."""
        self.anchor_record = scope_record(**{"win-xrt-runs": "false", "lin-xrt-api-extra": "qwen3:0.6b"})
        self.api = FakeApi()
        self.merge = self.anchored(101, queue_anchor_jobs(windows=("hrx",)), age=timedelta(hours=2))
        self.api.pulls[PR] = self.open_pull()
        data, outputs, _ = self.queue(record=scope_record("merge_group"))
        self.assertIn("lin-xrt-rest", self.carried(outputs))
        self.assertEqual(data["parts"]["win-xrt-rest"], {"carried": False,
                                                         "why": "run 101 did not run Test Windows XRT"})

    def test_a_staged_runs_own_selection(self):
        """A run that staged dev-kit files tested its staging manifests'
        selection: the entry of its swap commit carries what that held; an
        older manifest without one carries no part, but the packages."""
        self.api = FakeApi()
        self.repo.commit({SOURCE_FILE: b"int f();\n"}, "dev-kit source")
        jobs = queue_anchor_jobs(staged=True, pending=True)
        self.merge = self.anchored(102, jobs, staged=(("linux", "xrt"), ("windows", "xrt")),
                                 record=scope_record(**{"devkit-stage": "true"}), age=timedelta(hours=2))
        self.swap_commit(102)
        self.ran(103, untested_jobs(), staged=(), age=timedelta(hours=1))
        self.api.pulls[PR] = self.open_pull()
        sha, base = self.enqueue()
        # Without a selection in the manifests (as before this change).
        data, outputs, log = self.queue(sha=sha, base=base)
        self.assertEqual(data["verdict"], "carry", log)
        self.assertEqual((data["swap"] != "", data["delta_swapped"]), (True, 4))
        self.assertEqual(self.carried(outputs), set())
        self.assertEqual(outputs["reuse-run"], "102")
        self.assertIn("record no selection", log)
        # With one: devkit-stage's suites and families, a superset here.
        selection = {"staged": "true", "suites": "all", "hrx-suites": "chat,prefix_cache", "families": "m,qwen3",
                     "one-model-families": "", "required": "", "hrx-required": "", "kernel-models": ""}
        for (os_name, runtime) in ds.TEST_JOBS:
            name = ds.manifest_artifact(os_name, runtime)
            art = next(a for a in self.api.artifacts_by_run["102"] if a["name"] == name)
            with zipfile.ZipFile(io.BytesIO(self.api.zips[art["id"]])) as zf:
                m = json.loads(zf.read(ds.MANIFEST_FILE))
            m["selection"] = selection
            self.api.zips[art["id"]] = tds.zip_of({ds.MANIFEST_FILE: json.dumps(m).encode()})
        data, outputs, log = self.queue(sha=sha, base=base)
        self.assertEqual(self.carried(outputs), {"lin-xrt-chat", "lin-hrx-chat", "win-hipep", "lin-xrt", "lin-hrx"},
                         log)
        # One its staging did not hold (another family) is not carried.
        selection["families"] = "m"
        for art in [a for a in self.api.artifacts_by_run["102"] if a["name"].startswith("devkit-stage-manifest-")]:
            with zipfile.ZipFile(io.BytesIO(self.api.zips[art["id"]])) as zf:
                m = json.loads(zf.read(ds.MANIFEST_FILE))
            m["selection"] = selection
            self.api.zips[art["id"]] = tds.zip_of({ds.MANIFEST_FILE: json.dumps(m).encode()})
        data, outputs, _ = self.queue(sha=sha, base=base)
        self.assertEqual(self.carried(outputs), {"win-hipep"})
        self.assertIn("its families (qwen3) is not one the run's (m) holds", data["parts"]["lin-xrt-chat"]["why"])


class QueueNoCarry(QueueCase):
    """What carries nothing, or less."""

    def test_code_since_stops_at_once(self):
        self.on_main({PRODUCT: LINES.replace(b"line 8\n", b"line 8 (main)\n")}, "main moves on")
        sha, base = self.enqueue()
        data = self.assert_nothing("1 of the 1 file(s) that differ from what run 100 tested are code: "
                                   f"{PRODUCT}", sha=sha, base=base)
        # Nothing past the anchor was read: no queue runs, no artifact.
        self.assertNotIn(("workflow_runs", "merge_group"), self.api.calls)
        self.assertFalse(any(c[0] == "artifacts" for c in self.api.calls))
        self.assertEqual(data["verdict"], "no-carry")

    def test_the_entry_and_its_pull_request(self):
        for name, pull, needle in (
                ("a fork", self.open_pull(head={"ref": "feature", "sha": self.head,
                                                "repo": {"full_name": "someone/FastFlowLM"}}), "is from a fork"),
                ("closed", self.open_pull(state="closed"), "is not open"),
                ("into another branch", self.open_pull(base={"ref": "dev", "repo": {"full_name": REPO}}),
                 "is not into main")):
            with self.subTest(name):
                self.api.pulls[PR] = pull
                self.assert_nothing(needle)
        self.api.pulls[PR] = self.open_pull()
        self.assert_nothing("this is attempt 2 of the run", attempt="2")
        self.assert_nothing("is not one commit on", base=self.head)
        _, outputs, log = self.queue("--queue-ref", "refs/heads/main")
        self.assertEqual(set(outputs.values()), {""})
        self.assertIn("names no pull request", log)

    def test_an_anchor_older_than_48_hours(self):
        self.api = FakeApi()
        self.merge = self.anchored(104, queue_anchor_jobs(), age=timedelta(hours=49))
        self.api.pulls[PR] = self.open_pull()
        self.assert_nothing("created more than 48 hours ago")

    def test_a_re_run_masks_a_failure(self):
        """#1686's 51855112099: Linux XRT chat failed in attempt 1 and
        passed in attempt 2. That part is not carried; the others are."""
        self.api.runs["100"]["run_attempt"] = 2
        self.api.attempts = {("100", 1): [test_job("Test Linux XRT portable (chat)", conclusion="failure"),
                                         test_job("Test Linux HRX portable (chat)")]}
        data, outputs, _ = self.queue()
        self.assertEqual(self.carried(outputs), {"lin-hrx-chat", "win-hipep", "lin-hrx"})
        self.assertIn("did not pass Test Linux XRT portable (chat) in an earlier attempt",
                      data["parts"]["lin-xrt-chat"]["why"])
        self.assertEqual(data["masked"], ["Test Linux XRT portable (chat)"])

    def test_a_re_run_masks_a_time_out(self):
        """GitHub concludes a job its timeout-minutes stops "cancelled"
        (50453376837's Test Linux XRT portable and Test Windows XRT at 600
        minutes), not "timed_out": a part cancelled once a runner had taken
        it is masked as one that failed; one cancelled while it waited ran
        nothing, and is not."""
        self.api.runs["100"]["run_attempt"] = 2
        waited = {"name": "Test Linux HRX portable (chat)", "conclusion": "cancelled", "steps": []}
        self.api.attempts = {("100", 1): [test_job("Test Linux XRT portable (chat)", conclusion="cancelled"),
                                         waited, test_job("Test Windows HIPEP (npu-runners)", conclusion="timed_out")]}
        data, outputs, _ = self.queue()
        self.assertEqual(self.carried(outputs), {"lin-hrx-chat", "lin-hrx"})
        self.assertEqual(data["masked"], ["Test Linux XRT portable (chat)", "Test Windows HIPEP (npu-runners)"])

    def test_the_entrys_one_hrx_hammer(self):
        """While the Windows HRX gate leaves Test Windows HRX out of the
        entry (win-hrx-runs "false"), the merge queue's scope keeps Linux
        HRX's hammer as the entry's one HRX hammer: its chat part is not
        carried, and so neither is the job; the other parts are."""
        self.entry_record = scope_record("merge_group", **{**SCOPED, "win-hrx-runs": "false", "lin-hrx-hammer": ""})
        self.anchor_record = scope_record(**{"win-hrx-runs": "false"})
        self.api = FakeApi()
        self.merge = self.anchored(101, queue_anchor_jobs(windows=("xrt",)), age=timedelta(hours=2))
        self.api.pulls[PR] = self.open_pull()
        data, outputs, _ = self.queue()
        self.assertEqual(self.carried(outputs), {"lin-xrt-chat", "lin-xrt", "win-hipep"})
        self.assertEqual(data["parts"]["lin-hrx-chat"],
                         {"carried": False, "why": "it holds this entry's one HRX pressure hammer, which the merge "
                                                   "queue's scope keeps while Test Windows HRX does not run here "
                                                   "(win-hrx-runs false)"})
        self.assertFalse(data["jobs"]["lin-hrx"])
        # With Test Windows HRX running there, it carries as before.
        self.entry_record = scope_record("merge_group", **SCOPED)
        self.assertIn("lin-hrx-chat", self.carried(self.queue()[1]))

    def test_a_missing_or_other_record(self):
        """No record, another schema, other switches or a Test models line
        that differs: no part (the packages still, the tree being the
        anchor's)."""
        cases = (("this entry's", "missing", lambda: self.queue(record={})),
                 ("the anchor's", "missing", None),
                 ("switches", "switches changed since run 100 (CI_HRX_REST)",
                  lambda: self.queue(record=scope_record("merge_group", switches={"CI_HRX_REST": "always"}))))
        data, outputs, log = cases[0][2]()
        self.assertEqual(self.carried(outputs), set())
        self.assertEqual(outputs["reuse-run"], "100")
        self.assertIn("this entry's selection record (the NPU scope's report) is missing", log)
        data, outputs, log = cases[2][2]()
        self.assertEqual(self.carried(outputs), set())
        self.assertIn(cases[2][1], log)
        self.api.artifacts_by_run["100"] = [a for a in self.api.artifacts_by_run["100"]
                                            if a["name"] != pc.SCOPE_ARTIFACT]
        data, outputs, log = self.queue()
        self.assertEqual(self.carried(outputs), set())
        self.assertIn("run 100's selection record (the NPU scope's report) is missing", log)

    def test_a_test_models_line_that_differs(self):
        self.entry_record = scope_record("merge_group", **SCOPED, **{"test-models-list": "qwen3:0.6b",
                                                                    "test-models": "qwen3:0.6b"})
        data, outputs, _ = self.queue()
        self.assertEqual(self.carried(outputs), set())
        self.assertIn("its test-models-list (qwen3:0.6b) is not one the run's (none) holds",
                      data["parts"]["lin-xrt-chat"]["why"])

    def test_the_packages(self):
        """Not when an artifact expires within a day, a build did not pass,
        or the entry smoke-tests its MSI; the parts carry all the same."""
        self.api.artifacts_by_run["100"] = [a for a in self.api.artifacts_by_run["100"]
                                            if not a["name"].startswith(("portable", "HRX-", "fastflowlm-"))]
        self.packages(100, self.merge, days=0.5)
        data, outputs, _ = self.queue()
        self.assertEqual((outputs["reuse-run"], outputs["reuse-sha"]), ("", ""))
        self.assertIn("expires within", data["reuse_why"])
        self.assertIn("lin-xrt-chat", self.carried(outputs))
        for msi in ("true", ""):
            data, outputs, _ = self.queue(msi=msi)
            self.assertIn("smoke-tests its MSI", data["reuse_why"])
        # A change that builds models-from-source: their model-extension
        # builds take this run's own portable packages ("Find main's
        # packages" has the same rule); no answer counts as one.
        for source in ("true", ""):
            data, outputs, _ = self.queue(source=source)
            self.assertEqual(outputs["reuse-run"], "")
            self.assertIn("builds models-from-source (source not false)", data["reuse_why"])
            self.assertIn("lin-xrt-chat", self.carried(outputs))
        self.api.jobs_by_run["100"] = [dict(j, conclusion="failure") if j["name"] == BUILDS[2] else j
                                       for j in self.api.jobs_by_run["100"]]
        self.api.jobs_by_run["100"] = [j for j in self.api.jobs_by_run["100"]]
        self.packages(100, self.merge)
        data, outputs, _ = self.queue()
        self.assertIn("Windows XRT / build job did not pass", data["reuse_why"])

    def test_the_code_that_records_the_selections(self):
        self.api = FakeApi()
        self.repo.commit({".github/script/ci/npu_scope.py": b"# changed\n"}, "a scope change")
        self.merge = self.anchored(105, queue_anchor_jobs(), age=timedelta(hours=1))
        self.api.pulls[PR] = self.open_pull()
        sha, base = self.enqueue()
        data = self.assert_nothing("changes the code that records what a run tests (.github/script/ci/npu_scope.py)",
                                   sha=sha, base=base)
        self.assertEqual(data["verdict"], "no-carry")

    def test_its_own_queue_run_is_left_out(self):
        # This entry's own run (900), still running, is no queue run that
        # stops the carry; another one of the pull request is.
        self.queued(900, [], status="in_progress", created_at=stamp(NOW - timedelta(minutes=5)))
        self.assertEqual(self.queue()[0]["verdict"], "carry")
        self.queued(899, [], status="in_progress", created_at=stamp(NOW - timedelta(minutes=30)))
        self.assert_nothing("merge_group run 899 of pull request #7")

    def test_hipep_kinds_for_new_weights(self):
        """A change that gives models new weights carries HIPEP only on the
        anchor's own kinds (which kind tests them moves with the kinds)."""
        self.anchor_record = scope_record(**{"hipep-models": "x-oga-hipep:9b"})
        self.api = FakeApi()
        self.merge = self.anchored(106, queue_anchor_jobs(hipep=("npu-runners", "stx-halo")), age=timedelta(hours=1))
        self.api.pulls[PR] = self.open_pull()
        rec = scope_record("merge_group", **SCOPED, **{"hipep-models": "x-oga-hipep:9b"})
        data, outputs, _ = self.queue(record=rec)
        self.assertNotIn("win-hipep", self.carried(outputs))
        self.assertIn("which kind tests them moved", data["parts"]["win-hipep"]["why"])
        _, outputs, _ = self.queue(record=rec, machines=BOTH_KINDS)
        self.assertIn("win-hipep", self.carried(outputs))

    def test_any_error_carries_nothing(self):
        self.api.raises = {"pr_runs": ds.SwapError("GitHub API x: HTTP 502")}
        data = self.assert_nothing("HTTP 502")
        self.assertEqual(data["verdict"], "error")


class QueueParts(unittest.TestCase):
    """push_carry.py's part split repeats build-and-test.yml's PART_RUNS
    (and run.py's): for every selection of one or two suites and all of
    them, with and without a panel, a Test models line and a staging, a
    part runs on a merge queue entry iff part_view sees one."""

    @classmethod
    def setUpClass(cls):
        cls.wf = tmq.read(WORKFLOW)
        sys.path.insert(0, str(HERE.parent))

    def test_every_selection(self):
        from npu_test.plan import PANELS
        from npu_test.suites import ORDER
        jobs = {"test-lin-xrt-portable": ("lin-xrt", "suites", "lin-xrt-suites"),
                "test-win-xrt": ("win-xrt", "suites", "win-xrt-suites"),
                "test-lin-hrx-portable": ("lin-hrx", "hrx-suites", None),
                "test-win-hrx": ("win-hrx", "hrx-suites", None)}
        for jid, (key, output, narrowed) in jobs.items():
            source = tmq.job(self.wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
            source = " ".join(l.strip() for l in source.splitlines()).strip()[3:-2]
            pool = [s for s in ORDER if output == "suites" or s not in ("api", "serving")]
            selections = [[s] for s in pool] + [[a, b] for i, a in enumerate(pool) for b in pool[i + 1:]] + [pool]
            for names in selections:
                for panel in ("", *PANELS):
                    for line in ("", "q:1"):
                        for staged in (False, True):
                            for through in ((False, True) if narrowed else (False,)):
                                suites = ",".join(names)
                                o = {**RECORD_OUTPUTS, output: suites, "panel": panel, "test-models-list": line,
                                     "test-models": line}
                                if through:
                                    o.update({output: "all", narrowed: suites})
                                sel = {"staged": "true", output: suites} if staged else {}
                                if staged:
                                    o[output] = "none"
                                for part in ("chat", "rest"):
                                    with self.subTest(job=jid, suites=suites, panel=panel, line=line,
                                                      staged=staged, through=through, part=part):
                                        ctx = tmq.context("merge_group", outputs=o)
                                        if staged:
                                            ctx["needs"]["devkit-stage"] = {"result": "success", "outputs": sel}
                                        ctx["matrix"] = {"part": part}
                                        want = tmq.text(tmq.evaluate(source, ctx)) == "true"
                                        self.assertEqual(pc.part_view(o, sel, f"{key}-{part}") is not None, want)

    def test_the_mirror_is_run_pys(self):
        from npu_test import run as npu_run
        self.assertEqual(pc.CHAT_PANEL_EXTRA, npu_run.CHAT_PANEL_EXTRA)
        self.assertEqual(pc.suite_names("all"), list(changes.SUITES))
        for names in (["chat", "api", "asr"], ["asr"], ["chat"], ["api", "decision"]):
            for panel in ("", "server"):
                for part in ("chat", "rest"):
                    self.assertEqual(pc.part_names(",".join(names), part, panel),
                                     npu_run.part_suites(names, part, panel))

    def test_a_subset(self):
        a = {"suites": ["chat", "api"], "families": "a,b", "one-model-families": "c", "kernel-models": "k:1",
             "required": "n:1", "api-modules": "m", "api-extra": "q:1", "families-only": "false",
             "asr-full": "true", "tier": "pr", "panel": ""}
        self.assertEqual(pc.view_held(dict(a), a), "")
        for change, ok in (({"suites": ["chat"]}, True), ({"suites": ["chat", "asr"]}, False),
                           ({"families": "a"}, True), ({"families": "a,z"}, False),
                           ({"one-model-families": "a"}, True), ({"one-model-families": "z"}, False),
                           ({"kernel-models": ""}, True), ({"required": "n:1,o:1"}, False),
                           ({"api-extra": ""}, True), ({"families-only": "true"}, True),
                           ({"asr-full": "false"}, True), ({"panel": "server"}, False), ({"tier": "full"}, False)):
            with self.subTest(change=change):
                self.assertEqual(pc.view_held({**a, **change}, a) == "", ok)
        self.assertNotEqual(pc.view_held({**a, "families-only": "false"}, {**a, "families-only": "true"}), "")
        self.assertNotEqual(pc.view_held({**a, "asr-full": "true"}, {**a, "asr-full": "false"}), "")

    def test_the_record_writers_hold_the_deciders(self):
        import npu_scope
        for path in (".github/script/ci/npu_scope.py", ".github/script/ci/changes.py", ".github/ci/manifest.yml",
                     ".github/actions/detect-changes/action.yml", ".github/script/ci/ci_select.py",
                     ".github/script/ci/platform_hunks.py", ".github/workflows/build-and-test.yml",
                     ".github/script/ci/devkit_stage.py"):
            with self.subTest(path=path):
                self.assertTrue(pc.RECORD_WRITERS.match(path))
                if npu_scope.DECIDERS.match(path):
                    self.assertTrue(pc.RECORD_WRITERS.match(path))
        self.assertIsNone(pc.RECORD_WRITERS.match("src/server/server.cpp"))
        self.assertEqual(pc.RECORD_SCHEMA, npu_scope.RECORD_SCHEMA)

    def test_the_record_is_the_scopes(self):
        """npu_scope.py writes the record push_carry.py reads: every output
        part_view reads is one of its outputs."""
        import npu_scope
        args = npu_scope.parser().parse_args(["--event", "merge_group", "--suites", "all", "--hrx-suites", "chat",
                                              "--panel", "server", "--hipep", "true", "--tier", "pr",
                                              "--mq-scope", "chat", "--hipep-only", "npu-runners"])
        record = npu_scope.selection_record(args, dict(npu_scope.OUTPUTS))
        self.assertEqual(set(record["outputs"]), set(RECORD_OUTPUTS))
        self.assertEqual((record["outputs"]["panel"], record["switches"]["CI_MQ_SCOPE"],
                          record["switches"]["FLM_HIPEP_MACHINES"]), ("server", "chat", "npu-runners"))
        self.assertIsNotNone(pc.read_record({"selection": record}))
        # Another schema reads as none: schema 1, before the opt-in (which
        # the merge queue's scope compares), and a newer one.
        for schema in (pc.RECORD_SCHEMA - 1, pc.RECORD_SCHEMA + 1):
            self.assertIsNone(pc.read_record({"selection": {**record, "schema": schema}}))
        self.assertIn("opt-in", record)


class QueueWorkflow(unittest.TestCase):
    """build-and-test.yml's wiring of the merge queue carry: the step, its
    outputs, the conditions that skip what it carries (on a merge queue
    entry alone), and summary's report of it."""

    @classmethod
    def setUpClass(cls):
        cls.wf = tmq.read(WORKFLOW)
        cls.changes = tmq.job(cls.wf, "changes")
        cls.step = tmq.step(cls.changes, "Queue carry")

    def test_when_an_entry_is_judged(self):
        cond = tmq.value(self.step, "if", 8)
        for event in tmq.EVENTS:
            for run in ("true", "false"):
                for npu in ("", "true", "false"):
                    for switch in (None, "", "on", "off", "OFF"):
                        with self.subTest(event=event, run=run, npu=npu, switch=switch):
                            ctx = tmq.context(event, variables={} if switch is None else {"CI_MQ_CARRY": switch})
                            ctx["steps"] = {"detect": {"outputs": {"run": run}}, "npu-judge": {"outputs": {"npu": npu}}}
                            self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)),
                                             event == "merge_group" and run == "true" and npu != "false"
                                             and (switch or "").lower() != "off")
        self.assertEqual(tmq.value(self.step, "continue-on-error", 8), "true")
        self.assertEqual(tmq.value(self.step, "timeout-minutes", 8), "3")
        self.assertIn("        id: mq-carry\n", self.step)
        order = re.findall(r"^      - name: (.*)$", self.changes, re.M)
        for before in ("Check the Test models line against the pull request's run", "NPU scope",
                       "Upload the NPU scope report", "Pick HIPEP machines"):
            self.assertLess(order.index(before), order.index("Queue carry"))
        self.assertEqual(order.index("Upload the queue carry's report"), order.index("Queue carry") + 1)
        self.assertLess(order.index("Queue carry"), order.index("Carried push"))
        self.assertNotIn("${{", self.step.split("        run: |\n", 1)[1])
        upload = tmq.step(self.changes, "Upload the queue carry's report")
        self.assertIn("          name: mq-carry\n", upload)
        self.assertIn("path: ${{ runner.temp }}/mq-carry/report.json", upload)
        self.assertEqual(tmq.value(upload, "continue-on-error", 8), "true")

    def test_its_arguments(self):
        script = self.step.split("        run: |\n", 1)[1]
        flags = re.findall(r"(--[a-z-]+)", script.split('push_carry.py" judge', 1)[1])
        argv = ["judge"] + [a for f in flags for a in ((f,) if f == "--github-output" else
                                                        (f, "merge_group") if f == "--event" else (f, "x"))]
        with mock.patch.object(pc, "judge_queue", return_value=pc.QueueReport("no-carry", ["x"])) as judge, \
                in_temp_dir(), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.devnull}):
            self.assertEqual(pc.main(argv), 0)
        env = set(re.findall(r"^          ([A-Z_]+):", self.step, re.M))
        used = set(re.findall(r"\$\{([A-Z_]+)[}/:]", script))
        self.assertEqual(sorted(used - env - {"RUNNER_TEMP", "GITHUB_WORKSPACE", "GITHUB_REPOSITORY", "GITHUB_SHA",
                                              "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_STEP_SUMMARY"}), [])
        self.assertEqual(sorted(env - used - {"GH_TOKEN"}), [])
        for line in ("ENTRY_BASE: ${{ github.event.merge_group.base_sha }}",
                     "QUEUE_REF: ${{ github.event.merge_group.head_ref }}",
                     "HIPEP_MACHINES: ${{ steps.hipep.outputs.machines }}", "MSI: ${{ steps.detect.outputs.msi }}",
                     "SOURCE: ${{ steps.detect.outputs.source }}"):
            self.assertIn(f"          {line}\n", self.step)
        self.assertIn('--scope-report "${RUNNER_TEMP}/npu-scope/report.json"', script)
        self.assertIn('--report "${RUNNER_TEMP}/mq-carry/report.json"', script)
        # The NPU scope writes the report it reads.
        self.assertIn('--report "${RUNNER_TEMP}/npu-scope/report.json"', tmq.step(self.changes, "NPU scope"))

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_it_runs_mains_copy(self):
        """origin/main's copy judges, never the entry's; a main whose copy
        has no merge queue carry carries nothing."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(tds.rmtree, tmp)
        repo = tds.Repo(tmp)
        stub = b"import sys\n# --queue-ref\nprint('judged by main:', ' '.join(sys.argv[1:5]))\n"
        script = "\n".join(l[10:] for l in self.step.split("        run: |\n", 1)[1].splitlines())
        for name, main, want in (("main has it", stub, "judged by main: judge --event merge_group --repository"),
                                 ("main lacks it", b"print('an older copy')\n", "has no merge queue carry")):
            with self.subTest(name):
                repo.commit({".github/script/ci/push_carry.py": main}, name)
                repo.git("push", "-q", "-f", "origin", "HEAD:main")
                repo.git("fetch", "-q", "origin")
                repo.commit({".github/script/ci/push_carry.py": b"raise SystemExit('the entry's copy ran')\n"},
                            "the entry")
                runner = tmp / f"runner-{name.replace(' ', '-')}"
                runner.mkdir()
                env = {"PATH": os.environ["PATH"], "HOME": str(runner), "RUNNER_TEMP": str(runner),
                       "GITHUB_WORKSPACE": str(repo.path), "GITHUB_REPOSITORY": "o/r", "GITHUB_SHA": "d" * 40,
                       "GITHUB_RUN_ID": "900", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": str(runner / "output"),
                       "GITHUB_STEP_SUMMARY": str(runner / "summary"), "ENTRY_BASE": "e" * 40,
                       "QUEUE_REF": "refs/heads/gh-readonly-queue/main/pr-7-" + "e" * 40, "HIPEP_MACHINES": "[]",
                       "MSI": "false", "GH_TOKEN": "token"}
                res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                                     cwd=repo.path, env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(want, res.stdout)
                self.assertNotIn("copy ran", res.stdout + res.stderr)

    def test_the_changes_outputs(self):
        outputs = self.changes.split("    outputs:\n", 1)[1].split("    steps:\n", 1)[0]
        for key in (*pc.QUEUE_PARTS, *pc.QUEUE_SINGLES, *pc.QUEUE_JOBS):
            self.assertIn(f"      mq-carried-{key}: ${{{{ steps.mq-carry.outputs.{key} }}}}\n", outputs)
        for name, key in (("mq-carry-anchor", "anchor"), ("mq-carry-pr", "pr")):
            self.assertIn(f"      {name}: ${{{{ steps.mq-carry.outputs.{key} }}}}\n", outputs)
        # reuse-run and reuse-sha: main's packages on a pull request (that
        # step runs on none other), the anchor's on an entry.
        for name, mine, theirs in (("reuse-run", "run-id", "reuse-run"), ("reuse-sha", "sha", "reuse-sha")):
            expr = tmq.value(self.changes, name, 6)
            for reuse, carry, want in (("1", "", "1"), ("", "2", "2"), ("", "", "")):
                ctx = tmq.context("merge_group")
                ctx["steps"] = {"reuse": {"outputs": {mine: reuse}}, "mq-carry": {"outputs": {theirs: carry}}}
                self.assertEqual(tmq.text(tmq.render(expr, ctx)), want, (name, reuse, carry))

    def test_a_carried_job_is_skipped_on_an_entry_alone(self):
        for key, jid in pc.QUEUE_JOBS.items():
            for event in tmq.EVENTS:
                for carried in ("", "true"):
                    with self.subTest(job=jid, event=event, carried=carried):
                        ctx = tmq.context(event, outputs={f"mq-carried-{key}": carried, "mq-tested": ""})
                        self.assertEqual(tmq.runs(self.wf, jid, ctx), not (event == "merge_group" and carried))
            with self.subTest(job=jid, why="another job's carry"):
                others = {f"mq-carried-{k}": "true" for k in pc.QUEUE_JOBS if k != key}
                self.assertTrue(tmq.runs(self.wf, jid, tmq.context("merge_group", outputs=others)))
        # The jobs with parts the queue never carries whole keep running.
        for jid in ("test-win-xrt", "test-win-hrx"):
            ctx = tmq.context("merge_group", outputs={f"mq-carried-{k}": "true" for k in pc.QUEUE_JOBS})
            self.assertTrue(tmq.runs(self.wf, jid, ctx))
            self.assertNotIn("mq-carried-win", tmq.value(tmq.job(self.wf, jid), "if", 4))

    def test_a_carried_part_runs_nothing(self):
        for key, (jid, _, part) in pc.QUEUE_PARTS.items():
            source = tmq.job(self.wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
            source = " ".join(l.strip() for l in source.splitlines()).strip()[3:-2]
            for event in tmq.EVENTS:
                for mine in ("chat", "rest"):
                    with self.subTest(part=key, event=event, matrix=mine):
                        ctx = tmq.context(event, outputs={f"mq-carried-{key}": "true", "suites": "all",
                                                          "hrx-suites": "chat,prefix_cache"})
                        ctx["matrix"] = {"part": mine}
                        want = not (event == "merge_group" and mine == part)
                        self.assertEqual(tmq.text(tmq.evaluate(source, ctx)), tmq.text(want))
        # Never a Windows chat part's.
        for jid in ("test-win-xrt", "test-win-hrx"):
            source = tmq.job(self.wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
            self.assertNotIn("-chat", source.replace("'chat'", ""))

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_summary_reports_it(self):
        summary = tmq.job(self.wf, "summary")
        block = tmq.step(summary, "Queue-carried entry")
        cond = tmq.value(block, "if", 8)
        for event in tmq.EVENTS:
            for anchor in ("", "100"):
                with self.subTest(event=event, anchor=anchor):
                    ctx = tmq.context(event, outputs={"mq-carry-anchor": anchor})
                    self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), event == "merge_group" and anchor == "100")
        self.assertNotIn("exit 1", block)
        script = "\n".join(l[10:] for l in block.split("        run: |\n", 1)[1].splitlines())
        ctx = tmq.context("merge_group", outputs={"mq-carry-anchor": "100", "mq-carried-lin-xrt-chat": "true",
                                                  "mq-carried-win-hipep": "true"})
        carried = tmq.text(tmq.render(tmq.value(block, "CARRIED", 10), ctx))
        for reuse, packages in (("100", True), ("", False)):
            with self.subTest(reuse=reuse), tmq.TempOutput() as out:
                env = dict(os.environ, ANCHOR="100", PR="7", REUSE_RUN=reuse, CARRIED=carried,
                           GITHUB_SERVER_URL="https://github.com", GITHUB_REPOSITORY=REPO,
                           GITHUB_STEP_SUMMARY=str(out))
                res = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("::notice title=Queue-carried entry::This merge queue entry holds the tree pull "
                              f"request #7's run 100 (https://github.com/{REPO}/actions/runs/100) tested",
                              res.stdout)
                self.assertIn("That run passed Test Linux XRT portable (chat), Test Windows HIPEP with the selection "
                              "this entry runs, so this entry skipped them", res.stdout)
                self.assertEqual("tested that run's packages" in res.stdout, packages)
        # The verdict's log names them, as a carried push's.
        verdict = tmq.step(summary, "Verdict")
        script = "\n".join(l[10:] for l in verdict.split("        run: |\n", 1)[1].splitlines())
        queue = tmq.text(tmq.render(tmq.value(verdict, "QUEUE_CARRIED", 10), ctx))
        self.assertTrue(queue.startswith("lin-xrt-chat=true lin-xrt-rest=no "), queue)
        with tmq.TempOutput() as out:
            env = dict(os.environ, CI_CHECKS="success", XRT="success skipped", HRX="success", QUEUE_ANCHOR="100",
                       QUEUE_CARRIED=queue, GITHUB_OUTPUT=str(out))
            res = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"Carried from run 100 (skipped, so passed here): {queue}", res.stdout)
            self.assertEqual(out.read_text(encoding="utf-8"), "xrt=true\nhrx=true\n")

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_mains_packages_checks_the_anchors(self):
        """An entry that tested its pull request's run's packages is checked
        as a pull request that tested main's: a build that ran, or a test
        job that should have run and was skipped, fails it; a job it carried
        whole was skipped by its if:, and passes. Without reuse, an entry
        is not checked."""
        step = tmq.step(tmq.job(self.wf, "summary"), "Main's packages")
        script = "\n".join(l[10:] for l in step.split("        run: |\n", 1)[1].splitlines())
        ctx = tmq.context("merge_group", outputs={"mq-carried-lin-xrt": "true", "mq-carry-pr": "7"})
        carried = tmq.text(tmq.render(tmq.value(step, "CARRIED_JOBS", 10), ctx))
        self.assertEqual(carried, "test-lin-xrt-portable=true test-lin-hrx-portable= test-win-hipep=")
        builds = ("build-lin-xrt-portable=skipped build-lin-hrx-portable=skipped build-win-xrt=skipped "
                  "build-win-hrx=skipped")
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        for name, reuse, lin, lhrx, rc, needle in (
                ("carried whole", "100", "skipped", "success", 0, "Tested the packages of pull request #7's run"),
                ("a job that should have run", "100", "skipped", "skipped", 1,
                 "test-lin-hrx-portable was skipped, though it was to test the packages of pull request #7's run"),
                ("a build that ran", "100", "skipped", "success", 1,
                 "build-win-hrx ran (success) though the packages of pull request #7's run were reused"),
                ("no reuse", "", "skipped", "skipped", 0, "")):
            with self.subTest(name):
                builds = ("build-lin-xrt-portable=skipped build-lin-hrx-portable=skipped build-win-xrt=skipped "
                          f"build-win-hrx={'success' if name == 'a build that ran' else 'skipped'}")
                tests = (f"LXRT:test-lin-xrt-portable={lin} WXRT:test-win-xrt=success LHRX:test-lin-hrx-portable={lhrx} "
                         "WHRX:test-win-hrx=success HIPEP:test-win-hipep=success")
                env = {"PATH": os.environ["PATH"], "EVENT": "merge_group", "CI_ONLY": "false", "BUILD": "true",
                       "REUSE_RUN": reuse, "REUSE_SHA": "a" * 40, "GATE_OPEN": "true", "XRT_TESTS": "true",
                       "HRX_TESTS": "true", "WIN_XRT_TESTS": "true", "WIN_HRX_TESTS": "true", "HIPEP_TESTS": "true",
                       "BUILDS": builds, "TESTS": tests, "CARRIED_JOBS": carried, "CARRY_PR": "7",
                       "GITHUB_STEP_SUMMARY": str(tmp / "s.md"), "GITHUB_SERVER_URL": "https://github.com",
                       "GITHUB_REPOSITORY": REPO}
                res = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], env=env,
                                     capture_output=True, text=True)
                self.assertEqual(res.returncode, rc, res.stdout + res.stderr)
                self.assertIn(needle, res.stdout)
                if not reuse:
                    self.assertEqual(res.stdout, "")

    def test_the_switch(self):
        data = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST).data
        s = data["switches"]["CI_MQ_CARRY"]
        self.assertEqual((s["values"], s["default"], s["legacy"], s["observe_until"], s["delete_by"]),
                         (["off", "on"], "on", "off", None, None))
        self.assertIn("Roll back (off) after a later failure of a carried part whose first bad commit is a carried "
                      "entry, or after a reuse error", s["note"])
        self.assertEqual(self.wf.count("vars.CI_MQ_CARRY"), 1)


class Reports(unittest.TestCase):
    """What the reports say, as the harness writes them."""

    def test_the_harness_writes_what_this_reads(self):
        sys.path.insert(0, str(HERE.parent))
        from npu_test import harness  # noqa: E402
        self.assertEqual((harness.PASS, harness.FAIL, harness.WARN, harness.SKIP), ("pass", "fail", "warn", "skip"))
        self.assertEqual(set(pc.HAMMERED) | set(pc.RAN), {harness.PASS, harness.FAIL, harness.WARN})
        fields = set(harness.Result.__dataclass_fields__)
        self.assertLessEqual({"suite", "case", "status", "model", "detail"}, fields)
        self.assertIn('"results": [asdict(r) for r in self.results]', (HERE.parent / "npu_test/harness.py").read_text(
            encoding="utf-8"))

    def test_the_pressure_suites_own_windows_skip(self):
        """The skip the pressure suite records with --pressure-hammer off
        (suites/pressure.py hammer_skipped: Build and Test's Windows chat
        parts on a pull request and a push), in the results.json the harness
        writes, is what the net reads as one, and a Linux hammer as a
        hammer: the suite's own reports, not a fixture of their text."""
        import test_pressure_suite as tps
        model = tps.E2B
        read = {}
        for label, os_name, hammer in (("windows-xrt-chat", "windows", False),
                                       ("linux-xrt-portable-chat", "linux", True)):
            run = tps.ChatRun(self, tps.line([model], pressure_hammer=hammer), label=label, os_name=os_name)
            run.run()
            report = run.ctx.write_report(["pressure"], 1.0).read_text(encoding="utf-8")
            read[label] = pc.results_of(json.loads(report))
        self.assertEqual((pc.hammer_skipped(read["windows-xrt-chat"]), pc.hammered(read["windows-xrt-chat"])),
                         ([model], []))
        self.assertEqual((pc.hammer_skipped(read["linux-xrt-portable-chat"]),
                          pc.hammered(read["linux-xrt-portable-chat"])), ([], [model]))

    def test_the_labels_are_the_workflows(self):
        wf = tmq.read(WORKFLOW)
        for label in pc.LINUX_CHAT + pc.WINDOWS_CHAT + (pc.LINUX_XRT_REST,):
            with self.subTest(label=label):
                self.assertRegex(wf, rf"label: \$\{{\{{ matrix\.part == 'chat' && '[a-z-]+' \|\| '[a-z-]+' \}}\}}")
                self.assertIn(f"'{label}'", wf)
        self.assertIn("name: npu-test-${{ inputs.label }}",
                      (REPO_ROOT / ".github/actions/npu-test/action.yml").read_text(encoding="utf-8"))

    def test_the_weekly_title_is_ci_alerts(self):
        self.assertEqual(pc.WEEKLY_TITLE, ci_alert.WEEKLY_TITLE)

    def test_hammers_and_api_models(self):
        results = (hammers("a:1") + hammers("b:1", status="fail") + hammers("c:1", status="warn")
                   + hammers("d:1", status="skip", detail=pc.WINDOWS_HAMMER_SKIP + ": on Linux")
                   + hammers("e:1", status="skip", detail="other") + apis("f:1")
                   + [result("api", "test_x.y", "g:1", "skip")])
        self.assertEqual(pc.hammered(results), ["a:1", "b:1"])
        self.assertEqual(pc.hammer_skipped(results), ["d:1"])
        self.assertEqual(pc.api_models(results), ["f:1"])
        self.assertEqual(pc.tested_models(results), ["a:1", "b:1", "c:1", "d:1", "e:1", "f:1"])
        self.assertEqual(pc.results_of({"results": [result("chat", "x", "ok:1"), result("chat", "x", "no\nway"),
                                                    "junk", {"model": None}]}), [result("chat", "x", "ok:1")])
        self.assertEqual(pc.results_of([]), [])

    def test_the_nightly_api_models_are_the_plans(self):
        sys.path.insert(0, str(HERE.parent))
        from npu_test import plan  # noqa: E402
        self.assertEqual(pc.nightly_api_models(), set(plan.SUITE_MODELS["api"]["full"]))


# ── the notice ───────────────────────────────────────────────────────────────

class Notice(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.write("linux-xrt-portable-chat", hammers("a:1") + [result("chat", "two-turns", "b:1")])
        self.write("linux-xrt-portable", apis("c:1", "a:1"))
        self.write("linux-hrx-portable-chat", hammers("e:1"))
        self.write("windows-hrx-chat", hammers("e:1"))

    def write(self, label: str, results: list) -> None:
        path = self.tmp / "reports" / f"npu-test-{label}" / "results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"label": label, "results": results}), encoding="utf-8")

    def notice(self, *flags: str) -> tuple[str, str]:
        summary = self.tmp / "summary"
        summary.write_text("", encoding="utf-8")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            code = pc.main(["notice", "--reports", str(self.tmp / "reports"), "--repository", REPO,
                            "--server-url", "https://github.com", "--sha", "d" * 40, "--anchor", "100",
                            "--pr", str(PR), *flags, "--summary", str(summary)])
        self.assertEqual(code, 0)
        return log.getvalue(), summary.read_text(encoding="utf-8")

    def test_the_notice(self):
        log, summary = self.notice("--xrt", "true", "--hrx", "true", "--hipep", "", "--source", "")
        notices = [l for l in log.splitlines() if l.startswith("::notice title=Carried push::")]
        self.assertEqual(len(notices), 1, log)
        msg = notices[0].split("::", 2)[2]
        self.assertEqual(summary, f"> [!NOTE]\n> {msg}\n")
        self.assertIn(f"The merge queue did not test {'d' * 40}, the merge of pull request #{PR}, and it holds the "
                      "tree that pull request's run 100 (https://github.com/o/r/actions/runs/100) tested", msg)
        self.assertIn("That run passed Test Windows XRT and Test Windows HRX, so this push skipped them", msg)
        self.assertIn("Left to the nightly: the Windows runs of the 4 model(s) this push tested on Linux "
                      "(a:1, b:1, c:1, e:1).", msg)
        # e:1 was hammered on Windows HRX, which this push ran.
        self.assertIn("The nightly net's candidates from this push (it takes up to 6 and 2 from the pushes since the "
                      "last nightly, one model of a family before a second, the newest push first and those this "
                      "pull request's run tested on Windows last, less the nightly's own api models): the api core "
                      "cases on Windows XRT of c:1, a:1 and the Windows pressure hammer of a:1.", msg)
        self.assertTrue(msg.endswith("Re-run all jobs runs the skipped jobs on this push."))

    def test_hipep_alone(self):
        log, _ = self.notice("--hipep", "true")
        self.assertIn("That run passed Test Windows HIPEP, so this push skipped it", log)
        self.assertNotIn("Left to the nightly", log)

    def test_no_notice_for_bad_inputs(self):
        for flags in (("--xrt", "true", "--anchor", "x"), ("--xrt", "", "--hrx", "")):
            with self.subTest(flags=flags):
                log, summary = self.notice(*flags)
                self.assertIn("::warning::carried push: no notice: ", log)
                self.assertNotIn("::notice", log)
                self.assertEqual(summary, "")


# ── the API ──────────────────────────────────────────────────────────────────

class RealApi(unittest.TestCase):
    """What push_carry.Api asks of GitHub, and that it asks once."""

    def test_its_requests(self):
        asked = []

        def answer(self, path, params=None):
            asked.append((path, dict(params or {})))
            if path.endswith("/pulls"):
                return [{"number": 1}]
            return {"workflow_runs": [{"id": 1}], "jobs": [], "artifacts": []}

        with mock.patch.object(ds.Api, "_get", answer):
            api = pc.Api(REPO, "token")
            self.assertEqual(api.commit_pulls("a" * 40), [{"number": 1}])
            self.assertEqual(api.workflow_runs({"event": "push", "branch": "main"}, 10), [{"id": 1}])
            api.jobs("7")
            api.jobs("7")
            api.commit_pulls("a" * 40)
        self.assertEqual(asked, [
            (f"commits/{'a' * 40}/pulls", {"per_page": 100}),
            (f"actions/workflows/{cv.WORKFLOW}/runs", {"event": "push", "branch": "main", "per_page": 100, "page": 1}),
            ("actions/runs/7/jobs", {"filter": "latest", "per_page": ds.JOBS_PER_PAGE, "page": 1})])

    def test_an_unexpected_answer(self):
        with mock.patch.object(ds.Api, "_get", lambda self, path, params=None: {"message": "x"}):
            with self.assertRaisesRegex(ds.SwapError, "unexpected answer"):
                pc.Api(REPO, "token").commit_pulls("a" * 40)

    def test_downloads_once(self):
        got = []

        def download(self, artifact_id, dest, limit):
            got.append(artifact_id)
            Path(dest).write_bytes(b"zip")

        with mock.patch.object(ds.Api, "download_artifact", download), tempfile.TemporaryDirectory() as tmp:
            api = pc.Api(REPO, "token")
            api.download_artifact(3, Path(tmp) / "a", 10)
            api.download_artifact(3, Path(tmp) / "b", 10)
            self.assertEqual((Path(tmp) / "b").read_bytes(), b"zip")
        self.assertEqual(got, [3])

    def test_out_of_time(self):
        with mock.patch.object(ds.Api, "_get", lambda self, path, params=None: []):
            api = pc.Api(REPO, "token", deadline=time.monotonic() - 1)
            with self.assertRaisesRegex(ds.SwapError, "out of time before GitHub API commits/"):
                api.commit_pulls("a" * 40)


# ── the workflow ─────────────────────────────────────────────────────────────

KEYS = {"test-win-xrt": "xrt", "test-win-hrx": "hrx", "test-win-hipep": "hipep", "test-win-source": "source"}
LINUX_NPU = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-lin-source-portable",
             "test-lin-extension-xrt", "test-lin-extension-hrx")


def step_with(block: str, key: str) -> str:
    """The expression of a `key: ${{ ... }}` line of a job (the first)."""
    return re.search(rf"^ +{re.escape(key)}: (\$\{{\{{.*\}}\}})$", block, re.M).group(1)


class Workflow(unittest.TestCase):
    """build-and-test.yml's wiring of the carried push and the nightly net."""

    @classmethod
    def setUpClass(cls):
        cls.wf = tmq.read(WORKFLOW)
        cls.changes = tmq.job(cls.wf, "changes")
        cls.carry = tmq.step(cls.changes, "Carried push")
        cls.net = tmq.step(cls.changes, "Nightly net")

    def test_the_jobs_are_the_workflows(self):
        for key, (jid, names) in pc.WINDOWS_JOBS.items():
            with self.subTest(job=jid):
                self.assertEqual(KEYS[jid], key)
                template = tmq.value(tmq.job(self.wf, jid), "name", 4)
                shown = {template.replace("${{ matrix.part == 'chat' && ' (chat)' || '' }}", part)
                         for part in ("", " (chat)")} if "matrix.part" in template else {template}
                if key == "hipep":
                    self.assertEqual(template, pc.HIPEP_JOB.format("${{ matrix.id }}"))
                else:
                    self.assertEqual(shown, set(names))
                    self.assertIn(pc.TEST_STEP, [m for m in re.findall(r"^      - name: (.*)$", tmq.job(self.wf, jid),
                                                                       re.M)])
        # devkit_swap's Windows test jobs (TEST_JOBS and their parts) are these.
        windows = {n for k, n in ds.TEST_JOBS.items() if k[0] == "windows"}
        windows |= {p for k, parts in ds.TEST_JOB_PARTS.items() if k[0] == "windows" for p in parts}
        self.assertEqual(windows, set(pc.WINDOWS_JOBS["xrt"][1] + pc.WINDOWS_JOBS["hrx"][1]))

    def test_a_carried_push_skips_each_carried_job_alone(self):
        for jid, key in KEYS.items():
            for carried in ("", "true"):
                with self.subTest(job=jid, carried=carried):
                    ctx = tmq.context("push", outputs={f"win-carried-{key}": carried})
                    self.assertEqual(tmq.runs(self.wf, jid, ctx), carried != "true")
            with self.subTest(job=jid, why="another job's carry"):
                others = {f"win-carried-{k}": "true" for k in KEYS.values() if k != key}
                self.assertTrue(tmq.runs(self.wf, jid, tmq.context("push", outputs=others)))
            for event in ("pull_request", "merge_group", "schedule", "workflow_dispatch", "push-tag"):
                with self.subTest(job=jid, event=event):
                    # changes sets it on a push to main alone; a tag (a release) never skips.
                    ctx = tmq.context(event, outputs={f"win-carried-{key}": "true"})
                    self.assertTrue(tmq.runs(self.wf, jid, ctx))
        for jid in LINUX_NPU + ("test-win-extension-xrt", "test-win-extension-hrx", "install-win-msi"):
            with self.subTest(job=jid):
                self.assertNotIn("win-carried", tmq.job(self.wf, jid))
                ctx = tmq.context("push", outputs={f"win-carried-{k}": "true" for k in KEYS.values()})
                self.assertTrue(tmq.runs(self.wf, jid, dict(ctx, needs={**ctx["needs"], "changes": {
                    "result": "success", "outputs": {**ctx["needs"]["changes"]["outputs"],
                                                     "install-tests": "true"}}})))

    def test_the_changes_outputs(self):
        outputs = self.changes.split("    outputs:\n", 1)[1].split("    steps:\n", 1)[0]
        for name, source in (("win-carried-xrt", "xrt"), ("win-carried-hrx", "hrx"),
                             ("win-carried-hipep", "hipep"), ("win-carried-source", "source"),
                             ("win-carry-anchor", "anchor"), ("win-carry-pr", "pr")):
            self.assertIn(f"      {name}: ${{{{ steps.win-carry.outputs.{source} }}}}\n", outputs)
        for name in ("pressure-first", "api-extra-core"):
            self.assertIn(f"      nightly-{name}: ${{{{ steps.nightly-net.outputs.{name} }}}}\n", outputs)
        self.assertEqual(tmq.permissions(self.changes, 4), {"contents": "read", "actions": "read",
                                                            "pull-requests": "read", "issues": "read"})

    def test_when_the_push_is_judged(self):
        cond = tmq.value(self.carry, "if", 8)
        for event in tmq.EVENTS:
            for bypass in ("", "true"):
                for switch in (None, "", "on", "off", "true"):
                    for run in ("true", "false"):
                        with self.subTest(event=event, bypass=bypass, switch=switch, run=run):
                            ctx = tmq.context(event, variables={} if switch is None else {"CI_PUSH_WIN_CARRY": switch})
                            ctx["steps"] = {"provenance": {"outputs": {"bypass": bypass}},
                                            "detect": {"outputs": {"run": run}}}
                            self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), event == "push" and bypass == "true"
                                             and run == "true" and switch != "off")
        # It never fails the job, and gives up before its time limit does.
        self.assertEqual(tmq.value(self.carry, "continue-on-error", 8), "true")
        self.assertEqual(tmq.value(self.carry, "timeout-minutes", 8), "3")
        self.assertLess(pc.JUDGE_SECONDS, 3 * 60)
        self.assertIn("        id: win-carry\n", self.carry)
        # After provenance and the HIPEP machines, whose outputs it reads.
        order = re.findall(r"^      - name: (.*)$", self.changes, re.M)
        self.assertLess(order.index("Pick HIPEP machines"), order.index("Carried push"))
        self.assertLess(order.index("Merge queue provenance"), order.index("Carried push"))
        for line in ("BEFORE: ${{ github.event.before }}", "SUITES: ${{ steps.detect.outputs.suites }}",
                     # A job the NPU scope skips on the push is not the
                     # push's to run, nor so to carry, and the HRX suites
                     # are the push's own, the scope's narrower ones too
                     # (test_npu_scope.py Workflow evaluates these).
                     "HRX_SUITES: ${{ steps.scope.outputs.win-hrx-runs != 'false' && (steps.scope.outputs.hrx-suites "
                     "|| steps.detect.outputs.hrx-suites) || '' }}",
                     "SOURCE: ${{ steps.scope.outputs.source-tests == 'false' && 'false' || steps.detect.outputs.source }}",
                     "HIPEP: ${{ steps.detect.outputs.hipep }}",
                     "HIPEP_MACHINES: ${{ steps.hipep.outputs.machines }}",
                     "NEW_MODELS: ${{ steps.detect.outputs.new-models }}", "GH_TOKEN: ${{ github.token }}"):
            self.assertIn(f"          {line}\n", self.carry)
        # No expression reaches the script itself.
        self.assertNotIn("${{", self.carry.split("        run: |\n", 1)[1])

    def test_its_arguments(self):
        script = self.carry.split("        run: |\n", 1)[1]
        flags = re.findall(r"(--[a-z-]+)", script.split("push_carry.py\" judge", 1)[1])
        argv = ["judge"] + [a for f in flags for a in ((f,) if f == "--github-output" else (f, "x"))]
        with mock.patch.object(pc, "judge", return_value=pc.Report("no-carry", ["x"])), in_temp_dir(), \
                contextlib.redirect_stdout(io.StringIO()), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.devnull}):
            self.assertEqual(pc.main(argv), 0)
        env = set(re.findall(r"^          ([A-Z_]+):", self.carry, re.M))
        used = set(re.findall(r"\$\{([A-Z_]+)[}/:]", script))
        self.assertEqual(sorted(used - env - {"RUNNER_TEMP", "GITHUB_WORKSPACE", "GITHUB_REPOSITORY", "GITHUB_SHA",
                                              "GITHUB_RUN_ATTEMPT", "GITHUB_STEP_SUMMARY"}), [])
        self.assertEqual(sorted(env - used - {"GH_TOKEN"}), [])

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_it_runs_mains_copy_before_the_push(self):
        # In a clone whose own copy would fail: main before the push judges,
        # and without one (or no main before) nothing does.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(tds.rmtree, tmp)
        repo = tds.Repo(tmp)
        stub = b"import sys\nprint('judged by main before the push:', ' '.join(sys.argv[1:4]))\n"
        without = repo.commit({"README.md": b"x\n"}, "no script")
        with_it = repo.commit({".github/script/ci/push_carry.py": stub}, "the script")
        repo.commit({".github/script/ci/push_carry.py": b"raise SystemExit('the pushed copy ran')\n"}, "pushed")
        script = "\n".join(l[10:] for l in self.carry.split("        run: |\n", 1)[1].splitlines())
        for name, before, want in (("main had it", with_it, "judged by main before the push: judge --repository o/r"),
                                   ("main lacked it", without, "has no .github/script/ci/push_carry.py to judge"),
                                   ("no main before", "0" * 40, "has no .github/script/ci/push_carry.py to judge")):
            with self.subTest(name):
                runner = tmp / f"runner-{name.replace(' ', '-')}"
                runner.mkdir()
                env = {"PATH": os.environ["PATH"], "HOME": str(runner), "RUNNER_TEMP": str(runner),
                       "GITHUB_WORKSPACE": str(repo.path), "GITHUB_REPOSITORY": REPO, "GITHUB_SHA": "d" * 40,
                       "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": str(runner / "output"),
                       "GITHUB_STEP_SUMMARY": str(runner / "summary"), "BEFORE": before, "SUITES": "all",
                       "HRX_SUITES": "chat", "SOURCE": "false", "HIPEP": "false", "HIPEP_MACHINES": "[]",
                       "NEW_MODELS": "", "GH_TOKEN": "token"}
                res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                                     cwd=repo.path, env=env, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(want, res.stdout)
                self.assertNotIn("the pushed copy ran", res.stdout + res.stderr)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_it_fetches_no_prebuilt_binary(self):
        # In the changes job's clone (blob:none, a sparse checkout without
        # src/lib and src/xclbins), the step fetches main's scripts before the
        # push and none of the binaries the checkout left out.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(tds.rmtree, tmp)
        origin, clone, hooks = tmp / "origin", tmp / "clone", tmp / "hooks"
        hooks.mkdir()
        git = git_in(origin, hooks)
        (origin / ".github/script/ci").mkdir(parents=True)
        (origin / ".github/script/ci/push_carry.py").write_text("print('main before the push judged')\n")
        (origin / "src/lib/xrt").mkdir(parents=True)
        (origin / "src/lib/xrt/engine_npu.dll").write_bytes(b"\0engine\n" * 4096)
        git("init", "-q", "-b", "main")
        git("config", "uploadpack.allowFilter", "true")
        git("config", "uploadpack.allowAnySHA1InWant", "true")
        git("add", "-A")
        git("commit", "-q", "-m", "before")
        before = git("rev-parse", "HEAD")
        (origin / ".github/script/ci/push_carry.py").write_text("raise SystemExit('the pushed copy ran')\n")
        git("commit", "-q", "-am", "the push")
        script = git("rev-parse", f"{before}:.github/script/ci/push_carry.py")
        binary = git("rev-parse", f"{before}:src/lib/xrt/engine_npu.dll")
        git("-c", "protocol.file.allow=always", "clone", "-q", "--filter=blob:none", "--no-checkout",
            origin.as_uri(), str(clone))
        git = git_in(clone, hooks)
        git("config", "protocol.file.allow", "always")
        git("config", "core.sparseCheckout", "true")
        (clone / ".git/info/sparse-checkout").write_text("/*\n!/src/lib/\n!/src/xclbins/\n")
        git("checkout", "-q", "--force", "-B", "main", "refs/remotes/origin/main")

        def missing() -> set:
            listed = git("rev-list", "--objects", "--missing=print", before).splitlines()
            return {line[1:] for line in listed if line.startswith("?")}

        self.assertEqual(missing(), {script, binary})
        runner = tmp / "runner"
        runner.mkdir()
        body = "\n".join(l[10:] for l in self.carry.split("        run: |\n", 1)[1].splitlines())
        env = {"PATH": os.environ["PATH"], "HOME": str(runner), "RUNNER_TEMP": str(runner),
               "GITHUB_WORKSPACE": str(clone), "GITHUB_REPOSITORY": REPO, "GITHUB_SHA": "d" * 40,
               "GITHUB_RUN_ATTEMPT": "1", "GITHUB_OUTPUT": str(runner / "output"),
               "GITHUB_STEP_SUMMARY": str(runner / "summary"), "BEFORE": before, "SUITES": "all",
               "HRX_SUITES": "chat", "SOURCE": "false", "HIPEP": "false", "HIPEP_MACHINES": "[]", "NEW_MODELS": "",
               "GH_TOKEN": "token"}
        res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", body], cwd=clone, env=env,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("main before the push judged", res.stdout)
        self.assertEqual(missing(), {binary})

    def test_the_report_upload(self):
        upload = tmq.step(self.changes, "Upload the carried push's report")
        self.assertEqual(tmq.value(upload, "continue-on-error", 8), "true")
        self.assertIn(f"          name: {pc.REPORT_ARTIFACT}\n", upload)
        self.assertIn("          path: ${{ runner.temp }}/win-carry/report.json\n", upload)
        self.assertIn('--report "${RUNNER_TEMP}/win-carry/report.json"', self.carry)
        self.assertEqual(pc.REPORT_FILE, "report.json")
        self.assertFalse(pc.REPORT_ARTIFACT.startswith("npu-test-"))
        cond = tmq.value(upload, "if", 8)
        for outcome, want in (("success", True), ("failure", True), ("skipped", False)):
            ctx = tmq.context("push")
            ctx["steps"] = {"win-carry": {"outcome": outcome}}
            self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), want)

    def test_the_nightly_net_step(self):
        cond = tmq.value(self.net, "if", 8)
        for event in tmq.EVENTS:
            for weekly in ("false", "true"):
                with self.subTest(event=event, weekly=weekly):
                    ctx = tmq.context(event)
                    ctx["steps"] = {"packaging": {"outputs": {"weekly": weekly}}}
                    self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), event == "schedule" and weekly == "false")
        self.assertEqual(tmq.value(self.net, "continue-on-error", 8), "true")
        self.assertEqual(tmq.value(self.net, "timeout-minutes", 8), "5")
        self.assertLess(pc.NIGHTLY_SECONDS + 30, 5 * 60)
        self.assertIn("        id: nightly-net\n", self.net)
        flags = re.findall(r"(--[a-z-]+)", self.net.split("push_carry.py nightly", 1)[1])
        argv = ["nightly"] + [a for f in flags for a in ((f,) if f == "--github-output" else (f, "x"))]
        with in_temp_dir(), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": os.devnull}):
            self.assertEqual(pc.main(argv), 0)

    def test_the_nightly_nets_models_reach_the_windows_jobs(self):
        outputs = {"nightly-pressure-first": "a:1,b:2", "nightly-api-extra-core": "c:3"}
        for jid, keys in (("test-win-xrt", ("pressure-first", "api-extra-core")),
                          ("test-win-hrx", ("pressure-first",))):
            block = tmq.job(self.wf, jid)
            for event in tmq.EVENTS:
                for part in ("chat", "rest"):
                    ctx = tmq.context(event, outputs=outputs)
                    ctx["matrix"] = {"part": part}
                    for key in keys:
                        with self.subTest(job=jid, event=event, part=part, key=key):
                            want = (outputs[f"nightly-{key}"] if event == "schedule"
                                    and part == ("chat" if key == "pressure-first" else "rest") else "")
                            self.assertEqual(tmq.text(tmq.evaluate(step_with(block, key), ctx)), want)
            if "api-extra-core" not in keys:
                self.assertNotIn("api-extra-core", block)
        for jid in LINUX_NPU + ("test-win-hipep", "test-win-source"):
            self.assertNotIn("pressure-first", tmq.job(self.wf, jid))

    def test_the_summary_notice(self):
        summary = tmq.job(self.wf, "summary")
        block = tmq.step(summary, "Carried push")
        cond = tmq.value(block, "if", 8)
        for event in tmq.EVENTS:
            for anchor in ("", "100"):
                with self.subTest(event=event, anchor=anchor):
                    ctx = tmq.context(event, outputs={"win-carry-anchor": anchor})
                    self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), event == "push" and anchor == "100")
        ctx = tmq.context("push", outputs={"win-carry-anchor": "100"})
        ctx["needs"]["changes"]["result"] = "failure"
        self.assertFalse(tmq.truthy(tmq.evaluate(cond, ctx)))
        order = re.findall(r"^      - name: (.*)$", summary, re.M)
        self.assertLess(order.index("Download reports"), order.index("Carried push"))
        command = " ".join(l.strip() for l in block.split("        run: >-\n", 1)[1].splitlines())
        self.assertTrue(command.startswith("python3 .github/script/ci/push_carry.py notice --reports reports "))
        self.assertTrue(command.endswith(" || true"))
        env = set(re.findall(r"^          ([A-Z_]+):", block, re.M))
        self.assertEqual(env, set(re.findall(r"\$\{([A-Z_]+)\}", command)) - {"GITHUB_SHA", "GITHUB_STEP_SUMMARY"})
        flags = re.findall(r"(--[a-z-]+)", command)
        argv = ["notice"] + [a for f in flags for a in (f, "x")]
        with in_temp_dir(), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pc.main(argv), 0)

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_verdict_passes_a_carried_job(self):
        block = tmq.step(tmq.job(self.wf, "summary"), "Verdict")
        script = "\n".join(l[10:] for l in block.split("        run: |\n", 1)[1].splitlines())
        with tmq.TempOutput() as out:
            env = dict(os.environ, CI_CHECKS="success", XRT="success skipped", HRX="success skipped",
                       ANCHOR="100", CARRIED="test-win-xrt=true test-win-hrx=true", GITHUB_OUTPUT=str(out))
            res = subprocess.run(["bash", "-e", "-c", script], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Carried from run 100 (skipped, so passed here): test-win-xrt=true test-win-hrx=true",
                          res.stdout)
            self.assertEqual(out.read_text(encoding="utf-8"), "xrt=true\nhrx=true\n")
        ctx = tmq.context("push", outputs={"win-carry-anchor": "100", "win-carried-xrt": "true"})
        self.assertEqual(tmq.text(tmq.render(tmq.value(block, "CARRIED", 10), ctx)),
                         "test-win-xrt=true test-win-hrx=no test-win-hipep=no test-win-source=no")

    def test_the_switch(self):
        data = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST).data
        s = data["switches"]["CI_PUSH_WIN_CARRY"]
        self.assertEqual((s["values"], s["default"], s["legacy"]), (["off", "on"], "on", "off"))
        for words in ("Roll back (off) after 1 or more Windows-only nightly failures within two weeks whose first "
                      "bad commit was a carried push", "off: every bypass push runs every Windows job, as before"):
            self.assertIn(words, s["note"])
        self.assertGreaterEqual((datetime.fromisoformat(s["observe_until"])
                                 - datetime.fromisoformat(s["activated"])).days, 14)
        self.assertEqual(self.wf.count("vars.CI_PUSH_WIN_CARRY"), 1)
        self.assertIn("vars.CI_PUSH_WIN_CARRY != 'off'", tmq.value(self.carry, "if", 8))

    def test_the_script_tests_nothing_of_its_own(self):
        # No pull request's or merge queue entry's run runs it: a change to it
        # runs the CI unit tests alone, in changes.py and the manifest.
        path = ".github/script/ci/push_carry.py"
        self.assertTrue(changes.OUTSIDE_BUILD_AND_TEST.match(path))
        out = changes.decide([path], None, None, None, frozenset(), REPO_ROOT).outputs()
        self.assertEqual((out["run_tests"], out["devkit"], out["suites"]), ("false", "false", "none"))
        manifest = ci_select.Manifest.load(REPO_ROOT / ci_select.MANIFEST)
        self.assertEqual(manifest.rule_for(path).impact, "ci-unit")
        # changes.py names it nowhere but there, so it is no build input either.
        self.assertEqual(len(re.findall(r"push_carry", (HERE / "changes.py").read_text(encoding="utf-8"))), 1)


if __name__ == "__main__":
    unittest.main()
