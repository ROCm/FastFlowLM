# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""mq_sweep.py: which merge_group runs it cancels (only the queue's dropped
ones), and the workflow that runs it."""

from __future__ import annotations

import http.client
import io
import json
import re
import ssl
import sys
import unittest
import urllib.error
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mq_sweep  # noqa: E402

REPO = "ROCm/FastFlowLM"
WORKFLOW = HERE.parents[1] / "workflows" / "mq-sweep.yml"
HEAD = "8d94965a62" + "0" * 30


OLD = "2000-01-01T00:00:00Z"  # long past any grace period


def run(run_id, branch="gh-readonly-queue/main/pr-1345-" + "a" * 40, *, event="merge_group",
        status="in_progress", path=mq_sweep.WORKFLOW_PATH, repo=REPO, head_repo=REPO, head_sha=HEAD,
        created_at=OLD):
    return {"id": run_id, "event": event, "status": status, "path": path, "head_branch": branch,
            "head_sha": head_sha, "created_at": created_at,
            "repository": {"full_name": repo}, "head_repository": {"full_name": head_repo}}


class FakeApi:
    """branches: branch -> the commit it points at (absent: 404); unknown:
    branches the API gives no plain answer for; boom: branches whose lookup
    raises SweepError."""

    def __init__(self, runs, branches=None, unknown=(), boom=(), cancel_code=202, cancel_boom=()):
        self.runs, self.branches = runs, dict(branches or {})
        self.unknown, self.boom, self.cancel_boom = set(unknown), set(boom), set(cancel_boom)
        self.cancel_code, self.cancelled, self.asked = cancel_code, [], []

    def active_runs(self):
        return list(self.runs)

    def branch_head(self, branch):
        self.asked.append(branch)
        if branch in self.boom:
            raise mq_sweep.SweepError(f"GitHub API GET git/ref/heads/{branch}: timed out")
        if branch in self.unknown:
            return None
        return self.branches.get(branch, "")

    def cancel(self, run_id):
        if run_id in self.cancel_boom:
            raise mq_sweep.SweepError("GitHub API POST cancel: timed out")
        self.cancelled.append(run_id)
        return self.cancel_code


class Sweep(unittest.TestCase):
    LIVE = "gh-readonly-queue/main/pr-1345-" + "e" * 40
    GONE = "gh-readonly-queue/main/pr-1345-" + "d" * 40

    def test_cancels_a_run_whose_branch_the_queue_dropped(self):
        api = FakeApi([run(1, self.GONE), run(2, self.LIVE, status="queued")], branches={self.LIVE: HEAD})
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual((cancelled, api.cancelled), ([1], [1]))
        self.assertTrue(any("run 1: cancelled, the queue dropped" in l for l in lines), lines)
        self.assertTrue(any("run 2:" in l and "kept" in l for l in lines), lines)

    def test_a_branch_made_again_at_another_commit(self):
        """pr-1523-9982ea7 held 8d94965a62, then cdfa84be2a: the last entry,
        added back on the same base, gets the same name at a new commit."""
        name = "gh-readonly-queue/main/pr-1523-9982ea7" + "0" * 33
        api = FakeApi([run(50028125293, name, head_sha=HEAD)], branches={name: "cdfa84be2a" + "0" * 30})
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual(cancelled, [50028125293])
        self.assertIn("the queue made", lines[0])
        self.assertIn("again, at cdfa84be2a, not this run's 8d94965a62", lines[0])
        # The run of the new commit is the queue's.
        api = FakeApi([run(50063697238, name, head_sha="cdfa84be2a" + "0" * 30)],
                      branches={name: "cdfa84be2a" + "0" * 30})
        self.assertEqual(mq_sweep.sweep(api, REPO)[0], [])

    def test_every_active_status_counts(self):
        for status in mq_sweep.ACTIVE:
            with self.subTest(status=status):
                api = FakeApi([run(1, self.GONE, status=status)])
                self.assertEqual(mq_sweep.sweep(api, REPO)[0], [1])
        api = FakeApi([run(1, self.GONE, status="completed")])
        self.assertEqual(mq_sweep.sweep(api, REPO)[0], [])

    def test_leaves_every_other_run_alone(self):
        for name, other in (("a pull request run", run(1, self.GONE, event="pull_request")),
                            ("a push run", run(1, "main", event="push")),
                            ("another workflow", run(1, self.GONE, path=".github/workflows/cpu-tests.yml")),
                            ("a fork's", run(1, self.GONE, head_repo="someone/FastFlowLM")),
                            ("another repository's", run(1, self.GONE, repo="someone/FastFlowLM")),
                            ("another queue", run(1, "gh-readonly-queue/release/pr-1-" + "d" * 40)),
                            ("no branch", run(1, None))):
            with self.subTest(name):
                api = FakeApi([other])
                cancelled, lines = mq_sweep.sweep(api, REPO)
                self.assertEqual((cancelled, api.cancelled, api.asked), ([], [], []))
                self.assertIn("left alone", lines[0])

    def test_a_run_with_no_head_sha_is_left_alone(self):
        """Its branch is live but there is nothing to compare: only a 404 or
        an explicit other commit may cancel."""
        for head_sha in (None, "", 0):
            with self.subTest(head_sha=head_sha):
                api = FakeApi([run(1, self.LIVE, head_sha=head_sha)], branches={self.LIVE: HEAD})
                cancelled, lines = mq_sweep.sweep(api, REPO)
                self.assertEqual((cancelled, api.cancelled, api.asked), ([], [], []))
                self.assertIn("left alone, no head_sha", lines[0])

    def test_a_young_run_is_left_alone(self):
        """A new queue branch the refs API does not show yet would read as
        dropped: a run younger than GRACE_SECONDS waits for the next sweep."""
        now = datetime(2026, 12, 18, 1, 0, tzinfo=timezone.utc)
        stamp = lambda secs: (now - timedelta(seconds=secs)).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
        for secs, want in ((0, []), (120, []), (mq_sweep.GRACE_SECONDS - 1, []),
                           (mq_sweep.GRACE_SECONDS, [1]), (3600, [1])):
            with self.subTest(age=secs):
                api = FakeApi([run(1, self.GONE, created_at=stamp(secs))])
                self.assertEqual(mq_sweep.sweep(api, REPO, now=now)[0], want)
        for created in (None, "yesterday"):
            with self.subTest(created_at=created):
                api = FakeApi([run(1, self.GONE, created_at=created)])
                cancelled, lines = mq_sweep.sweep(api, REPO, now=now)
                self.assertEqual(cancelled, [])
                self.assertIn("created at an unknown time", lines[0])

    def test_each_line_is_emitted_as_it_is_made(self):
        other = "gh-readonly-queue/main/pr-1532-" + "f" * 40
        emitted = []
        api = FakeApi([run(1, self.GONE), run(2, other)])
        cancelled, lines = mq_sweep.sweep(api, REPO, emit=emitted.append)
        self.assertEqual(cancelled, [1, 2])
        self.assertEqual(emitted, list(lines))
        self.assertEqual(len(emitted), 2)

    def test_an_unknown_answer_leaves_it_alone(self):
        api = FakeApi([run(1, self.GONE)], unknown={self.GONE})
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual((cancelled, api.cancelled), ([], []))
        self.assertIn("::warning::", lines[0])

    def test_an_error_on_one_run_leaves_the_others_to_the_sweep(self):
        other = "gh-readonly-queue/main/pr-1532-" + "f" * 40
        api = FakeApi([run(1, self.GONE), run(2, other), run(3, self.LIVE)], boom={self.GONE},
                      branches={self.LIVE: HEAD})
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual(cancelled, [2])
        self.assertIn("::warning::run 1: left alone, GitHub API GET", lines[0])
        self.assertIn("run 2: cancelled", lines[1])
        api = FakeApi([run(1, self.GONE), run(2, other)], cancel_boom={1})
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual(cancelled, [2])
        self.assertIn("::warning::run 1: not cancelled", lines[0])

    def test_dry_run_cancels_nothing(self):
        api = FakeApi([run(1, self.GONE)])
        cancelled, lines = mq_sweep.sweep(api, REPO, dry_run=True)
        self.assertEqual((cancelled, api.cancelled), ([], []))
        self.assertIn("would cancel", lines[0])

    def test_a_run_that_is_finishing(self):
        api = FakeApi([run(1, self.GONE)], cancel_code=409)
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual(cancelled, [])
        self.assertIn("finishing already", lines[0])
        api = FakeApi([run(1, self.GONE)], cancel_code=403)
        cancelled, lines = mq_sweep.sweep(api, REPO)
        self.assertEqual(cancelled, [])
        self.assertIn("::warning::", lines[0])

    def test_a_run_listed_twice_is_looked_at_once(self):
        api = FakeApi([run(1, self.GONE), run(1, self.GONE, status="queued")])
        self.assertEqual(mq_sweep.sweep(api, REPO)[0], [1])
        self.assertEqual(api.asked, [self.GONE])


class FakeResponse(io.BytesIO):
    def __init__(self, status, body):
        super().__init__(json.dumps(body).encode() if body is not None else b"")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(code):
    return urllib.error.HTTPError("https://api.github.com/x", code, "x", {}, io.BytesIO(b"{}"))


class ApiCalls(unittest.TestCase):
    """The REST calls themselves, with urllib's opener stubbed."""

    def api(self, answers):
        """An Api whose opener answers each request with the next of answers
        (a (status, body) pair, or an exception to raise); the requests made
        are in .requests, the handlers the opener was built with in .handlers."""
        api = mq_sweep.Api(REPO, "token", base="https://api.example")
        requests, handlers = [], []

        class Opener:
            def open(self, req, timeout=None):
                requests.append((req.get_method(), req.full_url))
                answer = answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return FakeResponse(*answer)

        def build_opener(*given):
            handlers.extend(given)
            return Opener()

        patcher = mock.patch.object(mq_sweep.urllib.request, "build_opener", build_opener)
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep = mock.patch.object(mq_sweep.time, "sleep", lambda s: None)
        sleep.start()
        self.addCleanup(sleep.stop)
        api.requests, api.handlers = requests, handlers
        return api

    def test_branch_head(self):
        branch = "gh-readonly-queue/main/pr-1345-" + "e" * 40
        api = self.api([(200, {"ref": f"refs/heads/{branch}", "object": {"sha": HEAD}})])
        self.assertEqual(api.branch_head(branch), HEAD)
        self.assertEqual(api.requests[0], ("GET", f"https://api.example/repos/{REPO}/git/ref/heads/{branch}"))
        self.assertEqual(self.api([http_error(404)]).branch_head(branch), "")
        # Anything else is not an answer: another ref, no commit, a 403, a 5xx that stays.
        self.assertIsNone(self.api([(200, {"ref": "refs/heads/main", "object": {"sha": HEAD}})]).branch_head(branch))
        self.assertIsNone(self.api([(200, {"ref": f"refs/heads/{branch}"})]).branch_head(branch))
        self.assertIsNone(self.api([http_error(403)]).branch_head(branch))
        self.assertIsNone(self.api([http_error(502)] * 3).branch_head(branch))
        # A 5xx then a 404: retried, then gone.
        self.assertEqual(self.api([http_error(502), http_error(404)]).branch_head(branch), "")

    def test_a_cut_off_or_broken_answer_is_retried_then_an_error(self):
        """IncompleteRead, BadStatusLine and ssl.SSLError do not escape: they
        are retried like a network error, then raise SweepError, which the
        sweep turns into "left alone" for that run."""
        branch = "gh-readonly-queue/main/pr-1345-" + "e" * 40
        for exc in (http.client.IncompleteRead(b"partial"), http.client.BadStatusLine("garbled"),
                    ssl.SSLError("EOF occurred in violation of protocol")):
            with self.subTest(exc=type(exc).__name__):
                api = self.api([exc] * (len(mq_sweep.RETRY_PAUSES) + 1))
                with self.assertRaises(mq_sweep.SweepError) as cm:
                    api.branch_head(branch)
                self.assertIn(type(exc).__name__, str(cm.exception))
                self.assertEqual(len(api.requests), len(mq_sweep.RETRY_PAUSES) + 1)
        api = self.api([http.client.IncompleteRead(b"x"), (200, {"ref": f"refs/heads/{branch}",
                                                                  "object": {"sha": HEAD}})])
        self.assertEqual(api.branch_head(branch), HEAD)

    def test_cancel_is_not_retried(self):
        api = self.api([http_error(500)])
        self.assertEqual(api.cancel(7), 500)
        self.assertEqual(api.requests, [("POST", f"https://api.example/repos/{REPO}/actions/runs/7/cancel")])
        self.assertEqual(self.api([(202, None)]).cancel(7), 202)

    def test_no_redirect_is_followed(self):
        """A redirect would carry the token to another host: the opener is
        built with _NoRedirect, which follows none."""
        api = self.api([(202, None)])
        api.cancel(7)
        # build_opener takes a handler class or an instance.
        self.assertTrue(any(h is mq_sweep._NoRedirect or isinstance(h, mq_sweep._NoRedirect)
                            for h in api.handlers), api.handlers)
        self.assertIsNone(mq_sweep._NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://x.example"))

    def test_active_runs(self):
        answers = [(200, {"workflow_runs": [{"id": i}]}) for i in range(len(mq_sweep.ACTIVE))]
        api = self.api(answers)
        self.assertEqual([r["id"] for r in api.active_runs()], list(range(len(mq_sweep.ACTIVE))))
        for (method, url), status in zip(api.requests, mq_sweep.ACTIVE):
            self.assertEqual(method, "GET")
            self.assertIn(f"/repos/{REPO}/actions/workflows/build-and-test.yml/runs?", url)
            self.assertIn("event=merge_group", url)
            self.assertIn(f"status={status}", url)
        with self.assertRaises(mq_sweep.SweepError):
            self.api([http_error(403)]).active_runs()


class Main(unittest.TestCase):
    def test_no_token(self):
        with mock.patch.dict("os.environ", {}, clear=True), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mq_sweep.main(["--repository", REPO]), 2)
        self.assertIn("::error::", out.getvalue())

    def test_a_list_it_cannot_read_fails(self):
        def boom(self):
            raise mq_sweep.SweepError("listing: HTTP 403")
        with mock.patch.dict("os.environ", {"GH_TOKEN": "t"}), \
                mock.patch.object(mq_sweep.Api, "active_runs", boom), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mq_sweep.main(["--repository", REPO]), 1)
        self.assertIn("::error::listing: HTTP 403", out.getvalue())

    def test_summary_line(self):
        gone = "gh-readonly-queue/main/pr-9-" + "d" * 40
        with mock.patch.dict("os.environ", {"GH_TOKEN": "t"}), \
                mock.patch.object(mq_sweep.Api, "active_runs", lambda self: [run(5, gone)]), \
                mock.patch.object(mq_sweep.Api, "branch_head", lambda self, b: ""), \
                mock.patch.object(mq_sweep.Api, "cancel", lambda self, i: 202), \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mq_sweep.main(["--repository", REPO]), 0)
        self.assertIn("cancelled 1 run(s) of dropped queue entries: 5", out.getvalue())


class Workflow(unittest.TestCase):
    def setUp(self):
        self.text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")

    def test_schedule_permissions_and_script(self):
        self.assertTrue(self.text.startswith("# Copyright © Advanced Micro Devices"))
        self.assertIn("  schedule:\n    - cron: '3-59/10 * * * *'\n", self.text)
        self.assertIn("\npermissions: {}\n", self.text)
        job = self.text.split("\njobs:\n", 1)[1]
        self.assertIn("      actions: write", job)
        self.assertIn("      contents: read", job)
        self.assertEqual(re.findall(r"^\s+(\w[\w-]*): (?:read|write)", job, re.M), ["actions", "contents"])
        self.assertIn('python3 .github/script/ci/mq_sweep.py --repository "${GITHUB_REPOSITORY}" ${DRY_RUN}', job)
        self.assertIn("persist-credentials: false", job)
        # A dispatch is a dry run unless told otherwise; the schedule is not.
        self.assertIn("default: true", self.text)
        self.assertIn("DRY_RUN: ${{ github.event_name == 'workflow_dispatch' && inputs.dry-run && '--dry-run' || '' }}",
                      job)

    def test_the_job_fails_when_the_script_does(self):
        """The script's exit status, not tee's: shell: bash runs with
        -eo pipefail, and the step exits with the script's status too."""
        step = self.text.split("      - name: Cancel the runs of dropped queue entries\n", 1)[1]
        self.assertIn("        shell: bash\n", step)
        self.assertRegex(step, r'\| tee -a "\$\{GITHUB_STEP_SUMMARY\}"\n\s+exit "\$\{PIPESTATUS\[0\]\}"')


if __name__ == "__main__":
    unittest.main()
