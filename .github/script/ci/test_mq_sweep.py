# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""mq_sweep.py: which merge_group runs it cancels (only the queue's dropped
ones), a bypass push's settle, and the workflow that runs it on the cron
and on a push to main."""

from __future__ import annotations

import http.client
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mq_sweep  # noqa: E402
import test_merge_queue as tmq  # noqa: E402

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
    raises SweepError. gone: branch -> the clock time from which the refs
    API answers 404 for it (the queue deleted it then), for the settle's
    fake clock (clock). queue_heads: the heads of merge_group runs, for
    queue_runs_at (None: the API does not answer)."""

    def __init__(self, runs, branches=None, unknown=(), boom=(), cancel_code=202, cancel_boom=(),
                 gone=None, clock=None, queue_heads=()):
        self.runs, self.branches = runs, dict(branches or {})
        self.unknown, self.boom, self.cancel_boom = set(unknown), set(boom), set(cancel_boom)
        self.cancel_code, self.cancelled, self.asked = cancel_code, [], []
        self.gone, self.clock, self.queue_heads = dict(gone or {}), clock, queue_heads

    def active_runs(self):
        return list(self.runs)

    def queue_runs_at(self, sha):
        if self.queue_heads is None:
            return None
        return [{"id": 77, "head_sha": h} for h in self.queue_heads if h == sha]

    def branch_head(self, branch):
        self.asked.append(branch)
        if branch in self.boom:
            raise mq_sweep.SweepError(f"GitHub API GET git/ref/heads/{branch}: timed out")
        if branch in self.unknown:
            return None
        if branch in self.gone and self.clock() >= self.gone[branch]:
            return ""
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


class Clock:
    """The settle's clock: sleep moves it on, and nothing else does."""

    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


class Settle(unittest.TestCase):
    """A bypass push's sweep: the runs whose branch was still the queue's
    at the first look are looked at again every SETTLE_PAUSE seconds until
    the settle's time is up, as GitHub deletes a dropped entry's branch
    some seconds after the push."""

    OLD_BRANCH = "gh-readonly-queue/main/pr-1625-" + "d" * 40
    LIVE = "gh-readonly-queue/main/pr-1644-" + "e" * 40

    def sweep(self, api, clock, settle=120, **kw):
        return mq_sweep.sweep(api, REPO, settle=settle, clock=clock, sleep=clock.sleep, **kw)

    def test_a_branch_deleted_after_the_first_look_is_cancelled_then(self):
        clock = Clock()
        api = FakeApi([run(51618474484, self.OLD_BRANCH), run(2, self.LIVE)],
                      branches={self.OLD_BRANCH: HEAD, self.LIVE: HEAD}, gone={self.OLD_BRANCH: 40}, clock=clock)
        cancelled, lines = self.sweep(api, clock)
        self.assertEqual(cancelled, [51618474484])
        # Kept at 0 s, still there at 25 s, gone at 50 s: the first look
        # after 40 s cancels it and says when.
        line = next(l for l in lines if l.startswith("run 51618474484: cancelled"))
        self.assertIn(f"the queue dropped {self.OLD_BRANCH} (50 s after the first look found it the queue's)", line)
        # The live entry is looked at until the time is up, then kept.
        self.assertEqual(clock.slept, [25, 25, 25, 25, 20])
        self.assertEqual(api.asked.count(self.LIVE), 6)
        self.assertEqual(api.asked.count(self.OLD_BRANCH), 3)
        self.assertIn(f"run 2: {self.LIVE} is still the queue's 120 s after the first look, kept", lines[-1])
        self.assertIn(f"settling: looking at 2 kept run(s) again every {mq_sweep.SETTLE_PAUSE} s for up to 120 s",
                      lines)

    def test_it_stops_when_nothing_is_left_to_look_at(self):
        clock = Clock()
        api = FakeApi([run(1, self.OLD_BRANCH)], branches={self.OLD_BRANCH: HEAD}, gone={self.OLD_BRANCH: 10},
                      clock=clock)
        self.assertEqual(self.sweep(api, clock)[0], [1])
        self.assertEqual(clock.slept, [25])
        # Nothing kept at the first look (gone already, or none at all): no wait.
        for runs in ([run(1, self.OLD_BRANCH)], []):
            with self.subTest(runs=len(runs)):
                clock = Clock()
                cancelled, lines = self.sweep(FakeApi(runs, clock=clock), clock)
                self.assertEqual((cancelled, clock.slept), ([1] if runs else [], []))
                self.assertFalse(any("settling" in l for l in lines), lines)

    def test_no_settle_is_one_look(self):
        """The cron and a dispatch: one look, whatever happens after."""
        clock = Clock()
        api = FakeApi([run(1, self.OLD_BRANCH)], branches={self.OLD_BRANCH: HEAD}, gone={self.OLD_BRANCH: 10},
                      clock=clock)
        cancelled, lines = self.sweep(api, clock, settle=0)
        self.assertEqual((cancelled, clock.slept), ([], []))
        self.assertEqual(lines, [f"run 1: {self.OLD_BRANCH} is the queue's, kept"])

    def test_a_young_run_is_never_cancelled(self):
        """A run younger than GRACE_SECONDS at the first look (one the
        push's own rebuild started, or one built just behind a fork's entry
        that failed at once) is left alone and not looked at again, even
        when its branch goes: the next sweep sees it."""
        now = datetime(2026, 12, 24, 15, 50, tzinfo=timezone.utc)
        young = (now - timedelta(seconds=mq_sweep.GRACE_SECONDS - 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        clock = Clock()
        api = FakeApi([run(1, self.OLD_BRANCH, created_at=young)], branches={self.OLD_BRANCH: HEAD},
                      gone={self.OLD_BRANCH: 0}, clock=clock)
        cancelled, lines = self.sweep(api, clock, now=now)
        self.assertEqual((cancelled, api.cancelled, api.asked, clock.slept), ([], [], [], []))
        self.assertIn("left alone, created 299 s ago", lines[0])

    def test_a_branch_made_again_in_the_settle(self):
        clock = Clock()
        api = FakeApi([run(1, self.OLD_BRANCH)], branches={self.OLD_BRANCH: HEAD}, clock=clock)
        api.branch_head = lambda b, real=api.branch_head: "f" * 40 if clock() >= 25 else real(b)
        cancelled, lines = self.sweep(api, clock)
        self.assertEqual(cancelled, [1])
        self.assertIn("again, at ffffffffff, not this run's 8d94965a62 (25 s after the first look", lines[-1])

    def test_unknown_answers_in_the_settle(self):
        """A lookup that fails is tried again next round; the last answer
        stays: a warning when it is still unknown, a cancel once it is gone."""
        for name, last, want in (("still unknown", None, []), ("then gone", "", [1])):
            with self.subTest(name):
                clock = Clock()
                api = FakeApi([run(1, self.OLD_BRANCH)], branches={self.OLD_BRANCH: HEAD}, clock=clock)
                answers = iter([HEAD, None, mq_sweep.SweepError("timed out"), None, None, last])

                def branch_head(branch):
                    answer = next(answers)
                    if isinstance(answer, Exception):
                        raise answer
                    return answer
                api.branch_head = branch_head
                cancelled, lines = self.sweep(api, clock)
                self.assertEqual(cancelled, want)
                if not want:
                    self.assertIn("::warning::run 1: left alone, the API did not say whether", lines[-1])
                    self.assertIn("the settle's last look, 120 s after the first", lines[-1])

    def test_dry_run_settles_without_cancelling(self):
        clock = Clock()
        api = FakeApi([run(1, self.OLD_BRANCH)], branches={self.OLD_BRANCH: HEAD}, gone={self.OLD_BRANCH: 30},
                      clock=clock)
        cancelled, lines = self.sweep(api, clock, dry_run=True)
        self.assertEqual((cancelled, api.cancelled), ([], []))
        self.assertIn("run 1: would cancel, the queue dropped", lines[-1])

    def test_a_merged_entry_s_run_is_left_alone(self):
        """The queue's own merge (ALLGREEN: the entry's run passed and
        ended before it merged, as summary is its last job: test_merge_queue.py
        FastDrop test_an_entry_s_run_ends_with_summary): that run is
        completed, so neither the push's look nor anything after cancels
        it, though its branch is gone; the entries behind it keep theirs."""
        merged = "gh-readonly-queue/main/pr-1679-" + "a" * 40
        behind = "gh-readonly-queue/main/pr-1680-" + "b" * 40
        clock = Clock()
        api = FakeApi([run(51746110621, merged, status="completed"), run(3, behind)], branches={behind: HEAD},
                      clock=clock)
        settle, _ = mq_sweep.push_settle(FakeApi([], queue_heads=["9" * 40]), "9" * 40, 120)
        self.assertEqual(settle, 0)
        cancelled, lines = self.sweep(api, clock, settle=settle)
        self.assertEqual((cancelled, api.cancelled, clock.slept), ([], [], []))
        self.assertIn("run 51746110621: left alone, completed, not queued or in progress", lines[0])
        self.assertIn("run 3: " + behind + " is the queue's, kept", lines[1])


class PushSettle(unittest.TestCase):
    """A push settles only when it bypassed the queue: no merge_group run
    of Build and Test has the pushed commit as its head."""

    SHA = "c" * 40

    def test_a_bypass_push_settles(self):
        settle, why = mq_sweep.push_settle(FakeApi([], queue_heads=["d" * 40]), self.SHA, 120)
        self.assertEqual(settle, 120)
        self.assertIn("bypassed the merge queue (no merge_group run has it as its head)", why)

    def test_the_queue_s_merge_looks_once(self):
        settle, why = mq_sweep.push_settle(FakeApi([], queue_heads=[self.SHA]), self.SHA, 120)
        self.assertEqual(settle, 0)
        self.assertIn("is the merge queue's (merge_group run 77 has it as its head)", why)

    def test_an_unknown_push_settles(self):
        settle, why = mq_sweep.push_settle(FakeApi([], queue_heads=None), self.SHA, 120)
        self.assertEqual(settle, 120)
        self.assertIn("is not known: settling as for a bypass", why)
        api = FakeApi([])

        def boom(sha):
            raise mq_sweep.SweepError("GitHub API GET runs: timed out")
        api.queue_runs_at = boom
        settle, why = mq_sweep.push_settle(api, self.SHA, 120)
        self.assertEqual(settle, 120)
        self.assertIn("is not known: GitHub API GET runs: timed out: settling", why)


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

    def test_queue_runs_at(self):
        sha = "c" * 40
        api = self.api([(200, {"workflow_runs": [{"id": 1, "head_sha": sha}, {"id": 2, "head_sha": "d" * 40}]})])
        self.assertEqual(api.queue_runs_at(sha), [{"id": 1, "head_sha": sha}])
        method, url = api.requests[0]
        self.assertEqual(method, "GET")
        self.assertIn(f"/repos/{REPO}/actions/workflows/build-and-test.yml/runs?", url)
        self.assertIn("event=merge_group", url)
        self.assertIn(f"head_sha={sha}", url)
        self.assertEqual(self.api([(200, {"workflow_runs": []})]).queue_runs_at(sha), [])
        for answer in ((200, {}), (200, None), http_error(403), http_error(404)):
            with self.subTest(answer=answer):
                self.assertIsNone(self.api([answer]).queue_runs_at(sha))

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

    def test_the_settle_flags(self):
        sha = "c" * 40
        seen = {}

        def fake_sweep(api, repository, dry_run=False, emit=None, settle=0, **kw):
            seen["settle"] = settle
            return [], []
        for argv, queue_heads, want in ((["--settle", "120", "--pushed-sha", sha], [], 120),
                                        (["--settle", "120", "--pushed-sha", sha], [sha], 0),
                                        (["--settle", "120"], [sha], 120),
                                        ([], [], 0)):
            with self.subTest(argv=argv, queue=bool(queue_heads)), \
                    mock.patch.dict("os.environ", {"GH_TOKEN": "t"}), \
                    mock.patch.object(mq_sweep, "sweep", fake_sweep), \
                    mock.patch.object(mq_sweep.Api, "queue_runs_at",
                                      lambda self, s: [{"id": 7, "head_sha": s}] if s in queue_heads else []), \
                    redirect_stdout(io.StringIO()) as out:
                seen.clear()
                self.assertEqual(mq_sweep.main(["--repository", REPO, *argv]), 0)
                self.assertEqual(seen["settle"], want)
                self.assertEqual("--pushed-sha" in argv, "the push of cccccccccc" in out.getvalue())
        for argv in (["--settle", "-1"], ["--settle", str(mq_sweep.MAX_SETTLE + 1)], ["--pushed-sha", "main"],
                     ["--pushed-sha", sha[:12]]):
            with self.subTest(argv=argv), mock.patch.dict("os.environ", {"GH_TOKEN": "t"}), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                mq_sweep.main(["--repository", REPO, *argv])

    def test_summary_line(self):
        gone = "gh-readonly-queue/main/pr-9-" + "d" * 40
        with mock.patch.dict("os.environ", {"GH_TOKEN": "t"}), \
                mock.patch.object(mq_sweep.Api, "active_runs", lambda self: [run(5, gone)]), \
                mock.patch.object(mq_sweep.Api, "branch_head", lambda self, b: ""), \
                mock.patch.object(mq_sweep.Api, "cancel", lambda self, i: 202), \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(mq_sweep.main(["--repository", REPO]), 0)
        self.assertIn("cancelled 1 run(s) of dropped queue entries: 5", out.getvalue())


BASH = shutil.which("bash")


class Workflow(unittest.TestCase):
    def setUp(self):
        self.text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")
        self.on = self.text.split("\non:", 1)[1].split("\n\n", 1)[0]
        self.job = self.text.split("\njobs:\n", 1)[1]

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

    def test_the_push_trigger(self):
        """A push to main starts a sweep too; the cron and the dispatch
        stay, in one concurrency group, and no pull request event runs it.
        The step reads only the event's name of it."""
        self.assertIn("\n  push:\n    branches: [main]\n", self.on)
        self.assertIn("\n  workflow_dispatch:\n", self.on)
        self.assertNotRegex(self.on, r"(?m)^  pull_request")
        self.assertIn("concurrency:\n  group: mq-sweep\n  cancel-in-progress: false\n", self.text)
        self.assertIn("          EVENT: ${{ github.event_name }}\n", self.job)
        self.assertNotIn("github.event.", self.job)
        run = self.job.split("        run: |\n", 1)[1]
        self.assertNotIn("${{", run)

    def test_the_switch(self):
        """CI_MQ_FAST_DROP "off" (any case) skips a push's job; the cron
        and a dispatch run whatever it says."""
        cond = tmq.value(self.job, "if", 4)
        for event in ("schedule", "workflow_dispatch", "push"):
            for switch in (None, "", "on", "off", "OFF"):
                with self.subTest(event=event, switch=switch):
                    variables = {} if switch is None else {"CI_MQ_FAST_DROP": switch}
                    ctx = {"github": {"event_name": event}, "vars": variables}
                    want = event in ("schedule", "workflow_dispatch") or str(switch).lower() != "off"
                    self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)), want)

    @unittest.skipUnless(BASH, "needs bash")
    def test_what_each_event_runs(self):
        """The step's script, with a python3 that prints its arguments: a
        push settles and names its commit, the cron and a dispatch look once
        (a dispatch dry by default)."""
        step = self.job.split("      - name: Cancel the runs of dropped queue entries\n", 1)[1]
        script = "\n".join(l[10:] for l in step.split("        run: |\n", 1)[1].splitlines())
        sha = "c" * 40
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "python3"
            fake.write_text('#!/usr/bin/env bash\nprintf "[%s]" "$@"\necho\n', encoding="utf-8")
            fake.chmod(0o755)
            summary = Path(tmp) / "summary"
            for event, extra, want in (
                    ("push", {}, f"[--settle][120][--pushed-sha][{sha}]"),
                    ("schedule", {}, ""), ("workflow_dispatch", {"DRY_RUN": "--dry-run"}, "[--dry-run]")):
                with self.subTest(event=event):
                    env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}", "EVENT": event,
                           "GITHUB_SHA": sha, "GITHUB_REPOSITORY": REPO, "GITHUB_STEP_SUMMARY": str(summary),
                           "DRY_RUN": "", **extra}
                    res = subprocess.run([BASH, "-eo", "pipefail", "-c", script], env=env, capture_output=True,
                                         text=True, check=False)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertIn(f"[.github/script/ci/mq_sweep.py][--repository][{REPO}]{want}\n", res.stdout)

    def test_the_job_fails_when_the_script_does(self):
        """The script's exit status, not tee's: shell: bash runs with
        -eo pipefail, and the step exits with the script's status too."""
        step = self.text.split("      - name: Cancel the runs of dropped queue entries\n", 1)[1]
        self.assertIn("        shell: bash\n", step)
        self.assertRegex(step, r'\| tee -a "\$\{GITHUB_STEP_SUMMARY\}"\n\s+exit "\$\{PIPESTATUS\[0\]\}"')


if __name__ == "__main__":
    unittest.main()
