#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Whether a pull request's Build and Test run could carry the verdict of an
earlier run of it that tested the same content. In shadow: it only says so.

    carry_verdict.py --event <name> [--mode <CI_CARRY_VERDICT>] --repo-root <dir>
                     --repository <owner/name> --pr <n> --head <sha> --merge <sha>
                     --head-ref <branch> --head-repo <owner/name> --run-id <id>
                     [--run-attempt <n>] [--summary <file>] [--github-output]

Build and Test's carry-verdict job runs it on a pull request's run, beside
the other jobs and waited for by none, from main's copy of
.github/script/ci (git archive of origin/main's tree), never the pull
request's: a pull request that changes this file, devkit_swap.py or
changes.py does not judge itself. It reads the GitHub API (runs, their
jobs, the logs of a cancelled run's test jobs) with the job's token
(actions: read) and git in the job's clone (--repo-root: the merge
commit's checkout, blob:none: it reads trees, and the few blobs a merge and
known_failures.json need).

The anchor (find_anchor): the newest run of Build and Test for this pull
request before this one (a lower run id) that
  - is a pull_request run of this repository's build-and-test.yml on a
    branch of this repository (no fork's), on the pull request's head
    branch, created at most MAX_AGE ago, and whose called workflows GitHub
    loaded from refs/pull/<n>/merge (its referenced_workflows: one
    commit, the merge M_G it tested);
  - has a head G that is a commit of this pull request (an ancestor of
    --head: none after a force-push);
  - has completed;
  - passed its summary job (the required check) in its latest attempt (the
    jobs API's filter=latest: a re-run's result is the run's), and ran some
    NPU test job (NPU_TEST_JOB) that passed. A draft's run (npu-gate holds
    every NPU job until it is marked ready or gets run-npu) passes summary
    having tested nothing on an NPU; so does a verified swap's.
A run that passes the first two checks but has not completed ends the
search: a newer run of the pull request is cancelling it (Build and
Test's concurrency group), and it completes once its jobs have stopped
and its summary job ran, which can be after this run's carry-verdict job
read it, so whether it failed is not known yet. A run that passes the
first three checks but whose summary job failed in its latest attempt
(FAILED: a failure or a time-out) ends the search too: no older run's
verdict is carried past a failure, which may be the one run that tested
the pull request with main's latest change. A run whose summary was
cancelled, skipped, not finished or not listed tells nothing of what it
tested and is passed over, as is one that passed without an NPU test. So
is a run cancelled before any of its jobs failed: a newer push cancels a
pull request's run (or a person does), GitHub concludes the run
cancelled, and its summary job, which runs whatever happens, fails on the
jobs the cancel stopped (cancelled_untested). A cancelled run in which a
job had already failed ends the search; a failed bench job does not
count, as summary only warns about it, nor does the carry-verdict job,
which fails no run. A cancelled run whose NPU test job had failed a case
ends it too, although that job concludes cancelled: the npu_test harness
fails its job only once every suite has run. So the logs of the NPU test
jobs the cancel stopped are read (stopped_tests: those a runner had
taken; one stopped while it waited ran nothing and has no log): a FAIL
line in one (FAIL_LINE; a known failure prints as a WARN), or a log that
cannot be read, ends the search (failed_before_cancel). A FAIL the
harness had not printed when the cancel came is not seen: the api suite
prints each case only once the next one's result comes (suites/api.py
RunAllParser gathers a FAIL's lines until then), so a log may lack the
api case before the one the cancel stopped, and a run whose only failure
was that case is passed over.
MAX_CANDIDATES runs at most have their jobs read, and MAX_LOGS job logs
are. No anchor: no carry.

The delta: what this run tests (--merge, M_H: GitHub's merge of --head into
main's B_H) against what the anchor tested (M_G, its head merged into B_G),
file by file over the trees, as devkit_swap.merge_delta compares a head
with a swap commit: git's merge of B_H into M_G (git merge-tree, git 2.38).
A file M_H holds as that merge writes it, where M_G held B_G's content, is
main's change alone and does not count. Every other difference does: the
pull request's own changes since, a file both sides changed (git's clean
merge of the two was never tested), a conflict resolved by hand, a change
of main's the pull request drops. B_G must be a commit of B_H's history.

A counted file is harmless when no Build and Test job uses it
(devkit_swap.tested_files: documentation, changes.py's
OUTSIDE_BUILD_AND_TEST, the CI unit tests among them, and the CI outside
build_and_test_closure, read from --repo-root), but never one of
VERDICT_INPUTS, which turn test results into the verdict. Product code, a
build input, the dev kit, a prebuilt binary and the CI and NPU test harness
Build and Test runs are not harmless. It would carry when every counted
file is harmless and
  - no VERDICT_INPUTS file differs between M_G and M_H (main's change to
    one too) or was the pull request's own change when the anchor ran (its
    verdict then came from the pull request's copy);
  - no known failure of M_G (known_failures.json, which turns a matching
    FAIL into a WARN while it has not expired) expires from the day before
    the anchor to the day after today: the anchor may have passed with it,
    a run now may not;
  - the pull request changes no dev-kit source or binary
    (devkit_swap.SOURCE_PATHS, against B_H), or main gained no commit
    touching them between B_G and B_H (devkit_swap.main_moved), as a
    verified swap must;
  - this is the run's first attempt: Re-run all jobs asks for every test
    again.

Shadow (CI_CARRY_VERDICT unset or "shadow"): it changes nothing. It prints
a line, "would carry the verdict of run R (head G): delta = ..." or "would
not carry: ...", writes the step summary (--summary), and with
--github-output the outputs verdict (carry, no-carry, n/a or error), run
and head (the anchor's) and report (the whole as one JSON line), which no
job reads. Another event, and a fork's pull request, are not applicable
(n/a). "off" judges nothing; another value is judged in shadow, with a
warning. The "on" mode, in which a run that would carry skips what it
need not test again, is a later change, made after the shadow data: it
will also need the queue's part (a carried head is tested with today's
main only by the merge queue, when it goes through it, and by the push run
after it merges) and what turns a carry back off (a label, a re-run).

Never fails: a GitHub API or git failure reports "error" and exits 0.
Standard library only; its tests are test_carry_verdict.py.

The carried push (push_carry.py: a push to main that bypassed the merge
queue skips each Windows NPU test job its pull request's last NPU run
passed on the same tree) judges with this file's rules: its runs' checks
(run_problems, merge_of, summary_of, cancelled_untested), VERDICT_INPUTS,
the known failures' expiry (expiring) and MAX_AGE. They outlive
CI_CARRY_VERDICT's job: deleting it keeps this file, or moves them there.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import devkit_swap as ds  # noqa: E402

WORKFLOW = "build-and-test.yml"
# How old an anchor may be: the runners, drivers and main's own tests move
# on, and its verdict ages with them.
MAX_AGE = timedelta(days=7)
# How many runs that pass the checks of their API record have their jobs
# read (one call each), newest first.
MAX_CANDIDATES = 10
# How many files, rejected runs and failed summary steps a line names.
SHOWN = 5
# The self-hosted test jobs of build-and-test.yml (the NPU product tests and
# their chat parts, Test Windows HIPEP, the install tests), which npu-gate
# holds for a draft. test_carry_verdict.py checks the names against it.
NPU_TEST_JOB = re.compile(r"^(Test|Install test) (Linux|Windows) ")
# The summary job's conclusions that fail the required check on what a run
# tested: the search for the anchor stops at such a run, unless the run was
# cancelled before any job failed (cancelled_untested) or any case did
# (failed_before_cancel). Not cancelled, skipped or none (unfinished).
FAILED = ("failure", "timed_out")
# A case the npu_test harness failed, in its job's log. The harness prints
# each case it records (harness.Context.record) as
#     "  <MARK> <suite>/<case> [<model>] (<seconds>s): <detail>"
# without the model or the detail when there is none (a case name may hold
# spaces: "setup/new model"); MARK is PASS, FAIL, SKIP or WARN, and a known
# failure (known_failures.json) is recorded, and so printed, as a WARN. The
# runner puts its timestamp (LOG_TIMESTAMP) before each line of the log.
LOG_TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ")
FAIL_LINE = re.compile(r"^\s*(FAIL [^/\s]+/.*?) \(\d+(?:\.\d+)?s\)(?:: |$)")
# How many job logs the search reads at most (a request and a download
# each; an NPU test job's is a few hundred KB), and how large one may be.
MAX_LOGS = 20
LOG_LIMIT = 32 << 20
# Files that turn test results into the verdict, which no NPU test runs:
# the known failures (a matching FAIL is a WARN until the entry expires)
# and merge_reports.py, which summary runs. changes.py tests nothing for a
# change to either (OUTSIDE_BUILD_AND_TEST).
KNOWN_FAILURES = ".github/script/npu_test/known_failures.json"
VERDICT_INPUTS = (KNOWN_FAILURES, ".github/script/ci/merge_reports.py")
MODES = ("shadow", "off")


class Api(ds.Api):
    """devkit_swap.Api, and the two more calls this script makes. The tests
    replace it with a fake of the same methods (_get and _text)."""

    def pr_runs(self, branch: str, since: datetime) -> list:
        """The pull_request runs of Build and Test on branch created since
        the day of since, newest first."""
        return self._paged(f"actions/workflows/{WORKFLOW}/runs", "workflow_runs",
                           {"event": "pull_request", "branch": branch, "created": f">={since:%Y-%m-%d}"},
                           limit=200)

    def job_log(self, job_id: int) -> str:
        """A job's log: each line its runner printed, after a timestamp."""
        return self._text(f"actions/jobs/{int(job_id)}/logs")

    def _text(self, path: str) -> str:
        """The text file GitHub's answer to path redirects to (a job's log,
        in its storage), the redirect followed without the token, as
        devkit_swap.Api.download_artifact follows an artifact's. SwapError
        when it cannot be had whole: none there (a job no runner took has
        no log, and a log expires with the repository's retention), an API
        or network error, a redirect elsewhere than https, a download that
        broke off, or more than LOG_LIMIT bytes."""
        opener = urllib.request.build_opener(ds._NoRedirect)

        def attempt() -> bytes:
            try:
                opener.open(self._request(path), timeout=60).close()
                raise ds.SwapError(f"GitHub API {path}: no redirect to the file")
            except urllib.error.HTTPError as exc:
                if exc.code not in (301, 302, 303, 307, 308):
                    raise
                location = exc.headers.get("Location", "")
            if not location.startswith("https://"):
                raise ds.SwapError(f"GitHub API {path}: a redirect elsewhere than https")
            data = bytearray()
            req = urllib.request.Request(location, headers={"User-Agent": "carry-verdict"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    while True:
                        chunk = resp.read(ds.CHUNK)
                        if not chunk:
                            break
                        data += chunk
                        if len(data) > LOG_LIMIT:
                            raise ds.SwapError(f"GitHub API {path}: larger than {LOG_LIMIT >> 20} MB")
                    # http.client's read ends quietly where the storage
                    # closed the connection short of its Content-Length, and
                    # the response keeps the bytes still to come (length): a
                    # FAIL line among them would go unseen.
                    if getattr(resp, "length", None):
                        raise ConnectionError(f"the download broke off after {len(data)} of "
                                              f"{len(data) + resp.length} bytes")
            except http.client.HTTPException as exc:
                # A chunked download that broke off (IncompleteRead), or
                # another protocol error: tried again, as a dropped
                # connection is.
                raise ConnectionError(f"the download broke off ({exc!r})") from None
            return bytes(data)
        try:
            # Each try asks for the redirect again: its address expires.
            data = ds._retrying(f"GitHub API {path}", attempt)
        except urllib.error.HTTPError as exc:
            raise ds.SwapError(f"GitHub API {path}: HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
            raise ds.SwapError(f"GitHub API {path}: {exc}") from None
        return data.decode("utf-8-sig", errors="replace")


@dataclass
class Pull:
    number: int
    head: str       # the pull request's head (--head)
    merge: str      # this run's merge commit (--merge)
    head_ref: str
    head_repo: str


@dataclass
class Anchor:
    run: dict
    head: str       # G, the run's head
    merge: str      # M_G, the merge commit it tested
    created: datetime


@dataclass
class Report:
    verdict: str
    reasons: list = field(default_factory=list)
    anchor: Optional[Anchor] = None
    # path -> (merge_delta kind, what it is) of every counted file.
    delta: dict = field(default_factory=dict)
    # How many files differ only by main's change since the anchor.
    mains: int = 0


def parse_time(text) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def merge_of(run: dict, repo: str, number: int) -> Optional[str]:
    """The merge commit a pull_request run tested: the one commit GitHub
    loaded this repository's called workflows at (referenced_workflows),
    when each was loaded from refs/pull/<number>/merge; None otherwise."""
    ours = [w for w in run.get("referenced_workflows") or []
            if isinstance(w, dict) and str(w.get("path", "")).startswith(f"{repo}/.github/workflows/")]
    shas = {w.get("sha") for w in ours}
    if not ours or any(w.get("ref") != f"refs/pull/{number}/merge" for w in ours) or len(shas) != 1:
        return None
    sha = shas.pop()
    return sha if isinstance(sha, str) and ds.SHA1.match(sha) else None


def run_problems(run: dict, repo: str, pull: Pull) -> list[str]:
    """Why a run cannot be the anchor, from its API record alone (its age
    and whether it completed aside: find_anchor asks those), each said of
    the run ("is ...", "has ...")."""
    head = run.get("head_sha")
    if not (isinstance(head, str) and ds.SHA1.match(head)):
        return ["names no head commit"]
    if run.get("event") != "pull_request":
        return [f"is a {run.get('event')} run"]
    # devkit_swap's check of a swap's run, but whether it completed: this
    # repository's Build and Test, on a branch of it, on the head branch, of
    # this pull request when it lists one.
    prefix = f"run {run.get('id')} "
    why = [w[len(prefix):] if w.startswith(prefix) else w
           for w in ds.check_run(dict(run, status="completed"), repo, head,
                                 ds.Pr(pull.number, pull.head_ref, pull.head, pull.head_repo))]
    if not why and merge_of(run, repo, pull.number) is None:
        why.append(f"did not load its workflows from refs/pull/{pull.number}/merge (another pull request's run)")
    return why


def summary_of(jobs: list) -> Optional[dict]:
    """The summary job among a run's jobs; None when it is not listed."""
    return next((j for j in jobs if isinstance(j, dict) and j.get("name") == ds.SUMMARY_JOB), None)


def failed_summary(jobs: list) -> str:
    """How the summary job of a run's latest attempt failed (its conclusion,
    one of FAILED, and its steps that did not pass, when listed); "" when it
    did not fail."""
    summary = summary_of(jobs)
    if summary is None or summary.get("conclusion") not in FAILED:
        return ""
    steps = [str(st.get("name")) for st in summary.get("steps") or []
             if isinstance(st, dict) and st.get("conclusion") not in ("success", "skipped", None)]
    return summary["conclusion"] + (f": {', '.join(steps[:SHOWN])}" if steps else "")


def cancelled_untested(run: dict, jobs: list) -> bool:
    """Whether a run whose summary job failed was cancelled before any of
    its other jobs failed: GitHub concludes the run cancelled, and summary,
    which runs whatever happens, fails on the jobs the cancel stopped. A
    failed bench job does not count (summary only warns about it), nor does
    the carry-verdict job (CARRY_VERDICT_JOB): it continues on error and
    fails no run, but can still fail outside its steps (Set up job, a lost
    runner), and devkit_swap.check_jobs passes over it too."""
    return run.get("conclusion") == "cancelled" and not any(
        isinstance(j, dict) and j.get("name") not in (ds.SUMMARY_JOB, ds.CARRY_VERDICT_JOB)
        and not str(j.get("name")).startswith(ds.BENCH_JOB_PREFIX) and j.get("conclusion") in FAILED
        for j in jobs)


def stopped_tests(jobs: list) -> list:
    """The NPU test jobs (NPU_TEST_JOB) the cancel of a run stopped once a
    runner had taken them. One it stopped before that lists no runner and no
    step: it ran nothing, and has no log."""
    return [j for j in jobs if isinstance(j, dict) and NPU_TEST_JOB.match(str(j.get("name")))
            and j.get("conclusion") == "cancelled" and (j.get("runner_name") or j.get("steps"))]


def first_failure(log: str) -> str:
    """The first case a job's log says the npu_test harness failed
    (FAIL_LINE), as "FAIL <suite>/<case> [<model>]"; "" when it failed
    none."""
    for line in log.splitlines():
        m = FAIL_LINE.match(LOG_TIMESTAMP.sub("", line))
        if m:
            return m.group(1)
    return ""


def failed_before_cancel(api, stopped: list) -> str:
    """Why a run cancelled before any job failed (cancelled_untested) failed
    all the same, read from the logs of its NPU test jobs the cancel stopped
    (stopped_tests): one had failed a case, which its job concludes
    cancelled, as the npu_test harness fails its job only once every suite
    has run; or a log cannot be read, so one may have. "" when neither. A
    case the harness had not printed yet is not seen (the api suite prints
    one when the next one's result comes: see the docstring)."""
    for job in stopped:
        name = f"{job.get('name')} (job {job.get('id')})"
        try:
            if not isinstance(job.get("id"), int):
                raise ds.SwapError("the jobs list gives no id")
            first = first_failure(api.job_log(job["id"]))
        except ds.SwapError as exc:
            return (f"was cancelled, and the log of its {name}, which the cancel stopped, cannot be read to tell "
                    f"whether a case had failed ({exc})")
        if first:
            return f"was cancelled after its {name} had failed a case ({first})"
    return ""


def job_problems(jobs: list) -> list[str]:
    """Why a run's latest attempt, which did not fail, vouches for nothing:
    its summary job did not pass (cancelled, skipped, unfinished or not
    listed), or no NPU test job passed."""
    why = []
    summary = summary_of(jobs)
    if summary is None or summary.get("conclusion") != "success":
        why.append(f"did not pass its summary job ({summary.get('conclusion') if summary else 'not found'})")
    if not any(isinstance(j, dict) and NPU_TEST_JOB.match(str(j.get("name"))) and j.get("conclusion") == "success"
               for j in jobs):
        why.append("ran no NPU test job (a draft without run-npu, a verified swap, or nothing to test)")
    return why


def find_anchor(api, git: ds.Git, repo: str, pull: Pull, run_id: int,
                now: datetime) -> tuple[Optional[Anchor], list[str], str]:
    """(the anchor or None, why each newer run is not, where the search
    stopped short of the oldest run listed, if it did). It stops at a run
    that has not completed, that failed (a job, or a case before its
    cancel) or one of whose stopped test jobs' logs cannot be read, at one
    too old, and before reading the jobs of more than MAX_CANDIDATES runs
    or more than MAX_LOGS job logs. See the docstring."""
    runs = api.pr_runs(pull.head_ref, now - MAX_AGE - timedelta(days=1))
    earlier = sorted((r for r in runs if isinstance(r, dict) and isinstance(r.get("id"), int) and r["id"] < run_id),
                     key=lambda r: r["id"], reverse=True)
    rejected, read, logs = [], 0, 0
    for run in earlier:
        name = f"run {run['id']} (head {str(run.get('head_sha') or '')[:10]})"
        created = parse_time(run.get("created_at"))
        if created is None or now - created > MAX_AGE:
            return None, rejected, f"{name} and older: created more than {MAX_AGE.days} days ago"
        why = run_problems(run, repo, pull)
        if not why and not git.is_ancestor(run["head_sha"], pull.head):
            why = ["has a head that is no commit of the pull request (force-pushed since)"]
        if not why and run.get("status") != "completed":
            # A newer run of the pull request cancels it (Build and Test's
            # concurrency group), and it completes once its jobs have
            # stopped and its summary job ran, which may be after this
            # judge reads it.
            return None, rejected, (f"{name} has not completed ({run.get('status')}; a newer run is cancelling it), "
                                    "so whether it failed is not known yet: no older run's verdict is carried past it")
        if not why:
            if read == MAX_CANDIDATES:
                return None, rejected, f"{name} and older: no more than {MAX_CANDIDATES} runs' jobs are read"
            read += 1
            jobs = api.jobs(str(run["id"]))
            how = failed_summary(jobs)
            if how and not cancelled_untested(run, jobs):
                return None, rejected, (f"{name} failed its summary job ({how}): no older run's verdict is carried "
                                        "past it")
            if how:
                stopped = stopped_tests(jobs)
                if logs + len(stopped) > MAX_LOGS:
                    return None, rejected, (f"{name} and older: no more than {MAX_LOGS} job logs are read (the "
                                            f"run's cancel stopped {len(stopped)} NPU test job(s))")
                logs += len(stopped)
                failed = failed_before_cancel(api, stopped)
                if failed:
                    return None, rejected, f"{name} {failed}: no older run's verdict is carried past it"
                note = f"; no FAIL in the logs of the {len(stopped)} NPU test job(s) it stopped" if stopped else ""
                why = [f"was cancelled before any job failed (its summary job: {how}{note})"]
            else:
                why = job_problems(jobs)
        if not why:
            return Anchor(run, run["head_sha"], merge_of(run, repo, pull.number), created), rejected, ""
        rejected.append(f"{name} {'; '.join(why)}")
    return None, rejected, ""


def describe(path: str, harmless: set, builds: set) -> str:
    """What a counted file is, for the report."""
    if path in VERDICT_INPUTS:
        return "changes a verdict"
    if path in harmless:
        return "documentation" if changes.is_non_code(path) else "used by no Build and Test job"
    if path.startswith(ds.BINARY_ROOTS):
        return "a prebuilt binary"
    if path.startswith(changes.DEVKIT_ROOT):
        return "dev-kit"
    if path in builds:
        return "product code" if path.startswith("src/") else "a build input"
    return "used by a Build and Test job"


# merge_delta kind -> how a counted file differs from what the anchor tested.
SINCE = {
    "changed": "changed since",
    "edited": "changed since, beyond git's merge of main",
    "merged": "changed on both sides: git's clean merge of main, never tested together",
    "conflict": "a conflict merging main, resolved by hand",
    "dropped": "main's change to it is dropped",
}


def expiring(git: ds.Git, commit: str, first: date, last: date) -> Optional[list[str]]:
    """The known failures at commit that expire from first to last, as
    "<suite> <case> (<expires>)"; None when the file cannot be read."""
    text = git.run("show", f"{commit}:{KNOWN_FAILURES}", check=False)
    if text is None:
        return []
    try:
        entries = json.loads(text)
        out = []
        for e in entries:
            day = date.fromisoformat(e["expires"])
            if first <= day <= last:
                out.append(f"{e.get('suite')} {e.get('case')} ({e['expires']})")
        return out
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def judge(api, git: ds.Git, repo: str, pull: Pull, run_id: int, attempt: int, repo_root: Path,
          now: datetime) -> Report:
    """The shadow verdict of a pull request's run (see the docstring)."""
    if attempt > 1:
        return Report("no-carry", [f"this is attempt {attempt} of the run: Re-run all jobs asks for every test again"])
    parents = git.parents(pull.merge)
    if len(parents) != 2 or parents[1] != pull.head:
        return Report("no-carry", [f"this run's commit {pull.merge[:10]} is no merge of the head {pull.head[:10]}"])
    main_now = parents[0]
    anchor, rejected, stop = find_anchor(api, git, repo, pull, run_id, now)
    if anchor is None:
        why = rejected[:SHOWN] + ([f"and {len(rejected) - SHOWN} more"] if len(rejected) > SHOWN else []) + (
            [stop] if stop else [])
        return Report("no-carry", [f"no earlier run of the pull request can be the anchor (newest first: "
                                   f"{'; '.join(why)})" if why else
                                   f"no earlier run of the pull request in the last {MAX_AGE.days} days"])
    report = Report("no-carry", anchor=anchor)
    rid = anchor.run["id"]
    # No ref holds the anchor's merge commit once the pull request moved on,
    # so it is fetched by its id (with the clone's own filter: its trees, no
    # blob).
    git.run("fetch", "--quiet", "--no-tags", "origin", anchor.merge, check=False)
    tested = git.parents(anchor.merge) if git.rev(anchor.merge) else None
    if tested is None:
        report.reasons.append(f"run {rid}'s merge commit {anchor.merge[:10]} cannot be fetched")
        return report
    if len(tested) != 2 or tested[1] != anchor.head:
        report.reasons.append(f"run {rid}'s merge commit {anchor.merge[:10]} is no merge of its head")
        return report
    main_then = tested[0]
    if not git.is_ancestor(main_then, main_now):
        report.reasons.append(f"the main run {rid} tested ({main_then[:10]}) is no commit of this run's main "
                              f"({main_now[:10]})")
        return report
    delta = ds.merge_delta(git, anchor.merge, main_now, pull.merge)
    if delta is None:
        report.reasons.append(f"git cannot merge main ({main_now[:10]}) into run {rid}'s merge commit again "
                              "(git merge-tree --write-tree, git 2.38 or later) to compare with it")
        return report
    kinds, _ = delta
    counted = sorted(p for p, kind in kinds.items() if kind != "main")
    report.mains = len(kinds) - len(counted)
    harmless = set(counted) - set(ds.tested_files(counted, repo_root)) - set(VERDICT_INPUTS)
    builds = set(changes.binary_files([p for p in counted if p not in harmless], repo_root))
    report.delta = {p: (kinds[p], describe(p, harmless, builds)) for p in counted}
    needs = [p for p in counted if p not in harmless]
    if needs:
        more = [f"and {len(needs) - SHOWN} more"] if len(needs) > SHOWN else []
        report.reasons.append(f"{len(needs)} of the {len(counted)} file(s) that differ from what run {rid} tested "
                              "need a test: " + ", ".join(f"{p} ({SINCE[kinds[p]]}; {report.delta[p][1]})"
                                                          for p in needs[:SHOWN]) + (f", {more[0]}" if more else ""))
    mains = [p for p in VERDICT_INPUTS if kinds.get(p) == "main"]
    if mains:
        report.reasons.append(f"main changed {', '.join(mains)} since run {rid}: it changes a verdict")
    own = sorted({p for _, p in git.changes(main_then, anchor.merge, VERDICT_INPUTS)})
    if own:
        report.reasons.append(f"run {rid} passed with the pull request's own {', '.join(own)}: its verdict came "
                              "from the pull request's copy")
    first, last = anchor.created.date() - timedelta(days=1), now.date() + timedelta(days=1)
    gone = expiring(git, anchor.merge, first, last)
    if gone is None:
        report.reasons.append(f"{KNOWN_FAILURES} at {anchor.merge[:10]} cannot be read")
    elif gone:
        report.reasons.append(f"known failure(s) of {KNOWN_FAILURES} expire between run {rid} and now "
                              f"({', '.join(gone[:SHOWN])}): run {rid} may have passed with them, a run now may not")
    devkit = sorted(p for _, p in git.changes(main_now, pull.merge, ds.SOURCE_PATHS) if ds.counts_for_swap(p))
    if devkit:
        moved = ds.main_moved(git, main_then, main_now)
        if moved:
            report.reasons.append(f"the pull request changes the dev-kit sources or binaries ({devkit[0]}"
                                  f"{', ...' if len(devkit) > 1 else ''}) and main gained {len(moved)} commit(s) "
                                  f"touching them since run {rid}'s base (e.g. {moved[0][:10]})")
    if not report.reasons:
        report.verdict = "carry"
    return report


def summary_line(report: Report) -> str:
    """The one line for the log."""
    # Not "verdict: error:": ci_alert.py takes ": error: " for a compiler's.
    if report.verdict == "error":
        return f"carried verdict (shadow): {'; '.join(report.reasons)}"
    if report.verdict in ("n/a", "off"):
        word = "not applicable" if report.verdict == "n/a" else report.verdict
        return f"carried verdict: {word}: {'; '.join(report.reasons)}"
    a = report.anchor
    if report.verdict == "no-carry":
        of = f" the verdict of run {a.run['id']} (head {a.head[:10]})" if a else ""
        return f"carried verdict (shadow): would not carry{of}: {'; '.join(report.reasons)}"
    files = list(report.delta.items())
    shown = ", ".join(f"{p} ({SINCE[kind]}; {what})" for p, (kind, what) in files[:SHOWN])
    if len(files) > SHOWN:
        shown += f", and {len(files) - SHOWN} more"
    delta = f"{len(files)} file(s), none needs a test: {shown}" if files else "no file"
    mains = f"; {report.mains} file(s) only main changed since" if report.mains else ""
    return f"carried verdict (shadow): would carry the verdict of run {a.run['id']} (head {a.head[:10]}): " \
           f"delta = {delta}{mains}"


def markdown(report: Report, repository: str) -> str:
    """The step summary."""
    a = report.anchor
    run = f"[run {a.run['id']}](https://github.com/{repository}/actions/runs/{a.run['id']}) (head `{a.head[:10]}`, " \
          f"{a.created:%Y-%m-%d %H:%M} UTC)" if a else ""
    title = {"carry": "would carry", "no-carry": "would not carry"}.get(report.verdict, report.verdict)
    lines = [f"### Carried verdict (shadow): {title}", ""]
    if report.verdict == "carry":
        lines += [f"This run would carry the verdict of {run}: nothing it tests differs from what that run tested "
                  "but files no Build and Test job uses"
                  + (f", and {report.mains} file(s) only main changed since" if report.mains else "") + ".", ""]
    elif a:
        lines += [f"This run would not carry the verdict of {run}:", ""]
    lines += [f"- {r}" for r in report.reasons]
    if report.delta:
        lines += ["", f"What differs from what run {a.run['id']} tested:", ""]
        lines += [f"- `{p}`: {SINCE[kind]}; {what}" for p, (kind, what) in list(report.delta.items())[:50]]
        if len(report.delta) > 50:
            lines.append(f"- and {len(report.delta) - 50} more")
    lines += ["", "In shadow (CI_CARRY_VERDICT): this run builds and tests what it would anyway."]
    return "\n".join(lines) + "\n"


def as_json(report: Report) -> str:
    """The whole report as one line of JSON (the report output)."""
    a = report.anchor
    data = {"verdict": report.verdict, "reasons": report.reasons,
            "anchor": {"run": a.run["id"], "head": a.head, "merge": a.merge,
                       "created": a.created.strftime("%Y-%m-%dT%H:%M:%SZ")} if a else None,
            "delta": {p: {"since": kind, "is": what} for p, (kind, what) in list(report.delta.items())[:100]},
            "delta_files": len(report.delta), "main_files": report.mains}
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def judged(args, api, now: datetime) -> Report:
    """The report for the arguments: off, n/a, or judge's."""
    if args.mode == "off":
        return Report("off", ["CI_CARRY_VERDICT is off: nothing judged"])
    if args.event != "pull_request":
        return Report("n/a", [f"a {args.event or 'local'} run: only a pull request's run can carry a verdict"])
    if args.head_repo != args.repository:
        return Report("n/a", [f"the pull request is from a fork ({args.head_repo or 'deleted'}): no run of it "
                              "vouches for another"])
    for name in ("head", "merge"):
        if not ds.SHA1.match(getattr(args, name)):
            raise ds.SwapError(f"--{name} {getattr(args, name)!r} is no commit id")
    if not (args.pr.isdigit() and args.run_id.isdigit()):
        raise ds.SwapError(f"--pr {args.pr!r} or --run-id {args.run_id!r} is no number")
    pull = Pull(int(args.pr), args.head, args.merge, args.head_ref, args.head_repo)
    api = api or Api(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "")
    attempt = int(args.run_attempt) if args.run_attempt.isdigit() else 1
    return judge(api, ds.Git(Path(args.repo_root)), args.repository, pull, int(args.run_id), attempt,
                 Path(args.repo_root), now)


def main(argv: Optional[list] = None, api=None, now: Optional[datetime] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", default="", help="github.event_name")
    parser.add_argument("--mode", default="", help="the CI_CARRY_VERDICT variable: shadow (unset) or off")
    parser.add_argument("--repo-root", default=".", help="the run's checkout (the merge commit's)")
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or ds.DEFAULT_REPO)
    parser.add_argument("--pr", default="")
    parser.add_argument("--head", default="", help="the pull request's head commit")
    parser.add_argument("--merge", default="", help="this run's merge commit (github.sha)")
    parser.add_argument("--head-ref", default="")
    parser.add_argument("--head-repo", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--run-attempt", default="1")
    parser.add_argument("--summary", default="", help="also append the Markdown here (the step summary)")
    parser.add_argument("--github-output", action="store_true")
    args = parser.parse_args(argv)
    if args.mode not in ("",) + MODES:
        print(f"::warning::carried verdict: CI_CARRY_VERDICT {args.mode!r} is neither shadow nor off: judged "
              "in shadow, nothing is skipped")
    args.mode = "off" if args.mode == "off" else "shadow"
    now = now or datetime.now(timezone.utc)
    try:
        report = judged(args, api, now)
    except Exception as exc:  # noqa: BLE001 -- the shadow never fails the job
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        report = Report("error", [f"could not judge: {what}"])
    print(summary_line(report))
    # The whole of it, for the analysis of the shadow data from the logs.
    print(f"carry_verdict: {as_json(report)}")
    a = report.anchor
    outputs = {"verdict": report.verdict, "run": a.run["id"] if a else "", "head": a.head if a else "",
               "report": as_json(report)}
    try:
        if args.summary and report.verdict in ("carry", "no-carry", "error"):
            with open(args.summary, "a", encoding="utf-8") as fh:
                fh.write(markdown(report, args.repository))
        if args.github_output:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as fh:
                fh.writelines(f"{k}={v}\n" for k, v in outputs.items())
    except (OSError, KeyError) as exc:
        print(f"::warning::carried verdict: cannot write the step summary or outputs: {exc!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
