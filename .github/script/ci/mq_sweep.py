#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Cancels the Build and Test runs of merge queue entries the queue dropped.

    mq_sweep.py --repository <owner/name> [--dry-run] [--settle SECONDS [--pushed-sha SHA]]

When main moves under the queue (a bypass merge), or an entry ahead fails or
leaves, GitHub rebuilds the entries behind it on new
gh-readonly-queue/main/pr-<n>-<base> branches and deletes the old ones. It
does not cancel the old branches' Build and Test runs: they keep NPU runners
for an hour or more, testing a tree nothing will merge. On 2026-12-17 five
such runs held the Windows NPU pool while 28 Windows test jobs waited. Nor
does Build and Test: each merge_group run has a concurrency group of its own
(a run id), so a newer entry's run never replaces an older one's.

mq-sweep.yml runs this every ten minutes, and, while the repository variable
CI_MQ_FAST_DROP is not "off", on each push to main: a bypass merge moves
main under every entry, and the queue rebuilds them all. It cancels every
run that meets all of the following:
  - a merge_group run of Build and Test (.github/workflows/build-and-test.yml),
    queued or in progress (ACTIVE);
  - of this repository, from its own branch;
  - on a gh-readonly-queue/main/ branch;
  - whose branch the queue dropped: the git refs API answers 404 for it, or
    names another commit than the run's head. The name carries the entry's
    base, not its head, so the last entry, removed (a check timeout, by hand)
    and added back on the same base, gets the same name at a new commit; the
    queue then waits on the new commit's checks only.
A re-run of such a run is cancelled the same way: its branch is still gone.

A push's run settles (--settle SECONDS): the queue rebuilds its entries
some seconds after a bypass push (their new runs started 9 to 19 s after
the push's own Build and Test run, 2026-12-18..24), and when it deletes
the old branches is not known, so a run whose branch is still the queue's
at the first look is looked at again every SETTLE_PAUSE seconds for up to
SECONDS, and cancelled once its branch is gone; that line says how long
after the first look, which measures the lag. Only those runs: one left
alone at the first look (too young, or the API did not answer) waits for
the next sweep, and so does one still the queue's when the time is up. A
push settles only when it bypassed the queue (--pushed-sha: no merge_group
run of Build and Test has the pushed commit as its head; when the API does
not say, it settles). The queue's own merge leaves the entries behind the
merged ones on their branches, and the merged entries' runs have ended: the
queue merges an entry once summary, its required check, passed (the
ruleset's ALLGREEN), and summary is such a run's last job, as every other
job a merge_group run can start is among its needs (test_merge_queue.py
FastDrop pins that). So those runs are not ACTIVE, and are left alone
though their branches are gone. The cron and a dispatch look once.

A cancelled run concludes "cancelled". ci-alert.yml acts only on "failure",
and devkit-auto-swap.yml only on pull request and dispatch runs, so neither
reacts. The run's pull request is not affected: the queue tests its entry on
the new branch, with a run of its own.

Fails safe:
  - Any answer for the branch but a 404, or a 200 naming the ref with its
    commit, leaves the run alone; so does a run with no head_sha to compare.
  - A run younger than GRACE_SECONDS is left alone: a new queue branch the
    refs API does not show yet would read as dropped, and cancelling a live
    entry rebuilds every entry behind it. A stale run holds runners for
    hours, so waiting costs nothing.
  - A network error on one run leaves that run alone; the others are still
    looked at, and each line is printed as it is made.
  - The settle looks again only at the runs the first look found the
    queue's, by the same rules, and stops when SECONDS are up.
  - The cancel request alone is not retried.
  - A 409 there (the run is finishing) is not an error.
  - A run list the API does not give fails the job, so a missing permission
    shows.

Standard library only; its tests are test_mq_sweep.py.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Callable, Optional

WORKFLOW = "build-and-test.yml"
WORKFLOW_PATH = f".github/workflows/{WORKFLOW}"
QUEUE_PREFIX = "gh-readonly-queue/main/"
# The run statuses of a run that may still take a runner.
ACTIVE = ("queued", "in_progress", "waiting", "pending", "requested")
RETRY_PAUSES = (5, 15)
GRACE_SECONDS = 300
# An event's run looks again every SETTLE_PAUSE seconds, for at most
# MAX_SETTLE (mq-sweep.yml asks for 120; the job has 10 minutes).
SETTLE_PAUSE = 25
MAX_SETTLE = 300
SHA = re.compile(r"^[0-9a-f]{40}$")


class SweepError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


class Api:
    """The few GitHub REST calls the sweep makes, with the workflow token."""

    def __init__(self, repository: str, token: str, base: str = "https://api.github.com"):
        self.repository, self.token, self.base = repository, token, base.rstrip("/")

    def _call(self, method: str, path: str, params: Optional[dict] = None,
              retry: bool = True) -> tuple[int, object]:
        """(HTTP status, parsed body or None). A 5xx or a network error is
        retried (RETRY_PAUSES) unless retry is false; any other status is
        returned as it came."""
        url = f"{self.base}/repos/{self.repository}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "mq-sweep"})
        # No redirect is followed: it would carry the token elsewhere.
        opener = urllib.request.build_opener(_NoRedirect)
        pauses = (*RETRY_PAUSES, None) if retry else (None,)
        for pause in pauses:
            try:
                with opener.open(req, timeout=60) as resp:
                    body = resp.read().decode("utf-8")
                    return resp.status, (json.loads(body) if body.strip() else None)
            except urllib.error.HTTPError as exc:
                if exc.code < 500 or pause is None:
                    return exc.code, None
            # OSError covers URLError, timeouts, resets and ssl.SSLError;
            # HTTPException a cut-off or garbled answer (IncompleteRead,
            # BadStatusLine); ValueError bad JSON.
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if pause is None:
                    raise SweepError(f"GitHub API {method} {path}: {type(exc).__name__}: {exc}") from None
            time.sleep(pause)
        raise SweepError(f"GitHub API {method} {path}: no answer")

    def active_runs(self) -> list[dict]:
        """Build and Test's merge_group runs that are not completed."""
        out = []
        for status in ACTIVE:
            for page in (1, 2):
                code, body = self._call("GET", f"actions/workflows/{WORKFLOW}/runs",
                                        {"event": "merge_group", "status": status, "per_page": 100,
                                         "page": page})
                if code != 200 or not isinstance(body, dict):
                    raise SweepError(f"listing the {status} merge_group runs of {WORKFLOW}: HTTP {code}")
                runs = body.get("workflow_runs") or []
                out += runs
                if len(runs) < 100:
                    break
        return out

    def queue_runs_at(self, sha: str) -> Optional[list]:
        """Build and Test's merge_group runs whose head is sha (a push the
        queue merged has one), None when the API does not answer plainly."""
        code, body = self._call("GET", f"actions/workflows/{WORKFLOW}/runs",
                                {"event": "merge_group", "head_sha": sha, "per_page": 10})
        if code != 200 or not isinstance(body, dict) or not isinstance(body.get("workflow_runs"), list):
            return None
        return [r for r in body["workflow_runs"] if isinstance(r, dict) and r.get("head_sha") == sha]

    def branch_head(self, branch: str) -> Optional[str]:
        """The commit the branch points at, "" when the git refs API answers
        404 (no such branch), None when it does not answer plainly."""
        code, body = self._call("GET", "git/ref/heads/" + urllib.parse.quote(branch, safe="/"))
        if code == 200 and isinstance(body, dict) and body.get("ref") == f"refs/heads/{branch}":
            sha = (body.get("object") or {}).get("sha")
            return sha if isinstance(sha, str) and sha else None
        if code == 404:
            return ""
        return None

    def cancel(self, run_id: int) -> int:
        code, _ = self._call("POST", f"actions/runs/{run_id}/cancel", retry=False)
        return code


def not_ours(run: dict, repository: str) -> Optional[str]:
    """Why a run is outside the sweep, or None when it is a candidate."""
    if run.get("event") != "merge_group":
        return f"a {run.get('event')} run, not merge_group"
    if run.get("path") != WORKFLOW_PATH:
        return f"a run of {run.get('path')}, not {WORKFLOW_PATH}"
    if (run.get("repository") or {}).get("full_name") != repository \
            or (run.get("head_repository") or {}).get("full_name") != repository:
        return "not a run of this repository's own branch"
    if not str(run.get("head_branch") or "").startswith(QUEUE_PREFIX):
        return f"on {run.get('head_branch')!r}, not a queue branch of main"
    if run.get("status") not in ACTIVE:
        return f"{run.get('status')}, not queued or in progress"
    if not isinstance(run.get("head_sha"), str) or not run["head_sha"]:
        return "no head_sha to compare with its branch"
    return None


def age_seconds(run: dict, now: datetime) -> Optional[float]:
    """How long ago the run was created; None when the record does not say."""
    try:
        created = datetime.fromisoformat(str(run.get("created_at")).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (now - created).total_seconds()


def dropped(run: dict, head: str) -> str:
    """Why a run whose branch the refs API answered for (head: "" for a
    404, else the commit) is the queue's no more, "" when it still is."""
    if head and head == run.get("head_sha"):
        return ""
    branch = run["head_branch"]
    if not head:
        return f"the queue dropped {branch}"
    return f"the queue made {branch} again, at {head[:10]}, not this run's {str(run.get('head_sha'))[:10]}"


def sweep(api, repository: str, dry_run: bool = False, now: Optional[datetime] = None,
          emit: Optional[Callable[[str], None]] = None, settle: float = 0,
          clock: Callable[[], float] = time.monotonic,
          sleep: Callable[[float], None] = time.sleep) -> tuple[list, list]:
    """(the ids of the runs cancelled, a line per run looked at). emit gets
    each line as it is made (main prints them), so a cancel is on record
    even if a later call fails. settle: for that many seconds more, the
    runs whose branch was the queue's are looked at again every
    SETTLE_PAUSE seconds (clock and sleep are time's, but in tests)."""
    now = now or datetime.now(timezone.utc)
    cancelled, seen, kept = [], set(), []

    class Lines(list):
        def append(self, line):
            super().append(line)
            if emit:
                emit(line)
    lines = Lines()

    def cancel(run_id, why: str) -> None:
        if dry_run:
            lines.append(f"run {run_id}: would cancel, {why}")
            return
        try:
            code = api.cancel(run_id)
        except SweepError as exc:
            lines.append(f"::warning::run {run_id}: not cancelled, {exc}; {why}")
            return
        if code in (200, 202):
            cancelled.append(run_id)
            lines.append(f"run {run_id}: cancelled, {why}")
        elif code == 409:
            lines.append(f"run {run_id}: not cancelled, it is finishing already (HTTP 409)")
        else:
            lines.append(f"::warning::run {run_id}: cancelling it failed (HTTP {code}); {why}")

    for run in api.active_runs():
        run_id = run.get("id")
        if run_id in seen:
            continue
        seen.add(run_id)
        why = not_ours(run, repository)
        if why:
            lines.append(f"run {run_id}: left alone, {why}")
            continue
        age = age_seconds(run, now)
        if age is None or age < GRACE_SECONDS:
            lines.append(f"run {run_id}: left alone, created "
                         + ("at an unknown time" if age is None else f"{age:.0f} s ago")
                         + f" (under {GRACE_SECONDS} s: its queue branch may not show yet)")
            continue
        branch = run["head_branch"]
        try:
            head = api.branch_head(branch)
        except SweepError as exc:
            lines.append(f"::warning::run {run_id}: left alone, {exc}")
            continue
        if head is None:
            lines.append(f"::warning::run {run_id}: left alone, the API did not say whether {branch} exists")
            continue
        why = dropped(run, head)
        if not why:
            lines.append(f"run {run_id}: {branch} is the queue's, kept")
            kept.append((run, clock(), ""))
            continue
        cancel(run_id, why)

    # The settle: only the runs kept above, each until its branch is gone
    # or the time is up. A lookup that fails is tried again on the next
    # round; the last one's answer is what the run is left with.
    deadline = clock() + max(0.0, settle)
    if settle > 0 and kept:
        lines.append(f"settling: looking at {len(kept)} kept run(s) again every {SETTLE_PAUSE} s for up to "
                     f"{settle:.0f} s")
    while kept and clock() < deadline:
        sleep(min(SETTLE_PAUSE, deadline - clock()))
        still = []
        for run, first, _ in kept:
            branch = run["head_branch"]
            try:
                head = api.branch_head(branch)
            except SweepError as exc:
                still.append((run, first, str(exc)))
                continue
            if head is None:
                still.append((run, first, f"the API did not say whether {branch} exists"))
                continue
            why = dropped(run, head)
            if not why:
                still.append((run, first, ""))
                continue
            cancel(run["id"], f"{why} ({clock() - first:.0f} s after the first look found it the queue's)")
        kept = still
    if settle > 0:
        for run, first, problem in kept:
            if problem:
                lines.append(f"::warning::run {run['id']}: left alone, {problem} (the settle's last look, "
                             f"{clock() - first:.0f} s after the first)")
            else:
                lines.append(f"run {run['id']}: {run['head_branch']} is still the queue's "
                             f"{clock() - first:.0f} s after the first look, kept")
    return cancelled, lines


def push_settle(api, sha: str, settle: float) -> tuple[float, str]:
    """(the seconds a push's sweep settles, why): none for a push the queue
    merged (a merge_group run of Build and Test has it as its head: that
    entry's run passed and ended, and the entries behind it stay as they
    are), settle for a bypass push (main moved under every entry, so the
    queue rebuilds them all) and for one the API cannot place."""
    try:
        runs = api.queue_runs_at(sha)
    except SweepError as exc:
        runs, error = None, f": {exc}"
    else:
        error = ""
    if runs is None:
        return settle, (f"whether the push of {sha[:10]} came through the merge queue is not known{error}: "
                        f"settling as for a bypass")
    if runs:
        return 0, (f"the push of {sha[:10]} is the merge queue's (merge_group run {runs[0].get('id')} has it as "
                   f"its head): it drops no entry, one look")
    return settle, (f"the push of {sha[:10]} bypassed the merge queue (no merge_group run has it as its head): "
                    f"main moved under every entry, so a run still the queue's at the first look is looked at again")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository", required=True, help="owner/name")
    parser.add_argument("--dry-run", action="store_true", help="Say what would be cancelled, cancel nothing.")
    parser.add_argument("--settle", type=int, default=0, metavar="SECONDS",
                        help=f"A push's run: look again at the runs whose branch was the queue's, every "
                             f"{SETTLE_PAUSE} s for up to SECONDS (at most {MAX_SETTLE}).")
    parser.add_argument("--pushed-sha", default="", metavar="SHA",
                        help="A push to main: settle only when no merge_group run has this head (a bypass).")
    args = parser.parse_args(argv)
    if not 0 <= args.settle <= MAX_SETTLE:
        parser.error(f"--settle takes 0 to {MAX_SETTLE} seconds")
    if args.pushed_sha and not SHA.match(args.pushed_sha):
        parser.error("--pushed-sha takes a full commit SHA")
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        print("::error::no GH_TOKEN or GITHUB_TOKEN")
        return 2
    api = Api(args.repository, token)
    settle = args.settle
    if settle and args.pushed_sha:
        settle, line = push_settle(api, args.pushed_sha, settle)
        print(line, flush=True)
    try:
        cancelled, _ = sweep(api, args.repository, args.dry_run, emit=lambda line: print(line, flush=True),
                             settle=settle)
    except SweepError as exc:
        print(f"::error::{exc}")
        return 1
    print(f"{'dry run: ' if args.dry_run else ''}cancelled {len(cancelled)} run(s) of dropped queue entries"
          + (f": {', '.join(map(str, cancelled))}" if cancelled else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
