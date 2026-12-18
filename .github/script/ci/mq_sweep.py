#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Cancels the Build and Test runs of merge queue entries the queue dropped.

    mq_sweep.py --repository <owner/name> [--dry-run]

When main moves under the queue (a bypass merge), or an entry ahead fails or
leaves, GitHub rebuilds the entries behind it on new
gh-readonly-queue/main/pr-<n>-<base> branches and deletes the old ones. It
does not cancel the old branches' Build and Test runs: they keep NPU runners
for an hour or more, testing a tree nothing will merge. On 2026-12-17 five
such runs held the Windows NPU pool while 28 Windows test jobs waited. Nor
does Build and Test: each merge_group run has a concurrency group of its own
(a run id), so a newer entry's run never replaces an older one's.

mq-sweep.yml runs this every ten minutes. It cancels every run that meets all
of the following:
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


def sweep(api, repository: str, dry_run: bool = False, now: Optional[datetime] = None,
          emit: Optional[Callable[[str], None]] = None) -> tuple[list, list]:
    """(the ids of the runs cancelled, a line per run looked at). emit gets
    each line as it is made (main prints them), so a cancel is on record
    even if a later call fails."""
    now = now or datetime.now(timezone.utc)
    cancelled, lines, seen = [], [], set()

    class Lines(list):
        def append(self, line):
            super().append(line)
            if emit:
                emit(line)
    lines = Lines()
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
        if head and head == run.get("head_sha"):
            lines.append(f"run {run_id}: {branch} is the queue's, kept")
            continue
        why = f"the queue dropped {branch}" if not head else \
            f"the queue made {branch} again, at {head[:10]}, not this run's {str(run.get('head_sha'))[:10]}"
        if dry_run:
            lines.append(f"run {run_id}: would cancel, {why}")
            continue
        try:
            code = api.cancel(run_id)
        except SweepError as exc:
            lines.append(f"::warning::run {run_id}: not cancelled, {exc}; {why}")
            continue
        if code in (200, 202):
            cancelled.append(run_id)
            lines.append(f"run {run_id}: cancelled, {why}")
        elif code == 409:
            lines.append(f"run {run_id}: not cancelled, it is finishing already (HTTP 409)")
        else:
            lines.append(f"::warning::run {run_id}: cancelling it failed (HTTP {code}); {why}")
    return cancelled, lines


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository", required=True, help="owner/name")
    parser.add_argument("--dry-run", action="store_true", help="Say what would be cancelled, cancel nothing.")
    args = parser.parse_args(argv)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        print("::error::no GH_TOKEN or GITHUB_TOKEN")
        return 2
    try:
        cancelled, _ = sweep(Api(args.repository, token), args.repository, args.dry_run,
                             emit=lambda line: print(line, flush=True))
    except SweepError as exc:
        print(f"::error::{exc}")
        return 1
    print(f"{'dry run: ' if args.dry_run else ''}cancelled {len(cancelled)} run(s) of dropped queue entries"
          + (f": {', '.join(map(str, cancelled))}" if cancelled else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
