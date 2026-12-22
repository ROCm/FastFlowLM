#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Finds the Build and Test run on main whose packages a pull request can
test instead of building its own.

    reuse_main.py --repository <owner/name> [--head HEAD] [--max-commits N]
                  [--github-output]

Build and Test's changes job runs main's copy of it (git archive
origin/main, python3 -I, --repo the job's checkout), never the pull
request's, on a pull request whose changed files no product package is
built from as main's copy of changes.py judges them (changes.py
--build-judge build "false": the npu_test harness, its suites, CI scripts
no build uses, the code that decides the reuse, docs, ...), while the
repository variable CI_REUSE_MAIN_PACKAGES is "on". The run tests
refs/pull/<n>/merge: main as it is now plus the pull request. Main's
packages stand in for its own only when the two would be the same bytes,
so a candidate is a commit C on the first-parent history of the merge
commit (main's, newest first, at most --max-commits of them) such that:

  - no file a package is built from changed between C and the merge commit
    (changes.binary_files on git diff C HEAD: the pull request's files and
    whatever main gained since C, judged as main's copy judges them: the
    code that decides the reuse is none, nor is the CI no build runs,
    build-and-test.yml one only when a job that builds a package changed).
    The walk stops at the first C that fails this, since every older
    commit is behind that change too;
  - a Build and Test run of this repository (not a fork's), on branch
    main, for a push or the schedule (the nightly, the weekly run), has
    head_sha C;
  - in that run's latest attempt every build job the NPU test jobs install
    from (BUILD_JOBS: Linux and Windows, XRT and HRX) completed with
    success. The run itself may still be going or have failed in a test;
  - it holds every artifact those jobs install (ARTIFACTS: portable,
    HRX-portable, fastflowlm-windows-<C>, HRX-fastflowlm-windows-<C>),
    none expired or expiring within MIN_LIFETIME (a test job may queue for
    hours before it downloads).

Outputs run-id (the run) and sha (C, which the Windows artifact names
carry), or nothing: then the pull request builds its own packages, as it
always did. A GitHub API or git failure is the same as finding nothing; the
script never fails the job.

Standard library only; its tests are test_reuse_main.py.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import changes  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = "build-and-test.yml"
EVENTS = ("push", "schedule")
# How far back main's first-parent history is searched. Almost every push
# to main builds (only one made of files that build and test nothing does
# not), so the newest commit with packages is normally the first or the
# second; the walk also stops at the first change a package is built from.
MAX_COMMITS = 20
# The jobs (name prefixes, as GitHub lists a called workflow's jobs) that
# build what the NPU test jobs install, and the artifacts they upload; {sha}
# is the run's head commit.
BUILD_JOBS = ("Linux XRT portable / build", "Linux HRX portable / build",
              "Windows XRT / build", "Windows HRX / build")
ARTIFACTS = ("portable", "HRX-portable", "fastflowlm-windows-{sha}", "HRX-fastflowlm-windows-{sha}")
# An artifact must outlive the resolve by this much: the pull request's test
# jobs download it after the NPU queue (hours at worst) and the gate.
MIN_LIFETIME = timedelta(hours=24)
RETRY_PAUSES = (5, 15)


class ReuseError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Api:
    """The GitHub REST calls this script makes. The tests replace it with a
    fake of the same methods."""

    def __init__(self, repository: str, token: str, base: str = "https://api.github.com"):
        self.repository, self.token, self.base = repository, token, base

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base}/repos/{self.repository}/{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json", "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "reuse-main"})
        # No redirect is followed: it would carry the token elsewhere.
        opener = urllib.request.build_opener(_NoRedirect)
        for pause in (*RETRY_PAUSES, None):
            try:
                with opener.open(req, timeout=60) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as exc:
                code = getattr(exc, "code", None)
                if pause is None or (code is not None and code < 500):
                    raise ReuseError(f"GitHub API {path}: {exc}") from None
                time.sleep(pause)
        raise ReuseError(f"GitHub API {path}: no answer")

    def _paged(self, path: str, key: str, params: dict, pages: int, per_page: int = 100) -> list:
        out = []
        for page in range(1, pages + 1):
            items = self._get(path, {**params, "per_page": per_page, "page": page}).get(key, [])
            out += items
            if len(items) < per_page:
                break
        return out

    def main_runs(self) -> list:
        """The newest Build and Test runs on branch main, newest first."""
        return self._paged(f"actions/workflows/{WORKFLOW}/runs", "workflow_runs", {"branch": "main"}, 2)

    def jobs(self, run_id: int) -> list:
        # 30 a page: GitHub answers 502 to 100 of a large run's jobs
        # (devkit_swap.py JOBS_PER_PAGE).
        return self._paged(f"actions/runs/{run_id}/jobs", "jobs", {"filter": "latest"}, 20, per_page=30)

    def artifacts(self, run_id: int) -> list:
        return self._paged(f"actions/runs/{run_id}/artifacts", "artifacts", {}, 5)


def git(repo: Path, *args: str) -> Optional[str]:
    try:
        res = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(repo), *args],
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError:
        return None
    return res.stdout if res.returncode == 0 else None


def first_parents(repo: Path, head: str, count: int) -> Optional[list]:
    """head and its first parents, newest first (head itself is the merge
    commit, on no branch; its first parent is main's tip)."""
    out = git(repo, "rev-list", "--first-parent", f"--max-count={count + 1}", head)
    return None if out is None else out.split()


def build_inputs_since(repo: Path, commit: str, head: str) -> Optional[list]:
    """The files a package is built from that changed between commit and
    head, as main's copy judges them (this script runs as main's copy);
    None when git cannot tell."""
    out = git(repo, "diff", "--name-only", "--no-renames", commit, head)
    if out is None:
        return None
    return changes.binary_files([l for l in out.splitlines() if l.strip()], repo, judged=True,
                                git=changes.Git(repo, commit, head))


def _time(text: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None


def run_problem(api, run: dict, repository: str, now: datetime) -> Optional[str]:
    """Why a run's packages cannot be used, or None when they can."""
    if (run.get("repository") or {}).get("full_name") != repository \
            or (run.get("head_repository") or {}).get("full_name") != repository:
        return "not a run of this repository's own branch"
    if run.get("head_branch") != "main" or run.get("event") not in EVENTS:
        return f"a {run.get('event')} run on {run.get('head_branch')}, not a push or schedule run on main"
    jobs = api.jobs(run["id"])
    for prefix in BUILD_JOBS:
        mine = [j for j in jobs if str(j.get("name", "")).startswith(prefix)]
        if not mine:
            return f"no {prefix} job (the run built nothing)"
        bad = [j for j in mine if j.get("status") != "completed" or j.get("conclusion") != "success"]
        if bad:
            return f"{bad[0].get('name')}: {bad[0].get('status')}/{bad[0].get('conclusion')}"
    have = {a.get("name"): a for a in api.artifacts(run["id"])}
    for pattern in ARTIFACTS:
        name = pattern.format(sha=run["head_sha"])
        art = have.get(name)
        if art is None:
            return f"no artifact {name}"
        expires = _time(art.get("expires_at", ""))
        if art.get("expired") or expires is None or expires - now < MIN_LIFETIME:
            return f"artifact {name} expired or expires at {art.get('expires_at')}"
    return None


def resolve(api, repo: Path, repository: str, head: str = "HEAD", max_commits: int = MAX_COMMITS,
            now: Optional[datetime] = None, log: Callable[[str], None] = print) -> Optional[dict]:
    """{"run-id", "sha"} of the main run whose packages the pull request
    tests, or None (it builds its own)."""
    now = now or datetime.now(timezone.utc)
    commits = first_parents(repo, head, max_commits)
    if not commits:
        log("reuse: git cannot list main's history here: building")
        return None
    head_sha = commits[0]
    runs = api.main_runs()
    by_sha: dict = {}
    for run in runs:
        by_sha.setdefault(run.get("head_sha"), []).append(run)
    for commit in commits:
        inputs = build_inputs_since(repo, commit, head_sha)
        if inputs is None:
            log(f"reuse: git cannot diff {commit[:10]}..{head_sha[:10]}: building")
            return None
        if inputs:
            log(f"reuse: {inputs[0]} changed since {commit[:10]} and packages are built from it: "
                "no main run before it can stand in; building")
            return None
        for run in by_sha.get(commit, []):
            problem = run_problem(api, run, repository, now)
            if problem is None:
                log(f"reuse: run {run['id']} ({run['event']}, {commit[:10]}) built every package the "
                    "test jobs install, and nothing a package is built from changed since: testing those")
                return {"run-id": str(run["id"]), "sha": commit}
            log(f"reuse: run {run['id']} ({commit[:10]}): {problem}")
    log(f"reuse: no usable main run in the last {max_commits} commits of main: building")
    return None


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository", required=True, help="owner/name of this repository")
    parser.add_argument("--head", default="HEAD", help="The commit under test (the pull request's merge commit).")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--max-commits", type=int, default=MAX_COMMITS)
    parser.add_argument("--github-output", action="store_true")
    args = parser.parse_args(argv)
    token = os.environ.get("GH_TOKEN", "")
    try:
        found = resolve(Api(args.repository, token), args.repo, args.repository, args.head, args.max_commits)
    except ReuseError as exc:
        print(f"::warning::reuse: {exc}; building the pull request's own packages")
        found = None
    if found and args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in found.items())
    print(f"run-id={found['run-id'] if found else ''}")
    print(f"sha={found['sha'] if found else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
