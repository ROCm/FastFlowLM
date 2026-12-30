#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Whether CPU Tests may skip the push of a dev-kit swap commit to a pull request.

    swap_gate.py --head <sha> --repository <owner/name> [--repo-root <checkout>]
                 [--workflow cpu-tests.yml] [--github-output]

cpu-tests.yml's swap-gate job runs it on a pull request's run, in a
checkout of the pull request's head (--head; not the merge commit GitHub
tests, whose parents are main and the head) and of its parent, commits and
trees only. A swap commit, which devkit_swap.py fetch makes for the dev-kit
auto-swap's App or for a person, changes only the engine libraries and
kernels Build and Test built and NPU-tested, and CPU Tests' run on the
commit before it tested the code: its own run need not test that again.
skip=true only when all of these hold:
  - the head has exactly one Devkit-Swap-Run trailer, a run id, and exactly
    one Devkit-Swap-Tested trailer, a 40-hex commit (git's %(trailers),
    keys matched exactly, as devkit_swap.py's verify reads them);
  - its only parent is that tested commit;
  - against it, the head changes at least one file and only dev-kit
    builds: files under src/lib/ and src/xclbins/ (git diff --no-renames: a
    file moved there from elsewhere is also a deletion elsewhere) but the
    third-party ones, which no swap commit holds (devkit_swap.py's
    third_party(): the runtime libraries directly under src/lib/, which
    oga-hipep-windows runs with, and THIRD_PARTY);
  - the newest pull_request run of --workflow on the tested commit, of any
    status, completed and concluded success. fetch checks Build and Test's
    run, not this one, so a swapped commit may have failed CPU Tests; with
    no run (its paths filter started none) nothing tested its code here;
    and a newer run still going (a re-run, or the run this push cancels)
    has not passed yet.
Anything else is skip=false, with the reason, and so is any error (git, the
GitHub API, a timeout): the gate fails open, and every job runs. The
trailers are the author's text; what the gate trusts is the diff and the
run, and the bytes are Build and Test's to check (devkit_swap.py verify and
check run there on the same push).

Prints the decision. With --github-output, writes skip=true or skip=false
to $GITHUB_OUTPUT, and nothing else there (a reason can quote a path, which
is anyone's text), and the decision to $GITHUB_STEP_SUMMARY. Exits 0
whatever it decides.

Standard library only, and no import of the scripts beside it: the job
checks out this file alone. Its tests are test_swap_gate.py.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

# devkit_swap.py's trailers, their values' formats, where it writes the
# binaries and the files there that are no dev-kit build (its THIRD_PARTY,
# devkit_check.py's CATALOG_ALLOW under src/lib/), copied rather than
# imported (test_swap_gate.py holds them equal).
TRAILER_RUN = "Devkit-Swap-Run"
TRAILER_TESTED = "Devkit-Swap-Tested"
RUN_ID = re.compile(r"^[1-9][0-9]{0,19}$")
SHA1 = re.compile(r"^[0-9a-f]{40}$")
BINARY_ROOTS = ("src/lib/", "src/xclbins/")
THIRD_PARTY = frozenset({"src/lib/xrt/libaiebu.a", "src/lib/xrt/aiebu_static.lib"})

WORKFLOW = "cpu-tests.yml"
REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
WORKFLOW_FILE = re.compile(r"^[A-Za-z0-9_.-]+\.ya?ml$")
# A git command or an API request that takes longer has failed. The job's
# timeout-minutes bounds the whole gate; every job runs after either.
GIT_TIMEOUT = 60
API_TIMEOUT = 30
# A server error or a dropped connection is retried after these pauses; a
# client error (4xx) or a redirect is an answer.
RETRY_PAUSES = (5, 15)
RETRY_CODES = frozenset({500, 502, 503, 504})
# The paths a reason names, at most, and the characters of one.
SHOWN = 3
SHOWN_CHARS = 200
CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class GateError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Api:
    """The one GitHub REST call the gate makes. The tests replace it with a
    fake of the same method."""

    def __init__(self, repository: str, token: str, base: str = "https://api.github.com"):
        self.repository, self.token, self.base = repository, token, base

    def runs(self, workflow: str, sha: str) -> list:
        """The pull_request runs of workflow on sha, of any status (a newer
        one still going counts): one page, as a commit has one or two."""
        params = {"head_sha": sha, "event": "pull_request", "exclude_pull_requests": "true", "per_page": 100}
        url = (f"{self.base}/repos/{self.repository}/actions/workflows/{workflow}/runs?"
               f"{urllib.parse.urlencode(params)}")
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                   "User-Agent": "swap-gate"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        # No redirect is followed: urllib would send the token to wherever it
        # points (a moved repository answers 301).
        opener = urllib.request.build_opener(_NoRedirect)
        for pause in (*RETRY_PAUSES, None):
            try:
                with opener.open(urllib.request.Request(url, headers=headers), timeout=API_TIMEOUT) as resp:
                    body = resp.read()
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_CODES or pause is None:
                    raise GateError(f"GitHub API: HTTP {exc.code}") from None
            # OSError covers URLError, timeouts, resets and ssl.SSLError;
            # HTTPException a cut-off or garbled answer (IncompleteRead,
            # BadStatusLine).
            except (OSError, http.client.HTTPException) as exc:
                if pause is None:
                    raise GateError(f"GitHub API: {type(exc).__name__}: {exc}") from None
            time.sleep(pause)
        try:
            data = json.loads(body.decode("utf-8"))
        except ValueError:
            raise GateError("GitHub API: an answer that is not JSON") from None
        runs = data.get("workflow_runs") if isinstance(data, dict) else None
        if not isinstance(runs, list):
            raise GateError("GitHub API: no workflow_runs in the answer")
        return runs


def git(repo: Path, *args: str) -> str:
    try:
        res = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(repo), *args],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=GIT_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GateError(f"git {args[0]}: {exc}") from None
    if res.returncode != 0:
        raise GateError(f"git {args[0]}: {res.stderr.strip() or f'exit {res.returncode}'}")
    return res.stdout


def trailers(repo: Path, commit: str) -> dict[str, list[str]]:
    """key -> values of commit's trailers, as devkit_swap.py's Git.trailers
    reads them."""
    found: dict[str, list[str]] = {}
    for line in git(repo, "log", "-1", "--format=%(trailers:only,unfold)", commit, "--").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            found.setdefault(key.strip(), []).append(value.strip())
    return found


def parents(repo: Path, commit: str) -> list[str]:
    out = git(repo, "rev-list", "--parents", "-n", "1", commit, "--").split()
    if not out or out[0] != commit:
        raise GateError(f"git rev-list: {commit[:10]} is not in the checkout")
    return out[1:]


def changed(repo: Path, old: str, new: str) -> list[str]:
    """The paths new changes against old. Trees only, so a blob:none clone
    fetches nothing: no rename detection, which would read the files, and
    which would show a file moved into src/lib/ by its new name alone."""
    out = git(repo, "diff", "--name-only", "--no-renames", "-z", old, new, "--")
    return [p for p in out.split("\0") if p]


def clean(text: str) -> str:
    """text on one line: a path is anyone's text, and a line of a step's log
    that starts with :: is a workflow command."""
    return CONTROL.sub("?", text)


def shown(paths: list[str]) -> str:
    out = ", ".join(clean(p)[:SHOWN_CHARS] for p in paths[:SHOWN])
    return out + (f" and {len(paths) - SHOWN} more" if len(paths) > SHOWN else "")


def dev_kit_build(path: str) -> bool:
    """Whether path is a file a swap commit may hold: under BINARY_ROOTS and
    no third-party file (devkit_swap.py's third_party())."""
    if not path.startswith(BINARY_ROOTS) or path in THIRD_PARTY:
        return False
    return not (path.startswith("src/lib/") and "/" not in path[len("src/lib/"):])


def newest(runs: list, sha: str) -> Optional[dict]:
    """The newest pull_request run on sha among runs, whatever its status, or
    None."""
    mine = [r for r in runs if isinstance(r, dict) and r.get("head_sha") == sha
            and r.get("event") == "pull_request"]
    if not mine:
        return None
    return max(mine, key=lambda r: (str(r.get("created_at") or ""),
                                    r.get("id") if isinstance(r.get("id"), int) else 0))


def decide(repo: Path, head: str, api, workflow: str = WORKFLOW) -> tuple[bool, str]:
    """(skip, why) for the pull request's head in the checkout at repo.
    Raises GateError when git or the API fails."""
    if not SHA1.match(head):
        return False, f"--head {head!r} is not a 40-hex commit"
    found = trailers(repo, head)
    run, tested = found.get(TRAILER_RUN, []), found.get(TRAILER_TESTED, [])
    if not run and not tested:
        return False, f"{head[:10]} is no dev-kit swap commit (no {TRAILER_RUN} or {TRAILER_TESTED} trailer)"
    if len(run) != 1 or len(tested) != 1 or not RUN_ID.match(run[0]) or not SHA1.match(tested[0]):
        return False, (f"{head[:10]} needs exactly one {TRAILER_RUN}: <run id> and one "
                       f"{TRAILER_TESTED}: <40-hex commit> trailer to be a swap commit")
    tested_sha = tested[0]
    have = parents(repo, head)
    if have != [tested_sha]:
        return False, (f"{head[:10]}'s parents ({', '.join(p[:10] for p in have) or 'none'}) are not "
                       f"its tested commit {tested_sha[:10]} alone")
    files = changed(repo, tested_sha, head)
    if not files:
        return False, f"{head[:10]} changes no file against its tested commit {tested_sha[:10]}"
    others = [p for p in files if not dev_kit_build(p)]
    if others:
        return False, (f"{head[:10]} changes {len(others)} file(s) no swap commit holds (outside src/lib/ and "
                       f"src/xclbins/, or third-party): {shown(others)}")
    last = newest(api.runs(workflow, tested_sha), tested_sha)
    if last is None:
        return False, (f"no pull_request run of {workflow} on the tested commit {tested_sha[:10]}: nothing "
                       "here tested its code")
    if last.get("status") != "completed":
        return False, (f"{workflow} run {last.get('id')} on the tested commit {tested_sha[:10]} is "
                       f"{last.get('status')}, not completed")
    if last.get("conclusion") != "success":
        return False, (f"{workflow} run {last.get('id')} on the tested commit {tested_sha[:10]} "
                       f"concluded {last.get('conclusion')}")
    return True, (f"{head[:10]} swaps in {len(files)} file(s) under src/lib/ and src/xclbins/ that Build and "
                  f"Test run {run[0]} built and tested on {tested_sha[:10]}, and {workflow} run "
                  f"{last.get('id')} passed on {tested_sha[:10]}")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--head", required=True, help="the pull request's head commit")
    parser.add_argument("--repository", required=True, help="owner/name of this repository")
    parser.add_argument("--repo-root", type=Path, default=Path("."),
                        help="a checkout holding the head and its parent (commits and trees are enough)")
    parser.add_argument("--workflow", default=WORKFLOW,
                        help="the workflow whose run on the tested commit must have passed")
    parser.add_argument("--github-output", action="store_true",
                        help="write skip=true|false to $GITHUB_OUTPUT and the decision to $GITHUB_STEP_SUMMARY")
    args = parser.parse_args(argv)
    try:
        if not REPOSITORY.match(args.repository) or not WORKFLOW_FILE.match(args.workflow):
            raise GateError(f"--repository {args.repository!r} or --workflow {args.workflow!r} is malformed")
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
        skip, why = decide(args.repo_root, args.head, Api(args.repository, token), args.workflow)
    except Exception as exc:  # fail open: whatever went wrong, every job runs
        skip, why = False, f"the gate failed ({type(exc).__name__}: {exc}), so every job runs"
    why, verdict = clean(why), "true" if skip else "false"
    print(f"swap gate: skip={verdict}: {why}")
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("swap gate: --github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"skip={verdict}\n")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            outcome = "every job skips" if skip else "every job runs"
            try:
                with open(summary, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(f"**Swap gate: skip={verdict}, {outcome}.** {why}\n")
            except OSError as exc:
                print(f"swap gate: cannot write the step summary: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
