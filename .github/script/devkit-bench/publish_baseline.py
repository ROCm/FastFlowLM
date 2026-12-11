#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Publishes the dev-kit bench baseline to the ci-baselines branch
(devkit-bench/baseline.json), for devkit-bench-baseline.yml.

    publish_baseline.py find-swap --repo R --before SHA --after SHA [--repo-root DIR]
    publish_baseline.py publish --repo R (--results DIR --swap-run N --tested SHA [--pr N]
                                          | --baseline FILE --run-id N --source nightly|dispatch)

find-swap: the newest dev-kit swap commit (Devkit-Swap-Run and
Devkit-Swap-Tested trailers) among the commits a push to main brought in
(git log before..after, so a merge's second parent's history counts too;
before all zeros or unknown: after alone). Outputs found, run-id (the Build
and Test run whose staged binaries the swap committed, and whose benches
measured them), tested (the commit that run built) and pr (the pull request
the push merged, from the API's commit-to-pull-request map; "" when none).

publish merges one of two inputs into the branch's baseline:
  a merged pull request's bench results (--results: that swap run's
  devkit-bench-result-* artifacts): report.py's rules for what counts (an
  accuracy run that was usable and asked every question; a perf run that
  succeeded), each number recording its pull request, run and the tested
  commit, and as its order the publishing run's id (GITHUB_RUN_ID), so a
  nightly that started before the merge (benching main without it) does
  not replace it, and one that started after does. Perf rows replace the same contexts only: a pull request benches
  to 8k, so a nightly's longer contexts stay. The baseline's top-level sha
  (the commit the nightly gate compares with) is left as it is: a pull
  request benches a few models, not the set;
  a nightly's or a baseline dispatch's baseline.json (--baseline): written
  from the branch as it was when that run started, so it is merged number
  by number, the one from the newer run winning (run ids grow), and its
  top-level sha, run_id and updated taken when its run is the newer.
The branch file is read and written with the contents API, the blob sha
as a lock: a write that lost a race (409/422) is retried from a fresh read,
so concurrent publishers never drop each other's numbers. No change, no
commit. The token (GH_TOKEN) is the App's, contents: write.

Standard library only (and report.py, compare.py, machine.py beside it).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import report  # noqa: E402

API = "https://api.github.com"
BRANCH = "ci-baselines"
PATH = "devkit-bench/baseline.json"
SHA = re.compile(r"^[0-9a-f]{40}$")
REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SWAP_RUN = re.compile(r"^Devkit-Swap-Run: (\d+)\s*$", re.M)
SWAP_TESTED = re.compile(r"^Devkit-Swap-Tested: ([0-9a-f]{40})\s*$", re.M)
ATTEMPTS = 5


class Conflict(Exception):
    """The branch moved between the read and the write."""


# ── GitHub API ───────────────────────────────────────────────────────────────

def api(method: str, path: str, body: Optional[dict] = None) -> dict:
    req = urllib.request.Request(f"{API}/{path.lstrip('/')}", method=method,
                                 data=json.dumps(body).encode() if body is not None else None, headers={
        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
        "Authorization": f"Bearer {os.environ.get('GH_TOKEN', '')}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code in (409, 422) and method == "PUT":
            raise Conflict(str(exc)) from exc
        raise
    return json.loads(data) if data else {}


def read_branch(repo: str) -> tuple[dict, Optional[str]]:
    """(the branch's baseline, parsed; its blob sha), ({}, None) when absent."""
    try:
        meta = api("GET", f"repos/{repo}/contents/{PATH}?ref={BRANCH}")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}, None
        raise
    blob = api("GET", f"repos/{repo}/git/blobs/{meta['sha']}")
    try:
        data = json.loads(base64.b64decode(blob["content"]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        data = {}
    return data, meta["sha"]


def write_branch(repo: str, data: dict, sha: Optional[str], message: str) -> None:
    body = {"message": message, "branch": BRANCH,
            "content": base64.b64encode(dump(data).encode("utf-8")).decode("ascii")}
    if sha:
        body["sha"] = sha
    api("PUT", f"repos/{repo}/contents/{PATH}", body)


def dump(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


# ── Merging ──────────────────────────────────────────────────────────────────

def _run(leaf) -> int:
    """A number's place in time. A nightly's is its run id (the run started
    after every pull request merged before it); a merged pull request's is
    the id of the run that published it (order), started at the merge, not
    its swap run's, which may be days older than a nightly that benched
    main without it."""
    leaf = leaf or {}
    return leaf.get("order") or leaf.get("run_id") or 0


def merge_pr(base: dict, results: list[dict], *, run_id: int, tested: str, pr: Optional[int],
             order: int) -> dict:
    """base (parsed) with a merged pull request's usable results, where no
    newer number is there (a republish of an older merge changes nothing)."""
    new = json.loads(json.dumps(base))
    new["entries"] = new.get("entries") or {}
    where = {"sha": tested, "run_id": run_id, **({"pr": pr} if pr else {}), **({"order": order} if order else {})}
    for r in results:
        entry = new["entries"].setdefault(r["key"], {}).setdefault(r["model"], {})
        for bench, s in r["acc"].items():
            if s["usable"] and not s["partial"] and _run(where) >= _run(entry.get(bench)):
                entry[bench] = {**{k: v for k, v in s.items() if k not in ("usable", "partial")}, **where}
        perf = r["perf"]
        if (perf and perf["status"].get("devkit") == "ok" and perf["devkit"] and report.machine.valid_kind(r["kind"])
                and _run(where) >= _run((entry.get("perf") or {}).get(r["kind"]))):
            kinds = entry.setdefault("perf", {})
            rows = compare.perf_rows_from_json((kinds.get(r["kind"]) or {}).get("rows"))
            rows.update(perf["devkit"])
            kinds[r["kind"]] = {"rows": compare.perf_rows_to_json(rows), **where}
        if not entry:
            del new["entries"][r["key"]][r["model"]]
            if not new["entries"][r["key"]]:
                del new["entries"][r["key"]]
    return new


def merge_baseline(base: dict, incoming: dict) -> dict:
    """base with incoming's numbers where incoming's run is the newer."""
    new = json.loads(json.dumps(base))
    new["entries"] = new.get("entries") or {}
    for key, models in incoming.get("entries", {}).items():
        for model, entry in models.items():
            mine = new["entries"].setdefault(key, {}).setdefault(model, {})
            for bench in compare.ACC_KEYS:
                if bench in entry and _run(entry[bench]) >= _run(mine.get(bench)):
                    mine[bench] = entry[bench]
            for kind, p in (entry.get("perf") or {}).items():
                kinds = mine.setdefault("perf", {})
                if _run(p) >= _run(kinds.get(kind)):
                    kinds[kind] = p
    if (incoming.get("run_id") or 0) >= (base.get("run_id") or 0):
        for field in ("sha", "run_id", "updated"):
            if incoming.get(field):
                new[field] = incoming[field]
    new["schema"] = 1
    return new


def publish(repo: str, change, message: str) -> str:
    """Read, merge (change: parsed base -> new), write; retried on a lost race."""
    for attempt in range(ATTEMPTS):
        raw, sha = read_branch(repo)
        base = report.parse_baseline(raw) if raw else report.parse_baseline({"schema": 1})
        new = report.parse_baseline(change(base))
        new["updated"] = new.get("updated") or time.strftime("%Y-%m-%d", time.gmtime())
        if sha and new == base:
            return "unchanged"
        try:
            write_branch(repo, new, sha, message)
            return "written"
        except Conflict:
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"publish_baseline: the branch kept moving; gave up after {ATTEMPTS} attempts")


# ── find-swap ────────────────────────────────────────────────────────────────

def find_swap(repo_root: Path, before: str, after: str) -> Optional[dict]:
    """The newest swap commit's run and tested commit in before..after."""
    rng = after if not SHA.match(before or "") or set(before) == {"0"} else f"{before}..{after}"
    proc = subprocess.run(["git", "-C", str(repo_root), "log", "--format=%H%x00%B%x01", rng],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    for record in proc.stdout.split("\x01"):
        if "\x00" not in record:
            continue
        _, body = record.split("\x00", 1)
        runs, tested = SWAP_RUN.findall(body), SWAP_TESTED.findall(body)
        if runs and tested:
            # A squash merge's message holds every swap of the branch: the last is the newest.
            return {"run_id": int(runs[-1]), "tested": tested[-1]}
    return None


def merged_pr(repo: str, commit: str) -> Optional[int]:
    try:
        pulls = api("GET", f"repos/{repo}/commits/{commit}/pulls")
    except (urllib.error.URLError, ValueError):
        return None
    numbers = [p.get("number") for p in pulls if isinstance(p, dict) and p.get("merged_at")]
    return numbers[0] if numbers and isinstance(numbers[0], int) else None


def write_outputs(values: dict) -> None:
    for k, v in values.items():
        print(f"{k}={v}")
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in values.items())


def cmd_find_swap(args) -> int:
    if not REPO.match(args.repo) or not SHA.match(args.after):
        print("::error::bad --repo or --after")
        return 2
    swap = find_swap(Path(args.repo_root), args.before, args.after)
    if swap is None:
        write_outputs({"found": "false", "run-id": "", "tested": "", "pr": ""})
        return 0
    pr = merged_pr(args.repo, args.after)
    write_outputs({"found": "true", "run-id": str(swap["run_id"]), "tested": swap["tested"],
                   "pr": str(pr) if pr else ""})
    return 0


def cmd_publish(args) -> int:
    if not REPO.match(args.repo):
        print("::error::bad --repo")
        return 2
    if args.results:
        if not (compare.count(args.swap_run) and SHA.match(args.tested or "")):
            print("::error::--results needs --swap-run and --tested")
            return 2
        results = report.load_results(Path(args.results))
        if not results:
            print("::warning::publish_baseline: no bench results from the swap run (none benched, or "
                  "expired): nothing to publish")
            return 0
        run_id, pr = compare.count(args.swap_run), compare.count(args.pr)
        order = compare.count(os.environ.get("GITHUB_RUN_ID")) or 0
        what = f"pull request #{pr}" if pr else f"swap of {args.tested[:10]}"
        outcome = publish(args.repo, lambda base: merge_pr(base, results, run_id=run_id, tested=args.tested, pr=pr,
                                                           order=order),
                          f"devkit-bench baseline: {what} merged (Build and Test run {run_id}, "
                          f"{len(results)} result(s))")
    else:
        run_id = compare.count(args.run_id)
        incoming = report.parse_baseline(report.read_json(Path(args.baseline)))
        if not run_id or not incoming["entries"]:
            print("publish_baseline: no usable baseline to publish")
            return 0
        outcome = publish(args.repo, lambda base: merge_baseline(base, incoming),
                          f"devkit-bench baseline: {args.source} run {run_id}")
    print(f"publish_baseline: {outcome}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("find-swap")
    p.add_argument("--repo", required=True)
    p.add_argument("--before", default="")
    p.add_argument("--after", required=True)
    p.add_argument("--repo-root", default=".")
    p = sub.add_parser("publish")
    p.add_argument("--repo", required=True)
    p.add_argument("--results", default="")
    p.add_argument("--swap-run", default="")
    p.add_argument("--tested", default="")
    p.add_argument("--pr", default="")
    p.add_argument("--baseline", default="")
    p.add_argument("--run-id", default="")
    p.add_argument("--source", choices=("nightly", "dispatch"), default="nightly")
    args = ap.parse_args(argv)
    if args.cmd == "publish" and bool(args.results) == bool(args.baseline):
        ap.error("publish needs exactly one of --results and --baseline")
    return {"find-swap": cmd_find_swap, "publish": cmd_publish}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
