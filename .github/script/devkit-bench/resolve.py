#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Decides what the dev-kit benches (devkit-bench.yml) bench, on a
GitHub-hosted runner.

    resolve.py write-plan    --out plan.json --head-sha S --package-sha S
                             --builds lin-xrt=success,lin-hrx=failure,...
                             --engines success|failure|skipped
                             [--families a,b] [--xclbin-models JSON]
                             [--bench-models JSON] [--xclbins devkit-xclbins]
    resolve.py find-build    --repo R --head-sha S [--run-id N] [--ref R]
                             [--wait-minutes 200] --plan-out plan.json
                             [--artifacts-out artifacts.json]
    resolve.py find-baseline --repo R [--out baseline.json]
    resolve.py fetch-baseline --repo R --ref SHA --out baseline.json
    resolve.py plan          --plan plan.json [--artifacts artifacts.json]
                             --mode pr|nightly|refresh|dispatch
                             [--runtimes lin-xrt,lin-hrx] [--models a,b]
                             [--baseline baseline.json] [--no-force]

Build and Test (build-and-test.yml) calls devkit-bench.yml in the same run,
after its builds: write-plan turns what it passes (the touched families,
the models whose kernels were rebuilt, which portable packages and dev-kit
builds succeeded) into the plan; their artifacts are in this run.

find-build is the dispatch path only (rebenching an earlier Build and Test
run): it finds that run and waits (polling) for it to complete. The run must
be of .github/workflows/build-and-test.yml in this repository, for exactly
this head commit (a run id given is checked the same way), the newest such
run, completed with success or failure. On main (--ref refs/heads/main),
which moves often, a run id given may also be this repository's Build and
Test push run on main for an earlier commit: one whose head is an ancestor
of the dispatched commit (git merge-base --is-ancestor in --repo-root, which
needs the history: devkit-bench.yml checks out with fetch-depth 0). The
plan, and so everything that names the benched commit, then has the run's
head, not the dispatched commit: the packages and dev-kit builds benched
are that run's. Its plan is derived from the
artifacts it uploaded and its devkit-engines job's result
(plan_from_artifacts), with write-plan's rules: a runtime benches when its
package is there and the engines built (then with that runtime's dev-kit
libraries, which must be there too) or were not asked for; the kernels when
devkit-xclbins is there. A run that built neither engines nor kernels has
nothing of the dev kit to bench. Outputs run-id, ok, head-sha and reason;
the run's artifact list goes to --artifacts-out.

find-baseline reads the baseline from the ci-baselines branch
(devkit-bench/baseline.json at the branch's commit, which it outputs as
baseline-ref, writing the file to --out), which devkit-bench-baseline.yml
alone writes. Without the branch it falls back to the newest unexpired
devkit-bench-baseline artifact uploaded by a scheduled run on main of this
repository (Build and Test's, or devkit-bench.yml's before it was called
from there) that completed (success, or failure: see baseline_run_ok), not a
fork's or a branch's run with the same workflow name. Outputs
baseline-source (branch, artifact or ""), baseline-ref, baseline-run-id and
baseline-sha. fetch-baseline writes the branch's file at a given commit, so
the report job compares with exactly what resolve read.

plan reads the plan (validated field by field), picks the models
(select_models.py) and builds the bench matrix: one entry per runtime and
model, with the package, dev-kit libraries and kernels that runtime's
overlay takes. A runtime whose package or libraries did not build, or
(dispatch, with --artifacts) whose artifacts expired, is left out with a
reason. Nightly, the bench runs only if main changed what it measures
since the commit the latest baseline benched (source_changed: dev-kit engine or
kernel source, or the dev-kit binaries and HRX runtime main ships), or with
no baseline; otherwise the previous one stands. A dispatch benches
regardless (it was asked for); only a dispatch with --no-force and no
--models follows the nightly rule. The dev-kit full refresh (refresh)
benches the whole assigned set, uncapped, every engine overlaid, whatever
changed; --models assigned selects the same set for a dispatch (a
baseline dispatch).
Outputs bench, matrix, docvqa, head-sha, reason, and a summary on
$GITHUB_STEP_SUMMARY.

The token (GITHUB_TOKEN, actions: read) is sent to api.github.com only.
Standard library only.
"""
from __future__ import annotations

import argparse
import base64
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import select_models  # noqa: E402

API = "https://api.github.com"
BUILD_WORKFLOW = ".github/workflows/build-and-test.yml"
BENCH_WORKFLOW = ".github/workflows/devkit-bench.yml"
# Whose scheduled runs upload the nightly baseline: Build and Test's, which
# calls devkit-bench.yml, and devkit-bench.yml's own from before that (their
# artifacts last 90 days).
BASELINE_WORKFLOWS = (BUILD_WORKFLOW, BENCH_WORKFLOW)
BASELINE_ARTIFACT = "devkit-bench-baseline"
# The baseline's home: a data branch only devkit-bench-baseline.yml writes
# (with the dev-kit swap App's token; a ruleset holds everyone else off).
BASELINE_BRANCH = "ci-baselines"
BASELINE_PATH = "devkit-bench/baseline.json"
# What main ships of the dev kit besides its source: a nightly benches when
# any of these changed since the baseline's commit (source_changed).
SHIPPED_DEVKIT = re.compile(r"^(src/lib/|src/xclbins/|hrx-integration/)")
MAIN_REF = "refs/heads/main"
SHA = re.compile(r"^[0-9a-f]{40}$")
REPO = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
ARTIFACT = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
FAMILY = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# key -> (os, runtime). The keys of the plan's "builds".
RUNTIMES = {"lin-xrt": ("linux", "xrt"), "lin-hrx": ("linux", "hrx"),
            "win-xrt": ("windows", "xrt"), "win-hrx": ("windows", "hrx")}
# key -> Build and Test's portable package artifact ({sha}: that run's
# github.sha, the merge commit on a pull request).
PACKAGES = {"lin-xrt": "portable", "lin-hrx": "HRX-portable",
            "win-xrt": "fastflowlm-windows-{sha}", "win-hrx": "HRX-fastflowlm-windows-{sha}"}
XCLBINS_ARTIFACT = "devkit-xclbins"
JOB_RESULTS = ("success", "failure", "cancelled", "skipped")
PR_RUNTIMES = ("lin-xrt", "lin-hrx")
NIGHTLY_RUNTIMES = ("lin-xrt", "lin-hrx")
WEEKLY_RUNTIMES = ("win-xrt",)


class PlanError(ValueError):
    pass


# ── GitHub API ───────────────────────────────────────────────────────────────

def api_get(path: str, params: Optional[dict] = None) -> dict:
    url = f"{API}/{path.lstrip('/')}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
        "Authorization": f"Bearer {os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN', '')}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_jobs(repo: str, run_id: int) -> list[dict]:
    out, page = [], 1
    while True:
        data = api_get(f"repos/{repo}/actions/runs/{run_id}/jobs",
                       {"filter": "latest", "per_page": 100, "page": page})
        batch = data.get("jobs") or []
        out += batch
        if len(batch) < 100:
            return out
        page += 1


def list_artifacts(repo: str, run_id: int) -> list[dict]:
    out, page = [], 1
    while True:
        data = api_get(f"repos/{repo}/actions/runs/{run_id}/artifacts", {"per_page": 100, "page": page})
        batch = data.get("artifacts") or []
        out += batch
        if len(batch) < 100:
            return out
        page += 1


# ── Pure selection ───────────────────────────────────────────────────────────

def _full_name(obj) -> str:
    return (obj or {}).get("full_name", "") if isinstance(obj, dict) else ""


def libs_artifact(key: str) -> str:
    return f"devkit-libs-{key}"


def run_matches(run: dict, *, repo: str, head_sha: str) -> bool:
    """Whether a run is this repository's Build and Test, from this
    repository's branch, for exactly this head commit."""
    return (run.get("path") == BUILD_WORKFLOW and _full_name(run.get("repository")) == repo
            and _full_name(run.get("head_repository")) == repo
            and SHA.match(str(run.get("head_sha") or "")) is not None
            and run.get("head_sha") == head_sha)


def main_push_run(run: dict, *, repo: str) -> bool:
    """Whether a run is this repository's Build and Test run of main, a push
    or the nightly (whatever its commit: see find_build_ok). The nightly
    builds every portable package, which a push run often does not: it is
    the run a baseline dispatch benches."""
    return (run.get("path") == BUILD_WORKFLOW and _full_name(run.get("repository")) == repo
            and _full_name(run.get("head_repository")) == repo and run.get("event") in ("push", "schedule")
            and run.get("head_branch") == "main" and SHA.match(str(run.get("head_sha") or "")) is not None)


def is_ancestor(repo_root: Path, ancestor: str, commit: str) -> bool:
    """Whether ancestor is commit or one of its ancestors, in repo_root's
    history (False when either is not there)."""
    proc = subprocess.run(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", ancestor, commit],
                          capture_output=True)
    return proc.returncode == 0


def find_build_ok(run: dict, *, repo: str, head_sha: str, ref: str, repo_root: Path) -> bool:
    """Whether a dispatch may bench a run it names: this repository's Build
    and Test for exactly the dispatched commit (run_matches), or, for a
    dispatch on main only, its push run on main for that commit or an
    ancestor of it (main moves on while a run builds and tests)."""
    if run_matches(run, repo=repo, head_sha=head_sha):
        return True
    return (ref == MAIN_REF and main_push_run(run, repo=repo)
            and is_ancestor(repo_root, run["head_sha"], head_sha))


def pick_build_run(runs: list[dict], **match) -> Optional[dict]:
    hits = [r for r in runs if run_matches(r, **match)]
    return max(hits, key=lambda r: (r.get("run_number", 0), r.get("run_attempt", 0))) if hits else None


def artifact_index(artifacts: list[dict]) -> dict[str, dict]:
    """name -> the newest artifact of that name (id, expired, size)."""
    out: dict[str, dict] = {}
    for a in sorted(artifacts, key=lambda a: a.get("id", 0)):
        name = a.get("name")
        if isinstance(name, str):
            out[name] = {"id": a.get("id"), "expired": bool(a.get("expired")),
                         "size": a.get("size_in_bytes", 0)}
    return out


def usable_artifact(index: dict, name: str) -> bool:
    return bool(name) and name in index and not index[name]["expired"]


def baseline_run_ok(run: dict, repo: str) -> bool:
    """A scheduled run on this repository's main of a workflow that uploads
    the baseline (BASELINE_WORKFLOWS). A failed one counts: a model's failed
    bench (or a product test) fails the run, and report.py only takes a
    model's usable results into the baseline (an upsert), so its artifact is
    as good as a successful run's; a cancelled run's is not."""
    return (run.get("path") in BASELINE_WORKFLOWS and _full_name(run.get("repository")) == repo
            and _full_name(run.get("head_repository")) == repo and run.get("event") == "schedule"
            and run.get("head_branch") == "main" and run.get("conclusion") in ("success", "failure"))


def pick_baseline(artifacts: list[dict], runs: dict[int, dict], repo: str) -> Optional[dict]:
    """The newest unexpired baseline artifact whose run baseline_run_ok."""
    for a in sorted(artifacts, key=lambda a: a.get("created_at") or "", reverse=True):
        if a.get("name") != BASELINE_ARTIFACT or a.get("expired"):
            continue
        run_id = (a.get("workflow_run") or {}).get("id")
        run = runs.get(run_id)
        if run is not None and baseline_run_ok(run, repo):
            return {"artifact_id": a.get("id"), "run_id": run_id, "head_sha": run.get("head_sha")}
    return None


def _str(plan: dict, key: str, pattern: re.Pattern, allow_empty: bool = True) -> str:
    value = plan.get(key, "")
    if not isinstance(value, str) or (value and not pattern.match(value)) or (not value and not allow_empty):
        raise PlanError(f"{key}: unexpected value {str(value)[:80]!r}")
    return value


def _list(value, pattern: re.Pattern, what: str) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value or "[]")
        except ValueError as exc:
            raise PlanError(f"{what}: not JSON") from exc
    if not isinstance(value, list) or not all(isinstance(v, str) and pattern.match(v) for v in value):
        raise PlanError(f"{what}: expected a list of names")
    return value


def parse_plan(plan) -> dict:
    """The plan, validated; raises PlanError."""
    if not isinstance(plan, dict) or plan.get("schema") != 1:
        raise PlanError("not a schema 1 devkit-bench plan")
    out = {
        "bench": plan.get("bench") in (True, "true"),
        "head_sha": _str(plan, "head_sha", SHA, allow_empty=False),
        "families": [f for f in str(plan.get("families") or "").split(",") if f],
        "xclbin_models": _list(plan.get("xclbin_models", []), select_models.MODEL_ID, "xclbin_models"),
        "bench_models": None,
        "xclbins": _str(plan, "xclbins", ARTIFACT),
        "builds": {},
    }
    if not all(FAMILY.match(f) for f in out["families"]):
        raise PlanError("families: unexpected value")
    if plan.get("bench_models") not in (None, ""):
        out["bench_models"] = _list(plan["bench_models"], select_models.MODEL_ID, "bench_models")
    builds = plan.get("builds")
    if not isinstance(builds, dict):
        raise PlanError("builds: expected an object")
    for key, b in builds.items():
        if key not in RUNTIMES or not isinstance(b, dict):
            raise PlanError(f"builds: unexpected entry {str(key)[:40]!r}")
        out["builds"][key] = {"ok": b.get("ok") in (True, "true"),
                              "package": _str(b, "package", ARTIFACT, allow_empty=False),
                              "libs": _str(b, "libs", ARTIFACT)}
    return out


def write_plan(*, head_sha: str, package_sha: str, builds: dict, engines: str, families: str = "",
               xclbin_models: str = "[]", bench_models: str = "", xclbins: str = "") -> dict:
    """The plan of this Build and Test run, from what it passes to
    devkit-bench.yml: builds maps a runtime key to its portable package
    build's result, engines is devkit-engines' result. A runtime is ok when
    its package built and the engines built (all four, or none) or were not
    asked for; its libraries count only when the engines built."""
    libs_ok = engines == "success"
    out = {"schema": 1, "bench": True, "head_sha": head_sha, "families": families,
           "xclbin_models": xclbin_models or "[]", "bench_models": bench_models, "xclbins": xclbins,
           "builds": {}}
    for key, result in builds.items():
        if key not in RUNTIMES or result not in JOB_RESULTS:
            raise PlanError(f"builds: unexpected entry {str(key)[:40]!r}={str(result)[:20]!r}")
        out["builds"][key] = {"ok": result == "success" and engines in ("success", "skipped"),
                              "package": PACKAGES[key].format(sha=package_sha),
                              "libs": libs_artifact(key) if libs_ok else ""}
    return out


def engines_result(jobs: list[dict]) -> str:
    """devkit-engines' result in a Build and Test run, from its jobs (the
    caller job "devkit-engines" when skipped, the called workflow's
    "devkit-engines / ..." jobs when it ran): skipped, success, or failure
    (any of them failed, was cancelled or did not finish)."""
    mine = [j for j in jobs if isinstance(j, dict) and isinstance(j.get("name"), str)
            and (j["name"] == "devkit-engines" or j["name"].startswith("devkit-engines / "))]
    if all(j.get("conclusion") == "skipped" for j in mine):
        return "skipped"
    if all(j.get("conclusion") in ("success", "skipped") for j in mine):
        return "success"
    return "failure"


def engines_built(jobs: list[dict]) -> Optional[set]:
    """The runtimes (PACKAGES keys) whose devkit-engines job ran in a Build
    and Test run: "devkit-engines / lin-xrt", ".. / win-hrx" and so on, not
    skipped. A runtime devkit-engines was not asked for (devkit_runtimes:
    an HRX pin change builds no XRT engine) has its job skipped or, a
    Windows matrix leg, none."""
    names = {j["name"]: j.get("conclusion") for j in jobs
             if isinstance(j, dict) and isinstance(j.get("name"), str)}
    if not any(f"devkit-engines / {k}" in names for k in PACKAGES):
        return None  # no per-runtime engine job listed: every runtime, as before
    return {k for k in PACKAGES if names.get(f"devkit-engines / {k}") not in (None, "skipped")}


def plan_from_artifacts(index: dict, head_sha: str, engines: str, built: Optional[set] = None) -> dict:
    """The plan of an earlier Build and Test run (dispatch), from what it
    uploaded and devkit-engines' result there, with write_plan's rules: a
    runtime whose package is there is benched when the engines were not
    asked for, or built and its dev-kit libraries are there; never over a
    failed engine build. The kernels when devkit-xclbins is there. Which
    families and kernels the change touched is not known: a dispatch names
    its models, or gets the nightly selection. built: the runtimes whose
    engine job ran (engines_built); a runtime outside it benches its
    package as built, as when no engines were asked for. None: all."""
    builds = {}
    for key, pattern in PACKAGES.items():
        names = [n for n in index if re.fullmatch(pattern.format(sha="[0-9a-f]{40}"), n)]
        if not names:
            continue
        name = sorted(names)[-1]
        asked = built is None or key in built
        libs = libs_artifact(key) if engines == "success" and asked else ""
        builds[key] = {"ok": usable_artifact(index, name) and engines in ("success", "skipped")
                       and (not libs or usable_artifact(index, libs)),
                       "package": name, "libs": libs}
    return {"schema": 1, "bench": True, "head_sha": head_sha, "families": "", "xclbin_models": "[]",
            "bench_models": "", "builds": builds,
            "xclbins": XCLBINS_ARTIFACT if usable_artifact(index, XCLBINS_ARTIFACT) else ""}


def build_matrix(plan: dict, index: Optional[dict], runtimes: list[str], models: list[dict],
                 all_families: set, overlay_all: bool) -> tuple[list[dict], list[str]]:
    """(matrix entries, notes about runtimes left out). index is the run's
    artifacts (dispatch: another run's, which may have expired); None for
    this run's own, which its builds just uploaded. overlay_all (nightly,
    dispatch): every engine's library goes over the package, as the plan's
    families are those of a pull request."""
    notes, entries = [], []
    for key in runtimes:
        b = plan["builds"].get(key)
        if b is None or not b["ok"]:
            notes.append(f"{key}: its package or dev-kit libraries did not build; not benched")
            continue
        missing = [n for n in (b["package"], b["libs"], plan["xclbins"])
                   if n and index is not None and not usable_artifact(index, n)]
        if missing:
            notes.append(f"{key}: artifacts missing or expired ({', '.join(missing)}): push or re-run "
                         f"Build and Test; not benched")
            continue
        os_name, runtime = RUNTIMES[key]
        # The overlay replaces the engines serving these families; without
        # libraries (a kernel-only change) it replaces none.
        families = sorted(all_families) if overlay_all else plan["families"]
        for m in models:
            entries.append({"key": key, "os": os_name, "runtime": runtime, "package": b["package"],
                            "libs": b["libs"], "xclbins": plan["xclbins"],
                            "families": ",".join(families) if b["libs"] else "",
                            "model": m["model"], "safe": select_models_safe(m["model"]), "vlm": m["vlm"]})
    return entries, notes


def select_models_safe(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


ASSIGNMENT = "flm-dev-kit/FLM_Xclbin/kernel_assignment.json"


def read_data(repo_root: Path, path: str, ref: str = "") -> str:
    """A data file the model selection reads: from the checkout, or, with
    ref, from that commit (git show; data only, never code)."""
    if not ref:
        return (repo_root / path).read_text(encoding="utf-8")
    if not SHA.match(ref):
        raise OSError(f"not a commit sha: {ref!r}")
    proc = subprocess.run(["git", "-C", str(repo_root), "show", f"{ref}:{path}"], capture_output=True)
    if proc.returncode != 0:
        raise OSError(f"{path} at {ref[:10]}: {proc.stderr.decode('utf-8', 'replace').strip()}")
    return proc.stdout.decode("utf-8")


def load_maps(repo_root: Path, ref: str = "") -> tuple[dict, "select_models.changes.DevkitEngines", dict]:
    """The catalog, engines.json and kernel_assignment.json the selection uses."""
    changes = select_models.changes
    catalog = changes.load_catalog(read_data(repo_root, changes.MODEL_LIST, ref))
    engines = changes.DevkitEngines.parse(read_data(repo_root, changes.DEVKIT_ENGINES, ref))
    assignment = json.loads(read_data(repo_root, ASSIGNMENT, ref))
    return catalog, engines, assignment


def source_changed(repo_root: Path, base: str, head: str) -> tuple[bool, str]:
    """Whether main changed what the benches measure between two of its
    commits: dev-kit engine or kernel source (changes.is_bench_source), or
    the dev-kit binaries and HRX runtime it ships (SHIPPED_DEVKIT). Not
    changes.py's devkit_bench: on main a swap commit commits what was built,
    so after_swap finds nothing to stage, and the nightly would bench only
    when the newest dev-kit change came after the newest swap."""
    proc = subprocess.run(["git", "-C", str(repo_root), "diff", "--name-only", "--no-renames", base, head],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        return True, f"git diff {base[:10]}..{head[:10]} failed: benching"
    units = select_models.changes.load_build_units(repo_root)
    files = [f for f in proc.stdout.splitlines() if f]
    hit = next((f for f in files if select_models.changes.is_bench_source(f, units) or SHIPPED_DEVKIT.match(f)),
               None)
    if hit is None:
        return False, "no dev-kit source, binary or HRX runtime change"
    more = sum(1 for f in files if select_models.changes.is_bench_source(f, units) or SHIPPED_DEVKIT.match(f)) - 1
    return True, f"{hit}" + (f" and {more} more" if more else "") + " changed"


# ── Commands ─────────────────────────────────────────────────────────────────

def write_outputs(values: dict) -> None:
    for k, v in values.items():
        print(f"{k}={v}")
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in values.items())


def step_summary(text: str) -> None:
    print(text)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")


def cmd_write_plan(args) -> int:
    """This run's plan, from the inputs Build and Test passed."""
    try:
        if not SHA.match(args.head_sha) or not SHA.match(args.package_sha):
            raise PlanError("bad --head-sha or --package-sha")
        if args.engines not in JOB_RESULTS:
            raise PlanError(f"--engines: unexpected value {args.engines[:20]!r}")
        builds = dict(item.split("=", 1) for item in args.builds.split(",") if "=" in item)
        plan = write_plan(head_sha=args.head_sha, package_sha=args.package_sha, builds=builds,
                          engines=args.engines, families=args.families, xclbin_models=args.xclbin_models,
                          bench_models=args.bench_models, xclbins=args.xclbins)
        parse_plan(plan)
    except PlanError as exc:
        print(f"::error::bench plan: {exc}")
        return 2
    Path(args.out).write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(json.dumps(plan, indent=1))
    return 0


def cmd_find_build(args) -> int:
    """Dispatch: the Build and Test run whose artifacts to bench."""
    if not REPO.match(args.repo) or not SHA.match(args.head_sha) or (args.run_id and not args.run_id.isdigit()):
        print("::error::bad --repo, --head-sha or --run-id")
        return 2
    deadline = time.monotonic() + args.wait_minutes * 60
    while True:
        if args.run_id:
            candidate = api_get(f"repos/{args.repo}/actions/runs/{int(args.run_id)}")
            run = candidate if find_build_ok(candidate, repo=args.repo, head_sha=args.head_sha, ref=args.ref,
                                             repo_root=Path(args.repo_root)) else None
            if run is None:
                reason = "run is not this repository's Build and Test run for this commit"
                if args.ref == MAIN_REF:
                    reason += " nor its push run on main for an earlier commit of main"
                write_outputs({"ok": "false", "run-id": "", "reason": reason})
                return 0
        else:
            runs = api_get(f"repos/{args.repo}/actions/workflows/build-and-test.yml/runs",
                           {"per_page": 100, "head_sha": args.head_sha})
            run = pick_build_run(runs.get("workflow_runs") or [], repo=args.repo, head_sha=args.head_sha)
        if run is not None and run.get("status") == "completed":
            break
        if time.monotonic() >= deadline:
            write_outputs({"ok": "false", "run-id": "", "reason": "no completed Build and Test run for "
                           f"{args.head_sha[:10]} within {args.wait_minutes:g} min"})
            return 0
        time.sleep(args.poll_seconds)
    conclusion = run.get("conclusion")
    if conclusion not in ("success", "failure"):
        write_outputs({"ok": "false", "run-id": str(run["id"]),
                       "reason": f"Build and Test run {run['id']} concluded {conclusion}"})
        return 0
    index = artifact_index(list_artifacts(args.repo, run["id"]))
    if args.artifacts_out:
        Path(args.artifacts_out).write_text(json.dumps(index), encoding="utf-8")
    jobs = list_jobs(args.repo, run["id"])
    engines = engines_result(jobs)
    plan = plan_from_artifacts(index, run["head_sha"], engines, engines_built(jobs))
    if not plan["builds"]:
        write_outputs({"ok": "false", "run-id": str(run["id"]),
                       "reason": f"Build and Test run {run['id']} uploaded no portable package"})
        return 0
    if engines == "skipped" and not plan["xclbins"]:
        write_outputs({"ok": "false", "run-id": str(run["id"]),
                       "reason": f"Build and Test run {run['id']} built no dev-kit engines or kernels"})
        return 0
    Path(args.plan_out).write_text(json.dumps(plan, indent=1), encoding="utf-8")
    # The run's head, which on main may be an earlier commit than the
    # dispatched one: its packages and dev-kit builds are what is benched.
    earlier = f" of {run['head_sha'][:10]}" if run["head_sha"] != args.head_sha else ""
    write_outputs({"ok": "true", "run-id": str(run["id"]), "head-sha": run["head_sha"],
                   "reason": f"Build and Test run {run['id']}{earlier}"})
    return 0


class BaselineUnreadable(Exception):
    """The ci-baselines branch could not be read (not: it is not there)."""


def _baseline_get(path: str, params: Optional[dict] = None):
    """api_get for the baseline: None on a 404, retried on any other
    failure (5xx, a rate limit, a dropped connection), then
    BaselineUnreadable: only a missing branch or file means no baseline."""
    for attempt in range(3):
        try:
            return api_get(path, params)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            err = exc
        except (OSError, http.client.HTTPException, ValueError) as exc:
            err = exc
        time.sleep(5 * (attempt + 1))
    raise BaselineUnreadable(f"{path}: {err}")


def fetch_branch_baseline(repo: str, ref: str) -> Optional[bytes]:
    """BASELINE_PATH at ref (a commit of BASELINE_BRANCH) through the
    contents and blobs API; None when it is not there, BaselineUnreadable
    when it cannot be read."""
    meta = _baseline_get(f"repos/{repo}/contents/{BASELINE_PATH}", {"ref": ref})
    if not isinstance(meta, dict) or not isinstance(meta.get("sha"), str):
        return None
    blob = _baseline_get(f"repos/{repo}/git/blobs/{meta['sha']}")
    try:
        return base64.b64decode(blob["content"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BaselineUnreadable(f"{BASELINE_PATH} at {ref[:10]}: {exc}") from exc


def write_baseline_file(data: bytes, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(data)


def cmd_fetch_baseline(args) -> int:
    """The baseline at --ref (a commit find-baseline named), for the report
    job. --required (a run that writes the next baseline): a baseline that
    cannot be read fails, so the next is never built on nothing."""
    if not SHA.match(args.ref):
        print("::error::--ref must be a full commit id")
        return 2
    try:
        data = fetch_branch_baseline(args.repo, args.ref)
    except BaselineUnreadable as exc:
        data, why = None, f"cannot read {BASELINE_PATH} at {args.ref[:10]} ({exc})"
    else:
        why = f"no {BASELINE_PATH} at {args.ref[:10]}"
    if data is None:
        if args.required:
            print(f"::error::{why}: the next baseline is not built on nothing")
            return 1
        print(f"::warning::{why}: compared with nothing")
        return 0
    write_baseline_file(data, args.out)
    return 0


def cmd_find_baseline(args) -> int:
    """The baseline: BASELINE_BRANCH's (source branch, ref its commit), else
    the newest baseline artifact of a scheduled run on main (source artifact,
    run-id its run), else none. With --out, the branch's file is written
    there (the artifact's is downloaded by the workflow). Only a missing
    branch falls back to the artifact: a branch that cannot be read fails
    with --required (the nightly gate and a baseline run need the branch's),
    else gives no baseline (a pull request is then compared with nothing)."""
    try:
        branch = _baseline_get(f"repos/{args.repo}/branches/{BASELINE_BRANCH}")
        ref = ((branch or {}).get("commit") or {}).get("sha") if isinstance(branch, dict) else ""
        data = fetch_branch_baseline(args.repo, ref) if SHA.match(ref or "") else None
    except BaselineUnreadable as exc:
        if args.required:
            print(f"::error::cannot read the {BASELINE_BRANCH} branch: {exc}")
            return 1
        print(f"::warning::cannot read the {BASELINE_BRANCH} branch ({exc}): compared with nothing")
        write_outputs({"baseline-source": "", "baseline-ref": "", "baseline-sha": "", "baseline-run-id": ""})
        return 0
    if data is not None:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parsed = {}
        parsed = parsed if isinstance(parsed, dict) else {}
        if args.out:
            write_baseline_file(data, args.out)
        sha = parsed.get("sha") if isinstance(parsed.get("sha"), str) and SHA.match(parsed["sha"]) else ""
        run_id = parsed.get("run_id")
        write_outputs({"baseline-source": "branch", "baseline-ref": ref, "baseline-sha": sha,
                       "baseline-run-id": str(run_id) if isinstance(run_id, int) and run_id > 0 else ""})
        return 0
    data = api_get(f"repos/{args.repo}/actions/artifacts", {"name": BASELINE_ARTIFACT, "per_page": 30})
    artifacts = data.get("artifacts") or []
    runs: dict[int, dict] = {}
    for a in artifacts:
        run_id = (a.get("workflow_run") or {}).get("id")
        if isinstance(run_id, int) and run_id not in runs and not a.get("expired"):
            runs[run_id] = api_get(f"repos/{args.repo}/actions/runs/{run_id}")
    found = pick_baseline(artifacts, runs, args.repo)
    write_outputs({"baseline-source": "artifact" if found else "", "baseline-ref": "",
                   "baseline-run-id": str(found["run_id"]) if found else "",
                   "baseline-sha": (found or {}).get("head_sha") or ""})
    return 0


def cmd_plan(args) -> int:
    repo_root = Path(args.repo_root).resolve()
    no = {"bench": "false", "matrix": "[]", "docvqa": "false"}
    try:
        plan = parse_plan(json.loads(Path(args.plan).read_text(encoding="utf-8")))
        index = json.loads(Path(args.artifacts).read_text(encoding="utf-8")) if args.artifacts else None
    except (OSError, ValueError) as exc:
        write_outputs({**no, "reason": f"unreadable plan: {exc}"})
        step_summary(f"### Dev-kit bench\n\nNot benched: unreadable plan ({exc}).")
        return 0
    force = args.mode == "dispatch" and args.force
    if not plan["bench"] and not force:
        write_outputs({**no, "reason": "no dev-kit engine or kernel source to bench"})
        step_summary("### Dev-kit bench\n\nNot benched: no dev-kit engine or kernel source changed.")
        return 0

    notes = []
    requested = [m.strip() for m in args.models.split(",") if m.strip()]
    # "assigned": every benchable model of the kernel assignment, as the
    # full refresh selects (a baseline dispatch), uncapped.
    every_assigned = requested == ["assigned"]
    if every_assigned:
        requested = []
    # A pull request benches because its change is source (Build and Test's
    # changes devkit-bench); the nightly only when the source changed since
    # the baseline. A dispatch was asked for: it benches unless it opted
    # out of force and named no models.
    if args.mode == "nightly" or (args.mode == "dispatch" and not force and not requested and not every_assigned):
        base = ""
        if args.baseline and Path(args.baseline).is_file():
            try:
                base = str(json.loads(Path(args.baseline).read_text(encoding="utf-8")).get("sha") or "")
            except ValueError:
                base = ""
        if SHA.match(base):
            changed, why = source_changed(repo_root, base, plan["head_sha"])
            if not changed:
                write_outputs({**no, "reason": f"no dev-kit engine or kernel source change since the "
                               f"baseline's {base[:10]}: the previous baseline stands"})
                step_summary(f"### Dev-kit bench ({args.mode})\n\nNot benched: nothing to bench changed "
                             f"between the baseline's `{base[:10]}` and `{plan['head_sha'][:10]}`; "
                             f"the previous baseline stands.")
                return 0
            notes.append(f"changed since the baseline's {base[:10]}: {why}")
        else:
            notes.append("no baseline yet: benching the assigned set")

    # The scripts are the base's, so a pull request cannot change how it is
    # judged. The data they select from is the benched commit's with
    # --data-from-head: a model the pull request adds is only in its catalog
    # and engines.json, and is benched like the NPU tests test it. Without
    # that commit (a fork's head is not fetched) the base's data is used.
    # A dispatch always selects from the benched commit's data: on main it
    # may bench an earlier push run, whose packages hold that commit's
    # models and engines, not the dispatched commit's. Its checkout has the
    # whole history (find-build checked the ancestry in it), so a map it
    # cannot read there fails the plan rather than select from another
    # commit's.
    catalog = None
    if args.data_from_head or args.mode == "dispatch":
        try:
            catalog, engines, assignment = load_maps(repo_root, plan["head_sha"])
        except (OSError, ValueError) as exc:
            if args.mode == "dispatch":
                write_outputs({**no, "reason": f"cannot read the catalog or dev-kit maps of the benched "
                               f"{plan['head_sha'][:10]}: {exc}"})
                return 1
            notes.append(f"the catalog and dev-kit maps of {plan['head_sha'][:10]} are not readable "
                         f"({exc}): selecting from the base's")
    if catalog is None:
        try:
            catalog, engines, assignment = load_maps(repo_root)
        except (OSError, ValueError) as exc:
            write_outputs({**no, "reason": f"cannot read the catalog or dev-kit maps: {exc}"})
            return 1
    if every_assigned:
        mode = "refresh"
    elif requested:
        mode = "dispatch"
    elif args.mode == "dispatch":
        # Which families and kernels the build changed is not known here.
        mode = "nightly"
    else:
        mode = args.mode
    chosen = select_models.select(mode=mode, catalog=catalog, engines=engines, assignment=assignment,
                                  families=plan["families"], xclbin_models=plan["xclbin_models"],
                                  xclbin_bench_models=plan["bench_models"], requested=requested,
                                  rotation=int(time.time() // 86400))
    runtimes = [r.strip() for r in args.runtimes.split(",") if r.strip()]
    bad = [r for r in runtimes if r not in RUNTIMES]
    if bad:
        write_outputs({**no, "reason": f"unknown runtimes: {', '.join(bad)}"})
        return 2
    all_families = engines.all_families() if engines else set()
    entries, more = build_matrix(plan, index, runtimes, chosen["models"], all_families,
                                 overlay_all=mode != "pr")
    notes += more
    if chosen["dropped"]:
        what = "other nights' turn" if mode == "nightly" else "over the cap, not benched"
        notes.append(f"{what}: {', '.join(chosen['dropped'])}")
    if chosen["skipped"]:
        notes.append(f"not benchable here (not in the NPU catalog, or embedding/ASR/decision): "
                     f"{', '.join(chosen['skipped'])}")
    bench = bool(entries)
    lines = [f"### Dev-kit bench ({args.mode})", "",
             f"- Build and Test head `{plan['head_sha'][:10]}`; runtimes: {', '.join(runtimes)}",
             f"- Models: {', '.join(m['model'] for m in chosen['models']) or 'none'}"]
    lines += [f"- {n}" for n in notes]
    if not bench:
        lines.append("- Nothing to bench.")
    step_summary("\n".join(lines))
    write_outputs({"bench": str(bench).lower(), "matrix": json.dumps(entries, separators=(",", ":")),
                   "docvqa": str(any(e["vlm"] for e in entries)).lower(),
                   "head-sha": plan["head_sha"],
                   "reason": "; ".join(notes) or "benching"})
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("write-plan")
    p.add_argument("--out", required=True)
    p.add_argument("--head-sha", required=True, help="the commit benched")
    p.add_argument("--package-sha", required=True, help="the run's github.sha (Windows package names)")
    p.add_argument("--builds", required=True, help="key=result,... of the portable package builds")
    p.add_argument("--engines", required=True, help="devkit-engines' result")
    p.add_argument("--families", default="")
    p.add_argument("--xclbin-models", default="[]")
    p.add_argument("--bench-models", default="")
    p.add_argument("--xclbins", default="")
    p = sub.add_parser("find-build")
    p.add_argument("--repo", required=True)
    p.add_argument("--head-sha", required=True)
    p.add_argument("--run-id", default="")
    p.add_argument("--ref", default="", help="the dispatch's github.ref: on main, --run-id may be the "
                   "push run of an ancestor of --head-sha")
    p.add_argument("--repo-root", default=str(HERE.parents[2]), help="a checkout with --head-sha's history")
    p.add_argument("--wait-minutes", type=float, default=200)
    p.add_argument("--poll-seconds", type=float, default=60)
    p.add_argument("--plan-out", required=True)
    p.add_argument("--artifacts-out", default="")
    p = sub.add_parser("find-baseline")
    p.add_argument("--repo", required=True)
    p.add_argument("--out", default="", help="write the branch's baseline.json here")
    p.add_argument("--required", action="store_true", help="fail when the branch cannot be read")
    p = sub.add_parser("fetch-baseline")
    p.add_argument("--repo", required=True)
    p.add_argument("--ref", required=True, help="the commit of the baseline branch find-baseline named")
    p.add_argument("--out", required=True)
    p.add_argument("--required", action="store_true", help="fail without the baseline (a run writing the next)")
    p = sub.add_parser("plan")
    p.add_argument("--plan", required=True)
    p.add_argument("--artifacts", default="", help="another run's artifact list (dispatch)")
    p.add_argument("--mode", choices=("pr", "nightly", "refresh", "dispatch"), required=True)
    p.add_argument("--runtimes", default=",".join(PR_RUNTIMES))
    p.add_argument("--models", default="")
    p.add_argument("--baseline", default="")
    p.add_argument("--force", action=argparse.BooleanOptionalAction, default=True,
                   help="dispatch: bench even with no source change since the baseline (default); "
                        "the nightly ignores it")
    p.add_argument("--data-from-head", action="store_true",
                   help="select from the benched commit's catalog, engines.json and "
                        "kernel_assignment.json (git show), not the checkout's")
    p.add_argument("--repo-root", default=str(HERE.parents[2]))
    args = ap.parse_args(argv)
    return {"write-plan": cmd_write_plan, "find-build": cmd_find_build, "find-baseline": cmd_find_baseline,
            "fetch-baseline": cmd_fetch_baseline, "plan": cmd_plan}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
