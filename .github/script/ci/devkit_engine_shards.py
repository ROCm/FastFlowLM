#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Splits the dev kit's engine build (devkit-engines.yml) into shards, and
puts the shards' libraries back together.

    devkit_engine_shards.py plan --engines all|smoke|<csv> [--runtimes xrt,hrx]
                                 [--max-shards N] [--github-output]
    devkit_engine_shards.py assemble --key <os>-<runtime> --plan <json> --dir <dir> --out <dir>

plan: for each of the four builds (lin-xrt, lin-hrx, win-xrt, win-hrx), the
engines it builds after the shared priority units (build.sh's and
build.ps1's priority list, PRIORITY here): --engines "all" is every
detail/<name> with that OS's build file (a Makefile on Linux, as build.sh
looks for, a CMakeLists.txt on Windows, as build.ps1 does), a list is that
list. "smoke" (smoke_engines) is, of those "all" gives, the engines
devkit_engine_seconds.json measures fastest for that build, ties by name,
never a shared unit engines.json lists: one for an XRT build, two for an
HRX build (SMOKE_SHARDS), each its own shard (at most --max-shards). Build
and Test asks for it when only the dev-kit CI changed (changes.py
devkit_engines): on each OS one build is a single job and the other is
split into shards and assembled, the two shapes a pull request's own build
takes (an engines closure's, and every engine's or the HRX pin's). The
estimated seconds of any other build's engines (devkit_engine_seconds.json,
measured; an engine not listed there counts as the median of the listed
ones) give its number of shards: one per PER_SHARD_SECONDS of engine
build, at most --max-shards and at most one per engine. A build of one
shard is today's single job: it gets --engines as given ("smoke" as the
engines it picked) and uploads devkit-libs-<key> itself, and nothing is
assembled. More shards each build the priority units and their share of
the engines, split by LPT (longest first, each onto the least loaded shard;
ties by name and by shard number, so the plan is the same every time), and
upload devkit-engine-shard-<key>-<n>; the assemble job of that build then
merges them into devkit-libs-<key>.

Prints the plan as JSON, and with --github-output appends to $GITHUB_OUTPUT:
lin-xrt=, lin-hrx=, win= (strategy.matrix objects, {"include": [{name,
shard, engines[, runtime]}]}; shard is "" for a single job), assemble= (the
matrix of the builds to assemble, {"include": [{key, sparse}]}, sparse being
the extra path the assemble job checks out), assemble-needed= ("true" when
there is any) and plan= (the JSON). A runtime not in --runtimes keeps a
single-job entry (its job is skipped by the workflow) and is never
assembled. The step summary gets the estimate of each build, single and
sharded.

--max-shards: the repository variable CI_ENGINE_SHARDS when set, else
ENGINE_SHARDS (a tuning knob, here so that a change to it runs the dev-kit
builds on its own pull request: the smoke build alone, every engine in
shards beside engine source, changes.py ENGINE_BUILD_CI). 1 builds every
runtime in one job, as before the shards, the smoke build's too.

assemble: checks that <dir>/devkit-engine-shard-<key>-<n>/ (as
download-artifact lays them out) holds, for every shard n of <key>'s plan,
exactly the libraries of the priority units and of that shard's engines
(lib<name>.so on Linux; <name>.dll and <name>.lib on Windows, the library
devkit_check.py's unit_library reads from detail/<unit>), and copies them
into <out> flat, the priority units' from shard 1: the layout of today's
devkit-libs-<key>. Exit 1 with the reasons when a shard is missing or holds
anything else.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DLL = "flm-dev-kit/FLM_DLL"
SECONDS = HERE / "devkit_engine_seconds.json"

# build.sh's priority_dirs and build.ps1's $priority (test_devkit_engine_shards
# checks they agree): every shard builds them first.
PRIORITY = ("q4nx", "mha", "gemm", "dequant", "lm_head")
KEYS = ("lin-xrt", "lin-hrx", "win-xrt", "win-hrx")
# The build file build.sh (Linux) and build.ps1 (Windows) build a detail/
# directory by.
BUILD_FILE = {"lin": "Makefile", "win": "CMakeLists.txt"}
# Seconds of engine build per shard. From the measured medians: a shard
# repeats the job's setup, the priority units and the upload (1.4-1.9 min
# on Linux, 2.9-3.1 on Windows) and the split adds the assemble job (about
# a minute: devkit-xclbins' assemble, the same shape, takes 64 s) to the
# critical path, so a build under this many seconds of engines (all of
# a typical pull request's engines closure: one engine and its users, 0.5
# to 3 min) stays one job; every engine (14-24 min of engines) gets 4 to 6.
PER_SHARD_SECONDS = 240
# The most shards each engine build (lin-xrt, lin-hrx, win-xrt, win-hrx) is
# split into: a tuning knob. A change to it alone gets the smoke build on its
# pull request (this file is DEVKIT_CI, and ENGINE_BUILD_CI builds every
# engine only beside engine source), which splits and assembles the HRX
# builds, of two engines each; the split of every engine into this many
# shards is tested here (test_devkit_engine_shards.py) and run by the
# nightly, which builds every engine in shards.
ENGINE_SHARDS = 6
# The repository variable CI_ENGINE_SHARDS overrides ENGINE_SHARDS without a
# pull request (rollback value 1): a D7 switch, whose dates are in
# .github/ci/manifest.yml switches: (test_switches.py fails past its
# delete_by). Then devkit-engines.yml reads it no more; ENGINE_SHARDS stays.
MAX_SHARDS_LIMIT = 16
ENGINES_RX = re.compile(r"^[A-Za-z0-9_, ]+$")
ARTIFACT = "devkit-libs-{key}"
SHARD_ARTIFACT = "devkit-engine-shard-{key}-{n}"
# --engines for the smoke build (smoke_engines), and per runtime how many
# engines it builds, each its own shard. On each OS the XRT build is one
# job, as an engines closure builds, and the HRX build two shards and their
# assembly, as every engine and the HRX pin build (its shard 2 takes the
# restore-only caches: the HRX release, and on Windows the build
# dependencies). A change that breaks either shape fails its own pull
# request; with all four split, the single job would run nowhere before
# merge.
SMOKE = "smoke"
SMOKE_SHARDS = {"xrt": 1, "hrx": 2}
ENGINES_JSON = f"{DLL}/engines.json"


class ShardError(Exception):
    pass


def split_names(engines: str) -> list[str]:
    return [n for n in re.split(r"[,\s]+", engines) if n]


def detail_units(repo: Path, os_name: str) -> list[str]:
    """The detail/ directories the OS's build script builds (priority units
    included), sorted."""
    root = repo / DLL / "detail"
    return sorted(p.name for p in root.iterdir() if (p / BUILD_FILE[os_name]).is_file())


def shared_units(repo: Path) -> set:
    """The shared units engines.json lists ("shared": libraries the engines
    link, no engine of their own); empty when it cannot be read."""
    try:
        shared = json.loads((repo / ENGINES_JSON).read_text(encoding="utf-8")).get("shared")
    except (OSError, ValueError, AttributeError):
        return set()
    return {s for s in shared if isinstance(s, str)} if isinstance(shared, list) else set()


def smoke_engines(candidates: list, secs: dict, count: int) -> list[str]:
    """The engines of a smoke build, sorted: of candidates, the count with
    the fewest measured seconds (secs: unit_seconds of the build, an engine
    it does not list counting as the median), ties by name. Chosen from the
    timings, not named, so they follow the engines as they come and go."""
    default = secs.get(None, 0.0)
    return sorted(sorted(candidates, key=lambda n: (secs.get(n, default), n))[:count])


def engines_for(engines: str, repo: Path, os_name: str, secs: Optional[dict] = None,
                smoke_count: int = 1) -> list[str]:
    """The engines (after the priority units) a build of engines builds on
    os_name, sorted: every one for "all", the smoke_count fastest for
    "smoke" (smoke_engines; secs: unit_seconds of the build), else the list;
    ShardError as build.sh and build.ps1 reject a name."""
    if not ENGINES_RX.match(engines or ""):
        raise ShardError("engines must be detail/ directory names separated by commas, all or smoke")
    units = detail_units(repo, os_name)
    names = split_names(engines)
    if not names or names == ["all"]:
        return [u for u in units if u not in PRIORITY]
    if names == [SMOKE]:
        shared = shared_units(repo)
        candidates = [u for u in units if u not in PRIORITY and u not in shared]
        if len(candidates) < smoke_count:
            raise ShardError(f"{DLL}/detail has {len(candidates)} engines with a {BUILD_FILE[os_name]}: "
                             f"a smoke build needs {smoke_count}")
        return smoke_engines(candidates, secs or {}, smoke_count)
    for name in names:
        if name not in units:
            raise ShardError(f"engines names {name}, but {DLL}/detail/{name}/{BUILD_FILE[os_name]} does not exist")
    return sorted({n for n in names if n not in PRIORITY})


def load_seconds(path: Path = SECONDS) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in KEYS:
        entry = data.get(key)
        if not isinstance(entry, dict) or not isinstance(entry.get("units"), dict) or not entry["units"]:
            raise ShardError(f"{path.name}: no units for {key}")
    return data


def unit_seconds(seconds: dict, key: str) -> dict:
    """name -> seconds of key's units, and a default (the median) under None."""
    units = {n: float(s) for n, s in seconds[key]["units"].items()}
    units[None] = statistics.median(units.values())
    return units


def lpt(weights: dict, shards: int) -> list[list[str]]:
    """LPT: the heaviest name first (ties by name), each onto the least
    loaded shard (ties: the lowest number). Each shard's names sorted."""
    loads = [0.0] * shards
    out: list[list[str]] = [[] for _ in range(shards)]
    for name in sorted(weights, key=lambda n: (-weights[n], n)):
        i = min(range(shards), key=lambda s: (loads[s], s))
        loads[i] += weights[name]
        out[i].append(name)
    return [sorted(s) for s in out]


def shard_count(total: float, engines: int, max_shards: int) -> int:
    return max(1, min(max_shards, engines, math.ceil(total / PER_SHARD_SECONDS)))


def plan_key(key: str, engines: str, max_shards: int, seconds: dict, repo: Path) -> dict:
    """One build's plan: engines, the input its single job gets (the smoke
    build's engines for "smoke"), and its shards and estimate."""
    os_name, runtime = key.split("-")
    secs = unit_seconds(seconds, key)
    smoke = split_names(engines) == [SMOKE]
    names = engines_for(engines, repo, os_name, secs, SMOKE_SHARDS[runtime])
    weights = {n: secs.get(n, secs[None]) for n in names}
    total = sum(weights.values())
    # The smoke build: each engine its own shard, whatever it weighs.
    count = min(len(names), max_shards) if smoke else shard_count(total, len(names), max_shards)
    shards = lpt(weights, count) if count > 1 else [names]
    fixed = seconds[key].get("setup", 0) + seconds[key].get("tail", 0) \
        + sum(secs.get(u, secs[None]) for u in PRIORITY)
    loads = [sum(weights[n] for n in s) for s in shards]
    asked = ",".join(names) if smoke else engines
    return {"engines": asked, "shards": shards,
            "estimate": {"single": round(fixed + total), "sharded": round(fixed + max(loads, default=0)),
                         "runner": round(fixed * count + total)}}


def runtimes_of(runtimes: str) -> list[str]:
    names = [r for r in split_names(runtimes or "xrt,hrx") if r]
    if not names or any(r not in ("xrt", "hrx") for r in names):
        raise ShardError(f"runtimes must be xrt and/or hrx, comma-separated, not {runtimes!r}")
    return names


def plan(engines: str, runtimes: str, max_shards: int, repo: Path = REPO_ROOT,
         seconds: Optional[dict] = None) -> dict:
    if not 1 <= max_shards <= MAX_SHARDS_LIMIT:
        raise ShardError(f"the most shards must be a whole number from 1 to {MAX_SHARDS_LIMIT}, not {max_shards}")
    asked = runtimes_of(runtimes)
    seconds = load_seconds() if seconds is None else seconds
    keys = {}
    for key in KEYS:
        if key.split("-")[1] in asked:
            keys[key] = plan_key(key, engines, max_shards, seconds, repo)
    return {"max_shards": max_shards, "per_shard_seconds": PER_SHARD_SECONDS, "keys": keys}


def entries(key: str, planned: Optional[dict], engines: str) -> list[dict]:
    """key's build job entries: one per shard, or the single job's (the
    engines the plan gives it, engines as asked when key is not built)."""
    if not planned or len(planned["shards"]) == 1:
        return [{"name": key, "shard": "", "engines": planned["engines"] if planned else engines}]
    count = len(planned["shards"])
    return [{"name": f"{key} (shard {n} of {count})", "shard": str(n), "engines": ",".join(names)}
            for n, names in enumerate(planned["shards"], 1)]


def outputs(result: dict, engines: str) -> dict:
    keys = result["keys"]
    win = []
    for key in ("win-xrt", "win-hrx"):
        if key in keys:
            win += [dict(e, runtime=key.split("-")[1].upper()) for e in entries(key, keys[key], engines)]
    partial = split_names(engines) not in ([], ["all"])
    assemble = [{"key": key,
                 # The Linux singleton check of a partial build reads the rest from src/lib/<runtime>.
                 "sparse": f"src/lib/{key.split('-')[1]}" if key.startswith("lin-") and partial else DLL}
                for key, p in keys.items() if len(p["shards"]) > 1]
    compact = {"separators": (",", ":")}
    return {
        "lin-xrt": json.dumps({"include": entries("lin-xrt", keys.get("lin-xrt"), engines)}, **compact),
        "lin-hrx": json.dumps({"include": entries("lin-hrx", keys.get("lin-hrx"), engines)}, **compact),
        "win": json.dumps({"include": win}, **compact),
        "assemble": json.dumps({"include": assemble}, **compact),
        "assemble-needed": str(bool(assemble)).lower(),
        "plan": json.dumps(result, **compact),
    }


def summary(result: dict) -> str:
    lines = [f"### Dev-kit engine shards (at most {result['max_shards']}, "
             f"{result['per_shard_seconds']} s of engines each)", "",
             "| Build | Engines | Shards | Estimate, one job | Estimate, sharded | Runner minutes |",
             "|---|---|---|---|---|---|"]
    for key, p in result["keys"].items():
        e = p["estimate"]
        count = sum(len(s) for s in p["shards"])
        lines.append(f"| {key} | {count} | {len(p['shards'])} | {e['single'] / 60:.1f} min | "
                     f"{e['sharded'] / 60:.1f} min | {e['runner'] / 60:.1f} |")
    lines.append("")
    lines.append("Estimates from devkit_engine_seconds.json; the assemble job adds about a minute to a sharded build.")
    return "\n".join(lines) + "\n"


def max_shards_of(text: str) -> int:
    """--max-shards: CI_ENGINE_SHARDS when set (empty: ENGINE_SHARDS)."""
    text = (text or "").strip()
    if not text:
        return ENGINE_SHARDS
    if not text.isdigit():
        raise ShardError(f"CI_ENGINE_SHARDS must be a whole number from 1 to {MAX_SHARDS_LIMIT}, not {text[:20]!r}")
    return int(text)


def expected_files(key: str, units: list[str], repo: Path) -> set:
    sys.path.insert(0, str(HERE))
    import devkit_check  # noqa: E402  (the library a detail/<unit> builds)
    errors: list = []
    out = set()
    for unit in units:
        lib = devkit_check.unit_library(repo / DLL, unit, errors)
        if not lib:
            raise ShardError(f"{DLL}/detail/{unit} builds no library{': ' + '; '.join(errors) if errors else ''}")
        so, dll, imp = devkit_check.shipped_names(lib)
        out |= {so} if key.startswith("lin-") else {dll, imp}
    return out


def assemble(key: str, result: dict, src: Path, out: Path, repo: Path = REPO_ROOT) -> list[str]:
    """Merges key's shards from src into out; the reasons it cannot."""
    planned = result.get("keys", {}).get(key)
    if not planned or len(planned["shards"]) < 2:
        return [f"{key} was not split into shards: nothing to assemble"]
    errors = []
    priority = expected_files(key, list(PRIORITY), repo)
    picked: dict[str, Path] = {}
    for n, names in enumerate(planned["shards"], 1):
        folder = src / SHARD_ARTIFACT.format(key=key, n=n)
        if not folder.is_dir():
            errors.append(f"{folder.name}: not downloaded (did shard {n} fail, or did its artifact expire?"
                          " Re-run every job of the build.)")
            continue
        found = {p.name for p in folder.iterdir()}
        want = priority | expected_files(key, names, repo)
        for name in sorted(want - found):
            errors.append(f"{folder.name}: {name} is missing")
        for name in sorted(found - want):
            errors.append(f"{folder.name}: {name} is not a library of its units")
        for name in sorted(want & found):
            path = folder / name
            if not path.is_file() or path.is_symlink():
                errors.append(f"{folder.name}: {name} is not a regular file")
            elif name not in priority or n == 1:
                picked[name] = path
    if errors:
        return errors
    out.mkdir(parents=True, exist_ok=True)
    for name, path in sorted(picked.items()):
        shutil.copyfile(path, out / name)
    print(f"{key}: {len(picked)} libraries from {len(planned['shards'])} shards into {out}")
    return []


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--engines", default="all")
    p.add_argument("--runtimes", default="xrt,hrx")
    p.add_argument("--max-shards", default="", help="Most shards per build (empty: ENGINE_SHARDS).")
    p.add_argument("--repo", type=Path, default=REPO_ROOT)
    p.add_argument("--github-output", action="store_true", help="Also append the outputs to $GITHUB_OUTPUT.")
    a = sub.add_parser("assemble")
    a.add_argument("--key", required=True, choices=KEYS)
    a.add_argument("--plan", required=True, help="The plan's JSON.")
    a.add_argument("--dir", type=Path, required=True, help="Where the shard artifacts were downloaded.")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--repo", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        if args.command == "assemble":
            errors = assemble(args.key, json.loads(args.plan), args.dir, args.out, args.repo)
            for e in errors:
                print(f"::error::{e}")
            return 1 if errors else 0
        engines = args.engines.strip() or "all"
        result = plan(engines, args.runtimes, max_shards_of(args.max_shards), args.repo)
    except (ShardError, ValueError, OSError) as exc:
        print(f"::error::{exc}")
        return 1
    print(json.dumps(result, indent=1))
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in outputs(result, engines).items())
        step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if step_summary:
            with open(step_summary, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
