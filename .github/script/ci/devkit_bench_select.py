#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Which models a pull request's dev-kit benches bench, from what it changed.

    devkit_bench_select.py --base <sha> [--head <sha>] [--repo <root>]
    devkit_bench_select.py --files <path>... [--repo <root>]

Prints one JSON object: bench (the models, in bench order, uncapped),
metric_ts, shared, new, engines, named and reasons. changes.py calls
select() for its devkit_bench and devkit_bench_models outputs; the bench
(select_models.py, mode pr) takes the first PR_CAP of bench.

The rule: a change to shared dev-kit code alone benches nothing (the nightly
benches cover it); a change to a model's own code benches that model, and
only that model, whatever shared code changed beside it. Each changed file
the benches count as source (changes.is_bench_source) is one of:

  own engine code   flm-dev-kit/FLM_DLL/detail/<engine>/, an engines.json
                    engine: that engine's families. Inside an engine serving
                    several families, FAMILY_FILES, and speculate/ or
                    verify/ (its speculative families, SPECULATIVE), narrow
                    a file to some of them; any other file counts for every
                    family of the engine. In its Makefile and CMakeLists.txt
                    only the changed lines count: comments, .PHONY, lines
                    naming tools/ and the lines of a make rule whose recipe
                    builds from tools/ (the harnesses) count as nothing; a
                    line whose file names FAMILY_FILES or speculate/ /
                    verify/ place counts for those families; any other line
                    for every family. Without the diff, every family.
  own headers       flm-dev-kit/FLM_DLL/include/models/<x>/: HEADERS[x], else
                    the engine named x or x_npu (changes.header_owner), with
                    all its families. A header directory neither names is an
                    error (changes.ConfigError: Build and Test's changes job
                    fails): add it to HEADERS.
  engines.json      the tags added to an engine's "models" are named; edits
                    to "uses" or "families" count as nothing.
  shared code       the rest of flm-dev-kit/FLM_DLL: the shared units
                    (engines.json "shared"), include/ outside include/models,
                    cmake/, the makefiles and build scripts, external_libs/.
  a kernel          a flm-dev-kit/FLM_Xclbin file selects build units as
                    devkit_xclbin_plan.py's unit_for does; a changed entry of
                    build_units.json is a unit of its own. The models whose
                    kernel_assignment.json entry uses one of those units'
                    artifacts are its users. When the users' engines all sit
                    in one lineage (a connected part of the engines.json
                    "uses" graph), the kernel is that lineage's own and the
                    smallest benchable user of each of the users' families
                    is named; otherwise (or with no user) it is a shared
                    kernel. Documentation, host_common/, the scripts no
                    bitstream build reads (devkit_xclbin_plan NO_BITSTREAM)
                    and rtp_addresses.lock.txt count as nothing.
  kernel_assignment.json
                    the models whose entry was added or changed are named.

A tag the head's NPU catalog lists and the base's does not is named as well,
whether or not dev-kit source changed (src/model_list.json).

Each touched engine family benches the tags of that family the change named,
or else its smallest benchable model (footprint first, see size_of). The
engines that use a touched engine ("uses") are not benched: their NPU tests
run as before. Every named tag is benched. Models the benches cannot measure
(NOT_BENCHED: embedding, ASR, reranking, the decision models) are not; their families
are listed as metric_ts (their suites' own metrics stand in). New catalog
tags come first, then smallest first.

Unknown: no engines.json, or a base side needed to compare (engines.json,
kernel_assignment.json, build_units.json) that git cannot show. The caller
(changes.py) then benches nothing on the pull request and counts the change
as shared: the nightly benches cover it. No earlier rule is fallen back on.

Standard library and git only.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
from devkit_xclbin_plan import NO_BITSTREAM, artifact_name, unit_for  # noqa: E402

XCLBIN = "flm-dev-kit/FLM_Xclbin/"
ASSIGNMENT = f"{XCLBIN}kernel_assignment.json"
BUILD_UNITS = f"{XCLBIN}build_units.json"
RTP_LOCK = f"{XCLBIN}rtp_addresses.lock.txt"

# The families flm bench and the chat benches cannot measure: embedding,
# ASR, reranking, text to speech and the decision models.
NOT_BENCHED = {"embed-gemma", "embed-gemma2", "bert-embed", "whisper-v3", "whisper", "cohere-transcribe2", "r2t2", "qwen3-asr", "d3", "d1",
               "qwen3-reranker", "parakeet-tdt-v2", "parakeet-tdt-v3", "qwen3-tts"}
MODEL_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")

# include/models/<x> directories whose name is no engine's: x -> (engine,
# families). d1's header serves lfm3_npu's d1 family only.
HEADERS = {"d1": ("lfm3_npu", ("d1",))}
# Files of a multi-family engine that belong to some of its families:
# engine -> ((glob on a file name directly in the engine directory,
# families), ...).
FAMILY_FILES = {"lfm3_npu": (("d1_*", ("d1",)),)}
# The speculative-decoding families (draft models, multi-token prediction),
# which an engine's speculate/ and verify/ serve when it also serves others.
SPECULATIVE = re.compile(r"dflash|dspark|mtp")
SPECULATIVE_DIRS = ("speculate", "verify")
# A make rule header: target(s), then ":" or "::" not starting ":=".
MAKE_RULE = re.compile(r"^([^\s#=:][^=:]*?)\s*::?(?!=)")
# A path-like word of a build file line: holds "/" or ends in a file suffix.
PATH_WORD = re.compile(r"[^\s\"'(),;=]+")


# ── Catalog helpers (select_models.py uses them too) ────────────────────────

def npu_catalog(catalog: dict[str, dict]) -> dict[str, dict]:
    """The entries an NPU runner serves: not oga-hipep, a runner platform."""
    out = {}
    for mid, entry in catalog.items():
        if changes.runs_on_gpu(mid, entry):
            continue
        platforms = entry.get("supported_platforms")
        if platforms and not changes.RUNNER_PLATFORMS & set(platforms):
            continue
        out[mid] = entry
    return out


def benchable(mid: str, catalog: dict[str, dict]) -> bool:
    return (bool(MODEL_ID.match(mid)) and mid in catalog
            and changes.family_of(catalog[mid]) not in NOT_BENCHED)


def size_of(mid: str, catalog: dict[str, dict]) -> float:
    """What "smallest first" orders by, in bytes: the model's footprint (GB,
    the memory it runs in), else its download size. The download size alone
    misleads for a model that reuses another's package: the dflash drafts
    list 270 MB of their own files but run in the 8.7 GB of
    nemotron3.5-bolt:e4b."""
    entry = catalog.get(mid, {})
    for key, scale in (("footprint", 1e9), ("size", 1.0)):
        try:
            value = float(entry.get(key) or 0) * scale
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    return 0.0


def ordered(models: Iterable[str], catalog: dict[str, dict]) -> list[str]:
    return sorted(set(models), key=lambda m: (size_of(m, catalog), m))


# ── Inputs ───────────────────────────────────────────────────────────────────

class Sources:
    """The files select() reads. With git (changes.Git, or a stand-in with
    show(side, path) and optionally diff_u0(path)): base and head as git
    shows them. Without: the head is the checkout at repo, the base and the
    diffs are unknown."""

    def __init__(self, git=None, repo: Path = changes.REPO_ROOT):
        self.git, self.repo = git, repo

    def head(self, path: str) -> Optional[str]:
        if self.git is not None:
            return self.git.show("head", path)
        try:
            return (self.repo / path).read_text(encoding="utf-8")
        except OSError:
            return None

    def base(self, path: str) -> Optional[str]:
        return self.git.show("base", path) if self.git is not None else None

    def diff(self, path: str) -> Optional[str]:
        fn: Optional[Callable] = getattr(self.git, "diff_u0", None)
        return fn(path) if fn else None


@dataclass
class Selection:
    # False: the selection could not be made (see reasons); the caller
    # benches nothing and leaves the change to the nightly benches.
    known: bool = True
    # The models to bench, in order, uncapped.
    bench: list = field(default_factory=list)
    # NOT_BENCHED families a change touched or named.
    metric_ts: set = field(default_factory=set)
    # Shared dev-kit code and kernels the change touched (benched nightly).
    shared: list = field(default_factory=list)
    # New NPU catalog tags.
    new: list = field(default_factory=list)
    # Engine -> the families of it the change touched.
    engines: dict = field(default_factory=dict)
    # Tag -> why the change names it.
    named: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)

    def shared_only(self) -> bool:
        """Shared code changed and nothing else asks for a bench or a metric."""
        return self.known and bool(self.shared) and not self.bench and not self.metric_ts

    def as_dict(self) -> dict:
        return {"known": self.known, "bench": self.bench, "metric_ts": sorted(self.metric_ts),
                "shared": self.shared, "shared_only": self.shared_only(), "new": self.new,
                "engines": {e: sorted(f) for e, f in sorted(self.engines.items())},
                "named": dict(sorted(self.named.items())), "reasons": self.reasons}


def unknown(why: str) -> Selection:
    return Selection(known=False, reasons=[f"bench selection unknown: {why}"])


def _json(text: Optional[str], key: str) -> Optional[dict]:
    try:
        value = json.loads(text or "")[key]
    except (ValueError, KeyError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def lineages(engines: changes.DevkitEngines) -> dict[str, str]:
    """engine -> a name for its lineage: the connected parts of the "uses"
    graph, read both ways."""
    parent = {e: e for e in engines.engines}

    def root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e, entry in sorted(engines.engines.items()):
        for u in entry.get("uses") or []:
            if u in parent:
                a, b = sorted((root(e), root(u)))
                parent[b] = a
    return {e: root(e) for e in engines.engines}


# ── Engine code ──────────────────────────────────────────────────────────────

def file_families(engines: changes.DevkitEngines, engine: str, inner: str) -> Optional[set]:
    """The families of engine a file inside its directory (inner: the path
    below detail/<engine>/) belongs to; None for every family."""
    fams = engines.families(engine)
    if "/" not in inner:
        for pattern, owners in FAMILY_FILES.get(engine, ()):
            if fnmatch.fnmatchcase(inner, pattern) and set(owners) & fams:
                return set(owners) & fams
        return None
    if inner.split("/", 1)[0] in SPECULATIVE_DIRS:
        spec = {f for f in fams if SPECULATIVE.search(f)}
        if spec and spec != fams:
            return spec
    return None


def _hunk_lines(diff: str) -> list[tuple[str, int, str]]:
    """(side, 0-based line number, text) of every changed line of a
    git diff -U0 of one file."""
    out, old, new = [], 0, 0
    for line in diff.splitlines():
        m = re.match(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if m:
            old, new = int(m.group(1)) - 1, int(m.group(2)) - 1
            # -0,0 / +0,0: an empty side; the first line is still line 0.
            old, new = max(old, 0), max(new, 0)
            continue
        if line.startswith(("+++", "---", "diff ", "index ", "new file", "deleted file")):
            continue
        if line.startswith("-"):
            out.append(("base", old, line[1:]))
            old += 1
        elif line.startswith("+"):
            out.append(("head", new, line[1:]))
            new += 1
    return out


def _make_rule(lines: list[str], i: int) -> Optional[tuple[str, str]]:
    """(target, the rule's text) of the make rule line i belongs to (its
    header or a recipe line under it), None outside a rule."""
    j = min(i, len(lines) - 1)
    while j >= 0 and (lines[j].startswith("\t") or not lines[j].strip() or lines[j].lstrip().startswith("#")):
        j -= 1
    if j < 0:
        return None
    m = MAKE_RULE.match(lines[j])
    if not m:
        return None
    body = [lines[j]]
    for k in range(j + 1, len(lines)):
        if lines[k].startswith("\t") or not lines[k].strip():
            body.append(lines[k])
        else:
            break
    return m.group(1).strip(), "\n".join(body)


def _tool_rule(rule: Optional[tuple[str, str]]) -> bool:
    if rule is None:
        return False
    target, text = rule
    if target == ".PHONY":
        return True
    return "tools/" in text and target != "all" and "$(TARGET)" not in target


def _line_families(engines: changes.DevkitEngines, engine: str, text: str) -> Optional[set]:
    """The families one changed build-file line counts for: set() for
    nothing, None for every family."""
    s = text.strip()
    if not s or s.startswith(("#", ".PHONY")) or "tools/" in s:
        return set()
    words = [w[2:] if w.startswith("./") else w for w in PATH_WORD.findall(s)]
    paths = [w for w in words if "/" in w or re.search(r"\.[A-Za-z]{1,4}$", w)]
    if not paths:
        return None
    hit: set = set()
    for w in paths:
        fams = file_families(engines, engine, w)
        if fams is None:
            return None
        hit |= fams
    return hit


def build_file_families(engines: changes.DevkitEngines, engine: str, path: str, src: Sources) -> Optional[set]:
    """The families an engine's changed Makefile or CMakeLists.txt counts
    for (see the docstring); None for every family."""
    diff = src.diff(path)
    if diff is None:
        return None
    texts = {side: (getattr(src, side)(path) or "").splitlines() for side in ("base", "head")}
    make = path.endswith("/Makefile")
    out: set = set()
    for side, number, text in _hunk_lines(diff):
        if make and _tool_rule(_make_rule(texts[side], number)):
            continue
        fams = _line_families(engines, engine, text)
        if fams is None:
            return None
        out |= fams
    return out


# ── The selection ────────────────────────────────────────────────────────────

def select(files: Iterable[str], src: Sources, engines: Optional[changes.DevkitEngines] = None) -> Selection:
    files = list(files)
    if engines is None:
        engines = changes.DevkitEngines.parse(src.head(changes.DEVKIT_ENGINES))
    if engines is None:
        return unknown(f"{changes.DEVKIT_ENGINES} unreadable")
    full = changes.load_catalog(src.head(changes.MODEL_LIST))
    catalog = npu_catalog(full)
    units_head = _json(src.head(BUILD_UNITS), "units")
    unit_names = frozenset(units_head) if units_head is not None else None
    s = Selection()
    source = [f for f in files if changes.is_bench_source(f, unit_names)]

    def family(m: str) -> str:
        return changes.family_of(full.get(m, {}))

    def name(m: str, why: str) -> None:
        s.named.setdefault(m, why)

    if changes.MODEL_LIST in files:
        base_text = src.base(changes.MODEL_LIST)
        if base_text is None:
            s.reasons.append(f"{changes.MODEL_LIST}: the base catalog is not readable: no new tag named")
        else:
            s.new = ordered(set(catalog) - set(npu_catalog(changes.load_catalog(base_text))), catalog)
            for m in s.new:
                name(m, "new catalog tag")

    owner_engine = {m: e for e, entry in sorted(engines.engines.items()) for m in entry["models"]}
    lineage = lineages(engines)
    assignment = None
    for path in source:
        if path.startswith(changes.DEVKIT_DLL):
            why = _dll_file(path, engines, src, s, name)
        elif path.startswith(XCLBIN):
            if assignment is None:
                assignment = _json(src.head(ASSIGNMENT), "models")
                if assignment is None:
                    return unknown(f"{ASSIGNMENT} unreadable")
            why = _xclbin_file(path, units_head or {}, assignment, src, s, name, full, catalog,
                               owner_engine, lineage)
        else:
            why = None
        if why:
            return unknown(why)

    pick: dict[str, str] = {}
    for engine, fams in sorted(s.engines.items()):
        for f in sorted(fams):
            tags = [m for m in engines.engines[engine]["models"] if family(m) == f]
            if not tags or any(m in s.named for m in tags):
                continue  # served through a user engine, or named below
            mine = [m for m in tags if benchable(m, catalog)]
            if mine:
                pick.setdefault(ordered(mine, catalog)[0], f"{engine} ({f})")
            elif f in NOT_BENCHED:
                s.metric_ts.add(f)
    for m, why in s.named.items():
        if benchable(m, catalog):
            pick.setdefault(m, why)
        elif family(m) in NOT_BENCHED:
            s.metric_ts.add(family(m))
    new = [m for m in s.new if m in pick]
    s.bench = new + [m for m in ordered(pick, catalog) if m not in new]
    for m in s.bench:
        s.reasons.append(f"bench {m}: {pick[m]}")
    if s.metric_ts:
        s.reasons.append(f"not benched, their suites' metrics stand in: {', '.join(sorted(s.metric_ts))}")
    if s.shared:
        s.reasons.append(f"shared dev-kit code or kernels, benched nightly not here: "
                         f"{', '.join(s.shared[:5])}{' ...' if len(s.shared) > 5 else ''}")
    return s


def _dll_file(path: str, engines: changes.DevkitEngines, src: Sources, s: Selection, name) -> Optional[str]:
    """Adds what an FLM_DLL file touches; returns why the selection is
    unknown, or None."""
    parts = path[len(changes.DEVKIT_DLL):].split("/")
    if path == changes.DEVKIT_ENGINES:
        base = changes.DevkitEngines.parse(src.base(path))
        if base is None:
            return f"{path}: the base's is not readable"
        for e, entry in sorted(engines.engines.items()):
            for m in entry["models"]:
                if m not in base.engines.get(e, {}).get("models", []):
                    name(m, f"added to {e} in engines.json")
        return None
    if parts[0] == "detail" and len(parts) >= 3 and parts[1] in engines.engines:
        engine, inner = parts[1], "/".join(parts[2:])
        if inner in ("Makefile", "CMakeLists.txt"):
            fams = build_file_families(engines, engine, path, src)
        else:
            fams = file_families(engines, engine, inner)
        s.engines.setdefault(engine, set()).update(engines.families(engine) if fams is None else fams)
        return None
    if parts[:2] == ["include", "models"] and len(parts) >= 4:
        if parts[2] in HEADERS:
            engine, fams = HEADERS[parts[2]]
            if engine not in engines.engines:
                raise changes.ConfigError(f"{path}: devkit_bench_select.py HEADERS names {engine}, "
                                          f"which engines.json does not")
            s.engines.setdefault(engine, set()).update(set(fams) & engines.families(engine))
            return None
        engine = engines.header_owner(parts[2])
        if engine is None:
            raise changes.ConfigError(f"{path}: no engine owns include/models/{parts[2]}: add it to "
                                      f"HEADERS in .github/script/ci/devkit_bench_select.py")
        s.engines.setdefault(engine, set()).update(engines.families(engine))
        return None
    s.shared.append(path)
    return None


def _xclbin_file(path, units, assignment, src: Sources, s: Selection, name, full, catalog,
                 owner_engine, lineage) -> Optional[str]:
    rel = path[len(XCLBIN):]
    if path == ASSIGNMENT:
        base = _json(src.base(path), "models")
        if base is None:
            return f"{path}: the base's is not readable"
        for m, entry in sorted(assignment.items()):
            if base.get(m) != entry:
                name(m, "kernel_assignment.json entry added or changed")
        return None
    if path == RTP_LOCK or NO_BITSTREAM.match(path):
        return None
    if path == BUILD_UNITS:
        base = _json(src.base(path), "units")
        if base is None:
            return f"{path}: the base's is not readable"
        groups = [[u] for u in sorted(units) if base.get(u) != units[u]]
    else:
        base_units = _json(src.base(BUILD_UNITS), "units") or {}
        gone = frozenset(set(base_units) - set(units))
        plan_units = {u: list((v or {}).get("model_types") or []) for u, v in units.items()}
        groups = [unit_for(path, plan_units, gone)]
    for group in groups:
        if not group:
            continue
        arts = set()
        for u in group:
            entry = units.get(u) or {}
            arts |= set(entry.get("artifacts") or [artifact_name(u, mt)
                                                    for mt in (entry.get("model_types") or [None])])
        users = sorted(m for m, e in assignment.items() if arts & set((e.get("kernels") or {}).values()))
        what = group[0] if len(group) == 1 else f"{rel} ({len(group)} units)"
        lines = {lineage.get(owner_engine.get(m, ""), f"?{m}") for m in users}
        if not users or len(lines) != 1:
            if what not in s.shared:
                s.shared.append(what)
            continue
        by_family: dict[str, list] = {}
        for m in users:
            by_family.setdefault(changes.family_of(full.get(m, {})), []).append(m)
        for f, ms in sorted(by_family.items()):
            mine = [m for m in ms if benchable(m, catalog)]
            if mine:
                name(ordered(mine, catalog)[0], f"kernel {what}")
            elif f in NOT_BENCHED:
                s.metric_ts.add(f)
    return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--repo", type=Path, default=changes.REPO_ROOT)
    args = ap.parse_args(argv)
    git = changes.Git(args.repo, args.base, args.head) if args.base.strip("0 ") else None
    files = args.files if args.files is not None else (git.files() if git else None)
    if files is None:
        print(json.dumps(unknown("changed files unknown").as_dict(), indent=1))
        return 0
    try:
        sel = select([f.replace("\\", "/") for f in files], Sources(git, args.repo))
    except changes.ConfigError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1
    print(json.dumps(sel.as_dict(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
