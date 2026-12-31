#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Decides what CI must test from .github/ci/manifest.yml and the diff.

    ci_select.py --base <sha> --head <sha> [--swap-verified true|false] [--swap-carried <sha>] [--event <name>]
                 [--github-output]
    ci_select.py --files src/server/server.cpp docs/index.md
    ci_select.py --base <sha> --head <sha> --compare --report "$GITHUB_STEP_SUMMARY"

The manifest's successor to changes.py, run beside it in shadow (P4 of the
CI refactor plan, which calls it select.py: a module of that name would
hide Python's own select module from every script in this directory, and
subprocess imports that on Linux): same inputs, the same output keys (so the two can be
compared key by key), plus "windows", which changes.py does not have. What
changes is where the path rules live. changes.py decides with regexes
spread over its tables and, for CI files, by scanning the workflows' text
for script names (a comment mentioning one was enough to pull it in). Here
every changed path takes the first rule of the manifest's rules: that
matches it, and a path no rule matches is an error naming the rule to add
(unknown_path: error); the manifest's also: entries add the facets that cut
across rules (a .deb or MSI input, the models-from-source build, the
oga-hipep path, the dev-kit link inputs).

The semantic parts are changes.py's, imported rather than copied: the
catalog diff (families, new weights, oga-hipep entries), the engine and
frontend family lookup (and changes.add_family_hit, which keeps the families
code reaches to one model each on a pull request and its merge queue entry,
and a kernel folder's to its models), the dev-kit engine families and bench
selection (devkit_bench_select.py), the headers the from-source build
includes, the audio wording of shared server lines, the swap-commit rules,
and what a pull request and its merge queue entry read by content rather
than path (a new model's wiring, changes.model_wiring; comment-only Python
and dev-kit build timings, changes.drop_unchanged). Until the cutover the two
must agree;
test_select.py replays the last 100 merged pull requests through both.

windows: true when the change touches code only a Windows package compiles
(the manifest's overlays.windows: its pure-Windows paths, and with a diff
the changed lines platform_hunks.py finds in Windows-only regions), and
windows_variants the Windows packages those hits name (win-hrx, win-xrt;
empty when windows is false), whatever the hit's kind. It fails closed:
unknown files, a base without a merge base or a diff git cannot give count
as a Windows change of both packages. The changes job's NPU scope
(npu_scope.py) reads the two, with --github-output, as its Windows signal:
a Windows change keeps the Windows test jobs of its packages, and no answer
(an error writes none) keeps them all. Every other output stays in shadow.

--compare also runs changes.py's decision on the same inputs, and --report
appends a markdown table of the keys that differ and of the rule each
changed file took. The shadow step never fails its job.

Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import platform_hunks  # noqa: E402

# devkit_bench_select.py imports changes by that name: the same module.
sys.modules.setdefault("changes", changes)

REPO_ROOT = changes.REPO_ROOT
MANIFEST = ".github/ci/manifest.yml"


class ManifestError(ValueError):
    """The manifest cannot be read, or holds something this does not know."""


class UnknownPath(ValueError):
    """Changed paths no rule matches (unknown_path: error)."""

    def __init__(self, paths: list, hint: str):
        self.paths = paths
        super().__init__(hint)


# ---------------------------------------------------------------------------
# The YAML the manifest uses, no more: the runner's Python has no YAML module
# (merge_reports.load_budgets reads budgets.yml the same way). Block mappings
# and sequences by indentation; flow mappings and lists, which may run over
# several lines until their brackets close; plain, single- and double-quoted
# scalars; null, true, false and integers; comments from "#". Anything else
# is an error, so the file cannot hold what this does not read.

def _strip_comment(line: str) -> str:
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def _depth(text: str) -> int:
    depth, quote = 0, None
    for ch in text:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
    return depth


def _logical_lines(text: str) -> list:
    out: list = []
    pending = None
    for number, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise ManifestError(f"line {number}: tab in indentation")
        line = _strip_comment(raw)
        if pending is not None:
            pending[2] += " " + line.strip()
            if _depth(pending[2]) <= 0:
                out.append(tuple(pending))
                pending = None
            continue
        if not line.strip():
            continue
        entry = [number, len(line) - len(line.lstrip(" ")), line.strip()]
        if _depth(entry[2]) > 0:
            pending = entry
        else:
            out.append(tuple(entry))
    if pending is not None:
        raise ManifestError(f"line {pending[0]}: bracket not closed")
    return out


def _scalar(text: str, number: int):
    if text in ("null", "~", ""):
        return None
    if text in ("true", "false"):
        return text == "true"
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if text[:1] in "\"'":
        if len(text) < 2 or text[-1] != text[0]:
            raise ManifestError(f"line {number}: unterminated string {text!r}")
        return text[1:-1]
    if text[:1] in "*&!|>%@`":
        raise ManifestError(f"line {number}: quote {text!r} (YAML reads its first character specially)")
    return text


class _Flow:
    """A flow value: {k: v, ...}, [a, b], or a scalar."""

    def __init__(self, text: str, number: int):
        self.s, self.i, self.n = text, 0, number

    def error(self, what: str):
        return ManifestError(f"line {self.n}: {what} in {self.s!r}")

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] == " ":
            self.i += 1

    def value(self, stops: str):
        self.ws()
        ch = self.s[self.i:self.i + 1]
        if ch == "{":
            return self.mapping()
        if ch == "[":
            return self.sequence()
        if ch in "\"'":
            end = self.s.find(ch, self.i + 1)
            if end < 0:
                raise self.error("unterminated string")
            text = self.s[self.i:end + 1]
            self.i = end + 1
            return _scalar(text, self.n)
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in stops:
            if self.s[self.i] == ":" and ":" in stops and (self.i + 1 == len(self.s) or self.s[self.i + 1] == " "):
                break
            self.i += 1
        return _scalar(self.s[start:self.i].strip(), self.n)

    def mapping(self) -> dict:
        self.i += 1
        out: dict = {}
        while True:
            self.ws()
            if self.s[self.i:self.i + 1] == "}":
                self.i += 1
                return out
            key = self.value(":,}")
            self.ws()
            if self.s[self.i:self.i + 1] != ":":
                raise self.error("expected ':'")
            self.i += 1
            if key in out:
                raise self.error(f"duplicate key {key!r}")
            out[key] = self.value(",}")
            self.ws()
            if self.s[self.i:self.i + 1] == ",":
                self.i += 1
            elif self.s[self.i:self.i + 1] != "}":
                raise self.error("expected ',' or '}'")

    def sequence(self) -> list:
        self.i += 1
        out: list = []
        while True:
            self.ws()
            if self.s[self.i:self.i + 1] == "]":
                self.i += 1
                return out
            out.append(self.value(",]"))
            self.ws()
            if self.s[self.i:self.i + 1] == ",":
                self.i += 1
            elif self.s[self.i:self.i + 1] != "]":
                raise self.error("expected ',' or ']'")

    def whole(self):
        v = self.value("")
        self.ws()
        if self.i != len(self.s):
            raise self.error("trailing text")
        return v


KEY = re.compile(r"^(\"[^\"]*\"|'[^']*'|[A-Za-z0-9_.-]+):(?:\s+(.*))?$")


def _block(lines: list, i: int, indent: int):
    if lines[i][2].startswith("- ") or lines[i][2] == "-":
        out: list = []
        while i < len(lines) and lines[i][1] == indent and (lines[i][2].startswith("- ") or lines[i][2] == "-"):
            number, _, text = lines[i]
            item = text[1:].strip()
            if not item:
                if i + 1 < len(lines) and lines[i + 1][1] > indent:
                    value, i = _block(lines, i + 1, lines[i + 1][1])
                    out.append(value)
                    continue
                out.append(None)
            elif KEY.match(item) and item[:1] not in "{[\"'":
                raise ManifestError(f"line {number}: write a sequence item mapping as a flow {{...}}")
            else:
                out.append(_Flow(item, number).whole())
            i += 1
        return out, i
    out = {}
    while i < len(lines) and lines[i][1] == indent:
        number, _, text = lines[i]
        m = KEY.match(text)
        if not m:
            raise ManifestError(f"line {number}: not a 'key: value' line: {text!r}")
        key = _scalar(m.group(1), number)
        if key in out:
            raise ManifestError(f"line {number}: duplicate key {key!r}")
        if m.group(2) is None:
            if i + 1 < len(lines) and lines[i + 1][1] > indent:
                out[key], i = _block(lines, i + 1, lines[i + 1][1])
                continue
            out[key] = None
        else:
            out[key] = _Flow(m.group(2), number).whole()
        i += 1
    if i < len(lines) and lines[i][1] > indent:
        raise ManifestError(f"line {lines[i][0]}: unexpected indentation")
    return out, i


def parse_yaml(text: str):
    lines = _logical_lines(text)
    if not lines:
        return {}
    value, i = _block(lines, 0, lines[0][1])
    if i != len(lines):
        raise ManifestError(f"line {lines[i][0]}: unexpected indentation")
    return value


# ---------------------------------------------------------------------------
# Globs: ** any number of directories (none included), * and ? within one
# name, {a,b} either. A brace without a comma is an error, not a
# placeholder. ignore_case: true on an entry matches regardless of case.

def glob_regex(glob: str) -> str:
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif glob.startswith("**", i):
            out += ".*"
            i += 2
        elif glob[i] == "*":
            out += "[^/]*"
            i += 1
        elif glob[i] == "?":
            out += "[^/]"
            i += 1
        elif glob[i] == "{":
            depth, j = 0, i
            while j < len(glob):
                depth += {"{": 1, "}": -1}.get(glob[j], 0)
                if depth == 0:
                    break
                j += 1
            inner = glob[i + 1:j]
            parts, depth, start = [], 0, 0
            for k, ch in enumerate(inner):
                depth += {"{": 1, "}": -1}.get(ch, 0)
                if ch == "," and depth == 0:
                    parts.append(inner[start:k])
                    start = k + 1
            parts.append(inner[start:])
            if j >= len(glob) or len(parts) < 2:
                raise ManifestError(f"glob {glob!r}: braces need a comma-separated choice")
            out += "(?:" + "|".join(glob_regex(p) for p in parts) + ")"
            i = j + 1
        else:
            out += re.escape(glob[i])
            i += 1
    return out


def compile_globs(globs, ignore_case: bool = False) -> re.Pattern:
    if isinstance(globs, str) or not isinstance(globs, list) or not globs:
        raise ManifestError(f"paths must be a non-empty list of globs, not {globs!r}")
    return re.compile("(?:" + "|".join(glob_regex(g) for g in globs) + r")\Z", re.I if ignore_case else 0)


# ---------------------------------------------------------------------------
# The manifest.

CLASSES = ("docs", "bench-ci", "outside", "image", "devkit", "code")
DEVKIT_AREAS = tuple(area for area, _ in changes.DEVKIT_AREAS)
TAGS = ("deb", "msi", "devkit-catalog", "hipep", "source", "asr-full", "asr-lines", "devkit-ci",
        "engine-build-ci", "hrx-pin", "shipped-kernel", "xrt-library", "devkit-link")
RULE_KEYS = {"paths", "impact", "ignore_case", "suites", "families", "areas", "stage", "build_only", "gpu",
             "hipep", "why"}
IMPACT_KEYS = {"class", "suites", "families", "areas", "stage", "build_only", "gpu", "hipep"}
ALSO_KEYS = {"paths", "unless", "add", "areas", "except", "ignore_case", "why"}


@dataclass
class Rule:
    index: int
    globs: list
    impact: str
    fields: dict
    rx: re.Pattern
    ignore_case: bool = False

    def glob_for(self, path: str) -> str:
        """The glob of this rule that matches path (its first if none)."""
        return next((g for g in self.globs if compile_globs([g], self.ignore_case).match(path)), self.globs[0])

    def label(self, path: Optional[str] = None) -> str:
        glob = self.glob_for(path) if path else self.globs[0]
        return f"rules[{self.index}] {glob} -> {self.impact}"


@dataclass
class Also:
    index: int
    globs: list
    add: tuple
    areas: frozenset
    except_engine_libraries: bool
    rx: re.Pattern
    unless: Optional[re.Pattern] = None


@dataclass
class Match:
    path: str
    rule: Rule
    tags: set = field(default_factory=set)
    link_areas: set = field(default_factory=set)

    @property
    def cls(self) -> str:
        return self.rule.fields["class"]

    def get(self, key: str, default=None):
        return self.rule.fields.get(key, default)


class Manifest:
    def __init__(self, data: dict):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ManifestError("version: 1 expected")
        if data.get("unknown_path") != "error":
            raise ManifestError("unknown_path: error expected (the only mode there is)")
        self.data = data
        self.impacts = data.get("impacts") or {}
        for name, impact in self.impacts.items():
            impact = impact or {}
            if set(impact) - IMPACT_KEYS or impact.get("class") not in CLASSES:
                raise ManifestError(f"impact {name}: class one of {CLASSES}, keys from {sorted(IMPACT_KEYS)}")
        self.rules: list = []
        for index, entry in enumerate(data.get("rules") or []):
            if not isinstance(entry, dict) or set(entry) - RULE_KEYS or entry.get("impact") not in self.impacts:
                raise ManifestError(f"rules[{index}]: {entry!r}: an impact from impacts:, keys from "
                                    f"{sorted(RULE_KEYS)}")
            fields = dict(self.impacts[entry["impact"]])
            fields.update({k: v for k, v in entry.items() if k not in ("paths", "impact", "ignore_case", "why")})
            self._check_fields(f"rules[{index}]", fields)
            self.rules.append(Rule(index, entry["paths"], entry["impact"], fields,
                                   compile_globs(entry["paths"], bool(entry.get("ignore_case"))),
                                   bool(entry.get("ignore_case"))))
        self.also: list = []
        for index, entry in enumerate(data.get("also") or []):
            add = entry.get("add") if isinstance(entry, dict) else None
            if (not isinstance(entry, dict) or set(entry) - ALSO_KEYS or not isinstance(add, list)
                    or set(add) - set(TAGS)):
                raise ManifestError(f"also[{index}]: {entry!r}: add a list of {TAGS}")
            areas = frozenset(entry.get("areas") or ())
            if areas - set(DEVKIT_AREAS) or (("devkit-link" in add) != bool(areas)):
                raise ManifestError(f"also[{index}]: devkit-link takes areas from {DEVKIT_AREAS}")
            if entry.get("except") not in (None, "engine-libraries"):
                raise ManifestError(f"also[{index}]: except: engine-libraries is the only exception")
            unless = compile_globs(entry["unless"]) if entry.get("unless") is not None else None
            self.also.append(Also(index, entry["paths"], tuple(add), areas, entry.get("except") is not None,
                                  compile_globs(entry["paths"], bool(entry.get("ignore_case"))), unless))
        windows = ((data.get("overlays") or {}).get("windows") or {})
        self.windows_paths = []
        for index, entry in enumerate(windows.get("paths") or []):
            variants = frozenset(entry.get("variants") or ())
            if variants - platform_hunks.WINDOWS or entry.get("kind") not in ("npu", "build", "cpu-win"):
                raise ManifestError(f"overlays.windows.paths[{index}]: variants from "
                                    f"{sorted(platform_hunks.WINDOWS)}, kind npu, build or cpu-win")
            self.windows_paths.append((compile_globs(entry["paths"]), entry))
        self.windows_inert = compile_globs(windows.get("inert") or ["\0"])
        hunks = windows.get("hunks") or {}
        self.vendored = compile_globs(hunks.get("vendored") or ["\0"])
        self.test_paths = compile_globs(hunks.get("test_paths") or ["\0"])
        self.unknown_macros = frozenset(hunks.get("unknown_macros") or ())

    def _check_fields(self, where: str, f: dict) -> None:
        cls = f.get("class")
        suites = f.get("suites")
        if cls == "code":
            if not (suites in ("all", "family", "catalog") or isinstance(suites, list)
                    and set(suites) <= set(changes.SUITES)):
                raise ManifestError(f"{where}: suites all, family, catalog or a list of {changes.SUITES}")
            fam = f.get("families")
            if not (fam is None or fam == "by-path" or isinstance(fam, list)):
                raise ManifestError(f"{where}: families by-path or a list")
            if suites == "family" and fam is None:
                raise ManifestError(f"{where}: suites: family needs families")
            if f.get("hipep") not in (None, "gpu-family"):
                raise ManifestError(f"{where}: hipep: gpu-family is the only value")
        if cls in ("devkit", "image"):
            areas = f.get("areas")
            if not (areas == "all" or isinstance(areas, list) and set(areas) <= set(DEVKIT_AREAS)):
                raise ManifestError(f"{where}: areas all or a list of {DEVKIT_AREAS}")
            if cls == "devkit" and areas != "all" and not areas:
                raise ManifestError(f"{where}: a devkit rule names its own area first")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Manifest":
        path = path or REPO_ROOT / MANIFEST
        try:
            return cls(parse_yaml(path.read_text(encoding="utf-8")))
        except ManifestError as exc:
            raise ManifestError(f"{MANIFEST}: {exc}") from None

    def rule_for(self, path: str) -> Optional[Rule]:
        return next((r for r in self.rules if r.rx.match(path)), None)

    def match(self, path: str, engine_libs: frozenset = frozenset()) -> Optional[Match]:
        rule = self.rule_for(path)
        if rule is None:
            return None
        m = Match(path, rule)
        m.tags, m.link_areas = self.facets(path, engine_libs)
        return m

    def facets(self, path: str, engine_libs: frozenset = frozenset()) -> tuple:
        """(tags, dev-kit link areas) the also: entries give path, whatever
        its rule (or none)."""
        tags_out, areas = set(), set()
        for also in self.also:
            if not also.rx.match(path) or (also.unless is not None and also.unless.match(path)):
                continue
            tags = set(also.add)
            if "devkit-link" in tags:
                tags.discard("devkit-link")
                lib = path.rsplit("/", 1)[-1]
                if not (also.except_engine_libraries and lib in engine_libs):
                    areas |= also.areas
            tags_out |= tags
        return tags_out, areas

    def match_all(self, files: Iterable[str], engine_libs: frozenset = frozenset(),
                  deleted=None) -> dict:
        """Every file's Match. deleted(path), when given, is the Match of a
        path no rule here names, if the change deleted it (by the base
        revision's manifest), else None."""
        out, unknown = {}, []
        for f in files:
            m = self.match(f, engine_libs)
            if m is None and deleted is not None:
                m = deleted(f)
            if m is None:
                unknown.append(f)
            else:
                out[f] = m
        if unknown:
            raise UnknownPath(unknown, self.hint(unknown))
        return out

    def hint(self, paths: list) -> str:
        lines = [f"no rule in {MANIFEST} matches {len(paths)} changed path(s) (unknown_path: error)."
                 " Add a rule to its rules: list, above any broader rule, for:"]
        for p in paths[:20]:
            folder = p.rsplit("/", 1)[0] if "/" in p else ""
            glob = f"{folder}/**" if folder else p
            lines.append(f'  - {{paths: ["{glob}"], impact: <one of {", ".join(sorted(self.impacts))}>}}'
                         f"   # {p}")
        return "\n".join(lines)

    def windows_path_hits(self, files: Iterable[str]) -> list:
        hits = []
        for f in files:
            if self.windows_inert.match(f):
                continue
            for rx, entry in self.windows_paths:
                if rx.match(f):
                    variants = frozenset(entry.get("variants") or ()) or platform_hunks.WINDOWS
                    hits.append(platform_hunks.Hit(f, "P", variants, entry["kind"], bool(entry.get("hipep")),
                                                   "path"))
                    break
        return hits


# ---------------------------------------------------------------------------
# The decision: changes._decide's steps, with each path rule asked of the
# manifest match instead of a regex.

def _families(m: Match, xclbin_families: dict, tables: changes.FamilyTables) -> Optional[tuple]:
    fam = m.get("families")
    if fam == "by-path":
        return changes.engine_families(m.path, xclbin_families, tables)
    if isinstance(fam, list):
        return m.rule.label(m.path), tuple(fam)
    return None


def decide(files: Optional[list], manifest: Manifest, git: Optional[changes.Git] = None,
           head_catalog_text: Optional[str] = None, devkit_engines: Optional[changes.DevkitEngines] = None,
           engine_libs: Optional[frozenset] = None, repo: Optional[Path] = None,
           pull_request: bool = False) -> changes.Decision:
    """changes.decide's answer for these files, from the manifest (see
    changes.decide for the HRX pin rule, and for pull_request: a model's
    wiring and the changes no build or test reads, which changes.py's own
    model_wiring and drop_unchanged read for both). Raises UnknownPath."""
    if devkit_engines is None:
        devkit_engines = changes.load_devkit_engines()
    if engine_libs is None:
        engine_libs = changes.engine_library_files(devkit_engines)
    matches = manifest.match_all(files or [], engine_libs, deleted_paths(git, engine_libs))
    d = _decide(files, matches, git, head_catalog_text, devkit_engines, engine_libs, repo, pull_request)
    if files:
        changes.add_binary(d, files, repo)
        deb = [f for f in files if "deb" in matches[f].tags]
        d.deb = bool(deb)
        if deb:
            d.reasons.append(f"{deb[0]}: a .deb input -> a pull request builds the Ubuntu 24.04 .debs")
        msi = [f for f in files if "msi" in matches[f].tags]
        d.msi = bool(msi)
        if msi:
            d.reasons.append(f"{msi[0]}: an MSI input -> a pull request smoke-tests its MSI")
        changes.add_api_modules(d, [f for f in files if f not in d.inert])
    if files is None or "dll" not in d.devkit_areas:
        return d
    pin = [f for f in files if "hrx-pin" in matches[f].tags and matches[f].cls != "docs"]
    if not pin:
        return d
    rest = [f for f in files if f not in pin and f not in d.inert]
    other = _decide(rest, matches, git, head_catalog_text, devkit_engines, engine_libs, repo, pull_request)
    if not (other.devkit_families
            or any(matches[f].tags & {"devkit-ci", "xrt-library"} for f in rest)):
        d.devkit_runtimes = ("hrx",)
        d.reasons.append(f"{pin[0]}: the pinned HRX package, which only the HRX builds read, and nothing "
                         "else selects the dll area -> the HRX dev-kit engines alone are built and staged")
    return d


def deleted_paths(git: Optional[changes.Git], engine_libs: frozenset):
    """For match_all: a path the change deleted is matched by the base
    revision's manifest, which named it while it existed (a rule may go
    with the last file it matched). None without git; a path that still
    exists, or a base with no readable manifest, stays unknown."""
    if git is None or not git.merge_base:
        return None
    base: list = []

    def match(path: str) -> Optional[Match]:
        if git.show("head", path) is not None:
            return None
        if not base:
            text = git.show("base", MANIFEST)
            try:
                base.append(Manifest(parse_yaml(text)) if text is not None else None)
            except ManifestError:
                base.append(None)
        return base[0].match(path, engine_libs) if base[0] is not None else None

    return match


def _decide(files: Optional[list], matches: dict, git, head_catalog_text, devkit_engines, engine_libs,
            repo, pull_request: bool = False) -> changes.Decision:
    if not files:
        # No path to classify: changes.py's answer for unknown or no files.
        return changes._decide(files, git, head_catalog_text, devkit_engines, engine_libs, repo, pull_request)
    d = changes.Decision(suites=None, pull_request=pull_request)
    root = repo or REPO_ROOT

    def cls(f: str) -> str:
        return matches[f].cls

    catalog = [f for f in files if "devkit-catalog" in matches[f].tags]
    if catalog:
        d.devkit_catalog = True
        d.reasons.append(f"{catalog[0]}{f' and {len(catalog) - 1} more' if len(catalog) > 1 else ''}: "
                         "read by the dev-kit catalog check (devkit-static)")

    bench_ci = [f for f in files if cls(f) == "bench-ci"]
    if bench_ci:
        d.bench_ci = bench_ci
        files = [f for f in files if cls(f) != "bench-ci"]
        d.reasons.append(f"{len(bench_ci)} bench CI file(s), e.g. {bench_ci[0]}: Build and Test runs none of it")
        if not files:
            d.run_tests = False
            d.suites = set()
            d.reasons.append("bench CI only: product builds, NPU tests and dev-kit jobs skipped")
            return d

    files = changes.drop_inert_model_info(d, files, git, head_catalog_text)
    if d.inert and not [f for f in files if cls(f) != "docs"]:
        d.run_tests = False
        d.suites = set()
        d.reasons.append("nothing else changed: product builds, NPU tests and dev-kit jobs skipped")
        return d

    outside = [f for f in files if cls(f) == "outside"]
    if outside:
        d.outside = outside
        files = [f for f in files if cls(f) != "outside"]
        d.reasons.append(f"{len(outside)} file(s) no Build and Test job uses, e.g. {outside[0]} "
                         f"({matches[outside[0]].rule.label(outside[0])})")
        if not [f for f in files if cls(f) != "docs"]:
            d.run_tests = False
            d.suites = set()
            d.reasons.append("nothing else changed: product builds, NPU tests and dev-kit jobs skipped")
            return d

    # changes.py's content rules for a pull request and its merge queue entry
    # (changes.drop_unchanged): comment-only Python and dev-kit build timings
    # are no change.
    if pull_request:
        unchanged = len(d.inert)
        files = changes.drop_unchanged(d, files, git)
        if len(d.inert) > unchanged and not [f for f in files if cls(f) != "docs"]:
            d.run_tests = False
            d.suites = set()
            d.reasons.append("nothing else changed: product builds, NPU tests and dev-kit jobs skipped")
            return d

    units = changes.load_build_units(root)
    if any(
        (f.startswith("flm-dev-kit/aie2p-launchlib/") or "switches/" in f or f.endswith(".switches"))
        and not changes.is_non_code(f)
        for f in files
    ):
        d.switch_arrival_canary = True
    bench = next((f for f in files if changes.is_bench_source(f, units)), None)
    if bench is not None:
        d.bench_source = bench
        d.reasons.append(f"{bench}: dev-kit engine or kernel source")
    if bench is not None or changes.MODEL_LIST in files:
        changes.add_bench_selection(d, files, git, devkit_engines, root)

    no_bitstream = [f for f in files if changes.xclbin_no_bitstream(f, units)]
    if no_bitstream:
        d.devkit_catalog = True
        d.reasons.append(f"{no_bitstream[0]}: kernel host program or route viewer, which no bitstream "
                         "build reads: no dev-kit area; devkit-static only")
    devkit = [f for f in files if cls(f) in ("devkit", "image") and f not in no_bitstream]
    for path in devkit:
        m = matches[path]
        areas = set(DEVKIT_AREAS) if m.get("areas") == "all" else set(m.get("areas"))
        if m.cls == "image":
            d.devkit_areas |= areas
            d.image_only.append(path)
            d.reasons.append(f"{path}: the kernel build image, which devkit-aie-image.yml builds and tests")
            continue
        if m.get("areas") == "all":
            d.devkit_areas |= areas
            d.source_areas |= areas
            d.reasons.append(f"{path} is in no dev-kit area: every dev-kit area")
            continue
        own, extra = m.get("areas")[0], set(m.get("areas")[1:])
        d.devkit_areas.add(own)
        if m.get("stage") is False:
            continue
        d.source_areas.add(own)
        d.source_areas |= extra
        d.devkit_areas |= extra
    if devkit:
        d.reasons.append(f"{len(devkit)} changed flm-dev-kit file(s), e.g. {devkit[0]}: dev-kit areas "
                         f"{d.devkit_value() or 'none'}")

    in_devkit = set(devkit) | set(no_bitstream)
    code = [f for f in files if cls(f) != "docs" and f not in in_devkit]
    # changes.add_devkit_families decides a product file's link to the
    # engines with its own tables; the manifest's devkit-link and
    # engine-build-ci facets decide it here, so it sees no product file.
    linked = next((f for f in code if "dll" in matches[f].link_areas and "devkit-ci" not in matches[f].tags), None)
    if linked is not None:
        d.devkit_families = changes.every_engine_family(devkit_engines, head_catalog_text)
        d.devkit_everything = True
        # A dev-kit file whose reach is not known keeps the whole tier (changes.py tier_block).
        d.tier_block = d.tier_block or changes.devkit_wide(files, devkit_engines, git)[1]
        d.reasons.append(f"{linked} (linked by the dev-kit engines): every dev-kit engine's families")
    else:
        changes.add_devkit_families(d, files, [], devkit_engines, git, engine_libs, head_catalog_text)
        if d.devkit_build is not None and any("engine-build-ci" in matches[f].tags for f in code):
            d.devkit_build = None
    d.suites = set()
    if not code:
        d.run_tests = False
        d.reasons.append("no product code changed: product builds and NPU tests skipped")
        return d
    d.reasons.append(f"{len(code)} of {len(files)} changed file(s) are product code, e.g. {code[0]}")

    chosen = set(d.devkit_areas)  # changes.py: the areas something but the dev-kit CI selects
    for path in code:
        m = matches[path]
        if "devkit-ci" in m.tags and not (m.get("build_only") or m.get("gpu")):
            # changes.py's line rule for build-and-test.yml (bat_devkit_change).
            if path == changes.BUILD_AND_TEST and not changes.bat_devkit_change(git):
                d.reasons.append(f"{path}: no dev-kit job changed: no dev-kit area for it")
                continue
            d.devkit_ci.append(path)
            new = set(DEVKIT_AREAS) - d.devkit_areas
            d.devkit_areas |= set(DEVKIT_AREAS)
            if new:
                d.reasons.append(f"{path}: CI the dev-kit jobs run -> every dev-kit area")
            continue
        if m.link_areas:
            d.devkit_areas |= m.link_areas
            d.source_areas |= m.link_areas
            chosen |= m.link_areas
    # changes.py devkit_smoke: the dev-kit CI alone selected the dll area,
    # and none of it is the engine build CI (engine-build-ci), which keeps
    # the full build.
    d.devkit_smoke = (bool(d.devkit_ci) and "dll" not in chosen
                      and not any("engine-build-ci" in matches[p].tags for p in d.devkit_ci))
    shipped = [f for f in code if "shipped-kernel" in matches[f].tags]
    if shipped and "xclbin" not in d.devkit_areas:
        d.devkit_areas.add("xclbin")
        d.xclbin_compare_only = True
        d.reasons.append(f"{shipped[0]}: shipped kernel(s) -> xclbin, rebuilt to compare")

    head_catalog = changes.load_catalog(head_catalog_text)
    gpu_fams = changes.gpu_families(head_catalog)
    d.gpu_smallest = changes.gpu_smallest_models(head_catalog)
    xclbin_families = changes.xclbin_folders(head_catalog)
    # changes.kernel_index: the changed kernel files' outputs and the models
    # that load them, read as changes.py reads them (kernel_models).
    kernels = changes.kernel_index(code, git, head_catalog, root, devkit_engines)
    tables = changes.with_written_rows(changes.family_tables(devkit_engines, head_catalog, git, root))
    # changes.py's reading of a pull request's model wiring (changes.model_wiring):
    # the registries' and the link list's lines reach their families alone.
    wired = changes.model_wiring(d, code, git, head_catalog, devkit_engines, xclbin_families, tables,
                                 root) if pull_request else {}

    headers = changes.source_build_headers(root)
    source = next((f for f in code if ("source" in matches[f].tags or f in headers)
                   and (f not in wired or wired[f].source)), None)
    # changes.py's line rule for build-and-test.yml (bat_source_change): only
    # the jobs on the models-from-source path reach those jobs.
    if source is None and changes.BUILD_AND_TEST in code and changes.bat_source_change(git):
        source = changes.BUILD_AND_TEST
    if source is not None:
        d.source_build = True
        d.reasons.append(f"{source}: built or loaded by the models-from-source and model-extension jobs")

    gpu_code = []
    for path in code:
        m = matches[path]
        if m.get("build_only"):
            d.build_only.append(path)
            d.reasons.append(f"{path}: packaged or checks a package ({m.rule.label(path)}): packages build")
            continue
        if path in wired:
            changes.add_wiring(d, path, wired[path], head_catalog, gpu_fams)
            continue
        hit = _families(m, xclbin_families, tables)
        if m.get("gpu"):
            gpu_code.append(path)
            if hit is None:
                continue
        if hit and hit[1]:
            if m.rule.impact == "suite":
                # A suite's own file naming the families its pr tier lists no
                # model of: changes.SUITE_FAMILIES, every model (families),
                # as changes.py adds them for the file's TEST_SCOPES suite.
                new = set(hit[1]) - d.families
                if new:
                    d.families |= new
                    d.reasons.append(f"{path}: {hit[0]} -> {', '.join(sorted(new))} (its suite lists no pr "
                                     "model: every model)")
            else:
                # changes.add_family_hit: code's families (a frontend's, an
                # engine's) are one model each on a pull request or a merge
                # queue entry (one_model_families), a kernel file's output
                # the smallest model that loads it (kernel_models), a draft
                # family of two kinds of drafter in full.
                changes.add_family_hit(d, path, hit, kernels=kernels)
            d.gpu_path_families |= changes.gpu_path_hit(path, hit, gpu_fams)
            if m.get("hipep") == "gpu-family" and (gpu_fams is None or gpu_fams & set(hit[1])):
                d.reach_hipep(f"{path}: {hit[0]} also runs oga-hipep models")
        suites = m.get("suites")
        if suites == "catalog":
            continue
        # changes.py families_only: confined only when the file's suites come
        # from its families (not tests, the harness, speech code or no family).
        # changes.py panel: such a file runs a panel on a pull request, the
        # stand-in (model_panel) when every such file is code no family owns
        # (changes.UNCONFINE_KINDS "shared") beside the families the change
        # touches, none of it the HTTP plumbing (changes.add_panel's "http",
        # which keeps the http or server panel). Each file is of changes.py's
        # kind: a suite's own file (its TEST_SCOPES) a test; speech code
        # (asr-full) speech, though its rules list the asr suite as a test's
        # do; the harness (changes.NPU_TEST_HARNESS: the npu_test package,
        # impact harness here, and the npu-test and install-package actions,
        # impact workflow) a test. A model's wiring (changes.add_wiring,
        # above) unconfines nothing but a speech family's, as speech; a
        # registry or link-list edit changes.model_wiring does not read as
        # wiring is decided here by its rule (code no family owns, "shared"),
        # as changes.py decides it by its path, and beside a touched family
        # speech code serves is speech code too (changes.add_unread_wiring,
        # after the catalog files).
        scoped = any(re.match(pattern, path) for pattern, _ in changes.TEST_SCOPES)
        if isinstance(suites, list) and (scoped or "asr-full" not in m.tags):
            d.unconfine(f"{path} changes tests or the harness", "tests")
            changes.add_panel(d, path)
        elif "asr-full" in m.tags:
            d.unconfine(f"{path} is speech code the whole ASR set tests", "speech")
            changes.add_panel(d, path)
        elif not (suites == "family" and hit and hit[1]):
            harness = m.rule.impact == "harness" or changes.NPU_TEST_HARNESS.match(path)
            d.unconfine(f"{path} belongs to no model family", "tests" if harness else "shared")
            changes.add_panel(d, path)
        if isinstance(suites, list):
            d.add_suites(set(suites))
        elif suites == "family" and hit and hit[1]:
            d.add_suites(changes.family_suites(hit[1], head_catalog))
        else:
            d.all_suites(path, hit[0] if hit else m.rule.label(path))
    if gpu_code:
        d.reach_hipep(f"{gpu_code[0]}: oga-hipep backend, which Test Windows HIPEP tests")
    d.gpu_backend_code = any(changes.GPU_BACKEND_CODE.match(f) for f in code)
    d.gpu_suite_change = any(changes.gpu_suite_test(f) for f in code)
    tagged = [f for f in code if "hipep" in matches[f].tags and f not in wired]
    # changes.py's line rule for build-and-test.yml (bat_hipep_change): only
    # the jobs on Test Windows HIPEP's path reach it.
    if changes.BUILD_AND_TEST in code and changes.bat_hipep_change(git):
        tagged.append(changes.BUILD_AND_TEST)
    if tagged:
        # The smoke test on a pull request, a queue entry and a push, whatever
        # the tag marks (hipep_smoke); the families come from gpu_path_hit.
        d.reach_hipep(f"{tagged[0]}: on the oga-hipep path, which Test Windows HIPEP tests")

    changes.add_catalog_files(d, code, git, head_catalog_text, head_catalog)
    changes.drop_unlisted_families(d, head_catalog)
    # changes.py's rule for a registry or link-list edit not read as a
    # model's wiring beside a touched family speech code serves: speech code
    # too, the server panel and the whole ASR set.
    changes.add_unread_wiring(d, code, wired, tables, head_catalog)
    changes.add_asr(d, [f for f in code if "asr-full" in matches[f].tags],
                    [f for f in code if "asr-lines" in matches[f].tags], git)
    return d


# ---------------------------------------------------------------------------
# The Windows overlay.

def blobs(repo: Path, specs: list) -> Optional[dict]:
    """git cat-file --batch for "rev:path" specs -> {spec: text or None}
    (None: absent or binary); None when git cannot answer."""
    if not specs:
        return {}
    try:
        res = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch"],
                             input=("\n".join(specs) + "\n").encode("utf-8"), capture_output=True)
    except OSError:
        return None
    if res.returncode != 0:
        return None
    data, pos, out = res.stdout, 0, {}
    for spec in specs:
        end = data.find(b"\n", pos)
        if end < 0:
            out[spec] = None
            continue
        header = data[pos:end].decode("utf-8", "replace").split()
        pos = end + 1
        if len(header) != 3 or header[1] == "missing":
            out[spec] = None
            continue
        size = int(header[2])
        body = data[pos:pos + size]
        pos += size + 1
        out[spec] = None if header[1] != "blob" or b"\0" in body[:8000] else body.decode("utf-8", "replace")
    return out


def unknown_hit(why: str) -> platform_hunks.Hit:
    """The overlay's answer when it cannot read the change: every Windows
    variant, the HIPEP job too (D1: an unknown change runs everything)."""
    return platform_hunks.Hit("(the change)", "U", platform_hunks.WINDOWS, "npu", True, why)


def windows_hits(manifest: Manifest, files: Optional[list], git: Optional[changes.Git], repo: Path) -> list:
    """The overlay's hits: path rules for every file, and with a diff the
    changed lines platform_hunks finds Windows-only. Fails closed: unknown
    files, a base with no merge base, or a diff git cannot give is a hit
    (rule U). Without git (--files) only the path rules apply."""
    if files is None:
        return [unknown_hit("the changed files are unknown")]
    hits = manifest.windows_path_hits(files)
    if git is None:
        return hits
    if not git.merge_base:
        return hits + [unknown_hit(f"no merge base of {git.base} and {git.head}: the changed lines are unknown")]
    code = [f for f in files if platform_hunks.language(f) and not manifest.windows_inert.match(f)]
    if not code:
        return hits
    diff = git._git("diff", "-U0", "--no-renames", "--no-color", f"{git.base}...{git.head}", "--",
                    *(f":(literal){f}" for f in code))
    specs = [f"{rev}:{f}" for f in code for rev in (git.merge_base, git.head)]
    texts = blobs(repo, specs) if diff is not None else None
    if diff is None or texts is None:
        return hits + [unknown_hit("git could not give the diff or the files: the changed lines are unknown")]

    def show(side: str, path: str) -> Optional[str]:
        return texts.get(f"{git.merge_base if side == 'base' else git.head}:{path}")

    return hits + platform_hunks.analyze_diff(
        diff, show, kind_of=lambda p: "cpu-win" if manifest.test_paths.match(p) else None,
        vendored=lambda p: bool(manifest.vendored.match(p)), unknown=manifest.unknown_macros)


# ---------------------------------------------------------------------------

@dataclass
class Inputs:
    files: Optional[list]
    git: Optional[changes.Git]
    head_catalog: Optional[str]
    engines: Optional[changes.DevkitEngines]
    engine_libs: frozenset
    repo: Path
    swap_verified: bool
    pull_request: bool = False
    merge_group: bool = False
    push: bool = False
    # changes.py --swap-carried: the swap commit whose verdict the head carries.
    swap_carried: str = ""
    # changes.py --pr-body-file: the pull request's description, for its Test
    # models line (changes.apply_models_line); None when not given.
    pr_body: Optional[str] = None


def gather(args) -> Inputs:
    """changes.main's inputs, read the same way."""
    known_base = bool(args.base.strip("0 "))
    git = changes.Git(args.repo, args.base, args.head) if known_base else None
    if args.files is not None:
        files: Optional[list] = [f.replace("\\", "/") for f in args.files]
    else:
        files = git.files() if git else None
    head_catalog = git.show("head", changes.MODEL_LIST) if git else None
    if head_catalog is None:
        try:
            head_catalog = (args.repo / changes.MODEL_LIST).read_text(encoding="utf-8")
        except OSError:
            head_catalog = None
    engines_text = git.show("head", changes.DEVKIT_ENGINES) if git else None
    if engines_text is None:
        try:
            engines_text = (args.repo / changes.DEVKIT_ENGINES).read_text(encoding="utf-8")
        except OSError:
            engines_text = None
    engines = changes.DevkitEngines.parse(engines_text)
    body = None
    if getattr(args, "pr_body_file", None):
        try:
            body = Path(args.pr_body_file).read_text(encoding="utf-8", errors="replace")
        except OSError:
            body = None
    return Inputs(files, git, head_catalog, engines, changes.engine_library_files(engines, args.repo),
                  args.repo, args.swap_verified == "true", getattr(args, "event", "") == "pull_request",
                  getattr(args, "event", "") == "merge_group", getattr(args, "event", "") == "push",
                  getattr(args, "swap_carried", "") or "", body)


def finish(decision: changes.Decision, inp: Inputs, decide_fn) -> dict:
    """changes.main's event and swap handling and its Test models line (the
    same post-step, changes.apply_models_line, for both selectors), then the
    outputs."""
    decision.pull_request = inp.pull_request
    decision.merge_group = inp.merge_group
    decision.push = inp.push
    if inp.swap_verified:
        decision.skip_for_swap(inp.swap_carried)
    elif inp.git and decision.devkit_stage():
        changes.after_swap(decision, inp.git, inp.head_catalog, inp.engines, inp.repo, decide_fn=decide_fn)
    changes.apply_models_line(decision, inp.pr_body, inp.head_catalog)
    return decision.outputs()


def select_outputs(inp: Inputs, manifest: Manifest) -> tuple:
    """(outputs, reasons, hits) of the manifest's decision, "windows" and
    "windows_variants" included: the Windows packages its hits name, sorted
    (an unknown change's hit names both), empty when windows is false."""

    def decide_fn(files, git, head_catalog_text, engines, engine_libs, repo):
        return decide(files, manifest, git, head_catalog_text, engines, engine_libs, repo)

    d = decide(inp.files, manifest, inp.git, inp.head_catalog, inp.engines, inp.engine_libs, inp.repo,
               pull_request=inp.pull_request or inp.merge_group)
    outputs = finish(d, inp, decide_fn)
    hits = windows_hits(manifest, inp.files, inp.git, inp.repo)
    windows = bool(hits) and not inp.swap_verified
    outputs["windows"] = str(windows).lower()
    outputs["windows_variants"] = ",".join(sorted(set().union(*(h.variants for h in hits)))) if windows else ""
    return outputs, d.reasons, hits


def legacy_outputs(inp: Inputs) -> dict:
    d = changes.decide(inp.files, inp.git, inp.head_catalog, inp.engines, inp.engine_libs, inp.repo,
                       pull_request=inp.pull_request or inp.merge_group)
    return finish(d, inp, changes.decide)


def report(path: Path, inp: Inputs, manifest: Manifest, ours: Optional[dict], legacy: Optional[dict],
           hits: list, error: Optional[str], limit: int = 200) -> None:
    """Appends the shadow plan's markdown to path (the step summary)."""
    out = ["## Manifest selector (shadow)", ""]
    if error:
        out += ["ci_select.py failed; changes.py decided this run:", "", "```", error, "```", ""]
    if ours is not None and legacy is not None:
        keys = [k for k in legacy if k != "summary" and ours.get(k) != legacy[k]]
        if keys:
            out += [f"{len(keys)} output(s) differ from changes.py (which decided this run):", "",
                    "| output | changes.py | ci_select.py |", "|---|---|---|"]
            out += [f"| {k} | `{legacy[k] or ' '}` | `{ours.get(k) or ' '}` |" for k in keys]
        else:
            out.append("Every output agrees with changes.py.")
        out.append("")
    if ours is not None:
        variants = ours.get("windows_variants") or ""
        out.append(f"windows (the NPU scope's Windows signal): **{ours.get('windows')}**"
                   + (f" ({variants})" if variants else ""))
        out += [f"- `{h.line()}`" for h in hits[:limit]]
        out.append("")
    if inp.files:
        out += ["| changed file | rule | impact |", "|---|---|---|"]
        for f in inp.files[:limit]:
            rule = manifest.rule_for(f)
            where = f"`{rule.glob_for(f)}` (rules[{rule.index}])" if rule else "**none**"
            out.append(f"| `{f}` | {where} | {rule.impact if rule else '-'} |")
        if len(inp.files) > limit:
            out.append(f"| ... {len(inp.files) - limit} more | | |")
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="", help="Base commit; empty or all-zero means unknown.")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--files", nargs="*",
                        help="Changed files, instead of diffing base...head (no hunk rules then).")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--github-output", action="store_true",
                        help="Also append the outputs to $GITHUB_OUTPUT.")
    parser.add_argument("--swap-verified", default="", choices=("", "true", "false"))
    parser.add_argument("--swap-carried", default="",
                        help="With --swap-verified true: the swap commit whose verdict the head carries.")
    parser.add_argument("--event", default="",
                        help="The GitHub event; merge_group selects as pull_request does "
                             "(changes.Decision.pr_selection), and only pull_request may reuse main's "
                             "packages (build).")
    parser.add_argument("--pr-body-file", default="",
                        help="The pull request's description (changes.py --pr-body-file): its Test models line, "
                             "if any, as changes.py applies it (changes.apply_models_line).")
    parser.add_argument("--compare", action="store_true",
                        help="Also run changes.py's decision and print the outputs that differ.")
    parser.add_argument("--report", type=Path, default=None,
                        help="Append the shadow report (markdown) to this file.")
    args = parser.parse_args(argv)
    if args.swap_carried and not changes.SHA.match(args.swap_carried):
        parser.error(f"--swap-carried {args.swap_carried!r} is no commit id")

    manifest = Manifest.load(args.manifest or args.repo / MANIFEST)
    inp = gather(args)
    ours = legacy = None
    hits: list = []
    error = None
    try:
        ours, reasons, hits = select_outputs(inp, manifest)
    except UnknownPath as exc:
        error = str(exc)
    except changes.ConfigError as exc:
        error = f"{exc}"
    if args.compare:
        try:
            legacy = legacy_outputs(inp)
        except changes.ConfigError as exc:
            legacy = None
            error = (error or "") + f"\nchanges.py: {exc}"
    if args.report:
        report(args.report, inp, manifest, ours, legacy, hits, error)
    if error:
        # In shadow (--report) a warning, so a passing run carries no error
        # annotation for a file it did not touch. Nothing is written to
        # $GITHUB_OUTPUT: the NPU scope takes no answer as a Windows change.
        level = "warning" if args.report else "error"
        print(f"::{level} file={MANIFEST}::" + error.replace("\n", "%0A"))
        return 1
    for reason in reasons:
        print(f"select: {reason}")
    for h in hits:
        print(f"windows: {h.line()}")
    for key, value in ours.items():
        print(f"{key}={value}")
    if legacy is not None:
        differ = [k for k in legacy if k != "summary" and ours.get(k) != legacy[k]]
        print(f"compare: {len(differ)} output(s) differ from changes.py" + (": " + ", ".join(differ) if differ else ""))
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in ours.items())
    return 0


if __name__ == "__main__":
    sys.exit(main())
