#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The NPU scope: the NPU test jobs and suites a change cannot reach, which
a pull request, a merge queue entry or a push to main may then leave out.

    npu_scope.py --event <name> --ref <ref> --same-repo true|false --release true|false
                 --base <sha> --head <sha> [--repo <checkout>] [--repository <owner/name>]
                 [detect-changes' outputs: --suites --hrx-suites --source --new-models --families
                  --one-model-families --kernel-models --families-only --test-models-list
                  --test-models --test-models-source --asr-full --devkit-stage]
                 [the manifest selector's: --windows --windows-variants]
                 [--labels <name,name>] [--pr-body-file <file>] [--pr-read true]
                 [the switches: --win-hrx-gate --win-xrt-gate --hrx-rest --source-tests]
                 [--github-output] [--summary <file>] [--report <file>]

Build and Test's changes job runs it (its step "NPU scope", python3 -I, the
run's own checkout) after detect-changes and the manifest selector, whose
outputs it takes as arguments: it reads the selector's Windows answer and
does not work it out again. It does not run on a push to main the merge
queue tested (the "Merge queue provenance" before it): no NPU test job runs
there, and the queue entry's run decided for that tree, so the push writes
no cut to its report that it did not make. It writes every output in
OUTPUTS, which the NPU test jobs read: each section below says what one
does and holds the gate that decides it, if any, which has a repository
variable that turns it off (its switch argument; .github/ci/manifest.yml
switches: has its dates and when to roll it back). An empty output runs
the job or the suites as before: so do a gate's error, which leaves its
outputs empty and its reason in the report, and the step's, which never
fails the job.

A gate cuts nothing unless the common rule allows it (eligible):
  - the run is a pull request from a branch of this repository, a merge
    queue entry (merge_group) or a push to refs/heads/main. A fork's pull
    request runs every job: GitHub gives its run no repository variable,
    so no switch could roll a cut back there. So do a tag or a release,
    the nightly, the weekly run and a dispatch;
  - it is not a release (--release true);
  - the changed files are known: a base (a tag push and a branch's first
    push have none), a merge base of base and head, and a file list git
    gives; and there is one at least: changes.py tests everything for an
    empty diff (an empty commit pushed to test again), and so the scope
    cuts nothing there.
The decider rule (decider) cuts nothing for a change to the code that
decides what the run tests: this file, changes.py, ci_select.py,
platform_hunks.py, .github/ci/manifest.yml, the detect-changes action, and
build-and-test.yml's changes job or its lines outside the jobs (the env and
permissions the changes job reads). The copy that runs is the pull
request's own, unlike the judges of the changes job, which run main's: so
no change to the gates decides its own run's cuts, and a pull request that
changes them runs every job.

The Windows gates keep their job when the pull request opts in (opt_in): it
carries the label run-windows (in any case), on the pull request or on the
one a merge queue entry names (read when the run starts: after adding it,
Re-run all jobs or push), or its description closes (GitHub's closing
keywords: close, fix, resolve and their forms) an issue of this repository
that is open, labelled ci-failure and has a Test Windows job in the failure
table ci_alert.py writes; at most OPT_IN_ISSUES such issues are read, and
one the API cannot give opts in. So does a pull request or merge queue
entry whose labels and description the changes job could not read
(--pr-read not "true": an API error, labels that do not parse, a queue ref
that names no pull request), which may carry the label.

What a gate cuts it says three ways: a ::notice each, with what runs it
instead and how to opt in; a section of the step summary (--summary); and
the report (--report, JSON: every gate's outputs and reasons), which the
changes job uploads as the npu-scope artifact (30 days), so a rollback can
list the merges a gate skipped.

Standard library only, with changes.py, platform_hunks.py and
npu_test/plan.py from the same checkout.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
# python3 -I leaves this file's directory off sys.path.
sys.path.insert(0, str(HERE))
import changes  # noqa: E402

REPO_ROOT = changes.REPO_ROOT
BUILD_AND_TEST = changes.BUILD_AND_TEST

# The code that decides what a Build and Test run tests (the decider rule,
# above): this file and what it reads its answers from. A changed one keeps
# every job, as does a change to build-and-test.yml's DECIDER_JOBS or to its
# lines outside the jobs.
DECIDERS = re.compile(r"^\.github/(script/ci/(npu_scope|changes|ci_select|platform_hunks)\.py$"
                      r"|ci/manifest\.yml$|actions/detect-changes/)")
DECIDER_JOBS = frozenset({"changes"})

# What reaches the HRX runtime, and so on Windows Test Windows HRX: the
# pinned HRX package and the HRX engines (src/lib/hrx: an engine swap),
# the kernels both runtimes load, the HRX C++ bindings, the NPU command and
# buffer code both runtimes run, the device code, and the dev kit's HRX
# build files.
HRX_RUNTIME = re.compile(
    r"^(hrx-integration/|src/lib/hrx/|src/xclbins/|src/include/hrx_cpp/|src/include/npu_utils/"
    r"|src/include/(buffer|device_runtime)\.hpp$|src/common/npu_device\.cpp$"
    r"|flm-dev-kit/FLM_DLL/(cmake/flm_hrx\.cmake$|hrx\.mk$|include/hrx_cpp/))")
# The same for XRT: its engines (named here in full: the manifest's Windows
# overlay names only their .dll and .lib), the kernels, the NPU command and
# buffer code (npu_utils holds npu_utils_xrt.hpp), the device code, and the
# dev kit's Windows XRT build file.
XRT_RUNTIME = re.compile(
    r"^(src/lib/xrt/|src/xclbins/|src/include/npu_utils/|src/include/(buffer|device_runtime)\.hpp$"
    r"|src/common/npu_device\.cpp$|flm-dev-kit/FLM_DLL/cmake/flm_xrt_win\.cmake$)")
# The Windows build and test CI: the Windows build, its workflow and the
# MSI, the package install and npu-test actions (their PowerShell branches
# run on Windows alone), the Windows dependencies, and the per-OS ASR
# expectations (asr_eval/expected.json: its windows and windows-hrx rows).
WINDOWS_CI = re.compile(
    r"^\.github/(workflows/win-build\.yml$|actions/(win-build|win-msi|install-package|npu-test)/"
    r"|windows-deps/|script/ci/setup_windows_deps\.ps1$|script/npu_test/assets/asr_eval/expected\.json$)")
# The npu_test harness, which every NPU test job runs, and the tests of the
# OS in its Python: a branch on them runs on Windows alone or not there
# (server.py starts and stops flm in a process group of its own and with
# Ctrl-Break, suites/pressure.py reads the CPU from the registry and the
# memory with tasklist and GlobalMemoryStatusEx), so a changed line there
# (harness_windows) is Windows test CI too, which no Linux job runs.
HARNESS_PY = re.compile(r"^\.github/script/npu_test/.+\.py$")
OS_TEST = re.compile(r"\b(os\.name|sys\.platform|platform\.system|IS_WINDOWS|windll|winreg|msvcrt"
                     r"|CTRL_BREAK_EVENT|CREATE_NEW_PROCESS_GROUP)\b")

# The opt-in (above): the label (compared in lower case: GitHub's label
# names are case-insensitive), the issues' label and failure table (as
# ci_alert.py writes them: LABEL, failure_table; test_npu_scope.py checks
# both), the jobs of that table whose issue opts the Windows gates' jobs in,
# and how many of the issues a description closes are read.
OPT_IN_LABEL = "run-windows"
CI_FAILURE_LABEL = "ci-failure"
FAILURE_TABLE = "| Job | Case | Model | Detail |"
WINDOWS_JOB = re.compile(r"^Test Windows ")
OPT_IN_ISSUES = 5
# The events whose run reads a pull request's labels and description.
PULL_EVENTS = ("pull_request", "merge_group")
# GitHub's closing keywords before an issue: #N, owner/name#N or the
# issue's URL (closed_issues leaves another repository's out).
CLOSES = re.compile(
    r"(?<![\w-])(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)[ \t]*:?[ \t]*"
    r"(?:(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#|#|https?://github\.com/(?P<url>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"/issues/)(?P<number>[0-9]{1,9})(?![\w-])", re.IGNORECASE)
# How much of a description is read.
MAX_BODY = 200_000


# ---------------------------------------------------------------------------
# The gates' registry.

@dataclass
class Verdict:
    """A gate's answer: its outputs (name -> value), whether it cut
    anything, why, and the notice a cut prints."""
    outputs: dict
    cut: bool
    why: str
    notice: str = ""
    error: str = ""


@dataclass
class Gate:
    """A gate: what it decides (title), the outputs it writes (OUTPUTS
    holds their values when it cuts nothing), its switch (the argument
    holding the repository variable's value, the variable, and the value
    that turns it off), and the function that decides."""
    title: str
    outputs: tuple
    switch: str
    variable: str
    off: str
    decide: Callable

    @property
    def keep(self) -> dict:
        return {k: OUTPUTS[k] for k in self.outputs}


# Every output of the step, with its value when nothing is cut (the
# sections below say what each does): written on every run the step makes,
# a gate's verdict replacing its own.
OUTPUTS: dict = {}
# Every gate, in the order the report lists them (gate() fills it).
GATES: list = []


def gate(title: str, outputs: tuple, switch: str, variable: str, off: str) -> Callable:
    """Registers a decide(change) -> Verdict function as a gate."""
    def register(fn: Callable) -> Callable:
        GATES.append(Gate(title, tuple(outputs), switch, variable, off, fn))
        return fn
    return register


# ---------------------------------------------------------------------------
# The change, and what the gates read of it.

def items(text: Optional[str]) -> list:
    """The entries of a comma-separated output, blanks left out."""
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def first(files: list, rx: re.Pattern) -> Optional[str]:
    return next((f for f in files if rx.match(f)), None)


class Change:
    """The run's change and what the gates read of it, each read once:
    the changed files (None when they are unknown, and why), git, the
    description, the labels, the opt-in. A read that fails raises, so the
    gate that asked runs its jobs (run_gates)."""

    def __init__(self, args, api=None):
        self.args = args
        self.repo = Path(args.repo)
        self.api = api
        self.git: Optional[changes.Git] = None
        self.files: Optional[list] = None
        self.unknown = ""
        self._seen: dict = {}
        if not (args.base or "").strip("0 "):
            self.unknown = "there is no base to diff against (a tag push, a branch's first push)"
            return
        self.git = changes.Git(self.repo, args.base, args.head)
        if not self.git.merge_base:
            self.unknown = f"{args.base[:10]} and {args.head[:10]} have no merge base git can find"
            return
        self.files = self.git.files()
        if self.files is None:
            self.unknown = "git cannot list the changed files"

    def once(self, key, fn: Callable):
        if key not in self._seen:
            self._seen[key] = fn()
        return self._seen[key]

    def path(self, rx: re.Pattern) -> Optional[str]:
        """The first changed file rx matches."""
        return first(self.files or [], rx)

    def workflow_change(self, jobs: frozenset) -> Optional[str]:
        """What changed in build-and-test.yml's jobs (changes.jobs_view: a
        `- *name` step alias as the step it names; comments and blank lines
        left out) or in its lines outside the jobs; None when neither did.
        Fails closed: a side git cannot show, or a workflow whose jobs cannot
        be told apart, is a change."""
        def read() -> Optional[str]:
            if BUILD_AND_TEST not in (self.files or []):
                return None
            base, head = self.git.show("base", BUILD_AND_TEST), self.git.show("head", BUILD_AND_TEST)
            if base is None or head is None:
                return "its changed lines cannot be read"
            try:
                return changes.views_change(changes.jobs_view(base, jobs), changes.jobs_view(head, jobs))
            except changes.UnknownWorkflowShape as exc:
                return str(exc)
        return self.once(("workflow", jobs), read)

    def windows(self, variant: str) -> Optional[str]:
        """Why the manifest selector's Windows answer keeps variant's jobs
        (win-xrt or win-hrx), or None: it found no code only a Windows
        package compiles, or found some only for the other variant. No
        answer (the selector failed, which writes nothing, or did not run:
        CI_SELECTOR legacy) counts as Windows code for both."""
        answer = (self.args.windows or "").strip()
        if answer not in ("true", "false"):
            return ("the manifest selector gave no Windows answer (it failed, or CI_SELECTOR is legacy), "
                    "so the change counts as reaching Windows")
        if answer == "false":
            return None
        variants = items(self.args.windows_variants)
        if not variants or variant in variants:
            return (f"the manifest selector found code only a Windows package compiles "
                    f"({', '.join(variants) or 'its variants unknown'})")
        return None

    def labels(self) -> list:
        return items(self.args.labels)

    def body(self) -> str:
        """The pull request's description (--pr-body-file), "" without one."""
        def read() -> str:
            if not self.args.pr_body_file:
                return ""
            with open(self.args.pr_body_file, encoding="utf-8", errors="replace") as fh:
                return fh.read(MAX_BODY)
        return self.once("body", read)

    def closed_failures(self) -> list:
        """(number, jobs, error) for each issue of this repository the
        description closes (closed_issues), read once: jobs those of its
        failure table when it is an open ci-failure issue (failure_jobs; []
        for any other issue), or None, and error why the API did not give
        it."""
        def read() -> list:
            numbers = closed_issues(self.body(), self.args.repository)
            if not numbers:
                return []
            api = self.api or changes.GitHub(self.args.repository, os.environ.get("GH_TOKEN", ""))
            out = []
            for number in numbers:
                try:
                    out.append((number, failure_jobs(api.get(f"issues/{number}")), ""))
                except changes.GitHubError as exc:
                    out.append((number, None, str(exc)))
            return out
        return self.once("closed failures", read)

    def opt_in(self, jobs: re.Pattern = WINDOWS_JOB) -> Optional[str]:
        """Why the pull request opts in (see above), or None: an unread pull
        request, the label, or a closed ci-failure issue with a job jobs
        matches in its failure table (the Windows jobs by default), in the
        order the description names them; an issue the API does not give
        opts in where it stands."""
        def read() -> Optional[str]:
            if self.args.event in PULL_EVENTS and (self.args.pr_read or "").strip() != "true":
                return ("the changes job could not read its labels and description (its step \"Read the pull "
                        "request's description\" warns why), so it may carry the label")
            if OPT_IN_LABEL in {label.lower() for label in self.labels()}:
                return f"the pull request has the label {OPT_IN_LABEL}"
            for number, found, error in self.closed_failures():
                if found is None:
                    return f"its description closes #{number}, which the GitHub API does not give ({error})"
                job = next((j for j in found if jobs.match(j)), None)
                if job:
                    return f"its description closes #{number}, an open {CI_FAILURE_LABEL} issue of {job}"
            return None
        return self.once(("opt-in", jobs.pattern), read)


def closed_issues(body: str, repository: str) -> list:
    """The issues of repository a description closes (CLOSES): the first
    OPT_IN_ISSUES of them, in order, without repeats."""
    out: list = []
    for m in CLOSES.finditer(body or ""):
        repo = m.group("repo") or m.group("url")
        if repo and repo.lower() != (repository or "").lower():
            continue
        number = int(m.group("number"))
        if number not in out:
            out.append(number)
    return out[:OPT_IN_ISSUES]


def failure_jobs(issue) -> list:
    """The jobs in an issue's failure table (ci_alert.py failure_table) when
    the issue is open and labelled ci-failure; [] otherwise."""
    if not isinstance(issue, dict) or issue.get("state") != "open":
        return []
    labels = {str(l.get("name") if isinstance(l, dict) else l) for l in issue.get("labels") or []}
    if CI_FAILURE_LABEL not in labels:
        return []
    lines = str(issue.get("body") or "").splitlines()
    out = []
    for i, line in enumerate(lines):
        if line.strip() != FAILURE_TABLE:
            continue
        for row in lines[i + 1:]:
            row = row.strip()
            if not row.startswith("|"):
                break
            job = row.strip("|").split("|", 1)[0].strip()
            if job and not set(job) <= set("-: "):
                out.append(job)
    return out


def windows_failure(issue) -> list:
    """The Test Windows jobs of failure_jobs(issue)."""
    return [job for job in failure_jobs(issue) if WINDOWS_JOB.match(job)]


# ---------------------------------------------------------------------------
# The rules every gate follows, and the reasons both Windows gates share.

def eligible(args, change: Change) -> str:
    """"" when the common rule lets a gate cut (above); else why not."""
    if (args.release or "").strip().lower() == "true":
        return "a release runs every job"
    if args.event == "pull_request":
        if (args.same_repo or "").strip().lower() != "true":
            return ("a pull request from a fork runs every job: GitHub gives its run no repository variable, "
                    "so no switch could roll a cut back")
    elif args.event == "push":
        if args.ref != "refs/heads/main":
            return f"a push to {args.ref or 'an unknown ref'}, not to main, runs every job"
    elif args.event != "merge_group":
        return f"a {args.event or 'run of no known event'} runs every job"
    if change.files is None:
        return f"the changed files are unknown ({change.unknown}), so every job runs"
    if not change.files:
        return "no file changed (an empty commit, pushed to test again), so every job runs, as changes.py runs them"
    return ""


def decider(change: Change) -> str:
    """"" when the change leaves the deciding code alone (the decider rule,
    above); else what it changes."""
    hit = change.path(DECIDERS)
    if hit:
        return f"{hit} decides what this run tests (the decider rule), so every job runs"
    why = change.workflow_change(DECIDER_JOBS)
    if why:
        return f"{BUILD_AND_TEST}: {why}, which decides what this run tests (the decider rule), so every job runs"
    return ""


def os_branch_lines(text: str) -> Optional[set]:
    """The numbers (from 1) of the lines of Python source text that run on
    one OS alone, or may: each line that names an OS test (OS_TEST); every
    line of an if statement, a while loop or a conditional expression whose
    test names one (its other branches too: which branch is Windows' is not
    told apart), or names a module's variable assigned from an expression
    that does (IS_WINDOWS = os.name == "nt", under any name; a function's
    own, such as ok = ctypes.windll...(...), would make every if ok of the
    file one). None when the source does not parse."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    lines = text.split("\n")

    def source(node) -> str:
        return "\n".join(lines[node.lineno - 1:node.end_lineno or node.lineno])

    out = {n for n, line in enumerate(lines, 1) if OS_TEST.search(line)}
    derived = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None \
                and OS_TEST.search(source(node.value)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            derived |= {t.id for t in targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)) and (
                OS_TEST.search(source(node.test))
                or any(isinstance(n, ast.Name) and n.id in derived for n in ast.walk(node.test))):
            out.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return out


def harness_windows(change: Change) -> Optional[str]:
    """The first changed line of the npu_test harness (HARNESS_PY) in an OS
    branch of its side (os_branch_lines of the base for a removed line, of
    the head for an added one), or None. Fails closed: a diff git cannot
    give, or a side it cannot show or Python cannot parse, counts as one."""
    files = [f for f in change.files if HARNESS_PY.match(f)]
    if not files:
        return None
    import platform_hunks
    git = change.git
    diff = git._git("diff", "-U0", "--no-renames", "--no-color", f"{git.base}...{git.head}", "--",
                    *(f":(literal){f}" for f in files))
    if diff is None:
        return "git cannot give the changed lines of the npu_test harness, so they count as Windows test CI"
    branches: dict = {}
    for path, hunks in platform_hunks.parse_diff(diff).items():
        for hunk in hunks:
            for sign, number, _ in hunk:
                side = "base" if sign == "-" else "head"
                if (path, side) not in branches:
                    text = git.show(side, path)
                    branches[(path, side)] = None if text is None else os_branch_lines(text)
                where = f"{path}:{'old' if sign == '-' else 'new'}:{number}"
                if branches[(path, side)] is None:
                    return f"{where}: its {side} side cannot be read as Python, so it counts as Windows test CI"
                if number in branches[(path, side)]:
                    return f"{where} is in an OS branch of the npu_test harness, Windows test CI"
    return None


# The HRX packages, for hrx_only_lines: both, whose HRX jobs the HRX rest
# gate narrows, or Windows HRX's alone, whose test job the Windows HRX gate
# skips.
HRX_PACKAGES = frozenset({"lin-hrx", "win-hrx"})
WIN_HRX = frozenset({"win-hrx"})


def hrx_only_lines(change: Change, packages: frozenset) -> Optional[str]:
    """The first changed line that an HRX package of packages compiles and
    no XRT package does, or None: platform_hunks.hrx_only_hits on the diff
    of the changed C/C++, CMake and Makefiles (git diff -U0 base...head,
    both sides from git as ci_select.windows_hits reads them). Fails
    closed: a diff or a side git cannot give counts as such a line."""
    import platform_hunks
    code = [f for f in change.files if platform_hunks.language(f) in platform_hunks.CONDITIONAL_LINE]
    if not code:
        return None
    git = change.git
    unread = "git cannot give the changed lines of the code files, so they count as HRX-only"
    diff = git._git("diff", "-U0", "--no-renames", "--no-color", f"{git.base}...{git.head}", "--",
                    *(f":(literal){f}" for f in code))
    raw = git.raw_diff(code) if diff is not None else None
    if raw is None:
        return unread
    ids = sorted({blob for entry in raw.values() for blob in entry[3:5] if blob.strip("0")})
    blobs = git.blobs(ids) if ids else {}
    if blobs is None:
        return unread

    def show(side: str, path: str) -> Optional[str]:
        blob = (raw.get(path) or ("",) * 5)[3 if side == "base" else 4]
        data = blobs.get(blob) if blob.strip("0") else None
        return None if data is None or b"\0" in data[:8000] else data.decode("utf-8", "replace")

    hits = platform_hunks.hrx_only_hits(diff, show, packages=packages)
    if not hits:
        return None
    h = hits[0]
    if h.rule == "G":
        return f"{h.path}: an edited condition moves code into or out of what only an HRX package compiles ({h.where})"
    if h.rule == "U":
        return f"{h.path}:{h.where}: the changed lines cannot be read, so they count as HRX-only"
    return f"{h.path}:{h.where} is code only an HRX package compiles (rule {h.rule})"


def windows_reasons(change: Change, variant: str, runtime: re.Pattern, jobs: frozenset) -> Optional[str]:
    """The first reason the change keeps the Windows test job of variant
    (win-xrt or win-hrx), or None: the part both Windows gates share.
      - the run stages dev-kit files (devkit-stage), or adds or republishes
        a model (new-models), which every test job tests;
      - a changed file reaches its runtime (runtime: HRX_RUNTIME or
        XRT_RUNTIME) or is Windows build or test CI (WINDOWS_CI), or a
        changed line of the npu_test harness is in an OS branch
        (harness_windows);
      - the manifest selector finds code only a Windows package of variant
        compiles, or gives no answer (Change.windows);
      - build-and-test.yml's jobs of that package changed (jobs: its build
        and test jobs, Change.workflow_change);
      - the pull request opts in (Change.opt_in)."""
    args = change.args
    if (args.devkit_stage or "").strip() == "true":
        return "the run stages dev-kit files into the packages (devkit-stage)"
    new = items(args.new_models)
    if new:
        return f"the change adds or republishes {', '.join(new[:3])}{' ...' if len(new) > 3 else ''} (new-models)"
    hit = change.path(runtime)
    if hit:
        return f"{hit} reaches the {variant.split('-')[1].upper()} runtime"
    hit = change.path(WINDOWS_CI)
    if hit:
        return f"{hit} is Windows build or test CI"
    why = harness_windows(change)
    if why:
        return why
    why = change.windows(variant)
    if why:
        return why
    why = change.workflow_change(jobs)
    if why:
        return f"{BUILD_AND_TEST}: {why}"
    why = change.opt_in()
    if why:
        return f"it opts in: {why}"
    return None


# ---------------------------------------------------------------------------
# win-hrx-runs: "false" leaves Test Windows HRX, both parts, out of the run
# (its if:). Linux HRX and the nightly keep the rest, and Windows XRT
# wherever it runs.

OUTPUTS["win-hrx-runs"] = "true"

# Test Windows HRX's jobs in build-and-test.yml: a change to them (its
# build, which it installs, or its own lines, a step it aliases included)
# keeps it.
WIN_HRX_JOBS = frozenset({"test-win-hrx", "build-win-hrx"})


@gate("Test Windows HRX", ("win-hrx-runs",), "win_hrx_gate", "CI_WIN_HRX_GATE", "off")
def win_hrx_runs(change: Change) -> Verdict:
    """win-hrx-runs "false", which skips Test Windows HRX (both parts),
    unless one of these holds (then "true", and why):
      - windows_reasons for win-hrx: dev-kit staging, a new model, an
        HRX_RUNTIME or WINDOWS_CI file or a harness OS branch, the
        selector's Windows answer naming win-hrx (or no answer), a change to
        WIN_HRX_JOBS, the opt-in;
      - a changed line that Windows HRX compiles and no XRT package does
        (hrx_only_lines, WIN_HRX): the FLM_USE_HRX code no XRT job runs.
    Why: in 12-17..12-28 its 585 runs caught nothing another job did not,
    and each Windows-HRX-only failure of 11-03..12-28 came from such a
    change (npu_utils and rebuilt engines, #1233; a dev-kit import, #1073;
    an engine library refresh, #1044; a vision engine refresh, #1060; a
    staged engine, #1270) or from the nightly. The nightly runs it on every
    merge, 5 to 24 hours later; Linux HRX keeps testing the change, and so
    does Windows XRT wherever it runs. On a merge queue entry the job's
    Windows pressure hammer goes too, which the queue keeps
    (CI_PRESSURE_WIN_HAMMER) and the nightly net, reading pushes alone,
    does not take up: those models wait for the nightly's rotation there,
    while the entry's Test Windows XRT, which no gate skips there, hammers
    them."""
    why = windows_reasons(change, "win-hrx", HRX_RUNTIME, WIN_HRX_JOBS) or hrx_only_lines(change, WIN_HRX)
    if why:
        return Verdict({"win-hrx-runs": "true"}, False, f"Test Windows HRX runs: {why}")
    reason = ("the change reaches no HRX or NPU runtime or binary, no code only a Windows or an HRX package "
              "compiles, no Windows build or test CI and no Windows HRX job, adds no model and stages no dev-kit "
              "file")
    where = ("The nightly runs it." if change.args.event == "push" else
             "The nightly runs it. The label run-windows and Re-run all jobs run it here.")
    return Verdict({"win-hrx-runs": "false"}, True, f"Test Windows HRX is not run: {reason}",
                   f"Windows HRX not run: {reason}. {where}")


# ---------------------------------------------------------------------------
# hrx-suites and win-xrt-suites: when not empty, the suites the HRX jobs
# (Linux and Windows) and Test Windows XRT run instead of detect-changes'
# (the changes job's hrx-suites output, test-win-xrt's PART_RUNS and Test
# step).

OUTPUTS.update({"hrx-suites": "", "win-xrt-suites": ""})


# ---------------------------------------------------------------------------
# win-xrt-runs: "false" leaves a pull request's Test Windows XRT, both
# parts, out of its run (its if:). lin-xrt-api-extra: the models Test Linux
# XRT's api suite runs the core and os-sensitive cases of, in its rest
# part, for the ones Windows would have run.

OUTPUTS.update({"win-xrt-runs": "true", "lin-xrt-api-extra": ""})


# ---------------------------------------------------------------------------
# source-tests: "false" leaves the models-from-source test jobs (Linux and
# Windows) out of the run (their if:); their builds still run.

OUTPUTS["source-tests"] = "true"


# ---------------------------------------------------------------------------
# Running the gates, and what the step writes.

def keep(g: Gate, why: str) -> Verdict:
    return Verdict(g.keep, False, why)


def run_gates(args, change: Change, gates: Optional[list] = None) -> tuple:
    """(why no gate may cut, or "", [(gate, verdict)], the outputs): the
    common rule, the decider rule and each gate's switch first, then the
    gate. An error leaves that gate's outputs empty (its jobs run); one in
    the decider rule keeps every gate."""
    gates = GATES if gates is None else gates
    try:
        why_not = eligible(args, change) or decider(change)
    except Exception as exc:  # noqa: BLE001 - any failure runs every job
        why_not = f"the decider rule could not be checked ({exc!r}), so every job runs"
    results = []
    outputs = dict(OUTPUTS)
    for g in gates:
        switch = (getattr(args, g.switch, "") or "").strip().lower()
        try:
            if why_not:
                verdict = keep(g, why_not)
            elif switch == g.off:
                verdict = keep(g, f"{g.variable} is {g.off}, so it cuts nothing")
            else:
                verdict = g.decide(change)
        except Exception as exc:  # noqa: BLE001 - a gate's failure runs its jobs
            verdict = Verdict({k: "" for k in g.outputs}, False, f"the gate failed ({exc!r}), so its jobs run",
                              error=repr(exc))
        outputs.update({k: verdict.outputs.get(k, "") for k in g.outputs})
        results.append((g, verdict))
    return why_not, results, outputs


def one_line(value) -> str:
    return " ".join(str(value).split())


def summary_text(args, change: Change, why_not: str, results: list, outputs: dict) -> str:
    files = change.files
    out = ["## NPU scope", "",
           f"{args.event or 'no event'} {args.ref}: "
           + (f"{len(files)} changed file(s). " if files is not None else "")
           + (why_not or "Each gate cuts what the change cannot reach.")]
    if results:
        out += ["", "| What | Switch | Outputs | Why |", "|---|---|---|---|"]
        for g, v in results:
            values = ", ".join(f"`{k}={val}`" if val else f"`{k}` empty" for k, val in v.outputs.items())
            switch = getattr(args, g.switch, "") or "unset"
            out.append(f"| {g.title} | `{g.variable}` {switch} | {values} | "
                       f"{'**cut**: ' if v.cut else ''}{one_line(v.why).replace('|', '¦')} |")
    out += ["", "Outputs: " + ", ".join(f"`{k}={v}`" if v else f"`{k}` empty" for k, v in outputs.items())]
    return "\n".join(out) + "\n"


def report_data(args, change: Change, why_not: str, results: list, outputs: dict) -> dict:
    return {"event": args.event, "ref": args.ref, "base": args.base, "head": args.head,
            "files": change.files, "eligible": not why_not, "why_not": why_not, "outputs": outputs,
            "gates": [{"title": g.title, "variable": g.variable, "switch": getattr(args, g.switch, "") or "",
                       "outputs": v.outputs, "cut": v.cut, "why": v.why, "error": v.error}
                      for g, v in results]}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--event", default="", help="github.event_name")
    p.add_argument("--ref", default="", help="github.ref")
    p.add_argument("--same-repo", default="", help='"true" unless a pull request from a fork')
    p.add_argument("--release", default="", help="the workflow's release input")
    p.add_argument("--base", default="", help="detect-changes' BASE: empty or all-zero is unknown")
    p.add_argument("--head", default="HEAD", help="detect-changes' HEAD")
    p.add_argument("--repo", default=str(REPO_ROOT), help="the checkout")
    p.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or "ROCm/FastFlowLM")
    for name in ("suites", "hrx-suites", "source", "new-models", "families", "one-model-families",
                 "kernel-models", "families-only", "test-models-list", "test-models", "test-models-source",
                 "asr-full", "devkit-stage"):
        p.add_argument(f"--{name}", default="", help=f"detect-changes' {name}")
    p.add_argument("--windows", default="", help="the manifest selector's windows output (empty: none)")
    p.add_argument("--windows-variants", default="", help="the manifest selector's windows_variants")
    p.add_argument("--labels", default="", help="the pull request's labels, comma-separated")
    p.add_argument("--pr-body-file", default="", help="the pull request's description")
    p.add_argument("--pr-read", default="", help='"true" once the changes job read the pull request\'s labels and '
                                                 'description (on a pull request or merge queue entry, anything '
                                                 'else counts as opted in)')
    for name, variable in (("win-hrx-gate", "CI_WIN_HRX_GATE"), ("win-xrt-gate", "CI_WIN_XRT_GATE"),
                           ("hrx-rest", "CI_HRX_REST"), ("source-tests", "CI_SOURCE_TESTS")):
        p.add_argument(f"--{name}", default="", help=f"the repository variable {variable}")
    p.add_argument("--github-output", action="store_true", help="append the outputs to $GITHUB_OUTPUT")
    p.add_argument("--summary", default="", help="append the Markdown here (the step summary)")
    p.add_argument("--report", default="", help="write the report (JSON) here")
    return p


def main(argv: Optional[list] = None, api=None) -> int:
    args = parser().parse_args(argv)
    try:
        change = Change(args, api)
        why_not, results, outputs = run_gates(args, change)
    except Exception as exc:  # noqa: BLE001 - the step never fails the job
        print(f"::warning title=NPU scope::the NPU scope failed ({exc!r}): every job runs as before")
        return 0
    print(f"npu-scope: {why_not or 'each gate cuts what the change cannot reach'}")
    for g, v in results:
        print(f"npu-scope: {g.title}: {', '.join(f'{k}={val}' for k, val in v.outputs.items())}: {v.why}")
        if v.cut and v.notice:
            print(f"::notice title=NPU scope::{one_line(v.notice)}")
        if v.error:
            print(f"::warning title=NPU scope::{g.title}: {one_line(v.why)}")
    for key, value in outputs.items():
        print(f"{key}={one_line(value)}")
    writes = []
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if target:
            writes.append((target, "a", "".join(f"{k}={one_line(v)}\n" for k, v in outputs.items())))
        else:
            print("::warning title=NPU scope::--github-output given but $GITHUB_OUTPUT is not set")
    if args.summary:
        writes.append((args.summary, "a", summary_text(args, change, why_not, results, outputs)))
    if args.report:
        writes.append((args.report, "w", json.dumps(report_data(args, change, why_not, results, outputs),
                                                     indent=1) + "\n"))
    for path, mode, text in writes:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, mode, encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        except OSError as exc:
            print(f"::warning title=NPU scope::cannot write {path}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
