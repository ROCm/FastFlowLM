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
                 [a merge queue entry's: --queue-ref <ref> --npu-judge <npu> --mq-scope <value>]
                 [the record's alone: --panel --api-modules --test-models-api --test-models-hipep
                  --hipep --hipep-smoke --hipep-core-only --hipep-families --hipep-models --tier
                  --case-tiers --mq-live --api-line-cap --selector --hipep-only]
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
The HRX rest gate keeps every suite for the same opt-in, an issue of a job
whose suites it narrows (HRX_REST_JOB) counting as well.

After the gates, on a merge queue entry alone, the merge queue's scope
(queue_scope, CI_MQ_SCOPE) leaves to the pull request's own run what that
run already tested on its own base: the suites but chat, the
models-from-source tests and the Linux pressure hammer, each only where
that run (tested_run: read through the API, with the job's token) passed
the parts it leaves out, and its selection record (below; its npu-scope
artifact, read as the merge queue carry reads it, made by the changes job
of its latest attempt) holds the entry's selection of them: the same Test
models line and switches, for a part of a Windows job the same opt-in,
and of each part the same models or fewer in the same suites or fewer
(record_attempt, record_problem, opt_in_problem, part_held). A passed
part does not say what it ran: an entry whose line was deleted since that
run (no run starts, and the merge queue's check of the line reads one)
selects every model where that run tested the listed ones. With no such
run, or a read that fails, it cuts nothing; where no record holds the
entry's selection of a cut's parts (none, an unreadable or older one, an
earlier attempt's, any difference), the entry keeps them, and a notice
says why. It narrows the gates' outputs (never widens them) under the
same common and decider rules, and writes three outputs of its own.

What a gate cuts it says three ways: a ::notice each, with what runs it
instead and how to opt in; a section of the step summary (--summary); and
the report (--report, JSON: every gate's outputs and reasons), which the
changes job uploads as the npu-scope artifact (30 days), so a rollback can
list the merges a gate skipped. The report also holds the run's selection
record (selection_record: the values every NPU test job's selection is
made of, after the scope, the switches that change what they run, and the
opt-in), which the merge queue carry (the changes step "Queue carry")
compares between a merge queue entry and its pull request's run, the merge
queue's scope reads of the pull request's run before it cuts, and a push
the merge queue tested reads of its merge_group run (push_carry's pinned:
the Test models line that entry tested); the record's own arguments
decide nothing here.

Standard library only, with changes.py, platform_hunks.py,
npu_test/plan.py and, for the record, the merge queue carry's module
(push_carry, and what it imports; carry()) from the same checkout.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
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
    anything, why, and the notice a cut prints (notices: the merge queue's
    scope's, which makes several cuts: one each, and one for each reason
    its pull request's run's selection record kept a cut's parts in the
    entry, printed whether or not it cut)."""
    outputs: dict
    cut: bool
    why: str
    notice: str = ""
    error: str = ""
    notices: list = field(default_factory=list)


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

# The suites the HRX rest cut leaves out: those of the models no chat
# change reaches (embedding, rerank, tts, decision) and of speech (asr).
# The HRX jobs then run chat alone, and Test Windows XRT the other suites
# in run order (changes.SUITES, npu_test's ORDER).
NON_CHAT_SUITES = ("embedding", "rerank", "tts", "decision", "asr")
HRX_CHAT_SUITES = "chat"
WIN_XRT_CHAT_SUITES = ",".join(s for s in changes.SUITES if s not in NON_CHAT_SUITES)
# The jobs whose suites it narrows, in build-and-test.yml (a change to them
# keeps every suite: its edited lines, such as the rest part's
# asr-expected-key, would run nowhere before the nightly), and the npu-test
# action they run the suites through.
HRX_REST_JOBS = frozenset({"test-lin-hrx-portable", "test-win-hrx", "test-win-xrt"})
NPU_TEST_ACTION = re.compile(r"^\.github/actions/npu-test/")
# The failure-table jobs whose open ci-failure issue, closed by the pull
# request's description, opts every suite in (Change.opt_in): those it
# narrows, a fix to one of their suites being one to test there.
HRX_REST_JOB = re.compile(r"^Test (Windows (XRT|HRX)|Linux HRX portable)\b")
# The server's non-chat endpoints: their handlers (/v1/embeddings, which
# changes.py maps to no family; /v1/rerank and /v1/audio/speech, which it
# maps to theirs), and in the files every endpoint shares (the routes, the
# REST handler and its guard: the decision endpoint, /v1/systemone, is
# rest_handler.cpp's) a changed line that names one, as changes.py's
# ASR_SHARED and ASR_WORDS do for speech recognition.
NON_CHAT_ENDPOINTS = re.compile(r"^src/server/(embedding|rerank|speech)_handler\.cpp$")
NON_CHAT_SHARED = re.compile(r"^src/server/(rest_handler\.(cpp|hpp)|server_routes\.cpp|server\.cpp|http_guard\.hpp)$")
NON_CHAT_WORDS = re.compile(r"systemone|/v1/decisions|embed|rerank|speech|\btts\b", re.IGNORECASE)


def non_chat_endpoint(change: Change) -> Optional[str]:
    """Why a changed file or line is a non-chat endpoint's (above), or
    None; fails closed when git cannot give the shared files' lines."""
    hit = change.path(NON_CHAT_ENDPOINTS)
    if hit:
        return f"{hit} serves a non-chat suite's endpoint"
    files = [f for f in change.files if NON_CHAT_SHARED.match(f)]
    if not files:
        return None
    lines = change.git.changed_lines(files)
    if lines is None:
        return f"the changed lines of {files[0]} cannot be read, so they count as a non-chat endpoint's"
    hit = next((l for l in lines.splitlines() if NON_CHAT_WORDS.search(l[1:])), None)
    if hit is None:
        return None
    return f"a changed line of {', '.join(files[:2])} names a non-chat endpoint: {one_line(hit)[:120]}"


def head_catalog(change: Change) -> dict:
    """The head's catalog (src/model_list.json), from git, else the
    checkout's; ValueError when neither can be read."""
    text = change.git.show("head", changes.MODEL_LIST) if change.git else None
    if text is None:
        try:
            text = (change.repo / changes.MODEL_LIST).read_text(encoding="utf-8")
        except OSError:
            text = None
    catalog = changes.load_catalog(text)
    if not catalog:
        raise ValueError(f"{changes.MODEL_LIST} cannot be read")
    return catalog


def family_kind(family: str, catalog: dict) -> Optional[str]:
    """Why a family's models are not the chat suite's alone, or None: a
    family of models no chat suite tests (npu_test plan.py
    NON_CHAT_FAMILIES and NON_CHAT_LABELS, changes.py
    NON_CHAT_FAMILY_SUITES), or one that hears audio, whose speech the asr
    suite tests (a catalog entry with asr true in a family that is not a
    transcription one: gemma4e and its drafts and flash builds, gemma4-12b,
    today). plan.py's tables are the pull request's (it is no decider, as
    it would cancel every cut of a harness change such as #1656's): a
    family it drops from them stays a non-chat one by changes.py's
    NON_CHAT_FAMILY_SUITES, a decider that lists every one of them
    (test_npu_scope.py checks), so dropping a known non-chat family does
    not make the gate cut more."""
    sys.path.insert(0, str(HERE.parent))
    from npu_test.plan import NON_CHAT_FAMILIES, NON_CHAT_LABELS, TRANSCRIBE_FAMILIES
    entries = [e for e in catalog.values() if changes.family_of(e) == family]
    labels = {label for e in entries for label in (e.get("label") or []) if isinstance(label, str)}
    if family in NON_CHAT_FAMILIES or family in changes.NON_CHAT_FAMILY_SUITES or labels & NON_CHAT_LABELS:
        return f"{family} is no chat family (its suite is not chat)"
    if not entries:
        return f"{family} has no entry in the head's catalog, so what its models need is not known"
    if any(e.get("asr") is True for e in entries) and family not in TRANSCRIBE_FAMILIES:
        return f"{family} hears audio (the asr suite tests its speech)"
    return None


@gate("The HRX rest part and Windows XRT's non-chat suites", ("hrx-suites", "win-xrt-suites"), "hrx_rest",
      "CI_HRX_REST", "always")
def hrx_rest(change: Change) -> Verdict:
    """hrx-suites "chat" (the HRX jobs, Linux and Windows, run their chat
    part alone) and win-xrt-suites WIN_XRT_CHAT_SUITES (Test Windows XRT
    leaves out NON_CHAT_SUITES) when every one of these holds; else both
    empty, and why not:
      - the change selects every suite (suites "all": an explicit list names
        what it touches, prefix_cache included), and the HRX jobs' suites
        hold chat and more (so the chat part runs, and with it pressure);
      - no dev-kit staging, new model, speech change (asr-full), Test models
        line, families-only selection or kernel model, which pick their
        own suites or models;
      - no family it touches (families, one-model-families) is a non-chat
        one or hears audio (family_kind, from the head's catalog);
      - no HRX_RUNTIME file changed (an engine swap, kernels, the NPU
        command and device code), whose dispatch the rest suites exercise,
        and no line only an HRX package compiles (hrx_only_lines of
        HRX_PACKAGES: FLM_USE_HRX code in a shared file, such as
        modeling_hy_memory.cpp's HRX prefill cap);
      - no change to the jobs whose suites it narrows (HRX_REST_JOBS) or to
        the npu-test action, whose edited lines would run nowhere;
      - no non-chat endpoint's code (non_chat_endpoint);
      - the manifest selector found no Windows-only code (its answer known
        and "false");
      - the pull request does not opt in (Change.opt_in for HRX_REST_JOB:
        the label run-windows, an unread pull request, or a description
        that closes an open ci-failure issue of a job it narrows).
    Why: in 12-14..12-28 these suites found none of the 18 real bugs; the
    HRX rest jobs ran 597 times with no catch of their own, and no FAIL
    line was in 221 HRX rest logs nor in the non-chat suites of 166 Windows
    XRT logs. Test Linux XRT runs them all on such a change, Windows XRT
    keeps prefix_cache, and the nightly runs every suite on all four jobs."""
    args = change.args
    suites, hrx = (args.suites or "").strip(), items(args.hrx_suites)
    keep_why = None
    if suites != "all":
        keep_why = f"the change selects its suites ({suites or 'none'}), which run as selected"
    elif "chat" not in hrx or hrx == ["chat"]:
        keep_why = f"the HRX suites are {args.hrx_suites or 'none'}, not chat and more"
    elif (args.devkit_stage or "").strip() == "true":
        keep_why = "the run stages dev-kit files into the packages (devkit-stage)"
    elif items(args.new_models):
        keep_why = f"the change adds or republishes {', '.join(items(args.new_models)[:3])} (new-models)"
    elif (args.asr_full or "").strip() == "true":
        keep_why = "the change reaches speech code (asr-full)"
    elif (args.test_models_list or "").strip() or items(args.test_models):
        keep_why = "the pull request's Test models line names the models"
    elif (args.families_only or "").strip() == "true":
        keep_why = "the change is confined to its families (families-only), whose suites it picks"
    elif items(args.kernel_models):
        keep_why = f"its changed kernels run on {', '.join(items(args.kernel_models)[:3])} (kernel-models)"
    if keep_why is None:
        families = items(args.families) + items(args.one_model_families)
        if families:
            catalog = head_catalog(change)
            keep_why = next(filter(None, (family_kind(f, catalog) for f in dict.fromkeys(families))), None)
    if keep_why is None:
        hit = change.path(HRX_RUNTIME)
        if hit:
            keep_why = f"{hit} reaches the NPU runtime, whose dispatch the rest suites run"
    if keep_why is None:
        hit = change.path(NPU_TEST_ACTION)
        if hit:
            keep_why = f"{hit} is the npu-test action, which runs the suites it would leave out"
    if keep_why is None:
        why = change.workflow_change(HRX_REST_JOBS)
        if why:
            keep_why = f"{BUILD_AND_TEST}: {why}, a job whose suites it would narrow"
    if keep_why is None:
        keep_why = non_chat_endpoint(change)
    if keep_why is None:
        keep_why = hrx_only_lines(change, HRX_PACKAGES)
    if keep_why is None and (args.windows or "").strip() != "false":
        keep_why = change.windows("win-xrt") or change.windows("win-hrx") or "the manifest selector found Windows code"
    if keep_why is None:
        why = change.opt_in(HRX_REST_JOB)
        if why:
            keep_why = f"it opts in: {why}"
    if keep_why:
        return Verdict({"hrx-suites": "", "win-xrt-suites": ""}, False, f"every selected suite runs: {keep_why}")
    reason = ("the change selects every suite and touches no family that is not a chat one or that hears audio, "
              "no speech code, no NPU runtime, no code only an HRX or a Windows package compiles, no non-chat "
              "endpoint and none of the jobs it narrows")
    here = (" The label run-windows (then Re-run all jobs) runs them here." if change.args.event in PULL_EVENTS
            else "")
    return Verdict({"hrx-suites": HRX_CHAT_SUITES, "win-xrt-suites": WIN_XRT_CHAT_SUITES}, True,
                   f"the HRX rest part and Windows XRT's {', '.join(NON_CHAT_SUITES)} are not run: {reason}",
                   f"HRX rest part and Windows XRT's non-chat suites not run: {reason}. The HRX jobs run chat and "
                   f"Test Windows XRT {WIN_XRT_CHAT_SUITES.replace(',', ', ')}; Test Linux XRT runs every suite, "
                   f"and the nightly runs them all.{here} CI_HRX_REST \"always\" runs them on every run.")


# ---------------------------------------------------------------------------
# win-xrt-runs: "false" leaves a pull request's Test Windows XRT, both
# parts, out of its run (its if:). lin-xrt-api-extra: the models Test Linux
# XRT's api suite runs the core and os-sensitive cases of, in its rest
# part, for the ones Windows would have run.

OUTPUTS.update({"win-xrt-runs": "true", "lin-xrt-api-extra": ""})

# Test Windows XRT's jobs in build-and-test.yml: its build, the MSI built
# from it and the test job itself (which holds the steps the other Windows
# test jobs alias).
WIN_XRT_JOBS = frozenset({"test-win-xrt", "build-win-xrt", "msi-win-xrt"})


def api_stand_in(change: Change) -> str:
    """The models whose api core and os-sensitive cases Test Linux XRT's
    rest part runs for a pull request whose Windows XRT the gate left out:
    Windows' api pick that Linux XRT does not run (npu_test plan.py
    API_PR_BY_OS, windows minus linux: qwen3:0.6b today), when the run
    selects api ("all", or a list with it) and no Test models line picks
    the models; else "". The table is the pull request's, as is the harness
    its jobs run (plan.py is no decider): the stand-in is the pick that
    pull request's own Windows XRT would have run, and it decides no cut."""
    sys.path.insert(0, str(HERE.parent))
    from npu_test.plan import API_PR_BY_OS
    args = change.args
    suites = (args.suites or "").strip()
    if (args.test_models_list or "").strip() or not (suites == "all" or "api" in items(suites)):
        return ""
    linux = set(API_PR_BY_OS.get("linux", []))
    return ",".join(m for m in API_PR_BY_OS.get("windows", []) if m not in linux)


@gate("Test Windows XRT on a pull request", ("win-xrt-runs", "lin-xrt-api-extra"), "win_xrt_gate",
      "CI_WIN_XRT_GATE", "off")
def win_xrt_runs(change: Change) -> Verdict:
    """win-xrt-runs "false" (a pull request's Test Windows XRT, both parts,
    is skipped) and lin-xrt-api-extra its api stand-in (api_stand_in) on a
    pull request whose change cannot reach Windows XRT; else "true" and
    "", and why:
      - a merge queue entry and a push run it: the entry is the pull
        request's Windows test before the merge, and a push the queue
        tested runs no NPU test job;
      - windows_reasons for win-xrt: dev-kit staging, a new model, an
        XRT_RUNTIME or WINDOWS_CI file or a harness OS branch, the
        selector's Windows answer naming win-xrt (or no answer), a change
        to WIN_XRT_JOBS, the opt-in (an unread pull request's too).
    Where it runs instead: the merge queue entry (main's queue judge,
    changes.py pr_npu_run, does not take such a pull request's run for a
    test of its NPU test code), or the push to main of a pull request
    merged around the queue (the carried push carries no job its anchor
    skipped), and the nightly. Why: in 11-03..12-28 no product bug was
    caught by Windows XRT alone on such a change; its own catches of
    12-17..12-28 (#1657 on a new model's push, #1724 in the nightly, #1726
    on a staged pull request) were all on runs this keeps. The one
    Windows-only failure of a test, #1547's too strict case for
    qwen3:0.6b, is what the Linux stand-in now runs."""
    if change.args.event != "pull_request":
        where = ("a merge queue entry tests Windows XRT before the merge" if change.args.event == "merge_group"
                 else "a push to main runs it (or carries its pull request's run of it)")
        return Verdict({"win-xrt-runs": "true", "lin-xrt-api-extra": ""}, False, f"Test Windows XRT runs: {where}")
    why = windows_reasons(change, "win-xrt", XRT_RUNTIME, WIN_XRT_JOBS)
    if why:
        return Verdict({"win-xrt-runs": "true", "lin-xrt-api-extra": ""}, False, f"Test Windows XRT runs: {why}")
    reason = ("the change reaches no XRT or NPU runtime or binary, no code only a Windows XRT package compiles, no "
              "Windows build or test CI and no Windows XRT job, adds no model and stages no dev-kit file")
    stand_in = api_stand_in(change)
    linux = (f" Test Linux XRT runs the api core and os-sensitive cases of {stand_in}, Windows' api model, in its "
             "stead." if stand_in else "")
    return Verdict({"win-xrt-runs": "false", "lin-xrt-api-extra": stand_in}, True,
                   f"Test Windows XRT is not run on this pull request: {reason}",
                   f"Windows XRT not run on this pull request: {reason}. Its merge queue entry runs it, or the push "
                   f"to main if merged around the queue, and the nightly.{linux} The label run-windows and Re-run "
                   "all jobs (or a push) run it here.")


# ---------------------------------------------------------------------------
# source-tests: "false" leaves the models-from-source test jobs (Linux and
# Windows) out of the run (their if:); their builds still run.

OUTPUTS["source-tests"] = "true"

# The models-from-source package's inputs every package shares
# (changes.SOURCE_BUILD names them, since a change to them is built into
# it too): the top-level CMake files, the command line (main.cpp,
# program_args, vm_args: that package runs the same flm as any other),
# the codecs' CMake files, third_party, and the build and test CI and the
# Windows dependencies. A change to them alone leaves the source tests
# out; the hosted source builds still compile it.
SOURCE_SHARED = re.compile(
    r"^(src/(CMakeLists\.txt|CMakePresets\.json|src/main\.cpp|include/program_args\.hpp|include/utils/vm_args\.hpp"
    r"|cmake/FlmAudioCodecs\.cmake|cmake/FlmImageCodecs\.cmake)$|third_party/"
    r"|\.github/(workflows/(lin-build|win-build)\.yml$|actions/(lin-build|win-build|win-msi|npu-test)/"
    r"|script/ci/setup_windows_deps\.ps1$|windows-deps/))")
# Of those, the files whose changed lines may still be the source build's
# own (its option FLM_BUILD_GEMMA4E, the Source and Source-portable
# variants' branches, its src/detail and model-extension wiring), and the
# words that make a changed line, added or removed, one of them.
SOURCE_LINE_FILES = re.compile(
    r"^(src/(CMakeLists\.txt|CMakePresets\.json)$"
    r"|\.github/(workflows/(lin-build|win-build)\.yml$|actions/(lin-build|win-build|win-msi|npu-test)/))")
SOURCE_LINE = re.compile(r"FLM_BUILD_GEMMA4E|\b[Ss]ource\b|models-from-source|gemma4e|\bdetail\b|model.extension"
                         r"|MODEL_EXTENSION")


def source_lines(change: Change) -> Optional[str]:
    """The first changed line of SOURCE_LINE_FILES that names the source
    build (SOURCE_LINE), or None; fails closed when git cannot give them."""
    files = [f for f in change.files if SOURCE_LINE_FILES.match(f)]
    if not files:
        return None
    lines = change.git.changed_lines(files)
    if lines is None:
        return f"the changed lines of {files[0]} cannot be read, so they count as the source build's"
    hit = next((l for l in lines.splitlines() if SOURCE_LINE.search(l[1:])), None)
    if hit is None:
        return None
    return f"a changed line of {', '.join(files[:2])} names the source build: {one_line(hit)[:120]}"


@gate("The models-from-source test jobs", ("source-tests",), "source_tests", "CI_SOURCE_TESTS", "always")
def source_tests(change: Change) -> Verdict:
    """source-tests "false" (Test Linux and Test Windows models-from-source
    are skipped; their builds still run) on a change whose source output
    is "true" through shared inputs alone; else "true", and why:
      - a changed file the source build compiles or loads
        (changes.reaches_source_build: SOURCE_BUILD and the headers and
        sources of source_build_headers) that is not SOURCE_SHARED: src/detail,
        the extension bundle and its tests, src/schemas, the extension's
        CMake package files, the Gemma4e frontends and headers, the model
        extension and frontend loader, model-extension-build.yml, the
        q4_npu_eXpress, mha and aiebu libraries the engine links, and every
        file the engine or the bundle includes (npu_cmd.hpp, hrx_cpp.hpp,
        the chat, image and audio sources);
      - a changed line of SOURCE_LINE_FILES that names the source build
        (source_lines: FLM_BUILD_GEMMA4E, the Source variants, src/detail);
      - a job on their path changed in build-and-test.yml
        (changes.bat_source_change);
      - the change adds or republishes a model (new-models), or its Test
        models line names one of their models (test-models-source).
    Why: they ran 523 times in 12-14..12-28 with no failure, and of the 246
    failed runs of 11-13..12-13 none had a product bug only they caught
    (the 11-15/16 failures were host infrastructure, shared with Test
    Windows XRT). They are advisory already: summary's Verdict leaves them
    out. The nightly runs both whatever changed."""
    args = change.args
    if (args.source or "").strip() != "true":
        return Verdict({"source-tests": "true"}, False, "no models-from-source job is selected (source is not true)")
    why = None
    new, listed = items(args.new_models), items(args.test_models_source)
    if new:
        why = f"the change adds or republishes {', '.join(new[:3])} (new-models)"
    elif listed:
        why = f"the Test models line names {', '.join(listed)} (test-models-source)"
    if why is None:
        own = next((f for f in change.files
                    if changes.reaches_source_build(f, change.repo) and not SOURCE_SHARED.match(f)), None)
        if own:
            why = f"{own} is the from-source engine's or the bundle's own code"
    if why is None:
        why = source_lines(change)
    if why is None and BUILD_AND_TEST in change.files:
        job = changes.bat_source_change(change.git)
        if job:
            why = f"{BUILD_AND_TEST}: {job} (a job on the models-from-source path)"
    if why:
        return Verdict({"source-tests": "true"}, False, f"the models-from-source tests run: {why}")
    reason = ("every models-from-source input the change touches is one every package shares (the command line, "
              "CMake lines that do not name the source build, third_party, the codecs, the Windows dependencies, "
              "the build and test CI)")
    return Verdict({"source-tests": "false"}, True, f"the models-from-source tests are not run: {reason}",
                   f"Models-from-source tests not run: {reason}. Their builds still compile it, and the nightly "
                   "runs both. CI_SOURCE_TESTS \"always\" runs them on every run.")


# ---------------------------------------------------------------------------
# The merge queue's scope (CI_MQ_SCOPE): on a merge queue entry, after the
# gates above, what its pull request's own run already tested on its own
# base. lin-xrt-suites: when not empty, the suites Test Linux XRT portable
# runs instead of suites (its PART_RUNS and Test step, as win-xrt-suites
# for Test Windows XRT); lin-xrt-hammer and lin-hrx-hammer: "off" leaves
# the chat models' pressure hammer out of the chat part of Test Linux XRT
# and Test Linux HRX portable (the npu-test action's pressure-hammer; the
# models the change adds keep it). It also narrows hrx-suites,
# win-xrt-suites and source-tests, which the gates above wrote.

OUTPUTS.update({"lin-xrt-suites": "", "lin-xrt-hammer": "", "lin-hrx-hammer": ""})

# The outputs it may write, as the report shows them once it decided.
QUEUE_OUTPUTS = ("lin-xrt-suites", "hrx-suites", "win-xrt-suites", "source-tests", "lin-xrt-hammer",
                 "lin-hrx-hammer")
# CI_MQ_SCOPE's value that turns it off: the entry runs its pull request's
# selection (less what the gates cut), as before.
QUEUE_SCOPE_OFF = "pr"
CHAT_SUITE = "chat"
# What each cut leaves to the pull request's run, as the jobs API names it:
# that run must have passed each part or job with its Test step (the step
# that runs the npu_test harness, skipped in a part with nothing to run).
# A split job's (rest part, chat part): the rest part keeps the job's name
# (changes.py LINUX_XRT_JOBS, WINDOWS_XRT_JOBS); test_npu_scope.py checks
# every name against build-and-test.yml.
LIN_XRT_PARTS = changes.LINUX_XRT_JOBS
WIN_XRT_PARTS = changes.WINDOWS_XRT_JOBS
LIN_HRX_PARTS = ("Test Linux HRX portable", "Test Linux HRX portable (chat)")
WIN_HRX_PARTS = ("Test Windows HRX", "Test Windows HRX (chat)")
SOURCE_JOBS = ("Test Linux models-from-source portable", "Test Windows models-from-source")
TEST_STEP = "Test"
SUMMARY_JOB = "summary"
# A verified swap commit's run tests nothing on the NPU: the run whose
# staged dev-kit files it swaps in did. Its message's trailers name that
# run and that run's head (devkit_swap.py TRAILER_RUN, TRAILER_TESTED), it
# changes files under SWAP_ROOTS alone (devkit_swap.py BINARY_ROOTS), and
# that run's summary failed at PENDING_STEP alone, as every staging run's
# does until its swap (devkit_swap.py's). test_npu_scope.py checks the four
# against devkit_swap.py.
SWAP_RUN = "Devkit-Swap-Run"
SWAP_TESTED = "Devkit-Swap-Tested"
SWAP_ROOTS = ("src/lib/", "src/xclbins/")
PENDING_STEP = "Dev-kit swap pending"


def has_chat(suites) -> bool:
    """Whether a selection of suites (an output: "all" or a list) holds chat."""
    value = (suites or "").strip()
    return value == "all" or CHAT_SUITE in items(value)


def passed_test(job) -> bool:
    """Whether a job of the jobs API concluded success with its Test step
    run, and passed."""
    return isinstance(job, dict) and job.get("conclusion") == "success" and any(
        isinstance(st, dict) and st.get("name") == TEST_STEP and st.get("conclusion") == "success"
        for st in job.get("steps") or [])


def as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def ran_npu_test(jobs: list) -> bool:
    """Whether a run's jobs hold an NPU test job (changes.py NPU_TEST_JOB)
    that ran: neither skipped nor unfinished."""
    return any(isinstance(j, dict) and changes.NPU_TEST_JOB.match(str(j.get("name")))
               and j.get("conclusion") not in ("skipped", None) for j in jobs)


def summary_failed(jobs: list, pending: bool = False) -> str:
    """"" when a run's summary job passed, or with pending failed at
    PENDING_STEP alone; else its conclusion and the steps that failed."""
    summary = next((j for j in jobs if isinstance(j, dict) and j.get("name") == SUMMARY_JOB), None)
    if summary is None:
        return "not listed"
    conclusion = summary.get("conclusion")
    if conclusion == "success":
        return ""
    failed = [str(st.get("name")) for st in summary.get("steps") or []
              if isinstance(st, dict) and st.get("conclusion") not in ("success", "skipped", None)]
    if pending and conclusion == "failure" and failed == [PENDING_STEP]:
        return ""
    return f"{conclusion or 'not finished'}" + (f" at {', '.join(failed)}" if failed else "")


def swap_trailers(message) -> Optional[tuple]:
    """(the run id, the commit) a swap commit's message names: one SWAP_RUN
    and one SWAP_TESTED trailer in its last paragraph. None for any other
    message."""
    paragraphs = re.split(r"\n[ \t]*\n", str(message or "").strip())
    found: dict = {SWAP_RUN: [], SWAP_TESTED: []}
    for line in paragraphs[-1].splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in found:
            found[key.strip()].append(value.strip())
    run, tested = found[SWAP_RUN], found[SWAP_TESTED]
    if len(run) == 1 and len(tested) == 1 and run[0].isdigit() and changes.SHA.match(tested[0]):
        return run[0], tested[0]
    return None


def swap_shape(git, head: str, tested: str) -> str:
    """"" when head is one commit on tested that changes files under
    SWAP_ROOTS alone, as a swap commit does; else why not. Git in the
    changes job's clone, which holds the pull request's branch (commits and
    trees: no blob is read)."""
    if git is None:
        return "git cannot read it"
    parents = (git._git("rev-list", "--parents", "-n", "1", head) or "").split()[1:]
    if parents != [tested]:
        return f"its parents are {', '.join(p[:10] for p in parents) or 'not known'}, not {tested[:10]}"
    listed = git._git("diff", "--name-only", "--no-renames", tested, head)
    paths = [p for p in (listed or "").splitlines() if p.strip()]
    other = [p for p in paths if not p.startswith(SWAP_ROOTS)]
    if listed is None or not paths or other:
        return f"it changes {other[0] if other else 'nothing git can list'}, not dev-kit binaries alone"
    return ""


def tested_run(api, git, queue_ref: str) -> tuple:
    """(the run, its latest attempt's jobs, what it is, "") that tested on
    the NPU the pull request a merge queue entry's ref names, or (None, [],
    "", why none can be named), a GitHub API or git failure included:
      - its newest completed run on its head (changes.pr_newest_run), when
        that run passed its summary job and ran an NPU test job;
      - when that run passed its summary job and ran none and its head is a
        swap commit (its message names a run and that run's head,
        swap_trailers, and it is one commit on that head changing dev-kit
        binaries alone, swap_shape), the run it names: a completed
        pull_request run of Build and Test on that head and branch that
        ran an NPU test job and passed its summary job, or failed it at
        PENDING_STEP alone. A swap commit's run passes so only when the
        swap verified (the changes job's devkit_swap.py verify: the named
        run passed, and the swap holds the files it staged byte for byte;
        one that does not verify is tested on the NPU again, or fails
        devkit_swap.py check), so the named run tested the bytes the head
        holds.
    A draft's run (its summary passes with every NPU job held by npu-gate,
    and it is the newest completed one while the run that marking the
    pull request ready starts is in progress), a run whose change had
    nothing to test, and any run that did not pass give none."""
    run, jobs, where, why = changes.pr_newest_run(api, queue_ref)
    if run is None:
        return None, [], "", why
    name = f"run {run['id']}, the newest completed one on {where},"
    failed = summary_failed(jobs)
    if failed:
        return None, [], "", f"{name} did not pass its summary job ({failed})"
    if ran_npu_test(jobs):
        return run, jobs, f"run {run['id']}", ""
    swap = swap_trailers(as_dict(run.get("head_commit")).get("message"))
    if swap is None:
        return None, [], "", (f"{name} ran no NPU test job and its head is no swap commit: a draft's run, whose "
                              "NPU jobs npu-gate held, or one whose change had nothing to test")
    rid, tested = swap
    head = str(run.get("head_sha") or "")
    shape = swap_shape(git, head, tested)
    if shape:
        return None, [], "", f"{name} ran no NPU test job and its head names run {rid} as a swap commit, but {shape}"
    what = f"run {rid}, which its swap commit {head[:10]} names,"
    try:
        listed = as_dict(api.get(f"actions/workflows/{Path(BUILD_AND_TEST).name}/runs",
                                 {"event": "pull_request", "head_sha": tested, "per_page": 100})).get("workflow_runs")
        anchor = next((r for r in listed if isinstance(r, dict) and str(r.get("id")) == rid), None) \
            if isinstance(listed, list) else None
        if anchor is None or anchor.get("event") != "pull_request" or anchor.get("head_sha") != tested \
                or anchor.get("head_branch") != run.get("head_branch"):
            return None, [], "", f"{what} is no pull_request run of Build and Test on its branch at {tested[:10]}"
        if anchor.get("status") != "completed":
            return None, [], "", f"{what} has not completed ({anchor.get('status')})"
        anchor_jobs = changes.latest_jobs(api, rid)
    except changes.GitHubError as exc:
        return None, [], "", str(exc)
    failed = summary_failed(anchor_jobs, pending=True)
    if failed:
        return None, [], "", f"{what} did not pass its summary job but for {PENDING_STEP} ({failed})"
    if not ran_npu_test(anchor_jobs):
        return None, [], "", f"{what} ran no NPU test job"
    return anchor, anchor_jobs, f"run {rid} (whose staged dev-kit files its verified swap commit {head[:10]} holds)", ""


QUEUE_SCOPE = Gate("The merge queue's scope", QUEUE_OUTPUTS, "mq_scope", "CI_MQ_SCOPE", QUEUE_SCOPE_OFF,
                   lambda change: None)

# The pull request's run's selection record (selection_record, below),
# which each cut of the merge queue's scope reads before it leaves anything
# to that run: read as the merge queue carry reads it (push_carry, carry():
# the run's newest npu-scope artifact, read_record; a staged run's staging
# manifests, staged_plan) within RECORD_SECONDS, and compared part by part
# as that carry compares parts (push_carry part_view, view_held).
# CUT_PARTS: the parts each cut leaves to that run, by push_carry's keys
# (QUEUE_PARTS, QUEUE_HAMMERED, QUEUE_SINGLES). An XRT job's suites cut
# takes from its chat part too: with a panel and api that part runs the
# panel's extra suites (asr, embedding, rerank, decision) with chat, and
# with chat alone it runs chat alone (npu_test run.py chat_part), so the
# cut compares both parts. The HRX jobs split plainly (their chat part
# runs chat alone), so hrx-suites' are Linux HRX's rest part and, while
# Test Windows HRX runs here, Windows HRX's (queue_scope adds it). A part
# of a Windows job ("win-") also needs the same opt-in. CHANGES_JOB: the
# job whose NPU scope step uploads the record (build-and-test.yml's
# changes job, which has no name:, so the jobs API lists it by its id),
# whose start record_attempt reads. RECORD_READERS: the code that reads
# the records here besides this file (push_carry, and what it reads
# artifacts and manifests with), which with the code that writes them
# (push_carry RECORD_WRITERS: this file's deciders, the staging selection
# of devkit_stage, build-and-test.yml, which passes them on) is the pull
# request's own copy in its run and in its entry: a change to either
# leaves nothing to that run, as the decider rule has it for the gates.
# test_npu_scope.py checks the keys against push_carry, and the job's name
# against build-and-test.yml.
RECORD_SECONDS = 90
CUT_PARTS = {"lin-xrt-suites": ("lin-xrt-rest", "lin-xrt-chat"), "hrx-suites": ("lin-hrx-rest",),
             "win-xrt-suites": ("win-xrt-rest", "win-xrt-chat"), "source-tests": ("lin-source", "win-source"),
             "lin-xrt-hammer": ("lin-xrt-chat",), "lin-hrx-hammer": ("lin-hrx-chat",)}
WIN_HRX_REST = "win-hrx-rest"
CHANGES_JOB = "changes"
RECORD_READERS = re.compile(r"^\.github/script/ci/(push_carry|carry_verdict|devkit_swap)\.py$")


def carry():
    """The merge queue carry's module (push_carry, beside this file), whose
    code reads and compares the selection records here. Imported by name,
    and never named here as a file: changes.py's build closure follows the
    import statements and the script names of this file (a decider, which
    changes.py names), and no package build runs either file, so neither
    that module nor what it names (reuse_main, the npu_test harness) may
    count as a build input (test_changes.py Build)."""
    return importlib.import_module("push_carry")


def and_join(names: list) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def part_name(key: str) -> str:
    """How a notice names a part of push_carry's QUEUE_PARTS,
    QUEUE_HAMMERED or QUEUE_SINGLES: a split job's rest part by its job, its
    chat part as the jobs API lists it, a single job by its name."""
    pc = carry()
    if key in pc.QUEUE_PARTS:
        _, name, part = pc.QUEUE_PARTS[key]
        return f"{name}'s rest part" if part == "rest" else name
    if key in pc.QUEUE_HAMMERED:
        return pc.QUEUE_HAMMERED[key]
    return pc.QUEUE_SINGLES[key][1]


def record_attempt(artifact: dict, jobs: list, rid) -> str:
    """"" when a run's newest npu-scope artifact was made by the changes
    job its latest attempt lists (jobs, filter=latest: the attempt whose
    test jobs tested_run judged, which ran that job's outputs): made no
    earlier than that job started (times read as push_carry reads them,
    carry_verdict's parse_time). Else why not. A re-run lists each job it
    did not run again as that job ran (its times; its run_attempt is the
    re-run's, so the attempt number does not tell: run 52038646503's
    changes job of attempt 1, 160901943645, is 160935134852 of attempt 2,
    started at 01:33:37 in both), and a job it ran again started after
    every earlier attempt's upload. An earlier attempt's record is the
    newest when the latest attempt's NPU scope step uploaded none (it
    failed, or ran out of time: continue-on-error), and that attempt's test
    jobs then ran what their own changes job gave them (it reads the
    description again)."""
    pc = carry()
    job = next((j for j in jobs if isinstance(j, dict) and j.get("name") == CHANGES_JOB), None)
    started = pc.cv.parse_time(as_dict(job).get("started_at"))
    made = pc.cv.parse_time(as_dict(artifact).get("created_at"))
    if started is None or made is None:
        what = (f"its latest attempt lists no {CHANGES_JOB} job that started" if started is None
                else f"its {pc.SCOPE_ARTIFACT} artifact gives no time")
        return f"which attempt of run {rid} made its selection record is not known ({what})"
    if made < started:
        return (f"run {rid}'s selection record is an earlier attempt's (made {artifact.get('created_at')}, before its "
                f"latest attempt's {CHANGES_JOB} job started at {job.get('started_at')}), whose selection that "
                "attempt's test jobs may not have run")
    return ""


def record_values(record: dict) -> str:
    """"" when every value a selection record compares reads: each of its
    outputs and switches a string, its opt-in a string or none (null, or no
    such key: opt_in_problem keeps a Windows job's parts then). Else the
    first that does not: a record that does not read keeps every cut's
    parts, not only those whose views read that value."""
    for part, noun in (("outputs", "output"), ("switches", "switch")):
        bad = next((k for k, v in record[part].items() if not isinstance(v, str)), None)
        if bad is not None:
            return f"its {noun} {bad} is no string"
    if not isinstance(record.get("opt-in"), (str, type(None))):
        return "its opt-in is no string"
    return ""


def run_record(api, run: dict, jobs: list) -> tuple:
    """(a pull request's run's selection record, the selection its staging
    manifests record, "") as the merge queue carry reads them (push_carry:
    the run's newest npu-scope artifact, read_record; for a run whose
    record says it staged dev-kit files, staged_plan: {} when it staged
    none), or (None, {}, why not): no such artifact (none uploaded: the
    step did not run, or failed), one an earlier attempt of the run made
    (record_attempt: the latest attempt's test jobs ran what its own
    changes job gave them), one that does not read (expired, too large, no
    report in it), no record of RECORD_SCHEMA in it (schema 1, of an
    earlier copy of this file, has no opt-in), one whose values do not read
    (record_values), the record of another event's run, or a staged run
    whose manifests cannot be read or record no selection, so what its test
    jobs tested is not known. jobs: the run's latest attempt's (its changes
    job, which record_attempt reads, and its staging job, which staged_plan
    reads). api: push_carry's Api (or a fake of its artifacts and
    download_artifact); an API error raises."""
    pc = carry()
    rid = run.get("id")
    with tempfile.TemporaryDirectory() as tmp:
        artifact = pc.newest_artifacts(api.artifacts(str(rid))).get(pc.SCOPE_ARTIFACT)
        if artifact is None:
            return None, {}, f"run {rid} has no {pc.SCOPE_ARTIFACT} artifact, which holds the selection record"
        why = record_attempt(artifact, jobs, rid)
        if why:
            return None, {}, why
        data = pc.read_artifact(api, artifact, pc.SCOPE_FILE, pc.MAX_REPORT_BYTES, Path(tmp))
        record = pc.read_record(data)
        bad = record_values(record) if record is not None else ""
        if record is None or bad:
            schema = as_dict(as_dict(data).get("selection")).get("schema")
            if data is None:
                why = (f"run {rid}'s {pc.SCOPE_ARTIFACT} artifact cannot be read (expired, too large, or no "
                       f"{pc.SCOPE_FILE} in it)")
            elif schema is not None and schema != RECORD_SCHEMA:
                why = (f"run {rid}'s selection record is of schema {schema}, not {RECORD_SCHEMA}: another copy of "
                       "the NPU scope wrote it (schema 1 records no opt-in)")
            else:
                why = (f"run {rid}'s {pc.SCOPE_ARTIFACT} artifact holds no selection record that reads"
                       + (f" ({bad})" if bad else ""))
            return None, {}, why
        if record.get("event") != "pull_request":
            return None, {}, f"run {rid}'s selection record is of a {record.get('event') or 'no'} run"
        staged: dict = {}
        if record["outputs"].get("devkit-stage") == "true":
            anchor = pc.Anchor(run, str(run.get("head_sha") or ""), "", None, jobs)
            entries, staged, why = pc.staged_plan(api, anchor, Path(tmp))
            if entries is None:
                return None, {}, f"what run {rid} staged is not known: {why}"
            if entries and staged.get("staged") != "true":
                return None, {}, (f"run {rid} staged dev-kit files and its staging manifests record no selection "
                                  "(an older devkit_stage.py), so what its test jobs tested is not known")
    return record, staged, ""


def record_problem(mine: dict, theirs: dict, rid) -> str:
    """"" when a pull request's run's selection record (theirs) was made as
    a merge queue entry's (mine: the entry's own, before the merge queue's
    scope cuts) is: the same switches, as the merge queue carry has them
    (the case tiers, the api cap, the selector, the HIPEP machines, the
    gates' and the scope's own: they change what the same outputs run), and
    the same Test models line, in its order with its (full api) marks
    (test-models-list): the line picks the models of every NPU test job,
    and an edit of the description starts no run, so an entry whose line
    was deleted, added or changed since that run does not hold (one deleted
    even skips the merge queue's check of the line, which needs one, and
    makes the whole selection of a change with no line, where that run
    tested the listed models). Else why not."""
    pc = carry()
    now, then = pc.switch_values(mine), pc.switch_values(theirs)
    moved = sorted(k for k in now.keys() | then.keys() if now.get(k) != then.get(k))
    if moved:
        return f"switches changed since run {rid} ({', '.join(moved)}): it ran with other settings"
    line, tested = (str(r["outputs"].get("test-models-list") or "").strip() for r in (mine, theirs))
    if line != tested:
        def shown(value: str) -> str:
            return changes.shown_tokens(items(value)) or "no line"
        return (f"the Test models line is not the one run {rid} tested (that run: {shown(tested)}; this entry: "
                f"{shown(line)}): it picks the models every NPU test job tests")
    return ""


def opt_in_problem(mine: dict, theirs: dict, rid) -> str:
    """"" when a merge queue entry (mine) opts in as its pull request's run
    (theirs) did, as both records hold it (opt_in_state: the label
    run-windows, a description that closes an open ci-failure issue of a
    Test Windows job, an unread pull request); else why not. A cut that
    leaves a part of a Windows job to that run needs it: an opt-in added
    since that run asks for this entry's Windows jobs (and keeps more of
    their suites, which the parts compare too), and one removed since
    leaves a run that chose by other rules."""
    now, then = mine.get("opt-in"), theirs.get("opt-in")
    if not isinstance(now, str):
        return "whether the pull request opts in cannot be told"
    if not isinstance(then, str):
        return f"run {rid}'s selection record does not tell whether the pull request opted in then"
    if bool(now) != bool(then):
        if now:
            return f"the pull request opts in ({now}), which it did not when run {rid} started"
        return f"the pull request opted in when run {rid} started ({then}), which it does not now"
    return ""


def part_held(mine: dict, theirs: dict, staged: dict, key: str, rid) -> str:
    """"" when a pull request's run's selection record (theirs, with the
    selection its staging manifests record, staged) held a merge queue
    entry's (mine) in one part (key: push_carry's QUEUE_PARTS,
    QUEUE_SINGLES), as the merge queue carry compares a part: push_carry's
    part_view of each (what the part tests, as build-and-test.yml gives it
    the outputs), the entry's held by the run's (view_held: suites,
    families, kernel models, required models, api modules and the api
    stand-ins a subset, the rest equal). A part the entry tests nothing in
    is held; one the run skipped (its Windows job gated off, its
    models-from-source tests cut) holds nothing. Else why not: that, or the
    first value of the part that does not hold, the run's and the
    entry's."""
    pc = carry()
    view = pc.part_view(mine["outputs"], {}, key)
    if view is None:
        return ""
    o = theirs["outputs"]
    skipped = ((key.startswith("win-xrt") and o.get("win-xrt-runs") == "false")
               or (key.startswith("win-hrx") and o.get("win-hrx-runs") == "false")
               or (key in ("lin-source", "win-source") and o.get("source-tests") == "false"
                   and pc.switch_values(theirs).get("CI_SOURCE_TESTS") != "always"))
    held = None if skipped else pc.part_view(o, staged, key)
    if held is None:
        return f"run {rid} selected nothing in {part_name(key)}"
    if not pc.view_held(view, held):
        return ""
    # The first value that does not hold, as view_held judges each.
    name = next(k for k in view if pc.view_held({k: view[k]}, held))

    def shown(value) -> str:
        return ", ".join(sorted(pc.listed(value))) or "none"
    return f"run {rid}'s {name} ({shown(held.get(name, ''))}) does not hold this entry's ({shown(view[name])})"


def queue_scope(args, change: Change, why_not: str, outputs: dict) -> Optional[Verdict]:
    """On a merge queue entry (None on any other event), what of the gates'
    outputs (outputs, changed in place) the entry leaves to its pull
    request's own run, which tested it on its own base, unless CI_MQ_SCOPE
    is "pr", the common rule or the decider rule keeps every job (why_not),
    or main's copy judged the entry to need no NPU test (--npu-judge
    "false": none runs). That run is the one tested_run names: the pull
    request's newest completed run on its head, which passed and ran an NPU
    test job, or, on a verified swap commit's head, the run whose staged
    files it holds. None named (a draft's run whose NPU jobs npu-gate held,
    the run that marking it ready starts still running; one with nothing
    to test; one that did not pass; a read that failed) cuts nothing. Each
    cut then needs the parts it leaves to that run passed there, each with
    its Test step (a part that had nothing to run, or that run did not
    run, keeps its suites here), and that run's selection record holding
    this entry's selection of those parts (holds, CUT_PARTS: an XRT job's
    suites cut compares its chat part too, whose panel extras it takes):
    a passed part does not say which models it ran. The record must read
    (run_record: its newest npu-scope artifact, as the merge queue carry
    reads it: of RECORD_SCHEMA, every value it compares a string,
    record_values, and made by the changes job of that run's latest
    attempt, whose outputs the jobs tested_run judged ran, record_attempt;
    a staged run's staging manifests' selection), and have this entry's
    switches and Test models line, in its order with its marks
    (record_problem: an entry whose line was deleted, added or changed
    since that run does not hold); a part of a Windows job needs the same
    opt-in (opt_in_problem: one added since that run keeps every Windows
    part here); and each part the same models or fewer in the same suites
    or fewer (part_held). No record that holds it (none, an unreadable,
    older or earlier attempt's one, any difference), an entry that stages
    dev-kit files (its staging picks its selection later in the run) and a
    change to the code that writes or reads the records (RECORD_READERS,
    push_carry's RECORD_WRITERS) keep the cut's parts here, and a notice
    names the reason. Each cut narrows a selection that holds chat to chat,
    and never replaces one without chat:
      - Test Linux XRT portable runs chat alone (lin-xrt-suites "chat";
        its chat part then runs no panel extra) when that run passed its
        rest part;
      - the HRX jobs, Linux and Windows, run chat alone (hrx-suites "chat")
        when it passed the rest part of each that runs here (Linux HRX
        alone while Test Windows HRX does not, win-hrx-runs "false");
      - Test Windows XRT runs chat alone (win-xrt-suites "chat", as Linux
        XRT's) when it passed both its parts: not a run whose Windows XRT
        the Windows XRT gate left out (CI_WIN_XRT_GATE), which leaves that
        test to this entry, nor one from before the part split (one job, no
        "(chat)");
      - the models-from-source test jobs are not run (source-tests
        "false") when it passed both, but while CI_SOURCE_TESTS is
        "always", which their if: reads whatever this says;
      - the chat part of Test Linux XRT and HRX portable hammers no chat
        model (lin-xrt-hammer, lin-hrx-hammer "off"; the models the change
        adds or republishes keep it) when that run passed it in its first
        attempt: one that needed a re-run may have passed a leak on its
        second draw (#1686's 51855112099 failed Linux XRT chat on the qwen4
        MoE memory growth, #1721, and passed when re-run), and then the
        queue's draw stays; and Linux HRX keeps its hammer while Test
        Windows HRX does not run here (win-hrx-runs "false"), as the
        entry's one HRX hammer.
    What the entry then no longer tests is that code with main's newer
    commits (90 of the 132 entries of 12-15..12-25 had main code newer than
    their pull request's last run), which the nightly tests, and a second
    draw of the Linux hammer. Why: in 12-15..12-25 the queue's 132 runs
    found no bug of their own; its one real failure (#1500,
    chat/vision-photo) was in chat, which every entry keeps, and the HRX
    rest parts found none in 599 runs. CI_HRX_REST "always" does not undo
    this on an entry; CI_MQ_SCOPE "pr" does."""
    if args.event != "merge_group":
        return None

    def verdict(why: str, cuts: list, kept: list = ()) -> Verdict:
        """The scope's verdict: cut when it cut anything; its notices, one
        per cut and one per reason the record kept a cut's parts here."""
        return Verdict({k: outputs.get(k, "") for k in QUEUE_OUTPUTS}, bool(cuts), why, notices=cuts + list(kept))

    if why_not:
        return verdict(why_not, [])
    if (args.mq_scope or "").strip().lower() == QUEUE_SCOPE_OFF:
        return verdict(f"CI_MQ_SCOPE is {QUEUE_SCOPE_OFF}, so the entry runs its pull request's selection", [])
    if (args.npu_judge or "").strip() == "false":
        return verdict("main's copy judged the entry to need no NPU test (npu false), so it runs none", [])
    m = changes.QUEUE_REF.match(args.queue_ref or "")
    pr = f"pull request #{m.group(1)}" if m else "the pull request"
    restore = "CI_MQ_SCOPE \"pr\" (a repository variable) runs it here again."

    def read() -> tuple:
        try:
            api = change.api or changes.GitHub(args.repository, os.environ.get("GH_TOKEN", ""))
            return tested_run(api, change.git, args.queue_ref)
        except Exception as exc:  # noqa: BLE001 - a failed read cuts nothing
            return None, [], "", f"the read failed ({exc!r})"

    run, jobs, which, unread = change.once("pr run", read)
    if run is None:
        return verdict(f"it cuts nothing: no run of {pr} is known to have tested it on the NPU ({unread})", [])
    by_name = {j.get("name"): j for j in jobs if isinstance(j, dict)}

    def untested(names) -> str:
        """"" when that run passed each of names with its Test step; else
        the first it did not, and how it ended there."""
        for n in names:
            if not passed_test(by_name.get(n)):
                return f"{n} {by_name[n].get('conclusion')}" if n in by_name else f"no {n} job"
        return ""

    rid = run.get("id")
    # What the gates wrote, before any cut of the scope's: the entry's
    # selection, which that run's record must hold.
    gated = dict(outputs)
    # why -> what of the entry runs for it, each a cut the record kept.
    record_kept: dict = {}

    def compare() -> tuple:
        """(the entry's selection record, that run's, the selection its
        staging recorded, "") or (..., why no cut leans on that run's
        record), read once."""
        try:
            pc = carry()
            code = [f for f in change.files or [] if pc.RECORD_WRITERS.match(f) or RECORD_READERS.match(f)]
            if code:
                return None, None, {}, (f"the pull request changes the code that records or reads what a run "
                                        f"selects ({', '.join(code[:3])}{', ...' if len(code) > 3 else ''}), so "
                                        f"run {rid}'s record is its own copy's")
            if (args.devkit_stage or "").strip() == "true":
                return None, None, {}, ("this entry stages dev-kit files (devkit-stage), whose selection its "
                                        "staging picks later in this run")
            api = change.api or pc.Api(args.repository, os.environ.get("GH_TOKEN", ""),
                                       deadline=time.monotonic() + RECORD_SECONDS)
            theirs, staged, why = run_record(api, run, jobs)
            if theirs is None:
                return None, None, {}, why
            mine = selection_record(args, gated, change)
            return mine, theirs, staged, record_problem(mine, theirs, rid)
        except Exception as exc:  # noqa: BLE001 - a record not read cuts nothing
            return None, None, {}, f"run {rid}'s selection record cannot be read ({exc!r})"

    def holds(keys: tuple, what: str) -> bool:
        """Whether that run's record holds the entry's selection of each
        part of keys (above); when not, record_kept says why, for what."""
        mine, theirs, staged, why = change.once("queue record", compare)
        try:
            if not why and any(k.startswith("win-") for k in keys):
                why = opt_in_problem(mine, theirs, rid)
            for key in () if why else keys:
                why = part_held(mine, theirs, staged, key, rid)
                if why:
                    break
        except Exception as exc:  # noqa: BLE001 - a record not compared cuts nothing
            why = f"run {rid}'s selection record cannot be compared ({exc!r})"
        if why:
            record_kept.setdefault(why, []).append(what)
        return not why

    run_of = f"{pr}'s {which}"
    notices, kept = [], []
    suites = (args.suites or "").strip()
    if has_chat(suites) and suites != CHAT_SUITE:
        how = untested(LIN_XRT_PARTS[:1])
        if how:
            kept.append(f"Test Linux XRT portable keeps its suites: {which} did not pass its rest part with its "
                        f"Test step ({how})")
        elif holds(CUT_PARTS["lin-xrt-suites"], "Test Linux XRT portable's suites but chat"):
            outputs["lin-xrt-suites"] = CHAT_SUITE
            notices.append(f"Test Linux XRT portable runs the chat suite alone in this merge queue entry: {run_of} "
                           f"passed its other suites on its own base, and the nightly runs every suite. {restore}")
    hrx = (outputs.get("hrx-suites") or args.hrx_suites or "").strip()
    if has_chat(hrx) and hrx != CHAT_SUITE:
        both = outputs.get("win-hrx-runs") != "false"
        how = untested((LIN_HRX_PARTS[0], WIN_HRX_PARTS[0]) if both else LIN_HRX_PARTS[:1])
        if how:
            kept.append(f"the HRX jobs keep their suites: {which} did not pass the rest part of each that runs here "
                        f"with its Test step ({how})")
        elif holds(CUT_PARTS["hrx-suites"] + ((WIN_HRX_REST,) if both else ()),
                   "the HRX jobs' suites but chat" if both else "Test Linux HRX portable's suites but chat"):
            outputs["hrx-suites"] = CHAT_SUITE
            notices.append(f"{'The HRX jobs run' if both else 'Test Linux HRX portable runs'} the chat suite alone in "
                           f"this merge queue entry: {run_of} passed the rest part ({hrx}) on its own base, and the "
                           f"nightly runs it. CI_HRX_REST \"always\" does not undo this here; {restore}")
    win = (outputs.get("win-xrt-suites") or suites).strip()
    if has_chat(win) and win != CHAT_SUITE:
        how = untested(WIN_XRT_PARTS)
        if how:
            kept.append(f"Test Windows XRT keeps its suites: {which} did not pass both its parts with their Test step "
                        f"({how}), so this entry is its Windows XRT test")
        elif holds(CUT_PARTS["win-xrt-suites"], "Test Windows XRT's suites but chat"):
            outputs["win-xrt-suites"] = CHAT_SUITE
            notices.append(f"Test Windows XRT runs the chat suite alone in this merge queue entry: {run_of} passed "
                           f"both its parts on its own base, and the nightly runs every suite. CI_HRX_REST "
                           f"\"always\" does not undo this here; {restore}")
    # The models-from-source jobs run here (their if:) for a change that
    # builds them, but with a Test models line only for its source models.
    source = (args.source or "").strip() == "true" and (
        not (args.test_models_list or "").strip() or bool((args.test_models_source or "").strip()))
    if source and outputs.get("source-tests") != "false":
        how = untested(SOURCE_JOBS)
        if (args.source_tests or "").strip().lower() == "always":
            kept.append("the models-from-source tests run: CI_SOURCE_TESTS is always, which their if: reads")
        elif how:
            kept.append(f"the models-from-source tests run: {which} did not pass both with their Test step ({how})")
        elif holds(CUT_PARTS["source-tests"], "the models-from-source tests"):
            outputs["source-tests"] = "false"
            notices.append(f"Models-from-source tests not run in this merge queue entry: {run_of} passed them on its "
                           f"own base, their builds still run here, and the nightly runs both. {restore}")
    hammered = [(key, name) for key, name, selected in (
        ("lin-xrt-hammer", LIN_XRT_PARTS[1], outputs.get("lin-xrt-suites") or suites),
        ("lin-hrx-hammer", LIN_HRX_PARTS[1], outputs.get("hrx-suites") or args.hrx_suites))
        if has_chat(selected)]
    attempt = str(run.get("run_attempt") or 1)
    if hammered and attempt != "1":
        kept.append(f"the Linux pressure hammers stay: {which} passed in attempt {attempt}, so this entry's draw "
                    "stays (#1721)")
    elif hammered:
        cut = []
        for key, name in hammered:
            how = untested((name,))
            if key == "lin-hrx-hammer" and outputs.get("win-hrx-runs") == "false":
                kept.append("Test Linux HRX portable keeps its pressure hammer: Test Windows HRX does not run here "
                            "(win-hrx-runs false), so it is the entry's one HRX hammer")
            elif how:
                kept.append(f"{name} keeps its pressure hammer: {which} did not pass it with its Test step ({how})")
            elif holds(CUT_PARTS[key], f"the pressure hammer of {name}"):
                outputs[key] = "off"
                cut.append(name)
        if cut:
            notices.append(f"No Linux pressure hammer in this merge queue entry ({' and '.join(cut)}): {run_of} "
                           "hammered their chat models on its own base in its first attempt; Test Windows XRT (chat) "
                           f"still hammers here, and so do the models the change adds or republishes. {restore}")
    # Each reason the record kept a cut's parts here: in the report, and a
    # notice, as a cut has one.
    kept += [f"{and_join(whats)} run here: {why}" for why, whats in record_kept.items()]
    held = [f"This merge queue entry runs {and_join(whats)}: the merge queue's scope leaves them to {run_of} only "
            f"where that run's selection record holds this entry's selection, and here {why}."
            for why, whats in record_kept.items()]
    if not notices:
        return verdict(f"it leaves nothing to {run_of}" + (f" ({'; '.join(kept)})" if kept else ""), [], held)
    return verdict(f"{len(notices)} cut(s) left to {run_of}" + (f"; {'; '.join(kept)}" if kept else ""), notices,
                   held)


# ---------------------------------------------------------------------------
# The selection record (the report's "selection"): what each NPU test job's
# selection is made of on this run, after the gates and the merge queue's
# scope, as the changes job's outputs give it to the jobs, the switches
# that change what those jobs run with the same outputs, and the opt-in
# (opt_in_state), which decides what of the Windows jobs a pull request's
# run kept. Three readers: the merge queue carry (the changes step "Queue
# carry") reads a pull request's run's (its npu-scope artifact) and its
# entry's, and carries a part only when the entry's selection of it is one
# the run's held; the merge queue's scope (queue_scope) reads the pull
# request's run's before it leaves a part to that run, and compares it
# with the entry's own (this function's, on the gates' outputs) the same
# way; and a push the merge queue tested reads its merge_group run's
# (push_carry's pinned: test-models-list, the Test models line the entry
# tested). A run that staged dev-kit files (devkit-stage "true") tested
# devkit-stage's selection, which its staging manifests record.
# RECORD_SCHEMA changes with what a reader must know: 2 added the opt-in
# (push_carry reads the same schema; test_push_carry.py keeps the two
# equal).

RECORD_SCHEMA = 2
# The changes job's outputs (detect-changes' and the HIPEP inputs) the test
# jobs read, besides this step's own OUTPUTS: each from its argument.
RECORD_INPUTS = ("suites", "source", "new-models", "families", "one-model-families", "kernel-models",
                 "families-only", "test-models-list", "test-models", "test-models-source", "asr-full",
                 "devkit-stage", "panel", "api-modules", "test-models-api", "test-models-hipep", "hipep",
                 "hipep-smoke", "hipep-core-only", "hipep-families", "hipep-models", "tier")
# The switches (repository variable -> argument): the case tiers, the merge
# queue's cases, the api cap, the selector, the HIPEP kinds, and the NPU
# scope's own (the gates' and the merge queue's).
RECORD_SWITCHES = (("FLM_CASE_TIERS", "case_tiers"), ("CI_MQ_LIVE", "mq_live"), ("CI_API_LINE_CAP", "api_line_cap"),
                   ("CI_SELECTOR", "selector"), ("FLM_HIPEP_MACHINES", "hipep_only"),
                   ("CI_WIN_HRX_GATE", "win_hrx_gate"), ("CI_WIN_XRT_GATE", "win_xrt_gate"),
                   ("CI_HRX_REST", "hrx_rest"), ("CI_SOURCE_TESTS", "source_tests"), ("CI_MQ_SCOPE", "mq_scope"))


def opt_in_state(change: Optional[Change]) -> Optional[str]:
    """The opt-in as the selection record holds it: why the pull request
    opts in its Windows jobs (Change.opt_in, the Windows gates' own: the
    label run-windows, a description that closes an open ci-failure issue
    of a Test Windows job, a pull request whose labels and description the
    changes job could not read), "" when it does not (a push, which reads
    no pull request, included), None when that cannot be told (no change
    given; the read raised): no record holds an opt-in of None."""
    if change is None:
        return None
    try:
        return change.opt_in() or ""
    except Exception:  # noqa: BLE001 - not known, so it matches nothing
        return None


def selection_record(args, outputs: dict, change: Optional[Change] = None) -> dict:
    """The run's selection record (above): its event, the switches as set
    (stripped; unset is ""), the outputs the NPU test jobs read (the
    arguments of RECORD_INPUTS, hrx-suites as the changes job gives it: the
    scope's, else detect-changes'; and this step's OUTPUTS), and the opt-in
    (opt_in_state of change)."""
    values = {name: (getattr(args, name.replace("-", "_"), "") or "").strip() for name in RECORD_INPUTS}
    values["hrx-suites"] = (outputs.get("hrx-suites") or args.hrx_suites or "").strip()
    values.update({k: v for k, v in outputs.items() if k != "hrx-suites"})
    return {"schema": RECORD_SCHEMA, "event": args.event,
            "switches": {var: (getattr(args, dest, "") or "").strip() for var, dest in RECORD_SWITCHES},
            "outputs": values, "opt-in": opt_in_state(change)}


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
                      for g, v in results],
            "selection": selection_record(args, outputs, change)}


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
                           ("hrx-rest", "CI_HRX_REST"), ("source-tests", "CI_SOURCE_TESTS"),
                           ("mq-scope", "CI_MQ_SCOPE")):
        p.add_argument(f"--{name}", default="", help=f"the repository variable {variable}")
    p.add_argument("--queue-ref", default="", help="a merge queue entry's ref (merge_group.head_ref), which names "
                                                  "its pull request")
    p.add_argument("--npu-judge", default="", help="main's copy's NPU judge (its npu output): \"false\" runs no NPU "
                                                  "test, so the merge queue's scope cuts nothing")
    # The selection record's alone (selection_record): they decide nothing here.
    for name in ("panel", "api-modules", "test-models-api", "test-models-hipep", "hipep", "hipep-smoke",
                 "hipep-core-only", "hipep-families", "hipep-models", "tier"):
        p.add_argument(f"--{name}", default="", help=f"the changes job's {name}, for the selection record")
    for name, variable in (("case-tiers", "FLM_CASE_TIERS"), ("mq-live", "CI_MQ_LIVE"),
                           ("api-line-cap", "CI_API_LINE_CAP"), ("selector", "CI_SELECTOR"),
                           ("hipep-only", "FLM_HIPEP_MACHINES")):
        p.add_argument(f"--{name}", default="", help=f"the repository variable {variable}, for the selection record")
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
    # The merge queue's scope, on the gates' outputs: its failure leaves
    # them as the gates wrote them, and its own outputs empty.
    before = dict(outputs)
    try:
        queue = queue_scope(args, change, why_not, outputs)
    except Exception as exc:  # noqa: BLE001 - the step never fails the job
        outputs.clear()
        outputs.update(before)
        queue = Verdict({k: before.get(k, "") for k in QUEUE_OUTPUTS}, False,
                        f"it failed ({exc!r}), so it leaves nothing out", error=repr(exc))
    if queue is not None:
        results.append((QUEUE_SCOPE, queue))
    print(f"npu-scope: {why_not or 'each gate cuts what the change cannot reach'}")
    for g, v in results:
        print(f"npu-scope: {g.title}: {', '.join(f'{k}={val}' for k, val in v.outputs.items())}: {v.why}")
        if v.cut and v.notice:
            print(f"::notice title=NPU scope::{one_line(v.notice)}")
        # The merge queue's scope's: one per cut, and one per reason it kept
        # a cut's parts in the entry, which it says whether or not it cut.
        for notice in v.notices:
            print(f"::notice title=NPU scope::{one_line(notice)}")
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
