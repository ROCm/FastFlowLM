#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Decides which of the CI unit tests Build and Test's ci-checks job runs.

    ci_checks_scope.py scope --base <sha> --head <sha> [--switch on|off]
                             [--swap-verified true|false] [--swap-carried <sha>] [--repo <dir>]

Prints scope=docs|swap|full and the reason, and appends scope=, reason= and
tests= (swap's SWAP_TESTS, space-separated; empty otherwise) to
$GITHUB_OUTPUT when that is set. ci-checks runs it first ("Decide the CI
unit-test scope") and runs the CI unit tests (run_unit_tests.py) for full,
those of tests= for swap and none for docs, and the manifest selector drift
check for full alone. Its scans (the npu_test imports,
check_internal_refs.py, check_sampler_defaults.py) run whatever the scope.
In one process the unit tests took most of a documentation pull request's
or a swap commit's run (7-10 minutes, while every other job ended within
about two).

Main's copy decides, never the change's own, as main's copy of changes.py
judges a pull request's build and NPU tests: ci-checks runs this file as
origin/main has it (on a push, main is the push itself: as the push's base,
main before it), copied to RUNNER_TEMP and run with python3 -I on the
checkout (--repo). So a change to these rules cannot skip its own tests: it
changes .github/, which is no documentation, and a swap commit's pull
request that changes this file runs everything (its SWAP_TESTS may name
more than main's). While main has no copy (the pull request that brings
it), or git cannot read it, every unit test runs.

docs: every path the change touches (git diff --raw --no-renames
BASE...HEAD: a rename is its delete and its add, so a file moved out of
.github/ into docs/ is a change under .github/) is one no CI unit test
reads (is_doc):
  - under docs/, assets/ or skills/ (DOC_ROOTS: no unit test opens, lists
    or greps a file there; the two that check every tracked path's name
    take any of them), added, edited or deleted, but as no submodule;
  - else a .md file the change adds or edits as a plain file (FILE_MODES),
    so neither a deletion (test_merge_queue.py's
    test_collecting_the_real_list needs README.md, which it reads through
    git ls-files and checkout-index, where no audit of the tests' own file
    access sees it) nor a link or a submodule; not under .github/, src/,
    flm-dev-kit/, debian/ or docker/ (NOT_DOCS: unit tests read or grep
    files there, see below), not one of the .md files a unit test opens
    (TEST_READ_MD), and in a directory the base has (a test that lists a
    directory can take a new subdirectory for something it must know:
    test_devkit_bench.py's
    test_the_repositorys_headers_and_family_files_have_owners fails on a
    .md file in a new directory under flm-dev-kit/FLM_DLL/include/models/,
    where every directory is an engine's headers);
  and never a name a scan of build files picks up (BUILD_FILE) or one with
  a character other than PLAIN's (test_changes.py splits git ls-files on
  white space).
swap: the head is a dev-kit swap commit the changes job verified
(--swap-verified true; devkit_swap.py verify: the tested commit, its only
parent, plus exactly the binaries that commit's Build and Test run built,
staged and NPU-tested; that run passed every job, ci-checks' whole
unit-test suite included; main gained no dev-kit source or binary since;
the pull request changes none of SWAP_CI_PATHS), not a later head that
carries its verdict (--swap-carried empty: such a head may change more),
and main changed nothing a unit test reads since the tested commit: the
base is an ancestor of it (it holds main up to the base, so both runs test
their commit's own tree), or every path main changed between their merge
base and the base is documentation by the rules above (judged against that
merge base; each commit's paths and the net diff, so a change and its
revert count). Then the tree differs from the one that run tested only in
files under src/lib/ and src/xclbins/, and only SWAP_TESTS, the tests that
read them, run. What it relies on, this checks again from git alone: the
head's trailers name the tested commit, which is its only parent, and the
head changes nothing but files under them. And SWAP_TESTS must hold for the
pull request's tree: it changes no ci_checks_scope.py (above), and its tree
has every test SWAP_TESTS names (run_unit_tests.py fails on a name no test
has, as it would on a class renamed away).
full: anything else, and whenever this cannot tell: no base or an all-zero
one (the nightly, a dispatch, a release or tag, a new branch), an empty
diff, a git error, or the repository variable CI_CHECKS_SCOPE "off"
(--switch; empty is "on", any other value runs everything too).

How the rules were found (2026-12-28, Python 3.12, git 2.43): the whole
suite ran once with sys.addaudithook logging every file opened, stat'ed or
listed under the checkout, and the subprocesses started, tagged with the
running test, and once under strace -f for the files its git and other
processes read; documentation (.md) files were then added to every existing
directory, and in a new directory under each, outside NOT_DOCS, and the
whole suite run on each. No unit test touched docs/, assets/ or skills/;
they opened three .md files (TEST_READ_MD, all under NOT_DOCS anyway);
test_changes.py DevKitNoStageGuards greps every file under flm-dev-kit/
and src/ (git grep, documentation included); and a .md file in a new
directory failed one test (above), in an existing one none. A review then
deleted the documentation outside NOT_DOCS, all of docs/, assets/ and
skills/, and README.md failed the one test above. A unit test that starts
reading documentation must take its files out of is_doc here
(test_ci_checks_scope.py has these rules).

The skipped tests are not lost: the next run of anything else, and the
nightly, run all of them, date-based ones included (test_switches.py fails
once a switch is past its delete_by: on such a run, not on a documentation
pull request's or a swap commit's). Two limits come with that. A push to
main of documentation alone passes without them, so its run can be green
while main's unit tests are red: ci_alert.py's "last green run of main"
(where to bisect from) can then be one after the break (the issue the
first red run opened names the right one), and the nightly, which has no
base, runs them all. And SWAP_TESTS is kept by hand: a test that starts
reading src/lib or src/xclbins, on main or in a dev-kit pull request, must
join it, or a swap commit's run passes it by; the swap's merge queue entry
(which has no swap scope), its push to main and the nightly still run it.

Standard library and git only.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, NamedTuple, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
SWITCH = "CI_CHECKS_SCOPE"
# The CI unit tests' directory, and this file in it.
CI_DIR = ".github/script/ci"
SELF = f"{CI_DIR}/ci_checks_scope.py"
# A swap commit's trailers (devkit_swap.py TRAILER_RUN, TRAILER_TESTED) and
# the only paths it may change.
TRAILER_RUN = "Devkit-Swap-Run"
TRAILER_TESTED = "Devkit-Swap-Tested"
BINARIES = ("src/lib/", "src/xclbins/")
SHA1 = re.compile(r"[0-9a-f]{40}")

# The CI unit tests that read files under src/lib/ or src/xclbins/, which a
# swap commit changes (classes, or a whole module): all a verified swap
# commit runs. Found as the documentation rules were (above): every test
# that opened, stat'ed or listed a path under them in the checkout, itself
# or through git or another process, or listed the tracked paths there. The
# audit ran with FLM_CI_SELECTOR_TESTS=quick, so test_select's tests that
# list the tracked paths only in full mode (its @slow ones: a swap commit's
# pull request that changes the selector side runs them) were added by
# reading test_select.py: Coverage, Facets and ManifestData (HunkGolden
# reads the fixture's commits, not the tree).
SWAP_TESTS = (
    "test_changes.Prebuilts",            # each shipped library and kernel folder, by name and on disk
    "test_changes.DerivedTables",        # git ls-files src: each tracked file's families
    "test_changes.DevKitNoStageGuards",  # git grep over src/, the binaries' bytes included
    "test_changes.KernelModels",         # Qwen3.5-9B-NPU2/no-such.xclbin must not exist
    "test_devkit_check.RealTree",        # every assigned slot and shipped library is there
    "test_devkit_overlay",               # the shipped libraries' exports and imports
    "test_devkit_stage",                 # stages the shipped libraries (its prebuilt())
    "test_devkit_xclbin_compare.RealFiles",  # parses every shipped kernel
    "test_models_line.Staging",          # stages the shipped libraries
    "test_select.Coverage",              # each tracked path's rule (the paths' own tests in full mode)
    "test_select.Facets",                # each tracked path's facets (full mode)
    "test_select.ManifestData",          # each tracked path against the Windows rules (full mode)
)
# Left out on a closer look: test_changes Build (git ls-files and a walk of
# src/ for CMake files: a swapped library or kernel builds by any name and
# is none) and test_model_info (a walk of src/ for *.json catalogs), and the
# other tests that hand changes.py a kernel path that does not exist
# (test_changes Cli, Decide, DevKit, FamiliesOnly and ModelPanel,
# test_select Rules: a.xclbin, x, rtp.txt). A swap writes only an assigned
# slot's kernel, which changes.py maps by kernel_assignment.json without
# reading it; and a run of the whole suite on a commit that appended bytes
# to every library and kernel, added a new model's, and made every one of
# those paths real changed no result outside SWAP_TESTS but KernelModels'
# (no swap could write no-such.xclbin either; it is cheap to keep).

# Documentation and files nothing in the CI unit tests reads, whatever they
# are: the site (docs/), the images, and the agent skills, which their own
# workflows test (package-skills.yml, amd-skills-evals.yml).
DOC_ROOTS = ("docs/", "assets/", "skills/")
# Where a .md file is no documentation to the unit tests: the CI and the
# NPU test harness (.github/: CI files, the harness's READMEs it reads, see
# TEST_READ_MD), the product and dev-kit trees (src/, flm-dev-kit/:
# test_changes.py DevKitNoStageGuards greps every file under both, and the
# prebuilt binaries and FLM_Xclbin's kernel_assignment.md are read), and the
# packaging (debian/, docker/: test_changes.py Build scans every file there
# for a documentation path it names).
NOT_DOCS = (".github/", "src/", "flm-dev-kit/", "debian/", "docker/")
# The .md files a unit test opens (the audit's: all under NOT_DOCS, named
# so that they stay out if that list shrinks).
TEST_READ_MD = frozenset({
    ".github/script/npu_test/README.md",
    ".github/script/npu_test/assets/asr_eval/README.md",
    "flm-dev-kit/FLM_Xclbin/kernel_assignment.md",
})
# What test_changes.py Build scans as a build file wherever it is.
BUILD_FILE = re.compile(r"(?:^|/)CMakeLists\.txt$|\.cmake$")
# git diff --raw's ":<old mode> <new mode> <old blob> <new blob> <status>"
# before each path: a plain file's mode is 100644 or 100755 (FILE_MODES), a
# link's 120000, a submodule's 160000 (GITLINK), a deleted path's 000000.
RAW = re.compile(r":\d{6} (?P<mode>\d{6}) \S+ \S+ (?P<status>[A-Z])\d*")
FILE_MODES = ("100644", "100755")
GITLINK = "160000"
# Plain path names: no white space (split by the tests that list tracked
# files) and nothing git quotes.
PLAIN = re.compile(r"[A-Za-z0-9._@+-]+(?:/[A-Za-z0-9._@+-]+)*")
NO_BASE = re.compile(r"0*")


class GitError(Exception):
    pass


class Change(NamedTuple):
    """A path git diff --raw lists: its status (A, M, D, T) and its new
    mode (000000 when deleted)."""
    path: str
    status: str
    mode: str


def raw_changes(out: str) -> set:
    """The changes of git's --raw -z output: a ":<modes> <blobs> <status>"
    field, then the path (a log's commits only add more of them)."""
    fields = iter(out.split("\0"))
    found = set()
    for field in fields:
        m = RAW.fullmatch(field.strip("\n"))
        if m:
            path = next(fields, "")
            if path:
                found.add(Change(path, m["status"], m["mode"]))
    return found


def git(repo: Path, *args: str, stdin: Optional[str] = None, ok: tuple = ()):
    """git's output; with ok, its exit code when it is one of those."""
    try:
        res = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(repo), *args], input=stdin,
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
    except OSError as exc:
        raise GitError(f"git {args[0]}: {exc}") from None
    if ok and res.returncode in ok:
        return res.returncode
    if res.returncode != 0:
        raise GitError(f"git {' '.join(args[:2])}: {res.stderr.strip() or f'exit {res.returncode}'}")
    return res.stdout


def changed(repo: Path, base: str, head: str) -> list[Change]:
    """What head changes since its merge base with base, a rename as its
    delete and its add."""
    return sorted(raw_changes(git(repo, "diff", "--raw", "--no-renames", "-z", f"{base}...{head}")))


def trees_at(repo: Path, rev: str, dirs: Iterable[str]) -> set[str]:
    """Those of dirs (plain repository paths) that are directories at rev;
    the root always is."""
    dirs = sorted(set(dirs) - {""})
    found = {""}
    if dirs:
        out = git(repo, "cat-file", "--batch-check=%(objecttype)", stdin="".join(f"{rev}:{d}\n" for d in dirs))
        found |= {d for d, kind in zip(dirs, out.splitlines()) if kind.strip() == "tree"}
    return found


def is_doc(path: str, trees: set[str], status: str = "M", mode: str = FILE_MODES[0]) -> bool:
    """Whether a change to path (its status and new mode, as git diff --raw
    gives them) is one no CI unit test reads (the module's docstring);
    trees: the directories the base has, of those changed .md files sit
    in."""
    if not PLAIN.fullmatch(path) or BUILD_FILE.search(path):
        return False
    if path.startswith(DOC_ROOTS):
        return mode != GITLINK
    if status not in ("A", "M") or mode not in FILE_MODES:
        return False
    if not path.lower().endswith(".md") or path.startswith(NOT_DOCS) or path in TEST_READ_MD:
        return False
    return path.rpartition("/")[0] in trees


def not_docs(repo: Path, base: str, found: Iterable[Change]) -> list[Change]:
    """The changes that are not documentation (is_doc), judged against
    base, by path."""
    found = sorted(found)
    trees = trees_at(repo, base, {c.path.rpartition("/")[0] for c in found
                                  if PLAIN.fullmatch(c.path) and c.path.lower().endswith(".md")})
    return [c for c in found if not is_doc(c.path, trees, c.status, c.mode)]


def shown(path: str) -> str:
    """A path as a log line may hold it: anyone's file name, so one that is
    not plain is quoted (no new line, no workflow command)."""
    return path if PLAIN.fullmatch(path) else ascii(path)


def which(others: list[Change]) -> str:
    """The first change of others as a reason names it, and how many more
    paths there are."""
    first = others[0]
    how = ({"D": " (deleted)", "T": " (its type changed)"}.get(first.status)
           or (" (a submodule)" if first.mode == GITLINK else "")
           or (" (no plain file)" if first.mode not in FILE_MODES else ""))
    paths = len({c.path for c in others})
    return f"{shown(first.path)}{how}" + (f" (and {paths - 1} more)" if paths > 1 else "")


def tested_commit(repo: Path, head: str) -> str:
    """The commit head's swap trailers name as tested, after checking again
    that it is head's only parent and that head changes nothing but files
    under BINARIES; GitError when not."""
    trailers: dict = {}
    for line in git(repo, "show", "-s", "--format=%(trailers:only,unfold)", head).splitlines():
        key, sep, value = line.partition(":")
        if sep:
            trailers.setdefault(key.strip(), []).append(value.strip())
    run, tested = trailers.get(TRAILER_RUN, []), trailers.get(TRAILER_TESTED, [])
    if len(run) != 1 or len(tested) != 1 or not SHA1.fullmatch(tested[0]):
        raise GitError(f"the head has no single {TRAILER_RUN} and {TRAILER_TESTED}: <sha> trailer")
    tested = tested[0]
    if git(repo, "rev-list", "--parents", "-n", "1", head).split()[1:] != [tested]:
        raise GitError(f"the head's only parent is not the tested commit {tested[:10]}")
    paths = git(repo, "diff", "--name-only", "--no-renames", "-z", tested, head).split("\0")
    other = next((p for p in paths if p and not p.startswith(BINARIES)), None)
    if other is not None:
        raise GitError(f"the head changes {shown(other)}, not a prebuilt binary")
    return tested


def main_changes(repo: Path, since: str, until: str) -> list[Change]:
    """Every change a commit between since and until makes (a merge's
    against each parent), and their net diff, so a change and its revert
    count."""
    net = raw_changes(git(repo, "diff", "--raw", "--no-renames", "-z", since, until))
    log = raw_changes(git(repo, "log", "-m", "--raw", "--no-renames", "-z", "--format=", f"{since}..{until}"))
    return sorted(net | log)


def lacks(repo: Path, name: str) -> bool:
    """Whether the checkout has no test name (module, or module.Class) of
    SWAP_TESTS: no such module, or no such class at its top level. Read,
    never imported: the pull request's file."""
    module, _, cls = name.partition(".")
    try:
        tree = ast.parse((repo / CI_DIR / f"{module}.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return True
    return bool(cls) and cls not in {n.name for n in tree.body if isinstance(n, ast.ClassDef)}


def swap_scope(repo: Path, base: str, head: str) -> tuple[str, str]:
    """(scope, why) for a head the changes job verified as a swap commit."""
    tested = tested_commit(repo, head)
    if any(c.path == SELF for c in changed(repo, base, head)):
        return "full", (f"a verified swap commit, but its pull request changes {SELF}, whose SWAP_TESTS may "
                        "name more than main's: every CI unit test runs")
    gone = [name for name in SWAP_TESTS if lacks(repo, name)]
    if gone:
        return "full", (f"a verified swap commit, but the checkout has no {', '.join(gone)}, which SWAP_TESTS "
                        "names: every CI unit test runs")
    if git(repo, "merge-base", "--is-ancestor", base, tested, ok=(0, 1)) == 0:
        return "swap", (f"a verified swap commit of {tested[:10]}, which has the base: only the tests that read "
                        f"src/lib and src/xclbins run")
    since = git(repo, "merge-base", tested, base).strip()
    found = main_changes(repo, since, base)
    others = not_docs(repo, since, found)
    if others:
        return "full", (f"a verified swap commit, but main changed {which(others)} since its tested commit "
                        f"{tested[:10]} branched (not documentation): every CI unit test runs")
    return "swap", (f"a verified swap commit of {tested[:10]}; main changed documentation alone since "
                    f"({len({c.path for c in found})} file(s)): only the tests that read src/lib and src/xclbins "
                    "run")


def decide(repo: Path, base: str, head: str, switch: str = "", swap_verified: str = "",
           swap_carried: str = "") -> tuple[str, str, tuple]:
    """(scope, why, the tests swap runs): docs, swap or full, as the
    module's docstring says."""
    switch = switch.strip()
    if switch == "off":
        return "full", f"{SWITCH} is off: every CI unit test runs", ()
    if switch not in ("", "on"):
        return "full", f"{SWITCH} is {ascii(switch)}, neither on nor off: every CI unit test runs", ()
    if NO_BASE.fullmatch(base.strip()):
        return "full", "no base to diff against (the nightly, a dispatch, a release or tag, a new branch)", ()
    if swap_verified.strip() == "true":
        if swap_carried.strip():
            return "full", (f"the head carries the verdict of swap commit {shown(swap_carried.strip()[:10])}, "
                            "which it is not: every CI unit test runs"), ()
        try:
            scope, why = swap_scope(repo, base, head)
        except GitError as exc:
            return "full", f"a verified swap commit, but {exc}: every CI unit test runs", ()
        return scope, why, SWAP_TESTS if scope == "swap" else ()
    try:
        found = changed(repo, base, head)
        if not found:
            return "full", f"git finds no change between {base[:10]} and {head[:10]}", ()
        others = not_docs(repo, base, found)
    except GitError as exc:
        return "full", f"cannot tell what changed ({exc})", ()
    if others:
        return "full", f"{which(others)} is not documentation no CI unit test reads", ()
    return "docs", (f"every changed file ({len(found)}) is documentation no CI unit test reads: no unit test "
                    "or drift check runs"), ()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("scope", help="print (and write to $GITHUB_OUTPUT) scope=docs|swap|full")
    p.add_argument("--base", required=True, help="the base commit (empty or zeros: none)")
    p.add_argument("--head", required=True, help="the commit tested")
    p.add_argument("--switch", default="", help=f"the repository variable {SWITCH}: on (default) or off")
    p.add_argument("--swap-verified", default="", help="the changes job's swap-verified (true: a verified swap)")
    p.add_argument("--swap-carried", default="",
                   help="the changes job's swap-carried (the swap commit whose verdict the head carries)")
    p.add_argument("--repo", type=Path, default=REPO_ROOT, help="the checkout (default: this one)")
    args = parser.parse_args(argv)
    try:
        scope, why, tests = decide(args.repo, args.base, args.head, args.switch, args.swap_verified,
                                   args.swap_carried)
    except Exception as exc:  # noqa: BLE001 - never fails the job: when in doubt, run everything
        scope, why, tests = "full", f"the scope check failed ({type(exc).__name__}: {exc})", ()
    print(f"scope={scope}: {why}")
    if tests:
        print("tests: " + " ".join(tests))
    if scope != "full":
        print(f"::notice title=CI checks scope::{scope}: {why}; the repository variable {SWITCH}=off "
              "runs them all")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"scope={scope}\nreason={' '.join(why.split())}\ntests={' '.join(tests)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
