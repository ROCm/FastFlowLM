#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Runs the CI unit tests in parallel processes: exactly the tests
`python3 -m unittest discover -s ci -p 'test_*.py' -t ci` runs from
.github/script, each once, with the same results.

    run_unit_tests.py [--jobs N] [--timeout SECONDS] [--seconds FILE] [--write-seconds FILE] [NAME ...]

Build and Test's ci-checks job runs it from .github/script (the step "Test
change detection and the test plan"). In one process the 1733 tests took
344-442 s on the hosted runner, 65% of it test_changes.py, while on a
documentation or swap commit's run every other job had ended after 0.4-2.2
min.

How: it discovers the tests as that command does (ci, then .github/script,
first on sys.path), groups them by TestCase class, whose tests share its
setUpClass, and packs the classes into N buckets by LPT: the heaviest first,
each into the least loaded bucket (ties by class id, then the lowest
bucket), so the plan is the same every time. A class weighs its seconds in
unit_test_seconds.json (DEFAULT_SECONDS when it is not listed); the classes
of one of its "together" groups go into one bucket as one item (for classes
that cannot run beside each other in two processes; there are none today).
N is --jobs, else $FLM_CI_UT_JOBS, else the CPUs this process may run on,
at most MAX_JOBS and at most one per item; 1 runs every class in one
process. Each bucket is one process (this script with --child) in this
process's environment (FLM_CI_SELECTOR_TESTS passes through) and working
directory: it discovers the tests the same way, so it imports every test
module as one process would, and runs its own classes in the discovered
order with unittest's runner and output. But for GitHub's step files
(STEP_FILES: $GITHUB_STEP_SUMMARY, $GITHUB_OUTPUT and the like): each
bucket gets empty ones of its own in place of those set, so a test that
writes to one while it is set writes into none of the step's. In one
process, tests that delete GITHUB_STEP_SUMMARY or GITHUB_OUTPUT from the
environment when they are done kept the classes after them from writing
there; spread over processes, the swap and bench tests wrote their
fixtures' sections into ci-checks' job summary.

Output: each bucket's whole output once it ends, folded into a ::group::
when it passed and as it is when it failed, so its FAIL: and ERROR: lines
and tracebacks reach the log unprefixed (ci_alert.py UNITTEST_LINE reads
them); then each bucket's classes, tests, estimate and time, and the
slowest classes.

Exit 1 when a bucket fails (a test, or the process: it crashed or exited
before its run of the tests was done, or did not end within --timeout,
default TIMEOUT, when its output so far is printed), or when the tests the
buckets ran are not those discovered: each bucket appends the id of every
test it starts to a file this reads, so a class lost, run twice or loaded
otherwise fails the run, and so does finding no test. A test module that
fails to import is discover's unittest.loader._FailedTest, which its
bucket runs, and fails, as one process would; the tests of a class whose
setUpClass raises SkipTest (test_select.py's, without git) count as run,
as they do in one process. A process that stopped early gets an ::error::
line naming the test it was in, printed before every other: with no FAIL:
or ERROR: line in the log (a killed process prints none), ci_alert.py keys
its issue by the first ::error:: line, which would otherwise list the
tests after it that did not run.

NAME ...: only the tests of these modules or classes (test_select,
test_changes.Prebuilts), as ci-checks runs a verified dev-kit swap commit's
(ci_checks_scope.py SWAP_TESTS); the checks above hold for those tests, and
a name that matches none fails the run (a class renamed away).

In unit_test_seconds.json a class weighs its "seconds", measured with
FLM_CI_SELECTOR_TESTS=quick as most runs have it. In full mode
(FLM_CI_SELECTOR_TESTS unset or not "quick", as test_select.py reads it: a
change to the selector side), test_select.py's classes weigh their
"selector_full" seconds instead: its checks against every tracked path,
which quick mode skips, then run too (Coverage alone takes about 20 s, not
0.02).

--write-seconds FILE writes each class's measured seconds (from the end of
the test before its first, so its setUpClass counts, to the end of its
last) in unit_test_seconds.json's form, keeping FILE's other keys: in quick
mode as "seconds", in full mode test_select.py's classes as
"selector_full"; with NAME ... over the classes the run measured, else in
place of them all. Refresh the file with --jobs 1 when the times shift a
lot, then test_select's full-mode times (FLM_CI_SELECTOR_TESTS=full,
--jobs 1, NAME test_select). Only the proportions matter.

Standard library only (the hosted runner's python3, no packages).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
SECONDS = HERE / "unit_test_seconds.json"
PATTERN = "test_*.py"
MAX_JOBS = 8
DEFAULT_SECONDS = 1.0
# The test module FLM_CI_SELECTOR_TESTS changes, whose classes weigh their
# "selector_full" seconds in full mode.
SELECTOR_MODULE = "test_select"
# The whole run's bound: a bucket still running then is stopped and its
# output so far printed. ci-checks' own limit (30 min) would lose all of it.
TIMEOUT = 20 * 60
SLOWEST = 10
GROUPS = os.environ.get("GITHUB_ACTIONS") == "true"
# The files GitHub's workflow commands append to: each bucket's own when set.
STEP_FILES = ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_PATH", "GITHUB_STATE")


def discover(start: Path = HERE) -> list:
    """The tests `python3 -m unittest discover -s ci -p 'test_*.py' -t ci`
    runs from .github/script (start: ci), in its order, with sys.path as it
    has it: ci (discover's top-level directory) first, then .github/script
    (the working directory python3 -m puts there)."""
    for path in (str(start.parent), str(start)):
        while path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    suite = unittest.TestLoader().discover(str(start), pattern=PATTERN, top_level_dir=str(start))
    return list(flatten(suite))


def flatten(suite) -> list:
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def item_of(test) -> str:
    """What a bucket gets whole: the test's class (module.Class). A test
    the loader made (unittest.loader._FailedTest for a module that failed to
    import, ModuleSkipped) is an item of its own."""
    cls = type(test)
    if cls.__module__ == "unittest.loader":
        return test.id()
    return f"{cls.__module__}.{cls.__qualname__}"


def selector_full(env: Optional[str]) -> bool:
    """Whether test_select.py runs in full mode with FLM_CI_SELECTOR_TESTS
    env (its own rule: anything but "quick")."""
    return (env if env is not None else "full") != "quick"


def load_seconds(path: Path = SECONDS, full: bool = False) -> tuple[dict, list]:
    """(class id -> seconds, the "together" groups) of unit_test_seconds.json,
    with full (selector_full) test_select.py's full-mode seconds in place of
    its quick ones; nothing when it is missing or unreadable (every class
    then weighs DEFAULT_SECONDS)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, []
    if not isinstance(data, dict):
        return {}, []

    def numbers(key: str) -> dict:
        table = data.get(key) if isinstance(data.get(key), dict) else {}
        return {str(k): float(v) for k, v in table.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0}
    seconds = numbers("seconds")
    if full:
        seconds.update(numbers("selector_full"))
    together = [[str(c) for c in group] for group in data.get("together") or [] if isinstance(group, list)]
    return seconds, together


def pack(items: list, seconds: dict, together: list, jobs: int) -> list:
    """LPT: items (class ids, in discovery order) into at most jobs buckets,
    the heaviest unit first (ties by its first class id), each onto the
    least loaded bucket (ties: the lowest number). A unit is one class, or
    the discovered classes of one "together" group. Each bucket's classes
    in items' order; no empty bucket."""
    order = {c: i for i, c in enumerate(items)}
    units, placed = [], set()
    for group in together:
        members = sorted({c for c in group if c in order and c not in placed}, key=order.get)
        if members:
            units.append(members)
            placed.update(members)
    units += [[c] for c in items if c not in placed]

    def weight(unit: list) -> float:
        return sum(seconds.get(c, DEFAULT_SECONDS) for c in unit)

    jobs = max(1, min(jobs, len(units)))
    loads = [0.0] * jobs
    buckets: list = [[] for _ in range(jobs)]
    for unit in sorted(units, key=lambda u: (-weight(u), u[0])):
        i = min(range(jobs), key=lambda b: (loads[b], b))
        loads[i] += weight(unit)
        buckets[i] += unit
    return [sorted(b, key=order.get) for b in buckets if b]


def named(test, names) -> bool:
    """Whether a discovered test is one of names' (a module, or a module's
    class). A module that failed to import is its loader test (its method
    name is the module's), named by the module or any class of it."""
    if type(test).__module__ == "unittest.loader":
        module = getattr(test, "_testMethodName", "")
        return any(name == module or name.startswith(module + ".") for name in names)
    item = item_of(test)
    return any(item == name or item.startswith(name + ".") for name in names)


def cpus() -> int:
    """The CPUs this process may run on (its affinity, where the system
    has one: a container or taskset may allow fewer than the machine has),
    else the machine's."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def jobs_wanted(arg: Optional[int], env: Optional[str] = None) -> int:
    """--jobs, else $FLM_CI_UT_JOBS, else the CPUs this process may run on;
    1 to MAX_JOBS."""
    if arg is None and env:
        try:
            arg = int(env)
        except ValueError:
            print(f"run_unit_tests: FLM_CI_UT_JOBS={env!r} is not a number: using the CPU count")
    if arg is None:
        arg = cpus()
    return max(1, min(MAX_JOBS, arg))


# ── a bucket (--child) ───────────────────────────────────────────────────────

def recorder(record) -> type:
    """unittest's text result that also appends to record "start <id>" when
    a test starts, "end <id> <seconds> <outcome>" when it stops (the time
    since the test before it ended, so a class's setUpClass counts in its
    first test; ok, FAIL, ERROR, skip, xfail or xpass, a failed subtest
    failing its test), and "skipped <class or module>" when a setUpClass or
    setUpModule raised SkipTest, whose tests unittest then does not start."""

    class Recorder(unittest.TextTestResult):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.last = time.perf_counter()
            self.outcome = ""

        def write(self, *fields: str) -> None:
            record.write("\t".join(fields) + "\n")
            record.flush()

        def startTest(self, test):
            self.outcome = ""
            self.write("start", test.id())
            super().startTest(test)

        def stopTest(self, test):
            super().stopTest(test)
            now = time.perf_counter()
            self.write("end", test.id(), f"{now - self.last:.3f}", self.outcome or "?")
            self.last = now

        def note(self, outcome: str) -> None:
            # A failure or an error stays, whatever a later subtest did.
            if self.outcome not in ("FAIL", "ERROR"):
                self.outcome = outcome

        def addSuccess(self, test):
            super().addSuccess(test)
            self.note("ok")

        def addFailure(self, test, err):
            super().addFailure(test, err)
            self.note("FAIL")

        def addError(self, test, err):
            super().addError(test, err)
            self.note("ERROR")

        def addSubTest(self, test, subtest, err):
            super().addSubTest(test, subtest, err)
            if err is not None:
                self.note("FAIL" if issubclass(err[0], test.failureException) else "ERROR")

        def addExpectedFailure(self, test, err):
            super().addExpectedFailure(test, err)
            self.note("xfail")

        def addUnexpectedSuccess(self, test):
            super().addUnexpectedSuccess(test)
            self.note("xpass")

        def addSkip(self, test, reason):
            super().addSkip(test, reason)
            self.note("skip")
            # A fixture's skip comes as unittest's _ErrorHolder, whose
            # description is "setUpClass (module.Class)".
            if not isinstance(test, unittest.TestCase):
                fixture, _, target = str(getattr(test, "description", "")).partition(" (")
                if fixture in ("setUpClass", "setUpModule") and target.endswith(")"):
                    self.write("skipped", target[:-1])

    return Recorder


def child(record: str, items: list, start: Path = HERE) -> int:
    wanted = set(items)
    tests = [t for t in discover(start) if item_of(t) in wanted]
    print("classes: " + " ".join(items), flush=True)
    with open(record, "a", encoding="utf-8") as fh:
        # As unittest's main program: warnings shown once per place unless
        # -W says otherwise.
        runner = unittest.TextTestRunner(resultclass=recorder(fh), warnings=None if sys.warnoptions else "default")
        result = runner.run(unittest.TestSuite(tests))
        # The run came to its end: a process gone without this stopped early.
        fh.write(f"done\t{int(result.wasSuccessful())}\n")
    return 0 if result.wasSuccessful() else 1


# ── the run ──────────────────────────────────────────────────────────────────

class Bucket:
    def __init__(self, number: int, items: list, tests: int, estimate: float, tmp: Path, start: Path = HERE):
        self.number, self.items, self.tests, self.estimate, self.start_dir = number, items, tests, estimate, start
        self.output = tmp / f"bucket-{number}.log"
        self.record = tmp / f"bucket-{number}.tsv"
        self.proc: Optional[subprocess.Popen] = None
        self.started = self.wall = 0.0
        self.timed_out = False

    def start(self) -> None:
        self.record.touch()
        env = dict(os.environ)
        for name in STEP_FILES:
            if env.get(name):
                own = self.record.with_name(f"bucket-{self.number}.{name.lower()}")
                own.touch()
                env[name] = str(own)
        with open(self.output, "wb") as out:
            self.proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--dir", str(self.start_dir),
                                          "--child", str(self.record), *self.items],
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env)
        self.started = time.monotonic()

    def records(self) -> list:
        try:
            text = self.record.read_text(encoding="utf-8")
        except OSError:
            return []
        return [line.split("\t") for line in text.splitlines() if line]

    def running_test(self) -> str:
        """The test it started and did not end, if any."""
        started = {}
        for fields in self.records():
            if fields[0] == "start":
                started[fields[1]] = True
            elif fields[0] == "end":
                started.pop(fields[1], None)
        return next(iter(started), "")

    def finished(self) -> bool:
        """Whether its run of the tests came to its end (the child's done
        record)."""
        return any(fields[0] == "done" for fields in self.records())

    def passed(self) -> bool:
        return self.proc.returncode == 0 and not self.timed_out and self.finished()

    def where(self) -> str:
        """Where it was when it stopped: in the test it started and did not
        end, else after the last test that ended (a fixture), else before
        its first."""
        running = self.running_test()
        if running:
            return running
        ended = [fields[1] for fields in self.records() if fields[0] == "end" and len(fields) > 1]
        return f"a class or module fixture after {ended[-1]}" if ended else "its start, before its first test"

    def stopped(self, timeout: float) -> str:
        """Why it ended before its run of the tests did, naming where it
        was; empty when the run came to its end (its own FAIL: and ERROR:
        lines then say what failed)."""
        if self.timed_out:
            return f"bucket {self.number} did not end within {timeout:.0f} s; it was in {self.where()}"
        if self.finished():
            return ""
        rc = self.proc.returncode
        how = f"killed by signal {-rc}" if rc < 0 else f"exit {rc}"
        return f"bucket {self.number} ended ({how}) before its tests were done; it was in {self.where()}"

    def report(self) -> None:
        """Prints its output whole, folded when it passed."""
        passed = self.passed()
        head = (f"bucket {self.number}: {len(self.items)} classes, {self.tests} tests, "
                f"{'passed' if passed else 'FAILED'} in {self.wall:.1f} s (estimate {self.estimate:.1f} s)")
        text = self.output.read_text(encoding="utf-8", errors="replace")
        if text and not text.endswith("\n"):
            text += "\n"
        if passed and GROUPS:
            sys.stdout.write(f"::group::{head}\n{text}::endgroup::\n")
        else:
            sys.stdout.write(f"run_unit_tests: {head}\n{text}")
        sys.stdout.flush()


def compare(discovered: list, buckets: list) -> list:
    """Why the tests the buckets ran are not the discovered ones (empty when
    they are): each discovered test started once, or skipped with its class
    or module, and no other."""
    want: dict = {}
    for test in discovered:
        want[test.id()] = want.get(test.id(), 0) + 1
    ran: dict = {}
    skipped = set()
    for bucket in buckets:
        for fields in bucket.records():
            if fields[0] == "start" and len(fields) > 1:
                ran[fields[1]] = ran.get(fields[1], 0) + 1
            elif fields[0] == "skipped" and len(fields) > 1:
                skipped.add(fields[1])
    for test in discovered:
        if test.id() not in ran and (item_of(test) in skipped or type(test).__module__ in skipped):
            ran[test.id()] = want[test.id()]
    missing = sorted(t for t in want if ran.get(t, 0) < want[t])
    extra = sorted(t for t in ran if ran[t] > want.get(t, 0))
    why = []
    if not want:
        why.append("discovery found no test")
    if missing:
        why.append(f"{len(missing)} discovered test(s) did not run: {', '.join(missing[:20])}"
                   + (", ..." if len(missing) > 20 else ""))
    if extra:
        why.append(f"{len(extra)} test(s) ran that discovery did not find, or ran twice: "
                   f"{', '.join(extra[:20])}" + (", ..." if len(extra) > 20 else ""))
    return why


def class_seconds(buckets: list) -> dict:
    """class id -> its measured seconds (the "end" records' sum)."""
    out: dict = {}
    for bucket in buckets:
        for fields in bucket.records():
            if fields[0] == "end" and len(fields) >= 3:
                cls = fields[1].rsplit(".", 1)[0]
                out[cls] = out.get(cls, 0.0) + float(fields[2])
    return out


def outcomes(buckets: list) -> dict:
    """outcome -> how many tests ended with it."""
    out: dict = {}
    for bucket in buckets:
        for fields in bucket.records():
            if fields[0] == "end" and len(fields) >= 4:
                out[fields[3]] = out.get(fields[3], 0) + 1
    return out


def write_seconds(path: Path, measured: dict, full: bool = False, partial: bool = False) -> str:
    """Writes measured into path's "seconds" (full: test_select.py's
    classes into "selector_full"), keeping its other keys: over the classes
    measured when the run was partial (NAME ...), else in place of them all.
    Returns the key written."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    old = old if isinstance(old, dict) else {}
    key = "selector_full" if full else "seconds"
    if full:
        measured = {cls: s for cls, s in measured.items() if cls.split(".", 1)[0] == SELECTOR_MODULE}
    table = dict(old.get(key) or {}) if partial else {}
    table.update({cls: round(s, 2) for cls, s in measured.items()})
    data = {"_doc": old.get("_doc", ""), "together": old.get("together", []), "seconds": old.get("seconds", {}),
            "selector_full": old.get("selector_full", {})}
    data[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return key


def run(jobs: int, timeout: float = TIMEOUT, seconds_path: Path = SECONDS, write: Optional[Path] = None,
        start: Path = HERE, names: tuple = ()) -> int:
    t0 = time.monotonic()
    discovered = discover(start)
    if names:
        unknown = [n for n in names if not any(named(t, [n]) for t in discovered)]
        if unknown:
            print(f"::error::run_unit_tests: no discovered test module or class is {', '.join(unknown)}")
            return 1
        discovered = [t for t in discovered if named(t, names)]
        print(f"run_unit_tests: only {' '.join(names)}")
    counts: dict = {}
    for test in discovered:
        counts[item_of(test)] = counts.get(item_of(test), 0) + 1
    items = list(counts)
    full = selector_full(os.environ.get("FLM_CI_SELECTOR_TESTS"))
    seconds, together = load_seconds(seconds_path, full)
    plan = pack(items, seconds, together, jobs)
    print(f"run_unit_tests: {len(discovered)} tests in {len(items)} classes, {len(plan)} process(es) "
          f"(jobs {jobs}), packed by {seconds_path.name}"
          + (f" ({SELECTOR_MODULE}'s selector_full seconds: FLM_CI_SELECTOR_TESTS is not quick)" if full else ""),
          flush=True)
    with tempfile.TemporaryDirectory(prefix="flm-ci-ut-") as tmp:
        buckets = [Bucket(i + 1, b, sum(counts[c] for c in b), sum(seconds.get(c, DEFAULT_SECONDS) for c in b),
                          Path(tmp), start) for i, b in enumerate(plan)]
        for bucket in buckets:
            bucket.start()
        pending = list(buckets)
        deadline = time.monotonic() + timeout
        while pending:
            for bucket in list(pending):
                if bucket.proc.poll() is not None:
                    bucket.wall = time.monotonic() - bucket.started
                    pending.remove(bucket)
                    bucket.report()
            if pending and time.monotonic() > deadline:
                for bucket in pending:
                    bucket.timed_out = True
                    bucket.proc.kill()
                    bucket.proc.wait()
                    bucket.wall = time.monotonic() - bucket.started
                    bucket.report()
                pending = []
            if pending:
                time.sleep(0.2)
        failed = [b for b in buckets if not b.passed()]
        stopped = [reason for reason in (b.stopped(timeout) for b in failed) if reason]
        why = compare(discovered, buckets)
        measured = class_seconds(buckets)
        ended = outcomes(buckets)
        print(f"run_unit_tests: {len(buckets)} process(es), {time.monotonic() - t0:.1f} s in all; "
              + ", ".join(f"{n} {outcome}" for outcome, n in sorted(ended.items())))
        for b in buckets:
            state = ("timed out" if b.timed_out else f"exit {b.proc.returncode}"
                     + ("" if b.finished() else ", stopped early"))
            print(f"  bucket {b.number}: {len(b.items):3d} classes, {b.tests:4d} tests, "
                  f"estimate {b.estimate:6.1f} s, took {b.wall:6.1f} s, {state}")
        slowest = sorted(measured.items(), key=lambda kv: (-kv[1], kv[0]))[:SLOWEST]
        print("  slowest classes: " + ", ".join(f"{cls} {s:.1f} s" for cls, s in slowest))
        if write:
            key = write_seconds(write, measured, full, partial=bool(names))
            print(f"run_unit_tests: wrote the measured seconds to {write} ({key})")
    for reason in stopped + why:
        print(f"::error::run_unit_tests: {reason}")
    if failed:
        print(f"::error::run_unit_tests: bucket(s) {', '.join(str(b.number) for b in failed)} failed: "
              "see their output above")
    sys.stdout.flush()
    return 1 if failed or why else 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jobs", type=int,
                        help=f"processes (default: $FLM_CI_UT_JOBS, else the CPU count; at most {MAX_JOBS})")
    parser.add_argument("--timeout", type=float, default=TIMEOUT,
                        help=f"seconds before a bucket still running is stopped (default {TIMEOUT})")
    parser.add_argument("--seconds", type=Path, default=SECONDS, metavar="FILE",
                        help=f"the classes' weights (default {SECONDS.name})")
    parser.add_argument("--write-seconds", type=Path, metavar="FILE",
                        help="write each class's measured seconds to FILE")
    # The directory of the test modules (ci; another only in this script's
    # own tests) and a bucket's part (its record file and classes).
    parser.add_argument("--dir", type=Path, default=HERE, help=argparse.SUPPRESS)
    parser.add_argument("--child", metavar="RECORD", help=argparse.SUPPRESS)
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help="only these test modules or classes (module, module.Class)")
    args = parser.parse_args(argv)
    start = args.dir.resolve()
    if args.child:
        return child(args.child, args.names, start)
    return run(jobs_wanted(args.jobs, os.environ.get("FLM_CI_UT_JOBS")), args.timeout, args.seconds,
               args.write_seconds, start, tuple(args.names))


if __name__ == "__main__":
    sys.exit(main())
