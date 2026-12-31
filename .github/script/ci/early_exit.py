#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The NPU start gate: whether a pull request's NPU test job stops as it
starts, because its run is already red.

    early_exit.py --repository <owner/name> --run-id <id> --run-attempt <n>
                  --mode shadow|on [--fail-fast on] [--github-output]

Build and Test's NPU test jobs run it as their step "NPU start gate", right
after they check out (Linux) or download and check (Windows) the test
scripts, this file among them: every Linux and Windows NPU test job but the
install tests, which no pull request runs. Only on a pull request's first
attempt, and not while the repository variable CI_NPU_EARLY_EXIT is "off"
(the step's if:). It reads this attempt's jobs from the GitHub API, with the
job's token (actions: read; contents: read for the manifest, below), and the
job stops when:

  a. ci-checks has a step of TRIGGER_STEPS that concluded failure: the
     npu_test imports, the CI unit tests, the internal-reference and the
     sampler-default scans. It counts while ci-checks still runs. None of
     those steps continues on error, so ci-checks fails, and summary's "CI
     checks" then fails the run whatever its NPU test jobs do: that commit
     cannot merge as tested, and the stopped jobs' verdicts come one push,
     or one Re-run failed jobs, later. In 12-14..12-27, 27 pull request
     attempts failed their unit tests and 13 of them started NPU work
     after that; those unit-test failures were CI wiring and metadata, and
     their NPU jobs found nothing the next push's run did not (no other
     check failed on a pull request). Never ci-checks'
     checkout (a runner or the network), "Decide the CI unit-test scope" or
     the manifest drift steps, which continue on error, or any other step:
     a new step of ci-checks counts only once it is named here
     (test_early_exit.py holds every one of its steps to a side).
     Not when main is red there too: main's newest completed push run or
     nightly of Build and Test (the weekly packaging run aside,
     WEEKLY_TITLE) failed the same step. Each walks back over at most
     MAIN_WALK runs to the first whose ci-checks concluded that step
     success or failure, passing over one where it was skipped (a
     documentation change's scope, or a ci-checks that failed before it:
     push 50376385293 failed at its checkout) or absent (a run cancelled
     before ci-checks). That sees main red only once such a run has
     concluded the step: a break every run gets from some moment on (a
     hosted runner image, a dependency) fails pull requests first, and
     stops their NPU jobs until main's next push run or nightly concludes
     the step (a what-if break every 3 hours of 12-21..27 stopped about 9
     jobs, 108 NPU-minutes, each); Re-run failed jobs runs them, and
     CI_NPU_EARLY_EXIT off spares the ones after.
     Nor, at the unit tests (DEADLINE_STEP), while a switch of the manifest
     at the commit under test (MANIFEST at GITHUB_SHA, through the contents
     API) is past its delete_by on a date it may already be somewhere (UTC
     plus AHEAD_OF_UTC). test_switches.py fails a run whose commit is dated
     past a delete_by, in the commit's own time zone, so from then on it
     fails every pull request: GitHub makes its test merge commit as the
     run starts, in a time zone of the pull request's (-0800 to +0000 on
     12-28's open ones). Main's nightly tests a tip dated before and
     passes, and main's push runs fail only for a commit merged since, so
     main_red() sees it late or never. Until the switch's owner moves the
     date or deletes the switch, a failure of the pull request's own there
     stops nothing either.
  b. only with --fail-fast on (the repository variable CI_PR_FAIL_FAST, an
     outage lever for while 3 or fewer Windows NPU runners are online):
     another job of this attempt, a portable test job of FAIL_FAST_JOBS
     (either part), concluded failure with its Test step concluded failure.
     A lost runner (a Test step with no conclusion) and Test Windows HIPEP
     never count, and nothing checks main: 14 of the 38 attempts of
     12-14..12-27 it would have stopped began with a flaky, infrastructure
     or main's own failure, whose stopped jobs then come one run later, and
     #1726's first run found its bug only in a Windows XRT job that started
     after a Linux one had failed. Hence a lever, off unless set.

Then (--mode) on writes stop=true and reason=<one line> to $GITHUB_OUTPUT
(--github-output), and the job's next step, "Not run (NPU start gate)",
prints the reason as an error and fails the job: never a success or a skip,
so summary stays red and Re-run failed jobs (attempt 2, where the gate does
not run) runs the job. shadow, the default while the switch is observed,
prints a notice that it would stop and writes nothing. Either way it prints
one line, "NPU start gate: ...", with its decision.

It fails open: an error, an answer it does not expect (an attempt with no
ci-checks job, a page that holds no jobs list, a run with no id, a manifest
it cannot read, no GITHUB_SHA to read it at), a call that fails GET_TRIES
times (each within GET_TIMEOUT seconds; a client error, 4xx, or a redirect
at once), the whole taking more than BUDGET seconds or the step cancelled
(an interrupt) is no stop, printed as "failed open" after a warning that
says so (FAILED_OPEN): a gate that cannot decide shows in the run's
annotations, as a quiet shadow week would not. It always exits 0, and the
step continues on error within a minute, so a crash, a missing interpreter
or a hang lets the job run too.

A run's jobs are read JOBS_PER_PAGE at a time, as their total_count asks
(382 of the 606 pull request attempts of 12-14..12-28 had more than 50
jobs): GitHub answers 502 to 100 at a time on a re-run run (#1541). Rule a
stops at the page that lists ci-checks, among the first 4 jobs of a first
attempt; rule b reads them all.

Standard library only, no import of the scripts beside it (python -I puts
no script directory on sys.path), and Python 3.9, as the NPU runners have
it. Its tests are test_early_exit.py.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

# ci-checks' steps whose failure stops the NPU test jobs (rule a): the
# checks it runs with no continue-on-error, but its checkout. Their names
# as build-and-test.yml has them (test_early_exit.py checks).
CI_CHECKS_JOB = "ci-checks"
TRIGGER_STEPS = ("Check npu_test imports on Linux", "Test change detection and the test plan",
                 "Check for internal references", "Check sampler penalty defaults")
# The portable test jobs whose failed Test step stops the others with
# --fail-fast on (rule b), each as its rest part is named; the chat part
# adds CHAT_PART.
FAIL_FAST_JOBS = ("Test Linux XRT portable", "Test Linux HRX portable", "Test Windows XRT", "Test Windows HRX")
CHAT_PART = " (chat)"
TEST_STEP = "Test"
# Main's runs that say whether main is red at a step too (rule a): the
# newest completed push runs and nightlies of Build and Test on main, the
# weekly packaging run aside (its run-name, as ci_alert.py and
# push_carry.py have it), MAIN_WALK of each at most.
WORKFLOW = "build-and-test.yml"
WEEKLY_TITLE = "Build and Test (weekly packaging)"
MAIN_EVENTS = (("push", "push run"), ("schedule", "nightly"))
MAIN_RUNS_PER_PAGE = 10
MAIN_WALK = 5
# A switch past its delete_by (rule a): the step that runs test_switches.py
# (in run_unit_tests.py's discovery), the manifest it reads, read at the
# commit under test (SHA: GitHub's object names), and how far ahead of UTC
# that commit's own date can be (the time zones run from UTC-12 to UTC+14).
DEADLINE_STEP = "Test change detection and the test plan"
MANIFEST = ".github/ci/manifest.yml"
SHA = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")
AHEAD_OF_UTC = datetime.timedelta(hours=14)
# Its switches: as test_switches.py reads them through ci_select.parse_yaml
# (test_early_exit.py checks they agree on the manifest): the top-level key,
# a switch at two spaces' indent, its delete_by at four, quoted or not.
TOP_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):(\s.*)?$")
SWITCH_KEY = re.compile(r"^  ([A-Za-z_][A-Za-z0-9_]*):\s*(#.*)?$")
DELETE_BY = re.compile(r"""^    delete_by:\s*(?:"([^"]*)"|'([^']*)'|([^\s#'"]*))\s*(#.*)?$""")
# A run's jobs a page at a time, and at most so many pages (500 jobs).
JOBS_PER_PAGE = 50
MAX_PAGES = 10
# Each GET: GET_TRIES tries of GET_TIMEOUT seconds at most, after these
# pauses, while it fails with a server error (5xx), a network error, a
# timeout or an answer that is no JSON; and all of them within BUDGET
# seconds, inside the step's one minute.
GET_TIMEOUT = 15
GET_TRIES = 3
RETRY_PAUSES = (1, 2)
BUDGET = 40
API_URL = "https://api.github.com"
REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
NUMBER = re.compile(r"^[1-9][0-9]{0,19}$")
# What a reason or a printed line keeps of a text: one line, so it can be
# neither a second output nor a second workflow command.
CONTROL = re.compile(r"[\x00-\x1f\x7f]+")
LINE_CHARS = 300
PREFIX = "NPU start gate:"
FAILED_OPEN = "::warning title=NPU start gate::failed open: "


class GateError(Exception):
    """Anything that leaves the gate unsure: it fails open."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise GateError(f"bad arguments: {message}")


class Api:
    """The GitHub REST reads the gate makes, with the job's token, all
    within one budget (BUDGET seconds from when it is made). No redirect is
    followed: it would carry the token elsewhere. The tests replace it with
    a fake of the same method, or point it at a local server."""

    def __init__(self, repository: str, token: str, base: str = API_URL, timeout: float = GET_TIMEOUT,
                 tries: int = GET_TRIES, pauses: tuple = RETRY_PAUSES, budget: float = BUDGET,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.repository, self.token, self.base = repository, token, base.rstrip("/")
        self.timeout, self.tries, self.pauses, self.budget = timeout, tries, pauses, budget
        self.clock, self.sleep = clock, sleep
        self.deadline = clock() + budget

    def left(self, what: str) -> float:
        """The seconds left for what, or GateError when none are."""
        left = self.deadline - self.clock()
        if left <= 0:
            raise GateError(f"out of time ({self.budget:g} s) before {what}")
        return left

    def get(self, path: str, params: Optional[dict] = None):
        url = f"{self.base}/repos/{self.repository}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={
            "Accept": "application/vnd.github+json", "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "npu-start-gate"})
        opener = urllib.request.build_opener(_NoRedirect)
        what = f"GitHub API {path}"
        why = "no try"
        for n in range(self.tries):
            if n:
                pause = self.pauses[min(n, len(self.pauses)) - 1] if self.pauses else 0
                if pause:
                    self.sleep(min(pause, self.left(what)))
            timeout = min(self.timeout, self.left(what))
            try:
                with opener.open(req, timeout=timeout) as resp:
                    body = resp.read()
                return json.loads(body.decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code < 500:
                    raise GateError(f"{what}: HTTP {exc.code}") from None
                why = f"HTTP {exc.code}"
            # OSError covers URLError, timeouts, resets and ssl.SSLError;
            # HTTPException a cut-off or garbled answer (IncompleteRead);
            # ValueError an answer that is no JSON or no UTF-8.
            except (OSError, http.client.HTTPException, ValueError) as exc:
                why = f"{type(exc).__name__}: {exc}"
            print(f"early_exit: {what}: {one_line(why)} (try {n + 1} of {self.tries})")
        raise GateError(f"{what}: {why}, {self.tries} tries")


class Jobs:
    """A run's jobs (path: an attempt's, or the latest attempt's with
    filter=latest), read a page at a time as they are asked for, up to their
    total_count. GateError when a page is no jobs list."""

    def __init__(self, api, path: str, params: Optional[dict] = None):
        self.api, self.path, self.params = api, path, dict(params or {})
        self.items: list = []
        self.ids: set = set()
        self.page, self.done = 0, False

    def _next(self) -> None:
        self.page += 1
        data = self.api.get(self.path, {**self.params, "per_page": JOBS_PER_PAGE, "page": self.page})
        jobs = data.get("jobs") if isinstance(data, dict) else None
        total = data.get("total_count") if isinstance(data, dict) else None
        if not isinstance(jobs, list) or not isinstance(total, int) or isinstance(total, bool):
            raise GateError(f"GitHub API {self.path}: no jobs list in the answer")
        for job in jobs:
            if not isinstance(job, dict):
                raise GateError(f"GitHub API {self.path}: a job that is no object")
            key = job.get("id")
            if isinstance(key, int):
                if key in self.ids:
                    continue  # a page shifted by a job created meanwhile
                self.ids.add(key)
            self.items.append(job)
        if not jobs or len(self.items) >= total or self.page >= MAX_PAGES:
            self.done = True

    def until(self, enough: Callable[[list], bool]) -> list:
        """The jobs read so far, after reading pages until enough(them)."""
        while not self.done and not enough(self.items):
            self._next()
        return self.items

    def all(self) -> list:
        return self.until(lambda items: False)


def one_line(text: str) -> str:
    """text as one line of at most LINE_CHARS characters."""
    out = " ".join(CONTROL.sub(" ", str(text)).split())
    return out if len(out) <= LINE_CHARS else out[:LINE_CHARS - 3] + "..."


def has_ci_checks(jobs: list) -> bool:
    return any(job.get("name") == CI_CHECKS_JOB for job in jobs)


def ci_checks(jobs: list) -> Optional[dict]:
    return next((job for job in jobs if job.get("name") == CI_CHECKS_JOB), None)


def step_conclusion(job: dict, name: str) -> Optional[str]:
    """The conclusion of job's step name, or None (no such step, or not
    concluded yet: a lost runner leaves the step it was in without one)."""
    steps = job.get("steps")
    for step in steps if isinstance(steps, list) else ():
        if isinstance(step, dict) and step.get("name") == name:
            conclusion = step.get("conclusion")
            return conclusion if isinstance(conclusion, str) else None
    return None


def failed_checks(job: dict) -> list:
    """The steps of TRIGGER_STEPS that concluded failure in ci-checks' job,
    in TRIGGER_STEPS' order."""
    return [name for name in TRIGGER_STEPS if step_conclusion(job, name) == "failure"]


def fail_fast_trigger(job: dict) -> bool:
    """Whether job is a portable test job (FAIL_FAST_JOBS, either part) that
    concluded failure with its Test step concluded failure."""
    name = str(job.get("name") or "")
    base = name[:-len(CHAT_PART)] if name.endswith(CHAT_PART) else name
    return (base in FAIL_FAST_JOBS and job.get("conclusion") == "failure"
            and step_conclusion(job, TEST_STEP) == "failure")


def main_red(api, step: str) -> Optional[str]:
    """Where main is red at ci-checks' step too (a phrase naming the run),
    or None: main's newest completed push run or nightly (MAIN_EVENTS, the
    weekly packaging run aside), walked back over at most MAIN_WALK runs of
    each to the first whose ci-checks concluded step success or failure,
    failed it."""
    path = f"actions/workflows/{WORKFLOW}/runs"
    for event, kind in MAIN_EVENTS:
        data = api.get(path, {"branch": "main", "event": event, "status": "completed",
                              "per_page": MAIN_RUNS_PER_PAGE})
        runs = data.get("workflow_runs") if isinstance(data, dict) else None
        if not isinstance(runs, list) or not all(isinstance(run, dict) for run in runs):
            raise GateError(f"GitHub API {path}: no workflow_runs in the answer")
        mine = [run for run in runs if run.get("event") == event and run.get("head_branch") == "main"
                and run.get("status") == "completed" and run.get("display_title") != WEEKLY_TITLE]
        mine.sort(key=lambda run: (str(run.get("created_at") or ""), str(run.get("id"))), reverse=True)
        for run in mine[:MAIN_WALK]:
            run_id = run.get("id")
            if not isinstance(run_id, int) or isinstance(run_id, bool) or run_id <= 0:
                raise GateError(f"GitHub API {path}: a run with no id")
            jobs = Jobs(api, f"actions/runs/{run_id}/jobs", {"filter": "latest"}).until(has_ci_checks)
            job = ci_checks(jobs)
            conclusion = step_conclusion(job, step) if job else None
            if conclusion == "failure":
                return f"main's {kind} {run_id} failed it too"
            if conclusion == "success":
                break
    return None


def switch_deadlines(text: str) -> dict:
    """Each switch of the manifest text's switches: -> its delete_by (a
    date); one whose delete_by is null (CI_MQ_LIVE) has none. GateError for
    a delete_by that is no date."""
    out: dict = {}
    section, name = False, None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            key = TOP_KEY.match(line)
            rest = (key.group(2) or "").split("#", 1)[0].strip() if key else ""
            section, name = bool(key) and key.group(1) == "switches" and not rest, None
            continue
        if not section:
            continue
        switch = SWITCH_KEY.match(line)
        if switch:
            name = switch.group(1)
            continue
        due = DELETE_BY.match(line)
        if due and name:
            value = next((v for v in due.groups()[:3] if v is not None), "")
            if value in ("", "null", "~"):
                continue
            try:
                out[name] = datetime.date.fromisoformat(value)
            except ValueError:
                raise GateError(f"{MANIFEST}: {name}'s delete_by {value!r} is no date") from None
    return out


def lapsed_switch(api, sha: str, now: datetime.datetime) -> Optional[str]:
    """A switch of the manifest at sha (the commit under test) past its
    delete_by on a date it may already be somewhere (now plus AHEAD_OF_UTC),
    as a phrase naming the earliest, or None."""
    if not SHA.fullmatch(sha or ""):
        raise GateError(f"no commit to read {MANIFEST} at: GITHUB_SHA {sha!r}")
    path = f"contents/{MANIFEST}"
    data = api.get(path, {"ref": sha})
    content = data.get("content") if isinstance(data, dict) else None
    if not isinstance(content, str) or data.get("encoding") != "base64":
        raise GateError(f"GitHub API {path}: no base64 content in the answer")
    try:
        text = base64.b64decode(content).decode("utf-8")
    except ValueError as exc:  # binascii.Error and UnicodeDecodeError are ValueErrors
        raise GateError(f"GitHub API {path}: {type(exc).__name__}: {exc}") from None
    latest = (now.astimezone(datetime.timezone.utc) + AHEAD_OF_UTC).date()
    late = sorted((due, name) for name, due in switch_deadlines(text).items() if due < latest)
    if not late:
        return None
    due, name = late[0]
    more = f" (and {len(late) - 1} more)" if len(late) > 1 else ""
    return f"switch {name} is past its delete_by {due.isoformat()}{more}, which fails every pull request's unit tests"


class Verdict:
    def __init__(self, stop: bool, why: str):
        self.stop, self.why = stop, why


def decide(api, run_id: str, attempt: str, fail_fast: bool, sha: str = "",
           now: Optional[datetime.datetime] = None) -> Verdict:
    """Whether the job stops (rules a and b, above), and why or why not; sha
    is the commit under test (GITHUB_SHA), now the time (an aware datetime,
    the clock's when None). GateError when it cannot tell."""
    jobs = Jobs(api, f"actions/runs/{run_id}/attempts/{attempt}/jobs")
    job = ci_checks(jobs.until(has_ci_checks))
    if job is None:
        raise GateError(f"attempt {attempt} of run {run_id} lists no {CI_CHECKS_JOB} job")
    shared = []
    for step in failed_checks(job):
        why = main_red(api, step)
        if why is None and step == DEADLINE_STEP:
            why = lapsed_switch(api, sha, now or datetime.datetime.now(datetime.timezone.utc))
        if why is None:
            return Verdict(True, f"{CI_CHECKS_JOB} failed its step '{step}'")
        shared.append(f"'{step}' ({why})")
    if fail_fast:
        for other in jobs.all():
            if fail_fast_trigger(other):
                return Verdict(True, f"{other.get('name')} failed its {TEST_STEP} step (CI_PR_FAIL_FAST is on)")
    if shared:
        why = f"{CI_CHECKS_JOB} failed {', '.join(shared)}"
    else:
        why = f"{CI_CHECKS_JOB} ({job.get('status') or 'no status'}) has failed none of its checks"
    if fail_fast:
        why += ", and no portable test job its Test step"
    return Verdict(False, why)


def notice_data(text: str) -> str:
    """text as a workflow command's message."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(argv: Optional[list] = None, api=None, now: Optional[datetime.datetime] = None) -> int:
    parser = _Parser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository", required=True, help="owner/name of this repository")
    parser.add_argument("--run-id", required=True, help="this run's id (GITHUB_RUN_ID)")
    parser.add_argument("--run-attempt", required=True, help="this run's attempt (GITHUB_RUN_ATTEMPT)")
    parser.add_argument("--mode", default="shadow",
                        help="on: stop the job; shadow (anything else): only say that it would")
    parser.add_argument("--fail-fast", default="",
                        help="on: a portable test job's failed Test step stops the job too (rule b)")
    parser.add_argument("--github-output", action="store_true",
                        help="write stop=true and reason= to $GITHUB_OUTPUT when the job stops (mode on)")
    try:
        args = parser.parse_args(argv)
        shadow = args.mode.strip().lower() != "on"
        if not REPOSITORY.match(args.repository) or not NUMBER.match(args.run_id) \
                or not NUMBER.match(args.run_attempt):
            raise GateError(f"--repository {args.repository!r}, --run-id {args.run_id!r} or --run-attempt "
                            f"{args.run_attempt!r} is malformed")
        if api is None:
            token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
            if not token:
                raise GateError("no token in GH_TOKEN")
            api = Api(args.repository, token, os.environ.get("GITHUB_API_URL") or API_URL)
        verdict = decide(api, args.run_id, args.run_attempt, args.fail_fast.strip().lower() == "on",
                         os.environ.get("GITHUB_SHA") or "", now)
        if not verdict.stop:
            line = f"no stop: {verdict.why}"
        elif shadow:
            print(f"::notice title=NPU start gate (shadow)::would stop: {notice_data(one_line(verdict.why))}")
            line = f"would stop (shadow, CI_NPU_EARLY_EXIT is not on): {verdict.why}"
        else:
            if args.github_output:
                target = os.environ.get("GITHUB_OUTPUT")
                if not target:
                    raise GateError("--github-output given but $GITHUB_OUTPUT is not set")
                with open(target, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(f"stop=true\nreason={one_line(verdict.why)}\n")
            line = f"stop: {verdict.why}"
    except Exception as exc:  # fail open: whatever went wrong, the job runs
        why = str(exc) if isinstance(exc, GateError) else f"{type(exc).__name__}: {exc}"
        print(f"{FAILED_OPEN}{notice_data(one_line(why))}")
        line = f"failed open: {why}"
    print(f"{PREFIX} {one_line(line)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:  # the step cancelled: the job's own cancel ends it
        print(f"{FAILED_OPEN}interrupted")
        print(f"{PREFIX} failed open: interrupted")
        sys.exit(0)
