#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Turns a failed Build and Test run on main into issues someone will see.

    ci_alert.py --repo <owner/name> --run <run id> [--dry-run] [--wait <minutes>]
                [--dispatch-ref <ref>] [--github-output]

.github/workflows/ci-alert.yml runs this from the default branch when a
Build and Test run of main (a push or the nightly) ends in failure. Before
it, such a run only turned red: nothing told anyone, and the next pull
request whose run hit the same failure got the blame (a regression from
#1347 sat on main for hours and surfaced on #1342).

For each failed job of the run:
  - infra: the runner lost contact with GitHub (an annotation says so) and
    the job printed no failed case. On a first attempt whose every failure
    is infra, the failed jobs are re-run once and this workflow is
    dispatched again with --wait to report the re-run when it ends (a re-run
    requested with the workflow token starts no workflow_run event of its
    own). A re-run that loses a runner again gets an issue per runner.
    A job that ran out of time is not infra: a hang is a failure.
  - otherwise each failed NPU case ("FAIL <suite>/<case> [<model>]" in the
    job log) becomes a failure signature; a job with no case line is keyed
    by its failed step and its first specific error (a unittest FAIL/ERROR
    line, a compiler error, the last line of a traceback, or a ##[error]
    line that is not the generic closing one). The signature leaves out the
    job, so a case that fails on Linux and Windows is one issue, and groups
    an api module's cases per model (api/test_reasoning [lfm2.5-tk:1.2b]).

Each signature has one open issue, labelled ci-failure, found again by the
marker in its body: a new one is opened (at most MAX_NEW_ISSUES a run; the
rest go into one issue for the run), an existing one gets a comment with
this occurrence. The issue names:
  - the run, its event and commit
  - for a push: the pull request that made the commit, and whether its
    last Build and Test run started before main got the commit it was merged
    onto (stale base: main changed under it, so its green run did not test
    this tree)
  - for the nightly: the pull requests merged since the previous nightly
    (the weekly packaging run, also a schedule run, is compared only with
    earlier weekly runs, and the nightly never with it). A failed job the
    previous nightly did not run to success or failure (the STX Halo's Test
    Windows HIPEP job, whose full tier runs every 7 days: the HIPEP
    full-tier cadence; one cancelled, skipped or whose runner was lost) is
    compared with the newest of the LAST_RAN_NIGHTLIES nightlies before
    this one that did (job_history): its issue or comment names that
    nightly as the place to bisect from and the pull requests merged since
    it
  - the last green run of main, the place to bisect from; for a failed job
    of the nightly that the last green run did not pass (a nightly the
    HIPEP cadence left the STX Halo out of), the newest of those nightlies
    that passed the job instead, or that none did
A push whose pull request is known, and that brought at least one new
failure or hit a cascade (one error on several models, CASCADE_MODELS),
also gets a comment on that pull request. Nobody is @-mentioned:
log text and commit subjects go into code spans.

Cases the known-failures file (.github/script/npu_test/known_failures.json)
lists are reported as WARN by the NPU tests, so they never reach this.

The merge queue (nothing here happens before a ruleset requires it):
  - a failed merge_group run (ref gh-readonly-queue/main/pr-<n>-<parent>,
    where <parent> is the commit the entry is built on: main, or the queue
    commit of the entry ahead of it): the queue removes pull request <n>.
    Its state is read first (GraphQL): merged, or still in the queue with
    another queue commit (the queue rebuilt it after an entry ahead
    failed), and nothing is said on it. Otherwise it gets a comment naming
    the run, the main commit the group starts from and the pull requests
    ahead of it (compare main...<entry>: the queue commits not on main),
    and the failures, each marked when an open ci-failure issue tracks it
    on main (the same case or job with the same error key, or a cascade of
    its suite and error). The summary job's own failure is dropped when
    another job failed: its verdict only restates theirs. No issue is
    opened and the run is not re-run: the failure never reached main. When
    only runners were lost, or every failure is open on main already, a
    pull request of this repository goes back into the queue once per
    head (a marker in the comment), and only while its head is still the
    one the queue had (no push since the run; retry_head): --github-output
    writes requeue_pr and requeue_head, and ci-alert.yml's requeue job adds
    it with the App's token (an entry the workflow's token adds starts no
    merge_group run). A fork's pull request is told to come through a
    branch of this repository instead, and not to be added again: Build and
    Test fails every fork's entry (npu-gate does, and its changes job first
    while CI_MQ_FAST_DROP is on)
  - once main's active rules require the merge queue (the rules API, as
    the auto-swap bot's merge-mode reads it): a push to main that is not
    queue-tested bypassed the queue. Queue-tested is one rule, shared with
    Build and Test's "Merge queue provenance" step (queue_tested): a
    merge_group run of Build and Test has exactly the push's SHA as its
    head and its summary job concluded success. One issue, labelled
    ci-mq:bypass, names the commit, its author and who pushed it, and says
    what to check for each push (BYPASS_STEPS); each later bypass is a
    comment on it. Checked on the push run's first attempt, whatever it
    concluded; a check that fails is a note, and the run's failures are
    reported as before

Standard library only; the GitHub calls go through Api, which the tests
replace. --dry-run reads everything and prints what it would write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devkit_swap as ds  # noqa: E402

LABEL = "ci-failure"
CATEGORY_LABELS = {
    "new": ("ci-failure:new", "d93f0b", "A failure on main that no open ci-failure issue tracked"),
    "stale-base": ("ci-failure:stale-base", "fbca04",
                   "The merged pull request was last tested before main got its base"),
    "recurring": ("ci-failure:recurring", "c5def5", "The same failure again on main"),
    "infra": ("ci-failure:infra", "bfd4f2", "A runner lost contact with GitHub, twice"),
}
LABEL_COLOR = "b60205"
WORKFLOW = "build-and-test.yml"
SELF_WORKFLOW = "ci-alert.yml"
MARKER = "<!-- ci-alert:{} -->"
MARKER_RE = re.compile(r"<!-- ci-alert:([0-9a-f]{16}) -->")
# Beside MARKER in an issue's body: the error key (sig_id(error_key)) of
# each failure it was opened with, so a queue entry's failure counts as
# open on main only when its error is the issue's too (plan_queue).
ERROR_MARKER = "<!-- ci-alert-error:{} -->"
ERROR_MARKER_RE = re.compile(r"<!-- ci-alert-error:([0-9a-f]{16}) -->")
# Build and Test's required check: its job id, and its name (it has no name:).
SUMMARY_JOB = "summary"
# What summary says when another job failed: "Gate and verdict" (its older
# wording too, a prefix of the current one), which restates any failure;
# and the lines that name the job they restate (SUMMARY_NAMED): "CI checks"
# a red ci-checks job, alerted on its own; "Gate and verdict" a failed
# npu-gate (a fork's merge queue entry); "Dev-kit checks", and "CI checks"
# for the ci-checks it skipped, a failed changes job (on a merge queue
# entry ci-checks then does not run: build-and-test.yml CI_MQ_FAST_DROP).
# So a merge queue entry whose changes or npu-gate job only lost its runner
# lost runners only, and goes back into the queue (plan_queue), whatever
# CI_MQ_FAST_DROP says: this file reads no switch. test_ci_alert.py checks
# that each line is one summary prints.
SUMMARY_RESTATEMENT = "a package failed to build or its tests failed"
SUMMARY_NAMED = (("ci-checks did not pass", "ci-checks"), ("ci-checks did not run", "changes"),
                 ("npu-gate did not succeed", "npu-gate"), ("changes did not succeed", "changes"))


def is_restatement(error: str, failed: frozenset = frozenset({"ci-checks"})) -> bool:
    """Whether summary's error only restates another job's failure. A line
    of SUMMARY_NAMED names a job, so it restates only when that job is
    among the failed jobs (failed); cancelled (its time limit), the job is
    not, and the line is then summary's own word for it."""
    for prefix, job in SUMMARY_NAMED:
        if error.startswith(prefix):
            return job in failed
    return error.startswith(SUMMARY_RESTATEMENT)


REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
LOG_LIMIT = 32 * 1024 * 1024
CHUNK = 1 << 20
MAX_BODY = 60000
MAX_CASES = 40
MAX_NEW_ISSUES = 10
MAX_WALK = 60

# A job log line is "<timestamp> <text>"; the harness prints
# "  FAIL <suite>/<case> [<model>] (<s>s): <detail>" (harness.Context.record),
# and a case name may have spaces ("setup/new model").
TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
FAIL_LINE = re.compile(r"^\s*FAIL (?P<suite>[^/\s]+)/(?P<case>[^\[(]+?)(?: \[(?P<model>[^\]]*)\])?"
                       r" \([\d.]+s\)(?:: (?P<detail>.*))?$")
FAIL_LINE_ANY = re.compile(r"^\S* ?\s*FAIL [^/\s]+/", re.M)
ERROR_LINE = re.compile(r"^##\[error\](?P<text>.*)$")
# What else names a failure when no case line does, most specific first.
UNITTEST_LINE = re.compile(r"^(?:FAIL|ERROR): (?P<test>\S+) \((?P<cls>[^)]+)\)")
COMPILER_LINE = re.compile(r"(?:\berror C\d{4}\b|: (?:fatal )?error: |\berror LNK\d{4}\b|undefined reference to)")
TRACEBACK_END = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit)\b.*")
# Errors every failed job prints at its end: they say nothing new. And the
# time limit of a checkout's first try, which an identical step then tries
# again (devkit-xclbins.yml, Checkouts): the job went on, so a later error
# names its failure (a retry that times out too names itself, "Checkout
# code (retry)").
GENERIC_ERRORS = re.compile(r"^(Process completed with exit code \d+\.?"
                            r"|NPU tests failed; see the summary.*"
                            r"|The action 'Checkout code' has timed out after \d+ minutes?\.)$")
INFRA_ANNOTATIONS = re.compile(r"lost communication with the server|runner has received a shutdown signal", re.I)
PR_IN_MESSAGE = re.compile(r"\(#(\d+)\)|Merge pull request #(\d+)")
# A merge queue entry's ref: the pull request and the commit the entry is
# built on (merge_group base_sha): main for the first entry, the queue
# commit of the entry ahead of it for a later one. Not main's commit then.
QUEUE_REF = re.compile(r"^gh-readonly-queue/main/pr-(?P<pr>\d+)-(?P<parent>[0-9a-f]{40})$")
QUEUE_MARKER = "<!-- ci-alert:queue -->"
# In the queue comment that puts a pull request back into the queue: once
# per head.
QUEUE_RETRY = "<!-- ci-alert:queue-retry {} -->"
QUEUE_STATE = """query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      state merged isCrossRepository headRefOid isInMergeQueue mergeQueueEntry { headCommit { oid } }
    }
  }
}"""
# The verdict for a fork's pull request (isCrossRepository): its entry can
# never pass (Build and Test's npu-gate fails it, and its changes job first
# while CI_MQ_FAST_DROP is on); #1523 and #1622 were added back after the
# usual "Fix the failure and add the pull request to the queue again".
FORK_VERDICT = ("This pull request is from a fork, and the merge queue runs no fork's code: Build and Test fails "
                "every fork's entry, whatever it changes. Take it through a branch of this repository (push its "
                "commits to a branch here and open a pull request from it) and queue that pull request; do not "
                "add this one again.")
BYPASS_LABEL = ("ci-mq:bypass", "5319e7", "A push to main that did not come through the merge queue (ci-alert)")
BYPASS_MARKER = "<!-- ci-alert:bypass -->"
BYPASS_TITLE = "push to main bypassed the merge queue"
# What to check for each push in the bypass issue (its body carries these).
# The step, warning and notice they quote are build-and-test.yml's, step 2
# asks for no full-tier run while its workflow env CI_MQ_LIVE leaves a push
# every variant, and step 3 is what mq_sweep.py's docstring says of a bypass
# merge (test_ci_alert.py checks all three).
BYPASS_STEPS = (
    "Find out why the queue did not test it: an admin merged its pull request outside the queue, main did "
    "not move to the commit the queue tested (the pull request's merge_group run has another head SHA), or "
    "the queue's run on this commit had no summary job that concluded success.",
    "Read its own Build and Test run (the run above). A push the queue did not test runs its NPU tests, as "
    "the queue would have (its \"Merge queue provenance\" step warns \"merge queue bypass\"), and a failure "
    "there is reported as on any push; but for each Windows NPU test job its pull request's last NPU run "
    "passed on the tree it pushes, which it skips (a carried push: its summary's \"Carried push\" notice "
    "names that run, whose result for those jobs is the one to read).",
    "While the merge queue holds entries, merge through it: a bypass merge moves main under every one of "
    "them, so the queue rebuilds them all and tests each again from the start (see "
    ".github/script/ci/mq_sweep.py, which cancels their old runs).",
    "Close this issue once every push in it is accounted for.",
)


class AlertError(Exception):
    pass


@dataclass
class Failure:
    """One failed case, or a job's failure when it printed no case."""
    job: str
    suite: str
    case: str
    model: str = ""
    detail: str = ""
    # The error key of the whole detail (error_key), read before the detail
    # is cut to fit a table cell: a long model id or URL can push the
    # server's message past the cut. Empty: computed from the detail.
    cause: str = ""

    @property
    def error(self) -> str:
        return self.cause or error_key(self.detail)

    @property
    def group(self) -> str:
        """The issue it belongs to: an api module's cases share one per
        model (test_reasoning.think_on_stream -> api/test_reasoning)."""
        case = self.case
        if self.suite == "api" and "." in case:
            case = case.split(".", 1)[0]
        where = f" [{self.model}]" if self.model else ""
        return f"{self.suite}/{case}{where}"


@dataclass
class JobOutcome:
    name: str
    id: int
    url: str
    infra: bool
    runner: str = ""
    failures: list = field(default_factory=list)
    # Every ##[error] line of its log but GENERIC_ERRORS (failures keeps
    # only the first): what summary says beside its Gate and verdict line.
    errors: list = field(default_factory=list)


# ── parsing ──────────────────────────────────────────────────────────────────

def clean(line: str) -> str:
    return ANSI.sub("", TIMESTAMP.sub("", line.rstrip("\r\n")))


def normalize(text: str, keep: Optional[re.Pattern] = None) -> str:
    """A line without what differs between occurrences: numbers, hex ids,
    ports, temp paths. Two occurrences of a failure group together. What
    keep matches stays as it is."""
    def plain(part: str) -> str:
        part = re.sub(r"(/tmp|[A-Za-z]:\\[^\s:]*Temp)[^\s:]*", "<tmp>", part)
        part = re.sub(r"0x[0-9a-fA-F]+|\b[0-9a-f]{7,40}\b", "#", part)
        return re.sub(r"\d+(\.\d+)?", "#", part)
    out, pos = [], 0
    for m in (keep.finditer(text) if keep else ()):
        out += [plain(text[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(plain(text[pos:]))
    return re.sub(r"\s+", " ", "".join(out)).strip()[:160]


def npu_test_job(job: str) -> bool:
    """Whether a job runs the NPU tests (npu_test prints FAIL case lines):
    the Test ... jobs and the Install test ... jobs (tier install). Only
    there is "FAIL <suite>/<case> [<model>]" a case: the CI unit tests
    (ci-checks; the changes job before) print such lines as fixtures (test_known_failures does), and
    reading them as cases filed main's red changes job under an old NPU
    issue (four runs after #1327)."""
    return job.startswith(("Test ", "Install test "))


def parse_log(job: str, text: str, step: str = "") -> list:
    """The job's failures: its FAIL case lines (NPU test jobs only); else
    one failure named by the failed step and the most specific error line
    the log has."""
    cases, unit, compiler, errors, tail = [], [], [], [], []
    last_exception = ""
    npu = npu_test_job(job)
    for raw in text.splitlines():
        line = clean(raw)
        m = FAIL_LINE.match(line) if npu else None
        if m:
            detail = (m["detail"] or "").strip()
            cases.append(Failure(job, m["suite"], m["case"].strip(), m["model"] or "",
                                 detail[:300], error_key(detail)))
            continue
        m = UNITTEST_LINE.match(line)
        if m:
            unit.append(f"{m['cls']}.{m['test']}")
        elif COMPILER_LINE.search(line):
            compiler.append(line.strip())
        elif TRACEBACK_END.match(line):
            last_exception = line.strip()
        m = ERROR_LINE.match(line)
        if m and not GENERIC_ERRORS.match(m["text"].strip()):
            errors.append(m["text"].strip())
        if line.strip():
            tail = (tail + [line])[-20:]
    if cases:
        return cases
    where = step or "a step"
    if not text.strip():
        return [Failure(job, "job", f"{where}: failed", "", "the job log could not be read")]
    if unit:
        return [Failure(job, "job", f"{where}: unit tests", "", "failed: " + ", ".join(unit[:10]))]
    for kind, lines in (("compile", compiler), ("error", errors)):
        if lines:
            return [Failure(job, "job", f"{where}: {normalize(lines[0])}", "", lines[0][:300])]
    if last_exception:
        return [Failure(job, "job", f"{where}: {normalize(last_exception)}", "", last_exception[:300])]
    return [Failure(job, "job", f"{where}: failed", "", "last lines: " + " / ".join(tail)[-600:])]


def job_key(name: str) -> str:
    """A job name without its matrix part: "Test Windows HIPEP (stx-halo)"
    and "devkit-xclbins-main / build (shard 6)" group with their siblings."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()


MODEL_ID = re.compile(r"(?<![\w:])[A-Za-z][\w.-]*:[\w.-]*\w(?![\w:])")
URL = re.compile(r"https?://\S+")
# The closing quote is optional: HttpError cuts the body it prints, and a
# long message can run past the cut.
JSON_MESSAGE = re.compile(r'"message"\s*:\s*"((?:[^"\\]|\\.)+)"?')
# What tells one error from another where normalize sees only a number: an
# HTTP status, an exit or status code, an NTSTATUS (flm serve exiting with
# 0xC0000005, an access violation, is not 0xC0000409, a stack overrun).
KEEP_CODES = re.compile(r"\b(?:HTTP|status|code)[ :=]+(?:0x[0-9A-Fa-f]+|-?\d+)\b|\b0x[Cc]0[0-9A-Fa-f]{6}\b",
                        re.I)
# A job's failures that share one error across this many models are one
# cascade: the first model broke the device or the server, and every model
# after it failed the same way (an HRX buffer the runtime could no longer
# allocate made 40 cases of 11 models fail in run 49265586574, which had
# been 11 issues).
CASCADE_MODELS = 3
# Errors too generic to name a cause: a model's inference failing says
# nothing of why, and a cascade keyed by one would take in any later,
# unrelated failure that ends the same way. Each case keeps its own issue.
# Only the bare message: the server appends the exception as " (<what>)"
# (fail_inference), and that names the cause, so it still forms a cascade.
GENERIC_CAUSES = re.compile(r"\bInference failed; (?:the current conversation was cleared"
                            r"|unload/reload is required because the model is poisoned)\.?\s*$")


def error_key(detail: str) -> str:
    """A failure's error without what names the model or the request:
    the same cause on two models gives the same key."""
    text = (detail or "").split("\n", 1)[0]
    # A server error's JSON body: its message says it, the rest is the request.
    m = JSON_MESSAGE.search(text)
    if m:
        text = m.group(1)
    text = MODEL_ID.sub("<model>", URL.sub("<url>", text))
    return normalize(text, KEEP_CODES)


LEGACY_JSON_MESSAGE = re.compile(r'"message"\s*:\s*"((?:[^"\\]|\\.)+)"')


def legacy_error_key(detail: str) -> str:
    """error_key as #1402 had it (no suite, codes made "#", the message cut
    at 120 characters), of the detail as stored. A cascade issue opened
    with it (#1405) is still found by it; drop this once no open
    "cascade:" issue was opened before #1409."""
    text = (detail or "").split("\n", 1)[0]
    m = LEGACY_JSON_MESSAGE.search(text)
    if m:
        text = m.group(1)
    text = MODEL_ID.sub("<model>", URL.sub("<url>", text))
    return normalize(text)[:120]


def cascade_key(f: Failure) -> str:
    """The suite and error a case failure could share with other models
    ("chat: Failed to load <model> model: ..."), or "" for a job-level
    failure, a case without a model, or a generic error."""
    if f.suite in ("job", "infra") or not f.model:
        return ""
    err = f.error
    if not err or GENERIC_CAUSES.search(err):
        return ""
    return f"{f.suite}: {err}"


def cascade_keys(failures: list) -> set:
    """The cascade keys a job's failures share across CASCADE_MODELS models or more."""
    models: dict[str, set] = {}
    for f in failures:
        key = cascade_key(f)
        if key:
            models.setdefault(key, set()).add(f.model)
    return {k for k, m in models.items() if len(m) >= CASCADE_MODELS}


def signature(f: Failure) -> str:
    """The key of the issue a failure belongs to. A case is the same
    failure whatever job ran it; a job-level failure is keyed by its job."""
    if f.suite == "job":
        return f"{job_key(f.job)}: {f.case}"
    if f.suite == "infra":
        return f"infra: {f.case}"
    return f.group


def sig_id(sig: str) -> str:
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]


def code(text: str, limit: int = 200) -> str:
    """Text from a log or a commit as a code span: GitHub renders no markup
    in it, drops no <tag>, and notifies no @name."""
    text = " ".join(str(text).split()).replace("`", "'")[:limit]
    return f"`{text}`" if text else ""


# ── GitHub ───────────────────────────────────────────────────────────────────

class Api(ds.Api):
    """devkit_swap.Api plus logs, annotations, issues, reruns and dispatch."""

    def check_annotations(self, job_id: int) -> list:
        try:
            return self._get(f"check-runs/{int(job_id)}/annotations", {"per_page": 50}) or []
        except ds.SwapError:
            return []

    def job_log(self, job_id: int) -> str:
        """The job's log text: its last LOG_LIMIT bytes, where the results
        are. GitHub answers with a redirect to its storage, followed
        without the token."""
        opener = urllib.request.build_opener(ds._NoRedirect)
        path = f"actions/jobs/{int(job_id)}/logs"
        try:
            opener.open(self._request(path), timeout=60).close()
            return ""
        except urllib.error.HTTPError as exc:
            if exc.code not in (301, 302, 303, 307, 308):
                return ""
            location = exc.headers.get("Location", "")
        except (urllib.error.URLError, OSError):
            return ""
        if not location.startswith("https://"):
            return ""
        req = urllib.request.Request(location, headers={"User-Agent": "ci-alert"})
        buf = bytearray()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) > LOG_LIMIT:
                        del buf[:len(buf) - LOG_LIMIT]
        except (urllib.error.URLError, OSError):
            return ""
        return bytes(buf).decode("utf-8", errors="replace")

    def commit_pulls(self, sha: str) -> list:
        try:
            return self._get(f"commits/{sha}/pulls") or []
        except ds.SwapError:
            return []

    def commit(self, sha: str) -> dict:
        return self._get(f"commits/{sha}")

    def compare_commits(self, base: str, head: str) -> list:
        return self.compare(base, head).get("commits") or []

    def compare(self, base: str, head: str) -> dict:
        return self._get(f"compare/{base}...{head}", {"per_page": 250}) or {}

    # As the auto-swap bot's Api has them. Not imported from it: Build and
    # Test names this file (build-and-test.yml's comment), so what it
    # imports or names would count as a build input (changes.py build_closure).
    def branch_rules(self, branch: str) -> list:
        """The rules of every active ruleset that applies to branch."""
        return self._paged(f"rules/branches/{urllib.request.quote(branch, safe='')}", "")

    def issue_comments(self, number: int) -> list:
        return self._paged(f"issues/{int(number)}/comments", "")

    def graphql(self, query: str, variables: dict) -> dict:
        """data of a GraphQL answer; its errors raise."""
        req = urllib.request.Request(f"{self.base}/graphql", headers={
            "Accept": "application/vnd.github+json", "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json", "User-Agent": "ci-alert"}, method="POST",
            data=json.dumps({"query": query, "variables": variables}).encode("utf-8"))
        opener = urllib.request.build_opener(ds._NoRedirect)
        try:
            with opener.open(req, timeout=60) as resp:
                answer = json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            raise AlertError(f"GitHub GraphQL: HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AlertError(f"GitHub GraphQL: {exc}") from None
        if answer.get("errors"):
            raise AlertError("GitHub GraphQL: " + "; ".join(str(e.get("message") or e)
                                                            for e in answer["errors"] if isinstance(e, dict)))
        return answer.get("data") or {}

    def runs(self, params: dict, limit: int = 100) -> list:
        return self._paged(f"actions/workflows/{WORKFLOW}/runs", "workflow_runs", params, limit=limit)

    def open_issues(self, label: str) -> list:
        return [i for i in self._paged("issues", "", {"labels": label, "state": "open"}, limit=500)
                if "pull_request" not in i]

    def _send(self, method: str, path: str, body: Optional[dict]) -> dict:
        req = self._request(path)
        req.method = method
        req.data = json.dumps(body or {}).encode("utf-8")
        req.add_header("Content-Type", "application/json")
        opener = urllib.request.build_opener(ds._NoRedirect)
        try:
            with opener.open(req, timeout=60) as resp:
                text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise AlertError(f"GitHub API {method} {path}: HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise AlertError(f"GitHub API {method} {path}: {exc}") from None
        # GitHub's secondary limit on content writes: space them out.
        time.sleep(1)
        return json.loads(text) if text.strip() else {}

    def ensure_label(self, name: str, color: str, description: str) -> None:
        try:
            self._send("POST", "labels", {"name": name, "color": color, "description": description})
        except AlertError as exc:
            if "HTTP 422" not in str(exc):  # 422: it exists
                raise

    def create_issue(self, title: str, body: str, labels: list) -> dict:
        return self._send("POST", "issues", {"title": title, "body": body, "labels": labels})

    def comment(self, number: int, body: str) -> dict:
        return self._send("POST", f"issues/{int(number)}/comments", {"body": body})

    def add_labels(self, number: int, labels: list) -> dict:
        return self._send("POST", f"issues/{int(number)}/labels", {"labels": labels})

    def rerun_failed(self, run_id: int) -> dict:
        return self._send("POST", f"actions/runs/{int(run_id)}/rerun-failed-jobs", None)

    def dispatch_self(self, ref: str, run_id: int) -> dict:
        return self._send("POST", f"actions/workflows/{SELF_WORKFLOW}/dispatches",
                          {"ref": ref, "inputs": {"run": str(run_id), "dry-run": "false", "wait": "true"}})


# ── the run ──────────────────────────────────────────────────────────────────

def failed_step(job: dict) -> str:
    for step in job.get("steps") or []:
        if step.get("conclusion") == "failure":
            return str(step.get("name") or "")
    return ""


def outcomes(api, run_id: int) -> list:
    """Each failed job of the run, its failures read from its log."""
    out = []
    for job in api.jobs(str(run_id)):
        if job.get("conclusion") != "failure":
            continue
        notes = " ".join(str(a.get("message") or "") for a in api.check_annotations(int(job["id"])))
        text = api.job_log(int(job["id"]))
        name = job.get("name") or "?"
        infra = bool(INFRA_ANNOTATIONS.search(notes)) and not FAIL_LINE_ANY.search(text)
        failures = [] if infra else parse_log(name, text, failed_step(job))
        out.append(JobOutcome(name, int(job["id"]), job.get("html_url") or "", infra,
                              str(job.get("runner_name") or ""), failures, error_lines(text)))
    return out


def error_lines(text: str) -> list:
    """The log's ##[error] texts, but GENERIC_ERRORS."""
    out = []
    for raw in text.splitlines():
        m = ERROR_LINE.match(clean(raw))
        if m and not GENERIC_ERRORS.match(m["text"].strip()):
            out.append(m["text"].strip())
    return out


def restates_others(job: JobOutcome, failed: frozenset = frozenset({"ci-checks"})) -> bool:
    """Whether the job is summary failed only by its restatement of other
    jobs' failures (is_restatement; failed: the failed jobs' names): no error
    of its own (binaries changed by hand, PENDING binaries, devkit-stage)."""
    return (job.name == SUMMARY_JOB and not job.infra and bool(job.errors)
            and all(is_restatement(e, failed) for e in job.errors))


def drop_summary_restatements(jobs: list) -> list:
    """The failed jobs to report. summary fails whenever another job failed
    (its Gate and verdict and CI checks steps say so), so it counts when
    nothing else failed, or when it has an error of its own; then that
    error, not the restatement printed before it, names its failure. Used on
    every event: a push or the nightly runs CI checks too."""
    if not any(j.name != SUMMARY_JOB for j in jobs):
        return jobs
    failed = frozenset(j.name for j in jobs)
    kept = [j for j in jobs if not restates_others(j, failed)]
    for j in kept:
        own = [e for e in j.errors if not is_restatement(e, failed)]
        if j.name == SUMMARY_JOB and own and len(own) < len(j.errors):
            j.failures = [Failure(j.name, "job", f"its own check: {normalize(own[0])}", "", own[0][:300])]
    return kept


def parse_time(value: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


# build-and-test.yml's run-name for the weekly packaging run (a schedule run
# like the nightly, but it runs no product suite, so it says nothing about
# the code the nightly tests). test_package_plan.py checks the two agree.
WEEKLY_TITLE = "Build and Test (weekly packaging)"


def is_weekly(run: dict) -> bool:
    return run.get("event") == "schedule" and run.get("display_title") == WEEKLY_TITLE


def earlier(api, run: dict, params: dict) -> list:
    """Runs of main matching params that started before this one, newest
    first. Schedule runs are compared with their own kind: a nightly with
    nightlies, the weekly run with weekly runs."""
    created = parse_time(run.get("created_at", ""))
    out = []
    for r in api.runs({"branch": "main", **params}, limit=100):
        t = parse_time(r.get("created_at", ""))
        if r.get("event") == "schedule" and is_weekly(r) != is_weekly(run):
            continue
        if r.get("id") != run.get("id") and (created is None or (t is not None and t < created)):
            out.append(r)
    return out


def last_green(api, run: dict) -> Optional[dict]:
    """The newest successful run of main before this one: of the same
    event, else (the nightly has been red for long) of a push."""
    for event in dict.fromkeys([run.get("event"), "push"]):
        found = earlier(api, run, {"event": event, "status": "success"})
        if found:
            return found[0]
    return None


def merged_pull(api, sha: str) -> Optional[dict]:
    """The pull request that made a commit of main, if GitHub knows one."""
    for p in api.commit_pulls(sha):
        if p.get("merged_at"):
            return p
    return None


def merge_base(api, pull: dict, sha: str) -> Optional[dict]:
    """The commit of main the pull request landed on: the first parent
    that no longer belongs to it (one step for a merge commit or a squash,
    one per commit for a rebase merge)."""
    number = pull.get("number")
    current = sha
    for _ in range(MAX_WALK):
        try:
            parents = api.commit(current).get("parents") or []
        except ds.SwapError:
            return None
        if not parents:
            return None
        current = parents[0]["sha"]
        if not any(p.get("number") == number for p in api.commit_pulls(current)):
            try:
                return api.commit(current)
            except ds.SwapError:
                return None
    return None


def stale_base(api, pull: dict, sha: str) -> tuple[Optional[bool], str]:
    """Whether the pull request's last Build and Test run started before
    main got the commit it landed on: True (stale), False, or None (unknown)."""
    head = (pull.get("head") or {}).get("sha")
    if not head:
        return None, "the pull request's head is unknown"
    runs = [r for r in api.runs_for_sha(head) if r.get("event") == "pull_request"]
    if not runs:
        return None, f"no Build and Test pull_request run for its head {head[:7]}"
    runs.sort(key=lambda r: r.get("created_at") or "")
    last = runs[-1]
    base = merge_base(api, pull, sha)
    if not base:
        return None, "the commit it landed on could not be found"
    landed = parse_time(((base.get("commit") or {}).get("committer") or {}).get("date", ""))
    started = parse_time(last.get("created_at", ""))
    if landed is None or started is None:
        return None, "dates unknown"
    short = str(base.get("sha", ""))[:7]
    if landed > started:
        return True, (f"its last Build and Test run ({last.get('html_url')}) started {started:%Y-%m-%d %H:%M} UTC; "
                      f"main got {short}, which it landed on, at {landed:%Y-%m-%d %H:%M} UTC")
    return False, f"its last Build and Test run ({last.get('html_url')}) had main at {short} already"


def merged_since(api, base: str, head: str) -> list:
    """The pull request numbers in base..head, from the commit subjects."""
    try:
        commits = api.compare_commits(base, head)
    except ds.SwapError:
        return []
    return pulls_in(commits)


def pulls_in(commits: list) -> list:
    """The pull request numbers the commits' subjects name, in order."""
    numbers = []
    for c in commits:
        subject = ((c.get("commit") or {}).get("message") or "").split("\n", 1)[0]
        for m in PR_IN_MESSAGE.finditer(subject):
            n = int(m.group(1) or m.group(2))
            if n not in numbers:
                numbers.append(n)
    return numbers


# How many nightlies before this one a failed job's history is read in
# (job_history): the nightly that last ran it and the newest that passed it.
# The STX Halo's Test Windows HIPEP job runs its full tier every 7 days
# (Build and Test's HIPEP full-tier cadence, whose tests hold this to the
# largest full-every-days and 3 nights more), so a nightly that fails it may
# be the first to run it in a week, and the run's last green may be a
# nightly that left it out. (Its script is not named here: this file is in
# changes.py's build_closure, which takes in every script/ci file a member
# names.)
LAST_RAN_NIGHTLIES = 10
# The HIPEP jobs, one per machine kind: "Test Windows HIPEP (<kind>)". A
# nightly that lists another kind's job and not this one's left it out (the
# HIPEP full-tier cadence); a skipped matrix job is listed by its
# unexpanded name ("${{ matrix.id }}"), which names no kind.
HIPEP_JOB = "Test Windows HIPEP ("


@dataclass
class JobHistory:
    """A failed job of a nightly in the nightlies before it (job_history)."""
    last: Optional[dict] = None    # the newest that ran it to success or failure
    conclusion: str = ""           # its conclusion there
    states: list = field(default_factory=list)  # why each nightly newer than last did not run it
    green: Optional[dict] = None   # the newest that passed it
    read: int = 0                  # how many nightlies were read for it


def job_state(api, name: str, jobs: dict, check: bool) -> str:
    """The job's state in a nightly whose latest-attempt jobs, by name, are
    jobs: "success" or "failure" when it ran to an end; else why not: its
    conclusion or status (cancelled, skipped, in_progress), "lost its
    runner" for a failure whose annotations say so (INFRA_ANNOTATIONS, as
    the HIPEP full-tier cadence passes it over; read only when check), "HIPEP
    cadence" for a HIPEP kind left out while another kind's job ran, or
    "not listed"."""
    job = jobs.get(name)
    if not job:
        other = any(n.startswith(HIPEP_JOB) and n != name and "${{" not in n for n in jobs)
        return "HIPEP cadence" if name.startswith(HIPEP_JOB) and other else "not listed"
    state = str(job.get("conclusion") or job.get("status") or "not listed")
    if state == "failure" and check and job.get("id") is not None:
        notes = " ".join(str(a.get("message") or "") for a in api.check_annotations(int(job["id"]))
                         if isinstance(a, dict))
        if INFRA_ANNOTATIONS.search(notes):
            return "lost its runner"
    return state


def job_history(api, previous: list, names: list, green: Optional[dict]) -> tuple:
    """The history of a nightly's failed jobs (names) in the first
    LAST_RAN_NIGHTLIES of previous (earlier()'s nightlies before it, newest
    first), and the names the run's last green (green) passed. Each job's
    JobHistory: the nightly that last ran it, its state in each nightly in
    between, and the newest that passed it. The walk stops for a job once a
    nightly passed it, or once the previous nightly ran it and green passed
    it: the run's context holds for it then. Each run's jobs are read once.
    ({}, set()) when a run's jobs cannot be read: nothing is claimed."""
    seen: dict = {}

    def jobs_of(r: dict) -> dict:
        rid = str(r.get("id"))
        if rid not in seen:
            seen[rid] = {str(j.get("name") or ""): j for j in api.jobs(rid)}
        return seen[rid]

    out = {n: JobHistory() for n in dict.fromkeys(names)}
    if not out:
        return {}, set()
    try:
        at_green = jobs_of(green) if green else {}
        vouched = {n for n in out if (at_green.get(n) or {}).get("conclusion") == "success"}
        left = set(out)
        for i, r in enumerate(previous[:LAST_RAN_NIGHTLIES]):
            if not left:
                break
            jobs = jobs_of(r)
            for name in [n for n in out if n in left]:
                h = out[name]
                h.read += 1
                state = job_state(api, name, jobs, check=h.last is None)
                if h.last is None:
                    if state in ("success", "failure"):
                        h.last, h.conclusion = r, state
                    else:
                        h.states.append(state)
                if state == "success":
                    h.green = r
                    left.discard(name)
                elif i == 0 and h.last is not None and name in vouched:
                    left.discard(name)
    except ds.SwapError:
        return {}, set()
    return out, vouched


def job_context(api, ctx: "Context", job: str, h: JobHistory, vouched: bool) -> tuple:
    """A failed job's own context and the line its issue and comment get,
    from its JobHistory: (None, "") when the run's context holds for it
    (the previous nightly ran it and the run's last green passed it,
    vouched). Its green is the newest nightly that passed it, else the
    run's when that one passed it, else none: the run's last green may be a
    nightly that did not run it. When the previous nightly did not run it,
    its previous is the nightly that last ran it (the pull requests merged
    since that one) and the line says so, or says that none of them ran it."""
    if not h.states and vouched:
        return None, ""
    own = Context(ctx.run, ctx.pull, ctx.stale, ctx.stale_why, h.green or (ctx.green if vouched else None),
                  ctx.previous, ctx.since, job=job, job_read=h.read,
                  main_green=None if vouched or h.green else ctx.green)
    if not h.states:
        return own, ""
    if h.last is None:
        return own, (f"\n- {code(job)} ran in none of the {len(h.states)} nightlies before this one: the pull "
                     f"requests merged since the previous nightly may not be all those since it last ran")
    r = h.last
    sha = str(r.get("head_sha") or "")
    when = parse_time(r.get("created_at", ""))
    own.previous, own.since, own.ran = r, merged_since(api, sha, ctx.run.get("head_sha", "")), True
    # Failed there too, the failure may be older than that run.
    end = ": bisect from that run" if h.conclusion == "success" else "; it failed there too, so it may be older"
    return own, (f"\n- {code(job)} last ran in nightly {r.get('html_url')} (`{sha[:10]}`, "
                 f"{f'{when:%Y-%m-%d}' if when else r.get('created_at')}); the nightlies in between did not "
                 f"run it ({', '.join(dict.fromkeys(h.states))}){end}")


# ── issues ───────────────────────────────────────────────────────────────────

@dataclass
class Context:
    run: dict
    pull: Optional[dict] = None
    stale: Optional[bool] = None
    stale_why: str = ""
    green: Optional[dict] = None
    previous: Optional[dict] = None
    since: list = field(default_factory=list)
    # A failed job's own context (job_context): job names it, and green is
    # the newest of job_read nightlies that passed it (None: none did, and
    # main_green, the run's last green, did not run it); ran: previous is
    # the nightly that last ran it, not the previous nightly.
    job: str = ""
    job_read: int = 0
    main_green: Optional[dict] = None
    ran: bool = False


def job_green_line(ctx: Context) -> str:
    """A failed job's own context's last green (job_context)."""
    if ctx.green:
        return (f"- last green run of {code(ctx.job)}: {ctx.green.get('html_url')} "
                f"(`{(ctx.green.get('head_sha') or '')[:12]}`): bisect between it and this commit")
    line = f"- last green run of {code(ctx.job)}: none of the {ctx.job_read} nightlies before this one passed it"
    if ctx.main_green:
        line += (f"; the last green {ctx.main_green.get('event')} run of main "
                 f"({ctx.main_green.get('html_url')}) did not run it")
    return line


def describe(ctx: Context) -> str:
    run = ctx.run
    sha = run.get("head_sha", "")
    subject = ((run.get("head_commit") or {}).get("message") or "").split("\n", 1)[0]
    lines = [f"- run: {run.get('html_url')} ({run.get('event')}, attempt {run.get('run_attempt', 1)})",
             f"- commit: `{sha[:12]}` {code(subject)}".rstrip()]
    if ctx.pull:
        author = (ctx.pull.get("user") or {}).get("login", "?")
        lines.append(f"- merged pull request: #{ctx.pull.get('number')} {code(ctx.pull.get('title', ''))} "
                     f"by {code(author)}")
        if ctx.stale is True:
            lines.append(f"- **stale base**: {ctx.stale_why}. Its green run did not test this tree; "
                         f"the failure may come from what main got in between.")
        elif ctx.stale is False:
            lines.append(f"- base: {ctx.stale_why}")
        elif ctx.stale_why:
            lines.append(f"- base: unknown ({ctx.stale_why})")
    if ctx.job:
        lines.append(job_green_line(ctx))
    elif ctx.green:
        lines.append(f"- last green {ctx.green.get('event')} run of main: {ctx.green.get('html_url')} "
                     f"(`{(ctx.green.get('head_sha') or '')[:12]}`): bisect between it and this commit")
    else:
        lines.append("- last green run of main: none in the last 100")
    if ctx.previous:
        shown = ", ".join(f"#{n}" for n in ctx.since[:30]) or "none"
        more = f" and {len(ctx.since) - 30} more" if len(ctx.since) > 30 else ""
        kind = "weekly run" if is_weekly(run) else "nightly"
        since = (f"since the nightly that last ran {code(ctx.job)}" if ctx.ran
                 else f"since the previous {kind}")
        lines.append(f"- pull requests merged {since} ({ctx.previous.get('html_url')}): {shown}{more}")
    return "\n".join(lines)


def failure_table(failures: list) -> str:
    rows = ["| Job | Case | Model | Detail |", "|---|---|---|---|"]
    for f in failures[:MAX_CASES]:
        rows.append(f"| {f.job} | {code(f'{f.suite}/{f.case}', 120)} | {code(f.model, 60)} "
                    f"| {code(f.detail).replace('|', '¦')} |")
    if len(failures) > MAX_CASES:
        rows.append(f"| | {len(failures) - MAX_CASES} more | | |")
    return "\n".join(rows)


def error_markers(failures: list) -> str:
    """ERROR_MARKER of each distinct error key of the failures."""
    return "".join(ERROR_MARKER.format(sig_id(e)) for e in dict.fromkeys(f.error for f in failures))


def issue_errors(issue: dict) -> set:
    """The error keys (as sig_id) an open ci-failure issue was opened with:
    its ERROR_MARKERs, or, in an issue opened before they were written, the
    error keys of the details in its failure table."""
    body = str(issue.get("body") or "")
    found = set(ERROR_MARKER_RE.findall(body))
    if found:
        return found
    for row in body.splitlines():
        cells = row.split("|")
        if len(cells) == 6 and cells[1].strip() not in ("", "Job", "---"):
            found.add(sig_id(error_key(cells[4].strip().strip("`").replace("¦", "|"))))
    return found


def issue_body(sig: str, failures: list, ctx: Context, extra: str = "") -> str:
    body = (f"{MARKER.format(sig_id(sig))}{error_markers(failures)}\n"
            f"Build and Test failed on main with {code(sig, 250)}.\n\n"
            f"{describe(ctx)}{extra}\n\n{failure_table(failures)}\n\n"
            f"Opened by `.github/workflows/ci-alert.yml`. Later occurrences are added as comments. "
            f"Close this issue once the fix is on main. If the failure is known and someone owns it, "
            f"an entry in `.github/script/npu_test/known_failures.json` turns it into a warning "
            f"until the entry expires.")
    return body[:MAX_BODY]


def comment_body(failures: list, ctx: Context, extra: str = "") -> str:
    return f"Again:\n\n{describe(ctx)}{extra}\n\n{failure_table(failures)}"[:MAX_BODY]


# Where a body names an issue this run may open: its number is known only
# once apply() has opened it, and fill_refs() puts it in then.
ISSUE_REF = "<!-- ci-alert-ref:{} -->"
ISSUE_REF_RE = re.compile(r"<!-- ci-alert-ref:([0-9a-f]{16}) -->")


def fill_refs(body: str, numbers: dict) -> str:
    """body with each ISSUE_REF made the number of the issue opened for it."""
    ids = {sig_id(sig): n for sig, n in numbers.items() if n}
    return ISSUE_REF_RE.sub(lambda m: f"#{ids[m.group(1)]}" if m.group(1) in ids else "a new issue",
                            body)


def preceded_line(job: str, before: Optional[str], open_by_id: dict) -> str:
    """What failed in the job just before a cascade began: often its cause
    (a model that broke the device), with an issue of its own."""
    if before is None:
        return f"\n- preceded by: nothing; it is the first failure of {code(job)}"
    existing = open_by_id.get(sig_id(before))
    ref = f"#{existing['number']}" if existing else ISSUE_REF.format(sig_id(before))
    return (f"\n- preceded by {code(before, 250)} ({ref}), the last other failure of {code(job)} "
            f"before this cascade: the cascade may have started there")


@dataclass
class Plan:
    """What alert() would write: kept apart so --dry-run and the tests see it."""
    rerun: bool = False
    labels: list = field(default_factory=list)
    issues: list = field(default_factory=list)      # (signature, title, body, labels)
    comments: list = field(default_factory=list)    # (number, body)
    add_labels: list = field(default_factory=list)  # (number, labels)
    pull_note: Optional[tuple] = None              # (number, [(signature, issue or None)], intro, outro)
    notes: list = field(default_factory=list)
    aliases: dict = field(default_factory=dict)    # signature: older signatures of its issue
    queue_note: Optional[tuple] = None             # (pull request removed from the queue, comment)
    requeue: Optional[tuple] = None                # (that pull request, its head): add it to the queue again
    bypass: str = ""                               # this push's entry in the bypass issue


def check_run(run: dict, repo: str) -> str:
    """Why this run is not one to report, or ""."""
    if run.get("event") == "merge_group":
        if not QUEUE_REF.match(str(run.get("head_branch") or "")):
            return f"the merge_group run is of {run.get('head_branch')!r}, no queue entry of main"
        if ((run.get("head_repository") or {}).get("full_name") or repo) != repo:
            return "the run is of another repository"
        return ""
    if run.get("head_branch") != "main":
        return f"the run is of {run.get('head_branch')!r}, not main"
    if run.get("event") not in ("push", "schedule"):
        return f"the run is a {run.get('event')} run, not a push or the nightly"
    if ((run.get("head_repository") or {}).get("full_name") or repo) != repo:
        return "the run is of another repository"
    return ""


def plan_alert(api, run_id: int, repo: str = "") -> Plan:
    plan = Plan()
    run = api.run(str(run_id))
    repo = repo or ((run.get("repository") or {}).get("full_name") or "")
    why = check_run(run, repo)
    if why:
        plan.notes.append(f"run {run_id}: {why}: nothing to report")
        return plan
    if run.get("status") != "completed":
        plan.notes.append(f"run {run_id} is {run.get('status')}: nothing to report yet")
        return plan
    # Whatever the push's run concluded: once main requires the queue, every
    # push to main should be a queue merge.
    if run.get("event") == "push" and int(run.get("run_attempt") or 1) == 1:
        check_bypass(api, plan, run, run_id)
    if run.get("conclusion") != "failure":
        plan.notes.append(f"run {run_id} concluded {run.get('conclusion')}: nothing to report")
        return plan
    if run.get("event") == "merge_group":
        return plan_queue(api, plan, run, run_id, repo)
    jobs = drop_summary_restatements(outcomes(api, run_id))
    if not jobs:
        plan.notes.append(f"run {run_id} failed with no failed job (cancelled or a startup failure)")
        return plan
    real = [j for j in jobs if not j.infra]
    infra = [j for j in jobs if j.infra]
    first = int(run.get("run_attempt") or 1) == 1
    for j in infra:
        plan.notes.append(f"infra: {j.name} ({j.url}) lost its runner {j.runner}".rstrip())
    if not real and first:
        plan.rerun = True
        plan.notes.append("every failure is infra: re-running the failed jobs once")
        return plan
    if not first:
        # A runner lost again on the re-run: worth an issue per runner.
        for j in infra:
            j.failures = [Failure(j.name, "infra", f"runner {j.runner or '?'} lost contact", "",
                                  f"{j.name}: the runner lost communication with GitHub on attempt "
                                  f"{run.get('run_attempt')}")]
            real.append(j)

    ctx = Context(run)
    sha = run.get("head_sha", "")
    if run.get("event") == "push":
        ctx.pull = merged_pull(api, sha)
        if ctx.pull:
            ctx.stale, ctx.stale_why = stale_base(api, ctx.pull, sha)
    ctx.green = last_green(api, run)
    # A failed job the run's context does not tell of (job_history: the
    # previous nightly did not run it, or the run's last green did not pass
    # it): its own context, and the line its issue and comment get.
    job_ctx: dict = {}
    job_line: dict = {}
    if run.get("event") == "schedule":
        previous = earlier(api, run, {"event": "schedule"})
        if previous:
            ctx.previous = previous[0]
            ctx.since = merged_since(api, ctx.previous.get("head_sha", ""), sha)
            if not is_weekly(run):
                history, vouched = job_history(api, previous, [j.name for j in real if not j.infra], ctx.green)
                for name, h in history.items():
                    own, line = job_context(api, ctx, name, h, name in vouched)
                    if own:
                        job_ctx[name] = own
                    if line:
                        job_line[name] = line

    def job_extra(jobs: list) -> tuple:
        """The context of a signature's failures in jobs, and its lines: one
        failed job's own context; several jobs keep the run's, with each
        such job's line and its own last green."""
        if len(jobs) == 1:
            return job_ctx.get(jobs[0], ctx), job_line.get(jobs[0], "")
        return ctx, "".join(job_line.get(j, "") + (f"\n{job_green_line(job_ctx[j])}" if j in job_ctx else "")
                            for j in jobs)

    # A cascade is one in a job that reaches CASCADE_MODELS models; a job
    # with fewer models failing the same way joins it (the same cascade on
    # Linux and Windows is one issue even when one of them ran few models).
    cascades = set().union(*(cascade_keys(j.failures) for j in real))
    groups: dict[str, list] = {}
    preceded: dict[str, tuple] = {}  # cascade signature: (job, last other failure's signature)
    for j in real:
        before = None
        for f in j.failures:
            key = cascade_key(f)
            if key not in cascades:
                sig = before = signature(f)
            else:
                sig = f"cascade: {key}"
                if sig not in groups:
                    preceded[sig] = (j.name, before)
                legacy = legacy_error_key(f.detail)
                if legacy:
                    plan.aliases.setdefault(sig, [])
                    if f"cascade: {legacy}" not in plan.aliases[sig]:
                        plan.aliases[sig].append(f"cascade: {legacy}")
            groups.setdefault(sig, []).append(f)

    open_by_id = {}
    for issue in api.open_issues(LABEL):
        m = MARKER_RE.search(issue.get("body") or "")
        if m:
            open_by_id[m.group(1)] = issue

    plan.labels = [(LABEL, LABEL_COLOR, "A Build and Test failure on main (ci-alert)")] + list(CATEGORY_LABELS.values())
    touched, overflow = [], []
    for sig, failures in groups.items():
        existing = find_open(open_by_id, sig, plan.aliases)
        extra = preceded_line(*preceded[sig], open_by_id) if sig in preceded else ""
        own, lines = job_extra(list(dict.fromkeys(f.job for f in failures)))
        extra += lines
        if existing:
            plan.comments.append((int(existing["number"]), comment_body(failures, own, extra)))
            plan.add_labels.append((int(existing["number"]), [CATEGORY_LABELS["recurring"][0]]))
            touched.append((sig, int(existing["number"])))
            continue
        if len(plan.issues) >= MAX_NEW_ISSUES:
            overflow.append((sig, failures))
            continue
        cat = "infra" if sig.startswith("infra: ") else ("stale-base" if ctx.stale else "new")
        plan.issues.append((sig, f"CI failure on main: {sig}"[:250], issue_body(sig, failures, own, extra),
                            [LABEL, CATEGORY_LABELS[cat][0]]))
        touched.append((sig, None))
    if overflow:
        sig = f"run {run_id}: {len(overflow)} more failures"
        rest = [f for _, fs in overflow for f in fs]
        own, lines = job_extra(list(dict.fromkeys(f.job for f in rest)))
        plan.issues.append((sig, f"CI failure on main: {len(overflow)} more failures in run {run_id}",
                            f"{MARKER.format(sig_id(sig))}\nMore than {MAX_NEW_ISSUES} new failures in one run; "
                            f"the rest, in one issue:\n\n{describe(own)}{lines}\n\n{failure_table(rest)}"[:MAX_BODY],
                            [LABEL, CATEGORY_LABELS["new"][0]]))
        touched.append((sig, None))
    # A cascade already open still gets the note: it takes in any case of
    # its suite that fails with its error, and a later, unrelated cause
    # that ends in the same error would otherwise never reach its pull
    # request.
    if ctx.pull and any(existing is None or sig.startswith("cascade: ") for sig, existing in touched):
        stale = (f"\n\nIts last Build and Test run did not include main's latest commits "
                 f"({ctx.stale_why}), so the failure may come from the combination." if ctx.stale else "")
        plan.pull_note = (int(ctx.pull["number"]), touched,
                          f"Build and Test failed on main after this pull request was merged "
                          f"({run.get('html_url')}):",
                          f"{stale}\n\nIf this pull request did not cause a failure, say so in its issue.")
    return plan


# ── the merge queue ──────────────────────────────────────────────────────────

def plan_queue(api, plan: Plan, run: dict, run_id: int, repo: str = "") -> Plan:
    """A failed merge_group run: the queue removes its entry's pull request.
    Nothing is said on a pull request merged since, or one the queue has
    rebuilt (in the queue with another queue commit: an entry ahead failed
    and this run tested a group that no longer exists). Otherwise the
    comment names the group (the main commit it starts from and the pull
    requests ahead of it), the run and its failures, each marked when an
    open ci-failure issue already tracks it on main. No ci-failure issue is
    opened and the run is not re-run (the entry's ref is gone once the
    queue removes it): the failure never reached main. A pull request of
    this repository whose run only lost runners, or whose every failure is
    open on main already, goes back into the queue once per head. A fork's
    is told to come through a branch of this repository instead (FORK_VERDICT):
    Build and Test fails every fork's entry, whatever it changes."""
    m = QUEUE_REF.match(str(run.get("head_branch") or ""))
    entry, head = int(m["pr"]), str(run.get("head_sha") or "")
    state = queue_state(api, repo, entry)
    if state is not None and state.get("merged"):
        plan.notes.append(f"merge_group run {run_id} of #{entry} failed; #{entry} is merged since: "
                          "nothing to say on it")
        return plan
    queued = str((((state or {}).get("mergeQueueEntry") or {}).get("headCommit") or {}).get("oid") or "")
    if state is not None and state.get("isInMergeQueue") and queued != head:
        plan.notes.append(f"merge_group run {run_id} of #{entry} failed, but #{entry} is in the queue again "
                          f"at {queued[:12] or 'a commit not built yet'}: this run is superseded, nothing to say")
        return plan
    base, ahead = queue_group(api, entry, head)
    jobs = drop_summary_restatements(outcomes(api, run_id))
    open_by_id = {}
    for issue in api.open_issues(LABEL):
        found = MARKER_RE.search(issue.get("body") or "")
        if found:
            open_by_id[found.group(1)] = issue
    group = ", ".join(f"#{n}" for n in ahead)
    lines = [f"- run: {run.get('html_url')} (attempt {run.get('run_attempt', 1)})",
             "- merge group: " + (f"main at `{base[:12]}`" if base else "main")
             + (f", then {group} ahead of it" if group else "")
             + f", then this pull request (`{head[:12]}`)"]
    plan.notes.append(f"merge_group run {run_id} of #{entry} failed"
                      + (f"; ahead of it: {group}" if group else ""))
    if state is None:
        plan.notes.append(f"#{entry}'s merge queue state could not be read: no retry")
    infra = [j for j in jobs if j.infra]
    real = [f for j in jobs if not j.infra for f in j.failures]

    def open_on_main(f: Failure) -> Optional[dict]:
        """The open issue of the failure: one of its case (or job) with the
        same error key, or a cascade of its suite and error. An issue
        opened before ERROR_MARKERs has only its table's cells, cut to
        200 characters (code): the key of f's cell matches it too."""
        issue = open_by_id.get(sig_id(signature(f)))
        if issue:
            errors = issue_errors(issue)
            if sig_id(f.error) in errors:
                return issue
            if (not ERROR_MARKER_RE.search(str(issue.get("body") or ""))
                    and sig_id(error_key(code(f.detail).strip("`"))) in errors):
                return issue
        cascade = cascade_key(f)
        return open_by_id.get(sig_id(f"cascade: {cascade}")) if cascade else None

    known = []
    for f in real:
        issue = open_on_main(f)
        if issue and int(issue["number"]) not in known:
            known.append(int(issue["number"]))
    for j in infra:
        lines.append(f"- infra: {code(j.name)} lost its runner {code(j.runner or '?')} ({j.url})")
    all_known = bool(known) and all(open_on_main(f) for f in real)
    retry, why_not = retry_head(api, state, entry, run) if jobs and (not real or all_known) else ("", "")
    if why_not:
        plan.notes.append(f"#{entry} is not added to the queue again: {why_not}")
    again = (" CI alert adds it to the queue again (once for this head); if it is not back in the queue "
             "soon, add it by hand." if retry else " Add it to the queue again.")
    if retry:
        plan.requeue = (entry, retry)
    if state is not None and state.get("isCrossRepository"):
        verdict = FORK_VERDICT
    elif not jobs:
        verdict = "It failed with no failed job (cancelled or a startup failure): add it to the queue again."
    elif not real:
        verdict = "Only runners were lost: nothing in this pull request failed." + again
    elif all_known:
        verdict = (f"Every failure is open on main already ({', '.join(f'#{n}' for n in known)}): likely not this "
                   f"pull request's." + (again + " If it fails the same way, wait for main's fix or say so in "
                                         "the issue." if retry else
                                         " Add it to the queue again once main is fixed, or say so in the issue."))
    else:
        verdict = ("Fix the failure and add the pull request to the queue again"
                   + (f"; some failures are open on main already ({', '.join(f'#{n}' for n in known)})"
                      if known else "")
                   + (f". A failure caused by a pull request ahead of it in the group fails that entry's run "
                      f"first and removes it too" if group else "") + ".")
    intro = "Build and Test failed on this pull request's merge queue entry, so the queue removed it."
    marker = QUEUE_MARKER + (f"\n{QUEUE_RETRY.format(retry)}" if plan.requeue else "")
    body = (f"{marker}\n{intro}\n\n" + "\n".join(lines) + f"\n\n{verdict}"
            + (f"\n\n{failure_table(real)}" if real else ""))
    plan.queue_note = (entry, body[:MAX_BODY])
    return plan


def queue_state(api, repo: str, number: int) -> Optional[dict]:
    """The pull request's state, merge and queue entry (QUEUE_STATE), or None
    when it cannot be read."""
    if "/" not in repo:
        return None
    owner, name = repo.split("/", 1)
    try:
        pull = ((api.graphql(QUEUE_STATE, {"owner": owner, "name": name, "number": int(number)})
                 .get("repository") or {}).get("pullRequest"))
    except (ds.SwapError, AlertError):
        return None
    return pull if isinstance(pull, dict) else None


def queue_group(api, entry: int, head: str) -> tuple[str, list]:
    """The main commit a queue entry's group starts from, and the pull
    requests ahead of it: compare main...<the entry's queue commit>, whose
    commits are the queue commits not on main. The ref's suffix is no help:
    it is the commit the entry is built on, the queue commit of the entry
    ahead when there is one. An entry ahead that merged since is on main
    and not named (it passed)."""
    try:
        compared = api.compare("main", head)
    except (ds.SwapError, AlertError):
        return "", []
    base = str((compared.get("merge_base_commit") or {}).get("sha") or "")
    return base, [n for n in pulls_in(compared.get("commits") or []) if n != entry]


def retry_head(api, state: Optional[dict], entry: int, run: dict) -> tuple[str, str]:
    """(head, "") when the pull request may go back into the queue at its
    head, else ("", why not): open, of this repository (Build and Test's
    npu-gate fails every fork's entry, so a maintainer takes a fork's
    change through a branch here), its head still the one the queue had,
    not added again for this head before.

    The head the queue had: a squash queue commit does not name it, so it
    is the pull request's head when the failed run started. Every push to
    a pull request starts a pull_request run of Build and Test on its new
    head, so the current head is that one when its latest pull_request run
    started before the merge_group run; one that started after it (a push
    since, or a push back to an older head) means the head moved, and
    nothing goes back into the queue. Run times are whole seconds, so one
    that started in the same second counts as after it. Anything
    unreadable: no retry."""
    if state is None:
        return "", "its state could not be read"
    head = str(state.get("headRefOid") or "")
    if state.get("state") != "OPEN":
        return "", f"it is {str(state.get('state')).lower()}"
    if state.get("isCrossRepository"):
        return "", "it is a fork's"
    if not ds.SHA1.match(head):
        return "", "its head is unknown"
    try:
        pushed = [parse_time(str(r.get("created_at") or "")) for r in api.runs_for_sha(head)
                  if r.get("event") == "pull_request" and r.get("head_sha") == head]
    except (ds.SwapError, AlertError) as exc:
        return "", f"its head's runs could not be read ({exc})"
    started = parse_time(str(run.get("created_at") or ""))
    latest = max((t for t in pushed if t), default=None)
    if started is None or latest is None:
        return "", f"whether its head {head[:12]} is the one the queue had is unknown (no pull_request run on it)"
    if latest >= started:
        return "", f"its head moved to {head[:12]} since the run: the queue tested an earlier head"
    try:
        comments = api.issue_comments(entry)
    except (ds.SwapError, AlertError) as exc:
        return "", f"its comments could not be read ({exc})"
    if any(QUEUE_RETRY.format(head) in str((c or {}).get("body") or "") for c in comments):
        return "", f"it went back into the queue at {head[:12]} once already"
    return head, ""


def queue_required(api, branch: str, attempts: int = 3, wait: float = 5.0) -> bool:
    """Whether an active ruleset requires a merge queue on branch (as
    the auto-swap bot's merge-mode decides). The rules are read up to attempts
    times; the last failure raises."""
    for attempt in range(1, attempts + 1):
        try:
            rules = api.branch_rules(branch)
            break
        except (ds.SwapError, AlertError):
            if attempt >= attempts:
                raise
            time.sleep(wait)
    return any(isinstance(r, dict) and r.get("type") == "merge_queue" for r in rules or [])


def check_bypass(api, plan: Plan, run: dict, run_id: int) -> None:
    """plan.bypass for a push to main that is not queue-tested, once
    main's active rules require the merge queue. A failed lookup is a
    note: the run's failures are still reported."""
    try:
        if not queue_required(api, "main"):
            plan.notes.append(f"run {run_id}: main requires no merge queue: no bypass check")
            return
        plan.bypass = bypass_entry(api, run)
    except (ds.SwapError, AlertError) as exc:
        plan.notes.append(f"run {run_id}: the bypass check failed ({exc}): check this push by hand")
        return
    if not plan.bypass:
        plan.notes.append(f"run {run_id}: {str(run.get('head_sha'))[:12]} came through the merge queue")


def queue_tested(api, sha: str) -> bool:
    """The one rule for "came through the merge queue", which Build and
    Test's "Merge queue provenance" step applies too: a push SHA is
    queue-tested iff a merge_group run of Build and Test has exactly that
    head SHA and its summary job (the required check) concluded success.
    Not the whole run's conclusion, not a run of the same tree, not any
    conclusion. A lookup that fails raises."""
    for r in api.runs({"event": "merge_group", "head_sha": sha}, limit=100):
        if not sha or r.get("head_sha") != sha:
            continue
        if any(j.get("name") == SUMMARY_JOB and j.get("conclusion") == "success"
               for j in api.jobs(str(r.get("id")))):
            return True
    return False


def bypass_entry(api, run: dict) -> str:
    """"" when the push's commit is queue-tested (queue_tested), else the
    push's entry for the bypass issue."""
    sha = str(run.get("head_sha") or "")
    if queue_tested(api, sha):
        return ""
    commit = run.get("head_commit") or {}
    subject = str(commit.get("message") or "").split("\n", 1)[0]
    author = (commit.get("author") or {}).get("name") or "?"
    pusher = (run.get("actor") or {}).get("login") or "?"
    lines = [f"- commit: `{sha[:12]}` {code(subject)}".rstrip(),
             f"- author: {code(author)}, pushed by {code(pusher)}",
             f"- run: {run.get('html_url')}"]
    pull = merged_pull(api, sha)
    if pull:
        lines.append(f"- pull request: #{pull.get('number')} {code(pull.get('title', ''))}, merged outside the "
                     f"queue (a bypass actor's merge)")
    lines.append("- no merge_group run of Build and Test with this commit as its head has a summary job "
                 "that concluded success")
    return "\n".join(lines)


def bypass_issue_body(entry: str) -> str:
    steps = "\n".join(f"{n}. {step}" for n, step in enumerate(BYPASS_STEPS, 1))
    return (f"{BYPASS_MARKER}\nMain requires the merge queue, so every push to main should be a queue "
            f"merge. This push was not, so its tree was not tested as a merge group before it landed:\n\n"
            f"{entry}\n\nOpened by `.github/workflows/ci-alert.yml`; later bypasses are added as comments. "
            f"For each push here:\n\n{steps}")[:MAX_BODY]


def pull_note_text(note: tuple, numbers: dict) -> str:
    _, touched, intro, outro = note
    lines = []
    for sig, existing in touched:
        number = existing or numbers.get(sig)
        where = f"#{number}" if number else "a new issue"
        seen = ""
        if existing:
            seen = (" (open already; a cascade takes in any case with this error, so this may be a new cause)"
                    if sig.startswith("cascade: ") else " (seen before)")
        lines.append(f"- {code(sig, 250)}: {where}{seen}")
    return f"{intro}\n\n" + "\n".join(lines) + outro


def find_open(open_by_id: dict, sig: str, aliases: dict) -> Optional[dict]:
    """The open issue of a signature, or of an older signature it had."""
    for s in [sig] + list(aliases.get(sig, ())):
        if sig_id(s) in open_by_id:
            return open_by_id[sig_id(s)]
    return None


def apply(api, plan: Plan, run_id: int, dispatch_ref: str = "") -> None:
    if plan.rerun:
        api.rerun_failed(run_id)
        if dispatch_ref:
            api.dispatch_self(dispatch_ref, run_id)
    if plan.issues or plan.comments or plan.pull_note:
        for name, color, description in plan.labels:
            api.ensure_label(name, color, description)
    numbers = {}
    if plan.issues:
        # Another alert may have opened one since the plan was made.
        now_open = {m.group(1): i for i in api.open_issues(LABEL)
                    for m in [MARKER_RE.search(i.get("body") or "")] if m}
    for sig, title, body, labels in plan.issues:
        body = fill_refs(body, numbers)
        again = find_open(now_open, sig, plan.aliases)
        if again:
            api.comment(int(again["number"]), "Again (reported by another alert at the same time):\n\n" + body)
            numbers[sig] = again["number"]
            continue
        issue = api.create_issue(title, body, labels)
        numbers[sig] = issue.get("number")
        print(f"ci-alert: opened #{issue.get('number')} {title}")
    for number, labels in plan.add_labels:
        api.add_labels(number, labels)
    for number, body in plan.comments:
        api.comment(number, fill_refs(body, numbers))
    if plan.pull_note:
        api.comment(plan.pull_note[0], pull_note_text(plan.pull_note, numbers))
    if plan.queue_note:
        api.comment(*plan.queue_note)
    if plan.bypass:
        # One issue for every bypass: the open one gets a comment.
        api.ensure_label(*BYPASS_LABEL)
        found = [i for i in api.open_issues(BYPASS_LABEL[0]) if BYPASS_MARKER in (i.get("body") or "")]
        if found:
            api.comment(int(min(found, key=lambda i: int(i["number"]))["number"]), "Again:\n\n" + plan.bypass)
        else:
            issue = api.create_issue(BYPASS_TITLE, bypass_issue_body(plan.bypass), [BYPASS_LABEL[0]])
            print(f"ci-alert: opened #{issue.get('number')} {BYPASS_TITLE}")


def render(plan: Plan) -> str:
    out = [f"note: {n}" for n in plan.notes]
    if plan.rerun:
        out.append("would re-run the failed jobs, then report the re-run")
    for _, title, body, labels in plan.issues:
        out.append(f"would open issue [{', '.join(labels)}] {title}\n{fill_refs(body, {})}\n")
    for number, body in plan.comments:
        out.append(f"would comment on #{number}:\n{fill_refs(body, {})}\n")
    for number, labels in plan.add_labels:
        out.append(f"would label #{number}: {', '.join(labels)}")
    if plan.pull_note:
        out.append(f"would comment on pull request #{plan.pull_note[0]}:\n{pull_note_text(plan.pull_note, {})}")
    if plan.queue_note:
        out.append(f"would comment on pull request #{plan.queue_note[0]}:\n{plan.queue_note[1]}")
    if plan.requeue:
        out.append(f"would add #{plan.requeue[0]} at {plan.requeue[1]} to the merge queue again "
                   f"(ci-alert.yml's requeue job)")
    if plan.bypass:
        out.append(f"would open or comment on the issue \"{BYPASS_TITLE}\":\n{plan.bypass}")
    return "\n".join(out)


def wait_for(api, run_id: int, minutes: float) -> None:
    """Until the run (a re-run of its failed jobs) has completed."""
    deadline = time.monotonic() + minutes * 60
    while time.monotonic() < deadline:
        run = api.run(str(run_id))
        if run.get("status") == "completed":
            return
        print(f"ci-alert: run {run_id} attempt {run.get('run_attempt')} is {run.get('status')}; waiting",
              flush=True)
        time.sleep(120)
    raise AlertError(f"run {run_id} did not complete within {minutes} minutes")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--run", required=True, type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wait", type=float, default=0, help="minutes to wait for the run to complete first")
    ap.add_argument("--dispatch-ref", default="", help="re-dispatch ci-alert.yml on this ref after a re-run")
    ap.add_argument("--github-output", action="store_true",
                    help="write requeue_pr and requeue_head to $GITHUB_OUTPUT (ci-alert.yml's requeue job)")
    args = ap.parse_args(argv)
    if not REPO.match(args.repo):
        print(f"ci_alert: bad --repo {args.repo!r}", file=sys.stderr)
        return 2
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if not token:
        print("ci_alert: set GH_TOKEN", file=sys.stderr)
        return 2
    api = Api(args.repo, token)
    try:
        if args.wait:
            wait_for(api, args.run, args.wait)
        plan = plan_alert(api, args.run, args.repo)
        print(render(plan))
        if not args.dry_run:
            apply(api, plan, args.run, args.dispatch_ref)
            if plan.requeue and args.github_output and os.environ.get("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
                    fh.write(f"requeue_pr={int(plan.requeue[0])}\nrequeue_head={plan.requeue[1]}\n")
    except (ds.SwapError, AlertError) as exc:
        print(f"ci_alert: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
