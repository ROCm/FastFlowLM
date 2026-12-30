#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The carried push: a push to main that bypassed the merge queue skips each
Windows NPU test job its pull request's last NPU run passed on the tree it
pushes (judge); the merge queue carry, its rules on a merge queue entry
(judge --event merge_group); the nightly net, which puts first on Windows
what such pushes and the Windows pressure skip of the pr tier left
untested there (nightly); summary's notice of a carried push (notice); and
whether a push the merge queue tested merged a pull request with a Test
models line (pinned), whose push then runs the Linux NPU test jobs.

    push_carry.py judge   --repository <owner/name> --sha <sha> --before <sha>
                          [--run-attempt <n>] [--repo-root <dir>] [--suites <s>] [--hrx-suites <s>]
                          [--source <true|false>] [--hipep <true|false>] [--hipep-machines <json>]
                          [--new-models <m,m>] [--report <file>] [--summary <file>] [--github-output]
    push_carry.py judge   --event merge_group --repository <owner/name> --sha <sha> --base <sha>
                          --queue-ref <ref> --run-id <id> [--run-attempt <n>] [--repo-root <dir>]
                          [--scope-report <file>] [--hipep-machines <json>] [--msi <true|false>]
                          [--source <true|false>] [--report <file>] [--summary <file>] [--github-output]
    push_carry.py nightly --repository <owner/name> --run-id <id> [--summary <file>] [--github-output]
    push_carry.py notice  --reports <dir> --sha <sha> --anchor <run id> --pr <n> [--xrt true]
                          [--hrx true] [--hipep true] [--source true] [--repository <owner/name>]
                          [--summary <file>]
    push_carry.py pinned  --repository <owner/name> --sha <sha> --before <sha> [--mq-run <id>]
                          [--repo-root <dir>] [--report <file>] [--summary <file>] [--github-output]

Why: every pull request of 12-21..12-28 merged around the merge queue (a
bypass), and each push then ran the whole pr tier again on Windows, on the
bytes its pull request's run had just tested: 21 of the 31 code pushes
held exactly that tree but for the verified dev-kit swap and documentation,
and their Windows jobs took 2222.7 Windows NPU-minutes in 7.25 days, while
one Windows runner served every Windows job. The one bug only such a pass
caught (#1657: core api cases of lfm2.5-tk:1.2b and lfm2:1.2b on Windows
XRT, models the pull request's run left out) is what the nightly net is
for. Linux keeps the whole pr tier on every push: it caught #1696 and
#1709 there.

judge (Build and Test's changes job, its "Carried push" step: a push to
main whose "Merge queue provenance" found no merge_group run of it while
main requires the queue, a bypass, and not one where the API could not
tell, that builds and tests something (detect run); CI_PUSH_WIN_CARRY not
"off"). The step runs main's copy before the push (git archive of
event.before's .github/script/ci), never the pushed one: a pull request
that changes this file does not judge its own push. Nothing is carried
unless all of these hold, read from git (the changes job's clone: the
whole history, blob:none) and the GitHub API (the job's token: actions:
read, pull-requests: read):
  - the run's first attempt: Re-run all jobs asks for every test again, as
    carry_verdict.py's rule has it;
  - one commit: GITHUB_SHA's only parent is event.before;
  - its pull request (find_pull): GET commits/<sha>/pulls names exactly
    one merged pull request of this repository into main whose
    merge_commit_sha is the push; when it names none, the last "(#N)" of
    the commit's subject must name one that passes the same check (5 of
    67 squash titles in a week carried an earlier "(#N)": another pull
    request's, or the issue it fixes, "... (#1724) (#1725)");
  - its head is a branch of this repository: a fork's pull request keeps
    every Windows job (a fork cannot use the queue, so its push is its only
    test on main);
  - the anchor (find_anchor): the pull request's newest pull_request run of
    Build and Test that ran an NPU test job (NPU_TEST_JOB, a runner took
    it), judged on its latest attempt, at most MAX_AGE old (carry_verdict's
    7 days), of a branch of this repository, its head a commit of the pull
    request's head, its called workflows loaded from refs/pull/<n>/merge:
    every NPU test job it ran passed, and its summary passed or failed at
    PENDING_STEP alone (the swap was pending, as it is before every swap).
    A newer run that ran none and passed (a verified swap's, a
    documentation fix's, a draft's) is passed over, as is one cancelled
    before any NPU test job ran; any other newer run ends the search
    (failed, cancelled mid-test, not completed): no older run's verdict is
    carried past it;
  - nor past the pull request's merge queue runs (queue_problems): each
    merge_group run of Build and Test newer than the anchor whose head
    branch is the pull request's queue entry (QUEUE_BRANCH,
    gh-readonly-queue/main/pr-<n>-<sha>) has completed and is judged as a
    newer pull_request run is, so one the queue failed or cancelled
    mid-test, and that an admin then merged around, carries nothing;
  - its tested merge commit M (the one commit its referenced_workflows name)
    merges its head into a commit of main the push descends from;
  - carry_verdict.py's verdict rules: no VERDICT_INPUTS file (the known
    failures, merge_reports.py) was the pull request's own change when the
    anchor ran or differs since, and no known failure of M expires from the
    day before the anchor to the day after today (the anchor may have
    passed with it, a run now may not);
  - the swap: when the anchor staged dev-kit files its head lacked (its
    devkit-stage manifests, schema 2), the pull request's newest swap commit
    names the anchor in its Devkit-Swap-Run trailer and verifies by
    devkit_swap.py's rules (verify_swap: its only parent is the anchor's
    head, it changes nothing but files the manifests list, each byte for
    byte, and holds every one: no half swap), the pull request changes none
    of SWAP_CI_PATHS up to it, and the push holds every file the anchor
    staged byte for byte;
  - the delta: every path that differs between M and the push (its mode or
    object id; added or deleted) is documentation (changes.py NON_CODE) or
    a file the anchor staged, with those bytes. The delta alone is no
    guard: "only swap files and documentation changed" also holds for a
    merge without its swap, whose staged files are in neither tree. Main's
    own commits since M count as the pull request's do: a documentation
    commit still carries, any other none.
Then each Windows job (WINDOWS_JOBS) is carried on its own when the push
runs it and the anchor ran and passed each part of it the push runs
(push_parts, from the changes job's --suites, --hrx-suites, --source,
--hipep and --hipep-machines: Test Windows XRT's and HRX's chat part when
their suites select chat, their rest part when they select more than chat,
as PART_RUNS has it on a push; every kind of HIPEP machine the push
picked): each listed with conclusion success in the anchor's jobs, its
Test step passed. So a part the anchor had nothing to run in (PART_RUNS
"false") vouches for none of the push's. A carried XRT or HRX job whose
chat part the push runs must also have hammered there the models the push
adds or republishes (--new-models, changes new-models, which the push's
job hammers on Windows; the anchor's report of that part,
npu-test-windows-<runtime>-chat, must be readable and record none of
their pressure hammers as a skip by the pr tier's Windows pressure rule,
WINDOWS_HAMMER_SKIP: a rule that leaves a new model's Windows HRX load
test to its push). A job the anchor did not run, and every Linux job,
runs. What a carried job no longer tests on the push is the push's
selection beyond the pull request's (the whole pr tier there: the models a
Test models line left out, the families a shared engine or kernel
reaches) and a second draw of intermittent failures; the nightly net below
is for the first.

Outputs (--github-output): xrt, hrx, hipep and source, "true" for a carried
job and empty otherwise, and anchor and pr, the anchor's run id and the
pull request's number, set only when a job is carried. The changes job
names them win-carried-<key>, win-carry-anchor and win-carry-pr; each
Windows job's if: skips a push when its own is "true" (a job skipped by its
if: takes no concurrency group: see build-and-test.yml). --report writes
the whole as JSON (REPORT_ARTIFACT, which the nightly reads: the carried
jobs and, when Windows XRT or HRX is carried, anchor_windows, the models
the anchor hammered in their chat parts and ran api on in Windows XRT, from
its reports), --summary the step summary, and the log has a line and the
JSON. It never fails: an API or git error carries nothing (verdict
"error", exit 0), and so does the step's time limit, which leaves the
outputs empty.

judge --event merge_group (the merge queue carry: Build and Test's changes
job, its "Queue carry" step, on a merge queue entry that builds and tests
something, which main's copy judges to need an NPU test, while CI_MQ_CARRY
is not "off"; main's copy runs, origin/main's .github/script/ci, as the
NPU judge's): an entry whose tree is the one its pull request's last NPU
run tested, but for documentation and that run's verified swap, skips
each test part that run passed with the selection the entry runs, and
tests that run's packages instead of building its own. One module and one
set of rules with judge: B2's rules hold, on the entry's commit instead of
the push's (the code both run: find_anchor, queue_problems, tested_main,
verdict_problems, tree_delta and judge_tree, with check_swap), with these
changes:
  - the run's first attempt, and one commit on the entry's base
    (merge_group.base_sha);
  - the pull request is the one the queue ref names (QUEUE_BRANCH), open,
    into main of this repository, from a branch of it;
  - the anchor (find_anchor) is at most QUEUE_MAX_AGE old, not 7 days
    (the 29 such entries of 12-14..12-27 had anchors 0.3 to 2.5 hours
    old);
  - right after it and its merge commit's checks (git alone), a
    difference from that merge commit that is neither documentation nor a
    swapped binary (src/lib, src/xclbins) stops the judge, as on about 3
    of 4 entries, before any other read; then the strict delta, the swap
    and the verdict inputs as above;
  - the pull request's queue runs since the anchor (queue_problems) but
    this one, which has not completed;
  - a change of the pull request's to the code that writes the selection
    records (RECORD_WRITERS) carries nothing: its run's record is its own
    copy's.
Then the parts. The selection records: the NPU scope's report of this run
(--scope-report) and of the anchor (its npu-scope artifact), npu_scope.py
selection_record, both of RECORD_SCHEMA, with the same switch values; a run
that staged dev-kit files tested its staging manifests' selection
(devkit_stage.py's), which an older manifest lacks. A record missing, a
switch changed or a staging selection unknown carries no part. Each part of
Test Linux XRT and HRX portable and Test Windows XRT's and HRX's rest part
(QUEUE_PARTS), the models-from-source jobs and Test Windows HIPEP
(QUEUE_SINGLES: each kind of machine of the entry's matrix) is carried on
its own when the entry runs it (part_view, as PART_RUNS and the job's if:
have it), the anchor ran and passed it (carried_job: its Test step passed;
a part the anchor skipped vouches for nothing), no earlier attempt of the
anchor's run failed it, timed out in it or was cancelled in it once a
runner had taken it (attempt_failures: a re-run's pass is no second draw),
and the entry's selection of it is one the anchor's held (view_held: its
suites, families, kernel models, required models, api modules and the
Windows XRT gate's api stand-ins a subset of the anchor's, which makes a
gated pull request's run, whose Linux XRT rest part ran more, still an
anchor; the rest equal; the pr tier's fail-fast and the hammers, which
differ by the event alone, not compared). Test Windows XRT's and HRX's chat
parts never carry: they hold the queue's Windows hammer (QUEUE_HAMMERED);
nor does Test Linux HRX portable's while Test Windows HRX does not run on
the entry (QUEUE_ONE_HRX_HAMMER: it holds the entry's one HRX hammer, which
the merge queue's scope keeps). Test Windows HIPEP carries only when each
kind the entry runs passed, and, for a change that gives models new
weights, on the anchor's own kinds. A job whose every part the entry runs
is carried is skipped as a whole (QUEUE_JOBS). The packages: the anchor's
(reuse-run, reuse-sha its merge commit, which the Windows packages' names
carry) when its four portable builds passed and their artifacts last a day
more (anchor_packages, reuse_main.py's rules), and the entry smoke-tests no
MSI (--msi "false") and builds no models-from-source (--source "false"),
whose model-extension builds take this run's own portable packages; else it
builds its own. Re-entry (carrying from an earlier queue run of the pull
request) is not done, and no merge_group run's packages are reused.
Outputs (--github-output): each key of QUEUE_PARTS, QUEUE_SINGLES and
QUEUE_JOBS "true" when carried, anchor and pr when anything is, reuse-run
and reuse-sha when the packages are; empty otherwise, and on any error or
the time limit. The changes job names them mq-carried-<key>,
mq-carry-anchor, mq-carry-pr, and takes the last two as its reuse-run and
reuse-sha when "Find main's packages" gave none. What a carried part no
longer tests is a second draw of intermittent failures on the same bytes,
up to QUEUE_MAX_AGE of runner and driver drift, and, as a subset, nothing
else.

nightly (the nightly's changes job, a schedule event but the weekly
packaging run; any error gives empty lists, and running out of time keeps
what the pushes read so far, the newest, gave): the push runs of Build and
Test on main that completed (their updated_at) since the previous nightly
was created (the newest earlier schedule run but the weekly one,
WEEKLY_TITLE) and were created before this one (and at most RUN_SLACK
before the previous one), newest first. One still running is left to the
next nightly, which then reads it (a push merged minutes before a nightly
has uploaded no report yet), and one that completed before the previous
nightly was created that nightly's: so a nightly whose net gave nothing
for an error leaves its pushes to none. Their
npu-test-<label> artifacts' results.json (the npu_test harness's report:
"results", each {suite, case, status, model, detail, ...}, status pass,
fail, warn or skip) give:
  pressure-first  up to PRESSURE_FIRST chat models a push hammered on Linux
                  (pressure/hammer recorded pass or fail in a Linux chat
                  job, LINUX_CHAT) and not on Windows: no Windows chat job
                  of that push (WINDOWS_CHAT) recorded its hammer as pass
                  or fail. First those they recorded as skipped (a detail
                  starting WINDOWS_HAMMER_SKIP: the pr tier's Windows
                  pressure rule) or did not run as the push carried them;
                  then those no Windows chat job of the push has a result
                  for (NO_RESULT: a newer push's cancel, a lost runner),
                  and those of a pinned queue-tested push (QUEUE_TESTED,
                  below: its Windows jobs ran in the merge queue entry, on
                  the entry's selection); last those the carried push's
                  anchor hammered on Windows on the same tree (its report's
                  anchor_windows), and those the pinned push's merge_group
                  run hammered on Windows (its npu-test-windows-*-chat
                  reports: the same tree).
  api-extra-core  up to API_EXTRA_CORE models a carried push (its
                  REPORT_ARTIFACT: xrt carried) ran api cases on in Linux
                  XRT's rest job (LINUX_XRT_REST), less the nightly's own
                  api models (npu_test plan.py SUITE_MODELS), whose core and
                  os cases its Windows XRT job runs anyway; those the anchor
                  ran api on in Windows XRT on the same tree last.
Within each rank, one model of each family (src/model_list.json; a model
the catalog does not place, its name) comes before a second of any
(spread), the families in the order the newest push first names them; the
caps then take the first. Test Windows XRT's and HRX's chat parts take
pressure-first (the npu-test action's pressure-first: hammered first,
within PRESSURE_MAX_MODELS, 2, so on a weekday each of them takes a slot
of the rotation's models; on Sunday the weekly soak's model keeps its slot
and runs first, so the first of them takes the slot left and a second is
a not-hammered warning, which no later nightly takes up), Test Windows
XRT's rest part api-extra-core (the npu-test action's api-extra-core: the
api core cases and the job's sensitive ones). The nightly's own Windows
reach is narrower than its full
tier: chat on every model, every api case on 2 models (suites/api.py
NIGHTLY_WINDOWS_FULL_API), core and os cases on the other 7 of its api
list, pressure on a weekday rotation of 12 chat models (plan.py
PRESSURE_NIGHTLY_ROTATION), 2 a night when the net names none. With this
net #1657's three failing cases (lfm2.5-tk:1.2b's and lfm2:1.2b's, core
api on Windows XRT) would have run in the next nightly; without it,
lfm2:1.2b's in none.

notice (summary's "Carried push" step): the notice and the step summary's
note naming the anchor, the carried jobs and the models whose Windows run
the push left to the nightly: those the Linux twins of the carried XRT and
HRX jobs tested (the run's own reports, which summary downloads), and of
them the nightly net's candidates (the Linux XRT api models when Windows
XRT was carried, the models hammered on Linux and not on Windows), which it
takes within its caps.

pinned (the changes job's "Queue-merged Test models lines": a push to main
the merge queue tested, mq-tested, while CI_MQ_SCOPE is not "pr" and
CI_PUSH_RETEST not "true"): the merge queue's scope runs an entry's chat
suite alone and no Linux hammer (npu_scope.py queue_scope), and its push
runs no NPU test job, so the whole pr tier on Linux, which a bypass push
runs and which caught #1696 (push 51965719809) and #1709 (push
52009415080), would not run on main's tree before the nightly for a pull
request whose Test models line kept its own run and its entry to the
listed models. So the push of such a pull request runs the Linux NPU test
jobs again (pinned "true", changes mq-pinned): each commit of the push on
main's first-parent history (event.before..the push: 7 of 68 queue merges
shared a push, #1625 and #1675 one) is the head of a merge_group run of
Build and Test, whose queue branch (QUEUE_BRANCH) names its pull request,
and whose selection record (its npu-scope artifact, npu_scope.py
selection_record, read as the merge queue carry reads it: tested_line)
holds the Test models line that entry tested (test-models-list), which
counts: an edit of the description after the entry ran (it starts no
run, and keeps the approvals) would otherwise leave a push unpinned, or
pinned, by a line no run tested (#1739's review). Where that record
cannot be read (none: an entry that tested nothing, or whose NPU scope
step failed; expired; another schema; an API error) the pull request's
description at the push tells, read by changes.py's parser
(models_line_tags), as before, and a notice and the report say so ("from"
in each pull's entry). A line naming GPU models alone counts (#1644: its
NPU jobs tested none of the tier). Any other error (a commit no
merge_group run, or several pull requests, claims; an API or git
failure; a description whose line the parser rejects) is "true": the
tests run. --report writes the answer as JSON (PINNED_ARTIFACT, which the
nightly net reads with the merge_group run, --mq-run).

Standard library only; its tests are test_push_carry.py. Every GitHub call
goes through Api, which the tests replace.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carry_verdict as cv  # noqa: E402
import changes  # noqa: E402
import devkit_swap as ds  # noqa: E402

# The Windows NPU test jobs a push may carry: key (the output's suffix) ->
# (the job in build-and-test.yml, the names the jobs API lists for its jobs
# when it ran). Test Windows HIPEP is a job per kind of machine
# (HIPEP_JOB), the push's own kinds. test_push_carry.py checks the names
# against the workflow and devkit_swap.TEST_JOBS.
WINDOWS_JOBS = {
    "xrt": ("test-win-xrt", ("Test Windows XRT", "Test Windows XRT (chat)")),
    "hrx": ("test-win-hrx", ("Test Windows HRX", "Test Windows HRX (chat)")),
    "hipep": ("test-win-hipep", ()),
    "source": ("test-win-source", ("Test Windows models-from-source",)),
}
HIPEP_JOB = "Test Windows HIPEP ({})"
# The step of each of them that runs the npu_test harness (the npu-test
# action): skipped in a part with nothing to run (PART_RUNS "false").
TEST_STEP = "Test"
# How long judge may take before it carries nothing, below the step's
# three minutes; and nightly, below its five.
JUDGE_SECONDS = 150
NIGHTLY_SECONDS = 240
# The report judge writes, uploaded by the changes job as this artifact and
# read by the nightly; summary takes npu-test-* as test reports, which this
# name is not.
REPORT_ARTIFACT = "win-carry"
REPORT_FILE = "report.json"
MAX_REPORT_BYTES = 1 << 20
# Why a Windows job is not carried when the push does not run it at all.
NOT_RUN = "this push does not run it"
# The merge queue's runs of a pull request, by their head branch (ci_alert.py
# QUEUE_REF), and how many merge_group runs created since the anchor judge
# lists at most: a list that long is a doubt (it leaves out the oldest).
QUEUE_BRANCH = re.compile(r"^gh-readonly-queue/main/pr-(\d+)-[0-9a-f]{40}$")
MAX_QUEUE_RUNS = 300
# The anchor's reports (npu-test-<label>) judge reads when it carries Test
# Windows XRT or HRX: each chat part's, for its hammers (the new models'
# check, anchor_windows), and XRT's rest part's, for its api models.
ANCHOR_REPORTS = {"xrt": ("windows-xrt-chat", "windows-xrt"), "hrx": ("windows-hrx-chat",)}

# The nightly net (see the docstring).
PRESSURE_FIRST = 2
API_EXTRA_CORE = 6
# Why a model a push hammered on Linux is a candidate when no Windows chat
# job of the push has a result for it (a newer push cancelled the job, a
# runner was lost): ranked after the skipped and carried ones.
NO_RESULT = "no Windows chat result"
# How long before the previous nightly a push run the nightly reads may
# have been created: one that completed after that nightly was.
RUN_SLACK = timedelta(days=1)
# The npu-test-<label> artifacts it reads (build-and-test.yml's labels).
LINUX_CHAT = ("linux-xrt-portable-chat", "linux-hrx-portable-chat")
WINDOWS_CHAT = ("windows-xrt-chat", "windows-hrx-chat")
LINUX_XRT_REST = "linux-xrt-portable"
REPORT_PREFIX = "npu-test-"
RESULTS = "results.json"
MAX_RESULTS_BYTES = 32 << 20
MAX_TEST_ARTIFACT_BYTES = 256 << 20
# What the pr tier's Windows pressure rule records for a hammer it skips
# (suites/pressure.py: a SKIP of pressure/hammer whose detail starts so).
WINDOWS_HAMMER_SKIP = "windows hammer skipped"
# A hammer that ran: its result, whatever it was (a known failure is a warn,
# which a hammer skipped for want of memory is too, so neither counts).
HAMMERED = ("pass", "fail")
# A model a suite ran cases on.
RAN = ("pass", "fail", "warn")
# A pinned queue-tested push's report (pinned --report, as the changes job
# uploads it), and why a model it hammered on Linux is a candidate: its
# Windows jobs ran in the merge queue entry, on the entry's selection.
PINNED_ARTIFACT = "mq-pinned"
QUEUE_TESTED = "queue-tested push"
# How many commits a push may hold for pinned to read (the queue merges at
# most 3 entries at once): more is a doubt, which runs the tests.
MAX_PINNED_COMMITS = 10
# build-and-test.yml's run-name for the weekly packaging run, as ci_alert.py
# has it (WEEKLY_TITLE): a schedule run that tests no product suite, so it
# starts no nightly window. test_push_carry.py checks the two agree.
WEEKLY_TITLE = "Build and Test (weekly packaging)"
# How many push runs, and earlier schedule runs, the nightly lists.
MAX_PUSHES = 100
MAX_SCHEDULE_RUNS = 30
# A model id as the catalog writes them (src/model_list.json), and what an
# output may hold of one: the reports are data, never put into a command.
MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+-]{0,99}$")
SHOWN = cv.SHOWN


class Api(cv.Api):
    """carry_verdict.Api (devkit_swap.Api's runs, jobs, artifacts and their
    downloads, and a branch's pull request runs), the calls this script
    adds, and each answer kept for the next ask of it: verify_swap reads the
    anchor's run, jobs, artifacts and manifests again. Past the deadline (a
    time.monotonic() value) a call that would reach GitHub raises
    SwapError instead. The tests replace it with a fake of the same
    methods."""

    def __init__(self, repo: str, token: str, deadline: Optional[float] = None):
        super().__init__(repo, token)
        self.deadline = deadline
        self._answers: dict = {}
        self._zips: dict = {}

    def _late(self, what: str) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise ds.SwapError(f"out of time before {what}")

    def _get(self, path: str, params: Optional[dict] = None):
        key = (path, json.dumps(params or {}, sort_keys=True))
        if key not in self._answers:
            self._late(f"GitHub API {path}")
            self._answers[key] = super()._get(path, params)
        return self._answers[key]

    def download_artifact(self, artifact_id: int, dest: Path, limit: int) -> None:
        if artifact_id not in self._zips:
            self._late(f"artifact {artifact_id}")
            super().download_artifact(artifact_id, dest, limit)
            self._zips[artifact_id] = Path(dest).read_bytes()
        else:
            Path(dest).write_bytes(self._zips[artifact_id])

    def commit_pulls(self, sha: str) -> list:
        """The pull requests GitHub associates with a commit."""
        data = self._get(f"commits/{sha}/pulls", {"per_page": 100})
        if not isinstance(data, list):
            raise ds.SwapError(f"GitHub API commits/{sha[:10]}/pulls: unexpected answer")
        return data

    def workflow_runs(self, params: dict, limit: int) -> list:
        """Build and Test's runs matching params, newest first."""
        return self._paged(f"actions/workflows/{cv.WORKFLOW}/runs", "workflow_runs", params, limit=limit)

    def attempt_jobs(self, run_id: str, attempt: int) -> list:
        """The jobs of one attempt of a run (an earlier one: the jobs API's
        filter=latest gives the newest), a page of JOBS_PER_PAGE at a time."""
        return self._paged(f"actions/runs/{run_id}/attempts/{int(attempt)}/jobs", "jobs",
                           per_page=ds.JOBS_PER_PAGE)


# ── judge ────────────────────────────────────────────────────────────────────

@dataclass
class Pull:
    number: int
    head: str          # its last head
    head_ref: str
    head_repo: str


@dataclass
class Anchor:
    run: dict
    head: str          # G, the run's head
    merge: str         # M, the merge commit it tested
    created: datetime
    jobs: list         # its latest attempt's


@dataclass
class Report:
    verdict: str       # carry, no-carry or error
    reasons: list = field(default_factory=list)
    pull: Optional[Pull] = None
    anchor: Optional[Anchor] = None
    # key -> (carried, why), for every key of WINDOWS_JOBS once judged.
    jobs: dict = field(default_factory=dict)
    swap: str = ""     # the swap commit whose files the push holds
    staged: int = 0    # how many files the anchor staged
    # What differs from M: every path, and of them the staged files and the
    # documentation.
    delta: list = field(default_factory=list)
    swapped: int = 0
    docs: int = 0
    # The models the push adds or republishes (--new-models), and what the
    # anchor tested on Windows ({"hammered": [...], "api": [...]}) when Test
    # Windows XRT or HRX is carried, from its reports (ANCHOR_REPORTS).
    new_models: list = field(default_factory=list)
    anchor_windows: Optional[dict] = None


def merged_into_main(p, repo: str, sha: str) -> bool:
    """Whether p (a pull request as the API gives it) is of this repository,
    into main, merged as sha."""
    return (isinstance(p, dict) and bool(p.get("merged_at")) and p.get("merge_commit_sha") == sha
            and ((p.get("base") or {}).get("repo") or {}).get("full_name") == repo
            and (p.get("base") or {}).get("ref") == "main")


def find_pull(api, git: ds.Git, repo: str, sha: str) -> tuple[Optional[dict], str]:
    """(the pull request merged as sha, "") or (None, why not)."""
    found = [p for p in api.commit_pulls(sha) if merged_into_main(p, repo, sha)]
    if len(found) > 1:
        return None, (f"GitHub associates {len(found)} merged pull requests with {sha[:10]} "
                      f"(#{', #'.join(str(p.get('number')) for p in found)}): which one it is is not known")
    if found:
        return found[0], ""
    subject = git.run("log", "-1", "--format=%s", sha).strip()
    numbers = re.findall(r"\(#(\d+)\)", subject)
    if not numbers:
        return None, f"GitHub associates no merged pull request with {sha[:10]}, and its subject names none"
    # The last: an earlier "(#N)" is often another pull request's or the
    # issue it fixes.
    number = int(numbers[-1])
    try:
        p = api.pull(number)
    except ds.SwapError as exc:
        return None, f"pull request #{number}, the last its subject names, cannot be read ({exc})"
    if not merged_into_main(p, repo, sha):
        return None, (f"pull request #{number}, the last its subject names, is not one of {repo} merged into "
                      f"main as {sha[:10]}")
    return p, ""


def ran_npu(job: dict) -> bool:
    """Whether a runner took an NPU test job (one stopped while it waited
    ran nothing)."""
    conclusion = job.get("conclusion")
    if conclusion in ("skipped", None):
        return False
    return conclusion != "cancelled" or bool(job.get("runner_name") or job.get("steps"))


def judge_run(run: dict, jobs: list) -> tuple[str, str]:
    """("anchor", "") for a run whose latest attempt can vouch for the push;
    ("pass", why) for one that tested nothing on an NPU and failed nothing;
    ("stop", why) for any other, past which no older run counts."""
    npu = [j for j in jobs if isinstance(j, dict) and cv.NPU_TEST_JOB.match(str(j.get("name")))]
    summary = cv.summary_of(jobs)
    conclusion = summary.get("conclusion") if summary else None
    if not any(ran_npu(j) for j in npu):
        if conclusion == "success":
            return "pass", "ran no NPU test job (a verified swap, documentation, a draft, or nothing to test)"
        if run.get("conclusion") == "cancelled" and cv.cancelled_untested(run, jobs):
            return "pass", "was cancelled before any NPU test job ran"
        return "stop", f"ran no NPU test job and did not pass its summary job ({conclusion or 'not listed'})"
    bad = sorted(f"{j.get('name')} ({j.get('conclusion')})" for j in npu
                 if j.get("conclusion") not in ("success", "skipped"))
    if bad:
        return "stop", f"did not pass {len(bad)} NPU test job(s): {', '.join(bad[:SHOWN])}"
    if conclusion == "success":
        return "anchor", ""
    pending = any(isinstance(st, dict) and st.get("name") == ds.PENDING_STEP and st.get("conclusion") == "failure"
                  for st in (summary or {}).get("steps") or [])
    if conclusion == "failure" and pending and not ds.summary_failures(summary):
        return "anchor", ""
    return "stop", f"did not pass its summary job ({cv.failed_summary(jobs) or conclusion or 'not listed'})"


def find_anchor(api, git: ds.Git, repo: str, pull: Pull, now: datetime,
                max_age: timedelta = cv.MAX_AGE) -> tuple[Optional[Anchor], list[str], str]:
    """(the anchor or None, why each newer run is not, where the search
    stopped short of the oldest run listed, if it did). See the docstring;
    max_age is the anchor's age at most (the merge queue carry's is
    QUEUE_MAX_AGE)."""
    runs = api.pr_runs(pull.head_ref, now - max_age - timedelta(days=1))
    who = cv.Pull(pull.number, pull.head, "", pull.head_ref, pull.head_repo)
    rejected, read = [], 0
    for run in sorted((r for r in runs if isinstance(r, dict) and isinstance(r.get("id"), int)),
                      key=lambda r: r["id"], reverse=True):
        name = f"run {run['id']} (head {str(run.get('head_sha') or '')[:10]})"
        created = cv.parse_time(run.get("created_at"))
        if created is None or now - created > max_age:
            return None, rejected, f"{name} and older: created more than {age_text(max_age)} ago"
        why = cv.run_problems(run, repo, who)
        if not why and not git.is_ancestor(run["head_sha"], pull.head):
            why = ["has a head that is no commit of the pull request (force-pushed since)"]
        if why:
            rejected.append(f"{name} {'; '.join(why)}")
            continue
        if run.get("status") != "completed":
            return None, rejected, (f"{name} has not completed ({run.get('status')}), so whether it passed is "
                                    "not known: no older run's verdict is carried past it")
        if read == cv.MAX_CANDIDATES:
            return None, rejected, f"{name} and older: no more than {cv.MAX_CANDIDATES} runs' jobs are read"
        read += 1
        jobs = api.jobs(str(run["id"]))
        kind, why_not = judge_run(run, jobs)
        if kind == "anchor":
            return Anchor(run, run["head_sha"], cv.merge_of(run, repo, pull.number), created, jobs), rejected, ""
        if kind == "stop":
            return None, rejected, f"{name} {why_not}: no older run's verdict is carried past it"
        rejected.append(f"{name} {why_not}")
    return None, rejected, ""


def age_text(age: timedelta) -> str:
    """An anchor's age at most, as a reason says it (7 days, 48 hours)."""
    hours = int(age.total_seconds() // 3600)
    return f"{age.days} days" if hours % 24 == 0 and age.days >= 3 else f"{hours} hours"


def queue_pull(run) -> Optional[int]:
    """The pull request a merge_group run tested (its head branch); None
    for any other run."""
    m = QUEUE_BRANCH.match(str(run.get("head_branch") or "")) if isinstance(run, dict) else None
    return int(m.group(1)) if m and run.get("event") == "merge_group" else None


def queue_problems(api, pull: Pull, anchor: Anchor, exclude: Optional[int] = None) -> list[str]:
    """Why the pull request's merge queue runs since the anchor keep its
    verdict from being carried ([] when none does): one has not completed,
    or failed or was cancelled mid-test as judge_run sees it (one that
    passed, or tested nothing and failed nothing, does not count). exclude:
    the run that asks (a merge queue entry's own, which has not
    completed)."""
    rid = anchor.run["id"]
    runs = api.workflow_runs({"event": "merge_group", "created": f">={anchor.created:%Y-%m-%dT%H:%M:%SZ}"},
                             MAX_QUEUE_RUNS)
    if len(runs) >= MAX_QUEUE_RUNS:
        return [f"{len(runs)} merge_group runs or more were created since run {rid}: whether the queue failed pull "
                f"request #{pull.number} since is not known"]
    ours = sorted((r for r in runs if queue_pull(r) == pull.number and isinstance(r.get("id"), int)
                   and r["id"] > rid and r["id"] != exclude), key=lambda r: r["id"], reverse=True)
    for i, run in enumerate(ours):
        name = f"merge_group run {run['id']} of pull request #{pull.number}, newer than run {rid},"
        if run.get("status") != "completed":
            return [f"{name} has not completed ({run.get('status')}): whether the queue passed it is not known"]
        if i == cv.MAX_CANDIDATES:
            return [f"{name} and older: no more than {cv.MAX_CANDIDATES} merge_group runs' jobs are read"]
        kind, why = judge_run(run, api.jobs(str(run["id"])))
        if kind == "stop":
            return [f"{name} {why}: no older run's verdict is carried past it"]
    return []


def staged_plan(api, anchor: Anchor, tmp: Path) -> tuple[Optional[dict], dict, str]:
    """(repo path -> devkit_swap.Entry of every file the anchor staged, the
    selection its staging manifests record, "") or (None, {}, why they
    cannot be known). None staged: {}. The selection is devkit_stage.py's:
    what its test jobs tested; {} when none staged, or when the manifests
    record none or differ."""
    rid = str(anchor.run["id"])
    stage = next((j for j in anchor.jobs if isinstance(j, dict) and j.get("name") == ds.STAGE_JOB), None)
    conclusion = stage.get("conclusion") if stage else None
    if conclusion in (None, "skipped"):
        return {}, {}, ""
    if conclusion != "success":
        return None, {}, f"its {ds.STAGE_JOB} job did not pass ({conclusion})"
    manifests, errors = ds.load_manifests(api, rid, api.artifacts(rid), tmp)
    if not errors:
        entries, _, errors = ds.plan_swap(manifests, rid, anchor.head)
    if errors:
        return None, {}, f"its staging manifests cannot be read: {'; '.join(errors[:SHOWN])}"
    selections = [m.selection for m in manifests.values()]
    selection = selections[0] if selections and all(s == selections[0] for s in selections) else {}
    return entries, selection, ""


def check_swap(api, git: ds.Git, repo: str, pull: Pull, before: str, sha: str, anchor: Anchor,
               entries: dict, tmp: Path) -> tuple[str, list[str]]:
    """(the swap commit, []) when the files the anchor staged and its head
    lacked come with a swap commit that verifies and the push holds every
    staged file byte for byte; ("", []) when nothing needed one; ("", why
    not) otherwise."""
    rid = str(anchor.run["id"])
    at_head = git.blob_ids(anchor.head, ds.BINARY_ROOTS)
    pending = sorted(p for p, e in entries.items() if at_head.get(p) != e.git_sha1)
    swap = ""
    if pending:
        swap = git.newest_swap(before, pull.head) or ""
        if not swap:
            return "", [f"run {rid} staged {len(pending)} dev-kit file(s) its head lacked (e.g. {pending[0]}), and the "
                        "pull request has no swap commit: main would hold binaries no run tested"]
        try:
            values = ds.trailer_values(git, swap)
        except ds.SwapError as exc:
            return "", [f"the pull request's newest swap commit: {exc}"]
        if values is None or values[0] != rid:
            return "", [f"the pull request's newest swap commit {swap[:10]} names run {values[0] if values else '?'}, "
                        f"not run {rid}: what run {rid} staged was never swapped in"]
        ci = ds.swap_ci_changed(git, before, swap)
        if ci:
            return "", [f"the pull request changes the CI that checks a swap ({', '.join(ci[:3])}"
                        f"{', ...' if len(ci) > 3 else ''}): its swap commit {swap[:10]} verifies nowhere"]
        ds_pull = ds.Pr(pull.number, pull.head_ref, pull.head, pull.head_repo)
        ok, reasons, _ = ds.verify_swap(api, git, repo, swap, ds_pull, tmp)
        if not ok:
            return "", [f"swap commit {swap[:10]} does not verify: {r}" for r in reasons[:SHOWN]]
    held = git.blob_ids(sha, ds.BINARY_ROOTS)
    missing = sorted(p for p, e in entries.items() if held.get(p) != e.git_sha1)
    if missing:
        return "", [f"the push does not hold {len(missing)} of the {len(entries)} file(s) run {rid} staged byte for "
                    f"byte (e.g. {missing[0]}): a partial or other swap"]
    return swap, []


def push_parts(args, machines: list[str]) -> dict:
    """key -> the jobs of that Windows job the push runs, as the jobs API
    names them (none: it does not run it), from the changes job's
    selection; a value not given counts as every part, but Test Windows
    HIPEP needs its kinds of machine. Test Windows XRT's and HRX's chat part
    runs when their suites select chat, their rest part when they select
    more than chat: PART_RUNS on a push, which has no panel and no Test
    models line."""
    def parts(key: str, suites: Optional[str]) -> list[str]:
        if suites in ("", "none"):
            return []
        rest, chat = WINDOWS_JOBS[key][1]
        return [name for name, runs in ((rest, suites is None or suites != "chat"),
                                         (chat, suites is None or suites == "all" or "chat" in suites.split(",")))
                if runs]
    return {"xrt": parts("xrt", args.suites), "hrx": parts("hrx", args.hrx_suites),
            "hipep": [HIPEP_JOB.format(m) for m in machines] if args.hipep in (None, "true") else [],
            "source": list(WINDOWS_JOBS["source"][1]) if args.source in (None, "true") else []}


def machine_ids(text: Optional[str]) -> list[str]:
    """The ids of "Pick HIPEP machines"' matrix (its machines output)."""
    try:
        data = json.loads(text or "[]")
    except ValueError:
        return []
    if not isinstance(data, list):
        return []
    return [str(m["id"]) for m in data if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]]


def carried_job(anchor: Anchor, names: list[str]) -> tuple[bool, str]:
    """(carried, why) for one Windows job, given the parts of it (the kinds
    of HIPEP machine) the push runs: the anchor ran and passed each, and the
    Test step of each passed (a part that had nothing to run there vouches
    for none of the push's)."""
    rid = anchor.run["id"]
    by_name = {j.get("name"): j for j in anchor.jobs if isinstance(j, dict)}
    # A job skipped as a whole keeps its name when it has no matrix (Test
    # Windows models-from-source) and is listed under its name's template
    # when it has one: either way it did not run.
    missing = [n for n in names if n not in by_name or by_name[n].get("conclusion") == "skipped"]
    if missing:
        return False, f"run {rid} did not run {missing[0]}"
    failed = [f"{n} ({by_name[n].get('conclusion')})" for n in names if by_name[n].get("conclusion") != "success"]
    if failed:
        return False, f"run {rid} did not pass {', '.join(failed)}"
    idle = [n for n in names if not any(isinstance(st, dict) and st.get("name") == TEST_STEP
                                        and st.get("conclusion") == "success" for st in by_name[n].get("steps") or [])]
    if idle:
        return False, (f"run {rid}'s {' and '.join(idle)} had nothing to test (no {TEST_STEP} step passed), "
                       f"and this push's {'has' if len(idle) == 1 else 'have'}")
    return True, f"run {rid} passed {' and '.join(names)}"


def newest_artifacts(artifacts: list) -> dict:
    """name -> the newest artifact of that name (the highest id: a re-run's
    upload of the same name comes after the first attempt's)."""
    out: dict = {}
    for a in artifacts:
        if isinstance(a, dict) and isinstance(a.get("id"), int) and (
                a.get("name") not in out or a["id"] > out[a.get("name")]["id"]):
            out[a.get("name")] = a
    return out


def report_results(api, artifacts: dict, label: str, tmp: Path) -> Optional[list]:
    """The results of a run's npu-test-<label> report (artifacts: its
    newest_artifacts); None when there is none or it cannot be read."""
    data = read_artifact(api, artifacts.get(REPORT_PREFIX + label), RESULTS, MAX_RESULTS_BYTES, tmp)
    if not (isinstance(data, dict) and isinstance(data.get("results"), list)):
        return None
    return results_of(data)


def models_of(text: Optional[str]) -> list[str]:
    """The model ids of a comma-separated list (changes new-models), in
    order; an entry MODEL does not match is left out."""
    return ordered(m.strip() for m in (text or "").split(",") if MODEL.match(m.strip()))


def hammers_kept(key: str, anchor: Anchor, found: Optional[list], new: list[str]) -> tuple[bool, str]:
    """(True, "") when the anchor's report of Test Windows XRT's or HRX's
    chat part (found, its results; None: unreadable) shows the job hammered
    there the models the push adds or republishes (new), which the push's
    job hammers on Windows: none of their hammers was a skip of the pr
    tier's Windows pressure rule (WINDOWS_HAMMER_SKIP). (False, why) when
    one was, or that cannot be told."""
    rid, name = anchor.run["id"], WINDOWS_JOBS[key][1][1]
    if found is None:
        return False, (f"run {rid}'s report of {name} ({REPORT_PREFIX}windows-{key}-chat) cannot be read to tell "
                       f"whether it hammered {', '.join(new)}, which this push adds or republishes and hammers there")
    skipped = [m for m in hammer_skipped(found) if m in new]
    if skipped:
        return False, (f"run {rid}'s {name} skipped the pressure hammer of {', '.join(skipped)} (the Windows "
                       "pressure rule), which this push adds or republishes and hammers there: their Windows load "
                       "test is the push's")
    return True, ""


def tested_main(git: ds.Git, anchor: Anchor, before: str, where: str) -> tuple[Optional[str], str]:
    """(main_then, "") when the anchor's merge commit M can be fetched (by
    its id, with the clone's own filter), merges the anchor's head into
    main_then, and main_then is a commit of before's history; (None, why
    not) otherwise (where: what before is, for the reason). judge's and
    judge_queue's."""
    rid = anchor.run["id"]
    git.run("fetch", "--quiet", "--no-tags", "origin", anchor.merge, check=False)
    tested = git.parents(anchor.merge) if git.rev(anchor.merge) else None
    if tested is None:
        return None, f"run {rid}'s merge commit {anchor.merge[:10]} cannot be fetched"
    if len(tested) != 2 or tested[1] != anchor.head:
        return None, f"run {rid}'s merge commit {anchor.merge[:10]} is no merge of its head"
    if not git.is_ancestor(tested[0], before):
        return None, f"the main run {rid} tested ({tested[0][:10]}) is no commit of {where}"
    return tested[0], ""


def verdict_problems(git: ds.Git, anchor: Anchor, main_then: str, now: datetime) -> list[str]:
    """carry_verdict.py's verdict rules on the anchor (see the docstring):
    why its verdict cannot stand now, [] when it can. judge's and
    judge_queue's."""
    rid = anchor.run["id"]
    reasons = []
    own = sorted({path for _, path in git.changes(main_then, anchor.merge, cv.VERDICT_INPUTS)})
    if own:
        reasons.append(f"run {rid} passed with the pull request's own {', '.join(own)}: its verdict came from the pull "
                       "request's copy")
    first, last = anchor.created.date() - timedelta(days=1), now.date() + timedelta(days=1)
    # carry_verdict.expiring takes a file git cannot show for none: here it
    # must be absent from the tree to be none (a blob this clone fails to
    # fetch is a doubt).
    held = bool((git.run("ls-tree", anchor.merge, "--", cv.KNOWN_FAILURES, check=False) or "").strip())
    gone = cv.expiring(git, anchor.merge, first, last)
    if held and git.run("show", f"{anchor.merge}:{cv.KNOWN_FAILURES}", check=False) is None:
        gone = None
    if gone is None:
        reasons.append(f"{cv.KNOWN_FAILURES} at {anchor.merge[:10]} cannot be read")
    elif gone:
        reasons.append(f"known failure(s) of {cv.KNOWN_FAILURES} expire between run {rid} and now "
                       f"({', '.join(gone[:SHOWN])}): run {rid} may have passed with them, a run now may not")
    return reasons


def tree_delta(git: ds.Git, anchor: Anchor, sha: str) -> tuple[list, dict]:
    """(every path that differs between the anchor's merge commit and sha,
    its mode or object id, added or deleted, sorted; sha's tree)."""
    old, new = git.tree(anchor.merge), git.tree(sha)
    return sorted(path for path in old.keys() | new.keys() if old.get(path) != new.get(path)), new


def judge_tree(api, git: ds.Git, repo: str, pull: Pull, anchor: Anchor, before: str, sha: str, delta: list,
               new: dict, report, tmp: Path) -> tuple[dict, dict]:
    """The swap and the delta (see the docstring), on report (a Report or a
    QueueReport: its reasons, swap, staged, delta, swapped and docs): what
    the anchor staged and the swap commit that brought it in since before
    (check_swap), then each path of delta (tree_delta; new, sha's tree)
    documentation or a file the anchor staged with those bytes, and none a
    verdict input. (the files it staged, the selection its staging
    manifests record: staged_plan's). judge's and judge_queue's."""
    rid = anchor.run["id"]
    entries, selection, why = staged_plan(api, anchor, tmp)
    if entries is None:
        report.reasons.append(f"what run {rid} staged is not known: {why}")
    else:
        report.staged = len(entries)
        report.swap, why_not = check_swap(api, git, repo, pull, before, sha, anchor, entries, tmp)
        report.reasons += why_not
    entries = entries or {}
    verdicts = [path for path in delta if path in cv.VERDICT_INPUTS]
    if verdicts:
        report.reasons.append(f"{', '.join(verdicts)} changed since run {rid}: it changes a verdict")
    bad = [path for path in delta if not (changes.is_non_code(path) or (
        path in entries and (new.get(path) or ("", ""))[1] == entries[path].git_sha1))]
    if bad:
        report.reasons.append(f"{len(bad)} of the {len(delta)} file(s) that differ from what run {rid} tested are "
                              f"neither documentation nor a file it staged: {', '.join(bad[:SHOWN])}"
                              f"{', ...' if len(bad) > SHOWN else ''}")
    report.delta = delta
    report.swapped = sum(1 for path in delta if path in entries)
    report.docs = sum(1 for path in delta if changes.is_non_code(path))
    return entries, selection


def judge(api, git: ds.Git, repo: str, sha: str, before: str, attempt: int, args, now: datetime) -> Report:
    """The carried push's verdict (see the docstring)."""
    report = Report("no-carry")
    if attempt > 1:
        report.reasons.append(f"this is attempt {attempt} of the run: Re-run all jobs asks for every test again")
        return report
    parents = git.parents(sha)
    if parents != [before]:
        report.reasons.append(f"the push is not one commit on {before[:10]} ({sha[:10]}'s parents: "
                              f"{', '.join(p[:10] for p in parents) or 'none'})")
        return report
    p, why = find_pull(api, git, repo, sha)
    if p is None:
        report.reasons.append(why)
        return report
    head = p.get("head") or {}
    pull = Pull(int(p["number"]), str(head.get("sha") or ""), str(head.get("ref") or ""),
                str((head.get("repo") or {}).get("full_name") or ""))
    report.pull = pull
    if pull.head_repo != repo:
        report.reasons.append(f"pull request #{pull.number} is from a fork ({pull.head_repo or 'deleted'}): its "
                              "push is its only test on main, and keeps every Windows job")
        return report
    if not ds.SHA1.match(pull.head):
        report.reasons.append(f"pull request #{pull.number} names no head commit")
        return report
    # Its head need not be on a branch here any more (deleted at the merge):
    # fetched by its id, with the clone's own filter (trees, no blob).
    git.run("fetch", "--quiet", "--no-tags", "origin", pull.head, check=False)
    if not git.rev(pull.head):
        report.reasons.append(f"pull request #{pull.number}'s head {pull.head[:10]} cannot be fetched")
        return report
    anchor, rejected, stop = find_anchor(api, git, repo, pull, now)
    if anchor is None:
        why = rejected[:SHOWN] + ([f"and {len(rejected) - SHOWN} more"] if len(rejected) > SHOWN else []) + (
            [stop] if stop else [])
        report.reasons.append(f"no run of pull request #{pull.number} can vouch for the push (newest first: "
                              f"{'; '.join(why)})" if why else
                              f"pull request #{pull.number} has no run in the last {cv.MAX_AGE.days} days")
        return report
    report.anchor = anchor
    rid = anchor.run["id"]
    report.reasons += queue_problems(api, pull, anchor)
    main_then, why = tested_main(git, anchor, before, "main before the push")
    if main_then is None:
        report.reasons.append(why)
        return report
    report.reasons += verdict_problems(git, anchor, main_then, now)
    delta, new = tree_delta(git, anchor, sha)
    with tempfile.TemporaryDirectory() as tmp:
        judge_tree(api, git, repo, pull, anchor, before, sha, delta, new, report, Path(tmp))
    parts = push_parts(args, machine_ids(args.hipep_machines))
    for key in WINDOWS_JOBS:
        if not parts[key]:
            report.jobs[key] = (False, NOT_RUN)
        elif report.reasons:
            report.jobs[key] = (False, "the push carries nothing")
        else:
            report.jobs[key] = carried_job(anchor, parts[key])
    report.new_models = models_of(args.new_models)
    chat = [key for key in ANCHOR_REPORTS if report.jobs[key][0]]
    if chat:
        # What the anchor tested on Windows, from its reports: the new
        # models' hammers, and for the nightly net (anchor_windows).
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = newest_artifacts(api.artifacts(str(rid)))
            found = {label: report_results(api, artifacts, label, Path(tmp))
                     for key in chat for label in ANCHOR_REPORTS[key]}
        report.anchor_windows = {
            "hammered": ordered(m for key in chat for m in hammered(found[f"windows-{key}-chat"] or [])),
            "api": api_models(found.get("windows-xrt") or [])}
        for key in chat:
            if report.new_models and WINDOWS_JOBS[key][1][1] in parts[key]:
                kept, why = hammers_kept(key, anchor, found[f"windows-{key}-chat"], report.new_models)
                if not kept:
                    report.jobs[key] = (False, why)
    if any(carried for carried, _ in report.jobs.values()):
        report.verdict = "carry"
    elif not report.reasons:
        why = [f"{JOB_NAMES[k]}: {w}" for k, (_, w) in report.jobs.items() if w != NOT_RUN]
        report.reasons.append(f"no Windows job this push runs is carried ({'; '.join(why)})" if why else
                              "this push runs no Windows NPU test job")
    return report


JOB_NAMES = {"xrt": "Test Windows XRT", "hrx": "Test Windows HRX", "hipep": "Test Windows HIPEP",
             "source": "Test Windows models-from-source"}


def carried_keys(report: Report) -> list[str]:
    return [k for k in WINDOWS_JOBS if report.jobs.get(k, (False, ""))[0]]


def summary_line(report: Report) -> str:
    """The one line for the log."""
    if report.verdict == "error":
        return f"carried push: nothing carried, it cannot be judged: {'; '.join(report.reasons)}"
    if report.verdict == "no-carry":
        of = f" (pull request #{report.pull.number})" if report.pull else ""
        return f"carried push: nothing carried{of}: {'; '.join(report.reasons)}"
    a = report.anchor
    keys = carried_keys(report)
    runs = [f"{JOB_NAMES[k]} ({report.jobs[k][1]})" for k in WINDOWS_JOBS
            if k not in keys and k in report.jobs and report.jobs[k][1] != NOT_RUN]
    swap = f", from swap commit {report.swap[:10]}" if report.swap else ""
    return (f"carried push: pull request #{report.pull.number}'s run {a.run['id']} (head {a.head[:10]}) vouches for "
            f"{', '.join(JOB_NAMES[k] for k in keys)}: what differs from what it tested is {report.docs} "
            f"documentation file(s) and {report.swapped} of the {report.staged} file(s) it staged{swap}"
            + (f"; still runs {', '.join(runs)}" if runs else ""))


def as_json(report: Report, sha: str) -> str:
    """The whole report as one line of JSON (REPORT_ARTIFACT)."""
    a = report.anchor
    data = {"verdict": report.verdict, "reasons": report.reasons, "sha": sha,
            "pr": report.pull.number if report.pull else None,
            "anchor": {"run": a.run["id"], "head": a.head, "merge": a.merge,
                       "created": a.created.strftime("%Y-%m-%dT%H:%M:%SZ")} if a else None,
            "swap": report.swap, "staged": report.staged, "delta_files": len(report.delta),
            "delta_swapped": report.swapped, "delta_docs": report.docs, "delta": report.delta[:100],
            "jobs": {k: {"carried": c, "why": why} for k, (c, why) in report.jobs.items()},
            "new_models": report.new_models, "anchor_windows": report.anchor_windows}
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def markdown(report: Report, repository: str) -> str:
    """The changes job's step summary."""
    a = report.anchor
    keys = carried_keys(report)
    if report.verdict == "carry":
        url = f"https://github.com/{repository}/actions/runs/{a.run['id']}"
        swap = (f"{report.swapped} of the {report.staged} dev-kit file(s) it staged (swap commit "
                f"`{report.swap[:10]}`)" if report.swap else f"{report.swapped} dev-kit file(s) it staged")
        lines = [f"### Carried push: {', '.join(JOB_NAMES[k] for k in keys)} skipped", "",
                 f"This push bypassed the merge queue and holds the tree pull request #{report.pull.number}'s "
                 f"[run {a.run['id']}]({url}) tested (head `{a.head[:10]}`) but for {report.docs} documentation "
                 f"file(s) and {swap}, byte for byte, so each Windows job that run passed is skipped here:", ""]
        lines += [f"- {JOB_NAMES[k]}: not run by this push" if why == NOT_RUN else
                  f"- {JOB_NAMES[k]}: {'skipped' if c else 'runs'}: {why}" for k, (c, why) in report.jobs.items()]
        lines += ["", "Every Linux job runs. Re-run all jobs runs the Windows jobs too; CI_PUSH_WIN_CARRY \"off\" (a "
                  "repository variable) runs them on every push."]
    else:
        title = "nothing carried" if report.verdict == "no-carry" else "not judged"
        lines = [f"### Carried push: {title}", ""] + [f"- {r}" for r in report.reasons]
        lines += ["", "Every Windows NPU test job this push selects runs."]
    return "\n".join(lines) + "\n"


def cmd_judge(args, api, now: datetime) -> int:
    if args.event == "merge_group":
        return cmd_queue(args, api, now)
    started = time.monotonic()
    sha, before = args.sha, args.before
    try:
        for name, value in (("--sha", sha), ("--before", before)):
            if not ds.SHA1.match(value or ""):
                raise ds.SwapError(f"{name} {value!r} is no commit id")
        api = api or Api(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                         deadline=started + JUDGE_SECONDS)
        attempt = int(args.run_attempt) if str(args.run_attempt).isdigit() else 1
        report = judge(api, ds.Git(Path(args.repo_root)), args.repository, sha, before, attempt, args, now)
    except Exception as exc:  # noqa: BLE001 -- carrying nothing is always safe
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        report = Report("error", [what])
    print(summary_line(report))
    line = as_json(report, sha)
    print(f"push_carry: {line}")
    keys = carried_keys(report) if report.verdict == "carry" else []
    outputs = {k: "true" if k in keys else "" for k in WINDOWS_JOBS}
    outputs["anchor"] = str(report.anchor.run["id"]) if keys else ""
    outputs["pr"] = str(report.pull.number) if keys else ""
    try:
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(line + "\n", encoding="utf-8")
        if args.summary:
            with open(args.summary, "a", encoding="utf-8") as fh:
                fh.write(markdown(report, args.repository))
        if args.github_output:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as fh:
                fh.writelines(f"{k}={v}\n" for k, v in outputs.items())
    except (OSError, KeyError, ValueError) as exc:
        print(f"::warning::carried push: cannot write the report, step summary or outputs: {exc!r}")
    return 0


# ── queue: the merge queue carry ─────────────────────────────────────────────

# How old the anchor of a merge queue entry may be (the anchors of the 29
# entries of 12-14..12-27 that held their pull request's tested tree were
# 0.3 to 2.5 hours old), and the paths whose difference from the anchor's
# tree lets the judge read on (documentation and the swapped binaries):
# any other stops it at once, as on about 3 of 4 entries.
QUEUE_MAX_AGE = timedelta(hours=48)
QUEUE_SWAPPED = re.compile(r"^src/(lib|xclbins)/")
# The code that writes the selection records it compares (the NPU scope,
# what it reads its answers from, devkit_stage.py's manifests, the jobs
# that pass them on): the pull request's own copy wrote its run's, so a
# change to it carries nothing. test_push_carry.py checks it holds
# npu_scope.py's DECIDERS.
RECORD_WRITERS = re.compile(r"^\.github/(script/ci/(npu_scope|changes|ci_select|platform_hunks|devkit_stage)\.py$"
                            r"|ci/manifest\.yml$|actions/detect-changes/|workflows/build-and-test\.yml$)")
# The selection records: the NPU scope's report (npu_scope.py
# selection_record), which the changes job uploads as this artifact, and
# the schema this reads (npu_scope.py's, which its merge queue scope reads
# with this file's code: 2 added the opt-in, which this does not read).
SCOPE_ARTIFACT = "npu-scope"
SCOPE_FILE = "report.json"
RECORD_SCHEMA = 2
# What an entry may carry: each part of the split test jobs it may skip
# (key -> its job in build-and-test.yml, its name in the jobs API, its
# part), its single jobs (the models-from-source jobs; Test Windows HIPEP,
# a job per kind of machine), and the jobs whose if: skips an entry that
# carries each part of them it runs. Test Windows XRT's and HRX's chat
# parts never carry: they hold the queue's Windows pressure hammer
# (CI_PRESSURE_WIN_HAMMER), which no pull request's run has.
QUEUE_PARTS = {
    "lin-xrt-chat": ("test-lin-xrt-portable", "Test Linux XRT portable (chat)", "chat"),
    "lin-xrt-rest": ("test-lin-xrt-portable", "Test Linux XRT portable", "rest"),
    "lin-hrx-chat": ("test-lin-hrx-portable", "Test Linux HRX portable (chat)", "chat"),
    "lin-hrx-rest": ("test-lin-hrx-portable", "Test Linux HRX portable", "rest"),
    "win-xrt-rest": ("test-win-xrt", "Test Windows XRT", "rest"),
    "win-hrx-rest": ("test-win-hrx", "Test Windows HRX", "rest"),
}
QUEUE_HAMMERED = {"win-xrt-chat": "Test Windows XRT (chat)", "win-hrx-chat": "Test Windows HRX (chat)"}
# Nor does Test Linux HRX portable's chat part while Test Windows HRX does
# not run on the entry (win-hrx-runs "false", the Windows HRX gate): it then
# holds the entry's one HRX hammer, which the merge queue's scope keeps
# (npu_scope.py queue_scope).
QUEUE_ONE_HRX_HAMMER = "lin-hrx-chat"
QUEUE_SINGLES = {"lin-source": ("test-lin-source-portable", "Test Linux models-from-source portable"),
                 "win-source": ("test-win-source", "Test Windows models-from-source"),
                 "win-hipep": ("test-win-hipep", "")}
QUEUE_JOBS = {"lin-xrt": "test-lin-xrt-portable", "lin-hrx": "test-lin-hrx-portable",
              "lin-source": "test-lin-source-portable", "win-hipep": "test-win-hipep",
              "win-source": "test-win-source"}
# The chat part's suites besides chat with a panel and api (npu_test run.py
# CHAT_PANEL_EXTRA, which PART_RUNS repeats; test_push_carry.py checks).
CHAT_PANEL_EXTRA = ("asr", "embedding", "rerank", "decision")
# The record's values that must be equal between the entry and the anchor
# for a part (its job's suites, a subset, aside), by kind of job; and those
# whose entry's set must be one the anchor's held.
PORTABLE_EQUAL = ("tier", "panel", "test-models-list", "test-models", "test-models-api")
HIPEP_EQUAL = ("tier", "hipep", "hipep-smoke", "hipep-core-only", "hipep-families", "hipep-models",
               "test-models-list", "test-models-hipep")
SOURCE_EQUAL = ("tier", "source", "test-models-list", "test-models-source")


@dataclass
class QueueReport:
    verdict: str       # carry, no-carry or error
    reasons: list = field(default_factory=list)
    pull: Optional[Pull] = None
    anchor: Optional[Anchor] = None
    # key of QUEUE_PARTS, QUEUE_HAMMERED or QUEUE_SINGLES -> (carried, why),
    # for each the entry runs; QUEUE_JOBS key -> carried.
    parts: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    # The anchor's packages, when the entry tests them: (run id, its merge
    # commit, which the Windows packages' names carry); why not otherwise.
    reuse: Optional[tuple] = None
    reuse_why: str = ""
    swap: str = ""
    staged: int = 0
    delta: list = field(default_factory=list)
    swapped: int = 0
    docs: int = 0
    # The parts an earlier attempt of the anchor failed (never carried).
    masked: list = field(default_factory=list)


def suite_names(value: Optional[str]) -> list[str]:
    """A suites output's suites ("all": every one, changes.SUITES)."""
    value = (value or "").strip()
    if value == "all":
        return list(changes.SUITES)
    return [s.strip() for s in value.split(",") if s.strip() and s.strip() != "none"]


def part_names(suites: Optional[str], part: str, panel: str) -> list[str]:
    """The suites a part of a split test job runs (npu_test run.py
    part_suites, with the panel the workflow passes: none with a Test
    models line)."""
    names = suite_names(suites)
    chat = {"chat", *CHAT_PANEL_EXTRA} if panel and "api" in names else {"chat"}
    return [n for n in names if (n in chat) == (part == "chat")]


def part_view(o: dict, staged: dict, key: str) -> Optional[dict]:
    """What a part (QUEUE_PARTS, QUEUE_HAMMERED) or a single job
    (QUEUE_SINGLES) tests on a run, from its selection record's outputs (o)
    and the selection its staging recorded (staged: devkit_stage.py's
    outputs, {} when it staged nothing), as build-and-test.yml passes them
    to it (its PART_RUNS, if: and Test step); None when it tests nothing
    there. Values are strings, but suites, a list."""
    line = o.get("test-models-list", "")
    stage = staged.get("staged") == "true"
    if key in ("lin-source", "win-source"):
        if o.get("source") != "true" or (line and not o.get("test-models-source")):
            return None
        return {k: o.get(k, "") for k in SOURCE_EQUAL}
    if key == "win-hipep":
        if o.get("hipep") != "true":
            return None
        return {k: o.get(k, "") for k in HIPEP_EQUAL}
    if line and not o.get("test-models"):
        return None
    hrx = "hrx" in key
    if key.startswith("lin-xrt"):
        suites = staged.get("suites") if stage else (o.get("lin-xrt-suites") or o.get("suites"))
    elif key.startswith("win-xrt"):
        suites = staged.get("suites") if stage else (o.get("win-xrt-suites") or o.get("suites"))
    else:
        suites = staged.get("hrx-suites") if stage else o.get("hrx-suites")
    # The HRX jobs split plainly (PART_RUNS has no panel clause; their
    # suites never hold api), and a Test models line drops the panel.
    panel = "" if line or hrx else o.get("panel", "")
    names = part_names(suites, key.rsplit("-", 1)[1], panel)
    if not names:
        return None
    pick = (lambda name: staged.get(name, "")) if stage else (lambda name: o.get(name, ""))
    required = o.get("test-models") or (pick("hrx-required" if hrx else "required") if stage else o.get("new-models", ""))
    view = {**{k: o.get(k, "") for k in PORTABLE_EQUAL}, "suites": names, "required": required,
            "asr-full": o.get("asr-full", "")}
    if not line:
        view.update({"families": pick("families"), "one-model-families": pick("one-model-families"),
                     "kernel-models": pick("kernel-models"), "families-only": o.get("families-only", "")})
    if not hrx:
        view["api-modules"] = o.get("api-modules", "")
    if key == "lin-xrt-rest":
        view["api-extra"] = o.get("lin-xrt-api-extra", "")
    return view


def listed(value) -> set:
    return set(value) if isinstance(value, list) else {v.strip() for v in str(value or "").split(",") if v.strip()}


def view_held(entry: dict, anchor: dict) -> str:
    """"" when every case the entry's view of a part tests the anchor's
    tested too; else the first value that says not: suites, families,
    kernel models, required models, api modules and api stand-ins a subset
    (one model of a family one the anchor tested whole or one model of),
    families-only none or the same, asr-full false or both, and the rest
    equal."""
    for key, value in entry.items():
        held = anchor.get(key, "")
        if key in ("suites", "families", "kernel-models", "required", "api-modules", "api-extra"):
            ok = listed(value) <= listed(held)
        elif key == "one-model-families":
            ok = listed(value) <= listed(held) | listed(anchor.get("families", ""))
        elif key == "families-only":
            ok = value == held or value == "true"
        elif key == "asr-full":
            ok = value != "true" or held == "true"
        else:
            ok = value == held
        if not ok:
            return f"its {key} ({', '.join(sorted(listed(value))) or 'none'}) is not one the run's ({held or 'none'}) holds"
    return ""


def read_record(data) -> Optional[dict]:
    """The selection record of an NPU scope report (its "selection"); None
    when it has none of RECORD_SCHEMA."""
    record = data.get("selection") if isinstance(data, dict) else None
    if not (isinstance(record, dict) and record.get("schema") == RECORD_SCHEMA
            and isinstance(record.get("outputs"), dict) and isinstance(record.get("switches"), dict)):
        return None
    return record


def switch_values(record: dict) -> dict:
    return {k: str(v).strip().lower() for k, v in record["switches"].items()}


def attempt_failures(api, anchor: Anchor) -> set:
    """The jobs an earlier attempt of the anchor's run ran and did not pass
    (its latest attempt passed them, a re-run masking a draw that failed:
    #1686's 51855112099 failed Linux XRT chat on N-1721 in attempt 1 and
    passed it in attempt 2): failed, timed out, or cancelled once a runner
    had taken them (ran_npu), which is how GitHub concludes a job its
    timeout-minutes stops (Test Linux XRT portable and Test Windows XRT of
    50453376837 at 600 minutes, Test Windows HIPEP (stx-halo) of
    50454370889 at 160). One cancelled while it waited ran nothing."""
    latest = int(anchor.run.get("run_attempt") or 1)
    failed: set = set()
    for attempt in range(1, latest):
        failed |= {str(j.get("name")) for j in api.attempt_jobs(str(anchor.run["id"]), attempt)
                   if isinstance(j, dict) and ran_npu(j) and j.get("conclusion") not in ("success", "skipped")}
    return failed


def anchor_packages(api, anchor: Anchor, now: datetime) -> tuple[Optional[tuple], str]:
    """((run id, merge commit), "") when the anchor's four portable packages
    can stand in for the entry's (reuse_main.py's rules: every build job the
    NPU test jobs install from passed, every artifact is there with more
    than MIN_LIFETIME left, its Windows ones named for the anchor's merge
    commit, the run's github.sha); (None, why not) otherwise."""
    import reuse_main
    rid = anchor.run["id"]
    for prefix in reuse_main.BUILD_JOBS:
        mine = [j for j in anchor.jobs if isinstance(j, dict) and str(j.get("name", "")).startswith(prefix)]
        if not mine or any(j.get("conclusion") != "success" for j in mine):
            return None, f"run {rid}'s {prefix} job did not pass, or did not run"
    have = newest_artifacts(api.artifacts(str(rid)))
    for pattern in reuse_main.ARTIFACTS:
        name = pattern.format(sha=anchor.merge)
        art = have.get(name)
        expires = cv.parse_time((art or {}).get("expires_at"))
        if art is None or art.get("expired") or expires is None or expires - now < reuse_main.MIN_LIFETIME:
            return None, f"run {rid}'s artifact {name} is missing or expires within {reuse_main.MIN_LIFETIME}"
    return (rid, anchor.merge), ""


def queue_entry(api, git: ds.Git, repo: str, queue_ref: str) -> tuple[Optional[Pull], str]:
    """(the pull request a merge queue entry's ref names, "") when it is
    open, into main of repo, from a branch of repo, with a head; (None, why
    not) otherwise."""
    m = QUEUE_BRANCH.match((queue_ref or "").removeprefix("refs/heads/"))
    if not m:
        return None, f"the merge queue ref {queue_ref or '(none)'} names no pull request"
    p = api.pull(int(m.group(1)))
    head = p.get("head") or {}
    pull = Pull(int(m.group(1)), str(head.get("sha") or ""), str(head.get("ref") or ""),
                str((head.get("repo") or {}).get("full_name") or ""))
    if p.get("state") != "open" or p.get("merged_at"):
        return None, f"pull request #{pull.number} is not open"
    if (p.get("base") or {}).get("ref") != "main" or ((p.get("base") or {}).get("repo") or {}).get("full_name") != repo:
        return None, f"pull request #{pull.number} is not into main of {repo}"
    if pull.head_repo != repo:
        return None, f"pull request #{pull.number} is from a fork ({pull.head_repo or 'deleted'})"
    if not ds.SHA1.match(pull.head):
        return None, f"pull request #{pull.number} names no head commit"
    return pull, ""


def judge_queue(api, git: ds.Git, repo: str, sha: str, base: str, attempt: int, args,
                now: datetime) -> QueueReport:
    """The merge queue carry's verdict (see the docstring): B2's rules on
    the entry's commit, then each part on its own, then the packages."""
    report = QueueReport("no-carry")
    if attempt > 1:
        report.reasons.append(f"this is attempt {attempt} of the run: Re-run all jobs asks for every test again")
        return report
    parents = git.parents(sha)
    if parents != [base]:
        report.reasons.append(f"the entry is not one commit on {base[:10]} ({sha[:10]}'s parents: "
                              f"{', '.join(p[:10] for p in parents) or 'none'})")
        return report
    pull, why = queue_entry(api, git, repo, args.queue_ref)
    if pull is None:
        report.reasons.append(why)
        return report
    report.pull = pull
    git.run("fetch", "--quiet", "--no-tags", "origin", pull.head, check=False)
    if not git.rev(pull.head):
        report.reasons.append(f"pull request #{pull.number}'s head {pull.head[:10]} cannot be fetched")
        return report
    anchor, rejected, stop = find_anchor(api, git, repo, pull, now, QUEUE_MAX_AGE)
    if anchor is None:
        why = rejected[:SHOWN] + ([f"and {len(rejected) - SHOWN} more"] if len(rejected) > SHOWN else []) + (
            [stop] if stop else [])
        report.reasons.append(f"no run of pull request #{pull.number} can vouch for the entry (newest first: "
                              f"{'; '.join(why)})" if why else
                              f"pull request #{pull.number} has no run in the last {age_text(QUEUE_MAX_AGE)}")
        return report
    report.anchor = anchor
    rid = anchor.run["id"]
    main_then, why = tested_main(git, anchor, base, "the entry's base")
    if main_then is None:
        report.reasons.append(why)
        return report
    # The early stop: a difference from the tree the anchor tested that is
    # neither documentation nor a swapped binary carries nothing, and
    # nothing more is read.
    delta, new = tree_delta(git, anchor, sha)
    code = [path for path in delta if not (changes.is_non_code(path) or QUEUE_SWAPPED.match(path))]
    if code:
        report.reasons.append(f"{len(code)} of the {len(delta)} file(s) that differ from what run {rid} tested are "
                              f"code: {', '.join(code[:SHOWN])}{', ...' if len(code) > SHOWN else ''}")
        return report
    writers = sorted({path for _, path in git.changes(main_then, anchor.merge) if RECORD_WRITERS.match(path)})
    if writers:
        report.reasons.append(f"pull request #{pull.number} changes the code that records what a run tests "
                              f"({', '.join(writers[:SHOWN])}): run {rid}'s record is its own copy's")
    run_id = str(args.run_id or "")
    report.reasons += queue_problems(api, pull, anchor, exclude=int(run_id) if run_id.isdigit() else None)
    report.reasons += verdict_problems(git, anchor, main_then, now)
    with tempfile.TemporaryDirectory() as tmp:
        entries, stage_sel = judge_tree(api, git, repo, pull, anchor, base, sha, delta, new, report, Path(tmp))
    if report.reasons:
        return report
    with tempfile.TemporaryDirectory() as tmp:
        artifact = newest_artifacts(api.artifacts(str(rid))).get(SCOPE_ARTIFACT)
        record = read_record(read_artifact(api, artifact, SCOPE_FILE, MAX_REPORT_BYTES, Path(tmp)))
    # The tree is the anchor's: its packages stand in for the entry's,
    # whatever its parts carry, but an MSI smoke test (msi not "false": an
    # MSI input changed, or no answer, which runs it) needs this run's own
    # Windows XRT build, and the model-extension builds of a change that
    # builds models-from-source (source not "false", or no answer) take
    # this run's own portable packages, as "Find main's packages" has it.
    if (args.msi or "").strip() != "false":
        report.reuse_why = "the entry smoke-tests its MSI (msi not false), which needs this run's own Windows XRT build"
    elif (args.source or "").strip() != "false":
        report.reuse_why = ("the entry builds models-from-source (source not false), whose model-extension builds "
                            "take this run's own portable packages")
    else:
        report.reuse, report.reuse_why = anchor_packages(api, anchor, now)
    try:
        mine = read_record(json.loads(Path(args.scope_report).read_text(encoding="utf-8"))) if args.scope_report else None
    except (OSError, ValueError):
        mine = None
    if mine is None or record is None:
        which = "this entry's" if mine is None else f"run {rid}'s"
        report.reasons.append(f"{which} selection record (the NPU scope's report) is missing or unreadable, so no "
                              "part is known to be one the run tested")
    elif switch_values(mine) != switch_values(record):
        moved = sorted(k for k in switch_values(mine) | switch_values(record)
                       if switch_values(mine).get(k) != switch_values(record).get(k))
        report.reasons.append(f"switches changed since run {rid} ({', '.join(moved)}): it ran with other settings")
    elif entries and stage_sel.get("staged") != "true":
        report.reasons.append(f"run {rid} staged dev-kit files and its staging manifests record no selection (an "
                              "older devkit_stage.py), so what its portable test jobs tested is not known")
    if report.reasons:
        report.verdict = "carry" if report.reuse else "no-carry"
        return report
    masked = attempt_failures(api, anchor)
    machines = machine_ids(args.hipep_machines)
    anchor_kinds = {str(j.get("name"))[len("Test Windows HIPEP ("):-1] for j in anchor.jobs
                    if isinstance(j, dict) and str(j.get("name")).startswith("Test Windows HIPEP (")
                    and j.get("conclusion") not in ("skipped", None)}
    for key in (*QUEUE_PARTS, *QUEUE_HAMMERED, *QUEUE_SINGLES):
        view = part_view(mine["outputs"], {}, key)
        if key == "win-hipep" and not machines:
            view = None
        if key in ("lin-source", "win-source") and view is not None and mine["outputs"].get("source-tests") == "false" \
                and switch_values(mine).get("CI_SOURCE_TESTS") != "always":
            view = None
        if key.startswith("win-hrx") and mine["outputs"].get("win-hrx-runs") == "false":
            view = None
        if view is None:
            continue
        if key in QUEUE_HAMMERED:
            report.parts[key] = (False, "it holds the merge queue's Windows pressure hammer, which no pull request's "
                                        "run has")
            continue
        if key == QUEUE_ONE_HRX_HAMMER and mine["outputs"].get("win-hrx-runs") == "false" \
                and mine["outputs"].get("lin-hrx-hammer") != "off":
            report.parts[key] = (False, "it holds this entry's one HRX pressure hammer, which the merge queue's scope "
                                        "keeps while Test Windows HRX does not run here (win-hrx-runs false)")
            continue
        names = ([HIPEP_JOB.format(m) for m in machines] if key == "win-hipep"
                 else [QUEUE_PARTS[key][1]] if key in QUEUE_PARTS else [QUEUE_SINGLES[key][1]])
        if any(n in masked for n in names):
            report.parts[key] = (False, f"run {rid} did not pass {' or '.join(n for n in names if n in masked)} in "
                                        "an earlier attempt (it failed, timed out, or was cancelled once it ran): a "
                                        "re-run's pass is no second draw to carry")
            report.masked += [n for n in names if n in masked]
            continue
        theirs = part_view(record["outputs"], stage_sel, key)
        if theirs is None:
            report.parts[key] = (False, f"run {rid} tested nothing there")
            continue
        why = view_held(view, theirs)
        if not why and key == "win-hipep" and mine["outputs"].get("hipep-models") and set(machines) != anchor_kinds:
            why = (f"the change gives models new weights and its kinds of machine ({', '.join(machines)}) are not "
                   f"the run's ({', '.join(sorted(anchor_kinds)) or 'none'}): which kind tests them moved")
        if why:
            report.parts[key] = (False, why)
            continue
        report.parts[key] = carried_job(anchor, names)
    for key, jid in QUEUE_JOBS.items():
        mine_parts = [k for k in report.parts if k == key or k.startswith(key + "-")]
        report.jobs[key] = bool(mine_parts) and all(report.parts[k][0] for k in mine_parts)
    if any(carried for carried, _ in report.parts.values()) or report.reuse:
        report.verdict = "carry"
    return report


def queue_line(report: QueueReport) -> str:
    """The one line for the log."""
    if report.verdict == "error" or not report.anchor:
        what = "it cannot be judged" if report.verdict == "error" else "no anchor"
        return f"queue carry: nothing carried ({what}): {'; '.join(report.reasons)}"
    carried = [k for k, (c, _) in report.parts.items() if c]
    reuse = (f"tests run {report.reuse[0]}'s packages" if report.reuse
             else f"builds its own packages ({report.reuse_why or 'no carry'})")
    kept = [f"{k} ({why})" for k, (c, why) in report.parts.items() if not c]
    return (f"queue carry: pull request #{report.pull.number}'s run {report.anchor.run['id']} vouches for "
            f"{', '.join(carried) or 'no part'}; the entry {reuse}"
            + (f"; still runs {'; '.join(kept)}" if kept else "")
            + (f"; {'; '.join(report.reasons)}" if report.reasons else ""))


def queue_json(report: QueueReport, sha: str) -> str:
    a = report.anchor
    data = {"verdict": report.verdict, "reasons": report.reasons, "sha": sha,
            "pr": report.pull.number if report.pull else None,
            "anchor": {"run": a.run["id"], "head": a.head, "merge": a.merge,
                       "created": a.created.strftime("%Y-%m-%dT%H:%M:%SZ")} if a else None,
            "parts": {k: {"carried": c, "why": why} for k, (c, why) in report.parts.items()},
            "jobs": report.jobs, "reuse": list(report.reuse) if report.reuse else None,
            "reuse_why": report.reuse_why, "masked": report.masked, "swap": report.swap, "staged": report.staged,
            "delta_files": len(report.delta), "delta_swapped": report.swapped, "delta_docs": report.docs,
            "delta": report.delta[:100]}
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def queue_outputs(report: QueueReport) -> dict:
    """The step's outputs: each part and job key "true" when carried, else
    empty; anchor and pr when anything is; reuse-run and reuse-sha when
    the packages are. An error carries nothing."""
    ok = report.verdict == "carry"
    out = {k: "true" if ok and report.parts.get(k, (False, ""))[0] else "" for k in (*QUEUE_PARTS, *QUEUE_SINGLES)}
    out.update({k: "true" if ok and report.jobs.get(k) else "" for k in QUEUE_JOBS})
    out["anchor"] = str(report.anchor.run["id"]) if ok else ""
    out["pr"] = str(report.pull.number) if ok else ""
    out["reuse-run"] = str(report.reuse[0]) if ok and report.reuse else ""
    out["reuse-sha"] = str(report.reuse[1]) if ok and report.reuse else ""
    return out


def queue_markdown(report: QueueReport, repository: str) -> str:
    """The changes job's step summary."""
    if report.verdict != "carry":
        lines = ["### Queue carry: nothing carried", ""] + [f"- {r}" for r in report.reasons]
        return "\n".join(lines + ["", "This entry runs and builds what it selects."]) + "\n"
    a = report.anchor
    url = f"https://github.com/{repository}/actions/runs/{a.run['id']}"
    lines = [f"### Queue carry: pull request #{report.pull.number}'s [run {a.run['id']}]({url})", "",
             f"This entry holds the tree that run tested (head `{a.head[:10]}`) but for {report.docs} documentation "
             f"file(s) and {report.swapped} of the {report.staged} dev-kit file(s) it staged, byte for byte.", ""]
    lines += [f"- {k}: {'skipped (carried)' if c else 'runs'}: {why}" for k, (c, why) in report.parts.items()]
    packages = "that run's (reuse-run)" if report.reuse else f"its own: {report.reuse_why}"
    lines.append(f"- packages: {packages}")
    lines += [f"- {r}" for r in report.reasons]
    lines += ["", "Every part it does not carry runs. Re-run all jobs runs them all; CI_MQ_CARRY \"off\" (a repository "
              "variable) carries nothing on any entry."]
    return "\n".join(lines) + "\n"


def cmd_queue(args, api, now: datetime) -> int:
    started = time.monotonic()
    sha, base = args.sha, args.base
    try:
        for name, value in (("--sha", sha), ("--base", base)):
            if not ds.SHA1.match(value or ""):
                raise ds.SwapError(f"{name} {value!r} is no commit id")
        api = api or Api(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                         deadline=started + JUDGE_SECONDS)
        attempt = int(args.run_attempt) if str(args.run_attempt).isdigit() else 1
        report = judge_queue(api, ds.Git(Path(args.repo_root)), args.repository, sha, base, attempt, args, now)
    except Exception as exc:  # noqa: BLE001 -- carrying nothing is always safe
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        report = QueueReport("error", [what])
    print(queue_line(report))
    line = queue_json(report, sha)
    print(f"push_carry: {line}")
    outputs = queue_outputs(report)
    try:
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(line + "\n", encoding="utf-8")
        if args.summary:
            with open(args.summary, "a", encoding="utf-8") as fh:
                fh.write(queue_markdown(report, args.repository))
        if args.github_output:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as fh:
                fh.writelines(f"{k}={v}\n" for k, v in outputs.items())
    except (OSError, KeyError, ValueError) as exc:
        print(f"::warning::queue carry: cannot write the report, step summary or outputs: {exc!r}")
    return 0


# ── the reports ──────────────────────────────────────────────────────────────

def results_of(report) -> list:
    """A results.json's results that name a model, each a dict; [] for
    anything else."""
    items = report.get("results") if isinstance(report, dict) else None
    return [r for r in items or [] if isinstance(r, dict) and isinstance(r.get("model"), str)
            and MODEL.match(r["model"])]


def ordered(models) -> list[str]:
    return list(dict.fromkeys(models))


def hammered(results: list) -> list[str]:
    """The models whose pressure hammer ran (HAMMERED)."""
    return ordered(r["model"] for r in results if r.get("suite") == "pressure" and r.get("case") == "hammer"
                   and r.get("status") in HAMMERED)


def hammer_skipped(results: list) -> list[str]:
    """The models whose hammer the Windows pressure rule skipped."""
    return ordered(r["model"] for r in results if r.get("suite") == "pressure" and r.get("case") == "hammer"
                   and r.get("status") == "skip" and str(r.get("detail") or "").startswith(WINDOWS_HAMMER_SKIP))


def api_models(results: list) -> list[str]:
    """The models the api suite ran cases on."""
    return ordered(r["model"] for r in results if r.get("suite") == "api" and r.get("status") in RAN)


def tested_models(results: list) -> list[str]:
    """The models any suite ran cases on (setup's pulls aside)."""
    return ordered(r["model"] for r in results if r.get("suite") != "setup" and r.get("status") in RAN)


def nightly_api_models() -> set:
    """The nightly's own api models (npu_test plan.py SUITE_MODELS), whose
    core and os cases its Windows XRT job runs; none when the harness
    cannot be read."""
    try:
        sys.path.insert(0, str(HERE.parent))
        from npu_test import plan  # noqa: E402
        return set(plan.SUITE_MODELS["api"]["full"] or [])
    except Exception:  # noqa: BLE001 -- then none is left out
        return set()


@dataclass
class Push:
    """What one push run's reports say."""
    run: dict
    carried: dict = field(default_factory=dict)      # key -> True, from its REPORT_ARTIFACT
    pressure: list = field(default_factory=list)     # (model, why it was not hammered on Windows)
    api: list = field(default_factory=list)          # Linux XRT's api models, when xrt was carried
    # What its anchor tested on Windows on the same tree (REPORT_ARTIFACT's
    # anchor_windows), when it carried Test Windows XRT or HRX, or, for a
    # pinned queue-tested push (PINNED_ARTIFACT), what its merge_group run
    # hammered on Windows (that run's tree is the push's).
    anchor_hammered: set = field(default_factory=set)
    anchor_api: set = field(default_factory=set)
    queue_tested: bool = False


def read_artifact(api, artifact: Optional[dict], member: str, limit: int, tmp: Path):
    """The JSON of one member of an artifact; None when there is no such
    artifact (not uploaded, expired, too large) or its zip or JSON is
    unreadable. A download that fails raises SwapError: any API error
    leaves the net empty."""
    if not ds.usable(artifact, MAX_TEST_ARTIFACT_BYTES):
        return None
    dest = tmp / f"{artifact['id']}.zip"
    try:
        api.download_artifact(artifact["id"], dest, MAX_TEST_ARTIFACT_BYTES)
        try:
            return json.loads(ds.read_zip_member(dest, member, None, limit).decode("utf-8"))
        except (ds.SwapError, ValueError):
            return None
    finally:
        dest.unlink(missing_ok=True)


def model_set(items) -> set:
    """The model ids of a report's list (anything else: none)."""
    return {m for m in items if isinstance(m, str) and MODEL.match(m)} if isinstance(items, list) else set()


def read_push(api, run: dict, tmp: Path) -> Push:
    """One push run's carried jobs and what its anchor tested on Windows,
    the models its Linux chat jobs hammered and its Windows chat jobs did
    not (and why), and its Linux XRT api models when its Windows XRT job
    was carried."""
    push = Push(run)
    artifacts = newest_artifacts(api.artifacts(str(run["id"])))
    carry = read_artifact(api, artifacts.get(REPORT_ARTIFACT), REPORT_FILE, MAX_REPORT_BYTES, tmp)
    if isinstance(carry, dict) and isinstance(carry.get("jobs"), dict):
        push.carried = {k: True for k, v in carry["jobs"].items()
                        if k in WINDOWS_JOBS and isinstance(v, dict) and v.get("carried") is True}
        tested = carry.get("anchor_windows") if push.carried else None
        if isinstance(tested, dict):
            push.anchor_hammered, push.anchor_api = model_set(tested.get("hammered")), model_set(tested.get("api"))
    pin = read_artifact(api, artifacts.get(PINNED_ARTIFACT), REPORT_FILE, MAX_REPORT_BYTES, tmp)
    push.queue_tested = isinstance(pin, dict) and pin.get("pinned") is True

    def results(label: str) -> list:
        return report_results(api, artifacts, label, tmp) or []

    linux = ordered(m for label in LINUX_CHAT for m in hammered(results(label)))
    if linux:
        on_windows: set = set()
        skipped: set = set()
        for label in WINDOWS_CHAT:
            found = results(label)
            on_windows |= set(hammered(found))
            skipped |= set(hammer_skipped(found))
        mq_run = str(pin.get("mq_run") or "") if push.queue_tested else ""
        if mq_run.isdigit():
            # The merge_group run that tested this tree hammered these on Windows.
            queued = newest_artifacts(api.artifacts(mq_run))
            for label in WINDOWS_CHAT:
                push.anchor_hammered |= set(hammered(report_results(api, queued, label, tmp) or []))
        for model in linux:
            if model in on_windows:
                continue
            why = ("skipped on Windows" if model in skipped
                   else "Windows chat carried" if push.carried.get("xrt") or push.carried.get("hrx")
                   else QUEUE_TESTED if push.queue_tested
                   else NO_RESULT)
            push.pressure.append((model, why))
    if push.carried.get("xrt"):
        push.api = api_models(results(LINUX_XRT_REST))
    return push


def families():
    """model -> its family, for spread: src/model_list.json's details.family
    (the checkout's), or the model's name without its tag when the catalog
    does not say."""
    try:
        catalog = changes.load_catalog((HERE.parents[2] / changes.MODEL_LIST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        catalog = {}
    return lambda model: changes.family_of(catalog.get(model) or {}) or model.split(":", 1)[0]


def spread(models: list, family) -> list:
    """models, one of each family before a second of any: in rounds, each
    taking the next model of every family, the families in the order their
    first model comes."""
    groups: dict = {}
    for m in models:
        groups.setdefault(family(m), []).append(m)
    out: list = []
    for i in range(max(map(len, groups.values()), default=0)):
        out += [g[i] for g in groups.values() if i < len(g)]
    return out


def ranked(ranks: dict, family) -> list:
    """The models of ranks (model -> its rank, lowest first; in the order
    the newest push first names them), each rank spread by family."""
    return [m for r in sorted(set(ranks.values())) for m in spread([m for m in ranks if ranks[m] == r], family)]


def is_weekly(run: dict) -> bool:
    return run.get("event") == "schedule" and run.get("display_title") == WEEKLY_TITLE


def nightly_window(api, run_id: str) -> tuple[datetime, datetime]:
    """(when the previous nightly was created, when this one was)."""
    this = api.run(run_id)
    end = cv.parse_time(this.get("created_at"))
    if end is None:
        raise ds.SwapError(f"run {run_id} names no creation time")
    earlier = [cv.parse_time(r.get("created_at"))
               for r in api.workflow_runs({"event": "schedule", "branch": "main"}, MAX_SCHEDULE_RUNS)
               if isinstance(r, dict) and str(r.get("id")) != str(run_id) and not is_weekly(r)]
    earlier = [t for t in earlier if t is not None and t < end]
    if not earlier:
        raise ds.SwapError(f"no earlier nightly is among the last {MAX_SCHEDULE_RUNS} schedule runs")
    return max(earlier), end


@dataclass
class Net:
    pressure_first: list = field(default_factory=list)
    api_extra_core: list = field(default_factory=list)
    pushes: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    window: tuple = ()


def nightly(api, run_id: str, deadline: Optional[float] = None) -> Net:
    """The nightly net (see the docstring)."""
    net = Net()
    start, end = nightly_window(api, run_id)
    net.window = (start, end)
    runs = api.workflow_runs({"event": "push", "branch": "main",
                              "created": f"{start - RUN_SLACK:%Y-%m-%dT%H:%M:%SZ}..{end:%Y-%m-%dT%H:%M:%SZ}"},
                             MAX_PUSHES)
    if len(runs) >= MAX_PUSHES:
        net.notes.append(f"{len(runs)} push runs listed, the most it lists: older ones are not read")
    pushes, running = [], []
    for r in runs:
        if not (isinstance(r, dict) and r.get("event") == "push" and r.get("head_branch") == "main"
                and isinstance(r.get("id"), int)):
            continue
        created = cv.parse_time(r.get("created_at"))
        if created is None or created >= end:
            continue
        if r.get("status") != "completed":
            running.append(r["id"])
            continue
        done = cv.parse_time(r.get("updated_at"))
        if done is not None and done < start:
            continue
        pushes.append((created, r))
    if running:
        net.notes.append(f"{len(running)} push run(s) still running, left to the next nightly: "
                         f"{', '.join(str(i) for i in sorted(running)[:SHOWN])}")
    pushes.sort(key=lambda x: (x[0], x[1]["id"]), reverse=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (_, run) in enumerate(pushes):
            # The newest pushes first: out of time, what is read stands.
            if deadline is not None and time.monotonic() > deadline:
                net.notes.append(f"out of time: {len(pushes) - i} older push run(s) not read")
                break
            net.pushes.append(read_push(api, run, Path(tmp)))
    family, own = families(), nightly_api_models()
    ranks: dict = {}
    for p in net.pushes:
        for m, why in p.pressure:
            rank = 2 if m in p.anchor_hammered else 1 if why in (NO_RESULT, QUEUE_TESTED) else 0
            ranks[m] = min(ranks.get(m, rank), rank)
    net.pressure_first = ranked(ranks, family)[:PRESSURE_FIRST]
    ranks = {}
    for p in net.pushes:
        for m in p.api:
            if m not in own:
                rank = 1 if m in p.anchor_api else 0
                ranks[m] = min(ranks.get(m, rank), rank)
    net.api_extra_core = ranked(ranks, family)[:API_EXTRA_CORE]
    return net


def nightly_markdown(net: Net) -> str:
    lines = ["### Nightly net: what pushes left untested on Windows", ""]
    if net.window:
        lines += [f"Push runs of main that completed since the previous nightly ({net.window[0]:%Y-%m-%d %H:%M} "
                  f"UTC) and were created before this one ({net.window[1]:%Y-%m-%d %H:%M} UTC): "
                  f"{len(net.pushes)} read.", ""]
    lines.append(f"- Windows pressure first (Test Windows XRT and HRX, chat): "
                 f"{', '.join(net.pressure_first) or 'none'}")
    lines.append(f"- api core cases on Windows XRT (rest), beside the nightly's own api models: "
                 f"{', '.join(net.api_extra_core) or 'none'}")
    lines.append("- Each list: one model of a family before a second, the newest push first; ranked last, a "
                 "model whose Windows chat jobs left no result or that a pinned queue-tested push hammered on "
                 "Linux alone, and last of all one the carried push's pull request run or the queue-tested "
                 "push's merge_group run already tested on Windows.")
    for p in net.pushes:
        anchored = sorted((p.anchor_hammered | p.anchor_api) & ({m for m, _ in p.pressure} | set(p.api)))
        tested = "its merge_group run" if p.queue_tested else "its pull request's run"
        what = ([f"hammered on Linux, not on Windows: {', '.join(f'{m} ({why})' for m, why in p.pressure)}"]
                if p.pressure else []) + (
            [f"Windows jobs carried: {', '.join(JOB_NAMES[k] for k in p.carried)}"] if p.carried else []) + (
            ["queue-tested, its pull request pinned by a Test models line"] if p.queue_tested else []) + (
            [f"Linux XRT api models: {', '.join(p.api)}"] if p.api else []) + (
            [f"{tested} tested on Windows: {', '.join(anchored)}"] if anchored else [])
        if what:
            lines.append(f"- push run {p.run['id']} ({str(p.run.get('head_sha') or '')[:10]}): {'; '.join(what)}")
    lines += [f"- {n}" for n in net.notes]
    return "\n".join(lines) + "\n"


def cmd_nightly(args, api) -> int:
    started = time.monotonic()
    try:
        if not str(args.run_id).isdigit():
            raise ds.SwapError(f"--run-id {args.run_id!r} is no number")
        api = api or Api(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                         deadline=started + NIGHTLY_SECONDS + 30)
        net = nightly(api, str(args.run_id), deadline=started + NIGHTLY_SECONDS)
    except Exception as exc:  # noqa: BLE001 -- the nightly runs as before
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        net = Net(notes=[f"no nightly net: {what}"])
    print(f"nightly net: Windows pressure first: {', '.join(net.pressure_first) or 'none'}; api core on Windows "
          f"XRT: {', '.join(net.api_extra_core) or 'none'} ({len(net.pushes)} push run(s) read"
          + (f"; {'; '.join(net.notes)}" if net.notes else "") + ")")
    try:
        if args.summary:
            with open(args.summary, "a", encoding="utf-8") as fh:
                fh.write(nightly_markdown(net))
        if args.github_output:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as fh:
                fh.write(f"pressure-first={','.join(net.pressure_first)}\n")
                fh.write(f"api-extra-core={','.join(net.api_extra_core)}\n")
    except (OSError, KeyError) as exc:
        print(f"::warning::nightly net: cannot write the step summary or outputs: {exc!r}")
    return 0


# ── notice ───────────────────────────────────────────────────────────────────

def local_results(reports: Path, label: str) -> list:
    """This run's report of one label (summary downloads npu-test-* into
    reports/<artifact name>/); [] when there is none."""
    path = reports / f"{REPORT_PREFIX}{label}" / RESULTS
    try:
        return results_of(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return []


def notice_text(args) -> str:
    """The notice of a carried push: the anchor, the jobs, and the models
    whose Windows run it left to the nightly, read from this run's reports
    (summary's, under --reports)."""
    keys = [k for k in WINDOWS_JOBS if getattr(args, k) == "true"]
    reports = Path(args.reports)
    # The Linux twins of the carried XRT and HRX jobs ran the same selection
    # on the same tree (Test Windows HIPEP and models-from-source have
    # none): their models are those whose Windows run waits for the nightly.
    labels = [f"linux-{k}-portable{part}" for k in ("xrt", "hrx") if k in keys for part in ("-chat", "")]
    deferred = ordered(m for label in labels for m in tested_models(local_results(reports, label)))
    windows = set()
    for label in WINDOWS_CHAT:
        windows |= set(hammered(local_results(reports, label)))
    pressure = [m for m in ordered(m for label in LINUX_CHAT for m in hammered(local_results(reports, label)))
                if m not in windows] if {"xrt", "hrx"} & set(keys) else []
    api = api_models(local_results(reports, LINUX_XRT_REST)) if "xrt" in keys else []
    url = f"{args.server_url}/{args.repository}/actions/runs/{args.anchor}"
    jobs = " and ".join(JOB_NAMES[k] for k in keys)
    msg = (f"The merge queue did not test {args.sha}, the merge of pull request #{args.pr}, and it holds the tree "
           f"that pull request's run {args.anchor} ({url}) tested but for that run's verified dev-kit swap and "
           f"documentation. That run passed {jobs}, so this push skipped {'it' if len(keys) == 1 else 'them'} "
           "(CI_PUSH_WIN_CARRY); its Linux jobs ran as on any push.")
    if deferred:
        def listed(models: list) -> str:
            return ", ".join(models[:8]) + (f" and {len(models) - 8} more" if len(models) > 8 else "")
        msg += (f" Left to the nightly: the Windows runs of the {len(deferred)} model(s) this push tested on Linux "
                f"({listed(deferred)}).")
        if api or pressure:
            msg += (" The nightly net's candidates from this push (it takes up to "
                    f"{API_EXTRA_CORE} and {PRESSURE_FIRST} from the pushes since the last nightly, one model of a "
                    "family before a second, the newest push first and those this pull request's run tested on "
                    "Windows last, less the nightly's own api models): " + " and ".join(
                        ([f"the api core cases on Windows XRT of {listed(api)}"] if api else [])
                        + ([f"the Windows pressure hammer of {listed(pressure)}"] if pressure else [])) + ".")
    return msg + " Re-run all jobs runs the skipped jobs on this push."


def cmd_notice(args) -> int:
    try:
        for name in ("anchor", "pr"):
            if not str(getattr(args, name)).isdigit():
                raise ValueError(f"--{name} {getattr(args, name)!r} is no number")
        if not ds.SHA1.match(args.sha or ""):
            raise ValueError(f"--sha {args.sha!r} is no commit id")
        if not any(getattr(args, k) == "true" for k in WINDOWS_JOBS):
            raise ValueError("no Windows job was carried")
        msg = notice_text(args)
    except ValueError as exc:
        print(f"::warning::carried push: no notice: {exc}")
        return 0
    print(f"::notice title=Carried push::{msg}")
    if args.summary:
        try:
            with open(args.summary, "a", encoding="utf-8") as fh:
                fh.write(f"> [!NOTE]\n> {msg}\n")
        except OSError as exc:
            print(f"::warning::carried push: cannot write the step summary: {exc!r}")
    return 0


# ── pinned ───────────────────────────────────────────────────────────────────

@dataclass
class Pinned:
    pinned: bool
    reasons: list = field(default_factory=list)
    # One per commit of the push: {"commit", "pr", "run", "line", "from"}:
    # the merge_group run whose head it is, its pull request, the Test
    # models line that entry tested (its tags; None without one), and
    # where that was read: "record", that run's selection record, or
    # "description", the pull request's description at the push, when the
    # record cannot be read.
    pulls: list = field(default_factory=list)
    # Why each record that could not be read was not (the description was
    # read instead): the step prints a notice of each.
    fallbacks: list = field(default_factory=list)


def tested_line(api, run_id, tmp: Path) -> tuple[Optional[list], str]:
    """(the models of the Test models line a merge_group run tested, [] for
    none, "") as its selection record holds it (its npu-scope artifact, the
    newest of that name, read_record: test-models-list, in the line's order,
    each it marks (full api) followed by changes.FULL_API_MARK, which this
    drops), or (None, why it cannot be read): no run, no such artifact
    (the run tested nothing, or its NPU scope step failed), one that does
    not read (expired, too large, another schema), a record of another
    event's run, or a list that is no list of model ids. An API error
    raises."""
    if not isinstance(run_id, int):
        return None, "no merge_group run is known"
    artifact = newest_artifacts(api.artifacts(str(run_id))).get(SCOPE_ARTIFACT)
    if artifact is None:
        return None, f"merge_group run {run_id} has no {SCOPE_ARTIFACT} artifact"
    record = read_record(read_artifact(api, artifact, SCOPE_FILE, MAX_REPORT_BYTES, tmp))
    if record is None:
        return None, (f"merge_group run {run_id}'s {SCOPE_ARTIFACT} artifact holds no selection record of schema "
                      f"{RECORD_SCHEMA} (expired, unreadable, or another copy's)")
    if record.get("event") != "merge_group":
        return None, f"merge_group run {run_id}'s selection record is of a {record.get('event') or 'no'} run"
    value = record["outputs"].get("test-models-list")
    if not isinstance(value, str):
        return None, f"merge_group run {run_id}'s selection record holds no Test models line"
    models = [m.strip().removesuffix(changes.FULL_API_MARK) for m in value.split(",") if m.strip()]
    if not all(MODEL.match(m) for m in models):
        return None, f"merge_group run {run_id}'s selection record holds a Test models line that does not read"
    return models, ""


def pinned(api, git: ds.Git, sha: str, before: str) -> Pinned:
    """Whether a queue-tested push merged a pull request with a Test models
    line (see the docstring): the line its merge queue entry tested, as its
    merge_group run's selection record holds it (tested_line), else, and
    saying so, its description now. SwapError on anything it cannot
    tell."""
    if not (ds.SHA1.match(before or "") and before.strip("0")):
        raise ds.SwapError(f"the push has no commit before it ({before or 'none'})")
    commits = git.run("rev-list", "--first-parent", "--reverse", f"{before}..{sha}").split()
    if not commits or commits[-1] != sha:
        raise ds.SwapError(f"{sha[:10]} is no descendant of {before[:10]} on its first-parent history")
    if len(commits) > MAX_PINNED_COMMITS:
        raise ds.SwapError(f"the push holds {len(commits)} commits, more than the merge queue merges at once")
    out = Pinned(False)
    for commit in commits:
        runs = [r for r in api.workflow_runs({"event": "merge_group", "head_sha": commit}, 30)
                if isinstance(r, dict) and r.get("head_sha") == commit]
        numbers = sorted({n for n in (queue_pull(r) for r in runs) if n is not None})
        if len(numbers) != 1:
            raise ds.SwapError(f"commit {commit[:10]} is the head of {len(numbers) or 'no'} merge queue entries' "
                               "runs, so which pull request it merged is not known")
        run = max((r["id"] for r in runs if isinstance(r.get("id"), int) and queue_pull(r) == numbers[0]), default=None)
        # The line the entry tested, which an edit of the description since
        # (it starts no run) does not change; an API error falls back too.
        try:
            with tempfile.TemporaryDirectory() as tmp:
                listed, why = tested_line(api, run, Path(tmp))
        except ds.SwapError as exc:
            listed, why = None, f"merge_group run {run}'s selection record cannot be read ({exc})"
        if listed is not None:
            tags, where = listed or None, "record"
        else:
            body = (api.pull(numbers[0]) or {}).get("body") or ""
            try:
                tags = changes.models_line_tags(str(body))
            except changes.ModelsLineError as exc:
                raise ds.SwapError(f"pull request #{numbers[0]}'s Test models line does not read ({exc})") from None
            where = "description"
            out.fallbacks.append(f"{why}, so pull request #{numbers[0]}'s description, read now, tells its Test models "
                                 "line, which may have been edited since its merge queue entry ran")
        out.pulls.append({"commit": commit, "pr": numbers[0], "run": run, "line": tags, "from": where})
        if tags is not None:
            out.pinned = True
            how = (f"as merge_group run {run} recorded the line it tested" if where == "record"
                   else "as its description reads now")
            out.reasons.append(f"pull request #{numbers[0]} (merged as {commit[:10]}) names its models ({how}): "
                               f"Test models: {', '.join(tags[:SHOWN])}{', ...' if len(tags) > SHOWN else ''}")
    if not out.pinned:
        out.reasons.append(f"no pull request of the push's {len(commits)} commit(s) has a Test models line (as its "
                           "merge queue entry recorded it, else its description): each entry ran its pull request's "
                           "selection")
    out.reasons += out.fallbacks
    return out


def cmd_pinned(args, api) -> int:
    started = time.monotonic()
    try:
        for name, value in (("--sha", args.sha),):
            if not ds.SHA1.match(value or ""):
                raise ds.SwapError(f"{name} {value!r} is no commit id")
        api = api or Api(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                         deadline=started + JUDGE_SECONDS)
        found = pinned(api, ds.Git(Path(args.repo_root)), args.sha, args.before)
    except Exception as exc:  # noqa: BLE001 -- running the Linux tests is always safe
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        found = Pinned(True, [f"it cannot be told whether a merged pull request names its models ({what}), so the "
                              "Linux NPU test jobs run"])
    mq_run = str(args.mq_run or "")
    data = {"pinned": found.pinned, "reasons": found.reasons, "pulls": found.pulls, "sha": args.sha,
            "mq_run": int(mq_run) if mq_run.isdigit() else None}
    print(f"queue-merged Test models lines: pinned={str(found.pinned).lower()}: {'; '.join(found.reasons)}")
    for why in found.fallbacks:
        print(f"::notice title=Queue-merged Test models lines::{' '.join(why.split())}")
    print(f"push_carry: {json.dumps(data, separators=(',', ':'), sort_keys=True)}")
    # What the merge queue tested of such a pull request: its entry ran the
    # listed models alone, and their chat suite alone only where the merge
    # queue's scope found that its pull request's run's selection record
    # held the entry's (npu_scope.py queue_scope); with the description
    # read instead, the line may not even be the one it tested (the
    # fallback's reason says so).
    note = (f"This push runs the Linux NPU test jobs (the whole pr tier): {'; '.join(found.reasons)}. A merge queue "
            "entry with a Test models line runs the listed models alone, and their chat suite alone where its pull "
            "request's run's selection record holds its selection (CI_MQ_SCOPE)."
            if found.pinned else f"This push runs no NPU test job: {'; '.join(found.reasons)}.")
    try:
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(data, separators=(",", ":"), sort_keys=True) + "\n",
                                         encoding="utf-8")
        if args.summary:
            with open(args.summary, "a", encoding="utf-8") as fh:
                fh.write(f"### Queue-merged Test models lines\n\n{note}\n")
        if args.github_output:
            with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as fh:
                fh.write(f"pinned={str(found.pinned).lower()}\n")
    except (OSError, KeyError) as exc:
        print(f"::warning::queue-merged Test models lines: cannot write the report, step summary or outputs: {exc!r}")
    return 0


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv: Optional[list] = None, api=None, now: Optional[datetime] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge", help="whether a bypass push carries its pull request's Windows verdict")
    j.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or ds.DEFAULT_REPO)
    j.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""), help="the push (github.sha)")
    j.add_argument("--before", default="", help="main before the push (github.event.before)")
    j.add_argument("--run-attempt", default="1")
    j.add_argument("--repo-root", default=".", help="the changes job's clone")
    j.add_argument("--suites", default=None, help="changes' suites for the push")
    j.add_argument("--hrx-suites", default=None, help="changes' hrx-suites for the push")
    j.add_argument("--source", default=None, help="changes' source for the push")
    j.add_argument("--hipep", default=None, help="changes' hipep for the push")
    j.add_argument("--hipep-machines", default=None, help="\"Pick HIPEP machines\"' matrix for the push")
    j.add_argument("--new-models", default="", help="changes' new-models for the push (comma-separated)")
    # A merge queue entry's (--event merge_group: the merge queue carry).
    j.add_argument("--event", default="push", choices=("push", "merge_group"))
    j.add_argument("--base", default="", help="the entry's base (merge_group.base_sha)")
    j.add_argument("--queue-ref", default="", help="the entry's ref (merge_group.head_ref), which names its pull "
                                                  "request")
    j.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""), help="this run, which the entry's "
                                                                              "queue runs leave out")
    j.add_argument("--scope-report", default="", help="this run's NPU scope report, its selection record")
    j.add_argument("--msi", default="", help="changes' msi: \"true\" builds this run's own packages")
    j.add_argument("--report", default="", help="write the report (JSON) here")
    j.add_argument("--summary", default="", help="append the Markdown here (the step summary)")
    j.add_argument("--github-output", action="store_true")
    n = sub.add_parser("nightly", help="the nightly net's lists")
    n.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or ds.DEFAULT_REPO)
    n.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    n.add_argument("--summary", default="")
    n.add_argument("--github-output", action="store_true")
    t = sub.add_parser("notice", help="summary's notice of a carried push")
    t.add_argument("--reports", default="reports", help="where summary downloaded the npu-test-* artifacts")
    t.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or ds.DEFAULT_REPO)
    t.add_argument("--server-url", default=os.environ.get("GITHUB_SERVER_URL") or "https://github.com")
    t.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""))
    t.add_argument("--anchor", default="")
    t.add_argument("--pr", default="")
    for key in WINDOWS_JOBS:
        t.add_argument(f"--{key}", default="", help=f"changes' win-carried-{key}")
    t.add_argument("--summary", default="")
    q = sub.add_parser("pinned", help="whether a queue-tested push merged a pull request with a Test models line")
    q.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or ds.DEFAULT_REPO)
    q.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""), help="the push (github.sha)")
    q.add_argument("--before", default="", help="main before the push (github.event.before)")
    q.add_argument("--mq-run", default="", help="the merge_group run that tested the push (changes mq-run)")
    q.add_argument("--repo-root", default=".", help="the changes job's clone")
    q.add_argument("--report", default="")
    q.add_argument("--summary", default="")
    q.add_argument("--github-output", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "judge":
        return cmd_judge(args, api, now or datetime.now(timezone.utc))
    if args.command == "nightly":
        return cmd_nightly(args, api)
    if args.command == "pinned":
        return cmd_pinned(args, api)
    return cmd_notice(args)


if __name__ == "__main__":
    sys.exit(main())
