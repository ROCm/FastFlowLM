#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The HIPEP full-tier cadence: whether tonight's nightly runs the full tier
of the HIPEP machine kinds that have full-every-days in
.github/hipep-machines.json (the STX Halo: every 7 days), and a release's
warning when that tier last ran days ago.

    hipep_cadence.py --repository <owner/name> --run-id <id> [--mode nightly|release]
                     [--repo <dir>] [--head <rev>] [--config <file>] [--github-output]
                     [--summary <file>]

Why: the STX Halo's Test Windows HIPEP job ran the chat, api and shutdown
suites on every oga-hipep model and then benched them, 5 to 7 hours every
night (4991 runner-minutes over the 14 nightlies of 12-14..12-27), and the
nightly's verdict waited for it: without it the run ends about 3.7 hours
sooner (the median). It failed or was cancelled on 27 of the 39 nightlies
of 11-20..12-28, and no failure only it found led to a product fix. The
shared runners' panel (npu-runners: the pr tier's models, nightly) is not
affected: it alone caught #1586 and #1643.

nightly (Build and Test's changes job, its step "HIPEP full-tier cadence",
on the 17 6 * * * schedule while CI_HALO_FULL is not "nightly"). For each
enabled kind with full-every-days, its last full run is the newest earlier
nightly (Build and Test's schedule runs of main created before this run,
but the weekly packaging run, WEEKLY_TITLE; the newest WALK of them, or
full-every-days if more) whose latest attempt ran Test Windows HIPEP
(<id>), its Test step (TEST_STEP) included, to success or failure; a
dispatch's full tier does not count. One cancelled, skipped or still
running, one whose Test step did not end in success or failure (the
package's download or set-up, or the runner's, failed first), and a failure
whose annotations say its runner was lost (LOST, as ci_alert.py's
INFRA_ANNOTATIONS), count as not run: a night lost to a shutdown signal
(12-01, 12-19) is run again the next night, and so is one a re-run has not
ended yet (ci-alert.yml re-runs a lost runner's job, which takes up to 660
minutes). A failure in the Test step counts as a full run, whatever broke
it: a driver update that cut a model's run short (#1680) fails a case as a
product fault does, and only a person tells the two apart. A re-run of that
job that passes then stands as the night's run; a dispatch with tier full,
or CI_HALO_FULL set to nightly, runs the full tier sooner. "Earlier" and
the ages count from this run's creation time (run_created), not the clock,
so a re-run of an older nightly ("Re-run all jobs", days later) reads the
nightlies before that night, as its first attempt did, and not the ones
after it, whose commits its own lacks. The kind is due when
  - no such run is found;
  - that run is at least full-every-days old, less SLACK_DAYS for the
    schedule's delays (both runs' creation times, UTC): weekly, on the
    weekday it last ran;
  - or since its commit (git diff from its head_sha to --head, in the
    changes job's clone: the whole history, blob:none):
    (a) the hip-ep and OGA runtime changed: a file under src/common/oga/
        or src/include/oga/ (BACKEND), where oga_runtime_install.cpp and
        .hpp pin the hip-ep and OGA packages (#1555 and #1647 re-pinned
        them);
    (b) an oga-hipep catalog entry (changes.runs_on_gpu) was added, removed
        or edited whose size is larger than every other enabled kind's
        max-model-gb, so only this kind holds it (#1490 edited the 42 GB
        qwen4-oga-hipep:35b-a3b);
    (c) the changes would run the kind on the pr tier: changes.decide() on
        them, as a push, gives hipep_models, hipep_families and
        hipep_smoke, and hipep_machines.standby() on the enabled kinds
        keeps the kind for them, for a reason other than that no other
        kind runs (new weights, a model larger than the others hold). A
        kind that is not on standby runs on the pr tier whenever HIPEP
        does, so then any change that runs HIPEP.
Any error (the API, git, a decision, running out of SECONDS) makes the kind
due: the cadence fails open, and a warning (title "HIPEP full-tier
cadence") says why, so a step that fails open night after night is seen.
Outputs (--github-output): due, "false" when no kind with full-every-days
is due and "true" otherwise (also when no kind has it); note, one line: per
kind its last full run's URL, short sha and age, and what makes it due, or
"not due" and when it is; next, the UTC date its full tier runs next at the
latest (this run's date when due). --summary appends the note to the step
summary, headed "Due" or "Not due", so a night without the full tier says
when it last ran and when it runs next. The changes job's "Pick HIPEP
machines" passes --cadence-due false to hipep_machines.py on the nightly
only when due is "false", and leaves the kinds out then unless no other
kind would run: anything else (an error, a crash, the step's time limit,
which leave the outputs empty) runs the full tier.

release (the same step, on a release: release.yml calls Build and Test
with release true). Only the last full run of each such kind, found as
above from the nightlies before now: when it is more than
RELEASE_STALE_DAYS old, or none is found, a warning (title "STX Halo full
tier stale" for stx-halo) says that the tag's run tests only the pr tier's
HIPEP panel, so the kind's other models were last tested then; that the
warning does not hold the release back (the release publishes once its
own tests pass); and how to test them before the release is announced: a
dispatch of Build and Test on main with tier full, whose Test Windows
HIPEP (<id>) to check, as this warning reads nightlies only. It never
fails and writes no output.

--repo, --head and --config (by default the checkout this file is in, its
HEAD and its .github/hipep-machines.json) let a replay judge another night;
with --run-id empty, the nightlies before now count (a replay of a night
that has no run).
Standard library only. The GitHub calls go through Api (devkit_swap.Api, its
retries, with the token in GH_TOKEN), which the tests replace; changes.py
and hipep_machines.py are imported from this directory, so python3 -I runs
it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as day_time, timedelta, timezone
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import devkit_swap as ds  # noqa: E402
import hipep_machines as hm  # noqa: E402

REPO_ROOT = HERE.parents[2]
WORKFLOW = "build-and-test.yml"
# build-and-test.yml's run-name for the weekly packaging run, a schedule run
# that tests no product suite (ci_alert.py WEEKLY_TITLE; the tests check the
# two agree).
WEEKLY_TITLE = "Build and Test (weekly packaging)"
# Test Windows HIPEP's job name for a kind (build-and-test.yml test-win-hipep).
JOB = "Test Windows HIPEP ({})"
# How many earlier nightlies are read for the last full run, at the least
# (full-every-days, when larger), and how many runs a page of the list holds.
WALK = 12
RUNS_PER_PAGE = 20
MAX_PAGES = 3
# Conclusions that ran the job to an end.
RAN = ("success", "failure")
# Test Windows HIPEP's step that runs the suites (build-and-test.yml; the
# tests check the name). A job whose Test step did not end in success or
# failure ran no tier, whatever the job's conclusion: one that failed to
# download or prepare the package, or to set up its runner, skips it.
TEST_STEP = "Test"
# A failed job whose runner was lost, as ci_alert.py's INFRA_ANNOTATIONS
# reads its annotations: it did not run the tier to an end.
LOST = re.compile(r"lost communication with the server|runner has received a shutdown signal", re.I)
# The schedule's delays: a run created at 06:29 one week and 06:44 the next.
SLACK_DAYS = 0.5
# The nightly's cron ('17 6 * * *'), for the date a kind is due next.
NIGHTLY_AT = day_time(6, 17)
# The hip-ep and OGA runtime: its pins (oga_runtime_install.cpp and .hpp)
# and the rest of the oga-hipep backend, the files changes.py's
# GPU_BACKEND_CODE names (the tests hold the two to the same files).
BACKEND = ("src/common/oga/", "src/include/oga/")
# A release warns when the last full run is older than this.
RELEASE_STALE_DAYS = 2
# The step has 3 minutes; past this the API refuses and the kind is due.
SECONDS = 150
# The release warning's title, by kind (another kind's is "HIPEP <id>").
TITLES = {"stx-halo": "STX Halo"}


class Api(ds.Api):
    """devkit_swap.Api (its retries, and run(): GET actions/runs/<id>) and
    the calls this script makes. Past the deadline (a time.monotonic()
    value) a call raises SwapError instead. The tests replace it with a
    fake of the same methods."""

    def __init__(self, repo: str, token: str, deadline: Optional[float] = None):
        super().__init__(repo, token)
        self.deadline = deadline

    def _get(self, path: str, params: Optional[dict] = None):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise ds.SwapError(f"out of time before GitHub API {path}")
        return super()._get(path, params)

    def schedule_runs(self, page: int) -> list:
        """A page of Build and Test's schedule runs of main, newest first."""
        data = self._get(f"actions/workflows/{WORKFLOW}/runs",
                         {"event": "schedule", "branch": "main", "per_page": RUNS_PER_PAGE, "page": page})
        runs = data.get("workflow_runs") if isinstance(data, dict) else None
        if not isinstance(runs, list):
            raise ds.SwapError("GitHub API workflow runs: unexpected answer")
        return runs

    def jobs_page(self, run_id, page: int) -> list:
        """A page of a run's latest-attempt jobs (ds.JOBS_PER_PAGE: a large
        run's 100 answer 502)."""
        data = self._get(f"actions/runs/{int(run_id)}/jobs",
                         {"filter": "latest", "per_page": ds.JOBS_PER_PAGE, "page": page})
        jobs = data.get("jobs") if isinstance(data, dict) else None
        if not isinstance(jobs, list):
            raise ds.SwapError(f"GitHub API run {run_id} jobs: unexpected answer")
        return jobs

    def annotations(self, job_id) -> list:
        data = self._get(f"check-runs/{int(job_id)}/annotations", {"per_page": 50})
        if not isinstance(data, list):
            raise ds.SwapError(f"GitHub API job {job_id} annotations: unexpected answer")
        return data


def parse_time(value) -> Optional[datetime]:
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def is_weekly(run: dict) -> bool:
    return run.get("event") == "schedule" and run.get("display_title") == WEEKLY_TITLE


def run_created(api, run_id: str, now: datetime) -> datetime:
    """This run's creation time (GET actions/runs/<id>; a re-run keeps
    it), from which the nightlies before it and the ages count; now when
    there is no run id (a replay)."""
    if not str(run_id or "").strip():
        return now
    data = api.run(str(run_id))
    created = parse_time(data.get("created_at")) if isinstance(data, dict) else None
    if created is None:
        raise ds.SwapError(f"GitHub API run {run_id}: no creation time")
    return created


def nightlies(api, run_id: str, before: datetime, want: int) -> list:
    """The newest want nightlies created before this run (before, its
    creation time: run_created), newest first: Build and Test's schedule
    runs of main but run_id and the weekly run."""
    out: list = []
    for page in range(1, MAX_PAGES + 1):
        runs = api.schedule_runs(page)
        for r in runs:
            if not (isinstance(r, dict) and r.get("event") == "schedule" and r.get("head_branch") == "main"
                    and isinstance(r.get("id"), int)) or str(r["id"]) == str(run_id) or is_weekly(r):
                continue
            created = parse_time(r.get("created_at"))
            if created is not None and created < before:
                out.append((created, r))
        if len(out) >= want or len(runs) < RUNS_PER_PAGE:
            break
    out.sort(key=lambda x: (x[0], x[1]["id"]), reverse=True)
    return [r for _, r in out[:want]]


def find_job(api, run_id, name: str) -> Optional[dict]:
    """The run's latest-attempt job of that name, read page by page until
    it is found; None when the run has none."""
    for page in range(1, 40):
        jobs = api.jobs_page(run_id, page)
        for job in jobs:
            if isinstance(job, dict) and job.get("name") == name:
                return job
        if len(jobs) < ds.JOBS_PER_PAGE:
            break
    return None


@dataclass
class Last:
    run: dict
    job: dict
    created: datetime

    @property
    def sha(self) -> str:
        return str(self.run.get("head_sha") or "")

    def shown(self, now: datetime) -> str:
        return (f"{self.run.get('html_url') or self.run.get('id')} ({self.sha[:10]}, "
                f"{age_days(self.created, now):.1f} days ago, {self.job.get('conclusion')})")


def age_days(then: datetime, now: datetime) -> float:
    return (now - then).total_seconds() / 86400


def step_conclusions(job: dict) -> tuple:
    """The conclusion of the job's TEST_STEP ("" when it lists none), and
    the first step that failed ("" when none did): the jobs API lists each
    job's steps."""
    steps = [s for s in job.get("steps") or [] if isinstance(s, dict)]
    test = next((str(s.get("conclusion") or s.get("status") or "") for s in steps if s.get("name") == TEST_STEP), "")
    failed = next((str(s.get("name")) for s in steps if s.get("conclusion") == "failure"), "")
    return test, failed


def last_full(api, runs: list, kind: str, passed: list) -> Optional[Last]:
    """The newest of runs (nightlies, newest first) whose latest attempt
    ran the kind's Test Windows HIPEP job to an end, its TEST_STEP
    included; passed gets a line for each run passed over that had the
    job."""
    name = JOB.format(kind)
    for r in runs:
        job = find_job(api, r["id"], name)
        if job is None:
            continue
        conclusion = job.get("conclusion")
        if job.get("status") != "completed" or conclusion not in RAN:
            passed.append(f"nightly {r['id']} ({str(r.get('created_at'))[:10]}): {name} "
                          f"{conclusion or job.get('status')}, not run to an end")
            continue
        test, failed = step_conclusions(job)
        if test not in RAN:
            passed.append(f"nightly {r['id']} ({str(r.get('created_at'))[:10]}): {name} {conclusion} with its "
                          f"{TEST_STEP} step {test or 'not listed'}" + (f" (it failed in {failed})" if failed else "")
                          + ": no tier ran")
            continue
        if conclusion == "failure":
            notes = " ".join(str(a.get("message") or "") for a in api.annotations(job.get("id"))
                             if isinstance(a, dict))
            if LOST.search(notes):
                passed.append(f"nightly {r['id']} ({str(r.get('created_at'))[:10]}): {name} lost its runner")
                continue
        created = parse_time(r.get("created_at"))
        if created is None:
            raise ds.SwapError(f"nightly {r['id']} names no creation time")
        return Last(r, job, created)
    return None


def size_gb(entry: Optional[dict]) -> float:
    size = (entry or {}).get("size")
    return size / 1e9 if isinstance(size, (int, float)) and not isinstance(size, bool) else 0.0


def backend_change(files: list) -> Optional[str]:
    """(a): the hip-ep and OGA runtime changed."""
    hit = [f for f in files if f.startswith(BACKEND)]
    if not hit:
        return None
    return (f"the hip-ep and OGA runtime changed since ({len(hit)} file{'s' if len(hit) > 1 else ''} under "
            f"{' or '.join(BACKEND)}: {', '.join(hit[:3])}{', ...' if len(hit) > 3 else ''})")


def only_kind_entry(kind: dict, machines: list, base_text: Optional[str],
                    head_text: Optional[str]) -> Optional[str]:
    """(b): an oga-hipep catalog entry only this kind holds was added,
    removed or edited."""
    if base_text is None or head_text is None:
        raise ds.SwapError(f"{changes.MODEL_LIST} unreadable on {'its base' if base_text is None else 'the head'}")
    base, head = changes.load_catalog(base_text), changes.load_catalog(head_text)
    others = [m for m in machines if m["enabled"] and m["id"] != kind["id"]]
    for mid in sorted(set(base) | set(head)):
        before, after = base.get(mid), head.get(mid)
        if before == after or not any(e is not None and changes.runs_on_gpu(mid, e) for e in (before, after)):
            continue
        size = max(size_gb(before), size_gb(after))
        if all(0 < o["max-model-gb"] < size for o in others):
            what = "added" if before is None else "removed" if after is None else "edited"
            held = "more than the other kinds hold" if others else "no other kind is enabled"
            return f"the catalog entry of {mid} ({size:.0f} GB, {held}) was {what} since"
    return None


def push_selection(git: changes.Git, files: list, head_text: str, repo: Path) -> Optional[tuple]:
    """changes.decide() on files, as a push: (hipep_models, hipep_families,
    hipep_smoke's models), or None when the push would run no HIPEP."""
    # As changes.py's main(): the head's engines table, else the checkout's.
    engines_text = git.show("head", changes.DEVKIT_ENGINES)
    if engines_text is None:
        try:
            engines_text = (repo / changes.DEVKIT_ENGINES).read_text(encoding="utf-8")
        except OSError:
            engines_text = None
    engines = changes.DevkitEngines.parse(engines_text)
    d = changes.decide(files, git, head_text, engines, changes.engine_library_files(engines, repo), repo)
    d.push = True
    out = d.outputs()
    if out["hipep"] != "true":
        return None
    split = lambda v: [x for x in v.split(",") if x]  # noqa: E731
    return out["hipep_models"], set(split(out["hipep_families"])), split(out["hipep_smoke"])


def pr_tier_reason(kind: dict, machines: list, selection: Optional[tuple], head_text: str) -> Optional[str]:
    """(c): why the push's selection would run the kind on the pr tier, as
    hipep_machines.standby() decides it on the enabled kinds (its reasons
    by kind, not its lines' wording); None when it would not run it, or for
    no reason but that no other kind runs (hm.NO_OTHER_KIND). A kind it
    keeps for any other reason, or none it names, is a trigger."""
    if selection is None:
        return None
    changed, families, models = selection
    chosen, _ = hm.pick(machines, "")
    reasons: dict = {}
    kept, _ = hm.standby(chosen, "pr", changed, families, models, head_text, reasons=reasons)
    if kind["id"] not in {m["id"] for m in kept}:
        return None
    if not kind["standby"]:
        return "the changes since run Test Windows HIPEP, which runs it on the pr tier (no standby)"
    why = reasons.get(kind["id"])
    if why == hm.NO_OTHER_KIND:
        return None
    return f"the changes since would run it on the pr tier: {why or 'hipep_machines.standby() keeps it'}"


def triggers(kind: dict, machines: list, repo: Path, base: str, head: str, first: bool = True,
             deadline: Optional[float] = None) -> list:
    """What since base (the last full run's commit) makes the kind due:
    (a), (b) and (c) of the docstring, in that order; the first alone when
    first. SwapError when git cannot tell, or out of time."""
    git = changes.Git(repo, base, head)
    if not git.merge_base:
        raise ds.SwapError(f"git: {base[:10]} is not in this clone, or shares no history with {head}")
    files = git.files()
    if files is None:
        raise ds.SwapError(f"git diff {base[:10]}...{head}: no answer")
    if not files:
        return []
    found = []
    why = backend_change(files)
    if why:
        found.append(why)
        if first:
            return found
    git.prefetch([changes.MODEL_LIST])
    base_text, head_text = git.show("base", changes.MODEL_LIST), git.show("head", changes.MODEL_LIST)
    why = only_kind_entry(kind, machines, base_text, head_text)
    if why:
        found.append(why)
        if first:
            return found
    if deadline is not None and time.monotonic() > deadline:
        raise ds.SwapError("out of time before the push's selection")
    why = pr_tier_reason(kind, machines, push_selection(git, files, head_text, repo), head_text)
    if why:
        found.append(why)
    return found


def next_date(last: datetime, every: int) -> date:
    """The date of the first nightly at least every - SLACK_DAYS after last."""
    due = last + timedelta(days=every - SLACK_DAYS)
    return due.date() if due.time() <= NIGHTLY_AT else due.date() + timedelta(days=1)


@dataclass
class Kind:
    id: str
    every: int
    due: bool = True
    why: str = ""
    last: Optional[Last] = None
    next: Optional[date] = None
    passed: list = field(default_factory=list)
    # Due because the cadence could not be decided (fails open).
    error: bool = False

    def line(self, now: datetime) -> str:
        head = f"{self.id}: last full run {self.last.shown(now)}" if self.last else self.id
        if self.due:
            return f"{head}; due: {self.why}"
        return f"{head}; not due, next on {self.next:%Y-%m-%d} or the night after a change that needs it"


def judge_kind(api, kind: dict, machines: list, runs: list, now: datetime, repo: Path, head: str,
               deadline: Optional[float] = None) -> Kind:
    out = Kind(kind["id"], kind["full-every-days"])
    try:
        out.last = last_full(api, runs, kind["id"], out.passed)
        if out.last is None:
            out.why = (f"no nightly of the last {len(runs)} ran its full tier to an end" if runs
                       else "no earlier nightly is listed")
            return out
        age = age_days(out.last.created, now)
        if age >= out.every - SLACK_DAYS:
            out.why = f"its {out.every}-day cadence"
            return out
        found = triggers(kind, machines, repo, out.last.sha, head, deadline=deadline)
        if found:
            out.why = found[0]
            return out
        out.due, out.next = False, next_date(out.last.created, out.every)
    except Exception as exc:  # noqa: BLE001 -- fails open: the full tier runs
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        out.due, out.next, out.why, out.error = True, None, f"the cadence could not be decided ({what})", True
    return out


def timed_kinds(machines: list) -> list:
    return [m for m in machines if m["enabled"] and m.get("full-every-days")]


def one_line(text: str) -> str:
    return " ".join(str(text).split())


def write(path: str, text: str) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def cmd_nightly(args, api, machines: Optional[list], now: datetime, deadline: float) -> int:
    kinds: list = []
    # This run's creation time once read: "earlier" and the ages count from it.
    ref = now
    if machines is None:
        due, note = True, f"{hm.CONFIG} unreadable: every kind runs its full tier"
    elif not timed_kinds(machines):
        due, note = True, "no enabled HIPEP kind has full-every-days: every kind runs its full tier"
    else:
        timed = timed_kinds(machines)
        try:
            ref = run_created(api, args.run_id, now)
            runs = nightlies(api, args.run_id, ref, max([WALK] + [m["full-every-days"] for m in timed]))
        except Exception as exc:  # noqa: BLE001 -- fails open
            what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
            runs, kinds = None, [Kind(m["id"], m["full-every-days"], why=f"the cadence could not be decided "
                                                                       f"({what})", error=True) for m in timed]
        if runs is not None:
            kinds = [judge_kind(api, m, machines, runs, ref, args.repo, args.head, deadline) for m in timed]
        due = any(k.due for k in kinds)
        note = "; ".join(k.line(ref) for k in kinds)
    note = one_line(note)
    nexts = [k.next for k in kinds if not k.due and k.next]
    nxt = ref.date() if due or not nexts else min(nexts)
    print(f"HIPEP full-tier cadence: due={str(due).lower()}: {note}")
    for k in kinds:
        for line in k.passed:
            print(f"  {k.id}: passed over {line}")
    # Failing open costs the night's savings: say so where it is counted.
    if machines is None:
        print(f"::warning title=HIPEP full-tier cadence::{note}")
    for k in kinds:
        if k.error:
            print(f"::warning title=HIPEP full-tier cadence::{k.id}: {one_line(k.why)}: its full tier runs tonight")
    try:
        if args.summary:
            write(args.summary, "### HIPEP full-tier cadence\n\n"
                  + ("Due: the full tier runs tonight" if due else
                     'Not due: "Pick HIPEP machines" leaves the kind out tonight, unless no other kind would run')
                  + f". {note}\n")
        if args.github_output:
            write(os.environ["GITHUB_OUTPUT"], f"due={str(due).lower()}\nnote={note}\nnext={nxt:%Y-%m-%d}\n")
    except (OSError, KeyError) as exc:
        print(f"::warning::HIPEP full-tier cadence: cannot write the step summary or outputs: {exc!r}")
    return 0


def release_text(kind: dict, last: Optional[Last], now: datetime, walked: int, machines: list,
                 catalog_text: Optional[str]) -> str:
    try:
        sizes = hm.gpu_sizes(catalog_text) if catalog_text is not None else {}
        panel = hm.tested_models(sizes, set(), []) if sizes else []
        kept, _ = hm.standby(hm.pick(machines, "")[0], "pr", "", set(), [], catalog_text)
        tests = (f"the pr tier's HIPEP panel only ({', '.join(panel)}, on {', '.join(m['id'] for m in kept)})"
                 if panel else "the pr tier's HIPEP panel only")
    except Exception:  # noqa: BLE001 -- the warning goes out without the list
        tests = "the pr tier's HIPEP panel only"
    when = (f"last ran its full tier {age_days(last.created, now):.1f} days ago, in nightly "
            f"{last.run.get('html_url') or last.run.get('id')} ({last.sha[:10]}, {last.job.get('conclusion')})"
            if last else f"ran its full tier to an end in none of the last {walked} nightlies")
    return (f"Test Windows HIPEP ({kind['id']}) {when}. This release's run tests {tests}, not the other "
            f"oga-hipep models, and this warning does not hold the release back. To test them before the "
            f"release is announced, dispatch Build and Test on main with tier full "
            f"(gh workflow run build-and-test.yml --ref main -f tier=full) and check its Test Windows HIPEP "
            f"({kind['id']}): this warning reads nightlies only, so that run does not clear it.")


def cmd_release(args, api, machines: Optional[list], now: datetime) -> int:
    try:
        if machines is None:
            raise ds.SwapError(f"{hm.CONFIG} unreadable")
        timed = timed_kinds(machines)
        if not timed:
            print("HIPEP full-tier cadence: no enabled HIPEP kind has full-every-days: nothing to check")
            return 0
        runs = nightlies(api, args.run_id, now, max([WALK] + [m["full-every-days"] for m in timed]))
        try:
            catalog_text = (args.repo / changes.MODEL_LIST).read_text(encoding="utf-8")
        except OSError:
            catalog_text = None
        for kind in timed:
            passed: list = []
            last = last_full(api, runs, kind["id"], passed)
            if last is not None and age_days(last.created, now) <= RELEASE_STALE_DAYS:
                print(f"HIPEP full-tier cadence: {kind['id']}: last full run {last.shown(now)}: fresh enough")
                continue
            text = one_line(release_text(kind, last, now, len(runs), machines, catalog_text))
            title = f"{TITLES.get(kind['id'], 'HIPEP ' + kind['id'])} full tier stale"
            print(f"::warning title={title}::{text}")
            if args.summary:
                write(args.summary, f"### HIPEP full-tier cadence\n\n> [!WARNING]\n> {text}\n")
    except Exception as exc:  # noqa: BLE001 -- a release never fails for this
        what = str(exc) if isinstance(exc, ds.SwapError) else f"unexpected {type(exc).__name__}: {exc}"
        print(f"HIPEP full-tier cadence: the last full run could not be found ({what}): no warning")
    return 0


def main(argv: Optional[list] = None, api=None, now: Optional[datetime] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY") or ds.DEFAULT_REPO)
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""),
                        help="this run: the nightlies created before it are read (nightly mode); "
                             "empty: those before now")
    parser.add_argument("--mode", choices=("nightly", "release"), default="nightly")
    parser.add_argument("--repo", type=Path, default=REPO_ROOT, help="the changes job's clone")
    parser.add_argument("--head", default="HEAD", help="the commit the run tests")
    parser.add_argument("--config", type=Path, default=None, help=f"default: <repo>/{hm.CONFIG}")
    parser.add_argument("--github-output", action="store_true")
    parser.add_argument("--summary", default="", help="append the note here (the step summary)")
    args = parser.parse_args(argv)
    deadline = time.monotonic() + SECONDS
    now = now or datetime.now(timezone.utc)
    api = api or Api(args.repository, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "",
                     deadline=deadline)
    try:
        machines: Optional[list] = hm.load((args.config or args.repo / hm.CONFIG).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"HIPEP full-tier cadence: {hm.CONFIG}: {exc}")
        machines = None
    if args.mode == "release":
        return cmd_release(args, api, machines, now)
    return cmd_nightly(args, api, machines, now, deadline)


if __name__ == "__main__":
    sys.exit(main())
