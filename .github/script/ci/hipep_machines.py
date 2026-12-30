#!/usr/bin/env python3
"""Lists the machines Test Windows HIPEP runs on, as its job matrix.

    hipep_machines.py [--tier pr] [--changed-models a,b] [--families a,b] [--models a,b]
                      [--only stx-halo,npu-runners] [--merge-queue | --queue-tested]
                      [--cadence-due false [--cadence-note <text>]] [--github-output]

.github/hipep-machines.json has one entry per kind of machine, each tested
by a job of its own:

  id               short name (stx-halo, npu-runners), in the job's name and
                   in its report's label
  runs-on          the labels its runners register with. Several runners may
                   share them; a run takes whichever is free. With the NPU
                   test runners' own (npu, sweep) the job shares those
                   runners, holding one for its run as an NPU test job does;
                   a label only some of them carry (oga-hipep) picks those
  enabled          false leaves it out of every run: a kind with no runner
                   yet, or with all of them down (a job no runner takes waits
                   a day before it fails, and holds up the run's verdict)
  max-model-gb     the largest oga-hipep model, by its catalog size, that the
                   machine's memory holds; larger ones are skipped there. 0
                   (the default) for no limit
  max-tier         the highest tier its job runs: install, pr or full (the
                   default). A run of a higher tier runs this one there, so
                   runners that cannot hold every model, or that the NPU
                   nightly needs, test the pr tier's models nightly
  changed-models   false leaves the models the change gives new weights
                   (added, republished or moved onto the GPU) to the kinds
                   that test them (true, the default): a change to many
                   entries downloads each new revision within the job, which
                   would hold a shared runner for hours. The job requires them (npu_test
                   --required-models): it downloads them whatever their size,
                   and fails if one does not pull, bar one larger than its
                   max-model-gb, a skip. When no kind that runs takes them
                   (FLM_HIPEP_MACHINES names only kinds with false), every
                   kind that runs does, with a warning, so that a change's
                   models are never silently untested
  standby          true: below the full tier, the kind runs only when the
                   other kinds that run cannot test the change: none of them
                   runs, the change has models it takes (changed-models), or
                   a model the run tests (the --models the smoke test or a
                   dispatch names, else one per --families family, as
                   npu_test's PR_GPU picks it) is larger than every one of
                   their max-model-gb.
                   So the STX Halo tests the pull requests that need it, and
                   the shared runners the rest. false (the default): it runs
                   on every tier
  full-every-days  how often, in days (a whole number from 1 to 28), the
                   nightly runs the kind's full tier; absent (the default):
                   every nightly. Only for a kind whose max-tier is full.
                   Build and Test's step "HIPEP full-tier cadence" finds the
                   last nightly that ran it to an end and passes
                   --cadence-due false while that run is less than this many
                   days old, less half a day for the schedule's delays, and
                   nothing since needs it: a change to the hip-ep and OGA
                   runtime (src/common/oga/, src/include/oga/), to an
                   oga-hipep catalog entry only this kind holds, or that it
                   would test on the pr tier. So the STX Halo's 5 to 7 hours
                   of every model run weekly, and the night after such a
                   change

--merge-queue (a merge_group run): a standby kind runs only when no other kind
runs or the change gives models new weights, not for a model larger than the
others hold: the one STX Halo would hold the queue for hours, and the pull
request's own run has tested there. The models that skips are named.
--queue-tested (a push to main its merge_group run tested; Build and Test's
changes job passes it unless CI_PUSH_RETEST is "true"): only the kinds that
run left out (left_out_by_the_queue), usually none; the STX Halo for a model
larger than the others hold (gpt-oss, step3.5), so main's tree is tested
there before the nightly. The same when that run tested nothing, as main's
copy of changes.py judged its change CI or NPU test code only (Build and
Test's "Judge the NPU tests from main's copy", --queue-judge): the kinds the
queue runs had nothing to test there that the pull request's own run did
not, and the push cannot tell such a run from one that ran them. The two
flags are for different events and exclusive.
--cadence-due false (the nightly, when its step "HIPEP full-tier cadence"
finds every kind with full-every-days not due): those kinds sit the full
tier out, each with a line saying so that ends with --cadence-note (the
step's note: when it last ran, and when it runs next), unless no other kind
would run: FLM_HIPEP_MACHINES naming only such kinds (the lever while no
shared oga-hipep runner is up), or no other kind enabled. The nightly never
goes without a HIPEP kind. "true" and "" change nothing, and so does the flag
below the full tier and with --merge-queue or --queue-tested: a dispatch, a
release, the merge queue and a push to main never pass it.
--tier is the run's tier; each machine in the matrix carries the tier its job
runs, and the job's minutes (its timeout-minutes; MINUTES below).
--changed-models, the change's (changes.py's hipep_models), goes to the
machines that test them, and an empty list to the rest. --only, from the
FLM_HIPEP_MACHINES repository variable, runs the named kinds instead of the
enabled ones ("none" for none), to take one out or put it back without a
commit. --families (changes.py's hipep_families) and --models (changes.py's
hipep_smoke, the smoke test's models, or a dispatch's) decide whether a
standby kind runs, and which jobs test a model with a long API run, from the
families and sizes in src/model_list.json. Prints the
matrix, a JSON list that is empty when no kind runs; --github-output also
writes it to $GITHUB_OUTPUT as "machines".

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = ".github/hipep-machines.json"
MODEL_LIST = "src/model_list.json"
ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
# npu_test's tiers, lowest first.
TIERS = ("install", "pr", "full")
# A job's minutes, as an NPU test job gets them: 600 when it downloads the
# change's models, else 360 on the full tier and 120 below it. One that tests
# a model with a long API run (a plan.REASONING_BUDGETS family, whose run_all.py
# gets suites/api.py's LONG_REASONING_RUN_ALL_TIMEOUT) gets LONG_RUN_MINUTES
# more: Step 3.5 Flash's takes about 80 minutes on the STX Halo runner. One
# on the full tier gets BENCH_MINUTES more: after its suites it benches every
# model it tested (build-and-test.yml's "Bench" step, npu_test/bench.py, which
# stops at 165 minutes).
MINUTES = {"changed": 600, "full": 360, "below": 120}
LONG_RUN_MINUTES = 120
BENCH_MINUTES = 180
# full-every-days: a whole number of days in this range, or absent.
EVERY_DAYS = range(1, 29)
# why_standby_runs' reason when the standby kind is the only one: the HIPEP
# full-tier cadence does not count it as a change the kind must test.
NO_OTHER_KIND = "no other kind runs"


def load(text: str) -> list[dict]:
    """The config's machines, checked; ValueError names the first bad one."""
    machines = json.loads(text).get("machines")
    if not isinstance(machines, list):
        raise ValueError('no "machines" list')
    out, seen = [], set()
    for entry in machines:
        if not isinstance(entry, dict):
            raise ValueError(f"not an object: {entry!r}")
        mid = entry.get("id")
        if not isinstance(mid, str) or not ID.match(mid) or mid in seen:
            raise ValueError(f"id {mid!r}: missing, repeated, or not lower-case letters, digits and -")
        seen.add(mid)
        labels = entry.get("runs-on")
        if (not isinstance(labels, list) or not all(isinstance(l, str) and l for l in labels)
                or "self-hosted" not in labels):
            raise ValueError(f"{mid}: runs-on must be a list of labels, self-hosted among them")
        enabled = entry.get("enabled", True)
        limit = entry.get("max-model-gb", 0)
        max_tier = entry.get("max-tier", "full")
        changed = entry.get("changed-models", True)
        standby = entry.get("standby", False)
        if not isinstance(enabled, bool):
            raise ValueError(f"{mid}: enabled must be true or false")
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit < 0:
            raise ValueError(f"{mid}: max-model-gb must be a number of GB, 0 for no limit")
        if max_tier not in TIERS:
            raise ValueError(f"{mid}: max-tier must be one of {', '.join(TIERS)}")
        if not isinstance(changed, bool):
            raise ValueError(f"{mid}: changed-models must be true or false")
        if not isinstance(standby, bool):
            raise ValueError(f"{mid}: standby must be true or false")
        # Strict: a typo (7.0, "7", true, 0) must not turn the cadence off or
        # into something else unnoticed; the config check fails the run.
        every = entry.get("full-every-days")
        if "full-every-days" in entry and (isinstance(every, bool) or not isinstance(every, int)
                                           or every not in EVERY_DAYS):
            raise ValueError(f"{mid}: full-every-days must be a whole number of days from {EVERY_DAYS[0]} "
                             f"to {EVERY_DAYS[-1]}, or absent (every nightly)")
        if every is not None and max_tier != "full":
            raise ValueError(f"{mid}: full-every-days needs max-tier full: the kind runs no full tier")
        out.append({"id": mid, "runs-on": labels, "enabled": enabled, "max-model-gb": limit,
                    "max-tier": max_tier, "changed-models": changed, "standby": standby,
                    "full-every-days": every})
    return out


def pick(machines: list[dict], only: str) -> tuple[list[dict], list[str]]:
    """The machines to run on, and the names in only that match none."""
    names = [n.strip() for n in only.split(",") if n.strip()]
    if not names:
        return [m for m in machines if m["enabled"]], []
    if names == ["none"]:
        return [], []
    known = {m["id"] for m in machines}
    return [m for m in machines if m["id"] in names], [n for n in names if n not in known]


def gpu_sizes(text: str) -> dict[str, tuple[str, float]]:
    """oga-hipep model id -> (family, size in GB), from model_list.json text."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from changes import family_of, load_catalog, runs_on_gpu  # noqa: E402
    out = {}
    for mid, entry in load_catalog(text).items():
        if runs_on_gpu(mid, entry):
            size = entry.get("size")
            out[mid] = (family_of(entry), size / 1e9 if isinstance(size, (int, float)) else 0.0)
    return out


def tested_models(sizes: dict[str, tuple[str, float]], families: set, models: list) -> list:
    """The oga-hipep models a run below the full tier tests (bar required
    ones): the models a dispatch names, else one per family, as npu_test's
    Plan.chat picks them (PR_GPU; some families only when touched)."""
    if models:
        return [m for m in models if m in sizes]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from npu_test.plan import PR_GPU, PR_GPU_WHEN_TOUCHED  # noqa: E402
    picked = []
    for family in sorted({fam for fam, _ in sizes.values()}):
        if family in PR_GPU_WHEN_TOUCHED and family not in families:
            continue
        members = [m for m, (fam, _) in sizes.items() if fam == family]
        pick = PR_GPU.get(family)
        picked.append(pick if pick in members else min(members, key=lambda m: (sizes[m][1], m)))
    return picked


def why_standby_runs(machine: dict, others: list[dict], changed: str,
                     tested: list, sizes: dict[str, tuple[str, float]],
                     merge_queue: bool = False) -> Optional[str]:
    """Why a standby kind runs below the full tier, beside the other kinds
    that run (others), or None when they test everything it would. In the
    merge queue a model too large for the others is no reason (--merge-queue)."""
    if not others:
        return NO_OTHER_KIND
    if changed and machine["changed-models"]:
        return f"it tests the change's models ({changed})"
    if merge_queue:
        return None
    for model in tested:
        size = sizes.get(model, ("", 0.0))[1]
        if all(0 < m["max-model-gb"] < size for m in others):
            return f"{model} ({size:.0f} GB) is larger than the other kinds hold"
    return None


def standby(chosen: list[dict], tier: str, changed: str, families: set, models: list,
            catalog_text: Optional[str], merge_queue: bool = False,
            reasons: Optional[dict] = None) -> tuple[list[dict], list[str]]:
    """chosen less the standby kinds that need not run, and a line per
    standby kind on whether it runs. Every kind runs on the full tier, and
    a standby one runs when the catalog cannot be read. merge_queue: see
    --merge-queue; the line then names the models no kind that runs holds.
    reasons, when given, gets each standby kind's reason to run by id (None:
    not needed), so a caller (Build and Test's HIPEP full-tier cadence) need
    not parse the lines."""
    if tier == "full":
        return chosen, []
    others = [m for m in chosen if not m["standby"]]
    sizes, tested = {}, []
    if catalog_text is not None:
        sizes = gpu_sizes(catalog_text)
        tested = tested_models(sizes, families, models)
    keep, notes = [], []
    for m in chosen:
        if not m["standby"]:
            keep.append(m)
            continue
        why = (why_standby_runs(m, others, changed, tested, sizes, merge_queue) if catalog_text is not None
               else f"{MODEL_LIST} unreadable")
        if reasons is not None:
            reasons[m["id"]] = why
        note = f"{m['id']} (standby): " + (f"runs, {why}" if why else "not needed")
        if not why and merge_queue:
            big = [f"{t} ({sizes[t][1]:.0f} GB)" for t in tested
                   if t in sizes and all(0 < o["max-model-gb"] < sizes[t][1] for o in others)]
            note = (f"{m['id']} (standby): not in the merge queue (no model it must test); "
                    + (f"untested there: {', '.join(big)}" if big else "the others hold every model"))
        notes.append(note)
        if why:
            keep.append(m)
    return keep, notes


def left_out_by_the_queue(chosen: list[dict], tier: str, changed: str, families: set, models: list,
                          catalog_text: Optional[str]) -> tuple[list[dict], str]:
    """The kinds a push to main runs that its merge_group run left out
    (--queue-tested), and a line saying so. The queue's run, on exactly the
    pushed commit, chose with --merge-queue from the same change; every kind
    it chose tested this tree already, so the push runs only the others: a
    standby kind for a model larger than the others hold (gpt-oss, step3.5),
    which the queue never runs for that reason. A queue run that tested
    nothing (main's copy of changes.py judged its change CI or NPU test code
    only, --queue-judge) counts the same: the kinds it would have chosen had
    nothing to test there that the pull request's own run did not, so the
    push still runs only the others, and the lines name what the queue
    chooses, not what that run ran."""
    push, _ = standby(chosen, tier, changed, families, models, catalog_text)
    queue, _ = standby(chosen, tier, changed, families, models, catalog_text, merge_queue=True)
    ran = {m["id"] for m in queue}
    left = [m for m in push if m["id"] not in ran]
    if left:
        return left, (f"queue-tested push: {', '.join(m['id'] for m in left)} only, which the merge queue "
                      f"leaves out (it chooses {', '.join(sorted(ran)) or 'none'})")
    return left, "queue-tested push: no kind, the merge queue chooses every kind this push would"


def cadence_skip(chosen: list[dict], tier: str, note: str = "") -> tuple[list[dict], list[str]]:
    """chosen less the kinds with full-every-days, for a nightly whose step
    "HIPEP full-tier cadence" found them not due (--cadence-due false), and
    a line per kind; chosen as it is below the full tier, and when that
    would leave no kind (the nightly never goes without one)."""
    timed = [m for m in chosen if m.get("full-every-days")]
    if tier != "full" or not timed:
        return chosen, []
    rest = [m for m in chosen if not m.get("full-every-days")]
    note = " ".join(note.split())  # one line, whatever the step wrote
    if not rest:
        return chosen, [f"{m['id']} (full tier every {m['full-every-days']} days): runs tonight though not due: "
                        "no other kind runs (FLM_HIPEP_MACHINES names no other kind, or no other kind is enabled)"
                        for m in timed]
    return rest, [f"{m['id']} (full tier every {m['full-every-days']} days): not tonight; "
                  + (note or "the HIPEP full-tier cadence step found it not due") for m in timed]


def tier_on(machine: dict, tier: str) -> str:
    """The tier a machine's job runs: the run's, or its max-tier if lower."""
    return min(tier, machine["max-tier"], key=TIERS.index)


def takes_changed(machines: list[dict]) -> set[str]:
    """The ids of the machines that test the change's models: those whose
    changed-models is true, or every one when none of them is."""
    takers = {m["id"] for m in machines if m["changed-models"]}
    return takers or {m["id"] for m in machines}


def long_runs(machine: dict, tier: str, changed: list, sizes: dict[str, tuple[str, float]],
              families: set, models: list) -> list:
    """The models with a long API run (plan.REASONING_BUDGETS) that a
    machine's job tests and holds: on its tier's models (every one on the
    full tier, unless a dispatch names models) and the change's it gets."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from npu_test.plan import REASONING_BUDGETS  # noqa: E402
    if tier == "full" and not models:
        tested = list(sizes)
    else:
        tested = tested_models(sizes, families, models)
    limit = machine["max-model-gb"]
    return [m for m in dict.fromkeys(tested + changed)
            if m in sizes and sizes[m][0] in REASONING_BUDGETS and not 0 < limit < sizes[m][1]]


def matrix(machines: list[dict], tier: str, changed: str = "",
           sizes: Optional[dict[str, tuple[str, float]]] = None,
           families: frozenset = frozenset(), models: tuple = ()) -> str:
    """The job matrix's include list, on one line for $GITHUB_OUTPUT. sizes
    (gpu_sizes) lets it see the long API runs a job has; without it none."""
    takers = takes_changed(machines)
    rows = []
    for m in machines:
        mine = changed if m["id"] in takers else ""
        on = tier_on(m, tier)
        minutes = MINUTES["changed" if mine else "full" if on == "full" else "below"]
        mine_list = [x.strip() for x in mine.split(",") if x.strip()]
        if sizes and long_runs(m, on, mine_list, sizes, set(families), list(models)):
            minutes += LONG_RUN_MINUTES
        if on == "full":
            minutes += BENCH_MINUTES
        rows.append({"id": m["id"], "runs-on": m["runs-on"], "max-model-gb": m["max-model-gb"],
                     "tier": on, "changed-models": mine, "minutes": minutes})
    return json.dumps(rows, separators=(",", ":"))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / CONFIG)
    parser.add_argument("--tier", choices=TIERS, default="pr", help="The run's tier (default: pr).")
    parser.add_argument("--changed-models", default="",
                        help="Comma-separated models whose catalog entries the change touched.")
    parser.add_argument("--families", default="",
                        help="Comma-separated families the run treats as touched (changes.py's hipep_families).")
    parser.add_argument("--models", default="",
                        help="Comma-separated models a dispatch names, the only ones the run tests.")
    parser.add_argument("--catalog", type=Path, default=REPO_ROOT / MODEL_LIST)
    parser.add_argument("--only", default="",
                        help='Comma-separated kinds to run instead of the enabled ones; "none" for none.')
    parser.add_argument("--merge-queue", action="store_true",
                        help="A merge_group run: a standby kind runs only when no other kind runs "
                             "or the change gives models new weights.")
    parser.add_argument("--queue-tested", action="store_true",
                        help="A push to main its merge_group run tested: only the kinds that run "
                             "left out (left_out_by_the_queue).")
    parser.add_argument("--cadence-due", choices=("true", "false", ""), default="",
                        help='The nightly\'s "HIPEP full-tier cadence": "false" leaves out the kinds with '
                             "full-every-days on the full tier, unless no other kind runs.")
    parser.add_argument("--cadence-note", default="",
                        help="With --cadence-due false: that step's note (the last full run, the next).")
    parser.add_argument("--github-output", action="store_true",
                        help="Also append the matrix to $GITHUB_OUTPUT.")
    args = parser.parse_args(argv)
    if args.merge_queue and args.queue_tested:
        parser.error("--merge-queue and --queue-tested are different events")

    try:
        machines = load(args.config.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"::error file={CONFIG}::{exc}")
        return 2
    chosen, unknown = pick(machines, args.only)
    for name in unknown:
        print(f"::warning::FLM_HIPEP_MACHINES names {name}, which {CONFIG} does not list")
    changed = args.changed_models.strip()
    try:
        catalog_text = args.catalog.read_text(encoding="utf-8")
    except OSError:
        catalog_text = None
    split = lambda v: [x.strip() for x in v.split(",") if x.strip()]  # noqa: E731
    families, models = set(split(args.families)), split(args.models)
    if args.queue_tested:
        # The queue's run tested the change's models where they go, and warned for them.
        chosen, note = left_out_by_the_queue(chosen, args.tier, changed, families, models, catalog_text)
        notes = [note]
    else:
        chosen, notes = standby(chosen, args.tier, changed, families, models, catalog_text, args.merge_queue)
    if args.cadence_due == "false" and not (args.merge_queue or args.queue_tested):
        chosen, skipped = cadence_skip(chosen, args.tier, args.cadence_note)
        notes += skipped
    for note in notes:
        print(note)
    if changed and not chosen and not args.queue_tested:
        print(f"::warning::no HIPEP machine runs, so nothing tests the oga-hipep models this "
              f"change gives new weights: {changed}")
    elif changed and not args.queue_tested and not any(m["changed-models"] for m in chosen):
        print(f"::warning::no HIPEP machine that runs tests changed models, so "
              f"{', '.join(m['id'] for m in chosen)} test{'s' if len(chosen) == 1 else ''} "
              f"them, bar those larger than its max-model-gb: {changed}")
    sizes = gpu_sizes(catalog_text) if catalog_text is not None else None
    value = matrix(chosen, args.tier, changed, sizes, frozenset(families), tuple(models))
    names = [f"{m['id']} ({m['tier']} tier, {m['minutes']} min)" for m in json.loads(value)]
    print(f"HIPEP machines: {', '.join(names) or 'none'}")
    print(f"machines={value}")
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8") as out:
            out.write(f"machines={value}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
