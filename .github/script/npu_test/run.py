"""Runs the NPU test suites against one flm binary and writes a report.

    python -m npu_test --flm-bin path/to/flm --label linux-xrt-portable \
        --tier pr --output-dir results

Run from .github/script (or with it on PYTHONPATH). Exits 1 if any case
failed; warnings and skips do not fail the run.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from .harness import FAIL, PASS, SENSITIVITIES, SKIP, WARN, Context, Result, configure_stdout
from .model_cache import ModelCache
from .plan import API_LINE_FULL_MARK, GPU_BACKENDS, PANELS, TIERS, Plan, load_catalog
from .suites import SUITES, ORDER

# Per model. A GPU backend's models are large (qwen3.5-oga-hipep:9b is 7.5 GB)
# and new to most runners, some of which download at a few MB/s.
PULL_TIMEOUT = 90 * 60

# All NPU downloads together, on the install and pr tiers. A model new to the
# catalog is on no runner yet, and the first job to want it would otherwise
# spend its time limit on the download (a 30B model at a few MB/s takes over
# an hour). What the budget leaves undownloaded is a warning, and goes
# untested on that runner; the full tier and --backend runs wait for every
# download.
PULL_BUDGET_MIN = 30.0

# All the models the change adds (--required-models) together. They are
# pulled first and outside PULL_BUDGET_MIN, since testing them is the point of
# the change: a 120 GB package at a few MB/s takes hours. Build and Test gives
# such a job 600 minutes, so this leaves three hours for the other downloads
# and the suites, and the report is still written. A new model this leaves
# undownloaded is a failure, not a warning.
REQUIRED_PULL_BUDGET_MIN = 420.0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flm-bin", default=os.environ.get("FLM_BIN", "flm"),
                        help="The flm binary under test (default: $FLM_BIN, else flm).")
    parser.add_argument("--label", required=True,
                        help="Names the package under test in the report, "
                             "e.g. linux-xrt-portable.")
    parser.add_argument("--tier", choices=TIERS, default="pr")
    parser.add_argument("--suites", default="all",
                        help=f"Comma-separated subset of: {', '.join(ORDER)} (default: all).")
    parser.add_argument("--part", choices=("", *PARTS), default="",
                        help="Run one part of --suites, beside a job that runs the other: chat "
                             "(the chat suite, and with --panel and api selected also "
                             + ", ".join(CHAT_PANEL_EXTRA) + ") or rest (every other suite).")
    parser.add_argument("--families", default="",
                        help="Comma-separated model families the change touches; "
                             "the pr tier tests every model in them, or with --backend "
                             "one of each that it tests only when touched.")
    parser.add_argument("--asr-full", action="store_true",
                        help="Run the whole ASR evaluation set even on the pr tier, and with "
                             "--panel server or http asr chat-audio on plan.py's ASR_CHAT_SPEECH too.")
    parser.add_argument("--sensitive", type=sensitivities, default=(),
                        help="Comma-separated sensitivities (os, runtime) whose cases the pr "
                             "tier runs whatever their tier: os on the Windows XRT job, "
                             "runtime on the Linux HRX job (harness.py).")
    # Read from the environment so a hand run matches CI; the npu-test action
    # passes it as an argument, which a clean environment does not drop.
    parser.add_argument("--mq-live", choices=("true", "false"),
                        default="true" if os.environ.get("CI_MQ_LIVE") == "true" else "false",
                        help="Whether the merge queue is live (the repository variable "
                             "CI_MQ_LIVE): until it is, the pr tier runs the variant cases on "
                             "every job; after, only with --primary-variant (default: "
                             "$CI_MQ_LIVE, else false).")
    parser.add_argument("--primary-variant", action="store_true",
                        help="This job is a primary variant (Linux XRT; Windows HIPEP for "
                             "its backend), which runs the "
                             "variant cases on the pr tier once the merge queue is live.")
    parser.add_argument("--core-only-models", default="",
                        help="Comma-separated models whose variant cases this pr-tier run leaves to "
                             "the nightly: Test Windows HIPEP's smoke model when it stands in for "
                             "shared code (changes.py hipep_core_only).")
    # The rollback switch of the case tiers (registered switch FLM_CASE_TIERS:
    # values off|on, default on, legacy off; observed for two weeks from the
    # day it is merged, deleted with the off path two weeks after that).
    parser.add_argument("--case-tiers", choices=("on", "off"),
                        default="off" if os.environ.get("FLM_CASE_TIERS") == "off" else "on",
                        help="off runs every case on the pr tier too, as before the case "
                             "tiers: the rollback switch, the repository variable "
                             "FLM_CASE_TIERS (default: $FLM_CASE_TIERS, else on).")
    parser.add_argument("--api-modules", default="",
                        help="Comma-separated API test modules the change adds or edits "
                             "(changes.py api_modules): on the pr tier the api suite runs "
                             "every case of theirs but the manual ones, whatever its tier.")
    parser.add_argument("--api-line", default="",
                        help="A pull request's Test models line for the api suite (changes.py "
                             "test_models_api): its NPU models in order, then the ones the change adds, "
                             f"each that keeps the whole contract followed by {API_LINE_FULL_MARK} (marked "
                             "(full api), or added, with new weights or an edited catalog entry). On the pr "
                             "tier, of each family the first this job runs keeps the whole contract, and so "
                             "does every draft model, and the later ones run the core cases, the sensitive "
                             "ones and --api-modules (one of the nightly's api list: test_response_shape and "
                             "--api-modules; plan.py API_LINE_FULL_MARK).")
    parser.add_argument("--api-extra-core", default="",
                        help="Comma-separated chat models the api suite runs after its own models, on any "
                             "tier, with their core cases and the --sensitive ones; ignored for a model the "
                             "backend does not serve, a GPU backend run and a model the suite runs anyway, "
                             "each of which the log header names with why.")
    parser.add_argument("--one-model-families", default="",
                        help="Comma-separated families the change reaches only through code every "
                             "model of them runs, their frontend or engine (changes.py "
                             "one_model_families): the pr tier tests one model of each (PR_CHAT's "
                             "pick, else the smallest), not every one; a family also in --families, "
                             "or a draft family (plan.py API_EVERY_TOUCHED_MODEL), is tested in "
                             "full, and one a --kernel-models pick stands for through that pick.")
    parser.add_argument("--kernel-models", default="",
                        help="Comma-separated models the change's kernels run on (changes.py "
                             "kernel_models, devkit_stage.py kernel-models: for each changed kernel "
                             "output, the smallest model that loads it): the pr tier requires each as "
                             "it is, as --required-models, in place of its family's "
                             "--one-model-families model; one of a family in --families, or of a "
                             "draft family, is tested in full instead. Another tier, --models or "
                             "--backend requires every one.")
    parser.add_argument("--families-only", action="store_true",
                        help="On the pr tier, test the touched families (--families, "
                             "--one-model-families) and the required models (the --kernel-models "
                             "among them) alone: not one model of every family, nor the api "
                             "suite's fixed models (changes.py families_only).")
    parser.add_argument("--panel", choices=("", *PANELS), default="",
                        help="On the pr tier, the chat suite runs this panel's models (plan.py PANELS) "
                             "instead of one model of every family (changes.py panel). model, the "
                             "stand-in for a model change's shared code, also runs its model in api and "
                             "prefix_cache on both OSes in place of their fixed models, and no other "
                             "suite's fixed models, as --families-only.")
    parser.add_argument("--required-models", default="",
                        help="Comma-separated model ids the change adds (with --backend: "
                             "gives new weights). Every tier tests them, they are downloaded "
                             "whatever their size, and the run fails if the package does not "
                             "list them or they do not pull.")
    parser.add_argument("--required-pull-budget", type=float, default=REQUIRED_PULL_BUDGET_MIN,
                        metavar="MINUTES",
                        help="Time for downloading the --required-models, all together; one "
                             f"left undownloaded fails the run (default: {REQUIRED_PULL_BUDGET_MIN:g}).")
    parser.add_argument("--models", default="",
                        help="Comma-separated model ids; restricts every suite to these.")
    parser.add_argument("--backend", choices=["", *sorted(GPU_BACKENDS)], default="",
                        help="Test this GPU backend's models instead of the NPU models: one "
                             "per family, or every one on the full tier (default: the NPU "
                             "models).")
    parser.add_argument("--max-model-gb", type=float, default=0.0, metavar="GB",
                        help="Skip the models larger than this (catalog size), which this "
                             "runner's memory cannot hold, --required-models too (default: 0, "
                             "no limit).")
    parser.add_argument("--model-extension", action="append", default=[],
                        help="Model-extension manifest passed to `flm list` and every "
                             "server (repeatable).")
    parser.add_argument("--asr-expected-key", default="",
                        help="Row of asr_eval/expected.json to check WER against, "
                             "e.g. linux-hrx (default: none, core checks only).")
    parser.add_argument("--switch-arrival-canary", action="store_true",
                        help="Run the column-4-last control-packet switch arrival canary on qwen3.5:4b "
                             "even on the pr tier (changes touching aie2p-launchlib or switches).")
    parser.add_argument("--pressure-day", type=int, default=None, choices=range(7),
                        help="Override UTC weekday (0=Mon..6=Sun) for nightly pressure rotation "
                             "and Sunday weekly soak (default: today's UTC weekday).")
    # The pressure options (plan.py, below PRESSURE_PR_FALLBACK; suites/pressure.py).
    # Unlike --mq-live and --case-tiers, none reads the environment: Build and
    # Test gives each, as an npu-test input, to the jobs it is for, and its
    # workflow env CI_PRESSURE_WIN_HAMMER, which every job sees, must not take
    # the hammer from the Linux jobs.
    parser.add_argument("--pressure-first", default="",
                        help="Comma-separated chat models the pressure suite hammers ahead of its usual "
                             "picks, within its cap (plan.py PRESSURE_MAX_MODELS), on the pr and full tiers, "
                             "but after the Sunday soak's model, at the usual length: the nightly's Windows "
                             "jobs name those whose Windows hammer a push to main skipped. One this run cannot "
                             "hammer (no NPU chat model this job's backend serves, left out by --models or not "
                             "pulled) is ignored, with a warning.")
    parser.add_argument("--pressure-hammer", choices=("on", "off"), default="on",
                        help="off: the pressure suite hammers no chat model but the --pressure-hammer-keep "
                             "ones; the hammer is a SKIP saying why, and reference, perf and reference-after "
                             "still run. Build and Test's Windows XRT and HRX test jobs pass it in their chat "
                             "part on a pull request from a branch of this repository and on a push to main, "
                             "unless the repository variable CI_PRESSURE_WIN_HAMMER is on (default: on).")
    parser.add_argument("--pressure-hammer-keep", default="",
                        help="Comma-separated chat models still hammered with --pressure-hammer off: the "
                             "models the change adds or republishes (detect-changes new-models), on Windows "
                             "XRT, and on a push on Windows HRX too.")
    parser.add_argument("--pr-fail-fast", action="store_true",
                        help="A pull request's run (Build and Test passes it on pull_request alone): the "
                             "pressure suite hammers its chat models smallest first (catalog size plus the "
                             "base's), a model whose reference fails gets no hammer and no reference-after, "
                             "and after the first failure the models left run only reference and perf; each "
                             "case skipped is a SKIP, which the next run tests.")
    parser.add_argument("--output-dir", default="npu-test-results")
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--pull-budget", type=float, default=None, metavar="MINUTES",
                        help="Time for downloading the models this machine lacks, all "
                             "together; 0 for no limit (default: "
                             f"{PULL_BUDGET_MIN:.0f} on the install and pr tiers without "
                             "--backend, else no limit).")
    # Not $FLM_SERVE_PORT: a runner may set it for an flm of its own, which then
    # holds that port (it did on a Windows runner, failing every server start).
    parser.add_argument("--port", type=int, default=None,
                        help="Port for the servers this run starts (default: a free port "
                             "for each server).")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def sensitivities(value: str) -> tuple:
    names = tuple(s.strip() for s in value.split(",") if s.strip())
    unknown = [s for s in names if s not in SENSITIVITIES]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown sensitivity {', '.join(unknown)}; "
                                         f"known: {', '.join(SENSITIVITIES)}")
    return names


def pull_budget(args: argparse.Namespace) -> float | None:
    """The download budget in seconds, None for no limit."""
    minutes = args.pull_budget
    if minutes is None:
        minutes = 0.0 if args.tier == "full" or args.backend else PULL_BUDGET_MIN
    return minutes * 60 if minutes > 0 else None


# --part: a job that runs one part of the selected suites beside another job
# that runs the other (each portable test job in build-and-test.yml). chat:
# the chat suite; rest: every other suite. On the whole tier (a push, the
# nightly, a pull request or merge queue entry without a panel) the chat
# suite is about half of each job's time, so that split is even. On a pull
# request (or its merge queue entry) whose chat suite runs a panel
# (--panel: four small models, about 40 s) it is not: with api in rest,
# Test Windows XRT's rest took 11.9 min and its chat part 1.9 (20 pull
# requests' medians: api 328 s, asr 194, chat 42). Then the chat part also
# takes CHAT_PANEL_EXTRA, the per-model suites that need no server of the
# panel's, so the two take about as long. The stand-in panel (--panel model,
# a model change's shared code) splits the same way: its chat part runs the
# stand-in, the touched families and the new models in chat, and whatever
# models the per-model suites still have (those of the touched families and
# the new models alone: the stand-in leaves their fixed lists out), while
# rest runs api (the stand-in, the touched families' picks, the new models)
# and prefix_cache (the stand-in and the new models), and neither part loads
# a model the server panel's would not (plan.py PANELS, test_plan.py).
# The HRX jobs run no api and keep the plain split. build-and-test.yml's
# PART_RUNS repeats this (test_merge_queue.py checks they agree).
PARTS = ("chat", "rest")
CHAT_PANEL_EXTRA = ("asr", "embedding", "rerank", "decision")


def chat_part(names: list[str], panel: str = "") -> set[str]:
    """The suites the chat part takes, given every selected suite (names)."""
    if panel and "api" in names:
        return {"chat", *CHAT_PANEL_EXTRA}
    return {"chat"}


def parts_panel(args) -> str:
    """The panel the part split goes by: --panel only where Plan honours it
    (the NPU pr tier, no --backend, no --models), so a hand run with --tier
    full and --panel keeps the plain split, as its chat suite runs no panel."""
    return args.panel if args.tier == "pr" and not args.backend and not args.models else ""


def part_suites(names: list[str], part: str, panel: str = "") -> list[str]:
    """The suites of names this part runs (all of them without a part)."""
    chat = chat_part(names, panel)
    if part == "chat":
        return [n for n in names if n in chat]
    if part == "rest":
        return [n for n in names if n not in chat]
    return list(names)


PRESSURE_NONCHAT_SUITES = {"asr", "embedding", "rerank", "tts"}


def with_pressure(names: list[str], part: str, selected: list[str] | None = None,
                  panel: str = "") -> list[str]:
    """The suites a job runs, with pressure after the others in the chat part
    of a portable test job (the jobs that pass --part): it hammers the chat
    and non-chat models a change requires or touches (suites/pressure.py), on
    Linux and Windows, XRT and HRX, but for the chat models' hammer in the
    Windows jobs' chat part on a pull request and a push to main, which Build
    and Test leaves to Linux (--pressure-hammer off). When a change selects
    only non-chat suites (so the chat part does not run), the rest part runs
    pressure instead, with the hammer on every system. Not in ORDER: no other
    job runs it, nor does changes.py select it (a hand run names it: --suites
    pressure)."""
    if "pressure" in names:
        return names
    if part == "chat" and ("chat" in names or any(s in PRESSURE_NONCHAT_SUITES for s in names)):
        return [*names, "pressure"]
    if (part == "rest" and selected is not None
            and not part_suites(selected, "chat", panel)
            and any(s in PRESSURE_NONCHAT_SUITES for s in names)):
        return [*names, "pressure"]
    return names


def pressure_header(plan: Plan) -> str:
    """The log header's words for the pressure options this run was given
    (--pressure-first, --pressure-hammer off, --pr-fail-fast), "" for none."""
    out = ""
    if plan.pressure_first:
        out += f", pressure first: {', '.join(plan.pressure_first)}"
    if not plan.pressure_hammer:
        keep = sorted(plan.pressure_hammer_keep)
        out += ", no pressure hammer" + (f" but on {', '.join(keep)}" if keep else "")
    if plan.pr_fail_fast:
        out += ", pressure fails fast (pull request)"
    return out


def check_required(ctx: Context, plan: Plan, names: list[str], skipped: set[str], part: str = "",
                   selected: list[str] | None = None) -> None:
    """Records why a model the change adds would go untested in this run.

    One the package does not list is a failure: the change added it to the
    catalog, so a package built from that change must offer it. One of
    another backend (a GPU model in an NPU run) is not this job's to test,
    nor is one larger than this runner holds (skipped, by --max-model-gb,
    and already recorded), which a HIPEP machine without that limit tests.
    With --part, names are this part's suites and selected every part's: a
    model only the other part's suites test is that job's; one none of them
    tests warns, in each part.

    A --kernel-models model the package does not list warns: the changed
    kernels chosen to run on it (no other model was chosen for them) are
    not tested on it here, but a package can leave a model out for good
    reason (one built without its backend or audio).
    """
    for model in plan.unlisted_kernel_models:
        ctx.record(Result("setup", "kernel model", WARN, model,
                          "the change's kernels were chosen to run on this model (--kernel-models), but "
                          "`flm list --json --filter all` does not list it on this machine, so this job "
                          "does not test them on it"))
    planned = set(plan.planned(names))
    everywhere = set(plan.planned(selected)) if part and selected is not None else planned
    for model in plan.required:
        if model in skipped:
            continue
        if model not in plan.catalog:
            ctx.record(Result("setup", "new model", FAIL, model,
                              "the change adds this model, but `flm list --json --filter all` "
                              "does not list it on this machine"))
        elif not plan.backend_serves(model):
            ctx.record(Result("setup", "new model", SKIP, model,
                              "another backend runs it; its own job tests it"))
        elif model not in planned and part and model in everywhere:
            ctx.record(Result("setup", "new model", SKIP, model,
                              f"this job runs the {part} part of the suites; the other part tests it"))
        elif model not in planned:
            where, suites = ("no suite of either part", selected) if part and selected is not None \
                else ("no suite this job runs", names)
            ctx.record(Result("setup", "new model", WARN, model, f"{where} ({', '.join(suites)}) tests it"))


def line_caps_text(caps: dict[str, str]) -> str:
    """The log header's account of the api models a Test models line caps
    (plan.line_api_caps), in the line's order."""
    return ", ".join(f"{model} ({'core cases' if depth == 'core' else 'response shape'})"
                     for model, depth in caps.items())


def extra_ignored_text(plan: Plan, names: list[str]) -> str:
    """The log header's account of the --api-extra-core models this job
    leaves out (plan.api_extra_ignored), each with why; all of them when it
    runs no api. "" for none."""
    if not plan.api_extra_core:
        return ""
    if "api" not in names:
        return ", --api-extra-core ignored: this job runs no api"
    ignored = plan.api_extra_ignored()
    return (", --api-extra-core ignored: " + ", ".join(f"{model} ({why})" for model, why in ignored)
            if ignored else "")


def stamp(cache: ModelCache | None, plan: Plan, pulled: list[str]) -> None:
    """Remembers the models a GPU backend run just pulled, and so verified."""
    if cache is None:
        return
    for model_id in pulled:
        why = "" if model_id in plan.unavailable else cache.stamp(model_id)
        if why:
            print(f"  [setup] {model_id}: not remembered as verified ({why})", flush=True)


def main(argv=None) -> int:
    configure_stdout()
    args = parse_args(argv)
    started = time.monotonic()

    names = ORDER if args.suites == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [n for n in names if n not in SUITES]
    if unknown:
        print(f"unknown suite(s): {', '.join(unknown)}; known: {', '.join(SUITES)}")
        return 2
    panel = parts_panel(args)
    selected, names = names, with_pressure(part_suites(names, args.part, panel), args.part, names, panel)

    version = subprocess.run([args.flm_bin, "version"], capture_output=True, text=True)
    print(version.stdout.strip() or version.stderr.strip())
    if version.returncode != 0:
        print(f"`{args.flm_bin} version` failed with code {version.returncode}")
        return 1

    # Without the catalog nothing can run, but the failure still belongs in the
    # report, so a broken package shows up as a failed case, not a traceback.
    catalog_error = ""
    try:
        catalog = load_catalog(args.flm_bin, args.model_extension)
    except Exception as exc:
        catalog, catalog_error = {}, f"`flm list --json` failed: {type(exc).__name__}: {exc}"
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    one_model = [f.strip() for f in args.one_model_families.split(",") if f.strip()]
    only = [m.strip() for m in args.models.split(",") if m.strip()] or None
    required = [m.strip() for m in args.required_models.split(",") if m.strip()]
    kernel = [m.strip() for m in args.kernel_models.split(",") if m.strip()]
    first = [m.strip() for m in args.pressure_first.split(",") if m.strip()]
    keep = [m.strip() for m in args.pressure_hammer_keep.split(",") if m.strip()]
    plan = Plan(catalog, args.tier, families, only_models=only, backend=args.backend,
                required=required, host_os="windows" if os.name == "nt" else "linux",
                families_only=args.families_only, panel=args.panel, one_model_families=one_model,
                asr_full=args.asr_full, kernel_models=kernel, pressure_day=args.pressure_day,
                pressure_first=first, pressure_hammer=args.pressure_hammer == "on",
                pressure_hammer_keep=keep, pr_fail_fast=args.pr_fail_fast,
                api_line=[m.strip() for m in args.api_line.split(",") if m.strip()],
                api_extra_core=[m.strip() for m in args.api_extra_core.split(",") if m.strip()])
    ctx = Context(flm_bin=args.flm_bin, label=args.label, tier=args.tier, plan=plan,
                  out_dir=args.output_dir, request_timeout=args.request_timeout,
                  port=args.port, verbose=args.verbose,
                  model_extensions=args.model_extension, sensitive=args.sensitive,
                  mq_live=args.mq_live == "true", primary=args.primary_variant,
                  case_tiers=args.case_tiers == "on",
                  core_only_models=tuple(m.strip() for m in args.core_only_models.split(",") if m.strip()),
                  switch_arrival_canary=args.switch_arrival_canary)
    ctx.asr_full = args.asr_full or args.tier == "full"
    if args.asr_full:
        # A change to speech recognition runs every asr case, the full tier's too.
        ctx.full_suites.add("asr")
    ctx.asr_expected_key = args.asr_expected_key
    ctx.api_modules = [m.strip() for m in args.api_modules.split(",") if m.strip()]
    # What the api suite cuts for one model alone (suites/api.py
    # case_selection), as planned before the downloads: a family's first
    # model that then does not pull hands its whole contract to the next
    # when the suite runs (plan.line_api_caps).
    tiers_on = args.case_tiers != "off" and os.environ.get("FLM_CASE_TIERS", "on") != "off"
    line_caps = plan.line_api_caps() if "api" in names and tiers_on else {}
    extra = plan.api_extra() if "api" in names else []

    print(f"{args.label}: {args.tier} tier, {len(catalog)} catalog models, "
          f"suites: {', '.join(names)}" + (f", touched families: {', '.join(sorted(plan.families))}"
                                           if plan.families else "")
          + (f", one model of: {', '.join(sorted(plan.one_model_families))}"
             if plan.one_model_families else "")
          + (f", kernel picks: {', '.join(plan.kernel_picks) or 'none'} (of {len(kernel)} kernel models)"
             if kernel else "")
          + (f", sensitive: {', '.join(args.sensitive)}" if args.sensitive else "")
          + (", merge queue live" if args.mq_live == "true" else "")
          + (", touched families only" if plan.families_only else "")
          + (f", {plan.panel} panel" if plan.panel else "")
          + (", primary variant" if args.primary_variant else "")
          + (f", core cases only: {', '.join(sorted(ctx.core_only_models))}" if ctx.core_only_models else "")
          + (", case tiers off" if args.case_tiers == "off" else "")
          + (f", API modules in full: {', '.join(ctx.api_modules)}" if ctx.api_modules else "")
          + (f", broad change: api capped on {len(plan.api_capped())} picks"
             if "api" in names and tiers_on and plan.api_capped() else "")
          + (f", api capped by the Test models line on the later models of a family (as planned; the api "
             f"suite names each when it runs): {line_caps_text(line_caps)}" if line_caps else "")
          + (f", api {'core cases ' if tiers_on else ''}also on: {', '.join(extra)} (--api-extra-core)"
             if extra else "")
          + extra_ignored_text(plan, names)
          + (f", backend: {args.backend}" if args.backend else "")
          + (f", new models: {', '.join(required)}" if required else "")
          + (pressure_header(plan) if "pressure" in names else ""))
    if plan.families_only and catalog and not plan.planned(names):
        # A green run with no case is not coverage: say why it tests nothing (a
        # family with no NPU model, e.g. an oga-hipep-only template family).
        print(f"{args.label}: touched families only, and no NPU model in them "
              f"({', '.join(sorted(plan.touched_families)) or 'none'}): no suite has a model to test")
    try:
        if catalog_error:
            print(catalog_error)
            ctx.record(Result("setup", "catalog", FAIL, detail=catalog_error))
        else:
            # A model larger than the runner's memory would only fail to load.
            # A required one too is a skip, not a failure: a HIPEP machine
            # without the limit (stx-halo) tests it.
            too_big = set()
            if args.max_model_gb > 0:
                for model_id in plan.planned(names):
                    size_gb = plan.model(model_id).size / 1e9
                    if size_gb > args.max_model_gb:
                        ctx.record(Result("setup", "size", SKIP, model_id,
                                          f"{size_gb:.1f} GB, larger than this runner holds "
                                          f"(--max-model-gb {args.max_model_gb:g})"))
                        plan.unavailable.add(model_id)
                        too_big.add(model_id)
            # Pulled first, a download counts against no request's timeout: flm
            # serve downloads a missing model inside the request that names it,
            # and every request behind that one waits too.
            # A GPU backend's models are pulled even when present: the pull
            # checks their files against the pinned hashes and replaces any
            # that do not match, which `flm list` does not. That takes minutes
            # per model, so one a pull on this runner verified before, whose
            # pins and files have not changed since, is not pulled again;
            # except a required one: the change adds or republishes it, perhaps in
            # a way the pins do not cover (a raised flm_min_version).
            check_required(ctx, plan, names, too_big, args.part, selected)
            missing = plan.missing(names, everything=bool(args.backend))
            cache = ModelCache.open(args.flm_bin) if args.backend else None
            verified = {}
            if cache is not None:
                for model_id in missing:
                    if model_id in plan.required:
                        continue
                    when = cache.verified(model_id) if plan.model(model_id).installed else None
                    if when:
                        verified[model_id] = when
            if verified:
                print(f"\n== setup: verified on this runner before and unchanged since, so not "
                      f"pulled: {', '.join(verified)}", flush=True)
                for model_id, when in verified.items():
                    ctx.record(Result("setup", "pull", PASS, model_id,
                                      f"not pulled: verified {when}, and neither its pins nor "
                                      f"its files changed since", data={"cached": True}))
                missing = [m for m in missing if m not in verified]
            # The models the change requires (those it adds, its kernel picks)
            # first, with no budget: a large new model must not go untested
            # because it is new to the runner, nor changed kernels because
            # their pick is.
            new = [m for m in missing if m in plan.required]
            missing = [m for m in missing if m not in plan.required]
            if new:
                limit = args.required_pull_budget * 60
                print(f"\n== setup: download the models this change requires "
                      f"({args.required_pull_budget:g} min for all): {', '.join(new)}", flush=True)
                started_pull = time.monotonic()
                ctx.pull(new, limit, limit, required=True)
                print(f"== setup done in {time.monotonic() - started_pull:.0f}s", flush=True)
                stamp(cache, plan, new)
            if missing:
                budget = pull_budget(args)
                limit = f"{budget / 60:g}-min budget" if budget else "no time limit"
                what = ("pull (and verify) the models" if args.backend
                        else "download the models this machine lacks")
                print(f"\n== setup: {what} ({limit}): {', '.join(missing)}", flush=True)
                started_pull = time.monotonic()
                ctx.pull(missing, PULL_TIMEOUT, budget)
                print(f"== setup done in {time.monotonic() - started_pull:.0f}s", flush=True)
                stamp(cache, plan, missing)
            for name in names:
                ctx.run_suite(SUITES[name])
    finally:
        # The version the servers reported, which is what the report should name.
        ctx.version = (version.stdout.strip().split()[-1] if version.stdout.strip()
                       else "unknown")
        path = ctx.write_report(names, time.monotonic() - started)
        print(f"\nReport: {path}")

    counts = {s: sum(1 for r in ctx.results if r.status == s) for s in ("pass", "fail", "warn", "skip")}
    print(f"{counts['pass']} passed, {counts['fail']} failed, {counts['warn']} warnings, "
          f"{counts['skip']} skipped")
    return 1 if ctx.failed else 0


if __name__ == "__main__":
    sys.exit(main())
