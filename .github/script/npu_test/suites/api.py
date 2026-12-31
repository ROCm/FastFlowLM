"""The OpenAI API contract: runs the live tests in src/test against our server.

src/test/openai_api_test (output parsing, streaming, tools, response_format,
logprobs, sampling, continue_final_message, errors) and
src/test/openai_usage (usage and cache token counts) are standalone scripts
that developers run by hand. Running them here, as subprocesses, keeps one
copy of each check. Every PASS/FAIL/SKIP line they print becomes its own case,
so a failure shows by name in the report rather than as "run_all.py exited 1".
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..harness import FAIL, PASS, SKIP, WARN, Result, ServerGone, expect
from ..plan import API_CAPPED_MODULES, GPU_BACKENDS

NAME = "api"
DESCRIPTION = "OpenAI API and usage contract tests from src/test, per model"

# A run_all.py pass is about a minute on qwen3:0.6b; the budget is for large
# models on the full tier, whose answers come after up to 1024 reasoning tokens.
# A model with a larger plan.REASONING_BUDGETS entry gets the longer one: Step
# 3.5 Flash at 4096 tokens takes 34 minutes on one STX Halo and about 80 on the
# CI's, which decodes it at 10 tokens/s rather than 23 (hipep_machines.py gives
# a job that tests such a model the time for it). The pr tier's whole contract
# on the large models a staged Qwen3.5 kernel requires (ci/devkit_stage.py)
# took, on the XRT runners (#1551): qwen3.5:9b 22 minutes on both OSes,
# qwen3.6-moe:35b-a3b 18 and minicpm-v-4.7-moe:35b-a3b 19 on Linux, the latter
# past 30 on Windows, and qwen3.8-mtp:27b more than 24 on Linux.
RUN_ALL_TIMEOUT = 60 * 60
LONG_REASONING_RUN_ALL_TIMEOUT = 120 * 60
AUTO_MODEL_TIMEOUT = 10 * 60
USAGE_TIMEOUT = 10 * 60

AUTO_MODEL_CASE = "routed_chat_json_sse_headers_and_named_isolation"
# The cases of test_auto_model.py the rules-only server runs, in the order
# the module runs them: what a server with --auto-model and one pinned
# candidate can show. The discovery and validation cases need no second
# candidate and load nothing; the others need d3, two devices, an empty or
# split pool, or r2t2, and are manual.
AUTO_MODEL_CASES = ("q2_enabled_discovery_and_isolation", "validation_ordering_and_named_preview",
                    AUTO_MODEL_CASE, "wp75_protocol_parity_and_novice_warnings")
AUTO_MODEL_EMPTY_CASES = ("q2_enabled_discovery_and_isolation", "validation_ordering_and_named_preview")
# Dedicated / single-turn catalog packages excluded from the conversational Auto pool (WP-71).
AUTO_MODEL_EXCLUDED = frozenset({
    "hy-mt2-flash:1.8b", "hy-mt3-flash:1.8b", "hy-memory:30b-a3b", "qwen3vl-flash:4b",
    "nemotron3.5-bolt-dflash-flash:e4b", "gemma4e-mtp-flash:e4b", "gemma4e-flash:e2b",
    "gemma4e-flash:e4b", "minicpm-ocr:1.0",
    "lfm2-trans:2.6b", "translategemma:4b", "medgemma:4b", "medgemma1.5:4b",
    "sweep-next-edit:0.5b", "sweep-next-edit:1.5b",
})
AUTO_MODEL_CASE_PREFIX = "auto_model."
AUTO_MODEL_ENV = {
    "FLM_TEST_AUTO_MODEL": "on",
    "FLM_TEST_AUTO_D3": "0",
    "FLM_TEST_NO_ENGINE": "0",
    "FLM_TEST_AUTO_EMPTY": "0",
}

# flm_api.run_cases(): "PASS  name (1.2s)", "FAIL  name (1.2s): why",
# "FAIL  name: cannot reach the server: why", "SKIP  name: why".
CASE_LINE = re.compile(r"^(PASS|FAIL|SKIP)  (\S+)(?: \(([\d.]+)s\))?(?:: ?(.*))?$")
MODULE_LINE = re.compile(r"^== (\S+)$")
SUMMARY_LINE = re.compile(r"^(\d+) passed, (\d+) failed, (\d+) skipped$")
STATUS = {"PASS": PASS, "FAIL": FAIL, "SKIP": SKIP}

# test_usage_contract.py: "Test 1: ...", "Test 1 PASSED", "FAIL: why".
USAGE_TESTS = {"1": "usage.non_stream", "2": "usage.stream"}
USAGE_START = re.compile(r"^Test (\d+): ")
USAGE_PASSED = re.compile(r"^Test (\d+) PASSED$")
USAGE_FAIL = re.compile(r"^FAIL: (.*)$")


# Which cases a job runs. Every case in src/test/openai_api_test names a tier
# (flm_api.TIERS): core runs on every package a pull request tests, variant
# on the primary package only once the merge queue is live (CI_MQ_LIVE=true,
# on a pull request and its merge queue entry alike: the nightly tests the
# others; until then on every package, as before), full only on the nightly.
# Whatever the tier, a Windows XRT job also runs the cases sensitive to the
# OS and a Linux HRX job those sensitive to the runtime. The nightly's
# Windows XRT job runs every case on NIGHTLY_WINDOWS_FULL_API only: its
# other models run their core and OS-sensitive cases there, and every case
# in the nightly's Linux XRT job.
# FLM_CASE_TIERS=off runs every case on every tier, as before the tiers;
# build-and-test.yml sets it for a release, which runs on the pr tier but has
# no nightly to catch what the full cases would, and from vars.FLM_CASE_TIERS.
# "Every case" is every case of a CI tier: a manual case needs what no job
# provides, so no job runs it, and each reports it as left out instead.
# A module the pull request changes (ctx.api_modules) runs every case of a
# CI tier too, so a new or changed case runs on the pull request that adds it,
# and so does each run_all.py module that imports from it (with_importers),
# whose cases run the changed module's helpers.
# A model the change requires runs every case: one it adds, a kernel pick,
# and a model its Test models line names, but a later model of a family on
# the line (plan.py API_LINE_FULL_MARK), which runs a part of them: its core
# cases, the sensitive ones and the changed modules ("core"), or, one of the
# nightly's api list, the response shape module's pr-tier cases and the
# changed modules alone, as a broad change's capped pick does ("shape": no
# sensitive case of another module, no usage script). A model the job adds
# to its list for its core cases (--api-extra-core) runs those and the
# sensitive ones on any tier.
PR_CASE_TIERS = ["core", "variant"]
CI_CASE_TIERS = ["core", "variant", "full"]  # flm_api.CI_TIERS
# Label prefixes of the primary packages: Linux XRT for the NPU backends,
# Windows HIPEP for oga-hipep, which no other job tests (build-and-test.yml
# gives both --primary-variant, which the harness's ctx.primary carries).
PRIMARY_LABELS = ("linux-xrt", "windows-hipep")
SENSITIVE_BY_LABEL = {"windows-xrt": ["os"], "linux-hrx": ["runtime"]}
# The scheduled nightly's Windows XRT job (GITHUB_EVENT_NAME schedule, the
# full tier, its own model list: no --models or --required-models) runs
# every case on these models of plan.SUITE_MODELS' full api list: qwen3:0.6b,
# Windows' pick on a pull request, with the cases gated on it, and
# gpt-oss:20b, whose engine has failed on Windows alone (#1442). Each other
# model there runs its core cases and those sensitive to what the job
# names (--sensitive os, which reaches the full-tier #1160 guard), as on a
# pull request's Windows XRT job: the Linux XRT nightly runs every case on
# every model of the list, and the 7 models' variant and full cases took
# about 46 of Windows XRT's 147 minutes on 2026-12-17. A model the change
# adds, a module it changes and the rollback switch still run every case.
NIGHTLY_WINDOWS_LABEL = "windows-xrt"
NIGHTLY_WINDOWS_FULL_API = ("qwen3:0.6b", "gpt-oss:20b")
# Modules whose every case such a model still runs there: gemma4-it:e2b's
# image cases pass on no model of the whole contract above, and the
# Windows pull request pick is qwen3:0.6b, so image decoding would
# otherwise run on no Windows job.
NIGHTLY_WINDOWS_EVERY_TIER = {"gemma4-it:e2b": ["test_images", "test_models"]}
NIGHTLY_WINDOWS_WHY = "nightly: Linux XRT runs this model's variant and full cases"
USAGE_MODULE = "openai_usage"
USAGE_TIER_LINE = re.compile(r'^TIER = "(\w+)"', re.MULTILINE)
# run_all.py --list: "test_x.case tier=core scope=model [sensitive=os]".
LIST_LINE = re.compile(r"^(\S+) tier=(\w+)(?: scope=(\w+))? ?")
LIST_TIMEOUT = 120
MANUAL_WHY = "manual: needs what no CI job provides (see its docstring)"
# A capped pick of a broad change (plan.api_capped): the cases of the modules
# it does not run, reported with this reason rather than their tier's.
CAPPED_WHY = ("broad change: api capped to test_response_shape and the changed "
              "modules (plan.API_BROAD_FAMILIES)")
# A later model of its family on a pull request's Test models line
# (plan.line_api_caps, plan.py API_LINE_FULL_MARK): the cases it leaves out
# say so with these reasons, not their tier's. "core": its core cases, the
# ones sensitive to what the job names and every case of the changed
# modules; "shape", one of the nightly's api list: the response shape
# module and the changed ones. harness.render_markdown counts them apart by
# LINE_PREFIX.
LINE_PREFIX = "Test models line:"
LINE_CORE_WHY = (f"{LINE_PREFIX} a later model of its family on the line runs the api core cases (mark it "
                 "(full api) on the line for every case)")
LINE_CAPPED_WHY = (f"{LINE_PREFIX} a later model of its family on the line, whose every case the nightly runs, "
                   "runs test_response_shape and the changed modules (mark it (full api) on the line for every "
                   "case)")
# A model the job adds to its api list (--api-extra-core, plan.api_extra) for
# its core cases and the sensitive ones the job names: the others say so.
EXTRA_PREFIX = "extra core:"
EXTRA_CORE_WHY = f"{EXTRA_PREFIX} this job runs the api core and sensitive cases of the model (--api-extra-core)"

# A case of scope once (flm_api.SCOPES) checks what the server does before
# any model sees the request, or what no model changes: a refusal, a route,
# a header, the catalog listing, device telemetry. One model per job runs it
# (once_per_job): the job's first model whose run_all.py printed a PASS for
# it, or a FAIL that reached the server; every later model gets it in
# --skip-once and reports it left out with ONCE_WHY. The anchor is per case,
# so a case that skipped on a model (an image case on a text model) or that
# its run did not reach (a crash, a timeout) still runs on the next one. A
# model whose selection is cut for it alone (a --core-only-models smoke
# model, a capped pick, a Test models line's later model of a family, an
# --api-extra-core model, the Windows nightly's core-and-os models) anchors
# nothing; a model the change adds runs every case (but one the line caps,
# which skips them as any model does), and every model runs every case of
# the modules the change touches. Not tagged once, as each
# model's own code runs them: the cases of test_connections that send a
# chat request (a dropped connection reaches the frontend's own cancel
# checks, #608; the slots its requests hold), continue_final_message
# (legacy_empty_media_is_unset), the grammar each model's tokenizer compiles
# (uncompilable_schema) and the Ollama route's logging
# (test_generate_prompt_and_system_are_not_logged).
ONCE_WHY = "scope once: ran with {model}"


class CaseSelection:
    """The cases of this suite one job runs: tiers None means every CI tier
    (sensitive then adds nothing); modules are the ones the change touches,
    of which every case of a CI tier runs whatever the tiers, and so of
    every_tier, which the job runs in full for other reasons. why is the
    reason deselect() gives for the cases the tiers leave out, if not
    their tier; capped_why, for the cases of the modules only_modules
    leaves out."""

    def __init__(self, tiers: list[str] | None, sensitive: list[str] | None,
                 modules: list[str] | None = None, only_modules: list[str] | None = None,
                 every_tier: list[str] | None = None, why: str = "", partial: bool = False,
                 capped_why: str = CAPPED_WHY):
        self.tiers = tiers
        self.sensitive = sensitive
        self.modules = list(modules or [])
        # A capped pick of a broad change (plan.api_capped), or a Test models
        # line's later model of a family of the nightly's api list
        # (plan.line_api_caps "shape"): run_all.py runs only these modules
        # and the changed ones, and the usage script not.
        self.only_modules = None if only_modules is None else list(only_modules)
        self.every_tier = list(every_tier or [])
        self.why = why
        self.capped_why = capped_why
        # Cut for this model alone (core-only, capped, a line's later model
        # of a family, an extra core model, the Windows nightly's core-and-os
        # rule): the scope-once cases it runs anchor nothing.
        self.partial = partial
        # The cases of scope once this model leaves out (--skip-once).
        self.skip_once: list[str] = []

    def args(self) -> list[str]:
        """run_all.py's arguments for this selection."""
        skip = ["--skip-once", ",".join(self.skip_once)] if self.skip_once else []
        if self.tiers is None:
            return ["--tier", ",".join(CI_CASE_TIERS)] + skip
        args = ["--tier", ",".join(self.tiers)]
        if self.sensitive:
            args += ["--sensitive", ",".join(self.sensitive)]
        changed = [m for m in self.modules if m != USAGE_MODULE]
        run_all_modules = list(dict.fromkeys(changed + self.every_tier))
        if self.only_modules is not None:
            args += ["--modules", ",".join(dict.fromkeys(self.only_modules + run_all_modules))]
        if run_all_modules:
            args += ["--all-tiers", ",".join(run_all_modules)]
        return args + skip

    def runs_usage(self, tier: str | None) -> bool:
        """Whether the usage script, whose tests are of this tier, runs."""
        tier = tier or "full"
        if self.only_modules is not None and USAGE_MODULE not in self.modules:
            return False
        if self.tiers is None or USAGE_MODULE in self.modules:
            return tier in CI_CASE_TIERS
        return tier in self.tiers


def case_selection(ctx, model: str = "") -> CaseSelection:
    """Which cases ctx's job runs for model.

    Every case of a CI tier runs with the case tiers off (FLM_CASE_TIERS,
    or the harness's ctx.case_tiers False), for a model the change adds
    (ctx.added), and off the pr tier, but for a model of the scheduled
    nightly's Windows XRT job outside NIGHTLY_WINDOWS_FULL_API
    (nightly_windows_core), which runs its core and sensitive cases. On the
    pr tier, core and variant run until the merge queue is live
    (ctx.mq_live), then core only except on the primary package
    (ctx.primary), and core alone for a model the run names in
    ctx.core_only_models; the sensitivities the job names (ctx.sensitive)
    run whatever their tier, and so does every case of a CI tier in the
    modules the change touches (ctx.api_modules). Without those harness
    fields they follow from the label and CI_MQ_LIVE. A Test models line's
    later model of a family (plan.line_api_caps), which the change requires
    and so adds as far as ctx.added says, runs its core cases, the job's
    sensitive cases and the changed modules ("core"), or, one of the
    nightly's api list, only the pr tier's cases of the response shape
    module and the changed modules, as a broad change's capped pick
    ("shape"); an extra model of the job's (--api-extra-core,
    plan.api_extra) runs its core and sensitive cases, on any tier.
    """
    tier = getattr(ctx, "tier", None)
    label = getattr(ctx, "label", "") or ""
    modules = list(getattr(ctx, "api_modules", None) or [])
    added = getattr(ctx, "added", None)
    if os.environ.get("FLM_CASE_TIERS", "on") == "off" or getattr(ctx, "case_tiers", True) is False:
        return CaseSelection(None, None, modules)
    plan = getattr(ctx, "plan", None)
    # Before the added models' every case: the line's models are all
    # required (--required-models), its later ones of a family too.
    line = line_cap(plan, model)
    if line == "core" or (model and model in extra_core(plan)):
        sensitive = job_sensitivities(ctx, label)
        return CaseSelection(["core"], sorted(sensitive) if sensitive else None, modules,
                             why=LINE_CORE_WHY if line else EXTRA_CORE_WHY, partial=True)
    if not line and model and callable(added) and added(model):
        return CaseSelection(None, None, modules)
    if tier != "pr":
        if nightly_windows_core(ctx, model):
            sensitive = job_sensitivities(ctx, label)
            return CaseSelection(["core"], sorted(sensitive) if sensitive else None, modules,
                                 every_tier=NIGHTLY_WINDOWS_EVERY_TIER.get(model), why=NIGHTLY_WINDOWS_WHY,
                                 partial=True)
        return CaseSelection(None, None, modules)
    mq_live = getattr(ctx, "mq_live", None)
    if mq_live is None:
        mq_live = os.environ.get("CI_MQ_LIVE", "") == "true"
    primary = getattr(ctx, "primary", None)
    if primary is None:
        primary = label.startswith(PRIMARY_LABELS)
    tiers = PR_CASE_TIERS if primary or not mq_live else ["core"]
    core_only = bool(model) and model in (getattr(ctx, "core_only_models", None) or ())
    if core_only:
        tiers = ["core"]  # --core-only-models: its variant cases are the nightly's
    sensitive = job_sensitivities(ctx, label)
    # A broad change caps the api picks of most touched families (plan.py
    # API_BROAD_FAMILIES): such a model runs the response shape module and the
    # changed ones; the full contract stays on the OS pick (the stand-in on
    # both OSes with plan.py's stand-in panel, "model") and the server panel.
    # So does a Test models line's later model of a family the nightly's api
    # list holds (line "shape").
    capped = plan.api_capped() if model and plan is not None and hasattr(plan, "api_capped") else set()
    only_modules = list(API_CAPPED_MODULES) if line == "shape" or model in capped else None
    return CaseSelection(list(tiers) if tiers is not None else None,
                         sorted(sensitive) if sensitive else None, modules, only_modules,
                         partial=core_only or only_modules is not None,
                         capped_why=LINE_CAPPED_WHY if line else CAPPED_WHY)


def line_cap(plan, model: str) -> str:
    """How a Test models line caps model's api cases (plan.line_api_caps):
    "core", "shape", or "" for not at all."""
    if not model or plan is None or not hasattr(plan, "line_api_caps"):
        return ""
    return plan.line_api_caps().get(model, "")


def extra_core(plan) -> list[str]:
    """The models the job adds to its api list for their core cases
    (--api-extra-core, plan.api_extra)."""
    return list(plan.api_extra()) if plan is not None and hasattr(plan, "api_extra") else []


def selection_note(selection: CaseSelection) -> str:
    """The log's line for a selection the Test models line or
    --api-extra-core cuts for its model alone, as it runs: the run.py
    header names the line's caps as planned before the downloads, and a
    family's first model that then did not pull hands its contract on.
    "" for any other selection."""
    mark = "mark it (full api) on the line for every case"
    if selection.why == LINE_CORE_WHY:
        return ("the core cases, the sensitive ones and the changed modules: a later model of its family on the "
                f"Test models line ({mark})")
    if selection.only_modules is not None and selection.capped_why == LINE_CAPPED_WHY:
        return ("test_response_shape and the changed modules: a later model of its family on the Test models line, "
                f"whose every case the nightly runs ({mark})")
    if selection.why == EXTRA_CORE_WHY:
        return "the core cases and the sensitive ones (--api-extra-core)"
    return ""


def once_per_job(ctx) -> bool:
    """Whether the cases of scope once run with one model per job
    (ONCE_WHY): as the harness's own (Context.once_only), on the pr and
    full tiers with the case tiers on; never with FLM_CASE_TIERS=off, which
    a release and the rollback set."""
    if os.environ.get("FLM_CASE_TIERS", "on") == "off" or getattr(ctx, "case_tiers", True) is False:
        return False
    once_only = getattr(ctx, "once_only", None)
    if callable(once_only):
        return bool(once_only())
    return getattr(ctx, "tier", None) in ("pr", "full")


def once_skips(ctx, model: str, selection: CaseSelection, once: dict[str, str] | None,
               scopes: dict[str, tuple[str, str]] | None) -> dict[str, str]:
    """The cases of scope once model leaves out, each with the model it ran
    with: those in once (the job's anchors, case -> model) whose scope the
    listing (scopes, case_tags) says is once, but none for a model the
    change adds, which runs every case (a Test models line's later model of
    a family, whose selection is cut, partial, leaves them out as any
    model does), and none of the modules the change touches."""
    added = getattr(ctx, "added", None)
    if (not once or scopes is None or not once_per_job(ctx)
            or (callable(added) and added(model) and not selection.partial)):
        return {}
    changed = set(selection.modules)
    skips = {name: ran_with for name, ran_with in once.items()
             if scopes.get(name, ("", ""))[1] == "once" and name.split(".")[0] not in changed}
    if selection.only_modules is not None:
        # A capped pick runs these modules only; the others' cases say so.
        runs = set(selection.only_modules) | set(selection.every_tier)
        skips = {name: ran_with for name, ran_with in skips.items() if name.split(".")[0] in runs}
    return skips


def job_sensitivities(ctx, label: str):
    """The sensitivities the job names: the harness's ctx.sensitive (even
    empty), else those of its label (SENSITIVE_BY_LABEL), else None."""
    sensitive = getattr(ctx, "sensitive", None)
    if sensitive is None:
        sensitive = next((tags for prefix, tags in SENSITIVE_BY_LABEL.items()
                          if label.startswith(prefix)), None)
    return sensitive


def nightly_windows_core(ctx, model: str) -> bool:
    """Whether model runs only its core and sensitive cases because it is
    one of the scheduled nightly's own models in its Windows XRT job, and
    not one of NIGHTLY_WINDOWS_FULL_API. Never for a run that names its
    models or required models, nor for a dispatch on the full tier, say one
    to chase a Windows failure: those run every case, and so does a run
    without GITHUB_EVENT_NAME (by hand, or the npu-test action's clean-env)."""
    plan = getattr(ctx, "plan", None)
    return (getattr(ctx, "tier", None) == "full" and bool(model)
            and (getattr(ctx, "label", "") or "").startswith(NIGHTLY_WINDOWS_LABEL)
            and os.environ.get("GITHUB_EVENT_NAME") == "schedule"
            and not getattr(plan, "only_models", None) and not getattr(plan, "required", None)
            and model not in NIGHTLY_WINDOWS_FULL_API)


def usage_tier(script: Path) -> str | None:
    """The tier test_usage_contract.py declares (TIER = "..."), if any."""
    m = USAGE_TIER_LINE.search(script.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def list_cases(run_all: Path, args: list[str],
               errors: list[str] | None = None) -> dict[str, str] | None:
    """The cases run_all.py picks with these selection arguments (none:
    every case), by name, with their tiers; None if it cannot list them,
    after appending why to errors."""
    tags = case_tags(run_all, args, errors)
    return None if tags is None else {name: tier for name, (tier, _) in tags.items()}


def case_tags(run_all: Path, args: list[str],
              errors: list[str] | None = None) -> dict[str, tuple[str, str]] | None:
    """list_cases with each case's scope: name -> (tier, scope)."""
    why = ""
    try:
        out = subprocess.run([sys.executable, str(run_all), "--list", *args],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             cwd=str(run_all.parent), timeout=LIST_TIMEOUT,
                             env=dict(os.environ, PYTHONIOENCODING="utf-8",
                                      PYTHONDONTWRITEBYTECODE="1"))
    except (OSError, subprocess.SubprocessError) as e:
        why = f"cannot run run_all.py --list {' '.join(args)}: {e}"
    else:
        if out.returncode == 0:
            return {m.group(1): (m.group(2), m.group(3) or "model")
                    for m in map(LIST_LINE.match, out.stdout.splitlines()) if m}
        why = (f"run_all.py --list {' '.join(args)} exited {out.returncode}: "
               f"{(out.stderr or out.stdout).strip()[-300:]}")
    print(f"  [{NAME}] {why}", flush=True)
    if errors is not None:
        errors.append(why)
    return None


def sibling_imports(tree: ast.Module) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """What a test module imports from the test modules beside it
    (test_*.py), at its top level: local name -> (module, function) for
    from test_x import f, and local name -> module for import test_x.
    test_case_tiers.py's scanner follows the same imports."""
    imported: dict[str, tuple[str, str]] = {}
    imported_modules: dict[str, str] = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").startswith("test_"):
            for alias in n.names:
                imported[alias.asname or alias.name] = (n.module, alias.name)
        elif isinstance(n, ast.Import):
            for alias in n.names:
                if alias.name.startswith("test_") and "." not in alias.name:
                    imported_modules[alias.asname or alias.name] = alias.name
    return imported, imported_modules


def with_importers(test_dir: Path, modules: list[str]) -> list[str]:
    """modules, then the test modules in test_dir that import from one of
    them, directly or through another (sorted): a helper a changed module
    defines runs in the cases of the modules that use it too. A module that
    cannot be read or parsed imports nothing here."""
    uses: dict[str, set[str]] = {}
    for path in sorted(test_dir.glob("test_*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, ValueError):
            continue
        imported, imported_modules = sibling_imports(tree)
        uses[path.stem] = {m for m, _ in imported.values()} | set(imported_modules.values())
    reached = set(modules)
    while True:
        more = {m for m, used in uses.items() if m not in reached and used & reached}
        if not more:
            break
        reached |= more
    return list(modules) + sorted(reached - set(modules))


def run_all_modules(run_all: Path) -> set[str] | None:
    """The modules run_all.py runs, by name: the names in its MODULES list,
    read from the source rather than imported (which would import every
    test module); None if it has no such list."""
    try:
        tree = ast.parse(run_all.read_text(encoding="utf-8"), filename=str(run_all))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.List)
                and any(isinstance(t, ast.Name) and t.id == "MODULES" for t in node.targets)):
            return {e.id for e in node.value.elts if isinstance(e, ast.Name)}
    return None


def deselect(ctx, model: str, every_case: dict[str, str] | None,
             picked: dict[str, str] | None, run_modules: set[str] | None = None,
             why: str = "", once: dict[str, str] | None = None, capped_why: str = CAPPED_WHY) -> None:
    """Reports the cases of run_all.py this job leaves out for model in
    ctx.deselected, as the harness does its own (Case.gate): the summary
    counts them and results.json lists them. A manual case is among them on
    every job, the nightly too. run_modules, for a capped pick of a broad
    change or a Test models line's capped model, the modules it runs: the
    cases of the others say so (capped_why: CAPPED_WHY, or the selection's,
    CaseSelection.capped_why). once, the cases of scope once it leaves out
    (once_skips): each names the model it ran with (ONCE_WHY). why, if
    given, is the reason of the others in place of their tier
    (CaseSelection.why)."""
    if every_case is None or picked is None:
        return
    for name, tier in every_case.items():
        if name not in picked:
            reason = MANUAL_WHY if tier == "manual" else why or f"{tier} tier"
            if tier != "manual" and once and name in once:
                reason = ONCE_WHY.format(model=once[name])
            if tier != "manual" and run_modules is not None and name.split(".")[0] not in run_modules:
                reason = capped_why
            ctx.deselected.append({"suite": NAME, "case": name, "model": model, "tier": tier, "why": reason})


# test_device_load.activity_belongs_to_the_serving_process (the #1160 guard)
# needs FLM_TEST_DEVICE_LOAD naming the device the model runs on, on a
# Windows host whose counters report per-process use: the nightly's Windows
# XRT and Windows HIPEP jobs. It is a full case, so the nightly gets the
# variable, and so does a pull request that changes test_device_load.py (it
# runs every case of the module); any other pull request's Windows XRT job
# runs the case (sensitive os) to a skip, as before.
DEVICE_LOAD_LABELS = ("windows-xrt", "windows-hipep")
DEVICE_LOAD_MODULE = "test_device_load"


def device_load_env(ctx, model: str) -> dict[str, str]:
    """FLM_TEST_DEVICE_LOAD for model on a job that can measure it and runs the
    guard (the nightly, or a pull request that changes its module), else nothing."""
    label = getattr(ctx, "label", "") or ""
    runs_it = (getattr(ctx, "tier", None) == "full"
               or DEVICE_LOAD_MODULE in (getattr(ctx, "api_modules", None) or []))
    if not runs_it or not label.startswith(DEVICE_LOAD_LABELS):
        return {}
    backend = getattr(ctx.plan.model(model), "backend", "") or ""
    return {"FLM_TEST_DEVICE_LOAD": "gpu" if backend in GPU_BACKENDS else "npu"}


# Content logging mode pinned on this suite's server and declared to run_all.py
# so test_request_id.py and test_log_privacy.py match the server even if the
# runner environment sets FLM_LOG_CONTENT or FLM_LOG_RAW_OUTPUT.
LOG_CONTENT = "0"


def run(ctx) -> None:
    models = ctx.plan.suite(NAME)
    if not models:
        return
    tests = ctx.repo_root / "src" / "test"
    run_all = tests / "openai_api_test" / "run_all.py"
    auto_model_test = tests / "openai_api_test" / "test_auto_model.py"
    usage = tests / "openai_usage" / "test_usage_contract.py"
    with ctx.case(NAME, "scripts-present", tier="core", scope="once",
                  os_reviewed="checks the checkout holds the scripts") as case:
        case.gate()
        missing = [str(p) for p in (run_all, auto_model_test, usage) if not p.is_file()]
        # The workflow sparse-checks-out these directories; a path change there
        # would otherwise look like every model passing nothing.
        expect(not missing, f"missing: {', '.join(missing)}")
    if case.status != PASS:
        ctx.not_attempted(NAME, models, "API test scripts missing")
        return

    # The hook fails only prompts that contain FLM_TEST_PREFILL_FAULT, which only
    # test_errors.py's prefill_fault case sends; it skips without the hook.
    with ctx.server(NAME, env={
        "FLM_TEST_PREFILL_FAULT": "throw",
        "FLM_LOG_CONTENT": LOG_CONTENT,
        "FLM_LOG_RAW_OUTPUT": LOG_CONTENT,
    }) as server:
        # The cases of scope once that ran, each with the model it ran with
        # (once_skips): later models leave them out.
        once: dict[str, str] = {}
        for i, model in enumerate(models):
            try:
                test_model(ctx, server, model, run_all, usage, once)
            except ServerGone:
                ctx.not_attempted(NAME, models[i + 1:], "server could not be restarted")
                raise

    # Its routing is host logic, so one conversational model will do: prefer non-excluded
    # candidates (on a GPU backend the smallest, else the first). If every planned model is
    # excluded from conversational Auto (e.g. a dedicated/single-turn-only family plan),
    # verify the excluded-only empty-pool contract instead.
    conversational = [m for m in models if not getattr(ctx.plan.model(m), "single_turn", False)
                      and m not in AUTO_MODEL_EXCLUDED]
    pool = conversational or models
    anchor = (min(pool, key=lambda m: (ctx.plan.model(m).size, m)) if getattr(ctx.plan, "backend", "")
              else pool[0])
    test_auto_model_rules_only(ctx, anchor, auto_model_test, excluded_only=not conversational)


def auto_model_changed(ctx, auto_model_test: Path) -> bool:
    """Whether the change touches test_auto_model.py, or a module it imports
    from (ctx.api_modules, with_importers): then the rules-only auto server
    runs whatever its tier, as every case of a changed module does."""
    modules = list(getattr(ctx, "api_modules", None) or [])
    return bool(modules) and auto_model_test.stem in with_importers(auto_model_test.parent, modules)


def test_auto_model_rules_only(ctx, model: str, auto_model_test: Path, *,
                               excluded_only: bool = False) -> None:
    """Runs the auto row, validation ordering and routed JSON/SSE/header
    contracts (AUTO_MODEL_CASES) on one rules-only --auto-model server.

    Pinned to the already-planned anchor model via --auto-models (no --decision /
    d3 sidecar, no new pulls), covering both NPU and GPU API plans. When the
    entire planned model set is excluded from conversational Auto, verifies the
    empty-pool contract (AUTO_MODEL_EMPTY_CASES, FLM_TEST_AUTO_EMPTY=1).
    """
    cases = AUTO_MODEL_EMPTY_CASES if excluded_only else AUTO_MODEL_CASES
    env = ({**AUTO_MODEL_ENV, "FLM_TEST_AUTO_EMPTY": "1", "FLM_TEST_NO_ENGINE": "1"}
           if excluded_only else AUTO_MODEL_ENV)
    server_args = ["--auto-model", "--auto-models", model]
    always_thinks = ["--always-thinks"] if ctx.plan.model(model).always_thinks else []
    expected_cases = [f"{AUTO_MODEL_CASE_PREFIX}test_auto_model.{name}" for name in cases]
    expected_summary = (len(cases), 0, 0)
    with ctx.server(f"{NAME}-auto-model", server_args) as server:
        args = [model, "--endpoint", server.base_url, "--timeout", str(ctx.request_timeout),
                *always_thinks, *(arg for name in cases for arg in ("-k", name))]
        with ctx.case(NAME, "auto_model_rules_only", model, server, tier="variant",
                      os_reviewed="runs test_auto_model.py; routing is host logic") as case:
            case.gate(changed=auto_model_changed(ctx, auto_model_test))
            parser = RunAllParser(ctx, model, server, case_prefix=AUTO_MODEL_CASE_PREFIX)
            out = run_script(ctx, auto_model_test, args, model, AUTO_MODEL_TIMEOUT,
                             on_line=parser.feed, extra_env=env)
            case.data.update(out.data())
            parser.flush()
            expect(server.alive(),
                   f"flm serve exited during {auto_model_test.name}, after "
                   f"{parser.last_case or 'no case'}")
            parser.check(out)
            if parser.summary != expected_summary or parser.cases != expected_cases:
                case.data["output_tail"] = out.tail()
            expect(parser.summary == expected_summary,
                   f"expected {len(cases)} passed, 0 failed, 0 skipped from "
                   f"{auto_model_test.name}, got {parser.summary}")
            expect(parser.cases == expected_cases,
                   f"expected cases {expected_cases}, ran {parser.cases}")


def test_model(ctx, server, model: str, run_all: Path, usage: Path,
               once: dict[str, str] | None = None) -> None:
    # The first load on Windows: the model directory (SHGetFolderPathA or
    # FLM_MODEL_PATH), paths joined with backslashes and opened as ANSI, the
    # delay-loaded engine DLL. Every api case depends on it.
    with ctx.case(NAME, "load", model, server, tier="core", sensitive=("os",),
                  guards="#1066 / 72d54c0a (delay-loaded engine DLL), issue #83 (model "
                         "directory)") as case:
        # Loading (and downloading) gets its own case and timeout, so a model
        # that cannot load is one failure rather than every case timing out.
        server.client.chat(model, [{"role": "user", "content": "Hi"}], stream=False,
                           max_tokens=1, temperature=0, top_k=1)
    if case.status != PASS:
        return

    def common() -> list[str]:
        # Read at each use: a crash during run_all.py restarts flm serve on a
        # new port before test_usage_contract.py runs.
        return [model, "--endpoint", server.base_url, "--timeout", str(ctx.request_timeout)]

    info = ctx.plan.model(model)
    always_thinks = ["--always-thinks"] if info.always_thinks else []
    if info.reasoning_budget:
        always_thinks += ["--reasoning-budget", str(info.reasoning_budget)]
    selection = case_selection(ctx, model)
    note = selection_note(selection)
    if note:
        print(f"  [{NAME}] {model}: {note}", flush=True)
    # A changed module's helpers run in the modules that import them, which
    # run every case too; run_all.py refuses a module it does not run
    # (test_backend_metadata), and would then run nothing: only its MODULES
    # reach --all-tiers.
    changed = with_importers(run_all.parent, selection.modules)
    if changed != selection.modules:
        print(f"  [{NAME}] {model}: also every case of "
              f"{', '.join(changed[len(selection.modules):])}, which import from "
              f"{', '.join(selection.modules)}", flush=True)
    known = run_all_modules(run_all)
    selection.modules = [m for m in changed
                         if m == USAGE_MODULE or (known is not None and m in known)]
    selection.every_tier = [m for m in selection.every_tier if known is not None and m in known]
    errors: list[str] = []
    if known is None and any(m != USAGE_MODULE for m in changed):
        errors.append(f"no MODULES list in {run_all.name}: the changed modules "
                      f"run only the cases of this job's tiers")
    scopes = case_tags(run_all, [], errors)
    every_case = None if scopes is None else {name: tier for name, (tier, _) in scopes.items()}
    skips = once_skips(ctx, model, selection, once, scopes)
    selection.skip_once = sorted(skips)
    picked = list_cases(run_all, selection.args(), errors)
    if every_case is None or picked is None:
        errors.append("the cases this job leaves out are not reported")
    if errors:
        # A warning rather than a silence: the report would otherwise look
        # as if this job left nothing out.
        ctx.record(Result(NAME, "case_listing", WARN, model, "; ".join(errors)))
    run_modules = (None if selection.only_modules is None else
                   set(selection.only_modules) | {m for m in selection.modules if m != USAGE_MODULE}
                   | set(selection.every_tier))
    deselect(ctx, model, every_case, picked, run_modules, selection.why, skips, selection.capped_why)
    with ctx.case(NAME, "openai_api_test", model, server, tier="core",
                  os_reviewed="runs run_all.py as a process; its modules' cases carry "
                              "their own sensitivities") as case:
        parser = RunAllParser(ctx, model, server)
        timeout = LONG_REASONING_RUN_ALL_TIMEOUT if info.reasoning_budget else RUN_ALL_TIMEOUT
        out = run_script(ctx, run_all, common() + always_thinks + selection.args(), model, timeout,
                         on_line=parser.feed, server_log=server.log_path,
                         extra_env=device_load_env(ctx, model))
        case.data.update(out.data())
        parser.flush()
        # Before the output checks: after a crash, they would only blame run_all.py.
        expect(server.alive(), f"flm serve exited during run_all.py, in "
                               f"{parser.module} after {parser.last_case or 'no case'}")
        parser.check(out)
    if once is not None and scopes is not None and not selection.partial and once_per_job(ctx):
        for name in parser.ran:
            if scopes.get(name, ("", ""))[1] == "once":
                once.setdefault(name, model)
    tier = usage_tier(usage)
    if not selection.runs_usage(tier):
        capped = selection.only_modules is not None and tier != "manual"
        ctx.deselected.extend(
            {"suite": NAME, "case": name, "model": model, "tier": tier or "full",
             "why": MANUAL_WHY if tier == "manual" else selection.capped_why if capped
             else selection.why or f"{tier or 'full'} tier"}
            for name in USAGE_TESTS.values())
        return
    with ctx.case(NAME, "openai_usage", model, server, tier="core",
                  os_reviewed="runs test_usage_contract.py as a process; usage is host "
                              "logic") as case:
        out = run_script(ctx, usage, common(), model, USAGE_TIMEOUT)
        case.data.update(out.data())
        check_usage(ctx, model, out)
        expect(server.alive(), f"flm serve exited during test_usage_contract.py "
                               f"({out.status_text()})")


class ScriptOutput:
    def __init__(self, script: Path, log: Path):
        self.script = script
        self.log = log
        self.lines: list[str] = []
        self.returncode: int | None = None
        self.killed = ""  # why run_script() stopped it, if it did
        self.seconds = 0.0

    def tail(self, count: int = 40) -> str:
        return "\n".join(self.lines[-count:])

    def last_line(self) -> str:
        return next((l.strip() for l in reversed(self.lines) if l.strip()), "(no output)")

    def status_text(self) -> str:
        if self.killed:
            return f"killed: {self.killed}"
        return f"exit code {self.returncode}"

    def data(self) -> dict:
        data = {"log": self.log.name, "exit_code": self.returncode,
                "seconds": round(self.seconds, 1)}
        if self.killed or self.returncode != 0:
            data["output_tail"] = self.tail()
        return data


def run_script(ctx, script: Path, args: list[str], model: str, timeout: float,
               on_line=None, *, server_log: Path | None = None,
               extra_env: dict[str, str] | None = None, suite: str = NAME) -> ScriptOutput:
    """Runs one test script to completion or timeout, keeping its output.

    on_line sees each line as it comes and may return a reason to stop the
    script early. The output also goes to a log file next to the server logs, since the
    report keeps only a tail of it.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    out = ScriptOutput(script, ctx.out_dir / f"{suite}-{script.stem}-{safe}.log")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    if server_log is not None:
        resolved_log = str(server_log.resolve())
        env["FLM_TEST_MESSAGES_SERVER_LOG"] = resolved_log
        env["FLM_TEST_SERVER_LOG"] = resolved_log
        env["FLM_TEST_LOG_CONTENT"] = LOG_CONTENT
    if extra_env:
        env.update(extra_env)
    # The catalog the package under test ships (beside flm in the Linux portable tarball
    # and the Windows zip), which its server reads, not the src/model_list.json the test
    # jobs also get beside the test scripts. Absolute: the script runs in its own directory.
    flm = shutil.which(ctx.flm_bin) or ctx.flm_bin
    catalog = Path(flm).absolute().parent / "model_list.json"
    if catalog.is_file():
        env.setdefault("FLM_MODEL_LIST", str(catalog))
    cmd = [sys.executable, "-u", str(script)] + args
    print(f"  [{suite}] {model}: {script.name} (log: {out.log.name})", flush=True)
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            cwd=str(script.parent), env=env)

    def kill(reason: str) -> None:
        if not out.killed:
            out.killed = reason
        proc.kill()

    # A timer rather than communicate(timeout=) so lines are seen as they come.
    timer = threading.Timer(timeout, kill, args=(f"timed out after {timeout:.0f}s",))
    timer.start()
    try:
        with open(out.log, "w", encoding="utf-8") as log:
            log.write(" ".join(cmd) + "\n\n")
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                out.lines.append(line)
                log.write(line + "\n")
                log.flush()
                stop = on_line(line) if on_line is not None else None
                if stop:
                    kill(stop)
        out.returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    out.seconds = time.monotonic() - started
    return out


class RunAllParser:
    """Turns flm_api runner output into one case per result line, as it arrives.

    A FAIL's message can span lines, so each result is recorded when the
    next marker line (or the end of output) closes it.
    """

    def __init__(self, ctx, model: str, server, *, case_prefix: str = "", suite: str = NAME):
        self.ctx = ctx
        self.suite = suite
        self.model = model
        self.server = server
        self.case_prefix = case_prefix
        self.module = ""
        self.summary = None
        self.counts = {PASS: 0, FAIL: 0, SKIP: 0}
        self.last_case = ""
        self.cases: list[str] = []
        # The cases that ran: a PASS, or a FAIL that reached the server.
        self.ran: list[str] = []
        self._pending: Result | None = None

    def feed(self, line: str) -> str | None:
        m = CASE_LINE.match(line)
        if m:
            self.flush()
            mark, name, seconds, detail = m.groups()
            self._pending = Result(self.suite, f"{self.case_prefix}{name}", STATUS[mark], self.model,
                                   (detail or "").strip(), float(seconds or 0))
            if "cannot reach the server" in self._pending.detail and self.server.died(grace=3):
                # Every later case would fail the same way; the crash is the
                # one failure worth reporting, and the server needs a restart.
                return "flm serve died"
            return None
        m = MODULE_LINE.match(line) or SUMMARY_LINE.match(line)
        if m:
            self.flush()
            if len(m.groups()) == 1:
                self.module = m.group(1)
            else:
                self.summary = tuple(int(g) for g in m.groups())
            return
        if line.startswith("Traceback (most recent call last)"):
            # run_cases() lets anything but an assertion or a connection error
            # escape, which ends the run; check() reports that, not the case
            # that happened to print last.
            self.flush()
        elif self._pending is not None and self._pending.status == FAIL and line.strip():
            self._pending.detail += "\n" + line

    def flush(self) -> None:
        if self._pending is not None:
            self.ctx.record(self._pending)
            self.counts[self._pending.status] += 1
            self.last_case = self._pending.case
            self.cases.append(self._pending.case)
            if self._pending.status == PASS or (self._pending.status == FAIL and not
                                                self._pending.detail.startswith("cannot reach the server")):
                self.ran.append(self._pending.case)
            self._pending = None

    def check(self, out: ScriptOutput) -> None:
        """Checks what the per-case lines cannot show: a timeout, a crash
        between cases, or output this parser did not understand."""
        script = out.script.name
        where = self.module or "startup"
        total = sum(self.counts.values())
        expect(not out.killed, f"{script} {out.status_text()}, in {where} "
                               f"after {self.last_case or 'no case'}")
        expect(total, f"{script} printed no result lines ({out.status_text()}): "
                      f"{out.last_line()}")
        expect(self.summary is not None,
               f"{script} stopped in {where} after {self.last_case} "
               f"({out.status_text()}): {out.last_line()}")
        parsed = (self.counts[PASS], self.counts[FAIL], self.counts[SKIP])
        expect(parsed == self.summary, f"parsed {parsed} pass/fail/skip but {script} "
                                       f"reported {self.summary}")
        expect((out.returncode != 0) == (self.counts[FAIL] > 0),
               f"{script} exit code {out.returncode} with {self.counts[FAIL]} failed cases")


def check_usage(ctx, model: str, out: ScriptOutput) -> None:
    """Records the usage script's two tests as cases.

    It stops at the first failure, printing "FAIL: why" for a contract
    violation or a traceback for anything else, so a test that started and
    did not pass failed with that message, and a later one never ran.
    """
    started, passed = [], set()
    reason = ""
    for line in out.lines:
        m = USAGE_START.match(line)
        if m:
            started.append(m.group(1))
        m = USAGE_PASSED.match(line)
        if m:
            passed.add(m.group(1))
        m = USAGE_FAIL.match(line)
        if m:
            reason = m.group(1)
    expect(started, f"test_usage_contract.py printed no tests ({out.status_text()}): "
                    f"{out.last_line()}")
    blocked = ""
    for number, name in USAGE_TESTS.items():
        if number in passed:
            ctx.record(Result(NAME, name, PASS, model))
        elif number in started:
            why = reason or out.last_line()
            if out.killed:
                why = f"{out.status_text()}; last line: {out.last_line()}"
            ctx.record(Result(NAME, name, FAIL, model, why,
                              data={"output_tail": out.tail(15)}))
            blocked = blocked or name
        elif blocked:
            ctx.record(Result(NAME, name, SKIP, model, f"not run: {blocked} failed first"))
        else:
            ctx.record(Result(NAME, name, FAIL, model,
                              f"never started ({out.status_text()}): {out.last_line()}"))
    expect(not out.killed, f"test_usage_contract.py {out.status_text()}")
    all_passed = all(n in passed for n in USAGE_TESTS)
    expect((out.returncode == 0) == all_passed,
           f"test_usage_contract.py exit code {out.returncode} but "
           f"{len(passed)} of {len(USAGE_TESTS)} tests passed")
