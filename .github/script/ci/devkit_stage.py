#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Stages a pull request's dev-kit engines and kernels into the product builds.

    devkit_stage.py --out <dir> --head-sha <sha> --base-sha <sha> [--repo <checkout>]
                    [--families <csv>] [--libs <short>-<runtime>=<dir> ...]
                    [--xclbins <dir>] [--kernel-models <json list, default $DEVKIT_KERNEL_MODELS>]
                    [--suites <changes suites>] [--product-families <csv>]
                    [--one-model-families <csv>] [--product-kernel-models <csv>]
                    [--new-models <csv>] [--require-all] [--full-refresh]
                    [--runtimes xrt,hrx] [--panel <changes panel>]
                    [--test-models <csv> [--test-models-report <file>]] [--github-output]

Build and Test's devkit-stage job runs this once, on a hosted runner, after
the dev-kit builds (devkit-engines, devkit-xclbins) and before the product
builds, on a pull request whose dev-kit engine or kernel source changed
(changes.py devkit_stage) and on the dev-kit full refresh. It decides which
dev-kit files go into which product build, checks them, and writes, for
each system and runtime (<short> lin or win, <runtime> xrt or hrx):

  <out>/stage-<short>-<runtime>/   the files at their repository paths
                                   (src/lib/<runtime>/..., src/xclbins/...)
                                   and devkit-stage.sha256 (sha256sum's
                                   format) listing exactly them; uploaded as
                                   devkit-stage-<short>-<runtime>, which
                                   .github/actions/devkit-stage-apply copies
                                   over the build's checkout before CMake runs
  <out>/manifest-<os>-<runtime>/manifest.json
                                   the record devkit_swap.py reads (below);
                                   uploaded as devkit-stage-manifest-<os>-
                                   <runtime>, kept 30 days

Nothing is committed: the packages built from the staged tree are the state
after a swap (flm-dev-kit/AGENTS.md, "Prebuilt binaries"), so the product
NPU tests test exactly the bytes devkit_swap.py fetch would commit.

Engines (from --libs, the devkit-libs-<short>-<runtime> artifacts), for
the runtimes of --runtimes (changes.py devkit_runtimes: "hrx" alone when
only the pinned HRX package changed; the other runtime's systems get no
engine, and kernels as usual): those
whose engines.json families meet --families (changes.py devkit_families),
or every engine and shared unit when --families holds every engine's
families (devkit_overlay.units_to_overlay); for each, its library (the
Makefile TARGET devkit_check.py reads, devkit_check.unit_library): Linux
lib<name>.so, Windows <name>.dll and the <name>.lib import library the
build links against. A file src/lib/<runtime>/ has is replaced; a file it
lacks is new, which is allowed because the unit is an engines.json entry
(a new engine). The ABI check of devkit_overlay.py then runs on the
runtime's libraries as they will be (src/lib/<runtime>/, and on Windows the
runtime libraries under src/lib/ the package ships beside them): a replaced
library's exports and imports against the one it replaces and the rest; a
new library has nothing to compare with. flm itself is relinked by the
build, so the linker checks its imports.

Kernels (from --xclbins, the devkit-xclbins artifact, <folder>/<slot>):
for each --kernel-models model (devkit-xclbins' bench-models that also got
a kernel: the models whose kernel source or kernel_assignment.json entry
changed; not the canary builds a CI change makes, nor shipped kernels
rebuilt only to compare), the slots its kernel_assignment.json entry
assigns, into src/xclbins/<folder>/<slot> in every build. Only assigned
slots are staged, so a new file is always a declared one. A model outside
the NPU catalog (served elsewhere, e.g. SmolVLA) is left out: no product
test would load its kernels.

Every path is checked as devkit_swap.py fetch checks a manifest's
(devkit_swap.check_entry_path), every source is a regular file of the
expected format, never a symbolic link. Every binary the catalog needs
that the checkout lacks (devkit_check.required_binaries: an assigned slot,
an engine library of either runtime; what devkit_check.py --pending-ok
reports as pending on a pull request, a new model's or engine's) must be
staged here; one that is not is an error, as it is without a pull
request.

Test selection for the four product test jobs (outputs): the union of the
product's (changes.py's suites, families, one_model_families, new_models
and kernel_models: --suites, --product-families, --one-model-families,
--new-models, --product-kernel-models) and the dev kit's
(devkit_overlay.select_tests: the families of the staged engines, the
staged kernels' picks), split as changes.py splits a pull request's:
suites and hrx-suites (less api and serving, as .github/actions/
detect-changes gives them), from the staged engines' families and the
staged kernels' picks too; families (every model: the product's, and a
draft family of two kinds of drafter, changes.TWO_DRAFTER_FAMILIES, whose
engine is staged or whose models load a staged kernel); one-model-families
(the product's and the staged engines' families, bar those in families:
npu_test plan.py tests one model of each); kernel-models (the product's,
and the staged kernels' picks by changes.py's rule for a changed
src/xclbins/ file: each output the staged slots hold, the artifact
kernel_assignment.json puts in them (of an artifact of several designs, the
design of the slot's name: changes.slot_outputs), runs on the smallest NPU
catalog model that loads a staged slot holding it (changes.kernel_loads,
where a verify kernel is its draft package's alone; pick_kernel_models),
unless a model the run tests anyway loads one (one of a family in families,
a new model, one of the product's kernel models); the Qwen3.5-2B lm_head
staged into qwen3.5:2b's, minicpm-v-4.7-moe:35b-a3b's and
qwen3.6-moe:35b-a3b's folders runs on qwen3.5:2b. plan.py requires each
as it is, and it stands for its family. When a staged slot's output cannot
be told, one model per family of the staged kernels' models instead,
PR_CHAT's pick else the smallest, as before:
changes.one_kernel_model_per_family); required (the new models;
when every engine is staged, also the smallest model of each engine the pr
tier loads no model of, unpicked_engine_models) and hrx-required (the same
for the HRX jobs: the unpicked models go to the jobs of the runtimes
staged; none with --panel, when the jobs run a panel on this pull request
(any of npu_test plan.py PANELS: server, http, or model, the stand-in
beside the touched families) and load its models only; the merge queue,
after the swap, selects as the pull request does: one model of each
swapped engine's families, and the swapped kernels' picks by the same
rule, changes.py kernel_models). The dev-kit full refresh (--require-all,
--full-refresh) splits nothing: families holds the staged engines' families
too (none when every engine is staged), required every NPU catalog model,
and one-model-families and kernel-models are empty. When something is
staged, suites and hrx-suites are never empty: flm links every engine at
start-up, so any chat run loads a staged engine.

With the pull request's Test models line (--test-models: changes.py's
test_models, the NPU models the product test jobs then test instead of the
selection above, which the outputs still give), the summary names, and
--test-models-report writes for the pull request's Test models comment
(changes.py check_models_report's devkit-stage report), what of this
selection no model of the line covers (models_line_items): the staged
kernel outputs no listed model loads, each with the smallest model that
does (the outputs and loaders kernel-models picks by, staged_outputs: a
verify kernel is its draft package's alone); with a panel (--panel), the
panel's and the suites' own models of the suites the jobs run (the dev kit
adds suites to the product's, and every engine staged runs the panel), and
with every engine staged and no panel the whole pr tier and those suites'
own models; the models required so that each staged engine loads once; and
the listed models that load in none of the jobs' suites. Nothing else
changes with it: what is staged, the manifests and the outputs are the
same.

Manifest, schema 2:
  schema, os, runtime, run_id and run_attempt ($GITHUB_RUN_ID,
  $GITHUB_RUN_ATTEMPT), head_sha (--head-sha: the commit built), base_sha
  (--base-sha: the main commit the run built on), full_refresh, and files,
  one entry per staged file:
    kind          engine or kernel
    repo_path     src/lib/<runtime>/<file> or src/xclbins/<folder>/<slot>
    artifact, artifact_path
                  where the bytes came from (devkit-libs-<short>-<runtime>
                  or devkit-xclbins, and the path inside it), for fetch
    size, sha256, git_sha1 (the git blob id of the bytes)
    new           true when the checkout has no file at repo_path
and selection, the outputs below that pick what the four portable test jobs
test (SELECTION_OUTPUTS: the same in every manifest of a run), which the
merge queue carry reads (Build and Test's changes step "Queue carry": a
staged run's test jobs tested these, not the changes job's selection); a
reader of the files ignores it.
The product test job of that system and runtime must pass for its files to
count as tested (devkit_swap.py TEST_JOBS).

Outputs (printed, and appended to $GITHUB_OUTPUT with --github-output):
staged (true when any file is staged), suites, hrx-suites, families,
one-model-families, required, hrx-required, kernel-models, count. A
Markdown summary goes to
$GITHUB_STEP_SUMMARY. Exit 1 on an error (nothing written then), 2 on bad
arguments. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import devkit_check  # noqa: E402
import devkit_overlay  # noqa: E402
import devkit_swap  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from npu_test.plan import NON_CHAT_FAMILIES, PANELS, PR_CHAT, SUITE_MODELS  # noqa: E402

REPO_ROOT = HERE.parents[2]
MANIFEST_SCHEMA = 2
SUMS_FILE = "devkit-stage.sha256"
# The outputs a manifest records as its selection (above).
SELECTION_OUTPUTS = ("staged", "suites", "hrx-suites", "families", "one-model-families", "required", "hrx-required",
                     "kernel-models")
# (os, runtime) pairs, in output order.
TARGETS = (("linux", "xrt"), ("linux", "hrx"), ("windows", "xrt"), ("windows", "hrx"))
# detect-changes' HRX suites for "all": the HRX packages skip api and serving.
HRX_ALL = "chat,prefix_cache,embedding,rerank,tts,decision,asr"
HRX_SKIP = {"api", "serving", "none"}
# A Windows import library is an ar archive.
AR_MAGIC = b"!<arch>\n"


def short(os_name: str) -> str:
    return devkit_swap.SHORT_OS[os_name]


def stage_artifact(os_name: str, runtime: str) -> str:
    return f"devkit-stage-{short(os_name)}-{runtime}"


@dataclass
class Staged:
    """One file to stage: where it comes from and the repository path it becomes."""
    kind: str
    repo_path: str
    source: Path
    artifact: str
    artifact_path: str


@dataclass
class Plan:
    files: dict = field(default_factory=dict)   # (os, runtime) -> [Staged]
    notes: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    outputs: dict = field(default_factory=dict)
    # Every engine is staged (select's every), and then, when no panel runs,
    # the models required so that each staged engine loads once
    # (unpicked_engine_models).
    every: bool = False
    unpicked: list = field(default_factory=list)
    # With a Test models line (--test-models), what of the selection above
    # no model of the line covers (models_line_items); None without one.
    test_items: Optional[list] = None


def csv(value: str) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


def magic_ok(path: Path, os_name: str) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(8)
    if path.suffix == ".lib":
        return head == AR_MAGIC
    return head[:2] == b"MZ" if os_name == "windows" else head[:4] == b"\x7fELF"


def regular_file(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def library_of(repo: Path, unit: str) -> str:
    """The library detail/<unit> builds (devkit_check's reading of its
    Makefile TARGET), else devkit_overlay's name for it."""
    found = devkit_check.unit_library(repo / devkit_check.DLL, unit, [])
    return found or devkit_overlay.lib_stem(unit)


def engine_files(repo: Path, units: list[str], os_name: str) -> list[str]:
    out = []
    for unit in units:
        lib = library_of(repo, unit)
        out += [f"{lib}.dll", f"{lib}.lib"] if os_name == "windows" else [f"lib{lib}.so"]
    return out


def runtime_binaries(repo: Path, os_name: str, runtime: str) -> dict[str, Path]:
    """Library name (lower case on Windows) -> its file, for the ABI check:
    src/lib/<runtime>/, and on Windows also the runtime libraries directly
    under src/lib/ the package ships beside them (the runtime's own win)."""
    lib = repo / "src" / "lib"
    pattern = "*.dll" if os_name == "windows" else "*.so"
    dirs = [lib, lib / runtime] if os_name == "windows" else [lib / runtime]
    out: dict[str, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob(pattern)):
            if regular_file(p) and devkit_overlay.readable(p, os_name):
                out[p.name.lower() if os_name == "windows" else p.name] = p
    return out


def plan_engines(repo: Path, plan: Plan, os_name: str, runtime: str, units: list[str],
                 libs: Optional[Path]) -> list[Staged]:
    if not units:
        return []
    label = f"{os_name} {runtime}"
    if libs is None or not libs.is_dir():
        plan.errors.append(f"{label}: engines to stage ({', '.join(units)}) but no dev-kit libraries "
                           f"({devkit_swap.libs_artifact(os_name, runtime)})")
        return []
    artifact = devkit_swap.libs_artifact(os_name, runtime)
    out = []
    for name in engine_files(repo, units, os_name):
        repo_path = f"src/lib/{runtime}/{name}"
        why = devkit_swap.check_entry_path("engine", repo_path, os_name, runtime)
        src = libs / name
        if why:
            plan.errors.append(f"{label}: {why}")
        elif not regular_file(src):
            plan.errors.append(f"{label}: {name} is not in the dev-kit libraries ({artifact})")
        elif not magic_ok(src, os_name):
            plan.errors.append(f"{label}: the dev-kit {name} is not a {os_name} "
                               f"{'import library' if name.endswith('.lib') else 'library'}")
        else:
            out.append(Staged("engine", repo_path, src, artifact, name))
    if plan.errors:
        return out
    # The ABI check, on the runtime's libraries as they will be.
    current = runtime_binaries(repo, os_name, runtime)
    final: dict[Path, Path] = {p: p for p in current.values()}
    replaced = set()
    for s in out:
        if s.repo_path.endswith(".lib"):
            continue
        dest = repo.joinpath(*s.repo_path.split("/"))
        key = dest.name.lower() if os_name == "windows" else dest.name
        place = current.get(key, dest)
        final[place] = s.source
        if place in current.values() and place.is_file():
            replaced.add(place)
    try:
        for e in devkit_overlay.abi_errors_of(final, os_name, replaced):
            plan.errors.append(f"{label}: {e}")
    except (devkit_overlay.BinaryError, struct.error, ValueError, IndexError) as exc:
        plan.errors.append(f"{label}: cannot read the symbol tables of src/lib/{runtime} or the dev-kit "
                           f"libraries: {exc}")
    return out


def plan_kernels(repo: Path, plan: Plan, xclbins: Optional[Path], models: list[str],
                 assignment: dict, catalog: dict) -> tuple[list[Staged], list[str]]:
    """(the kernels to stage, the catalog models they serve)."""
    if not models:
        return [], []
    if xclbins is None or not xclbins.is_dir():
        plan.errors.append(f"kernels to stage for {', '.join(models)} but no dev-kit kernels "
                           f"({devkit_swap.XCLBINS_ARTIFACT})")
        return [], []
    out, served, seen = [], [], set()
    for model in models:
        entry = assignment.get(model)
        if not isinstance(entry, dict) or not isinstance(entry.get("folder"), str):
            plan.notes.append(f"{model}: no kernel_assignment.json entry; nothing staged for it")
            continue
        if model not in catalog:
            plan.notes.append(f"{model}: not an NPU catalog model, so no product test would load its "
                              "kernels; not staged")
            continue
        folder, got = entry["folder"], 0
        for slot in sorted(entry.get("kernels") or {}):
            repo_path = f"src/xclbins/{folder}/{slot}"
            why = devkit_swap.check_entry_path("kernel", repo_path, "linux", "xrt")
            if why:
                plan.errors.append(why)
                continue
            src = xclbins.joinpath(folder, slot)
            if not regular_file(src):
                continue  # not rebuilt: the shipped one stays
            got += 1
            if repo_path not in seen:
                seen.add(repo_path)
                out.append(Staged("kernel", repo_path, src, devkit_swap.XCLBINS_ARTIFACT, f"{folder}/{slot}"))
        if got:
            served.append(model)
        else:
            plan.notes.append(f"{model}: the dev-kit kernels hold none of its slots; nothing staged for it")
    return out, served


def union_suites(product: str, devkit: str, staged: bool) -> str:
    """The suites of both selections ("all" wins; "none" is nothing)."""
    product = product or "none"
    if product == "all":
        return "all"
    names = set(csv(product)) - {"none"} | set(csv(devkit))
    if not names and staged:
        names = {"chat"}
    return ",".join(s for s in changes.SUITES if s in names) or "none"


def hrx_suites(suites: str) -> str:
    if suites == "all":
        return HRX_ALL
    return ",".join(s for s in csv(suites) if s not in HRX_SKIP)


def pr_tier_models(catalog: dict, pr_chat: Optional[dict] = None, suite_models: Optional[dict] = None,
                   non_chat: Optional[set] = None) -> set:
    """The models npu_test's pr tier loads when no family is touched and no
    model required (the product test jobs when every engine is staged):
    PR_CHAT's picks, the smallest model of a chat family PR_CHAT does not
    list, and every suite's fixed pr list (SUITE_MODELS)."""
    pr_chat = PR_CHAT if pr_chat is None else pr_chat
    suite_models = SUITE_MODELS if suite_models is None else suite_models
    non_chat = NON_CHAT_FAMILIES if non_chat is None else non_chat
    out = {m for m in pr_chat.values() if m}
    unlisted: dict[str, list] = {}
    for model_id, entry in catalog.items():
        family = changes.family_of(entry)
        if family and family not in pr_chat and family not in non_chat:
            unlisted.setdefault(family, []).append((_size(catalog, model_id), model_id))
    out |= {min(models)[1] for models in unlisted.values()}
    for lists in suite_models.values():
        out |= set((lists or {}).get("pr") or [])
    return out & set(catalog)


def _size(catalog: dict, model_id: str) -> float:
    return changes.catalog_size(catalog, model_id)


def unpicked_engine_models(catalog: dict, engines: changes.DevkitEngines, units: list[str],
                           loaded: Optional[set] = None) -> list[str]:
    """When every engine is staged (a shared header, say), the product tests
    get no families (devkit_overlay.select_tests) and load only the pr
    tier's models (pr_tier_models, the default for loaded): none of a family
    PR_CHAT gives None, nor r2t2, which no suite lists. An engine none of
    whose models (engines.json "models", else its families' NPU catalog
    models) is among them, such as minicpm-v-4.7-moe's, would then be staged
    and swapped with no test loading it. The smallest of each such engine's
    models (a draft package counting its base_model's size), so that each
    staged engine is loaded once."""
    loaded = pr_tier_models(catalog) if loaded is None else loaded
    out = []
    for unit in units:
        entry = engines.engines.get(unit) or {}
        own = [m for m in entry.get("models") or [] if m in catalog]
        if not own:
            fams = engines.families(unit)
            own = sorted(m for m, e in catalog.items() if changes.family_of(e) in fams)
        if own and not loaded & set(own):
            # A draft package (base_model) is pulled with its base: count both.
            out.append(min((changes.download_size(catalog, m), m) for m in own)[1])
    return sorted(set(out))


def staged_outputs(plan: Plan, assignment: Optional[dict], catalog: dict,
                   engines: Optional[changes.DevkitEngines] = None) -> Optional[dict]:
    """The staged kernels by output: the output kernel_assignment.json puts
    in a staged slot (changes.slot_outputs: its artifact, or for an
    artifact of several designs "<artifact>/<slot>", the design of the
    slot's name) -> {model id: family} of the NPU catalog models that load
    a staged slot holding it (changes.kernel_loads: a model's own slots of
    its folder, or an alias's, such as a draft package naming its base's
    folder, every slot of the folder; a draft package's speculative slots,
    such as verify.xclbin, its alone, not any other model's its engine runs,
    whatever its family: engines, engines.json, tells the engine). A model
    whose folder got no staged slot of an output loads the shipped one, so
    it is not among them. None when a staged slot's output cannot be told:
    no assignment, or entries of its folder that disagree."""
    paths = sorted({s.repo_path for files in plan.files.values() for s in files
                    if getattr(s, "kind", "") == "kernel"})
    if not paths:
        return {}
    if assignment is None:
        return None
    loads, assigned = changes.kernel_loads(catalog, assignment, engines), changes.slot_outputs(assignment)
    out: dict = {}
    for path in paths:
        if len(assigned.get(path, ())) != 1:
            return None
        out.setdefault(next(iter(assigned[path])), {}).update(loads.get(path, {}))
    return out


def kernel_picks(plan: Plan, catalog: dict, outputs: Optional[dict], served: list[str], families: set,
                 tested: set) -> list[str]:
    """The models the staged kernels run on, notes for them in plan:
    for each output (staged_outputs) no model of tested loads (the models the
    run tests anyway: a family in full, a new model, the product's kernel
    models), the smallest that loads it (changes.pick_kernel_models, by
    download size). With no outputs to tell (None), one model per family of
    served (the models given kernels), bar a family in families: PR_CHAT's
    pick when it is one of them, else the smallest, as npu_test plan.py
    picked before kernels were picked output by output."""
    if outputs is None:
        reached = {m: changes.family_of(catalog[m]) for m in served if m in catalog}
        reached = {m: family for m, family in reached.items() if family not in families}
        picks = changes.one_kernel_model_per_family(reached, {m: _size(catalog, m) for m in reached}, PR_CHAT)
        plan.notes.append("a staged kernel's output cannot be told (kernel_assignment.json gives its slot no one "
                          "artifact): the staged kernels run on one model per family of the models they were staged "
                          f"for, as before: {', '.join(picks) or 'none'}")
        return picks
    picks, covered = changes.pick_kernel_models(outputs, tested, {m: changes.download_size(catalog, m)
                                                                  for m in catalog})
    loaders = {m for models in outputs.values() for m in models}
    lost = sorted(o for o, models in outputs.items() if not models)
    if outputs:
        plan.notes.append(f"staged kernels: {len(outputs)} build output(s) loaded by {len(loaders)} catalog "
                          "model(s), each run on the smallest that loads it unless a model the run tests anyway "
                          "does: " + ("; ".join(f"{m} for {', '.join(o)}" for m, o in sorted(picks.items()))
                                      or "no pick")
                          + (f"; {len(covered)} on models the run tests anyway "
                             f"({', '.join(sorted(set(covered.values())))})" if covered else ""))
    if lost:
        plan.notes.append(f"no NPU catalog model loads these staged outputs from a staged slot: {', '.join(lost)}")
    return sorted(picks)


def models_line_items(plan: Plan, catalog: dict, assignment: Optional[dict], served: list[str],
                      listed: list[str], panel: str = "", product_suites: str = "",
                      engines: Optional[changes.DevkitEngines] = None) -> list[dict]:
    """With a Test models line (--test-models: the models the product test
    jobs test instead of their selection), as changes.py models_line_report's
    items, what of this job's selection no model of the line covers, and the
    listed models no product test job loads. A listed model loads in a suite
    of its kind (changes.listed_suites) the jobs run: this job's suites when
    something is staged, else the product's (product_suites, changes.py's),
    which changes.py's report goes by when the dev kit does not stage.
    Listed models that load in none are untested items. When something is
    staged:
      - for each staged output (staged_outputs, by engines, engines.json,
        as select reads them), kind staged-kernel, the NPU catalog models a
        runner runs that load it (via) and the smallest of them (cover, by
        download size), the model the usual selection would run it on; when
        an output cannot be told, each family of the models the kernels were
        staged for (served) none of whose models the line names
        (staged-kernel-family), with its smallest of them
      - with a panel (changes.py panel), the panel's and the suites' own
        models of the suites run (changes.suite_items): the dev kit adds
        suites to the product's, and every engine staged runs the panel;
        with every engine staged and no panel, the whole pr tier (changes.py
        gives no panel for a reach not known file by file), its item and
        the suites' own models
      - each model required so that a staged engine loads once
        (plan.unpicked), as its family's engine item."""
    runs = set(changes.split_downloads(catalog, catalog)[0])
    staged = plan.outputs.get("staged") == "true"
    suites = changes.selected_suites(plan.outputs.get("suites", "") if staged else product_suites or "none")
    tested = {m for m in listed if m in catalog and changes.listed_suites(m, catalog[m]) & suites}
    items = [{"kind": "untested", "subject": m, "via": ["kind" if suites else "npu"], "cover": []}
             for m in listed if m in catalog and m not in tested]
    if not staged:
        return items

    def size(model: str) -> tuple:
        return changes.download_size(catalog, model), model

    if panel or plan.every:
        items += changes.suite_items(suites, panel, False, tested, runs)
        if not panel:
            items.append({"kind": "tier", "subject": "pr", "via": [], "cover": []})
    for model in plan.unpicked:
        if model not in tested:
            items.append({"kind": "engine", "subject": changes.family_of(catalog[model]), "via": [],
                          "cover": [model]})
    outputs = staged_outputs(plan, assignment, catalog, engines)
    if outputs is None:
        reached: dict = {}
        for model in served:
            if model in catalog and model in runs:
                reached.setdefault(changes.family_of(catalog[model]), []).append(model)
        for family, models in sorted(reached.items()):
            if family and not tested & set(models):
                items.append({"kind": "staged-kernel-family", "subject": family, "via": [],
                              "cover": [min(models, key=size)]})
        return items
    for output, loaders in sorted(outputs.items()):
        models = sorted((m for m in loaders if m in runs), key=size)
        if models and not tested & set(models):
            items.append({"kind": "staged-kernel", "subject": output, "via": models, "cover": models[:1]})
    return items


def select(plan: Plan, catalog: dict, engines: changes.DevkitEngines, families: set, every: bool,
           units: list[str], kernel_models: list[str], args, assignment: Optional[dict] = None) -> None:
    """plan.outputs, the selection of the product test jobs (see the
    docstring). kernel_models: the catalog models given staged kernels
    (plan_kernels); assignment: kernel_assignment.json's models, which tell
    the staged kernels' outputs (staged_outputs)."""
    test_families = set(families) if every else families | {f for u in units for f in engines.families(u)}
    new_models = csv(args.new_models)
    if args.require_all:
        new_models = list(dict.fromkeys(new_models + sorted(catalog)))
    # The families of the staged engines a pull request touches (none when
    # every engine is staged: the pr tier's one model per family), as
    # select_tests names them.
    touched = set() if every else set(families)
    fams = set(csv(args.product_families))
    product_kernels = csv(args.product_kernel_models)
    full_refresh = args.require_all or args.full_refresh
    if full_refresh:
        # The dev-kit full refresh: every touched family in full, every
        # catalog model required, the staged kernels' among them.
        fams |= touched
        one_model, kernels, picks = set(), [], kernel_models
    else:
        # As changes.py splits a pull request's: a staged engine's families
        # get one model each (one_model_families), but a draft family of two
        # kinds of drafter, which runs in full, as does one whose models load
        # a staged kernel; each staged kernel output runs on the smallest
        # model that loads it, unless a model the run tests anyway does
        # (kernel_models: npu_test plan.py requires each as it is), so they
        # are not required here.
        outputs = staged_outputs(plan, assignment, catalog, engines)
        reached = (set(kernel_models) & set(catalog) if outputs is None
                   else {m for models in outputs.values() for m in models})
        drafts = (touched | {changes.family_of(catalog[m]) for m in reached}) & changes.TWO_DRAFTER_FAMILIES
        fams |= drafts
        test_families |= drafts
        one_model = (set(csv(args.one_model_families)) | touched) - fams
        tested = {m for m, e in catalog.items() if changes.family_of(e) in fams} | set(new_models) | set(
            product_kernels)
        picks = kernel_picks(plan, catalog, outputs, kernel_models, fams, tested)
        kernels = sorted(set(picks) | set(product_kernels))
    sel, notes = devkit_overlay.select_tests(catalog, families, every, picks, new_models, test_families)
    plan.notes += notes
    # The new models, then the staged kernels' picks (every catalog model on
    # the full refresh).
    required = csv(sel["required"])
    unpicked = [m for m in unpicked_engine_models(catalog, engines, units) if m not in required] if every else []
    runtimes = set(csv(args.runtimes))
    # Test jobs that run a panel on this pull request (--panel, changes.py
    # panel) load the panel's models, not the pr tier's (with the stand-in
    # panel, model, its one model beside the touched families and the new
    # models), and get none of these either: the merge queue, which after the
    # swap selects as the pull request does (one model of each swapped
    # engine's families and the swapped kernels' picks: changes.py
    # one_model_families, kernel_models), loads the staged engines before
    # main has them.
    panel = getattr(args, "panel", "")
    if unpicked and panel:
        plan.notes.append(f"every engine is staged; the test jobs run the {panel} panel and load its models "
                          "only: the merge queue loads the other staged engines")
        unpicked = []
    if unpicked:
        plan.notes.append("every engine is staged; the pr tier loads no model of these engines, so each is "
                          f"required once ({', '.join(sorted(runtimes))} jobs): {', '.join(unpicked)}")
    plan.every, plan.unpicked = every, list(unpicked)
    if not full_refresh:
        required = list(dict.fromkeys(new_models))
    # The XRT jobs (required) and the HRX jobs (hrx-required): an engine
    # staged for one runtime only (devkit_runtimes) is tested there only.
    by_runtime = {rt: required + (unpicked if rt in runtimes else []) for rt in ("xrt", "hrx")}
    staged = any(plan.files.values())
    suites = union_suites(args.suites, sel["suites"], staged)
    hrx = hrx_suites(suites) or ("chat" if staged else "")
    plan.outputs = {
        "staged": str(staged).lower(),
        "suites": suites,
        "hrx-suites": hrx,
        "families": ",".join(sorted(fams)),
        "one-model-families": ",".join(sorted(one_model)),
        "required": ",".join(by_runtime["xrt"]),
        "hrx-required": ",".join(by_runtime["hrx"]),
        "kernel-models": ",".join(kernels),
        "count": str(sum(len(v) for v in plan.files.values())),
    }


def load(repo: Path, rel: str, plan: Plan) -> dict:
    try:
        data = json.loads((repo / rel).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        plan.errors.append(f"{rel}: cannot read: {exc}")
        return {}
    return data if isinstance(data, dict) else {}


def make_plan(args) -> Plan:
    plan = Plan()
    repo: Path = args.repo
    engines = changes.load_devkit_engines((repo / changes.DEVKIT_ENGINES).read_text(encoding="utf-8")
                                          if (repo / changes.DEVKIT_ENGINES).is_file() else "")
    if engines is None:
        plan.errors.append(f"{changes.DEVKIT_ENGINES} is missing or unreadable")
        return plan
    assignment = load(repo, devkit_check.ASSIGNMENT, plan).get("models") or {}
    catalog = devkit_overlay.npu_catalog(repo / "src")
    families = set(csv(args.families))
    unknown = families - engines.all_families()
    if unknown:
        plan.notes.append(f"families no dev-kit engine serves: {', '.join(sorted(unknown))}")
    units, every = devkit_overlay.units_to_overlay(engines, families)
    kernels, served = plan_kernels(repo, plan, args.xclbins, json.loads(args.kernel_models or "[]"),
                                   assignment if isinstance(assignment, dict) else {}, catalog)
    runtimes = set(csv(args.runtimes))
    if runtimes != {"xrt", "hrx"}:
        plan.notes.append(f"engines of the {', '.join(sorted(runtimes))} runtime(s) only (changes.py "
                          "devkit_runtimes): the other runtime's libraries are neither built nor staged")
    for os_name, runtime in TARGETS:
        libs = args.libs.get(f"{short(os_name)}-{runtime}")
        plan.files[(os_name, runtime)] = (plan_engines(repo, plan, os_name, runtime,
                                                       units if runtime in runtimes else [], libs) + kernels)
    # The pending binaries (devkit_check.py --pending-ok): what src/ lacks
    # must come from here.
    staged = {s.repo_path for files in plan.files.values() for s in files}
    pending = sorted(p for p in devkit_check.required_binaries(repo) if not (repo / p).is_file())
    for path in pending:
        if path not in staged:
            plan.errors.append(f"{path} is required (an assigned slot or an engine library) and not in "
                               "src/, and this run does not stage it: add the dev-kit source that builds "
                               "it, or drop the entry")
    if pending:
        plan.notes.append(f"{len(pending)} file(s) new to src/ (pending their swap), e.g. `{pending[0]}`")
    select(plan, catalog, engines, families, every, units, served, args,
           assignment if isinstance(assignment, dict) else None)
    if getattr(args, "test_models", None) is not None:
        plan.test_items = models_line_items(plan, catalog, assignment if isinstance(assignment, dict) else None,
                                            served, csv(args.test_models), getattr(args, "panel", ""),
                                            args.suites, engines)
    return plan


def digests(path: Path) -> dict:
    data = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "git_sha1": blob}


def write(args, plan: Plan) -> None:
    out: Path = args.out
    for (os_name, runtime), files in plan.files.items():
        tree = out / f"stage-{short(os_name)}-{runtime}"
        tree.mkdir(parents=True, exist_ok=True)
        sums, entries = [], []
        for s in sorted(files, key=lambda f: f.repo_path):
            d = digests(s.source)
            dest = tree.joinpath(*s.repo_path.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s.source, dest)
            sums.append(f"{d['sha256']}  {s.repo_path}\n")
            entries.append({"kind": s.kind, "repo_path": s.repo_path, "artifact": s.artifact,
                            "artifact_path": s.artifact_path, **d,
                            "new": not (args.repo / s.repo_path).is_file()})
        # Bytes, so the files are the same on every runner (no CRLF).
        (tree / SUMS_FILE).write_bytes("".join(sums).encode("utf-8"))
        manifest = {
            "schema": MANIFEST_SCHEMA, "os": os_name, "runtime": runtime,
            "run_id": os.environ.get("GITHUB_RUN_ID", ""),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
            "head_sha": args.head_sha, "base_sha": args.base_sha,
            "full_refresh": bool(args.full_refresh), "files": entries,
            "selection": {k: str(plan.outputs.get(k, "")) for k in SELECTION_OUTPUTS},
        }
        mdir = out / f"manifest-{os_name}-{runtime}"
        mdir.mkdir(parents=True, exist_ok=True)
        (mdir / devkit_swap.MANIFEST_FILE).write_bytes((json.dumps(manifest, indent=1) + "\n").encode("utf-8"))


def summary(plan: Plan) -> str:
    lines = ["### Dev-kit files staged into the product builds", ""]
    lines += [f"- ❌ {e}" for e in plan.errors]
    for (os_name, runtime), files in plan.files.items():
        engines = [s.repo_path.rsplit("/", 1)[1] for s in files if s.kind == "engine"]
        kernels = sorted({s.repo_path.split("/")[2] for s in files if s.kind == "kernel"})
        lines.append(f"- {os_name} {runtime}: {len(engines)} engine file(s)"
                     + (f" ({', '.join(f'`{e}`' for e in engines[:12])}{', ...' if len(engines) > 12 else ''})"
                        if engines else "")
                     + f"; kernels in {len(kernels)} folder(s)"
                     + (f" ({', '.join(f'`{k}`' for k in kernels)})" if kernels else ""))
    lines += [f"- {n}" for n in plan.notes]
    if plan.outputs:
        o = plan.outputs
        lines.append(f"- Product tests: suites `{o['suites']}` (HRX `{o['hrx-suites'] or 'none'}`); families in full "
                     f"`{o['families'] or 'none'}`; one model each of `{o['one-model-families'] or 'none'}`; "
                     f"changed kernels on `{o['kernel-models'] or 'none'}` (kernel models); required "
                     f"`{o['required'] or 'none'}` (HRX `{o['hrx-required'] or 'none'}`)")
    if plan.test_items is not None:
        lines += ["", "#### Test models", "",
                  "The description's **Test models** line picks the models the product test jobs test, in the "
                  "suites above, instead of the families and models above.", "",
                  changes.render_models_report(None, {"items": plan.test_items}).rstrip("\n")]
    return "\n".join(lines) + "\n"


def parse_libs(values: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    out = {}
    for v in values:
        key, sep, path = v.partition("=")
        if not sep or key not in {f"{short(o)}-{r}" for o, r in TARGETS}:
            parser.error(f"--libs {v!r}: expected <lin|win>-<xrt|hrx>=<dir>")
        out[key] = Path(path)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--base-sha", default="")
    parser.add_argument("--families", default="")
    parser.add_argument("--libs", action="append", default=[])
    parser.add_argument("--xclbins", type=Path, default=None)
    parser.add_argument("--kernel-models", default=os.environ.get("DEVKIT_KERNEL_MODELS", "[]"),
                        help="JSON list; default $DEVKIT_KERNEL_MODELS")
    parser.add_argument("--suites", default="none", help="changes' suites for the product")
    parser.add_argument("--product-families", default="")
    parser.add_argument("--one-model-families", default="",
                        help="changes' one_model_families: tested through one model each, as the staged "
                             "engines' families are")
    parser.add_argument("--product-kernel-models", default="",
                        help="changes' kernel_models: given with the staged kernels' models as kernel-models")
    parser.add_argument("--new-models", default="")
    parser.add_argument("--require-all", action="store_true",
                        help="every NPU catalog model is required (the dev-kit full refresh)")
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--runtimes", default="xrt,hrx",
                        help="runtimes whose engines devkit-engines built (changes.py devkit_runtimes); "
                             "the others' engines are not staged (kernels still are)")
    parser.add_argument("--panel", default="",
                        help="the panel the product test jobs run on this pull request (changes.py panel); "
                             "with one, no unpicked engine models are required")
    parser.add_argument("--test-models", default=None,
                        help="with the pull request's Test models line (changes' test_models, maybe empty): the "
                             "NPU models the product test jobs test instead of the selection this gives them; "
                             "the summary and --test-models-report then name the staged kernels none of them "
                             "loads (models_line_items)")
    parser.add_argument("--test-models-report", type=Path, default=None,
                        help="with --test-models: write those as a report (changes.py check_models_report's "
                             "devkit-stage report) to this file, for the pull request's Test models comment")
    parser.add_argument("--github-output", action="store_true")
    args = parser.parse_args(argv)
    args.libs = parse_libs(args.libs, parser)
    if not csv(args.runtimes) or set(csv(args.runtimes)) - {"xrt", "hrx"}:
        parser.error(f"--runtimes {args.runtimes!r}: expected a comma-separated subset of xrt, hrx")
    if args.panel and args.panel not in PANELS:
        parser.error(f"--panel {args.panel!r}: expected {', '.join(PANELS)} or nothing (changes.py panel)")
    if args.full_refresh and set(csv(args.runtimes)) != {"xrt", "hrx"}:
        parser.error("--full-refresh stages every runtime's engines: --runtimes must be xrt,hrx")
    try:
        if not isinstance(json.loads(args.kernel_models or "[]"), list):
            raise ValueError
    except ValueError:
        parser.error("--kernel-models must be a JSON list")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"--out {args.out} is not empty")

    plan = make_plan(args)
    if not plan.errors:
        write(args, plan)
    if plan.test_items is not None and args.test_models_report is not None:
        changes.write_models_report(args.test_models_report,
                                    {"version": 1, "source": "devkit-stage", "items": plan.test_items})
    text = summary(plan)
    print(text, end="")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(text)
    for e in plan.errors:
        print(f"::error::devkit stage: {e}")
    if plan.errors:
        return 1
    for key, value in plan.outputs.items():
        print(f"{key}={value}")
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in plan.outputs.items())
    return 0


if __name__ == "__main__":
    sys.exit(main())
