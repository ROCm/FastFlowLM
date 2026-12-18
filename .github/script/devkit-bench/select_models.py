#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Which models the dev-kit benches run.

The inputs are the bench plan (resolve.py: what Build and Test passed to
devkit-bench.yml, or a dispatched run's artifacts) and this checkout:

  pull request  the models changes.py picked (devkit_bench_models, from
                .github/script/ci/devkit_bench_select.py: the models whose
                own code the change touched, and the tags it names; nothing
                for shared code alone), in that order, capped at PR_CAP; the
                rest is reported as over the cap. Without that list (only
                a pull request whose build-and-test.yml predates it: when
                changes.py cannot pick, it benches nothing) as before, kept
                unchanged until those are rebased, then to be removed: the
                models of the dev-kit engines serving
                the touched families (engines.json "models"; only those
                whose catalog family was touched), plus the models whose
                kernels Build and Test rebuilt (devkit-xclbins.yml
                touched-models) that are worth benching (its bench-models).
                When every family is touched, the smallest model of each
                engine instead. Capped at PR_CAP, smallest first.
  nightly       the assigned set (every kernel_assignment.json model), in
                turns: NIGHTLY_CAP models a night, the window moving by
                NIGHTLY_CAP each day (rotation, the day number), so the
                whole set is benched every few nights; the baseline keeps
                each model's latest numbers. After a change to shared
                dev-kit code or kernels, the nights first bench the
                smallest benchable model of each engine still owed one
                (priority, resolve.py owed_engine_firsts), the engines
                taken in turns too, then the rotation fills the rest.
  refresh       the dev-kit full refresh: the whole assigned set,
                uncapped, smallest first.
  dispatch      the models named, uncapped.

Only models the NPU catalog (src/model_list.json, aie2p, not oga-hipep)
lists are benched, and not the families flm bench and the chat benches
cannot measure (NOT_BENCHED: embedding, ASR, the d3 and d1 decision models);
SmolVLA is no catalog model. A model is "vlm" (DocVQA too) when
kernel_assignment.json says so. Models over a cap are reported, not benched.

Standard library only.
"""
from __future__ import annotations

import sys
from itertools import zip_longest
from pathlib import Path
from typing import Iterable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci"))
import changes  # noqa: E402
# What can be benched and in which order: shared with changes.py's selection.
from devkit_bench_select import MODEL_ID, NOT_BENCHED, benchable, npu_catalog, ordered, size_of  # noqa: E402,F401

# Per runtime. A pull request benches each model on Linux XRT and HRX, a
# per-model job each, all at once (devkit-bench.yml sets no max-parallel): 4
# models keep a PR's benches to eight NPU runners at most.
PR_CAP = 4
# The assigned set is about 50 models, 40-odd of them benchable; GSM8K alone
# took ~1050 runner-minutes over 49 models per runtime. 16 a night, on
# two runtimes four at a time, is about four hours.
NIGHTLY_CAP = 16


def engine_models(engines: changes.DevkitEngines, families: set, catalog: dict[str, dict]) -> list[str]:
    """The benchable models of the engines serving the touched families."""
    every = bool(families) and families >= engines.all_families()
    out = []
    for name in sorted(engines.engines):
        if not engines.families(name) & families:
            continue
        models = [m for m in engines.engines[name]["models"] if benchable(m, catalog)]
        if every:
            # Shared code: one model per engine, the smallest.
            out += ordered(models, catalog)[:1]
        else:
            out += [m for m in models if changes.family_of(catalog[m]) in families]
    return out


def engine_firsts(engines: Optional[changes.DevkitEngines], catalog: dict[str, dict],
                  assigned: Iterable[str]) -> list[str]:
    """The smallest benchable assigned model of each engine, smallest first:
    what a night after a shared-code change benches first."""
    catalog = npu_catalog(catalog)
    assigned = set(assigned)
    out = []
    for name in sorted(engines.engines if engines else {}):
        models = [m for m in engines.engines[name]["models"] if m in assigned and benchable(m, catalog)]
        if models:
            out.append(ordered(models, catalog)[0])
    return ordered(out, catalog)


def select(*, mode: str, catalog: dict[str, dict], engines: Optional[changes.DevkitEngines],
           assignment: dict, families: Iterable[str] = (), xclbin_models: Iterable[str] = (),
           xclbin_bench_models: Optional[Iterable[str]] = None, requested: Iterable[str] = (),
           cap: Optional[int] = None, rotation: int = 0, pr_models: Optional[Iterable[str]] = None,
           priority: Iterable[str] = ()) -> dict:
    """{"models": [{"model", "vlm"}], "dropped": [...], "skipped": [...]}.
    mode: pr, nightly, refresh or dispatch. pr_models: changes.py's
    selection (pr; None: the families and kernels instead). priority
    (nightly): models benched first, in turns when more than the cap."""
    catalog = npu_catalog(catalog)
    assigned = assignment.get("models", {}) if isinstance(assignment, dict) else {}
    families = set(families)
    if mode == "pr" and pr_models is not None:
        wanted = list(dict.fromkeys(pr_models))
        cap = PR_CAP if cap is None else cap
        chosen = [m for m in wanted if benchable(m, catalog)]
        return {"models": [{"model": m, "vlm": bool(assigned.get(m, {}).get("vlm"))} for m in chosen[:cap]],
                "dropped": chosen[cap:], "skipped": sorted({m for m in wanted if not benchable(m, catalog)})}
    if mode == "dispatch":
        wanted = list(dict.fromkeys(requested))
    elif mode == "nightly":
        wanted = list(assigned)
        cap = NIGHTLY_CAP if cap is None else cap
    elif mode == "refresh":
        wanted = list(assigned)
    elif mode == "pr":
        kernels = list(xclbin_models)
        if xclbin_bench_models is not None:
            worth = set(xclbin_bench_models)
            kernels = [m for m in kernels if m in worth]
        wanted = kernels + (engine_models(engines, families, catalog) if engines else [])
        cap = PR_CAP if cap is None else cap
        lists = [ordered([m for m in kernels if benchable(m, catalog)], catalog),
                 ordered([m for m in wanted[len(kernels):] if benchable(m, catalog)], catalog)]
        turns = [m for pair in zip_longest(*lists) for m in pair if m is not None]
        chosen = list(dict.fromkeys(turns))
        skipped = sorted({m for m in wanted if not benchable(m, catalog)})
        return {"models": [{"model": m, "vlm": bool(assigned.get(m, {}).get("vlm"))} for m in chosen[:cap]],
                "dropped": chosen[cap:], "skipped": skipped}
    else:
        raise ValueError(f"unknown mode {mode!r}")
    skipped = sorted({m for m in wanted if not benchable(m, catalog)})
    chosen = [m for m in wanted if benchable(m, catalog)]
    chosen = list(dict.fromkeys(chosen)) if mode == "dispatch" else ordered(chosen, catalog)
    if mode == "nightly" and cap and len(chosen) > cap:
        first = [m for m in dict.fromkeys(priority) if m in chosen]
        if len(first) > cap:
            start = (rotation * cap) % len(first)
            first = first[start:] + first[:start]
        first = first[:cap]
        rest = [m for m in chosen if m not in first]
        start = (rotation * cap) % len(rest) if rest else 0
        chosen = first + rest[start:] + rest[:start]
    dropped = chosen[cap:] if cap is not None else []
    chosen = chosen[:cap] if cap is not None else chosen
    return {"models": [{"model": m, "vlm": bool(assigned.get(m, {}).get("vlm"))} for m in chosen],
            "dropped": dropped, "skipped": skipped}
