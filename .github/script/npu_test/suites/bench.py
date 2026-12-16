"""bench: `flm bench` of every chat model the plan tests, for the numbers.

Opt-in (--suites bench), never part of "all", and run after every other
suite, so no flm serve holds the device. The models are Plan.chat(): on the
full tier every chat model this machine's flm lists. The pull before the
suites fetched them (Plan.planned). Each model runs npu_test.bench's
bench_one, one case per model:
    PASS  flm wrote its CSV; the rows are in the case's data
    WARN  it failed or timed out, or a bench before it hung
A bench never fails the run. A timeout, or an flm that outlives its kill,
stops the rest: the device may still be busy. --bench-ctx-len caps every
model's context; --bench-ctx-caps caps one model's, for a machine whose
memory holds it only at short contexts.

Written to the output directory, beside the report: bench.csv (every
model's rows), csv/ (flm's own files) and logs/ (each run's output). The
tables of averages go below the run's summary.md (Context.notes).
"""

from __future__ import annotations

import os
import shutil
import time

from .. import bench as flm_bench
from ..harness import PASS, SKIP, WARN, Result

NAME = "bench"
DESCRIPTION = "flm bench of every chat model, for the numbers (never fails)"
CASE = "flm-bench"


def flm_path(flm_bin: str) -> str:
    """Absolute: each bench runs in a directory of its own."""
    return os.path.abspath(shutil.which(flm_bin) or flm_bin)


def stopped_entry(model, why: str) -> dict:
    """The entry for a model not benched because an earlier one hung."""
    return {"model": model.id, "family": model.family, "size_gb": round(model.size / 1e9, 1),
            "status": flm_bench.SKIPPED, "detail": why, "seconds": 0.0, "rows": []}


def run(ctx) -> None:
    plan = ctx.plan
    model_ids = sorted(plan.chat(), key=lambda m: (plan.model(m).size, m))
    if not model_ids:
        ctx.record(Result(NAME, CASE, SKIP, detail="no chat model to bench on this machine"))
        return

    flm_bin = flm_path(ctx.flm_bin)
    timeout_minutes = getattr(ctx, "bench_timeout_minutes", flm_bench.TIMEOUT_MIN)
    ctx_len = getattr(ctx, "bench_ctx_len", 0)
    caps = getattr(ctx, "bench_ctx_caps", {})
    started = time.monotonic()
    report = {
        "label": ctx.label,
        "backend": plan.backend,
        "flm_version": ctx.version,
        "seconds": 0.0,
        "machine": flm_bench.machine(),
        "parameters": {"ctx_len": ctx_len, "iterations": 0, "ctx_caps": caps},
        "models": [],
    }
    raw: dict[str, list[dict[str, str]]] = {}
    header: list[str] = []
    stopped = ""
    for model_id in model_ids:
        model = plan.model(model_id)
        if stopped:
            report["models"].append(stopped_entry(model, stopped))
            ctx.record(Result(NAME, CASE, WARN, model_id, f"not benched: {stopped}"))
            continue

        model_ctx_len = flm_bench.capped_ctx_len(model_id, ctx_len, caps)
        entry, rows, columns = flm_bench.bench_one(flm_bin, model, ctx.out_dir, model_ctx_len, 0,
                                                   timeout_minutes * 60)
        stuck = entry.pop("stuck", False)
        if stuck or entry["status"] == flm_bench.TIMEOUT:
            stopped = f"{model_id}'s bench did not end, and may still hold the device"
        report["models"].append(entry)
        if rows:
            raw[model_id] = rows
            header = header or columns
        # Again after every model, so a run cut short keeps what it measured.
        flm_bench.write_csv(raw, header, ctx.out_dir)

        status = PASS if entry["status"] == flm_bench.OK else WARN
        detail = entry["detail"] if status == PASS else f"{entry['status']}: {entry['detail']}"
        ctx.record(Result(NAME, CASE, status, model_id, detail, entry["seconds"], data=entry))

    report["seconds"] = round(time.monotonic() - started, 1)
    note = flm_bench.summary(report)
    if caps:
        listed = ", ".join(f"`{model_id}` -c {tokens}" for model_id, tokens in caps.items())
        note += f"\nCapped context on this machine: {listed}.\n"
    ctx.notes.append(note)
