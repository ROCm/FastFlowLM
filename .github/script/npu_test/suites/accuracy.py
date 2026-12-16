"""accuracy: GSM8K of every chat model the plan tests, for the scores.

Opt-in (--suites accuracy), never part of "all", and run after every other
suite, so no other flm serve holds the device. The models are Plan.chat(),
the same ones the bench suite times.

The GSM8K code is the Dev-kit Bench's, not copied here: each model is one
run of devkit-bench/run_acc.py (it starts `flm serve`, asks the first
--accuracy-n questions of its vendored data set, scores them). This suite
only picks the models, passes the options, and reads the summary.json that
run_acc.py writes. One case per model:
    PASS  the run is usable (run_acc.py's gate: answers were recorded, and
          no more than 5 went unanswered)
    WARN  it was not, it did not end in time, or a run before it hung
A model's accuracy never fails the run. A run that does not end is killed
with its flm, and stops the rest. --bench-ctx-caps caps the context
`flm serve` gets, as it caps the bench's.

Written to the output directory: accuracy/<model>/ (run_acc.py's
summary.json, report.md, predictions and server log) and
accuracy/<model>.log (its output). The score table goes below summary.md.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .. import bench as flm_bench
from ..harness import PASS, SKIP, WARN, Result
from .bench import flm_path

NAME = "accuracy"
DESCRIPTION = "GSM8K of every chat model with devkit-bench's run_acc.py, for the scores (never fails)"
CASE = "gsm8k"

# The Dev-kit Bench's accuracy runner, beside npu_test in .github/script.
RUN_ACC = Path(__file__).resolve().parents[2] / "devkit-bench" / "run_acc.py"
# The same settings as the Dev-kit Bench's GSM8K step (devkit-bench-acc).
N = 50
MAX_UNANSWERED = 5
# Its pull request budget (3000 s): no new question after this.
BUDGET_MIN = 50.0
# On top of the budget: run_acc.py waits up to 15 min for flm serve to load,
# and the question in flight when the budget runs out still finishes.
SLACK_MIN = 30.0
# A killed run whose processes are still there after this is stuck.
KILL_WAIT = 30

OK, FAILED, TIMEOUT, SKIPPED = flm_bench.OK, flm_bench.FAILED, flm_bench.TIMEOUT, flm_bench.SKIPPED


def command(model_id: str, flm_bin: str, out: Path, questions: int, budget_minutes: float,
            ctx_len: int) -> list[str]:
    """run_acc.py for one model. ctx_len 0 leaves flm serve's own."""
    cmd = [sys.executable, str(RUN_ACC), "--bench", "gsm8k", "--flm-bin", flm_bin,
           "--model", model_id, "--out-dir", str(out), "--n", str(questions),
           "--max-unanswered", str(MAX_UNANSWERED),
           "--time-budget-s", str(int(budget_minutes * 60))]
    if ctx_len > 0:
        cmd += ["--ctx-len", str(ctx_len)]
    return cmd


def read_summary(out: Path) -> dict:
    """run_acc.py's summary.json, or {} when it wrote none."""
    try:
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return summary if isinstance(summary, dict) else {}


def kill_tree(proc: subprocess.Popen) -> bool:
    """Kills run_acc.py and the flm serve it started. False if they are
    still there after KILL_WAIT (stuck in the NPU driver)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=KILL_WAIT)
    except subprocess.TimeoutExpired:
        return False
    return True


def outcome(code: int | None, summary: dict) -> tuple[str, str]:
    """The status and detail of a run that ended (code is its exit code)."""
    if not summary:
        return FAILED, f"run_acc.py exited with {code} and wrote no summary.json"
    if code != 0 or not summary.get("usable", False):
        problems = "; ".join(summary.get("problems") or []) or f"run_acc.py exited with {code}"
        return FAILED, problems
    config = summary.get("config") or {}
    asked, wanted = config.get("asked"), config.get("n")
    if isinstance(asked, int) and isinstance(wanted, int) and asked < wanted:
        return OK, f"partial: the time budget ran out after {asked} of {wanted} questions"
    return OK, ""


def run_one(flm_bin: str, model, out_dir: Path, questions: int, budget_minutes: float,
            ctx_len: int) -> dict:
    """One model's GSM8K run: its entry for results.json. entry["stuck"] is
    set when the run outlived its kill, so the device may still be busy."""
    name = flm_bench.safe_name(model.id)
    out = out_dir / "accuracy" / name
    if out.exists():
        shutil.rmtree(out, ignore_errors=True)  # run_acc.py resumes; start fresh
    out.mkdir(parents=True, exist_ok=True)
    log = out_dir / "accuracy" / f"{name}.log"
    cmd = command(model.id, flm_bin, out, questions, budget_minutes, ctx_len)
    entry = {"model": model.id, "family": model.family, "size_gb": round(model.size / 1e9, 1),
             "status": FAILED, "detail": "", "seconds": 0.0, "ctx_len": ctx_len,
             "dir": f"accuracy/{name}", "log": f"accuracy/{log.name}"}
    print(f"\n== GSM8K {model.id} ({entry['size_gb']:g} GB): {' '.join(cmd)}", flush=True)

    timeout = (budget_minutes + SLACK_MIN) * 60
    started = time.monotonic()
    code = None
    with open(log, "wb") as stream:
        # A session of its own, so a kill reaches flm serve too (POSIX).
        kwargs = {} if os.name == "nt" else {"start_new_session": True}
        # UTF-8 output, whatever the Windows code page: the log is a file.
        env = dict(os.environ, PYTHONUTF8="1")
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, env=env, **kwargs)
        except OSError as exc:
            entry["detail"] = f"could not start run_acc.py: {exc}"
            return entry
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            entry["stuck"] = not kill_tree(proc)
    entry["seconds"] = round(time.monotonic() - started, 1)
    entry["exit_code"] = code  # None: killed

    summary = read_summary(out)
    config = summary.get("config") or {}
    entry.update({"accuracy": summary.get("accuracy"), "correct": summary.get("correct"),
                  "total": summary.get("total"), "unanswered": summary.get("unanswered"),
                  "n": config.get("n", questions), "asked": config.get("asked")})
    if code is None:
        entry["status"] = TIMEOUT
        entry["detail"] = f"did not end after {timeout / 60:.0f} min, and was killed"
        if entry.get("stuck"):
            entry["detail"] += "; its processes are still there, so nothing else was run"
        return entry
    entry["status"], entry["detail"] = outcome(code, summary)
    return entry


def stopped_entry(model, why: str) -> dict:
    """The entry for a model not run because an earlier run hung."""
    return {"model": model.id, "family": model.family, "size_gb": round(model.size / 1e9, 1),
            "status": SKIPPED, "detail": why, "seconds": 0.0}


def score_cell(entry: dict) -> str:
    accuracy = entry.get("accuracy")
    return f"{accuracy:.1f}%" if isinstance(accuracy, (int, float)) else ""


def correct_cell(entry: dict) -> str:
    if entry.get("total") is None or entry.get("correct") is None:
        return ""
    return f"{entry['correct']}/{entry['total']}"


def summary(report: dict) -> str:
    """The markdown below summary.md: one row per model."""
    entries = report["models"]
    scored = sum(1 for entry in entries if entry["status"] == OK)
    lines = [f"### GSM8K accuracy: {report['label']}", "",
             f"The first {report['n']} GSM8K test questions per chat model, greedy, scored as "
             f"the Dev-kit Bench scores them (devkit-bench/run_acc.py): {scored} of "
             f"{len(entries)} scored in {report['seconds'] / 60:.0f} min. flm "
             f"{report['flm_version']}. Per model, the replies and server log are in the "
             f"artifact's `accuracy/`.", "",
             "| Model | Accuracy | Correct | Unanswered | Time | Status | Detail |",
             "|---|---:|---:|---:|---:|---|---|"]
    for entry in entries:
        unanswered = "" if entry.get("unanswered") is None else str(entry["unanswered"])
        detail = entry["detail"].replace("|", "/").replace("\n", " ")[:200]
        lines.append(f"| `{entry['model']}` | {score_cell(entry)} | {correct_cell(entry)} "
                     f"| {unanswered} | {entry['seconds'] / 60:.1f} min | {entry['status']} "
                     f"| {detail} |")
    lines.append("")
    caps = report["ctx_caps"]
    if caps:
        listed = ", ".join(f"`{model_id}` -c {tokens}" for model_id, tokens in caps.items())
        lines.append(f"Capped context on this machine: {listed}.\n")
    return "\n".join(lines)


def result_detail(entry: dict) -> str:
    """The case's detail: the score, then why it is not a pass."""
    parts = []
    if score_cell(entry):
        parts.append(f"{score_cell(entry)} ({correct_cell(entry)} correct)")
    if entry["detail"]:
        parts.append(entry["detail"])
    text = "; ".join(parts)
    if entry["status"] == OK:
        return text
    return f"{entry['status']}: {text}"


def run(ctx) -> None:
    plan = ctx.plan
    model_ids = sorted(plan.chat(), key=lambda m: (plan.model(m).size, m))
    if not model_ids:
        ctx.record(Result(NAME, CASE, SKIP, detail="no chat model to score on this machine"))
        return

    flm_bin = flm_path(ctx.flm_bin)
    questions = getattr(ctx, "accuracy_n", N)
    budget_minutes = getattr(ctx, "accuracy_budget_minutes", BUDGET_MIN)
    caps = getattr(ctx, "bench_ctx_caps", {})
    started = time.monotonic()
    report = {"label": ctx.label, "flm_version": ctx.version, "n": questions, "seconds": 0.0,
              "ctx_caps": caps, "models": []}
    stopped = ""
    for model_id in model_ids:
        model = plan.model(model_id)
        if stopped:
            report["models"].append(stopped_entry(model, stopped))
            ctx.record(Result(NAME, CASE, WARN, model_id, f"not run: {stopped}"))
            continue

        ctx_len = flm_bench.capped_ctx_len(model_id, 0, caps)
        entry = run_one(flm_bin, model, ctx.out_dir, questions, budget_minutes, ctx_len)
        if entry.pop("stuck", False) or entry["status"] == TIMEOUT:
            stopped = f"{model_id}'s GSM8K run did not end, and may still hold the device"
        report["models"].append(entry)
        status = PASS if entry["status"] == OK else WARN
        ctx.record(Result(NAME, CASE, status, model_id, result_detail(entry), entry["seconds"],
                          data=entry))

    report["seconds"] = round(time.monotonic() - started, 1)
    ctx.notes.append(summary(report))
