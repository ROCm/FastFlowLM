#!/usr/bin/env python3
"""Merges the npu_test reports of one Build and Test run into one summary.

    merge_reports.py <dir with npu-test-* artifacts> [--output summary.md]

Each package's job already puts its own report on its job page; this puts
them side by side on the run page, so one look shows which packages and
runners failed which suites.

Build and Test's summary job runs it on every run (its Summarize step, before
Verdict): test_merge_reports.py tests it, on reports the npu_test harness
writes, so a change to it alone runs no NPU test (changes.py).

It also sets each model's pressure suite (npu_test/suites/pressure.py) on
Windows beside Linux, per runtime: a warning (never a failure) when a greedy
answer parts within its first PRESSURE_SAME_START characters, or, on the same
machine kind (the CPU's name), when TTFT, decode or prefill speed differ by
more than PRESSURE_GAP. Greedy answers parting later are listed, not warned
on: the host's numerics differ between the OSes, so a near tie goes one way
on Linux and the other on Windows, every run alike (gemma4-it:e2b parts after
37 to 654 characters; XRT and HRX agree within an OS, on any machine). Test
jobs take any free runner, so a pair on different machine kinds is listed,
not compared.

Once the merge queue is live (CI_MQ_LIVE, or --check-budgets), it also
compares each pr-tier report's suite times with .github/ci/budgets.yml and
warns (a section of the summary and a ::warning annotation) when a suite
uses the budget's warn_at share or more. It never fails the run. The
budgets are what the merge queue's PR shards aim for, so before it today's
whole-suite PR jobs would only trip them on every run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

BUDGETS = Path(__file__).resolve().parents[2] / "ci" / "budgets.yml"
# Windows vs Linux in the pressure suite: "roughly similar" is within 25%.
PRESSURE_GAP = 0.25
# The perf case's readings: key, label, whether higher is better.
PRESSURE_METRICS = (("ttft_s", "TTFT", False), ("decode_tps", "decode", True), ("prefill_tps", "prefill", True))
# Greedy answers that part this early start differently: a template, tokenizer
# or image path apart, not numerics.
PRESSURE_SAME_START = 16


def load_budgets(path: Path) -> dict:
    """budgets.yml: the YAML it uses, no more (the runner's Python has no YAML module).

    Nested "key:" blocks by indentation, "key: value" with a number, null,
    true, false or a plain string; comments from "#". Anything else is an
    error, so the file cannot quietly hold what this does not read.
    """
    root: dict = {}
    stack = [(-1, root)]
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        match = re.fullmatch(r"([A-Za-z0-9_.-]+):(?:\s+(.*))?", line.strip())
        if not match:
            raise ValueError(f"{path.name}:{number}: not a 'key: value' line: {raw!r}")
        while indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        key, value = match.group(1), match.group(2)
        if value is None:
            parent[key] = {}
            stack.append((indent, parent[key]))
        else:
            parent[key] = scalar(value)
    return root


def scalar(text: str):
    if text in ("null", "~"):
        return None
    if text in ("true", "false"):
        return text == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def timed_results(report: dict, suite: str, budget: dict) -> list[dict]:
    """The results a suite's time is the sum of.

    Only the harness's own cases when the report names their tiers: a
    suite may also record what a case's script reported, one result per
    line of its output (the api suite's run_all.py cases, inside the
    openai_api_test case's time), which would count that time twice.
    leave_out names cases (comma-separated) a suite records that its budget
    is not for, such as asr_chat's chat-audio under asr.
    """
    left_out = {c.strip() for c in str(budget.get("leave_out") or "").split(",") if c.strip()}
    results = [r for r in report["results"]
               if r["suite"] == suite and r["case"] not in left_out]
    if any(r.get("tier") for r in results):
        results = [r for r in results if r.get("tier")]
    return results


def budget_rows(reports: list, budgets: dict) -> list[dict]:
    """The pr-tier suites at or over warn_at of their budget, one row per job and suite."""
    warn_at = budgets.get("warn_at", 0.9)
    rows = []
    for report in reports:
        if report.get("tier") != "pr":
            continue
        for suite, budget in (budgets.get("suites") or {}).items():
            results = timed_results(report, suite, budget)
            if not results:
                continue
            seconds = sum(r.get("seconds") or 0.0 for r in results)
            if budget.get("seconds_per_model"):
                models = {r["model"] for r in results if r.get("model")}
                if not models:
                    continue
                measured, limit = seconds / len(models), budget["seconds_per_model"]
                what = f"{measured:.0f} s per model ({len(models)} models)"
            elif budget.get("seconds"):
                measured, limit = seconds, budget["seconds"]
                what = f"{measured:.0f} s"
            else:
                continue
            share = measured / limit
            if share >= warn_at:
                rows.append({"label": report["label"], "suite": suite, "what": what,
                             "limit": limit, "share": share})
    return rows


def budget_section(rows: list[dict], warn_at: float) -> list[str]:
    if not rows:
        return []
    lines = ["### Suite time budgets (pr tier, .github/ci/budgets.yml)", "",
             f"Suites at {warn_at:.0%} of their budget or more. A warning only: no run fails on it.",
             "", "| Package | Suite | Case time | Budget | Used |", "|---|---|---|---|---|"]
    for row in rows:
        mark = "⚠️ over" if row["share"] > 1 else "near"
        lines.append(f"| {row['label']} | {row['suite']} | {row['what']} | {row['limit']:g} s "
                     f"| {row['share']:.0%} {mark} |")
    return lines + [""]


def pressure_readings(reports: list) -> dict:
    """(model, runtime) -> OS -> the label, CPU and reference and perf data
    of the first report with that model's pressure suite on that OS."""
    out: dict = {}
    for report in reports:
        for r in report["results"]:
            data = r.get("data") or {}
            if r["suite"] != "pressure" or r["case"] not in ("reference", "perf") or "os" not in data:
                continue
            seen = out.setdefault((r["model"], data.get("runtime", "")), {}).setdefault(
                data["os"], {"label": report["label"], "cpu": data.get("cpu", "")})
            if seen["label"] == report["label"]:
                seen[r["case"]] = data
    return out


def pressure_rows(reports: list) -> list[dict]:
    """One row per model and runtime that ran on both OSes: what differs,
    and what warns."""
    rows = []
    for (model, runtime), by_os in sorted(pressure_readings(reports).items()):
        lin, win = by_os.get("linux"), by_os.get("windows")
        if not lin or not win:
            continue
        notes, warns = [], []
        ref_l, ref_w = lin.get("reference") or {}, win.get("reference") or {}
        a, b = ref_l.get("answers"), ref_w.get("answers")
        if a and b:
            differ = sorted(k for k in set(a) & set(b) if a[k] != b[k])
            texts_l, texts_w = ref_l.get("texts") or {}, ref_w.get("texts") or {}
            early, late = [], []
            for k in differ:
                x, y = texts_l.get(k), texts_w.get(k)
                if not (isinstance(x, str) and isinstance(y, str)):
                    early.append(k)
                    continue
                at = len(os.path.commonprefix([x, y]))
                (early if at < PRESSURE_SAME_START else late).append(f"{k} at {at} of {max(len(x), len(y))}")
            if early:
                warns.append("greedy answers start apart: " + ", ".join(early))
            if late:
                notes.append("greedy answers part (numerics): " + ", ".join(late))
            if not differ:
                notes.append("answers match")
        same_kind = bool(lin["cpu"]) and lin["cpu"] == win["cpu"]
        pl, pw = lin.get("perf") or {}, win.get("perf") or {}
        for key, label, higher in PRESSURE_METRICS:
            x, y = pl.get(key), pw.get(key)
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float)) and x > 0 and y > 0):
                continue
            gap = max(x, y) / min(x, y) - 1
            worse = "Windows" if (y < x) == higher else "Linux"
            text = f"{label} {x:.4g} vs {y:.4g}" + (f" ({worse} {gap:.0%} worse)" if gap >= 0.005 else "")
            if same_kind and gap > PRESSURE_GAP:
                warns.append(text)
            else:
                notes.append(text)
        if pl and pw and not same_kind:
            notes.append(f"perf not compared: different machines ({lin['cpu'] or '?'} vs {win['cpu'] or '?'})")
        rows.append({"model": model, "runtime": runtime, "linux": lin["label"], "windows": win["label"],
                     "warns": warns, "notes": notes})
    return rows


def pressure_section(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    lines = ["### Pressure: Windows vs Linux", "",
             f"Linux first. A warning only, no run fails on it: greedy answers apart within their first "
             f"{PRESSURE_SAME_START} characters, or, on the same machine kind, a gap over {PRESSURE_GAP:.0%}. "
             f"Answers parting later (\"at\" characters in) are the OSes' numerics.", "",
             "| Model | Runtime | Result | Detail |", "|---|---|---|---|"]
    for row in rows:
        detail = "; ".join(row["warns"] + row["notes"]).replace("|", "\\|")
        lines.append(f"| {row['model']} | {row['runtime']} | {'⚠️' if row['warns'] else '✅'} | {detail} |")
    return lines + [""]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budgets", type=Path, default=BUDGETS,
                        help="Suite time budgets (default: .github/ci/budgets.yml).")
    parser.add_argument("--check-budgets", action="store_true",
                        default=os.environ.get("CI_MQ_LIVE") == "true",
                        help="Warn on the suites over their budgets (default: when "
                             "$CI_MQ_LIVE is true, the merge queue live).")
    args = parser.parse_args(argv)

    reports = []
    for path in sorted(args.reports.glob("**/results.json")):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"skipping {path}: {exc}", file=sys.stderr)

    lines = ["## NPU tests", ""]
    if not reports:
        lines.append("No test reports were uploaded (tests skipped, or every test job failed "
                     "before writing one).")
    else:
        suites = sorted({s for r in reports for s in r["suites"]})
        lines += ["| Package | Tier | flm | " + " | ".join(suites) + " | Time |",
                  "|---|---|---|" + "---|" * len(suites) + "---|"]
        for report in reports:
            cells = []
            for suite in suites:
                results = [r for r in report["results"] if r["suite"] == suite]
                if suite not in report["suites"]:
                    cells.append("")
                elif any(r["status"] == "fail" for r in results):
                    failed = sum(1 for r in results if r["status"] == "fail")
                    cells.append(f"❌ {failed}")
                elif any(r["status"] == "warn" for r in results):
                    cells.append("⚠️")
                elif results:
                    cells.append("✅")
                else:
                    cells.append("–")
            lines.append(f"| {report['label']} | {report['tier']} | {report['flm_version']} | "
                         + " | ".join(cells) + f" | {report['seconds'] / 60:.0f} min |")
        lines += ["", "❌ n: n failed cases, ⚠️ warnings only, – nothing to run. "
                  "Each test job's page lists the individual cases.", ""]

        failures = [(rep["label"], r) for rep in reports for r in rep["results"]
                    if r["status"] == "fail"]
        if failures:
            lines += ["<details><summary>Failed cases</summary>", "",
                      "| Package | Suite | Case | Model | Detail |", "|---|---|---|---|---|"]
            for label, r in failures[:200]:
                detail = r["detail"].replace("|", "\\|").replace("\n", " ")[:200]
                lines.append(f"| {label} | {r['suite']} | {r['case']} | {r['model']} | {detail} |")
            if len(failures) > 200:
                lines.append(f"| | | | | {len(failures) - 200} more not shown |")
            lines += ["", "</details>", ""]

        # A broken budgets file must not cost the summary, which gates a release.
        try:
            budgets = (load_budgets(args.budgets)
                       if args.check_budgets and args.budgets.is_file() else {})
        except (OSError, ValueError) as exc:
            print(f"::warning title=NPU time budgets::cannot read {args.budgets.name}: {exc}",
                  file=sys.stderr)
            budgets = {}
        rows = budget_rows(reports, budgets)
        lines += budget_section(rows, budgets.get("warn_at", 0.9))
        # The annotations go to stderr: stdout is the step summary.
        for row in rows:
            print(f"::warning title=NPU time budget::{row['label']}: {row['suite']} took "
                  f"{row['what']}, {row['share']:.0%} of its {row['limit']:g} s budget",
                  file=sys.stderr)

        rows = pressure_rows(reports)
        lines += pressure_section(rows)
        for row in rows:
            if row["warns"]:
                print(f"::warning title=Pressure Windows vs Linux::{row['model']} ({row['runtime']}): "
                      + "; ".join(row["warns"]), file=sys.stderr)

    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
