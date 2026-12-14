#!/usr/bin/env python3
"""Merges the npu_test reports of one Build and Test run into one summary.

    merge_reports.py <dir with npu-test-* artifacts> [--output summary.md]

Each package's job already puts its own report on its job page; this puts
them side by side on the run page, so one look shows which packages and
runners failed which suites.

Build and Test's summary job runs it on every run (its Summarize step, before
Verdict): test_merge_reports.py tests it, on reports the npu_test harness
writes, so a change to it alone runs no NPU test (changes.py).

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

    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
