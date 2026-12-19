#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Sorts a Dev-kit xclbins run's builds by what each one still needs.

    devkit_xclbin_report.py status --unit U [--model-type MT] --artifact A
        --ported 1|0 --rc N --log <build log> --build-dir <unit>/build --out <status.json>
    devkit_xclbin_report.py summary <dir> [--json <report.json>]

status (once per build, in the build action): reads the build's log and runs
flm-dev-kit/FLM_Xclbin/tools/rtp/verify_rtp.py on its build directory, and
writes one status.json:

  {"artifact", "unit", "model_type", "ported", "built" (make passed),
   "stack": {"declared", "needed"} or null  (aiecc's stack check failed),
   "error": the first error line of a failed build, or null,
   "rtp": VERIFIED | NO-RTPS-EXPECTED | NO-ENGINE | NO-RTPS-IN-DESIGN
          | MISMATCH | UNKNOWN | NO-ADDRESSES | TOOL-ERROR,
   "rtp_problems": [the lines verify_rtp gave for a MISMATCH or UNKNOWN,
                    or its error line for a TOOL-ERROR]}

NO-ADDRESSES: the build left no input_with_addresses.mlir (it failed before
aiecc placed its buffers), so there was nothing to check.
TOOL-ERROR: verify_rtp.py could not run for another reason.

A build/ can hold several designs (VISION_MM_A and _B, the apps of a .switches
file) that place one buffer name at different addresses. verify_rtp.py then
refuses the whole folder, so each design is checked on its own (--mlir, with
its folder name as --variant) and the worst verdict is the build's.

summary (once per run): reads every status.json under <dir> and prints a
Markdown report, one group per kind of work left:

  rtp_ok        builds, and every RTP is where the engines write it (or it
                has none, or no shipped model reads it)
  rtp_moved     builds, but an RTP moved: pin it in the kernel (stack_address, or an explicit address)
  rtp_unknown   builds, but its RTPs went unchecked (not in the map, or
                verify_rtp.py could not run: see the detail column)
  stack         fails aiecc's stack check: the kernel needs reworking
  blocked       fails, and upstream_blocked.json says why it cannot be fixed
                on a build machine (it names the artifact and the reason).
                A blocked build that starts building again is reported on its
                RTPs like any other, so progress is never hidden here
  other         fails for another reason (mostly not ported yet)

Reporting only: nothing here fails a run. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
VERIFY_RTP = REPO_ROOT / "flm-dev-kit/FLM_Xclbin/tools/rtp/verify_rtp.py"
BLOCKED_FILE = REPO_ROOT / "flm-dev-kit/FLM_Xclbin/upstream_blocked.json"

OUTCOMES = ("VERIFIED", "NO-RTPS-EXPECTED", "NO-ENGINE", "NO-RTPS-IN-DESIGN", "MISMATCH", "UNKNOWN")
RTP_OK = ("VERIFIED", "NO-RTPS-EXPECTED", "NO-ENGINE", "NO-RTPS-IN-DESIGN")
# Which design verdict stands for the whole build: the highest wins. Among the
# passing ones, VERIFIED (something was compared) outranks "nothing to check".
SEVERITY = {"NO-RTPS-IN-DESIGN": 0, "NO-RTPS-EXPECTED": 1, "NO-ENGINE": 2, "VERIFIED": 3,
            "NO-ADDRESSES": 4, "UNKNOWN": 5, "TOOL-ERROR": 6, "MISMATCH": 7}
# Folder names that say where a file is, not which design it is.
NOT_A_DESIGN = ("from_iron", "bitstream", "xclbins", "work")
STACK = re.compile(r"stack_size = (\d+) is insufficient: this core needs (\d+) bytes")
ERROR = re.compile(r"(\b[A-Z][A-Za-z]*(Error|Exception): .*|fatal error: .*|\berror: .*)")
TIMESTAMP = re.compile(r"^\S+Z ")
GROUPS = (
    ("rtp_ok", "Builds, RTPs where the engines expect them"),
    ("rtp_moved", "Builds, but an RTP moved: needs pinning"),
    ("rtp_unknown", "Builds, but its RTPs went unchecked (see why in the last column)"),
    ("stack", "Fails: stack overflow, the kernel needs reworking"),
    ("blocked", "Fails: known, and waiting for hardware (upstream_blocked.json)"),
    ("other", "Fails: other errors (mostly not ported yet)"),
)


def load_blocked() -> dict:
    """Artifact -> why it cannot be built here, from upstream_blocked.json.

    Read straight from the checkout rather than carried through the build
    action, so a blocked build needs no extra field in its status.json.
    """
    try:
        data = json.loads(BLOCKED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    names = data.get("artifacts") if isinstance(data, dict) else None
    return names if isinstance(names, dict) else {}


def read_stack(log_text: str) -> Optional[dict]:
    """The largest stack aiecc asked for, and what was declared; None when none."""
    hits = [(int(declared), int(needed)) for declared, needed in STACK.findall(log_text)]
    if not hits:
        return None
    declared = max(declared for declared, _ in hits)
    needed = max(needed for _, needed in hits)
    return {"declared": declared, "needed": needed}


def first_error(log_text: str) -> Optional[str]:
    """The first error line of a log, without its timestamp; None when none."""
    for raw in log_text.splitlines():
        line = TIMESTAMP.sub("", raw).strip()
        if STACK.search(line):
            continue
        match = ERROR.search(line)
        if match:
            return match.group(1)[:200]
    return None


def check_rtp(unit: str, model_type: str, build_dir: str) -> tuple[str, list[str]]:
    """verify_rtp.py's verdict on one build directory, and its problem lines."""
    outcome, problems = run_verify_rtp(unit, model_type, ["--build-dir", build_dir])
    if outcome != "TOOL-ERROR" or "disagree" not in problems[0]:
        return outcome, problems
    return check_each_design(unit, model_type, Path(build_dir))


def check_each_design(unit: str, model_type: str, build_dir: Path) -> tuple[str, list[str]]:
    """One verify_rtp.py run per design in build_dir; the worst verdict wins."""
    worst = None
    problems = []
    for mlir in sorted(build_dir.rglob("input_with_addresses.mlir")):
        design = design_name(mlir, build_dir)
        outcome, lines = run_verify_rtp(unit, model_type, ["--mlir", str(mlir), "--variant", design])
        problems += [f"{design}: {line}" for line in lines]
        if worst is None or SEVERITY[outcome] > SEVERITY[worst]:
            worst = outcome
    return worst or "NO-ADDRESSES", problems[:20]


def design_name(mlir: Path, build_dir: Path) -> str:
    """The design a built file belongs to: its nearest folder that names one.

    build/VISION_MM_A/bitstream/from_iron/x -> VISION_MM_A, build/work/mm/x -> mm,
    build/g1/bitstream/from_iron/dec_loop/x -> dec_loop.
    """
    for folder in mlir.relative_to(build_dir).parent.parts[::-1]:
        if folder not in NOT_A_DESIGN:
            return folder
    return mlir.parent.name


def run_verify_rtp(unit: str, model_type: str, where: list[str]) -> tuple[str, list[str]]:
    """Run verify_rtp.py once; its verdict and problem lines."""
    command = [sys.executable, "-I", str(VERIFY_RTP), "--unit", unit] + where
    if model_type:
        command += ["--model-type", model_type]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return "NO-ADDRESSES", []
    if done.returncode == 2:
        return tool_error(done.stderr)
    text = done.stdout + done.stderr
    outcome = next((word for line in text.splitlines() for word in OUTCOMES
                    if line.startswith(word + ":")), "UNKNOWN")
    if outcome not in ("MISMATCH", "UNKNOWN"):
        return outcome, []
    problems = [line.strip()[2:] for line in text.splitlines() if line.startswith("    - ")]
    return outcome, problems[:20]


def tool_error(stderr: str) -> tuple[str, list[str]]:
    """verify_rtp.py's exit 2: no built file at all, or some other reason it could not run."""
    if "no input_with_addresses.mlir" in stderr:
        return "NO-ADDRESSES", []
    # The error is several lines; join them into one short reason.
    reason = " ".join(line.strip() for line in stderr.splitlines()
                      if line.strip() and not line.startswith("warning:"))
    return "TOOL-ERROR", [reason.removeprefix("error: ")[:300]]


def build_status(args: argparse.Namespace) -> dict:
    try:
        log_text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        log_text = ""
    built = args.rc == 0
    rtp, problems = check_rtp(args.unit, args.model_type, args.build_dir)
    return {
        "artifact": args.artifact,
        "unit": args.unit,
        "model_type": args.model_type or None,
        "ported": args.ported == "1",
        "built": built,
        "stack": None if built else read_stack(log_text),
        "error": None if built else first_error(log_text),
        "rtp": rtp,
        "rtp_problems": problems,
    }


def group_of(status: dict, blocked: Optional[dict] = None) -> str:
    if status.get("built"):
        # A blocked build that starts building again is good news, so let it be
        # reported on its RTPs like any other rather than hidden under blocked.
        if status.get("rtp") in RTP_OK:
            return "rtp_ok"
        if status.get("rtp") == "MISMATCH":
            return "rtp_moved"
        return "rtp_unknown"
    if status.get("stack"):
        return "stack"
    if (blocked or {}).get(status.get("artifact")):
        return "blocked"
    return "other"


def load_statuses(root: Path) -> list[dict]:
    statuses = []
    for path in sorted(root.rglob("status.json")):
        try:
            statuses.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(statuses, key=lambda s: s.get("artifact", ""))


def label(status: dict) -> str:
    unit = f"`{status.get('unit')}`"
    mark = "" if status.get("ported") else " (not ported)"
    return f"{unit} {status['model_type']}{mark}" if status.get("model_type") else unit + mark


def detail(group: str, status: dict, blocked: Optional[dict] = None) -> str:
    if group == "rtp_moved":
        return "; ".join(status.get("rtp_problems") or []) or "see verify_rtp.py"
    if group == "stack":
        stack = status["stack"]
        return f"declares {stack['declared']} B, needs {stack['needed']} B"
    if group == "blocked":
        return (blocked or {}).get(status.get("artifact"), "")
    if group == "other":
        return f"`{status['error']}`" if status.get("error") else "no error line found"
    problems = "; ".join(status.get("rtp_problems") or [])
    return f"{status.get('rtp')}: {problems}" if problems else status.get("rtp") or ""


def summary_markdown(statuses: list[dict]) -> str:
    blocked = load_blocked()
    grouped = {key: [] for key, _ in GROUPS}
    for status in statuses:
        grouped[group_of(status, blocked)].append(status)
    lines = [f"### Dev-kit kernels by what they still need ({len(statuses)} builds)", "",
             "| Group | Builds | of them not ported |", "|---|---|---|"]
    for key, title in GROUPS:
        unported = sum(not s.get("ported") for s in grouped[key])
        lines.append(f"| {title} | {len(grouped[key])} | {unported} |")
    for key, title in GROUPS:
        if not grouped[key]:
            continue
        lines += ["", f"<details><summary>{title}: {len(grouped[key])}</summary>", "",
                  "| Build | Detail |", "|---|---|"]
        for status in grouped[key]:
            lines.append(f"| {label(status)} | {detail(key, status, blocked)} |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def summary_json(statuses: list[dict]) -> dict:
    blocked = load_blocked()
    report = {key: [] for key, _ in GROUPS}
    for status in statuses:
        report[group_of(status, blocked)].append(status)
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="write one build's status.json")
    status.add_argument("--unit", required=True)
    status.add_argument("--model-type", default="")
    status.add_argument("--artifact", required=True)
    status.add_argument("--ported", choices=("0", "1"), required=True)
    status.add_argument("--rc", type=int, required=True, help="make's exit code")
    status.add_argument("--log", required=True)
    status.add_argument("--build-dir", required=True)
    status.add_argument("--out", required=True)
    summary = commands.add_parser("summary", help="report every status.json under a directory")
    summary.add_argument("dir", type=Path)
    summary.add_argument("--json", type=Path, help="also write the grouped report here")
    args = parser.parse_args(argv)

    if args.command == "status":
        result = build_status(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(group_of(result))
        return 0

    statuses = load_statuses(args.dir)
    print(summary_markdown(statuses), end="")
    if args.json:
        args.json.write_text(json.dumps(summary_json(statuses), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
