"""Benches every model of a GPU backend with `flm bench` and keeps the results.

    python -m npu_test.bench --flm-bin path/to/flm --label windows-hipep-stx-halo \
        --output-dir hipep-bench-results/windows-hipep-stx-halo

Run from .github/script (or with it on PYTHONPATH), with $FLM_MODEL_PATH set as
for npu_test. It is not a suite: nothing here passes or fails a package. The
nightly Test Windows HIPEP job runs it after its suites, so each night leaves
the numbers of every oga-hipep model on that machine, and the same command on
another machine or OS (a Linux HIPEP box) writes the same files to compare.

The models are the backend's chat models in `flm list --json --filter all`
(--models narrows them), smallest first. One larger than --max-model-gb, or
not on this machine, is skipped: nothing is downloaded here, the test run
before it pulls them. Each model is one `flm bench <model>` in a directory of
its own, with flm's defaults unless --ctx-len or --iterations is given, so the
numbers are those of the same command run by hand.

Written to --output-dir, again after every model, so a run cut short keeps
what it measured:

  results.json   the machine, flm's version, the parameters, and per model
                 its status (ok, failed, timeout, skipped), seconds, command,
                 the device line flm printed and its rows as numbers
  bench.csv      every model's rows in one table: flm's columns behind a
                 "model" column
  summary.md     the averages per model and context length
  csv/           flm's own bench_<tag>_<date>_<cpu>.csv files, untouched
  logs/          each `flm bench` run's output

Exits 1 when a model failed or timed out, or none was benched; 0 otherwise.
Python 3.9+ standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .harness import configure_stdout
from .plan import GPU_BACKENDS, Model, Plan, load_catalog

OK, FAILED, TIMEOUT, SKIPPED = "ok", "failed", "timeout", "skipped"

# Per model. The largest package (124 GB) prefills 126k tokens over the default
# stages and iterations, after a load of minutes.
TIMEOUT_MIN = 45.0
# A killed flm that is still there after this is stuck in the driver.
KILL_WAIT = 30
# Less than this left of --budget-minutes starts no other model.
MIN_LEFT = 120

CONTEXT = "context_length_k"
# The summary's tables: title, flm bench's CSV column, number format.
METRICS = (
    ("TTFT (s)", "ttft_avg_s", ".2f"),
    ("Prefill (tokens/s)", "prefill_avg_toks_per_s", ".1f"),
    ("Decoding (tokens/s)", "decoding_avg_toks_per_s", ".1f"),
)
DEVICE = re.compile(r"OGA device:\s*(.+)")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flm-bin", default=os.environ.get("FLM_BIN", "flm"),
                        help="The flm binary to bench (default: $FLM_BIN, else flm).")
    parser.add_argument("--label", required=True,
                        help="Names the machine and package in the results, "
                             "e.g. windows-hipep-stx-halo.")
    parser.add_argument("--backend", choices=sorted(GPU_BACKENDS), default="oga-hipep",
                        help="The GPU backend whose models to bench (default: oga-hipep).")
    parser.add_argument("--models", default="",
                        help="Comma-separated model ids; benches only these.")
    parser.add_argument("--max-model-gb", type=float, default=0.0, metavar="GB",
                        help="Skip the models larger than this (catalog size), which this "
                             "machine's memory cannot hold (default: 0, no limit).")
    parser.add_argument("--ctx-len", type=int, default=0, metavar="TOKENS",
                        help="flm bench -c: the longest context to bench, a power of two "
                             "(default: 0, flm's own).")
    parser.add_argument("--iterations", type=int, default=0,
                        help="flm bench --bench-iterations (default: 0, flm's own).")
    parser.add_argument("--timeout-minutes", type=float, default=TIMEOUT_MIN, metavar="MINUTES",
                        help=f"Time for one model's bench (default: {TIMEOUT_MIN:g}).")
    parser.add_argument("--budget-minutes", type=float, default=0.0, metavar="MINUTES",
                        help="Time for all the models together; those it leaves are skipped "
                             "(default: 0, no limit).")
    parser.add_argument("--output-dir", default="hipep-bench-results")
    return parser.parse_args(argv)


def safe_name(model: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in model)


def select(catalog: dict[str, Model], backend: str, only: list[str] | None = None,
           max_model_gb: float = 0.0) -> tuple[list[str], dict[str, str]]:
    """The models to bench, smallest first, and why each of the others is
    skipped. The full tier's chat models of the backend, as npu_test tests
    them, so the bench covers the models the nightly's suites do."""
    plan = Plan(catalog, "full", [], only_models=only or None, backend=backend)
    bench, skipped = [], {}
    for model_id in sorted(plan.chat(), key=lambda m: (catalog[m].size, m)):
        model = catalog[model_id]
        size_gb = model.size / 1e9
        if 0 < max_model_gb < size_gb:
            skipped[model_id] = (f"{size_gb:.1f} GB, larger than this machine holds "
                                 f"(--max-model-gb {max_model_gb:g})")
        elif model.installed is False:
            skipped[model_id] = "not on this machine (`flm pull` it first)"
        else:
            bench.append(model_id)
    return bench, skipped


def command(flm_bin: str, model: str, ctx_len: int = 0, iterations: int = 0) -> list[str]:
    cmd = [flm_bin, "bench", model]
    if ctx_len > 0:
        cmd += ["-c", str(ctx_len)]
    if iterations > 0:
        cmd += ["--bench-iterations", str(iterations)]
    return cmd


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """flm bench's CSV: its columns, and its rows as it wrote them."""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader if (row.get(CONTEXT) or "").strip()]
        return list(reader.fieldnames or []), rows


def numbers(row: dict[str, str]) -> dict:
    out = {}
    for key, value in row.items():
        try:
            out[key] = int(value) if key == CONTEXT else float(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


def last_line(log: Path) -> str:
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((line.strip()[:200] for line in reversed(lines) if line.strip()), "")


def bench_one(flm_bin: str, model: Model, out: Path, ctx_len: int, iterations: int,
              timeout: float) -> tuple[dict, list[dict[str, str]], list[str]]:
    """One `flm bench`: the model's entry for results.json, its CSV rows as
    flm wrote them, and the CSV's columns. entry["stuck"] is set when flm
    outlived its kill, so nothing else can use the GPU."""
    cmd = command(flm_bin, model.id, ctx_len, iterations)
    name = safe_name(model.id)
    # flm bench writes its CSV into the working directory, so each run has its own.
    work = out / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    log = out / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    entry = {"model": model.id, "family": model.family, "size_gb": round(model.size / 1e9, 1),
             "status": FAILED, "detail": "", "seconds": 0.0, "command": cmd,
             "log": f"logs/{log.name}"}
    print(f"\n== bench {model.id} ({entry['size_gb']:g} GB): {' '.join(cmd)}", flush=True)
    started = time.monotonic()
    timed_out = False
    with open(log, "wb") as stream:
        stream.write((" ".join(cmd) + "\n\n").encode("utf-8"))
        stream.flush()
        try:
            proc = subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            entry["detail"] = f"could not start flm: {exc}"
            return entry, [], []
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out, code = True, None
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT)
            except subprocess.TimeoutExpired:
                entry["stuck"] = True
    entry["seconds"] = round(time.monotonic() - started, 1)
    device = DEVICE.search(log.read_text(encoding="utf-8", errors="replace"))
    if device:
        entry["device"] = device.group(1).strip()

    csvs = sorted(work.glob("*.csv"), key=lambda p: p.stat().st_mtime)
    header, rows = [], []
    if csvs and (timed_out or code == 0):
        kept = out / "csv" / csvs[-1].name
        kept.parent.mkdir(parents=True, exist_ok=True)
        os.replace(csvs[-1], kept)
        header, rows = read_csv(kept)
        entry["csv"] = f"csv/{kept.name}"
    if not entry.get("stuck"):
        shutil.rmtree(work, ignore_errors=True)

    if rows and timed_out:
        # The CSV is written after the last stage, so the numbers are whole.
        entry["status"] = OK
        entry["detail"] = (f"flm wrote its results but had not ended after "
                           f"{timeout / 60:.0f} min, and was killed")
    elif timed_out:
        entry["status"] = TIMEOUT
        entry["detail"] = f"no results after {timeout / 60:.0f} min"
    elif code != 0:
        entry["detail"] = f"flm bench exited with {code}: {last_line(log)}"
    elif not rows:
        entry["detail"] = f"flm bench wrote no results: {last_line(log)}"
    else:
        entry["status"] = OK
    if entry.get("stuck"):
        entry["detail"] += "; flm is still there after a kill, so nothing else was benched"
    entry["rows"] = [numbers(row) for row in rows]
    return entry, rows, header


def machine() -> dict:
    """The machine the numbers belong to: they compare only with its like."""
    info = {"os": "windows" if os.name == "nt" else "linux", "platform": platform.platform(),
            "runner": os.environ.get("RUNNER_NAME", platform.node())}
    if os.name == "nt":
        script = ("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
                  "Get-CimInstance Win32_VideoController | "
                  "ForEach-Object { \"GPU: $($_.Name), driver $($_.DriverVersion)\" }")
        try:
            lines = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                                   capture_output=True, text=True, timeout=60).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            lines = []
        lines = [line.strip() for line in lines if line.strip()]
        info["cpu"] = next((line for line in lines if not line.startswith("GPU: ")), "")
        info["gpus"] = [line[len("GPU: "):] for line in lines if line.startswith("GPU: ")]
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                names = [line.split(":", 1)[1].strip() for line in f
                         if line.startswith("model name")]
        except OSError:
            names = []
        info["cpu"] = names[0] if names else ""
    return info


def summary(report: dict) -> str:
    """summary.md: one table per metric, a model per row, a context length
    per column, and the models with no numbers below."""
    entries = sorted(report["models"], key=lambda e: (e["size_gb"], e["model"]))
    benched = [e for e in entries if e["status"] == OK and e.get("rows")]
    params = report["parameters"]
    how = "flm's default context lengths" if not params["ctx_len"] else f"-c {params['ctx_len']}"
    how += (", flm's default iterations" if not params["iterations"]
            else f", {params['iterations']} iterations")
    host = report["machine"]
    lines = [f"### HIPEP bench: {report['label']}", "",
             f"`flm bench` of the {report['backend']} models ({how}): {len(benched)} of "
             f"{len(entries)} benched in {report['seconds'] / 60:.0f} min. flm "
             f"{report['flm_version']}, {host.get('cpu') or 'unknown CPU'}, {host['platform']}. "
             f"Averages; the deviation, minimum and maximum are in the artifact's `bench.csv`.", ""]
    lengths = sorted({row[CONTEXT] for e in benched for row in e["rows"]
                      if isinstance(row.get(CONTEXT), int)})
    for title, column, fmt in METRICS if benched else ():
        lines += [f"#### {title}", "",
                  "| Model | " + " | ".join(f"{k}k" for k in lengths) + " |",
                  "|---|" + "---:|" * len(lengths)]
        for e in benched:
            by_length = {row.get(CONTEXT): row.get(column) for row in e["rows"]}
            cells = [format(by_length[k], fmt) if isinstance(by_length.get(k), float) else ""
                     for k in lengths]
            lines.append(f"| `{e['model']}` | " + " | ".join(cells) + " |")
        lines.append("")
    noted = [e for e in entries if e["status"] != OK or e["detail"]]
    if noted:
        lines += ["#### Not benched, or with a note", "", "| Model | Status | Detail |", "|---|---|---|"]
        lines += [f"| `{e['model']}` | {e['status']} | {e['detail'].replace('|', '/')} |"
                  for e in noted]
        lines.append("")
    return "\n".join(lines)


def write(report: dict, raw: dict[str, list[dict[str, str]]], header: list[str], out: Path) -> None:
    """The three files, whole each time (the run writes them after every model)."""
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with open(out / "bench.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", *header], restval="", extrasaction="ignore")
        writer.writeheader()
        for model_id, rows in raw.items():
            for row in rows:
                writer.writerow({"model": model_id, **row})
    (out / "summary.md").write_text(summary(report), encoding="utf-8")


def main(argv=None) -> int:
    configure_stdout()
    args = parse_args(argv)
    started = time.monotonic()
    # Absolute: each bench runs in a directory of its own.
    flm_bin = os.path.abspath(shutil.which(args.flm_bin) or args.flm_bin)
    version = subprocess.run([flm_bin, "version"], capture_output=True, text=True)
    print(version.stdout.strip() or version.stderr.strip())
    if version.returncode != 0:
        print(f"`{flm_bin} version` failed with code {version.returncode}")
        return 1
    try:
        catalog = load_catalog(flm_bin)
    except Exception as exc:
        print(f"::warning::HIPEP bench: `flm list --json` failed: {type(exc).__name__}: {exc}")
        return 1
    only = [m.strip() for m in args.models.split(",") if m.strip()]
    models, skipped = select(catalog, args.backend, only, args.max_model_gb)

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": 1,
        "label": args.label,
        "backend": args.backend,
        "flm_version": version.stdout.strip().split()[-1] if version.stdout.strip() else "unknown",
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": 0.0,
        "machine": machine(),
        "parameters": {"ctx_len": args.ctx_len, "iterations": args.iterations,
                       "timeout_minutes": args.timeout_minutes,
                       "budget_minutes": args.budget_minutes, "max_model_gb": args.max_model_gb,
                       "models": only},
        # Which commit and run the numbers are from, on CI.
        "ci": {name.lower(): os.environ[name] for name in
               ("GITHUB_SHA", "GITHUB_REF", "GITHUB_RUN_ID", "GITHUB_EVENT_NAME")
               if os.environ.get(name)},
        "models": [],
    }

    def skip(model_id: str, why: str) -> None:
        model = catalog[model_id]
        report["models"].append({"model": model_id, "family": model.family,
                                 "size_gb": round(model.size / 1e9, 1), "status": SKIPPED,
                                 "detail": why, "seconds": 0.0, "rows": []})
        print(f"  [bench] {model_id}: skipped, {why}", flush=True)

    print(f"{args.label}: bench of {len(models)} {args.backend} model(s)"
          + (f", {len(skipped)} skipped" if skipped else ""), flush=True)
    for model_id, why in skipped.items():
        skip(model_id, why)
    deadline = started + args.budget_minutes * 60 if args.budget_minutes > 0 else None
    raw: dict[str, list[dict[str, str]]] = {}
    header: list[str] = []
    stopped = ""
    for model_id in models:
        left = deadline - time.monotonic() if deadline is not None else None
        if not stopped and left is not None and left < MIN_LEFT:
            stopped = f"no time left of the {args.budget_minutes:g} minutes for all models"
        if stopped:
            skip(model_id, stopped)
            continue
        timeout = args.timeout_minutes * 60
        entry, rows, columns = bench_one(flm_bin, catalog[model_id], out, args.ctx_len,
                                         args.iterations, min(timeout, left) if left else timeout)
        if entry.pop("stuck", False):
            stopped = f"flm did not end after {model_id}'s bench and holds the GPU"
        report["models"].append(entry)
        if rows:
            raw[model_id] = rows
            header = header or columns
        report["seconds"] = round(time.monotonic() - started, 1)
        write(report, raw, header, out)
        for row in entry["rows"]:
            print("  " + ", ".join(f"{title.split(' (')[0]} {row.get(column)}"
                                   for title, column, _ in METRICS)
                  + f" at {row.get(CONTEXT)}k", flush=True)
        print(f"  [bench] {model_id}: {entry['status']} in {entry['seconds']:.0f}s"
              + (f" ({entry['detail']})" if entry["detail"] else ""), flush=True)
    report["seconds"] = round(time.monotonic() - started, 1)
    write(report, raw, header, out)
    try:
        (out / "work").rmdir()  # empty, unless a stuck flm kept its directory
    except OSError:
        pass

    for entry in report["models"]:
        if entry["status"] != OK or entry["detail"]:
            print(f"::warning::HIPEP bench: {entry['model']}: {entry['status']}"
                  + (f", {entry['detail']}" if entry["detail"] else ""))
    done = sum(1 for e in report["models"] if e["status"] == OK)
    print(f"\nBench results: {out} ({done} of {len(report['models'])} models benched)")
    if not report["models"]:
        print(f"no {args.backend} model to bench")
        return 0
    bad = [e for e in report["models"] if e["status"] in (FAILED, TIMEOUT)]
    return 1 if bad or not done else 0


if __name__ == "__main__":
    sys.exit(main())
