#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Assemble the NPU-vs-host device-busy (npu_busy) report from a phase sweep.

Reads the per-model ``*.log`` produced by ``phase_sweep.py`` (each carrying one
``[hrxphase]`` block with the device-busy totals) and emits a single Markdown
report in the 5-quantity ``npu_busy`` style of
``archive/docs_and_scripts/NPU_VS_HOST_PHASE_TABLES_NPU_BUSY.md``.

Per phase the five quantities are:
  wall         measured wall-clock for the phase
  npu_busy     NPU-executing wall (union of [flush-submit, drain-wait-return])
  pure_host    wall - npu_wait        (host not blocked on the stream)
  host_overlap npu_busy - npu_wait    (host work already hidden behind the NPU)
  npu_idle     wall - npu_busy        (host active while NPU idle = reclaimable)
Identity: pure_host = host_overlap + npu_idle.

Rows whose engine never routed a device dispatch through the instrumented shim
(npu_busy == 0 in a phase) are DROPPED from that phase's table and listed under
"device-busy not captured", so no misleading 100%-reclaimable row is reported.

Usage: make_report.py <sweep_dir> > report.md
"""
import sys
import os
import re
import glob
import json


def parse_log(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        txt = fh.read().replace("\r\n", "\n")
    m = re.search(r"\[hrxphase\] engine=(\S+) iters=(\d+)", txt)
    if not m:
        return None
    d = {"tag": m.group(1), "iters": int(m.group(2))}

    def g(pat, cast=float):
        mm = re.search(pat, txt)
        return cast(mm.group(1)) if mm else None

    d["prompt_tokens"] = g(r"prompt_tokens_total=(\d+)", int)
    d["gen_tokens"] = g(r"gen_tokens_total=(\d+)", int)
    d["pf_wall"] = g(r"prefill_wall_ms_total=([\d.]+)")
    d["pf_npu"] = g(r"prefill_npu_ms_total=([\d.]+)")
    d["de_wall"] = g(r"decode_wall_ms_total=([\d.]+)")
    d["de_npu"] = g(r"decode_npu_ms_total=([\d.]+)")
    d["other_npu"] = g(r"other_npu_ms_total=([\d.]+)")
    d["pf_busy"] = g(r"prefill_npu_busy_ms_total=([\d.]+)")
    d["de_busy"] = g(r"decode_npu_busy_ms_total=([\d.]+)")
    return d


def label(tag):
    return tag.replace("-purehrx", "").replace("_npu", "")


def quant(wall, wait, busy):
    pure_host = wall - wait
    host_overlap = busy - wait
    npu_idle = wall - busy
    pct = 100.0 * npu_idle / wall if wall else 0.0
    return pure_host, host_overlap, npu_idle, pct


def main():
    sweep = sys.argv[1] if len(sys.argv) > 1 else "perf_prof/sweep_npu_busy"
    rows = []
    for f in sorted(glob.glob(os.path.join(sweep, "*.log"))):
        d = parse_log(f)
        if d:
            rows.append(d)

    # Partition: rows with valid device-busy in a phase vs. "not captured".
    pf_ok = [d for d in rows if d["pf_busy"] and d["pf_busy"] > 0]
    de_ok = [d for d in rows if d["de_busy"] and d["de_busy"] > 0]
    whole_ok = [d for d in rows if (d["pf_busy"] and d["pf_busy"] > 0)
                and (d["de_busy"] and d["de_busy"] > 0)]
    not_captured = sorted(
        {d["tag"] for d in rows
         if not (d["pf_busy"] and d["pf_busy"] > 0)
         or not (d["de_busy"] and d["de_busy"] > 0)})

    def emit(title, rowset, wall_of, wait_of, busy_of, scale, extra_hdr, extra_of):
        print("### " + title + "\n")
        print("| model | wall (ms) | npu_busy (ms) | pure_host (ms) | "
              "host_overlap (ms) | npu_idle (ms) | % npu_idle | " + extra_hdr + " |")
        print("|---|---|---|---|---|---|---|---|")
        for d in sorted(rowset, key=lambda r: r["tag"]):
            w, wait, busy = wall_of(d), wait_of(d), busy_of(d)
            s = scale(d)
            ph, ho, idle, pct = quant(w, wait, busy)
            print("| {m} | {w:.3f} | {b:.3f} | {ph:.3f} | {ho:.3f} | {id:.3f} | "
                  "{p:.1f}% | {x} |".format(
                      m=label(d["tag"]), w=w / s, b=busy / s, ph=ph / s,
                      ho=ho / s, id=idle / s, p=pct, x=extra_of(d)))
        print()

    it = lambda d: d["iters"]
    gt = lambda d: d["gen_tokens"]

    emit("Table 1 — Prefill (whole prefill phase, per request)", pf_ok,
         lambda d: d["pf_wall"], lambda d: d["pf_npu"], lambda d: d["pf_busy"],
         it, "prompt tok", lambda d: d["prompt_tokens"] // d["iters"])

    emit("Table 2 — Per-token decode", de_ok,
         lambda d: d["de_wall"], lambda d: d["de_npu"], lambda d: d["de_busy"],
         gt, "tok/s", lambda d: "{:.1f}".format(
             1000.0 / (d["de_wall"] / d["gen_tokens"])))

    emit("Table 3 — All-token decode (per request)", de_ok,
         lambda d: d["de_wall"], lambda d: d["de_npu"], lambda d: d["de_busy"],
         it, "tokens/iter", lambda d: d["gen_tokens"] // d["iters"])

    emit("Table 4 — Whole-run (prefill + decode, per request)", whole_ok,
         lambda d: d["pf_wall"] + d["de_wall"],
         lambda d: d["pf_npu"] + d["de_npu"] + (d["other_npu"] or 0),
         lambda d: d["pf_busy"] + d["de_busy"],
         it, "—", lambda d: "")

    if not_captured:
        print("> **Device-busy not captured (rows dropped above):** " +
              ", ".join(not_captured) + ". These models swept clean (they emit "
              "an `[hrxphase]` block) but their engine's device dispatch did not "
              "route through the instrumented `run`/`runlist` shim in at least one "
              "phase, so `npu_busy = 0` there. Reporting them would show a false "
              "100% `npu_idle`; excluded instead.\n")

    print("<!-- raw: " + json.dumps(rows) + " -->")


if __name__ == "__main__":
    main()
