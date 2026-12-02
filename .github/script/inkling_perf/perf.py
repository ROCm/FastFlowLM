#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""inkling-2-dflash2:mini decode speed against inkling-2:mini decoding (branch perf/inkling-2-dflash2-strix only,
never merged). Reproduces FLM#1176's Strix Point report next to the Strix Halo numbers of #1210.

usage: perf.py --flm DIR --out DIR [--cases a,b,..] [--v8-cases a,b] [--omp-arms default,8] [--host-arms "16,2;8,3"]
               [--reps 1]

DIR is an unpacked Linux package (flm at its top). One server at a time:
  1. system info: CPU, cores, memory, kernel, xrt-smi (NPU power mode), load
  2. flm pull of the tag (the target package and the draft package)
  3. per context size: one server with FLM_DISABLE_SPECULATION=1 (plain decoding, drafter loaded) for all its cases,
     then one server per case with speculation (the engine's acceptance counters run for the server's life)
  4. per --omp-arms arm (OMP_NUM_THREADS; "default" = the engine's choice, one thread per core): one speculating
     server per --v8-cases case with INKLING2_V8_TIME=1, the per-verify split (NPU runs, host expert share, lm_head)
  5. per --host-arms arm (INKLING2_V8_HOST=c,r: the NPU takes k = min(r, ceil((nu - c) / 8)) rounds of 8 union experts,
     the host the rest): one speculating server for all --v8-cases cases with INKLING2_V8_TIME=1 (the acceptance length
     is the server's running one: compare tok/s and the verify split between arms)
Writes results.json and summary.md (cycle ms = 1000 * (acceptance length + 1) / tok/s: flm's acceptance length counts
accepted drafts per cycle, every cycle also yields the verify's own token).
"""
import argparse, json, os, platform, re, shutil, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.server import FlmServer  # noqa: E402

MODEL = "inkling-2-dflash2:mini"
U = lambda s: [{"role": "user", "content": s}]  # noqa: E731
# the prompts of the #1210 Strix Halo table (code0/1, math0/3, chat0/1); thinking at the template's default
CODE = ["Write a Python function `is_balanced(s)` that checks whether the brackets ()[]{} in a string are balanced. "
        "Include a few doctests.",
        "Implement an LRU cache class in Python with get and put in O(1). Add type hints and a short usage example."]
MATH = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
        "did Natalia sell altogether in April and May?",
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?"]
CHAT = ["Compose an engaging travel blog post about a recent trip to Hawaii, highlighting cultural experiences and "
        "must-see attractions.",
        "What are the main differences between a heat pump and a traditional furnace, and when does each make sense?"]
BOOK = (HERE / "pride_and_prejudice.txt").read_text(encoding="utf-8").split("\n\n", 1)[1]
SCHEMA = {"type": "object", "properties": {"cities": {"type": "array", "items": {"type": "object", "properties": {
    "name": {"type": "string"}, "country": {"type": "string"}, "population": {"type": "integer"},
    "facts": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "country", "population", "facts"]}}},
    "required": ["cities"]}


def doc(chars, q="Summarize the text above in a few paragraphs."):
    return U(BOOK[:chars].rsplit("\n\n", 1)[0] + "\n\n" + q), {"reasoning_effort": "none"}


# name -> (kind, messages, extra request fields, max_tokens, ctx-len)
CASES = {
    "code0": ("code", U(CODE[0]), {}, 448, 8192),
    "code1": ("code", U(CODE[1]), {}, 448, 8192),
    "math0": ("math", U(MATH[0]), {}, 448, 8192),
    "math3": ("math", U(MATH[1]), {}, 448, 8192),
    "chat0": ("chat", U(CHAT[0]), {}, 448, 8192),
    "chat1": ("chat", U(CHAT[1]), {}, 448, 8192),
    "json0": ("json", U("List five large European cities with their country, population and two facts each."),
              {"response_format": {"type": "json_schema", "json_schema": {"name": "cities", "schema": SCHEMA}}},
              320, 8192),
    "prose": ("prose", *doc(7000), 320, 8192),
    "doc4k": ("doc", *doc(17200), 320, 8192),
    "doc8k": ("doc", *doc(37000), 320, 16384),
    "doc21k": ("doc", *doc(88000), 320, 65536),
}
DONE = re.compile(r"Request done: prompt (\d+) tokens(?: \((\d+) cached\))? \(prefill ([\d.]+) s(?:, ([\d.]+) tok/s)?\), "
                  r"generated (\d+) tokens \(decode ([\d.]+) s(?:, ([\d.]+) tok/s)?\)")
AL = re.compile(r"DFlash acceptance length: ([\d.]+), hit rate: ([\d.]+)%")
V8 = re.compile(r"v8 time: begin ([\d.]+) .*?apps ([\d.]+) \(device ([\d.]+), build ([\d.]+), create ([\d.]+), "
                r"sync ([\d.]+), ctrl ([\d.]+), post ([\d.]+), (\d+) runs\) lmh8 ([\d.]+) .*?taps ([\d.]+) total ([\d.]+) ms")
V8H = re.compile(r"v8 host share: route ([\d.]+) host ([\d.]+) merge ([\d.]+) ms .*?per visit nu ([\d.]+) npu rounds "
                 r"([\d.]+) host experts ([\d.]+)")
RUN = re.compile(r"\[([A-Z|]+): (\d+) x ([\d.]+) = [\d.]+%\]")


def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"({e})"


def system_info():
    cpu = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-").strip()
    xrt = sh("xrt-smi examine 2>&1 | head -40")
    plat = sh("xrt-smi examine -r platform 2>&1 | head -60")
    pm = re.search(r"Power Mode\s*:\s*(\S+)", plat)
    return {"runner": os.environ.get("RUNNER_NAME", platform.node()), "cpu": cpu, "logical_cpus": os.cpu_count(),
            "cores": sh("lscpu -p=core | grep -v '^#' | sort -u | wc -l"), "lscpu": sh("lscpu | head -30"),
            "mem": sh("grep -E 'MemTotal|MemAvailable' /proc/meminfo"), "kernel": platform.release(),
            "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null"),
            "power_profile": sh("powerprofilesctl get 2>/dev/null"), "npu_power_mode": pm.group(1) if pm else "?",
            "xrt_smi": xrt, "xrt_platform": plat}


def post(port, body, timeout=3600):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                               json.dumps(dict(body, model=MODEL)).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=timeout) as r:
        return json.loads(r.read())


def log_lines(path, start):
    with open(path, "rb") as f:
        f.seek(start)
        return f.read().decode("utf-8", "replace")


def session(flm, out, name, ctx, cases, reps, env, arm=None):
    """one server; returns {case: [record per rep]} and the log text"""
    load = Path("/proc/loadavg").read_text().split()[:3] if Path("/proc/loadavg").exists() else []
    others = sh("pgrep -a -x 'flm|flm-real' || true")
    s = FlmServer(flm, name=name, log_dir=Path(out), args=[MODEL, "--ctx-len", str(ctx)], env=env,
                  ready_timeout=900, request_timeout=3600)
    s.start()
    res = {}
    # the engine's AL line is accepted / cycles over the server's life; with INKLING2_V8_TIME every cycle prints a
    # "v8 time" line, so the per-request AL is the difference of the running accepted count over this request's cycles
    acc, cyc = 0.0, 0
    try:
        at = s.log_path.stat().st_size
        post(s.port, {"messages": U("Hi."), "max_tokens": 1, "temperature": 0})
        time.sleep(0.5)
        txt = log_lines(s.log_path, at)
        cyc, a = len(V8.findall(txt)), AL.findall(txt)
        acc = float(a[-1][0]) * cyc if a else 0.0
        for c in cases:
            kind, msgs, extra, new, _ = CASES[c]
            for r in range(reps):
                at = s.log_path.stat().st_size
                t = time.time()
                o = post(s.port, dict({"messages": msgs, "temperature": 0, "max_tokens": new}, **extra))
                wall = time.time() - t
                time.sleep(0.5)
                txt = log_lines(s.log_path, at)
                d = DONE.findall(txt)
                a = AL.findall(txt)
                if not d:
                    raise RuntimeError(f"{name}/{c}: no 'Request done' line in the server log")
                p, cached, pre_s, pre_tps, g, dec_s, tps = d[-1]
                m = o["choices"][0]["message"]
                rec = {"case": c, "kind": kind, "rep": r, "prompt": int(p), "cached": int(cached or 0),
                       "prefill_s": float(pre_s), "prefill_tps": float(pre_tps or 0), "gen": int(g),
                       "decode_s": float(dec_s), "tps": float(tps or 0), "wall_s": round(wall, 2),
                       "al": float(a[-1][0]) if a else None, "hit": float(a[-1][1]) if a else None,
                       "finish": o["choices"][0].get("finish_reason"),
                       "chars": len((m.get("reasoning_content") or "") + (m.get("content") or "")),
                       "v8": v8_split(txt) if env.get("INKLING2_V8_TIME") else None}
                n = len(V8.findall(txt))
                if a and n:
                    tot = float(a[-1][0]) * (cyc + n)
                    al = (tot - acc) / n
                    rec.update(al_server=rec["al"], hit_server=rec["hit"], cycles=n, al=round(al, 2),
                               hit=round(rec["hit"] * al / rec["al"], 1) if rec["al"] else rec["hit"])
                    acc, cyc = tot, cyc + n
                elif a and (cyc or res):
                    rec["al_cumulative"] = True  # not the server's first request and no per-cycle lines: AL is the mix's
                if rec["al"] is not None and rec["tps"] > 0:
                    rec["cycle_ms"] = round(1000 * (rec["al"] + 1) / rec["tps"], 1)
                res.setdefault(c, []).append(rec)
                print(f"  {name:24s} {c:7s} rep {r} prompt {rec['prompt']:6d} prefill {rec['prefill_tps']:7.1f} tok/s "
                      f"gen {rec['gen']:4d} {rec['tps']:6.2f} tok/s AL {rec['al']} hit {rec['hit']} "
                      f"cycle {rec.get('cycle_ms')} {rec['finish']}", flush=True)
    finally:
        s.stop()
    errs = [l for l in s.log_path.read_text(errors="replace").splitlines()
            if re.search(r"WARNING|ERROR|error|timeout|fallback|recover", l)]
    return {"name": name, "ctx": ctx, "env": env, "arm": arm or env.get("OMP_NUM_THREADS", "default"), "loadavg_before": load, "other_flm": others,
            "log_warnings": errs[:40], "cases": res}


def v8_split(txt):
    """medians of the per-verify split, ms (skipping the first 3 verifies: warm-up)"""
    rows = [tuple(map(float, x)) for x in V8.findall(txt)][3:]
    hrows = [tuple(map(float, x)) for x in V8H.findall(txt)][3:]
    if not rows:
        return None
    med = lambda i, rr: round(statistics.median(r[i] for r in rr), 2)  # noqa: E731
    keys = ["begin", "apps", "device", "build", "create", "sync", "ctrl", "post", "runs", "lmh8", "taps", "total"]
    out = {k: med(i, rows) for i, k in enumerate(keys)}
    out["n"] = len(rows)
    if hrows:
        out.update({k: med(i, hrows) for i, k in enumerate(["route", "host", "merge", "nu", "npu_rounds", "host_experts"])})
    runs = re.findall(r"v8 runs:(.*)", txt)
    out["runs_last"] = runs[-1].strip() if runs else ""
    # per run kind: median runs per verify and median ms per run
    by = {}
    for line in runs[3:]:
        for kind, n, t in RUN.findall(line):
            by.setdefault(kind, []).append((int(n), float(t)))
    out["kinds"] = {k: [statistics.median(n for n, _ in v), round(statistics.median(t for _, t in v), 3)]
                    for k, v in by.items()}
    return out


def table(R):
    plain, specs = {}, {}
    for s in R["sessions"]:
        if s["name"].startswith("plain"):
            plain.update(s["cases"])
        elif s["name"].startswith("spec-"):
            specs.setdefault(s.get("arm") or "default", {}).update(s["cases"])
    md = []
    for arm, spec in specs.items():
        if len(specs) > 1:
            md += [f"dflash2 host share **{arm}**", ""]
        md += ["| case | prompt tok | ctx | plain tok/s | dflash2 tok/s | speedup | AL | hit % | cycle ms | prefill tok/s plain / dflash2 |",
               "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        rows = []
        for c in R["cases"]:
            p, q = plain.get(c), spec.get(c)
            if not p or not q:
                continue
            pt = statistics.mean(r["tps"] for r in p)
            qt = statistics.mean(r["tps"] for r in q)
            al, hit = q[-1]["al"], q[-1]["hit"]
            cyc = round(1000 * (al + 1) / qt, 1) if al is not None and qt else None
            rows.append({"case": c, "plain": pt, "spec": qt, "speedup": qt / pt if pt else None, "al": al, "cycle_ms": cyc})
            md.append(f"| {c} | {p[0]['prompt']} | {CASES[c][4]} | {pt:.2f} | {qt:.2f} | {qt / pt:.2f}x | {al} | {hit} | {cyc} | "
                      f"{statistics.mean(r['prefill_tps'] for r in p):.0f} / {statistics.mean(r['prefill_tps'] for r in q):.0f} |")
        if rows:
            tp = sum(r["plain"] for r in rows) / len(rows)
            ts = sum(r["spec"] for r in rows) / len(rows)
            md.append(f"| **mean tok/s** | | | {tp:.2f} | {ts:.2f} | {ts / tp:.2f}x | | | | |")
        md.append("")
    v8 = [s for s in R["sessions"] if s["name"].startswith("v8-")]
    if v8:
        md += ["", "Per verify (median ms, INKLING2_V8_TIME=1): total = begin + apps (NPU runs, the host expert share "
               "overlapped) + lmh8 + taps", "",
               "| arm | case | tok/s | AL | cycle ms | verify total | apps | device | lmh8 | host experts | route | "
               "npu rounds/visit | host experts/visit | n |", "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for s in v8:
            for c, rr in s["cases"].items():
                r = rr[-1]
                v = r.get("v8") or {}
                md.append(f"| {s['arm']} | {c} | {r['tps']:.2f} | {r['al']} | "
                          f"{r.get('cycle_ms')} | {v.get('total')} | {v.get('apps')} | {v.get('device')} | {v.get('lmh8')} | "
                          f"{v.get('host')} | {v.get('route')} | {v.get('npu_rounds')} | {v.get('host_experts')} | {v.get('n')} |")
        kinds = sorted({k for s in v8 for rr in s["cases"].values() for k in ((rr[-1].get("v8") or {}).get("kinds") or {})})
        if kinds:
            md += ["", "Per run kind (median runs per verify x median ms per run = ms per verify)", "",
                   "| arm | case | prompt tok | " + " | ".join(k.replace("|", "+") for k in kinds) + " |", "|---|---|--:|" + "--:|" * len(kinds)]
            for s in v8:
                for c, rr in s["cases"].items():
                    kv = (rr[-1].get("v8") or {}).get("kinds") or {}
                    cell = lambda k: f"{kv[k][0]:g} x {kv[k][1]:.3f} = {kv[k][0] * kv[k][1]:.1f}" if k in kv else ""  # noqa: E731
                    md.append(f"| {s['arm']} | {c} | {rr[-1]['prompt']} | "
                              + " | ".join(cell(k) for k in kinds) + " |")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flm", required=True, help="unpacked package directory (flm at its top)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--v8-cases", default="chat1,code0")
    ap.add_argument("--omp-arms", default="default", help="comma list of OMP_NUM_THREADS values for the v8 sessions")
    ap.add_argument("--host-arms", default="", help="semicolon list of INKLING2_V8_HOST values c,r[@OMP_NUM_THREADS] (one server each)")
    ap.add_argument("--spec-arms", default="default", help="semicolon list of INKLING2_V8_HOST c,r for the dflash2 table "
                    "(default = the engine's own split); one table per arm")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--skip-pull", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    flm = str(Path(a.flm).resolve() / ("flm.exe" if os.name == "nt" else "flm"))
    cases = [c for c in a.cases.split(",") if c]
    bad = [c for c in cases + a.v8_cases.split(",") if c and c not in CASES]
    if bad:
        sys.exit(f"unknown cases {bad}; known: {list(CASES)}")

    R = {"model": MODEL, "cases": cases, "system": system_info(), "version": sh(f"'{flm}' version"), "sessions": []}
    print(json.dumps({k: R["system"][k] for k in ("runner", "cpu", "logical_cpus", "cores", "mem", "kernel", "governor",
                                                  "power_profile", "npu_power_mode")}, indent=1), flush=True)
    print(R["version"], flush=True)
    save = lambda: (out / "results.json").write_text(json.dumps(R, indent=1))  # noqa: E731
    if not a.skip_pull:
        t = time.time()
        rc = subprocess.run([flm, "pull", MODEL], timeout=5400).returncode
        print(f"pull rc {rc} in {time.time() - t:.0f} s", flush=True)
        if rc:
            return 1
    ok = True
    try:
        for ctx in sorted({CASES[c][4] for c in cases}):
            group = [c for c in cases if CASES[c][4] == ctx]
            R["sessions"].append(session(flm, out, f"plain-{ctx}", ctx, group, a.reps, {"FLM_DISABLE_SPECULATION": "1"}))
            save()
            for arm in [x.strip() for x in a.spec_arms.split(";") if x.strip()]:
                env = {} if arm == "default" else {"INKLING2_V8_HOST": arm}
                for c in group:
                    tag = "" if arm == "default" else f"h{arm.replace(',', '-')}-"
                    R["sessions"].append(session(flm, out, f"spec-{tag}{c}", ctx, [c], a.reps, env, arm=arm))
                    save()
        for arm in [x for x in a.omp_arms.split(",") if x]:
            for c in [x for x in a.v8_cases.split(",") if x]:
                env = {"INKLING2_V8_TIME": "1"}
                if arm != "default":
                    env["OMP_NUM_THREADS"] = arm
                R["sessions"].append(session(flm, out, f"v8-{arm}-{c}", CASES[c][4], [c], 1, env))
                save()
        v8c = [x for x in a.v8_cases.split(",") if x]
        for arm in [x.strip() for x in a.host_arms.split(";") if x.strip()]:
            env = {"INKLING2_V8_TIME": "1"}
            split, _, omp = arm.partition("@")   # c,r[@OMP_NUM_THREADS]: the pool's team size too
            if split != "default":
                env["INKLING2_V8_HOST"] = split
            if omp:
                env["OMP_NUM_THREADS"] = omp
            R["sessions"].append(session(flm, out, f"v8-h{arm.replace(',', '-').replace('@', 't')}", max(CASES[c][4] for c in v8c), v8c, 1,
                                         env, arm=f"h{arm}"))
            save()
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: {e!r}", flush=True)
        R["error"] = repr(e)
        ok = False
    save()
    si = R["system"]
    md = (f"## inkling-2-dflash2:mini perf on {si['runner']}\n\n{si['cpu']}, {si['cores']} cores / {si['logical_cpus']} "
          f"threads, kernel {si['kernel']}, NPU power mode **{si['npu_power_mode']}**, governor {si['governor']}, "
          f"profile {si['power_profile'] or '?'}\n\n`{R['version'].splitlines()[0] if R['version'] else ''}`\n\n" + table(R) + "\n")
    (out / "summary.md").write_text(md)
    print("\n" + md, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
