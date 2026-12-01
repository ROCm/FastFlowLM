#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""#1214 A/B on one NPU runner (branch pressure/inkling2-act-pool only, never merged).

usage: inkling_mem_ab_ci.py --pkg DIR --main-lib FILE --fix-lib FILE --model TAG --out DIR [--hammer S]

DIR is an unpacked package (flm or flm.exe at its top); its inkling2_npu engine is replaced by main's, then the fix's.
Each arm, one server at a time:
  1. prompts of many lengths (unique prefixes, prefix cache off), repeats of one length, two chunked long prompts, more
     random ones; the server's heap (Linux RssAnon + VmSwap, Windows private bytes) after each request, answers kept
  2. inkling_pressure.py's reference (one pass, plain + stream); the fix's must be identical to main's, then a hammer
The fix passes when its answers equal main's (spec tags: reported only), its heap grows by less than 1.5 GB over the
run, and main's grows more.
"""
import argparse, glob, json, os, random, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from npu_test.server import FlmServer  # noqa: E402

EXE = "flm.exe" if os.name == "nt" else "flm"
LIB = "inkling2_npu.dll" if os.name == "nt" else "libinkling2_npu.so"


def heap(pid):
    if os.name == "nt":
        out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).PrivateMemorySize64"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return int(out) / 2**30
    with open(f"/proc/{pid}/status") as f:
        return sum(int(l.split()[1]) for l in f if l.startswith(("RssAnon", "VmSwap"))) / 2**20


def post(port, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=1800).read())


def lengths(port, pid, model):
    words = "sensor quote delivery check report material customer project".split()
    rng = random.Random(1214)
    plan = ([("rand", rng.randint(800, 3000)) for _ in range(16)] + [("rep", 1500)] * 3 + [("long", 7000), ("long", 9000)] +
            [("rand", rng.randint(800, 3000)) for _ in range(4)])
    rows, h0 = [], None
    for i, (kind, n) in enumerate(plan):
        text = f"[{i}] " + " ".join(rng.choice(words) for _ in range(n))
        if kind == "rep":
            text = "[rep] " + " ".join(words[j % 8] for j in range(n))
        t = time.time()
        r = post(port, {"model": model, "reasoning_effort": "none", "max_tokens": 40, "temperature": 0,
                        "messages": [{"role": "user", "content": "Summarize in 3 words: " + text}]})
        dt = time.time() - t
        h = heap(pid)
        h0 = h if h0 is None else h0
        m = r["choices"][0]["message"]
        ans = [m.get("reasoning_content"), m.get("content")]
        rows.append({"i": i, "kind": kind, "words": n, "heap_gb": h, "s": dt, "ptok": r.get("usage", {}).get("prompt_tokens"),
                     "answer": ans})
        print(f"{i:3d} {kind:4s} words {n:5d} ptok {rows[-1]['ptok']} heap {h:6.2f} GB (+{h - h0:5.2f}) {dt:6.1f}s",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--main-lib", required=True)
    ap.add_argument("--fix-lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hammer", type=float, default=180)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    # speculative decoding is not bit-reproducible run to run on every runner (main's engine too): its answers are
    # compared and reported, only empty answers and errors fail
    spec = "dflash" in a.model
    flm = os.path.join(os.path.abspath(a.pkg), EXE)
    libs = glob.glob(os.path.join(os.path.abspath(a.pkg), "**", LIB), recursive=True)
    print("engine in the package:", libs, flush=True)
    if len(libs) != 1:
        print("RESULT FAIL")
        return 1
    print(f"\n===== pull {a.model}", flush=True)
    if subprocess.run([flm, "pull", a.model], timeout=3600).returncode:
        print("RESULT FAIL")
        return 1
    res, ok = {}, True
    for arm, lib in (("main", a.main_lib), ("fix", a.fix_lib)):
        shutil.copyfile(lib, libs[0])
        print(f"\n===== {arm}: {lib} -> {libs[0]}", flush=True)
        s = FlmServer(flm, name=f"lengths-{arm}", log_dir=out, args=[a.model, "--prefix-slots", "0"], ready_timeout=900,
                      request_timeout=1800)
        s.start()
        try:
            res[arm] = lengths(s.port, s.proc.pid, a.model)
        except Exception as e:  # noqa: BLE001
            print(f"{arm} lengths failed: {e!r}", flush=True)
            ok = False
        finally:
            s.stop()
        if not ok:
            break
        json.dump(res[arm], open(os.path.join(out, f"lengths_{arm}.json"), "w"), indent=1)
        ref = os.path.join(out, "ref.json")
        cmd = [sys.executable, os.path.join(HERE, "inkling_pressure.py"), "--flm-bin", flm, "--out", out, "--tag",
               f"press-{arm}", "--model", a.model, "--passes", "1"]
        cmd += (["--seconds", "0", "--ref-out", ref] if arm == "main" else
                ["--seconds", str(a.hammer), "--threads", "4", "--ref-in", ref] + ([] if spec else ["--expect-identical"]))
        cmd += ["--tolerate"] if spec else []
        print(f"\n===== {arm} pressure\n$ {' '.join(cmd)}", flush=True)
        try:
            rc = subprocess.run(cmd, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        print(f"===== {arm} pressure: rc {rc}", flush=True)
        ok = ok and rc == 0
        if not ok:
            break
    if ok:
        grow = {k: max(r["heap_gb"] for r in v[-4:]) - v[0]["heap_gb"] for k, v in res.items()}
        diff = sum(x["answer"] != y["answer"] for x, y in zip(res["main"], res["fix"]))
        empty = sum(not any(r["answer"]) for v in res.values() for r in v)
        t = {k: sum(r["s"] for r in v) for k, v in res.items()}
        print(f"\n===== heap growth (last 4 vs first) main {grow['main']:.2f} GB, fix {grow['fix']:.2f} GB; "
              f"peak main {max(r['heap_gb'] for r in res['main']):.2f}, fix {max(r['heap_gb'] for r in res['fix']):.2f}; "
              f"answers: {diff} of {len(res['fix'])} differ, {empty} empty; time main {t['main']:.0f} s, fix {t['fix']:.0f} s",
              flush=True)
        ok = (spec or diff == 0) and empty == 0 and grow["fix"] < 1.5 and grow["main"] > grow["fix"]
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
