#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Issue #1264 repro (branch pressure/issue1264-qwen3 only, never merged). Python standard library only.

usage: issue1264_repro.py --flm-bin FLM --out DIR [--n 200] [--model qwen3:1.7b]

One server. Arms, all with the issue's prompt template and request body:
  A   greedy, think false (temperature 0, top_k 1, seed 42, max_tokens 1024) on the first --n GSM8K test questions
      plus the issue's three prompts; counts finish_reason "length" and "####"-line repeats
  A2  the issue's three prompts again (must be identical to A)
  P1  A + presence_penalty 1.5 on every prompt A looped on plus 30 that stopped (score kept)
  P2  A + repetition_penalty 1.1 on the same set
  M   the issue's three prompts with top_logprobs 5: the margin at each "####" token
  T   the thinking-control table (no field, chat_template_kwargs.enable_thinking false, think false, think true)
"""
import argparse, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TMPL = ("Solve the problem. Reason step by step briefly, then give the final answer on the last line in the form "
        "\"#### <number>\".\n\nProblem: {q}")
ISSUE = [
    ("issue-carwash", "Tom gets 4 car washes a month.  If each car wash costs $15 how much does he pay in a year?", "720"),
    ("issue-cards", "A boy has 5 cards. His brother has 3 fewer cards than he has. How many cards do they have together?", "7"),
    ("issue-eggs", "Rose bought five dozens of eggs for $2.40 a dozen. She will sell it for $1 for 3 eggs. How much will "
                   "be Rose's profit?", "8"),
]
GSM_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
FINAL = re.compile(r"####\s*\$?(-?[\d,]*\.?\d+)")
MODEL = "qwen3:1.7b"


def questions(n):
    try:
        rows = [json.loads(l) for l in urllib.request.urlopen(GSM_URL, timeout=60).read().decode().splitlines() if l]
        print(f"GSM8K test set from {GSM_URL}: {len(rows)}", flush=True)
        return [(f"gsm{i}", r["question"], r["answer"].split("####")[-1].strip().replace(",", ""))
                for i, r in enumerate(rows[:n])]
    except Exception as e:  # noqa: BLE001
        print(f"GSM8K download failed ({e}); using the vendored first 100", flush=True)
        path = os.path.join(HERE, "devkit-bench", "data", "gsm8k_100.jsonl")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        return [(f"gsm{r['id']}", r["question"], str(r.get("answer", "")).split("####")[-1].strip().replace(",", ""))
                for r in rows[:n]]


def body(q, **extra):
    b = {"model": MODEL, "messages": [{"role": "user", "content": TMPL.format(q=q)}],
         "temperature": 0, "top_k": 1, "seed": 42, "max_tokens": 1024, "stream": False, "think": False}
    b.update(extra)
    return b


def post(port, b, timeout=900):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(q, timeout=timeout))
    c = r["choices"][0]
    m = c.get("message") or {}
    return {"finish": c.get("finish_reason"), "tokens": (r.get("usage") or {}).get("completion_tokens"),
            "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "logprobs": (c.get("logprobs") or {}).get("content"), "s": round(time.time() - t, 2)}


def looped(r):
    return r["finish"] == "length" and r["content"].count("####") >= 3


def answer(r):
    m = FINAL.findall(r["content"])
    return m[0].replace(",", "") if m else None


def correct(r, gold):
    a = answer(r)
    try:
        return a is not None and abs(float(a) - float(gold)) < 1e-6
    except ValueError:
        return False


def arm(port, name, items, out, **extra):
    res = {}
    with open(os.path.join(out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
        for i, (tag, q, gold) in enumerate(items):
            try:
                r = post(port, body(q, **extra))
            except Exception as e:  # noqa: BLE001
                r = {"error": str(e), "finish": None, "tokens": None, "content": "", "reasoning": ""}
            r.update(tag=tag, gold=gold, looped=looped(r), correct=correct(r, gold), hashes=r["content"].count("####"))
            r.pop("logprobs", None) if name != "M" else None
            res[tag] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or r["looped"] or "error" in r:
                print(f"  {name} {i + 1}/{len(items)} {tag}: finish {r['finish']} tokens {r['tokens']} "
                      f"#### {r['hashes']} correct {r['correct']} {r.get('s')} s{' ERROR ' + r['error'] if 'error' in r else ''}",
                      flush=True)
    n = len(res)
    s = {"n": n, "length": sum(r["finish"] == "length" for r in res.values()),
         "looped": sum(r["looped"] for r in res.values()), "correct": sum(r["correct"] for r in res.values()),
         "errors": sum("error" in r for r in res.values())}
    print(f"== {name}: {s}", flush=True)
    return res, s


def margins(r):
    """For each sampled '####' token after the first: chosen logprob and the best other candidate."""
    rows, seen = [], 0
    for t in r.get("logprobs") or []:
        if "####" in t["token"] or t["token"].strip() == "####":
            seen += 1
            alts = [(a["token"], a["logprob"]) for a in t.get("top_logprobs") or [] if a["token"] != t["token"]]
            rows.append({"n": seen, "lp": t["logprob"], "alt": alts[:2]})
    return rows


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--flm-bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--serve-args", default="--pmode performance")
    a = ap.parse_args()
    MODEL = a.model
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, HERE)
    from npu_test.server import FlmServer  # noqa: E402

    items = ISSUE + questions(a.n)
    summary = {"model": MODEL, "n": len(items)}
    s = FlmServer(a.flm_bin, name="issue1264", log_dir=out, args=[MODEL] + a.serve_args.split(), request_timeout=900)
    s.start()
    try:
        port = s.port
        A, summary["A"] = arm(port, "A", items, out)
        A2, summary["A2"] = arm(port, "A2", ISSUE, out)
        summary["A2_identical"] = all(A2[t]["content"] == A[t]["content"] for t, _, _ in ISSUE)
        loopers = [it for it in items if A[it[0]]["looped"]]
        stoppers = [it for it in items if not A[it[0]]["looped"]][:30]
        summary["A_looped_tags"] = [it[0] for it in loopers]
        sub = loopers + stoppers
        summary["sub_A_correct"] = sum(A[it[0]]["correct"] for it in sub)
        summary["sub_n"] = len(sub)
        _, summary["P1_presence1.5"] = arm(port, "P1", sub, out, presence_penalty=1.5)
        _, summary["P2_repetition1.1"] = arm(port, "P2", sub, out, repetition_penalty=1.1)
        M, _ = arm(port, "M", ISSUE, out, logprobs=True, top_logprobs=5)
        summary["M"] = {t: margins(r)[:8] for t, r in M.items()}
        T = {}
        q = ISSUE[0][1]
        for name, extra in (("none", {}), ("ctk_false", {"chat_template_kwargs": {"enable_thinking": False}}),
                            ("think_false", {"think": False}), ("none_again", {}), ("think_true", {"think": True})):
            b = body(q, **extra)
            b.pop("think", None) if "think" not in extra else None
            try:
                r = post(port, b)
                T[name] = {"reasoning_chars": len(r["reasoning"]), "tokens": r["tokens"], "finish": r["finish"]}
            except Exception as e:  # noqa: BLE001
                T[name] = {"error": str(e)}
        summary["T"] = T
    finally:
        s.stop()
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
