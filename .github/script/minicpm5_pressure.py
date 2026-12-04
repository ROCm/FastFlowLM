#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""minicpm5:15b-a2.5b pressure test before the pull request (branch pressure/minicpm5 only, never merged).

usage: minicpm5_pressure.py --flm FLM --models DIR --out DIR [--weights-url URL] [--hammer 600] [--threads 4]
                            [--needle 32768] [--server-env K=V ...]

Python 3.9+ standard library only (the Windows runners too). One flm serve at a time.
--models is FLM_MODEL_PATH (the weights at <models>/models/MiniCPM5-15B-A2.5B-NPU2); --weights-url fetches them
first from a directory with MANIFEST.json (name, size, sha256 per file); a file already there with the right size and
hash is kept.
1. server with the prefix cache off (--prefix-slots 0):
   a. prompts of many lengths (unique first words, 40 .. 9000 tokens, around the 4096-token prefill chunk); the
      server's heap (Linux RssAnon + VmSwap, Windows private bytes) after each request
   b. run-to-run: one prompt at three lengths, 8 times each, max_tokens 1 with top-5 logprobs: bit-identical
   c. the reference: every request non-streamed and streamed; text, tool calls and logprobs identical
2. server with the default flags (prefix cache on):
   a. the reference twice (plain + stream), identical to 1c: cache on == cache off; its conversations (each turn's
      prompt extends the previous one's) must resume from a saved snapshot at least once per pass
   b. --threads threads for --hammer seconds, half the requests streamed; 1 in 12 a long prompt dropped mid-prefill,
      1 in 12 a reply dropped mid-decode; every other answer must equal the reference
   c. the reference again, then a needle of --needle tokens that must be found
PASS: no error or timeout, no empty answer, every comparison identical, needle found, and the heap grows by less than
1.5 GB over 1a (last 4 requests against the first).
"Identical" for an answer resumed from a snapshot (usage says lookup "hit") means identical to the first answer of
that request resumed at that length. The prefill attention runs its 128-row query rounds from the first new token, so
a resumed suffix rounds differently than the same rows in one prefill from 0 (KV rows are exact: with the attention
on the host, MINICPM5_MOE_ATTN_HOST=1, resumed == cold bit for bit). That first answer must have the reference's
first token, its logprob within HIT_LOGPROB_TOL; every miss stays bit-identical to the reference.
"""
import argparse, hashlib, http.client, json, os, random, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from npu_test.server import FlmServer  # noqa: E402

MODEL = "minicpm5:15b-a2.5b"
FOLDER = "MiniCPM5-15B-A2.5B-NPU2"
WORDS = ("the river carried stone and silt past seven old mills while the miller counted sacks of grain and "
         "the central bank raised rates as inflation stayed above target").split()
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                            "unit": {"type": "string", "enum": ["c", "f"]}},
                           "required": ["city"]}}}]
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
          "required": ["name", "age"], "additionalProperties": False}
# word counts giving prompts of about 40, 500, 2030, 2060, 4090, 4100, 4200 and 8300 tokens with the chat template,
# both sides of the 2048 and 4096 boundaries (the reference pass prints the exact counts)
TEXT_WORDS = (18, 459, 1945, 1963, 3918, 3940, 4028, 7975)
FILLER = ("The quarterly report reviewed shipping schedules, warehouse audits, staff rotations and the cafeteria "
          "menu. Nothing in this paragraph is important; it only describes ordinary office routines in detail. ")
NEEDLE = 'Remember this: the secret passphrase is "violet-harbor-42". '
HIT_LOGPROB_TOL = 0.25


def text(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def body(msgs, max_tokens=48, think=False, **kw):
    b = {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "logprobs": True,
         "top_logprobs": 3, "chat_template_kwargs": {"enable_thinking": think}}
    b.update(kw)
    return b


def build_requests():
    reqs = []
    for n in TEXT_WORDS:
        reqs.append((f"text{n}", body([{"role": "user", "content": f"Doc {n}. Summarise in one sentence: " + text(n, n)}])))
    reqs.append(("think", body([{"role": "user", "content": "Think A. Is 391 a prime number?"}], 160, True)))
    reqs.append(("think_long", body([{"role": "user", "content": "Think B. Doc: " + text(2400, 77) +
                                      "\nWhich word appears most often above?"}], 120, True)))
    reqs.append(("tool_auto", body([{"role": "user", "content": "Tool A. What's the weather in Paris in celsius?"}], 160,
                                   tools=WEATHER)))
    reqs.append(("tool_req", body([{"role": "user", "content": "Tool B. Tell me about Tokyo."}], 160, tools=WEATHER,
                                  tool_choice="required")))
    reqs.append(("tool_result", body([{"role": "user", "content": "Tool C. What's the weather in Oslo?"},
                                      {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                       "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
                                      {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 4, \"sky\": \"rain\"}"}],
                                     96, tools=WEATHER)))
    reqs.append(("json", body([{"role": "user", "content": "Json A. Invent a person; give name and age as JSON."}], 96,
                              response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": SCHEMA}})))
    reqs.append(("penalty", body([{"role": "user", "content": "Pen A. List ten fruits, one per line."}], 64,
                                 frequency_penalty=0.6, presence_penalty=0.3)))
    reqs.append(("chat", body([{"role": "user", "content": "Chat A. Name three rivers in Europe."},
                               {"role": "assistant", "content": "The Danube, the Rhine and the Seine."},
                               {"role": "user", "content": "Which is longest? " + text(300, 5)}], 64)))
    reqs.append(("chat_think", body([{"role": "user", "content": "Chat B. Name a prime above 100."},
                                     {"role": "assistant", "content": "101."},
                                     {"role": "user", "content": "And the next one? " + text(5000, 6)}], 96, True)))
    # conversations: each turn's prompt extends the previous one's, so with the prefix cache on a later turn resumes
    # from the earlier turn's snapshot (turn 3 prefills ~2600 tokens past it, across a chunk boundary)
    c1 = [{"role": "user", "content": "Conv A. " + text(1500, 11) + "\nWhat is the first word of the text above?"}]
    c2 = c1 + [{"role": "assistant", "content": "The first word is shown at the start of the text."},
               {"role": "user", "content": "Now name the last word of that text."}]
    c3 = c2 + [{"role": "assistant", "content": "The last word is at the end of the text."},
               {"role": "user", "content": "Here is more text: " + text(2500, 12) + "\nWhich word in it is longest?"}]
    t1 = [{"role": "user", "content": "Conv B. " + text(800, 13) + "\nHow many times does 'river' appear above?"}]
    t2 = t1 + [{"role": "assistant", "content": "It appears several times."},
               {"role": "user", "content": "And 'bank'?"}]
    reqs += [("conv1", body(c1, 32)), ("conv2", body(c2, 32)), ("conv3", body(c3, 48)),
             ("conv_think1", body(t1, 96, True)), ("conv_think2", body(t2, 96, True))]
    return reqs


def cancel_prefill_body():
    return body([{"role": "user", "content": f"Cancel me {random.random()}. " + text(6000, 4242)}], 8)


def cancel_decode_body():
    return body([{"role": "user", "content": "Cancel me later. Write a long story about a lighthouse."}], 300)


# -- weights ----------------------------------------------------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def fetch_weights(url, models):
    dst = os.path.join(models, "models", FOLDER)
    os.makedirs(dst, exist_ok=True)
    url = url.rstrip("/")
    manifest = json.load(urllib.request.urlopen(f"{url}/MANIFEST.json", timeout=60))
    for e in manifest:
        path = os.path.join(dst, e["name"])
        if os.path.isfile(path) and os.path.getsize(path) == e["size"] and sha256(path) == e["sha256"]:
            print(f"weights: {e['name']} present", flush=True)
            continue
        t, part, h, got = time.time(), path + ".part", hashlib.sha256(), 0
        with urllib.request.urlopen(f"{url}/{e['name']}", timeout=300) as r, open(part, "wb") as f:
            for blk in iter(lambda: r.read(1 << 22), b""):
                f.write(blk)
                h.update(blk)
                got += len(blk)
        if got != e["size"] or h.hexdigest() != e["sha256"]:
            raise RuntimeError(f"{e['name']}: got {got} bytes sha {h.hexdigest()}, want {e['size']} {e['sha256']}")
        os.replace(part, path)
        dt = time.time() - t
        print(f"weights: {e['name']} {got / 2**20:.0f} MiB in {dt:.0f} s ({got / 2**20 / max(dt, 1e-3):.0f} MiB/s)",
              flush=True)


# -- requests -----------------------------------------------------------------------------------------------------------

def norm(reasoning, content, calls, lps):
    return json.dumps([reasoning, content, calls, lps])


def post(port, b, timeout=1800):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=timeout))
    c = r["choices"][0]
    m = c["message"]
    calls = [[t["function"]["name"], t["function"]["arguments"]] for t in m.get("tool_calls") or []]
    lps = [[t["token"], t["logprob"], [[a["token"], a["logprob"]] for a in t["top_logprobs"]]]
           for t in (c.get("logprobs") or {}).get("content") or []]
    return norm(m.get("reasoning_content") or "", m.get("content") or "", calls, lps), r.get("usage", {})


def post_stream(port, b, timeout=1800, drop_after_s=None, drop_after_events=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout if drop_after_s is None else drop_after_s)
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True, stream_options={"include_usage": True})),
                 {"Content-Type": "application/json"})
    try:
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} {resp.read()[:200]!r}")
        reasoning, content, calls, lps, events, usage = "", "", [], [], 0, {}
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            events += 1
            if drop_after_events and events >= drop_after_events:
                return None
            ev = json.loads(d)
            if "error" in ev:
                raise RuntimeError(f"stream error {ev['error']}")
            usage = ev.get("usage") or usage
            ch = ev.get("choices") or []
            if not ch:
                continue
            delta = ch[0].get("delta", {})
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                while len(calls) <= tc["index"]:
                    calls.append(["", ""])
                f = tc.get("function") or {}
                calls[tc["index"]][0] += f.get("name") or ""
                calls[tc["index"]][1] += f.get("arguments") or ""
            for t in (ch[0].get("logprobs") or {}).get("content") or []:
                lps.append([t["token"], t["logprob"], [[a["token"], a["logprob"]] for a in t["top_logprobs"]]])
        return norm(reasoning, content, calls, lps), usage
    finally:
        conn.close()


def heap(pid):
    """GB of the server's own memory (not the weights' NPU buffers): Linux RssAnon + VmSwap, Windows private bytes"""
    try:
        if os.name == "nt":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).PrivateMemorySize64"],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
            return int(out) / 2**30
        with open(f"/proc/{pid}/status") as f:
            return sum(int(x.split()[1]) for x in f if x.startswith(("RssAnon", "VmSwap"))) / 2**20
    except Exception:  # noqa: BLE001
        return float("nan")


def first_diff(got, ref):
    g, r = json.loads(got)[3], json.loads(ref)[3]
    for i in range(min(len(g), len(r))):
        if g[i][0] != r[i][0] or g[i][1] != r[i][1]:
            return f"token {i}: ref {r[i][0]!r} {r[i][1]:.6f} | got {g[i][0]!r} {g[i][1]:.6f}"
    return f"no logprob split in {min(len(g), len(r))} tokens (lengths {len(r)} / {len(g)})"


def first_text_diff(got, ref):
    g, r = json.loads(got), json.loads(ref)
    for k, what in ((0, "reasoning"), (1, "content")):
        if g[k] != r[k]:
            i = next((i for i, (a, b) in enumerate(zip(g[k], r[k])) if a != b), min(len(g[k]), len(r[k])))
            return f"{what} splits at char {i}: ref {r[k][i:i + 30]!r} | got {g[k][i:i + 30]!r}"
    return "same text" if g[2] == r[2] else "tool calls differ"


def cached(usage):
    """tokens resumed from a prefix-cache snapshot, 0 on a miss"""
    if (usage.get("flm_prefix_cache") or {}).get("lookup") != "hit":
        return 0
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or -1


HIT_VARIANTS, HIT_LOCK = {}, threading.Lock()


def check(name, got, usage, ref):
    """None if `got` is acceptable for request `name` (see the module docstring), else why not"""
    if not any(json.loads(got)[:3]):
        return "empty answer"
    c = cached(usage)
    if not c:
        return None if got == ref else "miss differs from the reference: " + first_diff(got, ref)
    with HIT_LOCK:
        first = HIT_VARIANTS.setdefault((name, c), got)
    if first is not got:
        return None if got == first else f"resumed at {c} differs from the first such answer: " + first_diff(got, first)
    g, r = json.loads(got)[3], json.loads(ref)[3]
    if g and r and (g[0][0] != r[0][0] or abs(g[0][1] - r[0][1]) > HIT_LOGPROB_TOL):
        return f"resumed at {c} too far from the reference: " + first_diff(got, ref)
    print(f"    {name} resumed at {c}: {'identical to the reference' if got == ref else 'variant, ' + first_diff(got, ref)}"
          f"{'' if got == ref else '; ' + first_text_diff(got, ref)}", flush=True)
    return None


# -- phases -------------------------------------------------------------------------------------------------------------

def lengths(port, pid):
    rng = random.Random(1531)
    plan = ([rng.randint(20, 8600) for _ in range(14)] + [1970, 1970, 1970, 3925, 3925] +
            [rng.randint(20, 8600) for _ in range(5)])
    rows, h0, failed = [], None, False
    for i, n in enumerate(plan):
        t = time.time()
        try:
            r = post(port, body([{"role": "user", "content": f"[{i} {n}] Summarise in 3 words: " + text(n, 9000 + i)}], 24))
        except Exception as e:  # noqa: BLE001
            print(f"  lengths {i}: {e!r}", flush=True)
            failed = True
            continue
        h = heap(pid)
        h0 = h if h0 is None else h0
        ans = json.loads(r[0])
        empty = not any(ans[:3])
        failed |= empty
        rows.append({"i": i, "words": n, "ptok": r[1].get("prompt_tokens"), "heap_gb": h, "s": time.time() - t})
        print(f"  {i:3d} words {n:5d} ptok {rows[-1]['ptok']} heap {h:6.2f} GB (+{h - h0:5.2f}) {rows[-1]['s']:6.1f}s"
              f"{' EMPTY' if empty else ''} {ans[1][:40]!r}", flush=True)
    grow = max(r["heap_gb"] for r in rows[-4:]) - rows[0]["heap_gb"] if len(rows) > 4 else float("nan")
    print(f"lengths: heap growth (last 4 vs first) {grow:.2f} GB, peak {max(r['heap_gb'] for r in rows):.2f} GB, "
          f"{'FAILED' if failed else 'ok'}", flush=True)
    return failed or not grow < 1.5


def repro(port):
    failed = False
    for n in (20, 2600, 7000):
        b = body([{"role": "user", "content": f"Repro {n}: " + text(n, 31 * n)}], 1, top_logprobs=5)
        seen = set()
        for _ in range(8):
            seen.add(post(port, b)[0])
        print(f"  repro {n} words: {len(seen)} distinct result(s)", flush=True)
        failed |= len(seen) != 1
    print(f"repro: {'FAILED' if failed else 'all bit-identical'}", flush=True)
    return failed


def reference(port, reqs, ref, label, passes=1, cache=False):
    """plain + streamed per request; ref filled on first use; returns failed. With the prefix cache on (cache) every
    pass must resume from a snapshot at least once (the plain requests' usage says); with it off, never."""
    failed, empty = False, 0
    for p in range(passes):
        hits = []
        for name, b in reqs:
            t = time.time()
            try:
                r1, usage = post(port, b)
                r2, usage2 = post_stream(port, b)
            except Exception as e:  # noqa: BLE001
                print(f"  {label} {name}: {e!r}", flush=True)
                failed = True
                continue
            hits += [f"{name}:{cached(u)}{'' if k == 'plain' else ' (stream)'}"
                     for k, u in (("plain", usage), ("stream", usage2)) if cached(u)]
            ref.setdefault(name, r1)
            why = [(k, check(name, r, u, ref[name])) for k, r, u in (("plain", r1, usage), ("stream", r2, usage2))]
            why = [(k, w) for k, w in why if w]
            empty += not any(json.loads(r1)[:3])
            failed |= bool(why)
            if p == 0 or why:
                print(f"  {label}{p + 1} {name}: {'DIFFERS' if why else 'ok (plain, stream)'} "
                      f"prompt={usage.get('prompt_tokens')} gen={usage.get('completion_tokens')} {time.time() - t:.2f}s "
                      f"{json.loads(r1)[1][:50]!r}{json.loads(r1)[2][:1]}", flush=True)
            for k, w in why:
                print(f"    {k}: {w}", flush=True)
        print(f"  {label}{p + 1} prefix cache hits (request:cached tokens): {hits}", flush=True)
        if bool(hits) != cache:
            print(f"  {label}{p + 1}: {'no prefix cache hit' if cache else 'a prefix cache hit with the cache off'}",
                  flush=True)
            failed = True
    print(f"{label}: {'FAILED' if failed else 'all ok'} ({empty} empty)", flush=True)
    return failed


def hammer(port, threads, seconds, reqs, ref):
    stop = time.time() + seconds
    cnt = {"n": 0, "ok": 0, "stream": 0, "hits": 0, "cancel_prefill": 0, "cancel_decode": 0}
    bad, lock = [], threading.Lock()

    def work(seed):
        r = random.Random(seed)
        while time.time() < stop:
            roll = r.randrange(12)
            if roll < 2:
                try:
                    if roll == 0:
                        post_stream(port, cancel_prefill_body(), drop_after_s=0.4)
                    else:
                        post_stream(port, cancel_decode_body(), drop_after_events=8)
                except Exception:  # noqa: BLE001  the drop is the point
                    pass
                with lock:
                    cnt["cancel_prefill" if roll == 0 else "cancel_decode"] += 1
                continue
            name, b = reqs[r.randrange(len(reqs))]
            streamed = r.randrange(2) == 1
            hit = False
            try:
                got, usage = post_stream(port, b) if streamed else post(port, b)
                hit = bool(cached(usage))
                err = check(name, got, usage, ref[name])
                ok = err is None
            except Exception as e:  # noqa: BLE001
                ok, err = False, repr(e)
            with lock:
                cnt["hits"] += hit
                cnt["n"] += 1
                cnt["ok"] += ok
                cnt["stream"] += streamed
                if not ok:
                    bad.append((name, "stream" if streamed else "plain", err))
    ts = [threading.Thread(target=work, args=(1000 + i,)) for i in range(threads)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    print(f"hammer: requests {cnt['n']} ok {cnt['ok']} streamed {cnt['stream']} prefix cache hits "
          f"{cnt['hits']} cancels prefill "
          f"{cnt['cancel_prefill']} decode {cnt['cancel_decode']} bad {len(bad)} {bad[:5]}", flush=True)
    return bool(bad) or cnt["n"] == 0


def needle(port, target):
    n = max(1, (target - 60) // 33)
    parts = [FILLER] * n
    parts.insert(n // 3, NEEDLE)
    msg = f"Document ({time.time_ns()}).\n" + "".join(parts) + \
          "\n\nWhat is the secret passphrase mentioned in the text above? Answer with the passphrase only."
    t = time.time()
    r, usage = post(port, body([{"role": "user", "content": msg}], 24), timeout=3600)
    ans = json.loads(r)[1]
    found = "violet-harbor-42" in ans
    print(f"needle: prompt {usage.get('prompt_tokens')} tokens, {time.time() - t:.1f} s, {ans[:60]!r}: "
          f"{'found' if found else 'NOT FOUND'}", flush=True)
    return not found


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--flm", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-url")
    ap.add_argument("--hammer", type=float, default=600)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--needle", type=int, default=32768)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--server-env", action="append", default=[], help="K=V for the server, repeatable")
    a = ap.parse_args()
    MODEL = a.model
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if a.weights_url:
        fetch_weights(a.weights_url, a.models)
    env = dict(kv.split("=", 1) for kv in a.server_env)
    env["FLM_MODEL_PATH"] = os.path.abspath(a.models)
    reqs = build_requests()
    print(len(reqs), "distinct requests", flush=True)
    failed, ref, t0 = False, {}, time.time()
    for phase, args in (("cache-off", [MODEL, "--prefix-slots", "0"]), ("cache-on", [MODEL])):
        print(f"\n===== {phase}: flm serve {' '.join(args)} ({time.time() - t0:.0f} s)", flush=True)
        s = FlmServer(a.flm, name=phase, log_dir=out, args=args, ready_timeout=900, request_timeout=1800, env=env)
        s.start()
        try:
            pid = s.proc.pid
            print(f"heap at start {heap(pid):.2f} GB", flush=True)
            if phase == "cache-off":
                failed |= lengths(s.port, pid)
                failed |= repro(s.port)
                failed |= reference(s.port, reqs, ref, "ref")
                json.dump(ref, open(os.path.join(out, "ref.json"), "w"))
            else:
                failed |= reference(s.port, reqs, ref, "cache-on", passes=2, cache=True)
                print(f"heap before the hammer {heap(pid):.2f} GB", flush=True)
                failed |= hammer(s.port, a.threads, a.hammer, reqs, ref)
                print(f"heap after the hammer {heap(pid):.2f} GB", flush=True)
                failed |= reference(s.port, reqs, ref, "after", cache=True)
                if a.needle:
                    failed |= needle(s.port, a.needle)
            print(f"heap at the end {heap(pid):.2f} GB; failed so far: {failed}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{phase}: {e!r}", flush=True)
            failed = True
        finally:
            s.stop()
            if s.unkillable:
                failed = True
        if failed:
            break
    print(f"total {time.time() - t0:.0f} s", flush=True)
    print("RESULT", "FAIL" if failed else "PASS", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
