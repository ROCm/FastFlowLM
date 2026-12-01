#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""inkling-2 / inkling-2-dflash2 pressure test, Python 3.9+ standard library only (runs on the Windows CI runners too).

usage: inkling_pressure.py (--port PORT | --flm-bin FLM --out DIR [--serve-args="..."] [--server-env K=V ...])
                           [--seconds 300] [--threads 4]
                           [--ref-out ref.json] [--ref-in ref.json [--expect-identical]] [--model M]
                           [--switch-model OTHER --switch-cycles N]

1. a sequential reference, done twice: every request non-streamed then streamed; reasoning, content, tool calls and the
   content logprobs must be bit-identical between all four,
2. --threads threads send the requests in random order for --seconds (half of them streamed); every answer must equal
   the reference, no error. One request in 12 is a long streamed prompt dropped after 0.4 s (mid-prefill cancel) and one
   in 12 a streamed reply dropped after its 8th event (mid-decode cancel, in the middle of a speculative block); neither
   is compared, but every later answer still has to match,
3. a sequential after-pass that must still match,
4. --switch-model: N cycles of one request to OTHER (unloads this model, loads OTHER) and the whole list on this model
   again (reloads it); every answer must equal the reference.
--ref-in compares the reference to an earlier run's (e.g. the base tag, or speculation off); --expect-identical fails
on any difference. --seconds 0 runs the reference pass only.
The prompts straddle the 2048-token prefill window and 4096; every prompt starts with its own tag so prefix-cache hits
happen only on exact repeats. Tool-call ids are random per reply and are not compared.
"""
import argparse, base64, http.client, json, os, random, struct, sys, threading, time, urllib.request, zlib

MODEL = "inkling-2-dflash2:mini"
WORDS = ("the river carried stone and silt past seven old mills while the miller counted sacks of grain and "
         "the central bank raised rates as inflation stayed above target").split()
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                            "unit": {"type": "string", "enum": ["c", "f"]}},
                           "required": ["city"]}}}]
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
          "required": ["name", "age"], "additionalProperties": False}
# word counts that give prompts of 40, 150, 500, 1001, 2040, 2047, 2049, 2100, 4089, 4096, 4100 tokens with the chat
# template (the reference pass prints the exact counts)
TEXT_WORDS = (15, 106, 390, 834, 1703, 1698, 1692, 1759, 3414, 3433, 3425)


def png(w, h, seed):
    r = random.Random(seed)
    cx, cy, rad = r.randrange(w), r.randrange(h), r.randrange(min(w, h) // 8, min(w, h) // 2)
    c1, c2 = bytes(r.randrange(256) for _ in range(3)), bytes(r.randrange(256) for _ in range(3))
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            row += c2 if (x - cx) ** 2 + (y - cy) ** 2 < rad * rad else bytes((c1[0] * x // w, c1[1] * y // h, c1[2]))
        rows.append(bytes(row))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 1)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def text(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def body(msgs, max_tokens=48, effort="none", **kw):
    b = {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "logprobs": True,
         "top_logprobs": 3, "reasoning_effort": effort}
    b.update(kw)
    return b


def build_requests():
    reqs = []
    for n in TEXT_WORDS:
        reqs.append((f"text{n}", body([{"role": "user", "content": f"Doc {n}. Summarise in one sentence: " + text(n, n)}])))
    # thinking: speculation runs inside the reasoning too
    reqs.append(("think", body([{"role": "user", "content": "Think A. Is 391 a prime number?"}], 160, "low")))
    reqs.append(("think_long", body([{"role": "user", "content": "Think B. Doc: " + text(2000, 77) +
                                     "\nWhich word appears most often above?"}], 120, "low")))
    reqs.append(("tool_auto", body([{"role": "user", "content": "Tool A. What's the weather in Paris in celsius?"}], 160, "low",
                                   tools=WEATHER)))
    reqs.append(("tool_req", body([{"role": "user", "content": "Tool B. Tell me about Tokyo."}], 160, "low", tools=WEATHER,
                                  tool_choice="required")))
    reqs.append(("tool_result", body([{"role": "user", "content": "Tool C. What's the weather in Oslo?"},
                                      {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                       "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
                                      {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 4, \"sky\": \"rain\"}"}],
                                     96, "none", tools=WEATHER)))
    reqs.append(("json", body([{"role": "user", "content": "Json A. Invent a person; give name and age as JSON."}], 96, "none",
                              response_format={"type": "json_schema", "json_schema": {"name": "p", "schema": SCHEMA}})))
    reqs.append(("penalty", body([{"role": "user", "content": "Pen A. List ten fruits, one per line."}], 64, "none",
                                 frequency_penalty=0.6, presence_penalty=0.3)))
    k = 0
    for w, h in ((224, 224), (448, 448), (640, 480)):
        reqs.append((f"img{w}x{h}", body([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png(w, h, k)}},
            {"type": "text", "text": f"Image {k}. What shapes and colours are in this image?"}]}])))
        k += 1
    reqs.append(("img+text", body([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": png(448, 448, 99)}},
        {"type": "text", "text": "Notes: " + text(1900, 99) + "\nDoes the image match the notes?"}]}])))
    reqs.append(("chat", body([{"role": "user", "content": "Chat A. Name three rivers in Europe."},
                               {"role": "assistant", "content": "The Danube, the Rhine and the Seine."},
                               {"role": "user", "content": "Which is longest? " + text(300, 5)}], 64, "low")))
    return reqs


def cancel_prefill_body():
    return body([{"role": "user", "content": "Cancel me. " + text(4000, 4242)}], 8)


def cancel_decode_body():
    return body([{"role": "user", "content": "Cancel me later. Write a long story about a lighthouse."}], 300, "low")


def norm(msg_reasoning, msg_content, calls, lps):
    return json.dumps([msg_reasoning, msg_content, calls, lps])


def post(port, b, timeout=900):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=timeout))
    c = r["choices"][0]
    m = c["message"]
    calls = [[t["function"]["name"], t["function"]["arguments"]] for t in m.get("tool_calls") or []]
    lps = [[t["token"], t["logprob"], [[a["token"], a["logprob"]] for a in t["top_logprobs"]]]
           for t in (c.get("logprobs") or {}).get("content") or []]
    return norm(m.get("reasoning_content") or "", m.get("content") or "", calls, lps), r.get("usage", {})


def post_stream(port, b, timeout=900, drop_after_s=None, drop_after_events=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout if drop_after_s is None else drop_after_s)
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True)), {"Content-Type": "application/json"})
    try:
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} {resp.read()[:200]!r}")
        reasoning, content, calls, lps, events = "", "", [], [], 0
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
        return norm(reasoning, content, calls, lps), {}
    finally:
        conn.close()


def mem(pid):
    """the server's resident memory, best effort (Linux /proc, Windows tasklist)"""
    if not pid:
        return "?"
    try:
        if os.name == "nt":
            import subprocess
            return subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                  text=True, timeout=30).stdout.strip().split('","')[-1].strip('"')
        return [x for x in open(f"/proc/{pid}/status") if x.startswith("VmRSS")][0].split(":")[1].strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


def hammer(port, threads, seconds, reqs, ref):
    stop = time.time() + seconds
    cnt = {"n": 0, "ok": 0, "stream": 0, "cancel_prefill": 0, "cancel_decode": 0}
    bad = []
    lock = threading.Lock()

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
            try:
                got = (post_stream(port, b) if streamed else post(port, b))[0]
                ok = got == ref[name]
                err = None if ok else "different answer"
            except Exception as e:  # noqa: BLE001
                ok, err = False, repr(e)
            with lock:
                cnt["n"] += 1
                cnt["ok"] += ok
                cnt["stream"] += streamed
                if not ok:
                    bad.append((name, "stream" if streamed else "plain", err))
    ts = [threading.Thread(target=work, args=(1000 + i,)) for i in range(threads)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return cnt, bad


def seq_pass(port, reqs, ref, label, tolerate=False):
    failed = False
    for name, b in reqs:
        try:
            got = post(port, b)[0]
        except Exception as e:  # noqa: BLE001
            got = repr(e)
            failed = True
        if got != ref[name]:
            failed |= not tolerate
            print(f"  {label} {name}: DIFFERENT", flush=True)
    print(f"{label}: {'all identical' if not failed else 'FAILED'}", flush=True)
    return failed


def first_diff(got, ref):
    """where two answers' logprob streams split: index, ref's top 3 there, got's top 3 there"""
    g, r = json.loads(got)[3], json.loads(ref)[3]
    for i in range(min(len(g), len(r))):
        if g[i][0] != r[i][0] or g[i][1] != r[i][1]:
            return f"token {i}: ref {r[i][0]!r} {r[i][1]:.6f} top {r[i][2]} | got {g[i][0]!r} {g[i][1]:.6f} top {g[i][2]}"
    return f"no logprob split in {min(len(g), len(r))} tokens (lengths {len(r)} / {len(g)})"


def run(port, a, reqs, pid=None):
    failed = False
    print(f"server memory at start {mem(pid)}", flush=True)
    ref = {}
    dump = {}
    empty = []
    for rnd in range(1, a.passes + 1):
        for name, b in reqs:
            t = time.time()
            r1, usage = post(port, b)
            r2 = post_stream(port, b)[0]
            dump.setdefault(rnd, {})[name] = [r1, r2]
            for kind, r in (("plain", r1), ("stream", r2)):
                if not any(json.loads(r)[:3]):
                    empty.append((rnd, name, kind))
                    print(f"  EMPTY pass {rnd} {name} {kind} at {time.strftime('%H:%M:%S')}", flush=True)
            if rnd == 1:
                ref[name] = r1
            same = r1 == r2 == ref[name]
            nonempty = any(json.loads(r1)[:3])
            failed |= (not same and not a.tolerate) or not nonempty
            if rnd == 1 or not same:
                print(f"  ref{rnd} {name}: {'identical (plain, stream)' if same else 'DIFFERS'} "
                      f"prompt={usage.get('prompt_tokens')} gen={usage.get('completion_tokens')} {time.time() - t:.2f}s "
                      f"{json.loads(r1)[1][:50]!r}", flush=True)
            if not same:
                print(f"    plain vs pass 1: {first_diff(r1, ref[name])}", flush=True)
                print(f"    stream vs pass 1: {first_diff(r2, ref[name])}", flush=True)
                print(f"    plain vs stream: {'identical' if r1 == r2 else first_diff(r2, r1)}", flush=True)
        print(f"reference pass {rnd} done (failed so far: {failed})", flush=True)
        if a.dump:
            json.dump(dump, open(a.dump, "w"))
    print(f"empty answers: {len(empty)} of {2 * a.passes * len(reqs)} {empty}", flush=True)
    failed |= bool(empty)
    if a.ref_out:
        json.dump(ref, open(a.ref_out, "w"))
    if a.ref_in:
        other = json.load(open(a.ref_in))
        same = 0
        for k, v in ref.items():
            eq = other.get(k) == v
            same += eq
            if not eq:
                x, y = json.loads(v), json.loads(other.get(k, json.dumps(["", "", [], []])))
                f = next(i for i in range(4) if x[i] != y[i])
                print(f"  vs ref-in {k}: differs in {['reasoning', 'content', 'tool_calls', 'logprobs'][f]}", flush=True)
                print(f"    {first_diff(v, other[k])}" if k in other else "", flush=True)
        print(f"ref-in: {same}/{len(ref)} requests identical", flush=True)
        if a.expect_identical and same != len(ref):
            failed = True
            print("  ref-in: NOT IDENTICAL (--expect-identical)", flush=True)
    if a.seconds > 0:
        print(f"server memory after the reference pass {mem(pid)}", flush=True)
        print(f"== {a.threads} threads, {a.seconds:.0f} s", flush=True)
        cnt, bad = hammer(port, a.threads, a.seconds, reqs, ref)
        print(f"requests {cnt['n']} identical {cnt['ok']} streamed {cnt['stream']} cancels prefill {cnt['cancel_prefill']} "
              f"decode {cnt['cancel_decode']} bad {len(bad)} {bad[:5]}", flush=True)
        hard = [x for x in bad if not a.tolerate or x[2] != "different answer"]
        print(f"hammer: {len(bad) - len(hard)} different answers, {len(hard)} errors {hard[:5]}", flush=True)
        failed |= bool(hard) or cnt["n"] == 0
        print(f"server memory after the hammer {mem(pid)}", flush=True)
        failed |= seq_pass(port, reqs, ref, "after-pass", a.tolerate)
    for c in range(a.switch_cycles if a.switch_model else 0):
        try:
            post(port, dict(body([{"role": "user", "content": f"Switch {c}. Say hi."}], 8), model=a.switch_model))
        except Exception as e:  # noqa: BLE001
            failed = True
            print(f"  switch {c} to {a.switch_model}: {e!r}", flush=True)
        failed |= seq_pass(port, reqs, ref, f"switch cycle {c} (back from {a.switch_model})")
    print(f"server memory at the end {mem(pid)}", flush=True)
    return failed


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int)
    ap.add_argument("--flm-bin")
    ap.add_argument("--out", default="pressure-out")
    ap.add_argument("--serve-args", default="", help='extra flm serve args, one string: --serve-args="--prefix-slots 0"')
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ref-out")
    ap.add_argument("--ref-in")
    ap.add_argument("--expect-identical", action="store_true")
    ap.add_argument("--tolerate", action="store_true",
                    help="different answers are reported, not failures (empty answers and errors still fail)")
    ap.add_argument("--passes", type=int, default=2, help="reference passes (plain + stream each)")
    ap.add_argument("--dump", help="every pass's answers, JSON {pass: {name: [plain, stream]}}")
    ap.add_argument("--only", help="comma list of request names to keep")
    ap.add_argument("--gen", type=int, default=0, help="max_tokens of every request (0: each request's own)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--switch-model")
    ap.add_argument("--switch-cycles", type=int, default=3)
    ap.add_argument("--server-env", action="append", default=[], help="K=V for the server (--flm-bin), repeatable")
    ap.add_argument("--tag", default="inkling-pressure", help="server log name (--flm-bin)")
    ap.add_argument("--pid", type=int, help="the server's pid with --port, for its memory")
    a = ap.parse_args()
    MODEL = a.model
    reqs = build_requests()
    if a.only:
        keep = a.only.split(",")
        reqs = [r for r in reqs if r[0] in keep]
    if a.gen:
        for _, b in reqs:
            b["max_tokens"] = a.gen
    print(len(reqs), "distinct requests", flush=True)
    if a.port:
        if not a.pid and os.environ.get("FLM_PID_FILE"):   # a server started by a wrapper script
            time.sleep(5)
            a.pid = int(open(os.environ["FLM_PID_FILE"]).read().strip() or 0)
        failed = run(a.port, a, reqs, a.pid)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from npu_test.server import FlmServer  # noqa: E402
        os.makedirs(a.out, exist_ok=True)
        s = FlmServer(a.flm_bin, name=a.tag, log_dir=a.out, args=[MODEL] + a.serve_args.split(), ready_timeout=900,
                      request_timeout=900, env=dict(kv.split("=", 1) for kv in a.server_env))
        s.start()
        try:
            failed = run(s.port, a, reqs, s.proc.pid if s.proc else None)
        finally:
            s.stop()
    print("RESULT", "FAIL" if failed else "PASS", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
