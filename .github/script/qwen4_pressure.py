#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""qwen4:35b-a3b pressure test (text + images), Python 3.9+ standard library only (runs on the Windows CI runners too).

usage: qwen4_pressure.py (--port PORT | --flm-bin FLM --out DIR [--serve-args="..."] [--ready-timeout 900])
                         [--seconds 300] [--threads 4]
                       [--ref-out ref.json] [--ref-in ref.json [--expect-identical]] [--model M] [--text-only]

1. a sequential reference: every request twice, non-streaming then streaming; the token ids/texts and their
   logprobs must be bit-identical between the two,
2. --threads threads send the requests in random order for --seconds (half of them streamed); every answer must
   equal the reference bit for bit, no error. One request in 12 is a long streamed prompt that the client drops
   after 0.4 s (mid-prefill cancel); it is not compared, but every later answer still has to match.
--ref-in compares the reference to an earlier run's (e.g. another OS or lib): it reports top-1 agreement only,
unless --expect-identical, which fails on any difference. --seconds 0 runs the reference pass only.
--model/--text-only run the text requests against another model (e.g. one sharing a kernel).
The prompts straddle the 2048-token prefill pass and the dense/sparse attention switch at 2051 tokens (16 ... 4700
tokens); every prompt starts with its own tag, so prefix-cache hits happen on exact repeats and on the two requests
that share a long system prompt.
"""
import argparse, base64, http.client, json, os, random, struct, sys, threading, time, urllib.request, zlib

MODEL = "qwen4:35b-a3b"  # --model sets it
WORDS = ("the river carried stone and silt past seven old mills while the miller counted sacks of grain and "
         "the central bank raised rates as inflation stayed above target").split()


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


def body(msgs, max_tokens=24):
    return {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": max_tokens, "logprobs": True,
            "top_logprobs": 3, "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}


def build_requests(text_only=False):
    reqs = []
    # about 1.07 tokens a word + 34 with the chat template (1870/1880/1890 words: ~2040/2050/2060 tokens, around the
    # 2048-token pass and the 2051-token sparse switch); the exact counts are printed by the reference pass
    for n in (16, 48, 150, 700, 1500, 1870, 1880, 1890, 2010, 2400, 3500, 4600):
        reqs.append((f"text{n}", body([{"role": "user", "content": f"Doc {n}. Summarise in one sentence: " + text(n, n)}])))
    sysp = "System notes. " + text(1500, 7)
    for q in ("Which mill is named first?", "How many sacks are counted?"):
        reqs.append((f"sys:{q[:9]}", body([{"role": "system", "content": sysp}, {"role": "user", "content": q}])))
    k = 0
    if text_only:
        return reqs
    for w, h in ((224, 224), (448, 448), (640, 480), (896, 672), (1344, 1008)):
        reqs.append((f"img{w}x{h}", body([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png(w, h, k)}},
            {"type": "text", "text": f"Image {k}. What shapes and colours are in this image?"}]}])))
        k += 1
    for m in (2, 3):
        reqs.append((f"img448x{m}", body([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": png(448, 448 - 28 * i, 10 + k + i)}} for i in range(m)] + [
            {"type": "text", "text": f"Set {m}. Compare these images."}]}])))
        k += m
    reqs.append(("img+text", body([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": png(448, 448, 99)}},
        {"type": "text", "text": "Notes: " + text(600, 99) + "\nDoes the image match the notes?"}]}])))
    reqs.append(("chat", body([{"role": "user", "content": "Chat A. Name three rivers in Europe."},
                               {"role": "assistant", "content": "The Danube, the Rhine and the Seine."},
                               {"role": "user", "content": "Which is longest? " + text(300, 5)}])))
    return reqs


def cancel_body():
    return body([{"role": "user", "content": "Cancel me. " + text(3000, 4242)}], 8)


def post(port, b, timeout=600):
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=timeout))
    c = r["choices"][0]
    return [(t["token"], t["logprob"], [(a["token"], a["logprob"]) for a in t["top_logprobs"]])
            for t in (c.get("logprobs") or {}).get("content") or []], c["message"]["content"], r.get("usage", {}).get("prompt_tokens")


def post_stream(port, b, timeout=600, drop_after=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout if drop_after is None else drop_after)
    conn.request("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True)), {"Content-Type": "application/json"})
    try:
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} {resp.read()[:200]!r}")
        toks, txt = [], ""
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                break
            ch = json.loads(d)["choices"]
            if not ch:
                continue
            txt += ch[0].get("delta", {}).get("content") or ""
            lp = ch[0].get("logprobs") or {}
            for t in lp.get("content") or []:
                toks.append((t["token"], t["logprob"], [(a["token"], a["logprob"]) for a in t["top_logprobs"]]))
        return toks, txt, None
    finally:
        conn.close()


def key(a):
    return json.dumps([a[0], a[1]])


def hammer(port, threads, seconds, reqs, ref):
    stop = time.time() + seconds
    cnt = {"n": 0, "ok": 0, "stream": 0, "cancel": 0}
    bad = []
    lock = threading.Lock()

    def work(seed):
        r = random.Random(seed)
        while time.time() < stop:
            if r.randrange(12) == 0:
                try:
                    post_stream(port, cancel_body(), drop_after=0.4)
                except Exception:  # noqa: BLE001  the drop is the point
                    pass
                with lock:
                    cnt["cancel"] += 1
                continue
            name, b = reqs[r.randrange(len(reqs))]
            streamed = r.randrange(2) == 1
            try:
                got = post_stream(port, b) if streamed else post(port, b)
                ok = key(got) == ref[name]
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


def run(port, a, reqs, pid=None):
    failed = False
    print(f"server memory at start {mem(pid)}", flush=True)
    ref, refs = {}, {}
    for name, b in reqs:
        t = time.time()
        r1 = post(port, b)
        r2 = post_stream(port, b)
        ref[name], refs[name] = key(r1), r1
        same = key(r1) == key(r2)
        failed |= not same or not (r1[0] or r1[1])
        print(f"  ref {name}: {'identical (plain, stream)' if same else 'DIFFERS between plain and stream'} "
              f"tok={r1[2]} {time.time() - t:.2f}s {r1[1][:60]!r}", flush=True)
    if a.ref_out:
        json.dump({k: [list(x) for x in v[0]] for k, v in refs.items()}, open(a.ref_out, "w"))
    if a.ref_in:
        other = json.load(open(a.ref_in))
        agree = total = 0
        for k, v in refs.items():
            o = other.get(k, [])
            for x, y in zip(v[0], o):
                total += 1
                agree += x[0] == y[0]
                if x[0] != y[0]:
                    break
            print(f"  vs ref-in {k}: {'identical' if json.dumps([list(x) for x in v[0]]) == json.dumps(o) else 'differs'}")
        same = sum(json.dumps([list(x) for x in v[0]]) == json.dumps(other.get(k, [])) for k, v in refs.items())
        print(f"ref-in top-1 agreement {agree}/{total} positions (up to the first divergence), "
              f"{same}/{len(refs)} requests identical", flush=True)
        if a.expect_identical and same != len(refs):
            failed = True
            print("  ref-in: NOT IDENTICAL (--expect-identical)", flush=True)
    if a.seconds <= 0:
        return failed
    print(f"server memory after the reference pass {mem(pid)}", flush=True)
    print(f"== {a.threads} threads, {a.seconds:.0f} s", flush=True)
    cnt, bad = hammer(port, a.threads, a.seconds, reqs, ref)
    print(f"requests {cnt['n']} identical {cnt['ok']} streamed {cnt['stream']} cancels {cnt['cancel']} "
          f"bad {len(bad)} {bad[:5]}", flush=True)
    failed |= bool(bad) or cnt["n"] == 0
    print(f"server memory after the hammer {mem(pid)}", flush=True)
    # after the cancels: one more sequential pass must still match
    for name, b in reqs:
        if key(post(port, b)) != ref[name]:
            failed = True
            print(f"  after-pass {name}: DIFFERENT", flush=True)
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
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--text-only", action="store_true")
    ap.add_argument("--tag", default="qwen4-pressure", help="server log name (--flm-bin)")
    ap.add_argument("--pid", type=int, help="the server's pid with --port, for its memory")
    ap.add_argument("--ready-timeout", type=float, default=900, help="seconds for flm serve to load (--flm-bin)")
    a = ap.parse_args()
    MODEL = a.model
    reqs = build_requests(a.text_only)
    print(len(reqs), "distinct requests", flush=True)
    if a.port:
        failed = run(a.port, a, reqs, a.pid)
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from npu_test.server import FlmServer  # noqa: E402
        os.makedirs(a.out, exist_ok=True)
        s = FlmServer(a.flm_bin, name=a.tag, log_dir=a.out, args=[MODEL] + a.serve_args.split(),
                      ready_timeout=a.ready_timeout)
        s.start()
        try:
            failed = run(s.port, a, reqs, s.proc.pid if s.proc else None)
        finally:
            s.stop()
    print("RESULT", "FAIL" if failed else "PASS", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
