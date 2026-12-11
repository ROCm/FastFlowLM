#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""qwen3.5-dflash2:4b pressure test (DFlash2 speculative decoding on qwen3.5:4b), Python 3.9+ standard library only
(runs on the Windows CI runners too).

usage: qwen35_dflash2_pressure.py --flm-bin FLM --out DIR [--serve-args="..."] [--seconds 600] [--tag NAME] [--speed]
                                  [--ref-out ref.json] [--ref-in ref.json]

1. --speed: decode tok/s (Ollama eval_count / eval_duration) of qwen3.5:4b and qwen3.5-dflash2:4b over the same greedy
   prompts, one request at a time; the server switches between the two tags. Then the prefill time of fresh ~1K-token
   prompts on the speculative tag (Ollama prompt_eval_duration, median of 5). Reported, not gated.
2. a reference: greedy GSM8K and code (think off), non-streaming then streaming; the two must give the same text and
   the GSM8K answer must contain 72. --ref-out saves it, --ref-in reports whether it equals an earlier run's (e.g.
   prefix cache off vs on; reported, not gated).
3. 4 threads for --seconds: t0 greedy GSM8K / code, plain or streamed, must equal the reference; t1 prompts of 200 ..
   14K tokens (below, across and above the 2048-token prefill pass), multi-turn, sampled replies; t2 mid-prefill
   hang-ups (~2.3K tokens, dropped after 0.05-0.6 s) then a short request; t3 mid-decode hang-ups (5-40 streamed
   chunks) and, every ~90 s, one request to qwen3.5:4b and back (a model switch). Fails on a changed greedy answer, an
   HTTP error other than 503 queue-full, a request over 300 s, or a dead server.
4. after the threads, the reference again: it must still match.
"""
import argparse, http.client, json, os, random, subprocess, sys, threading, time, urllib.error, urllib.request

TAG, PLAIN = "qwen3.5-dflash2:4b", "qwen3.5:4b"
GSM = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
       "did Natalia sell altogether in April and May?")
CODE = "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three tests."
SPEED = [GSM, CODE, "Write a JSON object describing a book with title, author, year and three tags.",
         "Explain in a short paragraph why the sky is blue.",
         "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
         "friends every day with four. She sells the remainder for $2 per egg. How much does she make every day?"]
WORDS = ("the river carried stone and silt past seven old mills while the miller counted sacks of grain and the "
         "central bank raised rates as inflation stayed above target").split()
TIMEOUT = 300


def text(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


class Client:
    def __init__(self, port):
        self.port = port

    def post(self, path, body, timeout=TIMEOUT):
        q = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(q, timeout=timeout))

    def chat(self, msgs, n, model=TAG, greedy=True, stream=False):
        b = {"model": model, "messages": msgs, "max_tokens": n, "think": False}
        if greedy:
            b.update(temperature=0, top_k=1)
        else:
            b.update(temperature=0.8, top_p=0.95, seed=random.randrange(1 << 30))
        if not stream:
            return self.post("/v1/chat/completions", b)["choices"][0]["message"].get("content") or ""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=TIMEOUT)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True)),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise urllib.error.HTTPError("", resp.status, resp.read()[:200].decode(errors="replace"), None, None)
            out = ""
            for line in resp:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                ch = json.loads(d)["choices"]
                if ch:
                    out += ch[0].get("delta", {}).get("content") or ""
            return out
        finally:
            conn.close()

    def hangup(self, msgs, drop_after=None, chunks=None):
        """send a streamed request and drop it after drop_after seconds or after `chunks` lines"""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=drop_after or TIMEOUT)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(
                {"model": TAG, "messages": msgs, "max_tokens": 1000, "temperature": 0, "top_k": 1, "stream": True,
                 "think": False}), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status == 503:
                return "busy"
            if resp.status != 200:
                raise urllib.error.HTTPError("", resp.status, "hang-up request", None, None)
            for _ in range(chunks or 0):
                resp.readline()
        except urllib.error.HTTPError:
            raise
        except OSError:  # the drop after drop_after seconds (a socket timeout) is the point
            pass
        finally:
            conn.close()
        return "ok"

    def ollama(self, model, prompt, n):
        return self.post("/api/chat", {"model": model, "messages": [{"role": "user", "content": prompt}],
                                       "stream": False, "think": False, "temperature": 0, "top_k": 1,
                                       "options": {"num_predict": n}})

    def speed(self, model, prompt, n=256):
        r = self.ollama(model, prompt, n)
        return r.get("eval_count", 0), r.get("eval_duration", 0) / 1e9


def user(content):
    return [{"role": "user", "content": content}]


def mem(pid):
    """the server's resident memory, best effort (Linux /proc, Windows tasklist)"""
    if not pid:
        return "?"
    try:
        if os.name == "nt":
            return subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                  text=True, timeout=30).stdout.strip().split('","')[-1].strip('"')
        return [x for x in open(f"/proc/{pid}/status") if x.startswith("VmRSS")][0].split(":")[1].strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


def reference(c):
    ref, failed = {}, False
    for name, prompt, n in (("gsm", GSM, 256), ("code", CODE, 384)):
        t = time.time()
        a, b = c.chat(user(prompt), n), c.chat(user(prompt), n, stream=True)
        ref[name] = a
        ok = a == b and (name != "gsm" or "72" in a) and a.strip() != ""
        failed |= not ok
        print(f"  ref {name}: {'ok' if ok else 'BAD (plain != stream, or no 72)'} {time.time() - t:.1f}s "
              f"{a[-80:]!r}", flush=True)
    return ref, failed


def hammer(c, seconds, ref, pid):
    end = time.time() + seconds
    lock = threading.Lock()
    st = {"greedy": 0, "long": 0, "multiturn": 0, "sampled": 0, "prefill_cancel": 0, "decode_cancel": 0,
          "switch": 0, "busy": 0}
    errors = []

    def count(k):
        with lock:
            st[k] += 1

    def guarded(fn):
        def run(seed):
            r = random.Random(seed)
            while time.time() < end and len(errors) < 20:
                t = time.time()
                try:
                    fn(r)
                except urllib.error.HTTPError as e:
                    if e.code == 503:
                        count("busy")
                        time.sleep(0.5)
                    else:
                        with lock:
                            errors.append(f"{fn.__name__}: HTTP {e.code} {e.msg}")
                except Exception as e:  # noqa: BLE001
                    with lock:
                        errors.append(f"{fn.__name__}: {e!r} after {time.time() - t:.0f}s")
        return run

    def t_greedy(r):
        name = r.choice(("gsm", "code"))
        got = c.chat(user(GSM if name == "gsm" else CODE), 256 if name == "gsm" else 384, stream=r.random() < 0.5)
        if got != ref[name]:
            with lock:
                errors.append(f"greedy {name} changed: {got[-120:]!r}")
        count("greedy")

    def t_long(r):
        k = r.random()
        if k < 0.5:
            n = r.randrange(180, 1900) if r.random() < 0.5 else r.randrange(1900, 13000)
            c.chat(user(f"Doc {r.random()}. Summarise in two sentences: " + text(n, r.randrange(1 << 20))), 128)
            count("long")
        elif k < 0.75:
            c.chat([{"role": "user", "content": "Chat A. Name three rivers in Europe."},
                    {"role": "assistant", "content": "The Danube, the Rhine and the Seine."},
                    {"role": "user", "content": "Which is longest? " + text(300, 5)}], 96)
            count("multiturn")
        else:
            c.chat(user(r.choice(SPEED)), 160, greedy=False)
            count("sampled")

    def t_prefill(r):
        c.hangup(user(f"Cancel {r.random()}. " + text(2100, r.randrange(1 << 20))), drop_after=r.uniform(0.05, 0.6))
        count("prefill_cancel")
        c.chat(user("Say hello in five words."), 16)

    switch_at = [time.time() + 90]

    def t_decode(r):
        if time.time() > switch_at[0]:
            switch_at[0] = time.time() + 90
            c.chat(user("Name a colour."), 16, model=PLAIN)
            count("switch")
            return
        c.hangup(user(CODE), chunks=r.randrange(5, 41))
        count("decode_cancel")

    ts = [threading.Thread(target=guarded(f), args=(100 + i,), daemon=True)
          for i, f in enumerate((t_greedy, t_long, t_prefill, t_decode))]
    [t.start() for t in ts]
    while any(t.is_alive() for t in ts):
        time.sleep(min(60, max(10, end - time.time() + 1)))
        print(f"  [{time.strftime('%H:%M:%S')}] {st} errors {len(errors)} rss {mem(pid)}", flush=True)
        if time.time() > end + 2 * TIMEOUT:
            errors.append("threads did not finish")
            break
    return st, errors


def speed(c):
    # the speculative tag before and after a switch to the plain one and back
    tot = {}
    for run, model in (("first", TAG), ("plain", PLAIN), ("after-switch", TAG)):
        c.speed(model, "Hi.", 8)  # load / warm up
        n = d = 0
        for p in SPEED:
            k, dt = c.speed(model, p)
            n, d = n + k, d + dt
            print(f"  speed {run:12s} {model} {k / dt if dt else 0:6.1f} tok/s  {p[:50]!r}", flush=True)
        tot[run] = n / d if d else 0
    base = tot["plain"] or 1
    print(f"speed: {PLAIN} {tot['plain']:.1f} tok/s; {TAG} {tot['first']:.1f} tok/s (x{tot['first'] / base:.2f}), "
          f"after a switch {tot['after-switch']:.1f} tok/s (x{tot['after-switch'] / base:.2f})", flush=True)
    # prefill: fresh ~1K-token prompts (a new seed each, no prefix-cache hit), the first one dropped (warm-up)
    ms = []
    for i in range(6):
        r = c.ollama(TAG, f"Prefill {i}. Summarise in one sentence: " + text(900, 7000 + i), 1)
        n, d = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0) / 1e6
        print(f"  prefill {n} tok {d:.1f} ms", flush=True)
        if i:
            ms.append((d, n))
    ms.sort()
    d, n = ms[len(ms) // 2]
    # 7.14 GFLOP a token at 50 TOPS
    print(f"prefill: median {d:.1f} ms for {n} tok, {n / d * 1000 if d else 0:.0f} tok/s, "
          f"{100 * n * 7.14e9 / 50e12 / (d / 1000) if d else 0:.1f}% of roof", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flm-bin", required=True)
    ap.add_argument("--out", default="pressure-out")
    ap.add_argument("--serve-args", default="", help='extra flm serve args, one string: --serve-args="--prefix-slots 0"')
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--tag", default="qwen35-dflash2-pressure", help="server log name")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--ref-out")
    ap.add_argument("--ref-in")
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--port", type=int, help="server port (default: npu_test's)")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from npu_test.server import FlmServer  # noqa: E402
    os.makedirs(a.out, exist_ok=True)
    s = FlmServer(a.flm_bin, name=a.tag, log_dir=a.out, args=[TAG] + a.serve_args.split(),
                  ready_timeout=a.ready_timeout, port=a.port)
    s.start()
    failed = False
    try:
        c, pid = Client(s.port), s.proc.pid if s.proc else None
        print(f"server memory at start {mem(pid)}", flush=True)
        if a.speed:
            speed(c)
        ref, bad = reference(c)
        failed |= bad
        if a.ref_out:
            json.dump(ref, open(a.ref_out, "w"))
        if a.ref_in:
            other = json.load(open(a.ref_in))
            print(f"  vs ref-in: {'identical' if other == ref else 'DIFFERS (reported, not gated)'}", flush=True)
        if a.seconds > 0:
            print(f"== 4 threads, {a.seconds:.0f} s", flush=True)
            st, errors = hammer(c, a.seconds, ref, pid)
            print(f"counts {st}", flush=True)
            for e in errors[:20]:
                print(f"  ERROR {e}", flush=True)
            failed |= bool(errors) or st["greedy"] == 0
            print("== after the threads", flush=True)
            ref2, bad = reference(c)
            failed |= bad or ref2 != ref
            if ref2 != ref:
                print("  reference CHANGED after the threads", flush=True)
        if not s.alive():
            failed = True
            print("server DIED", flush=True)
        print(f"server memory at the end {mem(pid)}", flush=True)
    finally:
        s.stop()
    print("RESULT", "FAIL" if failed else "PASS", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
