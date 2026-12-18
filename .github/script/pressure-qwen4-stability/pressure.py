#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Chat-model pressure test for FastFlowLM, Python 3.9+ standard library only (Linux and the Windows CI runners).

usage: pressure.py --flm-bin FLM --model TAG [--switch-model TAG] [--out DIR] [--seconds 900] [--think]
                   [--image PNG/JPG] [--long-max 14000] [--golden golden.json --golden-key KEY] [--serve-args="..."]
                   [--skip-pull] [--port N]

1. flm pull TAG (and --switch-model), unless --skip-pull.
2. a reference: greedy GSM8K and code (plus a picture question with --image), non-streaming then streaming; the two
   must give the same text, the GSM8K answer must contain 72, the picture answer must not be empty. With --golden, each
   text must equal golden[KEY][name] (record it on the local NPU with --write-golden, per runtime/OS if they differ).
3. 4 threads for --seconds: t0 the reference prompts, plain or streamed, must equal the reference; t1 long prompts
   (1.9K to --long-max tokens, across the prefill chunk), multi-turn, sampled replies; t2 mid-prefill hang-ups (~2.1K
   tokens, dropped after 0.05-0.6 s) then a short request; t3 mid-decode hang-ups (5-40 streamed chunks) and, with
   --switch-model, every ~90 s one request to the other model and back. Fails on a changed greedy answer, an HTTP error
   other than 503 queue-full, a request over 300 s, or a dead server.
4. after the threads, the reference again: it must still match. Resident memory is logged once a minute.
Prints RESULT PASS / FAIL; exit 1 on FAIL.
"""
import argparse, base64, http.client, json, os, random, re, subprocess, sys, threading, time, urllib.error, urllib.request

GSM = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
       "did Natalia sell altogether in April and May?")
CODE = "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three tests."
SAMPLED = [GSM, CODE, "Write a JSON object describing a book with title, author, year and three tags.",
           "Explain in a short paragraph why the sky is blue.",
           "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
           "friends every day with four. She sells the remainder for $2 per egg. How much does she make every day?"]
WORDS = ("the river carried stone and silt past seven old mills while the miller counted sacks of grain and the "
         "central bank raised rates as inflation stayed above target").split()
TIMEOUT = 300
# server log lines of an NPU fault (a run that timed out and the host fallback it leads to, an XRT error, a crash);
# a client's hang-up and the streamed text are not
BAD = re.compile(r"did not (end|complete)|not completed|failed twice|on the host \(|destructed while|\[XRT\] ERROR|"
                 r"\*ERROR\*|SIGABRT|Aborted \(core|abort\(\)|terminate called|[Ss]egmentation fault|"
                 r"unhandled exception|npu_error")
BENIGN = re.compile(r"Client connection lost|ChatCompletionChunk|Usage: ")
# an NPU run that did not complete, which the engine recovered on the NPU (a retry, or new backends): counted, not a
# failure; the host taking over ("on the host (") still is one
RECOVERED = re.compile(r"not completed: running it again from a full switch|: making the NPU backends again")
A = None  # the parsed arguments


def text(n, seed):
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def user(content):
    return [{"role": "user", "content": content}]


def image_msg(path, question):
    ext = os.path.splitext(path)[1].lower().lstrip(".").replace("jpg", "jpeg")
    data = base64.b64encode(open(path, "rb").read()).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{data}"}},
                                         {"type": "text", "text": question}]}]


class Client:
    def __init__(self, port):
        self.port = port

    def body(self, msgs, n, model, greedy):
        b = {"model": model or A.model, "messages": msgs, "max_tokens": n, "think": A.think}
        if greedy:
            b.update(temperature=0, top_k=1)
        else:
            b.update(temperature=0.8, top_p=0.95, seed=random.randrange(1 << 30))
        return b

    def chat(self, msgs, n, model=None, greedy=True, stream=False):
        b = self.body(msgs, n, model, greedy)
        if not stream:
            q = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(b).encode(),
                                       {"Content-Type": "application/json"})
            m = json.load(urllib.request.urlopen(q, timeout=TIMEOUT))["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=TIMEOUT)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True)),
                         {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise urllib.error.HTTPError("", resp.status, resp.read()[:200].decode(errors="replace"), None, None)
            think, out = "", ""
            for line in resp:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                ch = json.loads(d)["choices"]
                if ch:
                    delta = ch[0].get("delta", {})
                    think += delta.get("reasoning_content") or ""
                    out += delta.get("content") or ""
            return think + "\n" + out
        finally:
            conn.close()

    def hangup(self, msgs, drop_after=None, chunks=None):
        """send a streamed request and drop it after drop_after seconds or after `chunks` lines"""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=drop_after or TIMEOUT)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(dict(self.body(msgs, 1000, None, True), stream=True)),
                         {"Content-Type": "application/json"})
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


def prompts():
    """name -> (messages, max_tokens, check); check(text) -> ok"""
    n = 1024 if A.think else 256
    p = {"gsm": (user(GSM), n, lambda t: "72" in t), "code": (user(CODE), n + 128, lambda t: t.strip() != "")}
    if A.image:
        p["image"] = (image_msg(A.image, "Describe this picture in two sentences."), 128, lambda t: t.strip() != "")
    return p


def reference(c, golden):
    ref, failed = {}, False
    for name, (msgs, n, check) in prompts().items():
        t = time.time()
        a, b = c.chat(msgs, n), c.chat(msgs, n, stream=True)
        ref[name] = a
        ok = a == b and check(a)
        why = "" if ok else "plain != stream" if a != b else "check failed"
        if ok and golden is not None and name in golden and golden[name] != a:
            ok, why = False, "differs from the golden"
        failed |= not ok
        print(f"  ref {name}: {'ok' if ok else 'BAD (' + why + ')'} {time.time() - t:.1f}s {a[-80:]!r}", flush=True)
    return ref, failed


def hammer(c, seconds, ref, pid):
    end = time.time() + seconds
    lock = threading.Lock()
    st = {"greedy": 0, "long": 0, "multiturn": 0, "sampled": 0, "prefill_cancel": 0, "decode_cancel": 0,
          "switch": 0, "busy": 0}
    errors = []
    ps = prompts()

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
        name = r.choice(sorted(ps))
        msgs, n, _ = ps[name]
        got = c.chat(msgs, n, stream=r.random() < 0.5)
        if got != ref[name]:
            with lock:
                errors.append(f"greedy {name} changed: {got[-120:]!r}")
        count("greedy")

    def t_long(r):
        k = r.random()
        if k < 0.5:
            n = r.randrange(1900, max(2000, A.long_max))
            c.chat(user(f"Doc {r.random()}. Summarise in two sentences: " + text(n, r.randrange(1 << 20))), 128)
            count("long")
        elif k < 0.75:
            c.chat([{"role": "user", "content": "Chat A. Name three rivers in Europe."},
                    {"role": "assistant", "content": "The Danube, the Rhine and the Seine."},
                    {"role": "user", "content": "Which is longest? " + text(300, 5)}], 96)
            count("multiturn")
        else:
            c.chat(user(r.choice(SAMPLED)), 160, greedy=False)
            count("sampled")

    def t_prefill(r):
        c.hangup(user(f"Cancel {r.random()}. " + text(2100, r.randrange(1 << 20))), drop_after=r.uniform(0.05, 0.6))
        count("prefill_cancel")
        c.chat(user("Say hello in five words."), 16)

    switch_at = [time.time() + 90]

    def t_decode(r):
        if A.switch_model and time.time() > switch_at[0]:
            switch_at[0] = time.time() + 90
            c.chat(user("Name a colour."), 16, model=A.switch_model)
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


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--flm-bin", required=True)
    ap.add_argument("--model", required=True, help="the tag under test")
    ap.add_argument("--switch-model", help="a second tag to switch to every ~90 s (same family, or a small one)")
    ap.add_argument("--out", default="pressure-out")
    ap.add_argument("--serve-args", default="", help='extra flm serve args, one string: --serve-args="--prefix-slots 0"')
    ap.add_argument("--seconds", type=float, default=900)
    ap.add_argument("--think", action="store_true", help="send think: true (default false)")
    ap.add_argument("--image", help="a picture for a greedy vision prompt (vision models)")
    ap.add_argument("--long-max", type=int, default=14000, help="longest t1 prompt in words (stay under the context)")
    ap.add_argument("--golden", help="golden.json: {key: {prompt name: text}}")
    ap.add_argument("--golden-key", default="npu")
    ap.add_argument("--write-golden", action="store_true", help="store this run's reference under --golden-key")
    ap.add_argument("--skip-pull", action="store_true")
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--port", type=int, help="server port (default: a free one)")
    A = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(here))  # .github/script, for npu_test
    from npu_test.server import FlmServer  # noqa: E402
    os.makedirs(A.out, exist_ok=True)
    failed = False
    if not A.skip_pull:
        for tag in filter(None, (A.model, A.switch_model)):
            t = time.time()
            p = subprocess.run([A.flm_bin, "pull", tag], capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
            open(os.path.join(A.out, f"pull-{tag.replace(':', '_')}.log"), "w", encoding="utf-8").write(p.stdout + p.stderr)
            print(f"flm pull {tag}: rc {p.returncode} {time.time() - t:.0f}s", flush=True)
            if p.returncode:
                print("RESULT FAIL (pull)", flush=True)
                return 1
    gold_all = json.load(open(A.golden, encoding="utf-8")) if A.golden and os.path.exists(A.golden) else {}
    golden = None if A.write_golden or not A.golden else gold_all.get(A.golden_key)
    if A.golden and not A.write_golden and golden is None:
        print(f"no '{A.golden_key}' in {A.golden}: texts are not compared with a golden", flush=True)
    s = FlmServer(A.flm_bin, name="pressure-" + A.model.replace(":", "_"), log_dir=A.out,
                  args=[A.model] + A.serve_args.split(), ready_timeout=A.ready_timeout, port=A.port)
    s.start()
    try:
        c, pid = Client(s.port), s.proc.pid if s.proc else None
        print(f"server {s.version}, memory at start {mem(pid)}", flush=True)
        ref, bad = reference(c, golden)
        failed |= bad
        json.dump(ref, open(os.path.join(A.out, "reference.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        if A.write_golden and not bad:
            gold_all[A.golden_key] = ref
            json.dump(gold_all, open(A.golden, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            print(f"golden '{A.golden_key}' -> {A.golden}", flush=True)
        if A.seconds > 0:
            print(f"== 4 threads, {A.seconds:.0f} s", flush=True)
            st, errors = hammer(c, A.seconds, ref, pid)
            print(f"counts {st}", flush=True)
            for e in errors[:20]:
                print(f"  ERROR {e}", flush=True)
            failed |= bool(errors) or st["greedy"] == 0
            print("== after the threads", flush=True)
            ref2, bad = reference(c, golden)
            failed |= bad or ref2 != ref
            if ref2 != ref:
                print("  reference CHANGED after the threads", flush=True)
        if not s.alive():
            failed = True
            print("server DIED", flush=True)
        print(f"server memory at the end {mem(pid)}", flush=True)
    finally:
        s.stop()
    log = s.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    recovered = [ln.strip() for ln in log if RECOVERED.search(ln)]
    faults = [ln.strip() for ln in log if BAD.search(ln) and not BENIGN.search(ln) and not RECOVERED.search(ln)]
    for ln in recovered[:20]:
        print(f"  server log (recovered): {ln[:240]}", flush=True)
    print(f"recovered NPU faults {sum(1 for ln in recovered if 'backends again' in ln)} rebuilds, "
          f"{sum(1 for ln in recovered if 'full switch' in ln)} retries", flush=True)
    for ln in faults[:20]:
        print(f"  server log: {ln[:240]}", flush=True)
    failed |= bool(faults)
    print("RESULT", "FAIL" if failed else "PASS", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
