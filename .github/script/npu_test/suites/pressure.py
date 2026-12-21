"""Pressure: one model hammered by four clients for 5 to 10 minutes, with a
short performance reading, so a model or perf pull request needs no separate
pressure run.

Per model (plan.py Plan.pressure: on a pull request the chat models its Test
models line names or it adds, at most PRESSURE_MAX_MODELS; nightly a few fixed
ones), on one server with the default settings:

  reference        greedy prompts (GSM8K, code, with think on when the model
                   has a switch, a picture for a vision model), each plain and
                   streamed: the two must give the same text, and the GSM8K
                   answer must contain 72. The texts are the job's answers,
                   which merge_reports.py compares between Windows and Linux.
  perf             three short prompts (TTFT, decode tok/s) and three ~2K-token
                   prompts no cache holds (prefill tok/s), the medians, as the
                   server reports them. Never fails: merge_reports.py warns when
                   Windows and Linux on the same machine kind and runtime differ
                   by more than PERF_GAP.
  hammer           four threads until each kind of request reaches MIN_COUNTS,
                   at least MIN_SECONDS (time-dependent faults: an HRX semaphore
                   fault came after 1.7 to 10 minutes), at most MAX_SECONDS: the
                   short greedy prompts (must match the reference); long prompts
                   at three lengths up to near the context, a multi-turn and a
                   sampled one; prefill hang-ups (dropped after 0.05-0.6 s) then
                   a short request; decode hang-ups (after 5-40 chunks), and a
                   switch to a small model (PRESSURE_PARTNERS) and back. Fails on
                   a changed greedy answer, an HTTP error other than 503 (queue
                   full), a request over REQUEST_SECONDS, a dead server, a kind
                   still at 0, server memory growth over RSS_MAX_GROWTH_GB or the
                   machine under MIN_FREE_GB free (the threads stop at once: a
                   leak must not take a shared runner down). A kind below its
                   minimum but above 0 warns.
  reference-after  the reference again: it must not have changed.

It runs in the chat part of the portable test jobs (run.py with_pressure), on
Linux and Windows, XRT and HRX; by hand: run.py --suites pressure.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
import random
import statistics
import subprocess
import threading
import time

from ..client import HttpError
from ..harness import WARN, Result, ServerGone, expect, warn
from ..server import ServerError

NAME = "pressure"
DESCRIPTION = "4 clients for 5-10 min per Test models model: answers stable, no leak, a light perf reading"

GREEDY = {"temperature": 0, "top_k": 1, "top_p": 1.0}
SAMPLED = {"temperature": 0.8, "top_p": 0.95}

GSM = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
       "did Natalia sell altogether in April and May?")
CODE = "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three tests."
OTHER = ["Write a JSON object describing a book with title, author, year and three tags.",
         "Explain in a short paragraph why the sky is blue.",
         "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
         "friends every day with four. She sells the remainder for $2 per egg. How much does she make every day?"]
WORDS = ("the river carried stone and silt past seven old mills while the miller counted sacks of grain and the "
         "central bank raised rates as inflation stayed above target").split()
PHOTO = "test_image1.jpg"

ANSWER_TOKENS = 256
THINK_TOKENS = 384
IMAGE_TOKENS = 128
# Counts per kind of request, about what a 900 s run reached on a 9B model,
# less the repeats that found nothing new.
MIN_COUNTS = {"greedy": 8, "long": 3, "multiturn": 2, "sampled": 2, "prefill_cancel": 8, "decode_cancel": 8,
              "switch": 2}
MIN_SECONDS = 300
MAX_SECONDS = 600
REQUEST_SECONDS = 300
RSS_MAX_GROWTH_GB = 4.0   # normal KV and cache growth is about 2 GB
MIN_FREE_GB = 2.0
# Long prompts in words (about 1.1 tokens each), the longest well inside the context.
LONG_WORDS = (1900, 7000, 14000)
CONTEXT_SHARE = 0.6
PREFILL_WORDS = 1700      # about 2K tokens
PERF_RUNS = 3
# Windows vs Linux, same model, runtime and machine kind (merge_reports.py).
PERF_GAP = 0.25


def run(ctx) -> None:
    models = ctx.plan.pressure()
    for model_id in ctx.plan.pressure_left_out():
        ctx.record(Result(NAME, "not-hammered", WARN, model_id,
                          f"at most {len(models)} models a job: name it first on the Test models line, "
                          f"or run the suite by hand"))
    if not models:
        return
    try:
        with ctx.server(NAME) as server:
            for index, model_id in enumerate(models):
                try:
                    _model_cases(ctx, server, ctx.plan.model(model_id), ctx.plan.pressure_partner(model_id))
                except ServerGone as exc:
                    ctx.not_attempted(NAME, models[index + 1:], str(exc))
                    raise
    except ServerError as exc:
        ctx.not_attempted(NAME, models, f"server did not start: {exc}")
        raise


def text_of(reply) -> str:
    return reply.reasoning + "\n" + reply.content


def words(n: int, seed: int) -> str:
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def user(content) -> list:
    return [{"role": "user", "content": content}]


def image_message(path, prompt: str) -> list:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return user([{"type": "text", "text": prompt},
                 {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}])


def host() -> dict:
    """This machine as the Windows vs Linux comparison keys it: the OS, the
    runtime (the job label's) and the CPU's name, which names the machine kind
    (the NPU comes with the CPU)."""
    cpu = ""
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        else:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                cpu = next((line.split(":", 1)[1] for line in f if line.startswith("model name")), "")
    except (OSError, ImportError):
        pass
    return {"os": "windows" if os.name == "nt" else "linux", "cpu": " ".join(cpu.split())}


def rss_kb(pid) -> int | None:
    """The server's resident memory in kB, None if unknown (Linux /proc,
    Windows tasklist's working set)."""
    if not pid:
        return None
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                 text=True, timeout=30).stdout.strip()
            digits = "".join(ch for ch in out.split('","')[-1] if ch.isdigit())
            return int(digits) if digits else None
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            line = next((x for x in f if x.startswith("VmRSS")), "")
        return int(line.split()[1]) if line else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def avail_kb() -> int | None:
    """The machine's available memory in kB, None if unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "ptotal", "pavail", "vtotal", "vavail", "x")]
            status = Status()
            status.length = ctypes.sizeof(Status)
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.avail // 1024 if ok else None
        with open("/proc/meminfo", encoding="utf-8") as f:
            return int(next(x for x in f if x.startswith("MemAvailable")).split()[1])
    except (OSError, ValueError, StopIteration, AttributeError):
        return None


class _Run:
    """One model on the suite's server: its prompts, requests and reference."""

    def __init__(self, ctx, server, model, partner: str):
        self.ctx = ctx
        self.server = server
        self.model = model
        self.partner = partner
        self.capacity = 0   # the context in tokens (usage.max_kv_token_capacity), 0 until a reply says
        self.prompts = {"gsm": (user(GSM), ANSWER_TOKENS, False), "code": (user(CODE), ANSWER_TOKENS, False)}
        if model.think and not model.always_thinks:
            self.prompts["gsm-think"] = (user(GSM), THINK_TOKENS, True)
        if model.vlm:
            self.prompts["image"] = (image_message(ctx.asset(PHOTO), "Describe this picture in two sentences."),
                                     IMAGE_TOKENS, False)

    def chat(self, messages, max_tokens, *, stream=True, think=False, model="", greedy=True):
        sampling = GREEDY if greedy else dict(SAMPLED, seed=random.randrange(1 << 30))
        reply = self.server.client.chat(model or self.model.id, messages, stream=stream, think=think,
                                        max_tokens=max_tokens, timeout=REQUEST_SECONDS, **sampling)
        capacity = reply.usage.get("max_kv_token_capacity")
        if isinstance(capacity, int) and capacity > 0 and not model:
            self.capacity = capacity
        return reply

    def hangup(self, messages, *, after: float = 0.0, chunks: int = 0) -> None:
        """A streamed request the client drops after `after` seconds or `chunks` lines."""
        body = dict(model=self.model.id, messages=messages, stream=True, think=False, max_tokens=1000, **GREEDY)
        conn = http.client.HTTPConnection(self.server.host, self.server.port, timeout=after or REQUEST_SECONDS)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise HttpError(resp.status, resp.read(200).decode(errors="replace"), "hang-up request")
            for _ in range(chunks):
                resp.readline()
        except HttpError:
            raise
        except OSError:  # the drop after `after` seconds (a socket timeout) is the point
            pass
        finally:
            conn.close()

    def max_words(self, want: int) -> int:
        """want, or less to stay inside the context once a reply has said how large it is."""
        limit = int(self.capacity * CONTEXT_SHARE / 1.2) if self.capacity else LONG_WORDS[0]
        return max(200, min(want, limit))

    def reference(self) -> tuple[dict, list[str]]:
        """name -> text (the plain reply), and what is wrong with them."""
        texts, problems = {}, []
        for name, (messages, tokens, think) in self.prompts.items():
            plain = text_of(self.chat(messages, tokens, stream=False, think=think))
            streamed = text_of(self.chat(messages, tokens, think=think))
            texts[name] = plain
            if plain != streamed:
                problems.append(f"{name}: plain and streamed replies differ ({plain[-60:]!r} vs {streamed[-60:]!r})")
            elif not plain.strip():
                problems.append(f"{name}: empty reply")
            elif name == "gsm" and not self.model.always_thinks and "72" not in plain:
                problems.append(f"gsm: no 72 in {plain[-120:]!r}")
        return texts, problems


def digest(texts: dict) -> dict:
    return {k: hashlib.sha1(v.encode("utf-8")).hexdigest()[:12] for k, v in texts.items()}


def _model_cases(ctx, server, model, partner: str) -> None:
    session = _Run(ctx, server, model, partner)
    where = dict(host(), runtime="hrx" if "hrx" in ctx.label else "xrt")
    ref: dict = {}
    with ctx.case(NAME, "reference", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        ref, problems = session.reference()
        # The texts too: the summary tells where Windows and Linux part (merge_reports.py).
        case.data.update(where, answers=digest(ref), texts=ref)
        path = ctx.out_dir / f"pressure-{model.id.replace(':', '_')}-reference.json"
        path.write_text(json.dumps(ref, indent=1, ensure_ascii=False), encoding="utf-8")
        expect(not problems, "; ".join(problems))
    if not ref:
        return

    with ctx.case(NAME, "perf", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        short, long = [], []
        for i in range(PERF_RUNS):
            short.append(session.chat(user(f"Request {i} of {time.time():.0f}. {CODE}"), 128).usage)
        n = session.max_words(PREFILL_WORDS)
        for i in range(PERF_RUNS):
            prompt = f"Doc {random.random()}. Summarise in one sentence: " + words(n, random.randrange(1 << 20))
            long.append(session.chat(user(prompt), 16).usage)

        def median(rows, key):
            values = [r.get(key) for r in rows if isinstance(r.get(key), (int, float)) and r.get(key) > 0]
            return round(statistics.median(values), 3) if values else None

        case.data.update(where, ttft_s=median(short, "prefill_duration_ttft"),
                         decode_tps=median(short, "decoding_speed_tps"),
                         prefill_tps=median(long, "prefill_speed_tps"),
                         prefill_tokens=median(long, "prompt_tokens"),
                         cached_tokens=max((r.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                                           for r in long))
        print(f"  [pressure] {model.id}: TTFT {case.data['ttft_s']} s, decode {case.data['decode_tps']} tok/s, "
              f"prefill {case.data['prefill_tps']} tok/s at {case.data['prefill_tokens']} tokens", flush=True)
        if None in (case.data["ttft_s"], case.data["decode_tps"], case.data["prefill_tps"]):
            warn("the server's usage did not give every timing")

    stopped = False
    with ctx.case(NAME, "hammer", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        counts, errors, growth = _hammer(session, ref)
        case.data.update(counts=counts, rss_growth_gb=growth)
        stopped = any("threads stopped" in e for e in errors)
        expect(server.alive(), "flm serve died under the hammer")
        expect(not errors, f"{len(errors)} errors: " + "; ".join(errors[:5]))
        need = {k: v for k, v in MIN_COUNTS.items() if k != "switch" or partner}
        expect(all(counts[k] for k in need), "no request of " + ", ".join(k for k in need if not counts[k])
               + f" in {MAX_SECONDS} s")
        short = [f"{k} {counts[k]} of {v}" for k, v in need.items() if counts[k] < v]
        if short:
            warn("below the minimum in the time cap: " + ", ".join(short))
    if stopped or not server.alive():
        return

    with ctx.case(NAME, "reference-after", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        again, problems = session.reference()
        changed = [k for k in ref if again.get(k) != ref[k]]
        expect(not problems, "; ".join(problems))
        expect(not changed, "changed after the hammer: " + ", ".join(
            f"{k} {again.get(k, '')[-60:]!r} (was {ref[k][-60:]!r})" for k in changed))


def _hammer(session: _Run, ref: dict) -> tuple[dict, list[str], float | None]:
    """The four threads; (counts, errors, server memory growth in GB)."""
    pid = session.server.proc.pid if session.server.proc else None
    rss0 = rss_kb(pid)
    started = time.monotonic()
    end = started + MAX_SECONDS
    lock = threading.Lock()
    counts = dict.fromkeys(MIN_COUNTS, 0)
    counts["busy"] = 0
    errors: list[str] = []
    stop = threading.Event()
    short = sorted(k for k, v in session.prompts.items() if v[1] <= THINK_TOKENS)
    need = {k: v for k, v in MIN_COUNTS.items() if k != "switch" or session.partner}

    def done() -> bool:
        return stop.is_set() or time.monotonic() >= end or len(errors) >= 20

    def count(kind: str) -> None:
        with lock:
            counts[kind] += 1

    def guarded(fn):
        def loop(seed: int) -> None:
            r = random.Random(seed)
            while not done():
                t = time.monotonic()
                try:
                    fn(r)
                except HttpError as exc:
                    if exc.status == 503:   # the queue is full: wait and retry
                        count("busy")
                        time.sleep(0.5)
                    else:
                        with lock:
                            errors.append(f"{fn.__name__}: HTTP {exc.status} {str(exc)[:120]}")
                except Exception as exc:  # noqa: BLE001 - every failure is an error to report
                    with lock:
                        errors.append(f"{fn.__name__}: {type(exc).__name__}: {str(exc)[:120]} "
                                      f"after {time.monotonic() - t:.0f}s")
        return loop

    def greedy(r) -> None:
        name = r.choice(short)
        messages, tokens, think = session.prompts[name]
        got = text_of(session.chat(messages, tokens, stream=r.random() < 0.5, think=think))
        if got != ref[name]:
            with lock:
                errors.append(f"greedy {name} changed: {got[-100:]!r}")
        count("greedy")

    turn = [0]

    def mixed(r) -> None:
        kind = ("long", "multiturn", "long", "sampled", "long")[turn[0] % 5]
        turn[0] += 1
        if kind == "long":
            # A new length each time (an activation pool once leaked per length).
            n = session.max_words(LONG_WORDS[counts["long"] % len(LONG_WORDS)]) - r.randrange(0, 50)
            session.chat(user(f"Doc {r.random()}. Summarise in two sentences: " + words(n, r.randrange(1 << 20))), 128)
        elif kind == "multiturn":
            session.chat([{"role": "user", "content": "Chat A. Name three rivers in Europe."},
                      {"role": "assistant", "content": "The Danube, the Rhine and the Seine."},
                      {"role": "user", "content": "Which is longest? " + words(300, 5)}], 96)
        else:
            session.chat(user(r.choice([GSM, CODE, *OTHER])), 160, greedy=False)
        count(kind)

    def prefill_cancel(r) -> None:
        session.hangup(user(f"Cancel {r.random()}. " + words(session.max_words(2100), r.randrange(1 << 20))),
                   after=r.uniform(0.05, 0.6))
        count("prefill_cancel")
        session.chat(user("Say hello in five words."), 16)

    switch_at = [time.monotonic() + 45]

    def decode_cancel(r) -> None:
        if session.partner and time.monotonic() > switch_at[0]:
            session.chat(user("Name a colour."), 16, model=session.partner)
            count("switch")
            # 45 s apart until the minimum, then 90 s: a large model's reload takes ~30 s of this thread.
            switch_at[0] = time.monotonic() + (45 if counts["switch"] < need.get("switch", 0) else 90)
            return
        session.hangup(user(CODE), chunks=r.randrange(5, 41))
        count("decode_cancel")

    threads = [threading.Thread(target=guarded(fn), args=(100 + i,), daemon=True)
               for i, fn in enumerate((greedy, mixed, prefill_cancel, decode_cancel))]
    for t in threads:
        t.start()
    last_line = 0.0
    while any(t.is_alive() for t in threads):
        now = time.monotonic()
        if now >= started + MIN_SECONDS and all(counts[k] >= v for k, v in need.items()):
            stop.set()
        if not stop.is_set():
            rss, free = rss_kb(pid), avail_kb()
            if rss0 and rss and (rss - rss0) / 1e6 > RSS_MAX_GROWTH_GB:
                with lock:
                    errors.append(f"server memory grew {(rss - rss0) / 1e6:+.2f} GB, over "
                                  f"{RSS_MAX_GROWTH_GB:g}: threads stopped")
                stop.set()
            elif free is not None and free < MIN_FREE_GB * 1e6:
                with lock:
                    errors.append(f"machine memory low ({free / 1e6:.1f} GB free, under {MIN_FREE_GB:g}): "
                                  f"threads stopped")
                stop.set()
            if now - last_line >= 30:
                last_line = now
                print(f"  [pressure] {session.model.id} {now - started:.0f}s {counts} errors {len(errors)} "
                      f"rss {rss} kB" + ("" if free is None else f" free {free / 1e6:.1f} GB"), flush=True)
        if now > end + 2 * REQUEST_SECONDS:
            errors.append("threads did not finish")
            break
        time.sleep(5)
    rss = rss_kb(pid)
    growth = round((rss - rss0) / 1e6, 2) if rss0 and rss else None
    if growth is not None and growth > RSS_MAX_GROWTH_GB and not any("threads stopped" in e for e in errors):
        errors.append(f"server memory grew {growth:+.2f} GB, over {RSS_MAX_GROWTH_GB:g} (a leak?)")
    print(f"  [pressure] {session.model.id}: {counts} in {time.monotonic() - started:.0f}s, "
          f"memory growth {growth} GB", flush=True)
    return counts, errors, growth
