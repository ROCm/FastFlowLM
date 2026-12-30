"""Pressure: concurrent stability, memory leak and determinism checks on Linux
and Windows, XRT and HRX, so a model or perf pull request needs no separate
pressure run. On a pull request and a push to main the Windows jobs leave the
chat models' hammer to the Linux ones, and on a merge queue entry the Linux
jobs leave it to the pull request's own run, but for the models the change
adds or republishes (below); the nightly, a dispatch and a release hammer on
both, and a merge queue entry on Windows.

Chat models (plan.py Plan.pressure: on a pull request the chat models its Test
models line names or it adds, else up to PRESSURE_MAX_MODELS touched chat
models or a small fallback on shared changes; nightly a rotating weekday
architecture set, or a single model on Sunday for a 30-45 minute weekly soak;
on either, the --pressure-first models ahead of those, but after the Sunday
soak's model, which alone gets the soak's length), on one server with the
default settings:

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
  hammer           four threads until each kind of request reaches MIN_COUNTS
                   (SOAK_MIN_COUNTS on Sunday's weekly soak), at least
                   MIN_SECONDS (SOAK_MIN_SECONDS on Sunday), at most MAX_SECONDS
                   (SOAK_MAX_SECONDS on Sunday): the short greedy prompts (must
                   match the reference); long prompts at three lengths up to
                   near the context, a multi-turn and a sampled one; prefill
                   hang-ups (dropped after 0.05-0.6 s) then a short request;
                   decode hang-ups (after 5-40 chunks), and a switch to a small
                   model (PRESSURE_PARTNERS) and back. Fails on a changed greedy
                   answer, an HTTP error other than 503 (queue full), a request
                   over REQUEST_SECONDS, a dead server, a kind still at 0,
                   server memory growth over RSS_MAX_GROWTH_GB or the machine
                   under MIN_FREE_GB free (the threads stop at once: a leak must
                   not take a shared runner down). A kind below its minimum but
                   above 0 warns.
  reference-after  the reference again: it must not have changed.

The chat part of the Windows XRT and HRX jobs hammers no chat model on a pull
request from a branch of this repository and on a push to main (run.py
--pressure-hammer off, which Build and Test passes there unless the
repository variable CI_PRESSURE_WIN_HAMMER is "on"): their reference, perf and
reference-after still run, and the hammer case is a SKIP whose detail starts
"windows hammer skipped" and says where Windows hammers instead
(hammer_skipped). The Linux job of the same runtime hammers the same models in
the same run. The models the change adds or republishes keep the hammer
(--pressure-hammer-keep) on Windows XRT, and on a push on Windows HRX too.
The chat part of the Linux XRT and HRX jobs hammers no chat model on a merge
queue entry whose pull request's own run hammered them on its own base in
its first attempt (Build and Test's merge queue scope, CI_MQ_SCOPE: the same
--pressure-hammer off, and --pressure-hammer-keep with the models the change
adds or republishes): the hammer case is a SKIP whose detail starts "linux
hammer skipped" and says why. The entry's Windows XRT job still hammers.

A pull request fails fast (--pr-fail-fast, which Build and Test passes on
pull_request alone): its models go smallest first (Plan.pressure, which
hammers the same ones), a model whose reference FAILed gets no hammer and
no reference-after, and once a pressure case FAILed each model after it runs
only its reference and perf, on the same server (_FailFast). Each case it
skips is a SKIP, summed up in one WARN, and the next run tests it; a push
to main, a merge queue entry and the nightly run every case. Only a FAIL
the report keeps counts: a known failure (a WARN) stops nothing.

Non-chat models (plan.py Plan.pressure_nonchat: ASR, embedding, rerank and TTS
models named/added/touched on a PR, plus one rotating model Mon-Sat nightly):

  nonchat-reference        baseline deterministic responses for the model kind.
  nonchat-hammer           three threads for NONCHAT_MIN_SECONDS to
                           NONCHAT_MAX_SECONDS (2 to 3 minutes) checking
                           determinism, HTTP errors, server liveness and memory
                           growth (NONCHAT_RSS_MAX_GROWTH_GB / MIN_FREE_GB).
  nonchat-reference-after  the baseline again: it must not have changed.

It runs in the portable test jobs (run.py with_pressure), on Linux and Windows,
XRT and HRX (the Windows hammer as above; the fail-fast leaves the non-chat
models alone); by hand: run.py --suites pressure.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import random
import statistics
import subprocess
import threading
import time

from . import asr as asr_suite
from . import embedding as embedding_suite
from ..client import HttpError
from ..harness import FAIL, WARN, Result, ServerGone, expect, skip, warn
from ..plan import PRESSURE_MAX_MODELS, PRESSURE_NIGHTLY_ROTATION, pressure_nonchat_kind
from ..server import ServerError

NAME = "pressure"
DESCRIPTION = "Concurrent stability, leak and determinism pressure (chat 5-10 min / Sun 30-45 min soak; non-chat 2-3 min)"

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
# Sunday weekly soak (plan.pressure_is_weekly_soak()): 30 to 45 minutes on one
# representative model per OS x runtime to catch slow leaks and drift that a
# 5-10 minute run cannot reach.
SOAK_MIN_COUNTS = {"greedy": 30, "long": 12, "multiturn": 8, "sampled": 8,
                   "prefill_cancel": 25, "decode_cancel": 25, "switch": 8}
SOAK_MIN_SECONDS = 1800
SOAK_MAX_SECONDS = 2700
REQUEST_SECONDS = 300
# flm serve's default prefix slot cache budget is 4 GiB (kDefaultPrefixCacheMiB = 4096),
# on top of demand-paged long-context KV/scratch buffers and transient allocator churn
# during large snapshot replacement or partner model switches.
RSS_MAX_GROWTH_GB = 6.0
RSS_OVER_LIMIT_SAMPLES = 2
MIN_FREE_GB = 2.0
# Long prompts in words (about 1.1 tokens each), the longest well inside the context.
LONG_WORDS = (1900, 7000, 14000)
CONTEXT_SHARE = 0.6
PREFILL_WORDS = 1700      # about 2K tokens
PERF_RUNS = 3
# Windows vs Linux, same model, runtime and machine kind (merge_reports.py).
PERF_GAP = 0.25

# Light concurrent pressure for non-chat models (ASR, embedding, rerank, TTS):
# 3 threads for 2 to 3 minutes, memory watchdog, and determinism checks.
NONCHAT_MIN_SECONDS = 120
NONCHAT_MAX_SECONDS = 180
NONCHAT_THREADS = 3
NONCHAT_MIN_REQUESTS = 12
NONCHAT_REQUEST_SECONDS = 180
NONCHAT_RSS_MAX_GROWTH_GB = 2.0
ASR_CLIPS = ("asr_eval/en-short-00.mp3", "asr_eval/en-short-01.mp3")
EMBED_INPUTS = (
    embedding_suite.SINGLE_INPUT,
    list(embedding_suite.BATCH_INPUTS),
)
RERANK_QUERY = "What accelerates matrix multiplication on local hardware?"
RERANK_DOCS = [
    "The NPU accelerates matrix multiplication for local language models.",
    "She poured the tea into a chipped porcelain cup.",
    "Quantized weights reduce memory bandwidth during inference.",
]
RERANK_SCORE_TOLERANCE = 1e-3
TTS_TEXTS = (
    "The quick brown fox jumps over the lazy dog.",
    "Seven old mills stood beside the stone river.",
)
TTS_SEED = 7
TTS_MAX_NEW_TOKENS = 40
TTS_REF_CLIP = "asr_eval/en-short-00.mp3"
TTS_REF_TEXT = ("Romanticism had a large element of cultural determinism, "
                "drawn from writers such as Goethe, Fichte, and Schlegel.")


def run(ctx) -> None:
    models = ctx.plan.pressure()
    for model_id in ctx.plan.pressure_left_out():
        ctx.record(Result(NAME, "not-hammered", WARN, model_id, left_out(ctx.plan, models, model_id)))
    for model_id, why in ctx.plan.pressure_first_ignored():
        ctx.record(Result(NAME, "pressure-first", WARN, model_id,
                          f"--pressure-first names it, but {why}: ignored"))
    nonchat = ctx.plan.pressure_nonchat()
    for model_id in ctx.plan.pressure_nonchat_left_out():
        ctx.record(Result(NAME, "not-hammered", WARN, model_id,
                          f"at most {len(nonchat)} non-chat models a job: name it first on the Test models line, "
                          f"or run the suite by hand"))
    if models:
        fast = _FailFast(ctx) if ctx.plan.pr_fail_fast else None
        try:
            with ctx.server(NAME) as server:
                for index, model_id in enumerate(models):
                    try:
                        # The soak's length for the Sunday soak's model alone.
                        _model_cases(ctx, server, ctx.plan.model(model_id), ctx.plan.pressure_partner(model_id),
                                     weekly_soak=ctx.plan.pressure_soaks(model_id), fast=fast)
                    except ServerGone as exc:
                        ctx.not_attempted(NAME, models[index + 1:], str(exc))
                        raise
                    if fast is not None:
                        # A FAIL in any of its cases: the models after it fail fast.
                        fast.note(model_id)
        except ServerError as exc:
            ctx.not_attempted(NAME, models, f"server did not start: {exc}")
            raise
        finally:
            if fast is not None:
                fast.summary()
    if nonchat:
        _run_nonchat(ctx, nonchat)


class _FailFast:
    """A pull request's fail-fast (run.py --pr-fail-fast; see the top).

    The first FAIL a pressure case of a chat model recorded arms it: the
    status Context.record kept, after the known failures (one of those is a
    WARN, and arms nothing), never an exception the suite saw. Armed, it
    skips the hammer and reference-after of that model, when its reference
    FAILed (perf still runs), and of each model after it, whose reference
    and perf still run on the same server: a model that loads and answers
    after another one failed is a check of its own (#1698-#1700 showed on
    the model that loaded after a hung one). Each case it skips is a SKIP,
    since ctx.not_attempted would record a FAIL for a model that never
    failed, and summary() sums them up in one WARN."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.failed_on = ""  # the model whose case FAILed first
        self.start = 0
        self.skipped: list[str] = []

    def begin(self) -> None:
        """A model's cases start: its records are those from here on."""
        self.start = len(self.ctx.results)

    def note(self, model_id: str) -> None:
        """Arms it when a pressure case of model_id recorded FAIL since begin()."""
        if not self.failed_on and any(r.suite == NAME and r.model == model_id and r.status == FAIL
                                      for r in self.ctx.results[self.start:]):
            self.failed_on = model_id

    def skip_case(self, case: str, model_id: str) -> None:
        """Inside a case: ends it as a SKIP when armed."""
        if self.failed_on:
            self.skipped.append(f"{case} [{model_id}]")
            skip(f"pull-request fail-fast after FAIL on {self.failed_on}; the next run tests it")

    def summary(self) -> None:
        if self.skipped:
            self.ctx.record(Result(NAME, "fail-fast", WARN, self.failed_on,
                                   f"pull-request fail-fast after FAIL on {self.failed_on}: skipped "
                                   f"{', '.join(self.skipped)}; the next run tests them"))


def left_out(plan, models: list[str], model_id: str) -> str:
    """The not-hammered WARN's detail for a chat model the cap leaves out
    (Plan.pressure_left_out): what took the slots."""
    cap = f"at most {len(models)} models a job"
    if model_id in plan.pressure_first:
        soak = ", the weekly soak's model first" if plan.pressure_is_weekly_soak() else ""
        return f"{cap}: --pressure-first names it, but {' and '.join(models)} took the slots{soak}"
    first = [m for m in models if m in plan.pressure_first]
    if first:
        return (f"{cap}: --pressure-first's {' and '.join(first)} went ahead of it"
                + (" (the nightly's Windows catch-up)" if plan.tier == "full" else ""))
    return f"{cap}: name it first on the Test models line, or run the suite by hand"


# For hammer_skipped: PRESSURE_NIGHTLY_ROTATION's weekdays, and the labels of
# Build and Test's Linux chat parts, which skip the hammer on a merge queue
# entry alone (build-and-test.yml's lin-xrt-hammer and lin-hrx-hammer).
WEEKDAYS = ("Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays", "Saturdays", "Sundays")
QUEUE_LINUX_CHAT = ("linux-xrt-portable-chat", "linux-hrx-portable-chat")


def hammer_skipped(ctx, model, system: str) -> str:
    """Why this job does not hammer model (run.py --pressure-hammer off, which
    Build and Test gives the Windows jobs' chat part on a pull request and a
    push, and the Linux XRT and HRX jobs' chat part on a merge queue entry),
    "" when it does.

    It starts "<os> hammer skipped": the nightly's Windows catch-up takes a
    Windows chat job's SKIP of the hammer on a push to main for a model
    Windows did not hammer, and names it in the npu-test action's
    pressure-first. The rest says why and where the hammer runs instead, as
    conditions, since none is certain for this model: on Windows, the Linux
    job of this runtime in the same run (unless a pull request's fail-fast
    skips it there), and on Windows a merge queue entry, a push's new models
    and the nightly, whose rotation names few models and whose catch-up
    takes at most PRESSURE_MAX_MODELS; on Linux (a merge queue entry's), the
    pull request's own run, the entry's Windows XRT job and the nightly. A
    run by hand elsewhere says what it was told."""
    if ctx.plan.hammers(model.id):
        return ""
    if system == "linux" and ctx.label in QUEUE_LINUX_CHAT:
        return ("linux hammer skipped: in a merge queue entry the pull request's own run hammered the chat models "
                "on its own base in its first attempt (Build and Test's merge queue scope); Windows XRT hammers "
                "them in this entry, the models the change adds or republishes keep the hammer here, and the "
                "nightly hammers its rotation. The repository variable CI_MQ_SCOPE set to pr hammers here again")
    if system != "windows":
        return f"{system} hammer skipped: --pressure-hammer off"
    runtime = "HRX" if "hrx" in ctx.label else "XRT"
    days = [WEEKDAYS[day] for day, ids in sorted(PRESSURE_NIGHTLY_ROTATION.items()) if model.id in ids]
    rotation = f" (this model on {' and '.join(days)}, when the catch-up leaves it a slot)" if days else ""
    return (f"windows hammer skipped: on a pull request and a push to main Linux hammers the chat models (Linux "
            f"{runtime} this one in this run, unless a pull request's fail-fast skips it); Windows hammers in a "
            f"merge queue entry, on a push to main the models it adds or republishes, and in the nightly its "
            f"weekday rotation{rotation} and, first, up to {PRESSURE_MAX_MODELS} models a push to main hammered "
            f"on Linux and not on Windows. The repository variable CI_PRESSURE_WIN_HAMMER set to on hammers here "
            f"again")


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


def cached_tokens(reply) -> int:
    return int(((getattr(reply, "usage", None) or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


class _Run:
    """One model on the suite's server: its prompts, requests and reference."""

    def __init__(self, ctx, server, model, partner: str):
        self.ctx = ctx
        self.server = server
        self.model = model
        self.partner = partner
        self.capacity = 0   # the context in tokens (usage.max_kv_token_capacity), 0 until a reply says
        self.ref_cached: dict[str, int] = {}
        self.last_cached: dict[str, int] = {}
        self.cached_refs: dict[tuple[str, int], str] = {}
        self.warnings: list[str] = []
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

    def reference(self, *, record_cache: bool = False) -> tuple[dict, list[str]]:
        """name -> text (the plain reply), and what is wrong with them."""
        texts, problems = {}, []
        for name, (messages, tokens, think) in self.prompts.items():
            plain_reply = self.chat(messages, tokens, stream=False, think=think)
            streamed_reply = self.chat(messages, tokens, think=think)
            plain, streamed = text_of(plain_reply), text_of(streamed_reply)
            texts[name] = plain
            self.last_cached[name] = cached_tokens(plain_reply)
            if record_cache:
                self.ref_cached[name] = self.last_cached[name]
            if plain != streamed:
                problems.append(f"{name}: plain and streamed replies differ ({plain[-60:]!r} vs {streamed[-60:]!r})")
            elif not plain.strip():
                problems.append(f"{name}: empty reply")
            elif name == "gsm" and not self.model.always_thinks and "72" not in plain:
                problems.append(f"gsm: no 72 in {plain[-120:]!r}")
        return texts, problems

    def compare_greedy(self, name: str, expected: str, got: str, cached: int) -> tuple[str | None, str | None]:
        """Compare a greedy reply against its reference; returns (error, warning)."""
        if got == expected:
            return None, None
        ref_hit = self.ref_cached.get(name, 0)
        if cached == ref_hit:
            return f"greedy {name} changed: {got[-100:]!r}", None
        # docs/.../prefix_cache.md and prefix_cache.py: resuming from a snapshot
        # (e.g. minicpm5 gsm reusing gsm-think's held-back <think> slot) is not
        # bit-identical to a cold prefill. Still require a non-empty, correct
        # answer and consistency across replays with the same cache hit count.
        if not got.strip():
            return f"greedy {name} (cached {cached}) empty", None
        if name == "gsm" and not self.model.always_thinks and "72" not in got:
            return f"greedy {name} (cached {cached}) missing 72: {got[-100:]!r}", None
        key = (name, cached)
        prev = self.cached_refs.get(key)
        if prev is None:
            self.cached_refs[key] = got
            return None, f"greedy {name} (cached {cached}, ref {ref_hit}) differed: {got[-60:]!r}"
        if got != prev:
            return f"greedy {name} (cached {cached}) changed: {got[-100:]!r}", None
        return None, None


def digest(texts: dict) -> dict:
    return {k: hashlib.sha1(v.encode("utf-8")).hexdigest()[:12] for k, v in texts.items()}


def _model_cases(ctx, server, model, partner: str, *, weekly_soak: bool = False,
                 fast: _FailFast | None = None) -> None:
    session = _Run(ctx, server, model, partner)
    where = dict(host(), runtime="hrx" if "hrx" in ctx.label else "xrt")
    min_counts = SOAK_MIN_COUNTS if weekly_soak else MIN_COUNTS
    min_seconds = SOAK_MIN_SECONDS if weekly_soak else MIN_SECONDS
    max_seconds = SOAK_MAX_SECONDS if weekly_soak else MAX_SECONDS
    if fast is not None:
        fast.begin()
    ref: dict = {}
    with ctx.case(NAME, "reference", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        ref, problems = session.reference(record_cache=True)
        # The texts too: the summary tells where Windows and Linux part (merge_reports.py).
        case.data.update(where, answers=digest(ref), texts=ref)
        path = ctx.out_dir / f"pressure-{model.id.replace(':', '_')}-reference.json"
        path.write_text(json.dumps(ref, indent=1, ensure_ascii=False), encoding="utf-8")
        expect(not problems, "; ".join(problems))
    if fast is not None:
        # A FAILed reference: this model's own hammer and reference-after fail fast too.
        fast.note(model.id)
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

    stopped = hammered = False
    with ctx.case(NAME, "hammer", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        why = hammer_skipped(ctx, model, where["os"])
        if why:
            skip(why)
        if fast is not None:
            fast.skip_case("hammer", model.id)
        hammered = True
        counts, errors, growth = _hammer(session, ref, min_seconds=min_seconds, max_seconds=max_seconds,
                                         min_counts=min_counts)
        case.data.update(counts=counts, rss_growth_gb=growth, weekly_soak=weekly_soak)
        stopped = any("threads stopped" in e for e in errors)
        expect(server.alive(), "flm serve died under the hammer")
        expect(not errors, f"{len(errors)} errors: " + "; ".join(errors[:5]))
        need = {k: v for k, v in min_counts.items() if k != "switch" or partner}
        expect(all(counts[k] for k in need), "no request of " + ", ".join(k for k in need if not counts[k])
               + f" in {max_seconds} s")
        short = [f"{k} {counts[k]} of {v}" for k, v in need.items() if counts[k] < v]
        notes = []
        if short:
            notes.append("below the minimum in the time cap: " + ", ".join(short))
        notes.extend(session.warnings)
        if notes:
            warn("; ".join(notes))
    if stopped or not server.alive():
        return

    with ctx.case(NAME, "reference-after", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        if fast is not None:
            fast.skip_case("reference-after", model.id)
        again, problems = session.reference()
        changed = []
        notes = []
        for k in ref:
            if again.get(k) == ref[k]:
                continue
            err, note = session.compare_greedy(k, ref[k], again.get(k, ""), session.last_cached.get(k, 0))
            if err:
                changed.append(f"{k} {again.get(k, '')[-60:]!r} (was {ref[k][-60:]!r})")
            elif note:
                notes.append(note)
        expect(not problems, "; ".join(problems))
        expect(not changed, ("changed after the hammer: " if hammered else "changed after perf: ")
               + ", ".join(changed))
        if notes:
            warn("; ".join(notes))


def _hammer(session: _Run, ref: dict, *, min_seconds: float = MIN_SECONDS, max_seconds: float = MAX_SECONDS,
            min_counts: dict | None = None, poll_interval: float = 5.0) -> tuple[dict, list[str], float | None]:
    """The four threads; (counts, errors, server memory growth in GB)."""
    target_counts = MIN_COUNTS if min_counts is None else min_counts
    pid = session.server.proc.pid if session.server.proc else None
    rss0 = rss_kb(pid)
    started = time.monotonic()
    end = started + max_seconds
    lock = threading.Lock()
    counts = dict.fromkeys(target_counts, 0)
    counts["busy"] = 0
    errors: list[str] = []
    stop = threading.Event()
    short = sorted(k for k, v in session.prompts.items() if v[1] <= THINK_TOKENS)
    need = {k: v for k, v in target_counts.items() if k != "switch" or session.partner}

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

    def check_greedy(r, name: str | None = None) -> None:
        if name is None:
            name = r.choice(short)
        messages, tokens, think = session.prompts[name]
        reply = session.chat(messages, tokens, stream=r.random() < 0.5, think=think)
        got = text_of(reply)
        if got != ref[name]:
            err, note = session.compare_greedy(name, ref[name], got, cached_tokens(reply))
            if err:
                with lock:
                    errors.append(err)
            elif note:
                with lock:
                    session.warnings.append(note)

    def greedy(r) -> None:
        check_greedy(r)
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
        # Immediately verify a short greedy prompt against the reference so
        # unzeroed dirty KV rows left behind by a cancelled/aborted long
        # prefill are caught right away (FLM#1751, FLM#1765).
        check_greedy(r, "gsm" if "gsm" in session.prompts else short[0])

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
    rss_over_limit = 0
    while any(t.is_alive() for t in threads):
        now = time.monotonic()
        if now >= started + min_seconds and all(counts[k] >= v for k, v in need.items()):
            stop.set()
        if not stop.is_set():
            rss, free = rss_kb(pid), avail_kb()
            if rss0 and rss and (rss - rss0) / 1e6 > RSS_MAX_GROWTH_GB:
                rss_over_limit += 1
                if rss_over_limit >= RSS_OVER_LIMIT_SAMPLES:
                    with lock:
                        errors.append(f"server memory grew {(rss - rss0) / 1e6:+.2f} GB, over "
                                      f"{RSS_MAX_GROWTH_GB:g}: threads stopped")
                    stop.set()
            else:
                rss_over_limit = 0
            if not stop.is_set() and free is not None and free < MIN_FREE_GB * 1e6:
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
        time.sleep(poll_interval)
    rss = rss_kb(pid)
    growth = round((rss - rss0) / 1e6, 2) if rss0 and rss else None
    if growth is not None and growth > RSS_MAX_GROWTH_GB and not any("threads stopped" in e for e in errors):
        errors.append(f"server memory grew {growth:+.2f} GB, over {RSS_MAX_GROWTH_GB:g} (a leak?)")
    print(f"  [pressure] {session.model.id}: {counts} in {time.monotonic() - started:.0f}s, "
          f"memory growth {growth} GB", flush=True)
    return counts, errors, growth


# -- non-chat pressure (ASR, embedding, rerank, TTS) --------------------------

def nonchat_server_args(model) -> list[str]:
    """Server arguments matching suites/{asr,embedding,rerank,tts}.py."""
    kind = pressure_nonchat_kind(model)
    if kind == "asr":
        return ["-a", "1"] if model.family == "whisper-v3" else ["-a", model.id]
    if kind == "embedding":
        return ["-e", "1"]
    return [model.id]


class _NonChatRun:
    """One non-chat model on its server: deterministic probes and comparisons."""

    def __init__(self, ctx, server, model):
        self.ctx = ctx
        self.server = server
        self.model = model
        self.kind = pressure_nonchat_kind(model)
        self.tts_clone = False
        if self.kind == "asr":
            self.clips = [(path.name, path.read_bytes()) for path in (ctx.asset(p) for p in ASR_CLIPS)]
            self.input_count = len(self.clips)
        elif self.kind == "embedding":
            self.input_count = len(EMBED_INPUTS)
        elif self.kind == "rerank":
            self.queries = [
                (RERANK_QUERY, list(RERANK_DOCS)),
                (RERANK_QUERY, list(reversed(RERANK_DOCS))),
            ]
            self.input_count = len(self.queries)
        elif self.kind == "tts":
            self.input_count = len(TTS_TEXTS)
            self._ref_audio_b64: str | None = None
        else:
            raise ValueError(f"not a non-chat pressure model: {model.id} ({model.family})")

    def _tts_ref_audio(self) -> str:
        if self._ref_audio_b64 is None:
            self._ref_audio_b64 = base64.b64encode(self.ctx.asset(TTS_REF_CLIP).read_bytes()).decode("ascii")
        return self._ref_audio_b64

    def _tts_request(self, text: str, *, clone: bool) -> bytes:
        payload = {
            "model": self.model.id,
            "input": text,
            "seed": TTS_SEED,
            "max_new_tokens": TTS_MAX_NEW_TOKENS,
            "response_format": "wav",
        }
        if clone:
            payload["ref_audio"] = self._tts_ref_audio()
            payload["ref_text"] = TTS_REF_TEXT
        else:
            payload["voice"] = "ryan"
        _, raw = self.server.client.post_raw(
            "/v1/audio/speech", json.dumps(payload).encode("utf-8"),
            "application/json", timeout=NONCHAT_REQUEST_SECONDS,
        )
        expect(len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE",
               f"not a WAV response ({len(raw)} bytes, head={raw[:16]!r})")
        return raw

    def probe(self, index: int):
        """Send one deterministic request for input `index` and return its comparable value."""
        client = self.server.client
        if self.kind == "asr":
            name, data = self.clips[index % len(self.clips)]
            _, raw = client.post_multipart(
                "/v1/audio/transcriptions", {"model": self.model.id},
                {"file": (name, data, "audio/mpeg")}, timeout=NONCHAT_REQUEST_SECONDS,
            )
            try:
                body = json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                body = None
            expect(isinstance(body, dict) and "error" not in body,
                   f"bad transcription reply: {raw[:160]!r}")
            text = (body.get("text") or "").strip()
            expect(bool(text), f"empty transcript for {name}")
            return text

        if self.kind == "embedding":
            inp = EMBED_INPUTS[index % len(EMBED_INPUTS)]
            body = client.post_json("/v1/embeddings", {"model": self.model.id, "input": inp},
                                    timeout=NONCHAT_REQUEST_SECONDS)
            data = body.get("data") if isinstance(body, dict) else None
            expect(isinstance(data, list) and data, f"no embedding data in reply: {str(body)[:160]}")
            vectors = []
            for i, item in enumerate(data):
                vec = item.get("embedding")
                expect(isinstance(vec, list) and vec, f"data[{i}] has no embedding vector")
                expect(all(isinstance(x, (int, float)) and math.isfinite(x) for x in vec),
                       f"data[{i}] has non-finite embedding value")
                expect(item.get("index") == i, f"data[{i}] has index {item.get('index')!r}")
                vectors.append(vec)
            return vectors

        if self.kind == "rerank":
            query, docs = self.queries[index % len(self.queries)]
            body = client.post_json("/v1/rerank", {"model": self.model.id, "query": query, "documents": docs},
                                    timeout=NONCHAT_REQUEST_SECONDS)
            results = body.get("results") if isinstance(body, dict) else None
            expect(isinstance(results, list) and len(results) == len(docs),
                   f"unexpected rerank results: {str(body)[:160]}")
            scored = []
            for item in results:
                idx = item.get("index")
                score = item.get("relevance_score")
                expect(isinstance(idx, int) and isinstance(score, (int, float)) and math.isfinite(score),
                       f"bad rerank entry: {item!r}")
                scored.append((idx, float(score)))
            return scored

        # tts
        text = TTS_TEXTS[index % len(TTS_TEXTS)]
        try:
            raw = self._tts_request(text, clone=self.tts_clone)
        except HttpError as exc:
            if not self.tts_clone and exc.status == 400 and ("ref_audio" in exc.body or "clone" in exc.body.lower()):
                raw = self._tts_request(text, clone=True)
                self.tts_clone = True
            else:
                raise
        return (len(raw), hashlib.sha1(raw).hexdigest())

    def compare(self, ref, got) -> str | None:
        """None if `got` matches `ref`, else a short description of the drift."""
        if self.kind == "asr":
            ok, detail = asr_suite.same_text(ref, got)
            return None if ok else f"transcript drifted ({detail}): {got[-80:]!r} vs {ref[-80:]!r}"
        if self.kind == "embedding":
            if len(ref) != len(got):
                return f"vector count {len(got)} != {len(ref)}"
            for i, (a, b) in enumerate(zip(ref, got)):
                if len(a) != len(b):
                    return f"vector[{i}] dim {len(b)} != {len(a)}"
                sim = embedding_suite.cosine(a, b)
                if sim < embedding_suite.MIN_DETERMINISTIC_COSINE:
                    return f"vector[{i}] cosine {sim:.6f} < {embedding_suite.MIN_DETERMINISTIC_COSINE}"
            return None
        if self.kind == "rerank":
            if [i for i, _ in ref] != [i for i, _ in got]:
                return f"rerank order {[i for i, _ in got]} != {[i for i, _ in ref]}"
            for (idx, sa), (_, sb) in zip(ref, got):
                if abs(sa - sb) > RERANK_SCORE_TOLERANCE:
                    return f"rerank doc {idx} score {sb:.6f} != {sa:.6f}"
            return None
        # tts: (byte_len, sha1)
        if ref != got:
            return f"wav digest {got} != {ref}"
        return None


def _run_nonchat(ctx, nonchat: list[str]) -> None:
    for index, model_id in enumerate(nonchat):
        model = ctx.plan.model(model_id)
        args = nonchat_server_args(model)
        try:
            with ctx.server(f"{NAME}-{pressure_nonchat_kind(model)}", args) as server:
                _nonchat_cases(ctx, server, model)
        except ServerGone as exc:
            ctx.not_attempted(NAME, nonchat[index + 1:], str(exc))
            raise
        except ServerError as exc:
            ctx.not_attempted(NAME, nonchat[index:], f"server did not start: {exc}")
            raise


def _nonchat_cases(ctx, server, model) -> None:
    session = _NonChatRun(ctx, server, model)
    where = dict(host(), runtime="hrx" if "hrx" in ctx.label else "xrt")
    ref: list = []
    with ctx.case(NAME, "nonchat-reference", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        try:
            ref = [session.probe(i) for i in range(session.input_count)]
        except HttpError as exc:
            if session.kind == "tts" and exc.status == 400 and ("ref_audio" in exc.body or "clone" in exc.body.lower()):
                skip(f"{model.id}: voice-clone TTS not supported on /v1/audio/speech yet")
            raise
        case.data.update(where, kind=session.kind, inputs=len(ref))
    if not ref:
        return

    stopped = False
    with ctx.case(NAME, "nonchat-hammer", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        counts, errors, growth = _nonchat_hammer(session, ref)
        case.data.update(kind=session.kind, counts=counts, rss_growth_gb=growth)
        stopped = any("threads stopped" in e for e in errors)
        expect(server.alive(), "flm serve died under non-chat pressure")
        expect(not errors, f"{len(errors)} errors: " + "; ".join(errors[:5]))
        expect(counts["ok"] > 0, f"no successful {session.kind} request in {NONCHAT_MAX_SECONDS} s")
        if counts["ok"] < NONCHAT_MIN_REQUESTS:
            warn(f"below the minimum in the time cap: ok {counts['ok']} of {NONCHAT_MIN_REQUESTS}")
    if stopped or not server.alive():
        return

    with ctx.case(NAME, "nonchat-reference-after", model.id, server, tier="core", sensitive=("os", "runtime")) as case:
        problems = []
        for i, expected in enumerate(ref):
            again = session.probe(i)
            diff = session.compare(expected, again)
            if diff:
                problems.append(f"input[{i}]: {diff}")
        expect(not problems, "changed after non-chat pressure: " + "; ".join(problems))


def _nonchat_hammer(session: _NonChatRun, ref: list, *, min_seconds: float = NONCHAT_MIN_SECONDS,
                    max_seconds: float = NONCHAT_MAX_SECONDS, threads: int = NONCHAT_THREADS,
                    min_requests: int = NONCHAT_MIN_REQUESTS,
                    rss_max_growth_gb: float = NONCHAT_RSS_MAX_GROWTH_GB,
                    poll_interval: float = 5.0) -> tuple[dict, list[str], float | None]:
    """Concurrent non-chat pressure loop; (counts, errors, server memory growth in GB)."""
    pid = session.server.proc.pid if session.server.proc else None
    rss0 = rss_kb(pid)
    started = time.monotonic()
    end = started + max_seconds
    lock = threading.Lock()
    counts = {"ok": 0, "busy": 0}
    errors: list[str] = []
    stop = threading.Event()

    def done() -> bool:
        return stop.is_set() or time.monotonic() >= end or len(errors) >= 20

    def worker(seed: int) -> None:
        r = random.Random(seed)
        while not done():
            t = time.monotonic()
            idx = r.randrange(len(ref))
            try:
                got = session.probe(idx)
                diff = session.compare(ref[idx], got)
                if diff:
                    with lock:
                        errors.append(f"{session.kind}[{idx}]: {diff}")
                with lock:
                    counts["ok"] += 1
            except HttpError as exc:
                if exc.status == 503:
                    with lock:
                        counts["busy"] += 1
                    time.sleep(0.5)
                else:
                    with lock:
                        errors.append(f"{session.kind}[{idx}]: HTTP {exc.status} {str(exc)[:120]}")
            except Exception as exc:  # noqa: BLE001 - every failure is an error to report
                with lock:
                    errors.append(f"{session.kind}[{idx}]: {type(exc).__name__}: {str(exc)[:120]} "
                                  f"after {time.monotonic() - t:.0f}s")

    workers = [threading.Thread(target=worker, args=(200 + i,), daemon=True) for i in range(threads)]
    for w in workers:
        w.start()
    last_line = 0.0
    while any(w.is_alive() for w in workers):
        now = time.monotonic()
        if now >= started + min_seconds and counts["ok"] >= min_requests:
            stop.set()
        if not stop.is_set():
            rss, free = rss_kb(pid), avail_kb()
            if rss0 and rss and (rss - rss0) / 1e6 > rss_max_growth_gb:
                with lock:
                    errors.append(f"server memory grew {(rss - rss0) / 1e6:+.2f} GB, over "
                                  f"{rss_max_growth_gb:g}: threads stopped")
                stop.set()
            elif free is not None and free < MIN_FREE_GB * 1e6:
                with lock:
                    errors.append(f"machine memory low ({free / 1e6:.1f} GB free, under {MIN_FREE_GB:g}): "
                                  f"threads stopped")
                stop.set()
            if now - last_line >= 30:
                last_line = now
                print(f"  [pressure:{session.kind}] {session.model.id} {now - started:.0f}s {counts} "
                      f"errors {len(errors)} rss {rss} kB"
                      + ("" if free is None else f" free {free / 1e6:.1f} GB"), flush=True)
        if now > end + 2 * NONCHAT_REQUEST_SECONDS:
            errors.append("threads did not finish")
            break
        time.sleep(poll_interval)
    rss = rss_kb(pid)
    growth = round((rss - rss0) / 1e6, 2) if rss0 and rss else None
    if growth is not None and growth > rss_max_growth_gb and not any("threads stopped" in e for e in errors):
        errors.append(f"server memory grew {growth:+.2f} GB, over {rss_max_growth_gb:g} (a leak?)")
    print(f"  [pressure:{session.kind}] {session.model.id}: {counts} in {time.monotonic() - started:.0f}s, "
          f"memory growth {growth} GB", flush=True)
    return counts, errors, growth
