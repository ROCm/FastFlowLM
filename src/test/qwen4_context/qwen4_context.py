#!/usr/bin/env python3
"""Opt-in, exact-token Qwen4 DFlash2 baseline for a local Linux bundle."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import csv
import hashlib
import http.client
import json
import math
import mmap
import os
from pathlib import Path
import platform
import random
import re
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

from memory_pressure import EVENTS, GIB, MemoryGuard, MemoryPolicy, has_counters, headroom

ROOT = Path(__file__).resolve().parents[3]
BASE = "qwen4:35b-a3b"
DRAFT = "qwen4-dflash2:35b-a3b"
CONTEXTS = (1024, 4096, 16384, 32768, 65536, 131072)
WORKLOADS = ("code", "prose")
SAMPLING = {"think": False, "temperature": 0, "top_k": 1,
            "frequency_penalty": 0, "presence_penalty": 0}
FALLBACK = re.compile(r"drafter failed \(|drafter is not loaded|fall(?:ing)? back to (?:the )?(?:host|cpu|plain)|"
                      r"(?:prefill|decode).{0,30} on the host|decode is not on the NPU|"
                      r"(?:prefill|decode).{0,32}(?:CPU|host) (?:path|fallback)", re.I)
CHOOSER_MISMATCH = re.compile(r"speculation committed \d+ token\(s\) for \d+ chosen, first difference at row \d+")


def execution_failure(log):
    if CHOOSER_MISMATCH.search(log):
        return "chooser_mismatch", "server committed tokens not selected by the target chooser"
    if FALLBACK.search(log):
        return "fallback", "server logged an unexpected backend or drafter fallback"
    return None


ACCEPTANCE = re.compile(r"DFlash acceptance length: (\d+\.\d+), hit rate: (\d+\.\d+)%")


class Problem(Exception):
    def __init__(self, status, reason, *, context_counts=None, termination=None):
        super().__init__(reason)
        self.status = status
        self.context_counts = context_counts
        self.termination = termination


_operator_signal = None


@contextmanager
def operator_signals():
    # Defer cancellation through normal ownership/row boundaries, including during Popen.
    global _operator_signal
    def remember(number, frame):
        global _operator_signal
        _operator_signal = number

    previous = {sig: signal.signal(sig, remember) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _operator_signal = None


def check_operator():
    if _operator_signal is not None:
        raise Problem("interrupted", f"operator requested {signal.Signals(_operator_signal).name}")


@dataclass(frozen=True)
class Case:
    context: int
    input_tokens: int
    budget: int
    kind: str
    workload: str
    repetition: int
    mode: str

    @property
    def pair_id(self):
        return f"{self.kind}-{self.workload}-{self.context}-{self.input_tokens}-{self.budget}-{self.repetition}"

    def row(self):
        return {"case_id": f"{self.pair_id}-{self.mode}", "pair_id": self.pair_id,
                "context": self.context, "requested_prompt_tokens": self.input_tokens,
                "output_budget": self.budget, "kind": self.kind, "workload": self.workload,
                "repetition": self.repetition, "requested_mode": self.mode, "observed_mode": None,
                "process_state": "live_after_prime" if self.kind == "warm" else "fresh",
                "os_page_cache": "unknown", "prefix_slots": int(self.kind == "warm"),
                "prompt_tokens": None, "generated_tokens": None, "cached_tokens": None,
                "rendered_prompt_tokens": None, "rendered_id_sha256": None,
                "payload_sha256": None, "finish_reason": None, "speculation": None}


def plan(contexts, repetitions, budget, warm, boundaries=True, *, workloads=WORKLOADS):
    if not contexts or list(contexts) != sorted(set(contexts)) or any(
        not CONTEXTS[0] <= c <= CONTEXTS[-1] for c in contexts
    ):
        raise ValueError("contexts must be increasing, distinct and between 1024 and 131072")
    if repetitions < 1 or not 1 <= budget <= 256:
        raise ValueError("repetitions must be positive and output budget must be 1–256")
    cases = []
    for context in contexts:
        for repetition in range(repetitions):
            modes = ("plain", "spec") if repetition % 2 == 0 else ("spec", "plain")
            for kind in ("cold", "warm") if warm else ("cold",):
                cases.extend(Case(context, context - budget, budget, kind, workload, repetition, mode)
                             for workload in workloads for mode in modes)
        if boundaries and context == contexts[0]:
            cases.extend(Case(context, length, 1, "boundary", "code", 0, "plain")
                         for length in (context, context + 1))
    return cases


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exact_prompt(render, tokenize, target, seed, workload):
    rng = random.Random(seed)
    start = {"code": "# Calibration input: synthetic test vectors\n",
             "prose": "Synthetic archive of observations:\n"}[workload]
    end = {"code": "\nWrite Python code that generates the first 100 Fibonacci numbers.",
           "prose": "\nExplain how you would investigate contradictions in these notes."}[workload]
    words = ("river", "amber", "glass", "quartz", "meadow", "window", "crane", "cloud")

    def entry(i):
        nonce = rng.getrandbits(64)
        if workload == "code":
            return f"\nvector_{i} = 0x{nonce:016x}"
        return f"\nObservation {i}: the {rng.choice(words)} marker was labelled {nonce:016x}."

    # Estimate with a bracket, but never accept a count assembled from partial encodings.
    entries = []
    low, high = 0, min(target, max(1, target // 16))
    base = None
    while low <= high:
        n = high if len(entries) < high else (low + high) // 2
        entries.extend(entry(i) for i in range(len(entries), n))
        prefix = start + "".join(entries[:n])
        body = prefix + end
        ids = tokenize(render(body))
        if len(ids) == target:
            return body, ids
        if len(ids) < target:
            low, base = n + 1, (prefix, len(ids))
            if n == high and high < target:
                high = min(target, high * 2)
        else:
            high = n - 1
    if base and 0 < target - base[1] <= 64:
        prefix, count = base
        for steps in sorted(range(1, 65), key=lambda n: abs(n - (target - count))):
            body = prefix + " x" * steps + end
            ids = tokenize(render(body))
            if len(ids) == target:
                return body, ids
    raise Problem("count_mismatch", "could not produce an exact whole-render token count")


def serve_command(binary, target, overlay, context, slots):
    return [str(binary), "serve", "--model-dir", str(target), "--family", "qwen4-dflash2",
            "--xclbin-folder", overlay, "--host", "127.0.0.1", "--port", "0",
            "--ctx-len", str(context), "--prefix-slots", str(slots)]


def server_env(inherited, assets, draft, mode):
    env = {k: v for k, v in inherited.items()
           if not k.startswith(("FLM_", "Q4M_")) and k not in {"LD_PRELOAD", "LD_AUDIT"}}
    env.update(FLM_CONFIG_PATH=str(assets / "model_list.json"),
               FLM_MODELINFO_PATH=str(assets / "model_info.json"),
               FLM_XCLBIN_PATH=str(assets), FLM_DFLASH_PATH=str(draft), FLM_DISABLE_UPDATE_CHECK="1")
    if mode == "plain":
        env["FLM_DISABLE_SPECULATION"] = "1"
    return env


def sse_events(lines):
    data = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        raise ValueError("unterminated SSE event")


def validate_usage(usage):
    details = usage.get("prompt_tokens_details", {})
    prompt, generated, total, cached = (usage.get("prompt_tokens"), usage.get("completion_tokens"),
                                        usage.get("total_tokens"), details.get("cached_tokens"))
    if (any(type(n) is not int or n < 0 for n in (prompt, generated, total, cached)) or
            total != prompt + generated or cached > prompt):
        raise ValueError("invalid token usage")


def response_object(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON property")
        return obj

    def invalid_number(value):
        raise ValueError("non-finite JSON number")

    event = json.loads(data, object_pairs_hook=unique, parse_constant=invalid_number)
    if not isinstance(event, dict):
        raise ValueError("expected a JSON object")
    return event


def consume_stream(lines, on_delta):
    done = False
    completion_id = finish = usage = None
    try:
        for data in sse_events(line for raw in lines for line in raw.splitlines(keepends=True)):
            if done:
                raise ValueError("data after [DONE]")
            if data == "[DONE]":
                done = True
                continue
            event = response_object(data)
            if "error" in event:
                raise response_problem(event)
            identity = event.get("id")
            if not isinstance(identity, str) or not re.fullmatch(r"[!-~]+", identity):
                raise ValueError("invalid completion ID")
            if completion_id is not None and identity != completion_id:
                raise ValueError("completion ID changed")
            completion_id = identity
            choices = event.get("choices", [])
            if not isinstance(choices, list) or len(choices) > 1:
                raise ValueError("expected one response choice")
            if choices:
                choice, = choices
                if type(choice.get("index")) is not int or choice["index"] != 0 or finish is not None:
                    raise ValueError("unexpected or finished choice")
                delta = choice.get("delta", {})
                content = delta.get("content")
                if content is not None:
                    content.encode("utf-8", errors="strict")
                on_delta(content or "", choice, delta)
                finish = choice.get("finish_reason")
                if finish is not None and (not isinstance(finish, str) or not finish):
                    raise ValueError("invalid finish reason")
            if event.get("usage") is not None:
                if usage is not None or finish is None:
                    raise ValueError("unexpected usage event")
                usage = event["usage"]
                validate_usage(usage)
            elif not choices:
                raise ValueError("event without choice or usage")
    except (ValueError, AttributeError, TypeError, RecursionError) as exc:
        raise Problem("malformed_response", f"invalid SSE event: {exc}") from exc
    if done and finish is not None and usage is not None:
        return finish, usage
    raise Problem("malformed_response", "SSE lacked a complete finish, usage and [DONE]")


def read_stream(lines, start, clock=time.monotonic, first_token=lambda: None):
    first = None
    visible = hashlib.sha256()

    def observe(content, choice, delta):
        nonlocal first
        if content and first is None:
            first = clock() - start
            first_token()
        visible.update(content.encode())

    finish, usage = consume_stream(lines, observe)
    return {"usage": usage, "finish_reason": finish,
            "visible_text_sha256": visible.hexdigest() if first is not None else None,
            "timings_s": {"first_visible_token": first, "completion": clock() - start}}


def response_problem(event, status=None):
    error = event.get("error", {}) if isinstance(event, dict) else {}
    message = str(error.get("message", "")) if isinstance(error, dict) else ""
    counts = re.search(r"Prompt does not fit in the context window: (\d+) new prompt tokens on top of the "
                       r"(\d+) already held exceed the context length of (\d+) tokens", message)
    if counts:
        return Problem("context_refusal", "server refused the prompt at the context boundary",
                       context_counts=tuple(map(int, counts.groups())))
    if status == 501 and message == "Prompt diagnostics are not supported for this frontend":
        return Problem("prompt_diagnostics_unavailable", message)
    if status in (404, 501) or re.search(r"not supported|unsupported", message, re.I):
        return Problem("unsupported", "requested server feature or model is unavailable")
    return Problem("server_error", f"server rejected the request (HTTP {status or 'stream'})")


def reconcile_mode(case, row, acceptance):
    observed = "spec" if acceptance else ("plain" if case.mode == "plain" else None)
    row["observed_mode"] = observed
    row["speculation"].update(verification_evidence=bool(acceptance),
                              acceptance_length=float(acceptance[1]) if acceptance else None,
                              hit_rate_pct=float(acceptance[2]) if acceptance else None)
    if observed != case.mode and row["status"] in {"ok", "retrieval_incorrect"}:
        row.update(status="spec_unconfirmed" if case.mode == "spec" else "mode_mismatch",
                   reason="fresh request did not demonstrate the requested decode path")


def assess(case, result, log):
    usage = result["usage"]
    counts = usage.get("prompt_tokens_details")
    prompt = usage.get("prompt_tokens")
    cached = counts.get("cached_tokens") if isinstance(counts, dict) else None
    generated = usage.get("completion_tokens")
    finish = result["finish_reason"]
    timings = dict(result["timings_s"])
    for field in ("load_duration", "prefill_duration_ttft", "decoding_duration"):
        value = usage.get(field)
        timings[field] = value if type(value) in (float, int) and math.isfinite(value) and value >= 0 else None
    status, reason = classify(case, prompt, cached, generated, usage.get("total_tokens"), finish, log)
    rates = {field: usage[field] for field in ("prefill_speed_tps", "decoding_speed_tps")
             if type(usage.get(field)) in (int, float) and math.isfinite(usage[field]) and usage[field] >= 0}
    row = {"status": status, "reason": reason,
           "prompt_tokens": prompt if type(prompt) is int else None, "cached_tokens": cached if type(cached) is int else None,
           "generated_tokens": generated if type(generated) is int else None,
           "generation_sha256": result.get("generation_sha256"),
           "finish_reason": finish if isinstance(finish, str) else None, "timings_s": timings, "rates_tps": rates,
           "visible_text_sha256": result["visible_text_sha256"],
           "speculation": {"verification_cycles": None, "failure": (execution_failure(log) or (None,))[0],
                           "proposed_tokens": None, "accepted_tokens": None, "committed_tokens": None,
                           "counter_reason": "stock server logs expose rounded rates, not exact counts"}}
    reconcile_mode(case, row, ACCEPTANCE.search(log))
    return row


def classify(case, prompt, cached, generated, total, finish, log):
    if failure := execution_failure(log):
        return failure
    if any(type(n) is not int or n < 0 for n in (prompt, cached, generated, total)):
        return "malformed_response", "expected integer prompt, completion, total and cached usage"
    if prompt != case.input_tokens:
        return "count_mismatch", "server prompt usage differs from offline whole-render count"
    if cached > prompt or (cached > 0) != (case.kind == "warm"):
        return "cache_mismatch", "server cached usage differs from the intended cache state"
    if total != prompt + generated or generated > case.budget or prompt + generated > case.context:
        return "generation_mismatch", "inconsistent usage or exceeded token capacity"
    if case.kind == "boundary":
        status = "boundary_observed" if generated == 0 and finish == "length" else "boundary_unexpected"
        return status, "exact-full response consumed no output tokens" if status == "boundary_observed" else "unexpected boundary completion"
    if finish not in ("stop", "length") or (finish == "length" and generated != case.budget):
        return "generation_mismatch", "unexpected stop or incomplete length-limited generation"
    return "ok", None


IDENTITY_FIELDS = ("context", "kind", "workload", "output_budget", "configuration_sha256", "rendered_id_sha256",
                   "payload_sha256", "prompt_evidence", "observed_context_capacity", "generation_sha256")
COUNT_FIELDS = ("prompt_tokens", "rendered_prompt_tokens", "cached_tokens", "generated_tokens")
GROUP_FIELDS = (*IDENTITY_FIELDS, *COUNT_FIELDS, "finish_reason")
SUMMARY_FIELDS = (*GROUP_FIELDS, "mode", "metric", "n", "median_s", "min_s", "max_s")


def pair_disposition(pair):
    if len(pair) != 2 or {r["requested_mode"] for r in pair} != {"plain", "spec"}:
        return "incomplete_pair"
    if any(r["status"] != "ok" or r["requested_mode"] != r["observed_mode"] or
           r.get("memory_contamination") for r in pair):
        return "ineligible_execution"
    a, b = pair
    # Configuration binds target artifacts, generation policy and tokenizer; payload excludes only the local tag.
    if any(a.get(k) is None or a[k] != b.get(k) for k in IDENTITY_FIELDS):
        return "different_or_unknown_configuration"
    if any(type(r.get(k)) is not int or r[k] < 0 for r in pair for k in COUNT_FIELDS):
        return "unknown_work"
    if (any(a[k] != b[k] for k in COUNT_FIELDS) or a.get("finish_reason") not in ("stop", "length") or
            a["finish_reason"] != b.get("finish_reason")):
        return "unequal_work"
    return "matched_work"


def paired(samples):
    pairs = defaultdict(list)
    for row in samples:
        pairs[row["pair_id"]].append(row)
    return pairs


def summarize(samples):
    groups = defaultdict(list)
    for pair in paired(samples).values():
        if pair_disposition(pair) != "matched_work":
            continue
        first, second = pair
        for metric in first["timings_s"].keys() & second["timings_s"].keys():
            values = [r["timings_s"][metric] for r in pair]
            if all(type(v) in (int, float) and math.isfinite(v) for v in values):
                for row, value in zip(pair, values):
                    key = (*(row.get(k) for k in GROUP_FIELDS), row["observed_mode"], metric)
                    groups[key].append(value)
    return [dict(zip(SUMMARY_FIELDS, (*key, len(values), statistics.median(values), min(values), max(values))))
            for key, values in sorted(groups.items())]


CONTEXT_BYTES_PER_TOKEN_ALLOWANCE = 28 * 1024
WARM_CACHE_GIB = 4
OVERLAYS = ("decode.xclbin", "prefill_overlay.xclbin", "verify.xclbin",
            "vision_attn.xclbin", "vision_mm.xclbin")
ENGINE = "libqwen4_moe_npu.so"
PORT = re.compile(r"WebServer started on port (\d+) with \d+ I/O threads")
CONFIG_PATH = re.compile(r"Using custom model list path: (.+)")
LOCAL_TAG = re.compile(r" runs as ([\w.:-]+) \(family qwen4-dflash2, flm\)")
DEVICE_FAILURE = re.compile(r"device (?:lost|busy|not found)|failed to (?:open|initialize) (?:the )?(?:NPU|XRT|HRX)|"
                            r"(?:NPU|XRT|HRX).{0,30}(?:timed out|timeout)|out of memory", re.I)
THREAD_KEYS = ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def proc_fields(path):
    return dict(line.split(None, 1) for line in (read_text(path) or "").splitlines()
                if len(line.split(None, 1)) == 2)


def integer(fields, name):
    value = fields.get(name, "").split()
    return int(value[0]) if value and value[0].isdigit() else None


def kib(fields, name):
    value = integer(fields, name)
    return value * 1024 if value is not None else None


def kernel_cgroup_root(path):
    # kernfs inode 1 denotes the filesystem root, not merely a namespace's mount point.
    stat = path.stat()
    device = f"{os.major(stat.st_dev)}:{os.minor(stat.st_dev)}"
    return stat.st_ino == 1 and any(line.split()[2] == device and " - cgroup2 " in line
                                   for line in (read_text("/proc/self/mountinfo") or "").splitlines())


def visible_hierarchy(groups):
    try:
        return bool(groups and kernel_cgroup_root(groups[-1]) and
                    "memory" in (read_text(groups[-1] / "cgroup.controllers") or "").split() and
                    str(os.getpid()) in (read_text(groups[0] / "cgroup.procs") or "").split() and
                    all(p.stat().st_dev == groups[-1].stat().st_dev for p in groups))
    except OSError:
        return False


def cgroups(enclosing_leaf=None):
    group = next((s[3:] for s in (read_text("/proc/self/cgroup") or "").splitlines() if s.startswith("0::")), None)
    if group is None:
        return []
    for line in (read_text("/proc/self/mountinfo") or "").splitlines():
        mount, _, fs = line.partition(" - ")
        if fs.startswith("cgroup2 "):
            root, base = (Path(s) for s in mount.split()[3:5])
            try:
                child = enclosing_leaf.resolve(strict=True) if enclosing_leaf else base / Path(group).relative_to(root)
                if ".." in child.parts or not child.is_relative_to(base):
                    continue
            except (ValueError, OSError):
                continue
            if not child.is_dir():
                continue
            paths = [p for p in (child, *child.parents) if p == base or base in p.parents]
            if visible_hierarchy(paths):
                return paths
    return []


def group_memory(groups):
    rows = []
    for depth, path in enumerate(groups):
        def field(name):
            value = read_text(path / name)
            return int(value) if value and value.isdigit() else value

        events = proc_fields(path / "memory.events")
        rows.append({"ancestor": depth, "non_root": depth < len(groups) - 1,
                     "kernel_root": depth == len(groups) - 1 and kernel_cgroup_root(path),
                     "current_bytes": field("memory.current"),
                     "max_bytes": field("memory.max"), "high_bytes": field("memory.high"),
                     "events": {key: value for key in EVENTS if (value := integer(events, key)) is not None}})
    return rows


def memory_psi(path):
    result = {}
    fields = proc_fields(path)
    for kind in ("some", "full"):
        total = re.search(r"\btotal=(\d+)\b", fields.get(kind, ""))
        if total:
            result[f"{kind}_total_us"] = int(total[1])
    return result or None


def thermal():
    observations = []
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        value = read_text(path / "temp")
        if value and value.lstrip("-").isdigit():
            observations.append({"sensor": read_text(path / "type"), "millidegrees_c": int(value)})
    return observations


def memory(groups, pid=None):
    mem = proc_fields("/proc/meminfo")
    vm = proc_fields("/proc/vmstat")
    process = proc_fields(f"/proc/{pid}/smaps_rollup") if pid else {}
    stat = read_text(f"/proc/{pid}/stat") if pid else None
    counters = stat.rsplit(") ", 1)[-1].split() if stat else []
    return {"memory_time_s": time.monotonic(), "page_size_bytes": os.sysconf("SC_PAGE_SIZE"),
            "available_bytes": kib(mem, "MemAvailable:"), "total_bytes": kib(mem, "MemTotal:"),
            "swap_free_bytes": kib(mem, "SwapFree:"), "swap_in_pages": integer(vm, "pswpin"),
            "swap_out_pages": integer(vm, "pswpout"), "major_faults": integer(vm, "pgmajfault"),
            "oom_kills": integer(vm, "oom_kill"), "memory_psi": memory_psi("/proc/pressure/memory"),
            "cgroup_memory_psi": memory_psi(groups[0] / "memory.pressure") if groups else None,
            "rss_bytes": kib(process, "Rss:"), "pss_bytes": kib(process, "Pss:"),
            "pss_anon_bytes": kib(process, "Pss_Anon:"), "pss_file_bytes": kib(process, "Pss_File:"),
            "process_minor_faults": int(counters[7]) if len(counters) > 9 else None,
            "process_major_faults": int(counters[9]) if len(counters) > 9 else None,
            "hierarchy_verified": visible_hierarchy(groups), "cgroups": group_memory(groups), "thermal": thermal(), "driver_bo_bytes": None}


def qualify_memory(args, groups, deadline, samples):
    baseline = memory(groups)
    guard = MemoryGuard(baseline, args.reserve_gib * GIB, args.working_set_gib * GIB,
                        "admission", args.memory_policy)
    deadline = min(deadline, time.monotonic() + args.timeout_s)
    row = baseline
    while True:
        check_operator()
        samples.append(row)
        if reason := guard.observe(row):
            raise Problem("pressure", reason)
        if guard.completed_windows >= args.memory_policy.sustained_windows and not guard.bad_windows:
            return
        if deadline - time.monotonic() <= 0.5:
            raise Problem("pressure", "deadline expired before qualifying sampled memory headroom and pressure")
        time.sleep(0.5)
        row = memory(groups)


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, timeout=10,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def repository():
    state = git("status", "--porcelain")
    submodules = git("submodule", "status", "--recursive")
    return {"sha": git("rev-parse", "HEAD"), "dirty": bool(state) if state is not None else None,
            "submodules": submodules.splitlines() if submodules is not None else None}


def file_hash(path, algorithm="sha256", git_blob=False):
    if not path.is_file():
        raise Problem("blocked", f"expected a regular artifact: {path.name}")
    digestor = hashlib.new(algorithm)
    with path.open("rb") as stream:
        if git_blob:
            digestor.update(f"blob {os.fstat(stream.fileno()).st_size}\0".encode())
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digestor.update(data)
    return digestor.hexdigest()


def direct_model_hash(path):
    digestor = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        before = os.fstat(fd)
        offset = 0
        with mmap.mmap(-1, 4 * 1024 * 1024) as block:
            while offset < before.st_size:
                count = os.preadv(fd, [block], offset)
                if count <= 0 or offset + count > before.st_size:
                    raise OSError("unexpected length during direct model hash")
                with memoryview(block)[:count] as view:
                    digestor.update(view)
                offset += count
        after = path.stat()
        if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_ctime_ns, before.st_size) != (
                after.st_dev, after.st_ino, after.st_mtime_ns, after.st_ctime_ns, after.st_size):
            raise OSError("model changed during direct hash")
        return digestor.hexdigest()
    finally:
        os.close(fd)


def pinned_package(tag, path, catalog, entries, *, direct=False):
    family, size = tag.split(":")
    meta = next(section[family][size] for section in catalog.values()
                if isinstance(section, dict) and family in section and size in section[family])
    expected = {item["path"]: item for item in entries[tag]}
    files = {}
    for name in meta["files"]:
        p = path / name
        entry = expected[name]
        if not p.is_file() or p.stat().st_size != entry["size"]:
            raise Problem("blocked", f"missing or wrong-size pinned {tag} artifact: {name}")
        oid = entry.get("lfs", {}).get("oid") or entry["oid"]
        algo = "sha256" if "lfs" in entry else "sha1"
        try:
            value = (direct_model_hash(p) if direct and algo == "sha256" else
                     file_hash(p, algo, git_blob=algo == "sha1"))
        except OSError as exc:
            raise Problem("blocked", f"could not read pinned {tag} artifact {name} for hashing (errno {exc.errno})") from exc
        if value != oid:
            raise Problem("blocked", f"pin mismatch for {tag}: {name}")
        files[name] = {"oid": oid, "algorithm": "git-blob-sha1" if algo == "sha1" else algo,
                       "bytes": entry["size"]}
    return meta, files


def check_runtime_blob(revision, relative, path):
    expected = git("rev-parse", "--verify", f"{revision}:{relative}")
    if expected != file_hash(path, "sha1", git_blob=True):
        raise Problem("blocked", f"artifact differs from pinned runtime source: {relative}")


def runner_identity(experiment):
    modules = [Path(__file__), Path(__file__).with_name("memory_pressure.py")]
    return {**repository(), "modules_sha256": {p.name: file_hash(p) for p in modules},
            "experiment": experiment or {"generator": "exact_prompt", "version": 1}}


def verify_bundle(args, binary_sha):
    lock = json.loads(args.artifact_lock.read_text())
    revision = lock.get("source_sha")
    runtime = lock.get("runtime")
    if (not re.fullmatch("[0-9a-f]{40}", str(revision)) or git("cat-file", "-t", revision) != "commit" or
            runtime not in {"xrt", "hrx"} or lock.get("binary_sha256") != binary_sha):
        raise Problem("blocked", "binary, source revision or runtime differs from the artifact lock")
    catalog, entries = {}, {}
    hashes = {}
    for name, result in (("model_list.json", catalog), ("model_info.json", entries)):
        candidate = args.assets / name
        hashes[name] = file_hash(candidate)
        check_runtime_blob(revision, f"src/{name}", candidate)
        result.update(json.loads(candidate.read_text()))
    direct = getattr(args, "direct_model_hash", False)
    _, base = pinned_package(BASE, args.target_dir, catalog, entries, direct=direct)
    draft_meta, draft = pinned_package(DRAFT, args.draft_dir, catalog, entries, direct=direct)
    folder = draft_meta["xclbin_folder"]
    overlays = {}
    for name in OVERLAYS:
        rel = Path("xclbins") / folder / name
        actual = file_hash(args.assets / rel)
        check_runtime_blob(revision, Path("src") / rel, args.assets / rel)
        overlays[name] = actual
    libraries = verify_libraries(lock, runtime)
    return {"source_sha": revision, "artifact_lock_sha256": file_hash(args.artifact_lock), "runtime": runtime, "binary_sha256": binary_sha,
            "catalog_sha256": hashes, "target": {"tag": BASE, "files": base},
            "draft": {"tag": DRAFT, "files": draft}, "overlay_folder": folder,
            "overlays_sha256": overlays, "prefill_chunk": draft_meta["max_prefill_len"],
            "package_bytes": sum(v["bytes"] for v in [*base.values(), *draft.values()]),
            "model_hash_io": "direct_lfs" if direct else "buffered",
            "build": {key: lock.get("build", {}).get(key, "unknown") for key in
                      ("compiler", "cmake", "container_digest", "mlir_aie", "peano")},
            "runtime_versions": {key: lock.get("runtime_versions", {}).get(key, "unknown") for key in
                                 ("xrt", "hrx", "amdxdna", "firmware")}}, libraries


def verify_libraries(lock, runtime):
    libraries = {}
    for key, value in lock.get("libraries", {}).items():
        path = Path(key)
        if not path.is_absolute():
            raise Problem("blocked", "locked runtime library paths must be absolute")
        if file_hash(path) != value:
            raise Problem("blocked", f"runtime library hash mismatch: {path.name}")
        libraries[path.resolve(strict=True)] = value
    engines = [p for p in libraries if p.name.startswith(ENGINE)]
    prefix = "libxrt_core" if runtime == "xrt" else "libhrx"
    if len(engines) != 1 or not any(p.name.startswith(prefix) for p in libraries):
        raise Problem("blocked", "lock must include the Qwen4 engine and selected runtime libraries")
    stock = Path("src/lib") / runtime / ENGINE
    check_runtime_blob(lock["source_sha"], stock, engines[0])
    return libraries


def check_device():
    devices = list(Path("/dev/accel").glob("accel[0-9]*"))
    if len(devices) != 1 or not devices[0].is_char_device() or not os.access(devices[0], os.R_OK | os.W_OK):
        raise Problem("blocked", "expected one accessible Linux accelerator device")
    device = devices[0]
    info = Path("/sys/class/accel") / device.name / "device"
    if not (info / "driver").exists() or (info / "driver").resolve().name != "amdxdna":
        raise Problem("blocked", "accelerator is not bound to the amdxdna driver")
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            if fd.readlink() == device:
                raise Problem("blocked", "accelerator is already open by a visible process")
        except OSError:
            continue
    return device, {"node": device.name, "driver": "amdxdna", "version": read_text("/sys/module/amdxdna/version"),
                    "firmware": read_text(info / "fw_version"), "board": read_text(info / "vbnv"),
                    "idle_check": "visible /proc + exclusive-use operator attestation"}


def host_manifest(out, groups):
    cpu = {}
    for line in (read_text("/proc/cpuinfo") or "").split("\n\n")[0].splitlines():
        key, _, value = line.partition(":")
        if key.strip() in {"vendor_id", "cpu family", "model", "model name", "stepping", "microcode"}:
            cpu[key.strip()] = value.strip()
    return {"os": platform.freedesktop_os_release().get("PRETTY_NAME", "unknown"), "kernel": platform.release(),
            "cpu": cpu, "disk_available_bytes": shutil.disk_usage(out).free,
            "memlock_bytes": resource.getrlimit(resource.RLIMIT_MEMLOCK), "memory": memory(groups),
            "power_profile": read_text("/sys/firmware/acpi/platform_profile"),
            "thread_environment": {key: os.environ[key] for key in THREAD_KEYS if key in os.environ},
            "telemetry_notes": {"driver_bo_bytes": "not exposed by stock portable telemetry",
                                "memory_channels_speed_and_bandwidth": "not measured",
                                "thermal": "only exported Linux thermal zones; empty means unavailable"}}


class OwnedServer:
    def __init__(self, command, env, cwd, groups, reserve, working_set, timeout, run_deadline, *,
                 log_path=None, memory_policy=MemoryPolicy()):
        self.started = time.monotonic()
        self.groups = groups
        self.timeout, self.run_deadline = timeout, run_deadline
        self.baseline = memory(groups)
        if not has_counters(self.baseline):
            raise Problem("pressure", "essential Linux memory telemetry is unavailable")
        if headroom(self.baseline) < reserve + working_set:
            raise Problem("pressure", "headroom fell below working set plus reserve before launch")
        self.memory_guard = MemoryGuard(self.baseline, reserve, working_set, "runtime", memory_policy)
        self.window = ("load", min(self.started + timeout, run_deadline))
        self.stage_at_failure = None
        self.measured_log_start = None
        self.final_acceptance = None
        self.forced_unload = False
        self.failed = None
        self.telemetry = [dict(self.baseline, stage="before_launch", elapsed_s=0)]
        self.stop = threading.Event()
        self.worker = None
        if log_path is None:
            self.logfile = tempfile.TemporaryFile(dir=cwd)
        else:
            self.logfile = open(log_path, "x+b", opener=lambda path, flags: os.open(path, flags, 0o600))
        try:
            self.proc = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                         stdout=self.logfile, stderr=subprocess.STDOUT)
        except BaseException:
            self.logfile.close()
            raise
        try:
            check_operator()
            self.worker = threading.Thread(target=self.monitor, daemon=True)
            self.worker.start()
        except BaseException as exc:
            # Construction failed before the caller could enter the context.
            self._shutdown()
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, Problem):
                exc.termination = self.termination
                raise
            raise Problem("monitor_error", f"could not start resource monitor: {type(exc).__name__}: {exc}",
                          termination=self.termination) from exc

    def set_stage(self, name):
        self.window = (name, min(time.monotonic() + self.timeout, self.run_deadline))

    @property
    def stage(self):
        return self.window[0]

    def observe(self, stage):
        row = memory(self.groups, self.proc.pid)
        row.update(stage=stage, elapsed_s=time.monotonic() - self.started)
        self.telemetry.append(row)
        return row

    def monitor(self):
        offset, tail = 0, ""
        try:
            while not self.stop.is_set() and self.proc.poll() is None:
                check_operator()
                now = time.monotonic()
                stage, deadline = self.window
                if now >= deadline:
                    raise Problem("timeout", f"wall-clock deadline exceeded during {stage}")
                reason = self.memory_guard.observe(self.observe(stage))
                if reason:
                    raise Problem("pressure", reason)
                previous = self.log_offset()
                text = tail + self.log(offset, previous)
                self.check_log(text)
                offset, tail = previous, text[-512:]
                self.stop.wait(0.5)
        except (Problem, OSError, ValueError) as exc:
            self.stage_at_failure = self.stage
            self.failed = exc if isinstance(exc, Problem) else Problem("monitor_error", "resource monitoring failed")
            self.forced_unload = True
            self.proc.kill()

    def check(self):
        check_operator()
        if self.failed:
            raise self.failed
        if self.proc.poll() is not None:
            raise Problem("server_exit", f"owned server exited during {self.stage} (code {self.proc.returncode})")

    def log_offset(self):
        return os.fstat(self.logfile.fileno()).st_size

    def log(self, offset=0, end=None):
        size = (self.log_offset() if end is None else end) - offset
        if size > 4 * 1024 * 1024:
            raise Problem("server_error", "owned server exceeded the diagnostic log budget")
        raw = os.pread(self.logfile.fileno(), size, offset)
        return re.sub(r"\x1b\[[0-9;]*m", "", raw.decode(errors="replace"))

    def ready(self):
        while True:
            log = self.log()
            self.check_log(log)
            self.check()
            port, tag = PORT.search(log), LOCAL_TAG.search(log)
            if port and tag and 0 < int(port[1]) <= 65535:
                return int(port[1]), tag[1], time.monotonic() - self.started, log
            time.sleep(0.05)

    @staticmethod
    def check_log(log):
        if failure := execution_failure(log):
            raise Problem(*failure)
        if DEVICE_FAILURE.search(log):
            raise Problem("device_failure", "server logged a device or allocation failure")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is not None and not self.stage_at_failure:
            self.stage_at_failure = self.stage
        self._shutdown()

    def _shutdown(self):
        try:
            self.set_stage("unload")
            requested = self.proc.poll() is None
            self.termination = {"shutdown_requested": requested, "signal": "SIGINT" if requested else None,
                                "spontaneous": not requested and not self.forced_unload}
            grace = min(5, self.timeout)
            if requested:
                self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self.forced_unload = True
                self.proc.kill()
                try:
                    self.proc.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    pass  # Unreaped is an explicit failure, never an unlimited wait.
        finally:
            self.stop.set()
            if self.worker is not None and self.worker.ident is not None:
                self.worker.join(timeout=min(5, self.timeout))
            monitoring = self.worker is not None and self.worker.is_alive()
            rc = self.proc.returncode
            success = (requested and not monitoring and not self.forced_unload and
                       rc in (0, -signal.SIGINT))
            self.termination.update(returncode=rc, forced=self.forced_unload, successful=success,
                                    reaped=rc is not None, cleanup_unresolved=rc is None or monitoring)
            if not success and self.failed is None:
                self.stage_at_failure = "unload"
                self.failed = Problem("unload_failure", f"abnormal owned server teardown: {self.termination}")
            try:
                if self.measured_log_start is not None and not self.failed:
                    try:
                        measured_log = self.log(self.measured_log_start)
                        self.check_log(measured_log)
                        self.final_acceptance = ACCEPTANCE.search(measured_log)
                    except Problem as exc:
                        self.failed = exc
                        self.stage_at_failure = "measured_request_log"
                reason = self.memory_guard.observe(self.observe("after_unload"))
                if reason and self.failed is None:
                    self.stage_at_failure = "unload"
                    self.failed = Problem("pressure", reason)
            finally:
                self.logfile.close()


def http_line(source):
    line = source.readline(64 * 1024 + 1)
    if len(line) > 64 * 1024 or not line.endswith(b"\r\n"):
        raise http.client.HTTPException("oversized or incomplete HTTP line")
    return line[:-2]


def http_fields(source):
    fields = {}
    for _ in range(100):
        line = http_line(source)
        if not line:
            return fields
        if not re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+:[\t\x20-\x7e\x80-\xff]*", line):
            raise http.client.HTTPException("invalid HTTP field")
        name, value = line.decode("latin-1").split(":", 1)
        name = name.lower()
        if name in {"content-length", "transfer-encoding", "content-type", "content-encoding"}:
            if name in fields:
                raise http.client.HTTPException("duplicate HTTP representation or framing field")
            fields[name] = value.strip(" \t")
    raise http.client.HTTPException("too many HTTP fields")


def response_head(source):
    status = re.fullmatch(rb"HTTP/(1\.[01]) ([2-5][0-9]{2}) [\t\x20-\x7e\x80-\xff]*", http_line(source))
    if not status:
        raise http.client.HTTPException("unexpected HTTP status line")
    fields = http_fields(source)
    if status[1] == b"1.0" and "transfer-encoding" in fields:
        raise http.client.HTTPException("transfer encoding requires HTTP/1.1")
    return int(status[2]), fields


def response_blocks(source, fields):
    def read_exact(remaining):
        while remaining:
            block = source.read1(min(remaining, 64 * 1024))
            if not block:
                raise http.client.IncompleteRead(b"", remaining)
            remaining -= len(block)
            yield block

    transfer = fields.get("transfer-encoding")
    length = fields.get("content-length")
    if fields.get("content-encoding", "identity").lower() != "identity":
        raise http.client.HTTPException("unsupported content encoding")
    if transfer is None:
        if not re.fullmatch(r"[0-9]{1,20}", length or ""):
            raise http.client.HTTPException("missing or invalid HTTP content length")
        yield from read_exact(int(length))
        return
    if transfer.lower() != "chunked" or length is not None:
        raise http.client.HTTPException("unsupported or ambiguous HTTP transfer framing")

    # HTTPResponse discards delimiters and accepts EOF inside the last size line or trailers.
    while True:
        size = http_line(source)
        if not re.fullmatch(rb"[0-9a-fA-F]{1,16}", size):
            raise http.client.HTTPException("invalid or unsupported chunk size")
        count = int(size, 16)
        if not count:
            if http_fields(source):
                raise http.client.HTTPException("unexpected representation or framing trailer")
            return
        yield from read_exact(count)
        if source.read(2) != b"\r\n":
            raise http.client.HTTPException("invalid chunk delimiter")


def response_lines(blocks, received):
    pending = b""
    for block in blocks:
        received(block)
        lines = (pending + block).split(b"\n")
        pending = lines.pop()
        for line in lines:
            if len(line) + 1 >= 1024 * 1024:
                raise Problem("malformed_response", "oversized SSE line")
            yield line + b"\n"
        if len(pending) >= 1024 * 1024:
            raise Problem("malformed_response", "oversized SSE line")
    if pending:
        yield pending


def request(server, port, path, body, stream=False, *, response_capture=None, probe_body=None):
    def record(event, value):
        if event == "body" and stream and getattr(server, "response_file", None):
            server.response_file.write(value)
        if response_capture is not None:
            response_capture(event, value)

    def received(block):
        record("body", block)
        server.check()

    server.check()
    start = time.monotonic()
    try:
        payload_bytes = json.dumps(body).encode()
        record("request", payload_bytes)
        head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(payload_bytes)}\r\n\r\n")
        with (socket.create_connection(("127.0.0.1", port), timeout=server.timeout * 2) as connection,
              connection.makefile("rb") as source):
            connection.sendall(head.encode("ascii") + payload_bytes)
            status, fields = response_head(source)
            content_type = fields.get("content-type", "").split(";", 1)[0].strip().lower()
            record("http", {"status": status, "content_type": content_type})
            blocks = response_blocks(source, fields)
            if stream and status == 200 and content_type == "text/event-stream":
                result = read_stream(response_lines(blocks, received), start,
                                     first_token=lambda: server.set_stage("decode"))
                result["generation_sha256"] = digest({k: v for k, v in body.items() if k not in {"model", "messages"}})
                return result
            data = bytearray() if probe_body is None else probe_body
            for block in blocks:
                data.extend(block)
                received(block)
                if len(data) > 8 * 1024 * 1024:
                    raise Problem("malformed_response", "oversized JSON response")
        if content_type != "application/json":
            raise Problem("malformed_response", "expected a JSON response")
        event = response_object(data.decode("utf-8"))
        if status != 200 or "error" in event:
            if "error" in event and ("prompt" in event or "tokens" in event):
                raise Problem("malformed_response", "ambiguous diagnostic error response")
            raise response_problem(event, status)
        if stream:
            raise Problem("malformed_response", "expected an SSE completion")
        return event
    except TimeoutError as exc:
        server.check()
        raise Problem("timeout", f"HTTP timed out during {server.stage}") from exc
    except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
        server.check()
        raise Problem("malformed_response", f"incomplete HTTP or invalid JSON during {server.stage}") from exc


def verify_loaded(server, binary, libraries, startup, bundle, args):
    pid = server.proc.pid
    if Path(f"/proc/{pid}/exe").resolve(strict=True) != binary:
        raise Problem("provenance_mismatch", "running ELF differs from the intended benchmark executable")
    mappings = read_text(f"/proc/{pid}/maps") or ""
    paths = {Path(parts[5]) for line in mappings.splitlines() if len(parts := line.split(maxsplit=5)) == 6
             and parts[5].startswith("/")}
    if not set(libraries).issubset(paths):
        raise Problem("provenance_mismatch", "locked runtime library or engine not present in the owned process maps")
    if any(p.name.startswith((ENGINE, "libxrt", "libhrx")) and p not in libraries for p in paths):
        raise Problem("provenance_mismatch", "unlocked Qwen4 engine or runtime library in the owned process maps")
    draft = re.search(r"DFlash2 drafter loaded from (.+)", startup)
    catalog = CONFIG_PATH.search(startup)
    if not draft or Path(draft[1].strip()).resolve() != args.draft_dir.resolve():
        raise Problem("fallback", "no matching DFlash2 drafter-load proof")
    if not catalog or Path(catalog[1].strip()).resolve() != (args.assets / "model_list.json").resolve():
        raise Problem("provenance_mismatch", "server did not log the pinned catalog path")
    overlay = bundle["overlay_folder"]
    if args.target_dir.name != overlay and f"on the kernels of {overlay} (--xclbin-folder)" not in startup:
        raise Problem("provenance_mismatch", "server did not confirm the requested overlay folder")
    return {"executable_verified": True, "runtime": bundle["runtime"], "drafter_load_verified": True,
            "libraries_sha256": {p.name: v for p, v in libraries.items()},
            "overlay_sha256": bundle["overlays_sha256"],
            "overlay_evidence": "explicit verified asset root and kernel folder; draft load confirms verify overlay"}


def payload(tag, text):
    return {"model": tag, "messages": [{"role": "system", "content": "Respond to the final request."},
                                        {"role": "user", "content": text}], "think": SAMPLING["think"]}


def completion(server, port, prompt, seed, budget, *, response_capture=None):
    return request(server, port, "/v1/chat/completions", {**prompt, **SAMPLING, "seed": seed,
                   "max_tokens": budget, "stream": True, "stream_options": {"include_usage": True}}, stream=True,
                   **({"response_capture": response_capture} if response_capture is not None else {}))


def pinned_prompt_renderer(target):
    try:
        from jinja2 import StrictUndefined, TemplateError, __version__
        from jinja2.sandbox import SandboxedEnvironment
    except ImportError as exc:
        raise Problem("blocked", "offline pinned-template rendering requires Jinja2") from exc
    path = target / "chat_template.jinja"
    try:
        template = SandboxedEnvironment(undefined=StrictUndefined).from_string(path.read_text(encoding="utf-8"))
    except (TemplateError, OSError, UnicodeError) as exc:
        raise Problem("blocked", "could not compile the verified chat template") from exc

    def render(prompt):
        try:
            return template.render(messages=prompt["messages"], tools=[], add_generation_prompt=True,
                                   reasoning_effort="high" if prompt["think"] else "off")
        except TemplateError as exc:
            raise Problem("count_mismatch", "verified chat template could not render the benchmark messages") from exc

    return render, {"sha256": file_hash(path), "jinja2_version": __version__}


def prompt_renderer(server, port, tag, args, tokenize, row):
    @contextmanager
    def probe_response(path, body):
        received = bytearray()

        try:
            yield request(server, port, path, body, probe_body=received)
        except Problem:
            if getattr(server, "response_file", None):
                server.response_file.write(received)
                row["failed_probe"] = path
            raise

    def render(text):
        with probe_response("/apply-template", payload(tag, text)) as event:
            preview = event.get("prompt")
            if not isinstance(preview, str) or not preview:
                raise Problem("malformed_response", "template preview lacked rendered text")
            try:
                preview.encode("utf-8")
            except UnicodeError as exc:
                raise Problem("malformed_response", "invalid template text") from exc
            return preview

    try:
        probe = render("Tokenizer parity check: Café and 2048.")
    except Problem as exc:
        pinned = getattr(args, "pinned_renderer", None)
        if exc.status != "prompt_diagnostics_unavailable" or pinned is None:
            raise
        if row.pop("failed_probe", None):
            server.response_file.seek(0)
            server.response_file.truncate()
        row["prompt_evidence"] = "pinned_template_and_server_usage"
        return lambda text: pinned(payload(tag, text))
    with probe_response("/tokenize", {"model": tag, "content": probe}) as event:
        server_ids = event.get("tokens")
        if not isinstance(server_ids, list) or not server_ids or any(type(n) is not int or n < 0 for n in server_ids):
            raise Problem("malformed_response", "invalid tokenizer probe IDs")
        if server_ids != tokenize(probe):
            raise Problem("count_mismatch", "server and pinned offline tokenizer disagree on the rendered probe")
    return render


def measure(server, port, tag, case, args, tokenize, row):
    server.set_stage("prompt_counting")
    render = prompt_renderer(server, port, tag, args, tokenize, row)
    text, ids = exact_prompt(render, tokenize, case.input_tokens, args.seed, case.workload)
    row.setdefault("prompt_evidence", "server_template_and_tokenizer_probe")
    prompt = payload(tag, text)
    row.update(rendered_prompt_tokens=len(ids), rendered_id_sha256=digest(ids),
               payload_sha256=digest({k: v for k, v in prompt.items() if k != "model"}))
    if case.kind == "warm":
        server.set_stage("warmup_prefill")
        offset = server.log_offset()
        prime = completion(server, port, prompt, args.seed, 1)
        prime_log = server.log(offset)
        server.check_log(prime_log)
        usage = prime["usage"]
        if usage.get("prompt_tokens") != len(ids) or usage.get("completion_tokens") != 1 or ACCEPTANCE.search(prime_log):
            raise Problem("warmup_failed", "one-token warmup did not leave an attributable live prefix")
        if getattr(server, "response_file", None):
            server.response_file.seek(0)
            server.response_file.truncate()
        row["warmup"] = {"generated_tokens": 1, "excluded_from_summary": True, "spec_cycles_reported": False}
    offset = server.measured_log_start = server.log_offset()
    server.set_stage("prefill")
    try:
        result = completion(server, port, prompt, args.seed, case.budget)
    except Problem as exc:
        server.check_log(server.log(offset))
        if case.kind == "boundary" and exc.context_counts == (case.input_tokens, 0, case.context):
            row.update(status="boundary_observed", reason=str(exc), finish_reason="context_refusal",
                       observed_context_capacity=case.context, refused_prompt_tokens=case.input_tokens)
            return
        raise
    request_log = server.log(offset)
    row.update(assess(case, result, request_log))
    server.check_log(request_log)
    capacity = result["usage"].get("max_kv_token_capacity")
    row["observed_context_capacity"] = capacity if type(capacity) is int else None
    if row["observed_context_capacity"] != case.context:
        raise Problem("context_mismatch", "server reported a different context allocation")


def run_case(args, case, bundle, libraries, groups, tokenize, deadline, config):
    row = case.row()
    row["configuration_sha256"] = config
    command = serve_command(args.flm_bin, args.target_dir, bundle["overlay_folder"], case.context, row["prefix_slots"])
    command.extend(("--prefill-chunk-len", str(bundle["prefill_chunk"])))
    if case.kind == "warm":
        command.extend(("--prefix-cache-mb", str(WARM_CACHE_GIB * 1024)))
    env = server_env(os.environ, args.assets, args.draft_dir, case.mode)
    phase = "pre_launch"
    server = None
    try:
        check_operator()
        check_device()
        if time.monotonic() >= deadline:
            raise Problem("timeout", "total run deadline exceeded before launch")
        row["memory_admission"] = []
        qualify_memory(args, groups, deadline, row["memory_admission"])
        check_device()
        log_path = args.out / f"{row['case_id']}.server.log" if args.capture_server_logs else None
        with OwnedServer(command, env, args.out, groups, args.reserve_gib * GIB, args.working_set_gib * GIB,
                         args.timeout_s, deadline, log_path=log_path, memory_policy=args.memory_policy) as server:
            if log_path is not None:
                row["server_log"] = log_path.name
            port, tag, load, startup = server.ready()
            row["timings_s"] = {"process_start_to_ready": load}
            row["load_evidence"] = verify_loaded(server, args.flm_bin, libraries, startup, bundle, args)
            phase = "after_load"
            response_path = args.out / (row["case_id"] + ".response.body")
            with open(response_path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as server.response_file:
                row["raw_response"] = response_path.name
                measure(server, port, tag, case, args, tokenize, row)
            row.setdefault("timings_s", {})["process_start_to_ready"] = load
        check_operator()
        if server.failed:
            raise server.failed
        # Shutdown-only statistics can contradict plain, never establish speculative success.
        if case.mode == "plain" and server.final_acceptance and row.get("speculation"):
            reconcile_mode(case, row, server.final_acceptance)
    except Problem as exc:
        row.update(status=exc.status, reason=str(exc), failure_phase=phase,
                   failure_stage=server.stage_at_failure if server else "pre_launch")
        if exc.termination is not None:
            row.update(termination=exc.termination, failure_phase="after_spawn", failure_stage="monitor_start")
            if log_path is not None:
                row["server_log"] = log_path.name
    except (OSError, ValueError) as exc:
        row.update(status="runner_error", reason=type(exc).__name__, failure_phase=phase)
    if row.get("status") in {"fallback", "chooser_mismatch"}:
        row["speculation"] = {**(row.get("speculation") or {}), "failure": row["status"]}
    if server:
        row["telemetry"] = server.telemetry
        row["memory_contamination"] = sorted(server.memory_guard.contamination)
        row["termination"] = server.termination
        if not server.termination["successful"] and row["status"] != "interrupted" and server.failed:
            row.update(status=server.failed.status, reason=str(server.failed), failure_stage=server.stage_at_failure)
    if row.get("raw_response") and row.get("status") in {"ok", "boundary_observed"}:
        (args.out / row.pop("raw_response")).unlink()
    return row


def diagnostics(args, deadline):
    results = {}
    env = server_env(os.environ, args.assets, args.draft_dir, "spec")
    for action, flags in (("help", []), ("version", ["--json"]), ("validate", ["--json"])):
        left = min(args.timeout_s, deadline - time.monotonic())
        if left <= 0:
            raise Problem("blocked", "run deadline exceeded during binary diagnostics")
        try:
            proc = subprocess.run([str(args.flm_bin), action, *flags], cwd=args.out, env=env,
                                  stdin=subprocess.DEVNULL, capture_output=True, timeout=left)
        except subprocess.TimeoutExpired as exc:
            raise Problem("blocked", f"exact executable timed out during {action}") from exc
        results[action] = {"exit_code": proc.returncode, "stdout_sha256": hashlib.sha256(proc.stdout).hexdigest(),
                           "stderr_sha256": hashlib.sha256(proc.stderr).hexdigest()}
        if proc.returncode:
            raise Problem("blocked", f"exact executable did not pass {action}")
        if action == "help":
            flags = (b"--model-dir", b"--family", b"--xclbin-folder", b"--ctx-len", b"--prefix-slots", b"--port")
            if not all(flag in proc.stdout for flag in flags):
                raise Problem("blocked", "exact executable help lacks required serve options")
        if action == "version":
            match = re.search(rb'"version"\s*:\s*"([\w.+-]+)"', proc.stdout)
            if not match:
                raise Problem("blocked", "exact executable version response could not be verified")
            results[action]["version"] = match[1].decode()
    return results


def provision(args, manifest, groups):
    if not args.authorize_idle_npu:
        raise Problem("blocked", "execution requires explicit exclusive-use NPU authorization")
    if not all((args.target_dir, args.draft_dir, args.assets, args.artifact_lock)):
        raise Problem("blocked", "execution requires the local target, draft, bundle assets and artifact lock")
    if not all((args.working_set_gib, args.reserve_gib, args.timeout_s, args.run_timeout_s)):
        raise Problem("blocked", "execution requires explicit working-set, reserve, stage and run budgets")
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise Problem("blocked", "execution requires a loopback-only network namespace (Docker --network none)")
    manifest["network_policy"] = "loopback_only"
    if not groups or not has_counters(manifest["host"]["memory"]):
        raise Problem("blocked", "cannot observe the Linux cgroup or system memory pressure")
    reserve = args.reserve_gib * GIB
    budget = args.working_set_gib * GIB
    if manifest["host"]["disk_available_bytes"] < GIB or headroom(memory(groups)) < budget + reserve:
        raise Problem("blocked", "insufficient disk space or memory budget plus reserve")
    with args.flm_bin.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise Problem("blocked", "execution requires the exact Linux ELF, not a launcher or shell wrapper")
    _, manifest["accelerator"] = check_device()
    bundle, libraries = verify_bundle(args, manifest["binary"]["sha256"])
    manifest["bundle"] = bundle
    bundle["libraries_sha256"] = {p.name: oid for p, oid in libraries.items()}
    # This floor is not peak memory: the operator must also budget BOs, scratch and working pages.
    floor = bundle["package_bytes"] + max(args.contexts) * CONTEXT_BYTES_PER_TOKEN_ALLOWANCE
    if args.warm:
        floor += WARM_CACHE_GIB * GIB
    if budget < floor:
        raise Problem("blocked", "working-set budget does not cover package bytes and a context-state allowance")
    try:
        from tokenizers import Tokenizer, __version__
    except ImportError as exc:
        raise Problem("blocked", "offline Hugging Face tokenizers is not installed") from exc
    tokenizer = Tokenizer.from_file(str(args.target_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    manifest["offline_tokenizer_version"] = __version__
    if args.allow_pinned_template:
        if "chat_template.jinja" not in bundle["target"]["files"]:
            raise Problem("blocked", "offline rendering requires a pinned chat template")
        args.pinned_renderer, manifest["offline_template_renderer"] = pinned_prompt_renderer(args.target_dir)
    deadline = time.monotonic() + args.run_timeout_s
    manifest["memory_admission"] = []
    qualify_memory(args, groups, deadline, manifest["memory_admission"])
    check_device()
    manifest["binary"]["diagnostics"] = diagnostics(args, deadline)
    return bundle, libraries, lambda text: tokenizer.encode(text, add_special_tokens=False).ids, deadline


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flm-bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="empty output directory outside the checkout")
    parser.add_argument("--contexts", default=CONTEXTS, type=lambda s: tuple(map(int, s.split(","))))
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output-budget", type=positive_int, default=32)
    parser.add_argument("--workload", choices=WORKLOADS, help="run just this workload (default: both)")
    parser.add_argument("--warm", action="store_true", help="also repeat the same prompt after a one-token primer")
    parser.add_argument("--no-boundaries", action="store_true")
    parser.add_argument("--capture-server-logs", action="store_true", help="keep private raw server logs in --out")
    parser.add_argument("--memory-policy", type=Path, help="JSON overrides for rate-based memory policy defaults")
    parser.add_argument("--strict-swap", action="store_true", help="abort on any sampled system swap I/O")
    parser.add_argument("--allow-pinned-template", action="store_true",
                        help="use the pinned text template when the frontend explicitly lacks prompt diagnostics")
    parser.add_argument("--direct-model-hash", action="store_true",
                        help="verify every LFS model byte via Linux direct I/O without filling page cache")
    parser.add_argument("--enclosing-cgroup", type=Path, help="job leaf on a full host cgroup2 mount")
    parser.add_argument("--execute", action="store_true", help="opt in to starting the verified binary")
    parser.add_argument("--authorize-idle-npu", action="store_true", help="attest permission and exclusive NPU access")
    for path in ("target-dir", "draft-dir", "assets", "artifact-lock"):
        parser.add_argument(f"--{path}", type=Path)
    for key in ("working-set-gib", "reserve-gib", "timeout-s", "run-timeout-s"):
        parser.add_argument(f"--{key}", type=positive_int)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2 ** 64:
        parser.error("seed must be an unsigned 64-bit integer")
    if not args.flm_bin.is_absolute():
        parser.error("--flm-bin must be an absolute path")
    for attr in ("flm_bin", "out", "target_dir", "draft_dir", "assets", "artifact_lock"):
        path = getattr(args, attr)
        if path is not None:
            setattr(args, attr, path.resolve())
    if args.out == ROOT or ROOT in args.out.parents:
        parser.error("--out must be outside the checkout")
    try:
        policy = json.loads(args.memory_policy.read_text()) if args.memory_policy else {}
        if not isinstance(policy, dict):
            raise ValueError("memory policy must be a JSON object")
        args.memory_policy = MemoryPolicy.configured(policy, strict_swap=args.strict_swap)
        workloads = (args.workload,) if args.workload else WORKLOADS
        cases = plan(args.contexts, args.repetitions, args.output_budget, args.warm, not args.no_boundaries,
                     workloads=workloads)
        args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise ValueError("--out must be empty")
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    return args, cases


def add_evidence(stream, samples, row):
    stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
    stream.flush()
    samples.append(row)


def run_sweep(args, cases, prepared, groups, manifest, stream):
    samples = []
    config = digest({"bundle": manifest["bundle"], "policy": manifest["policy"],
                     "runner": manifest["benchmark_runner"], "renderer": manifest.get("offline_template_renderer"),
                     "threads": manifest["host"]["thread_environment"],
                     "tokenizer": manifest["offline_tokenizer_version"]}) if prepared else None
    stop = None
    for case in cases:
        if manifest["status"] != "ready" or stop:
            status = "skipped" if stop else manifest["status"]
            row = dict(case.row(), status=status, reason=stop or manifest["reason"], configuration_sha256=config)
        else:
            row = run_case(args, case, *prepared[:2], groups, *prepared[2:], config)
            if row["status"] not in {"ok", "boundary_observed", "spec_unconfirmed", "cache_mismatch", "warmup_failed"}:
                stop = f"stopped after {row['case_id']}: {row['status']}"
        add_evidence(stream, samples, row)
    return samples


def main(argv=None, *, experiment=None):
    with operator_signals():
        return _main(argv, experiment)


def _main(argv, experiment):
    args, cases = arguments(argv)
    groups = cgroups(args.enclosing_cgroup)
    manifest = {"schema_version": 1, "status": "planned", "reason": "plan only; --execute was not provided",
                "benchmark_runner": runner_identity(experiment), "cases": [asdict(c) for c in cases],
                "host": host_manifest(args.out, groups),
                "policy": {"seed": args.seed, "prompt_generator_version": 1, "sampling": SAMPLING,
                           "model": DRAFT, "cold_prefix_slots": 0, "warm_prefix_slots": 1,
                           "capture_server_logs": args.capture_server_logs,
                           "allow_pinned_template": args.allow_pinned_template,
                           "memory_pressure": asdict(args.memory_policy),
                           "warm_prefix_cache_gib": WARM_CACHE_GIB, "server_power_mode": "no_override_on_linux",
                           "working_set_gib": args.working_set_gib, "reserve_gib": args.reserve_gib,
                           "stage_timeout_s": args.timeout_s, "run_timeout_s": args.run_timeout_s,
                           "units": {"time": "seconds", "memory": "bytes", "swap_io": "pages"}}}
    prepared = None
    try:
        if not os.access(args.flm_bin, os.X_OK) or not args.flm_bin.is_file():
            raise Problem("blocked", "exact benchmark executable is missing or not executable")
        manifest["binary"] = {"sha256": file_hash(args.flm_bin),
                              "realpath_sha256": hashlib.sha256(os.fsencode(args.flm_bin)).hexdigest()}
        if args.execute:
            prepared = provision(args, manifest, groups)
            manifest.update(status="ready", reason=None)
    except Problem as exc:
        manifest.update(status=exc.status, reason=str(exc))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
        manifest.update(status="blocked", reason=f"invalid or inaccessible preflight input ({type(exc).__name__})")
    with (args.out / "manifest.json").open("x") as output:
        json.dump(manifest, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    with (args.out / "samples.jsonl").open("x") as output:
        samples = run_sweep(args, cases, prepared, groups, manifest, output)
    with (args.out / "pair-qualification.json").open("x") as output:
        json.dump({key: pair_disposition(pair) for key, pair in paired(samples).items()}, output, indent=2)
    with (args.out / "summary.csv").open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summarize(samples))
    if manifest["status"] == "planned":
        return 0
    if manifest["status"] != "ready" or any(r["status"] not in {"ok", "boundary_observed"} or
                                            r.get("memory_contamination") for r in samples):
        print("Baseline incomplete; see the manifest and sample statuses.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
