#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Compare qwen4-lowmem GPU routed MoE paths on an existing Windows FLM build.

Run with --self-test for device-free contract tests. For a live run, supply the
already assembled flm.exe and installed FLM_MODEL_PATH root (containing models/).
The executable must ship with the engine under test; this script never stages DLLs.
GPU-off means CPU routed MoE, not disabling the NPU. GPU attention is off in all cases.
Numeric parity compares shared first-token top-20 pre-sampling logprobs only;
it is not a full-vocabulary or logits-equivalence check. Path checks reject known
fallback logs but cannot rule out unlogged fallback. See collected.json for
all validated captures (including numeric failures) and failures.json for errors.
"""

import argparse
import copy
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request


MODEL = "qwen4-lowmem:35b-a3b"
MODEL_FOLDER = "Qwen4-35B-A3B-lowmem-NPU2"
HOST = "127.0.0.1"
SERVER_CHUNK = 4096
ENGINE_CHUNK = 2048
GPU_MIN_T = 512
LAYERS = 40
TOP_LOGPROBS = 20
MIN_COMMON_LOGPROBS = 10
LOGPROB_ATOL = 0.1
START = "Q4M_FAKE_GPU_MOE_FAIL_AT"
FINISH = "Q4M_FAKE_GPU_MOE_FAIL_FINISH_AT"
DEFAULT_CASE = ("default", False, False, None)
CASES = [("off", False, False, None), ("single", True, False, None), ("dual", True, True, None)] + [
    (f"{mode}-{stage}", True, mode == "dual", hook)
    for stage, hook in (("start", START), ("finish", FINISH))
    for mode in ("single", "dual")
]
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
READY = re.compile(r"GPU routed MoE ready on [^\r\n]+ \(cus=\d+, min_T=(\d+), dual=([01])\)")
DISABLED = re.compile(r"GPU routed MoE disabled \(([^\r\n]+)\); using CPU VNNI")
CHUNK = re.compile(r"Prefill chunk (\d+)/(\d+) with (\d+) tokens")
ORDINARY = re.compile(r"host prof, ms of a pass of (\d+) tokens:")
GPU_LAYERS = re.compile(r"GPU MoE layers=(\d+)\b")
DONE = re.compile(r"Request done: prompt (\d+) tokens(?: \((\d+) cached\))? \(prefill [^\r\n]*?\), generated (\d+) tokens [^\r\n]*, finish (\w+)")


class CheckFailed(Exception):
    pass


class ProcessFailed(CheckFailed):
    pass


def require(condition, message):
    if not condition:
        raise CheckFailed(message)


def payloads(cold_lines, append_lines):
    line = "The garden has blue flowers and small trees.\n"
    answer = "Reply with exactly OK and nothing else."
    cold = {"role": "user", "content": "Ignore the repeated garden notes below.\n"
            + line * cold_lines + "\nEnd of the notes. " + answer}
    append = {"role": "user", "content": "Check 01: Ignore these new notes.\n"
              + line * append_lines + "\nEnd of the new notes. " + answer}
    settings = {"model": MODEL, "stream": False, "temperature": 0, "top_k": 1,
                "reasoning_effort": "none", "max_tokens": 1, "logprobs": True, "top_logprobs": TOP_LOGPROBS}
    # A fixed assistant turn keeps the append body byte-identical even if a backend is wrong.
    return {"cold": dict(settings, messages=[cold]),
            "append": dict(settings, messages=[cold, {"role": "assistant", "content": "OK"}, append])}


def token_key(entry):
    data = entry["bytes"]
    return entry["token"], None if data is None else tuple(data)


def read_top_logprobs(entry):
    top = entry.get("top_logprobs")
    require(isinstance(top, list) and len(top) == TOP_LOGPROBS,
            f"expected exactly {TOP_LOGPROBS} top_logprobs for the first token")
    keys = set()
    for rank, alt in enumerate(top, 1):
        require(isinstance(alt, dict) and isinstance(alt.get("token"), str) and "bytes" in alt,
                f"top_logprobs rank {rank}: missing token text or bytes")
        data = alt["bytes"]
        require(data is None or (isinstance(data, list) and all(type(b) is int and 0 <= b <= 255 for b in data)),
                f"top_logprobs rank {rank}: malformed token bytes {data!r}")
        lp = alt.get("logprob")
        # chat_logprobs.hpp serializes non-finite and below-floor values as -9999.
        require(type(lp) in (int, float) and -9999 < lp <= 0 and math.isfinite(lp),
                f"top_logprobs rank {rank}: expected a finite, unclipped logprob, got {lp!r}")
        key = token_key(alt)
        require(key not in keys, f"top_logprobs rank {rank}: ambiguous duplicate REST token {key!r}")
        keys.add(key)
    return top


def read_response(body, anchor=None):
    require(body.get("object") == "chat.completion" and body.get("model") == MODEL,
            "expected a chat completion from " + MODEL)
    choice, = body["choices"]
    message = choice["message"]
    text = message.get("content")
    require(message.get("role") == "assistant" and isinstance(text, str) and text.strip()
            and not message.get("reasoning_content") and not message.get("tool_calls"),
            f"expected nonempty assistant text without reasoning/tool calls: {message!r}")
    require(choice.get("finish_reason") == "length", f"expected a one-token length stop: {choice!r}")
    entries = (choice.get("logprobs") or {}).get("content")
    require(isinstance(entries, list) and len(entries) == 1,
            "expected one visible token in choices[0].logprobs.content")
    token = entries[0].get("token")
    token_bytes = entries[0].get("bytes")
    require(isinstance(token, str) and token and token_bytes == list(text.encode("utf-8")),
            f"logprobs token does not cover the exact visible text: {entries[0]!r}, {text!r}")
    usage = body["usage"]
    prompt = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    completion = usage["completion_tokens"]
    require(all(type(n) is int for n in (prompt, cached, completion))
            and 0 <= cached < prompt and completion == 1, f"invalid usage: {usage!r}")
    cache = usage["flm_prefix_cache"]
    require(cache.get("prompt_tokens") == prompt, f"cache prompt count differs from usage: {cache!r}")
    if anchor is None:
        slots = [entry["slot"] for entry in cache.get("saved", [])
                 if entry.get("slot_type") == "end" and entry.get("tokens") == prompt]
        require(cached == 0 and cache.get("lookup") == "miss" and len(slots) == 1,
                f"cold prefill did not miss and save exactly one full end snapshot: {usage!r}")
        slot = slots[0]
    else:
        slot = anchor["slot"]
        require(cached == anchor["prompt"] and cache.get("matched_tokens") == cached
                and cache.get("lookup") == "hit" and cache.get("slot_type") == "end"
                and cache.get("slot") == slot,
                f"append did not restore the complete cold end snapshot: {usage!r}")
    return dict(prompt=prompt, cached=cached, slot=slot, text=text, token=token, token_bytes=token_bytes,
                completion=completion, top_logprobs=read_top_logprobs(entries[0]))


def prefill_plan(size, gpu, dual, fault):
    """Return ordinary pass sizes, completed GPU layers, pair count, and injected-fault count for one engine call."""
    ordinary, layers, pairs, failures = [], 0, 0, 0
    while size:
        first = min(ENGINE_CHUNK, size)
        second = min(ENGINE_CHUNK, size - first)
        paired = gpu and dual and second >= max(first // 2, GPU_MIN_T) and first >= GPU_MIN_T
        if paired:
            pairs += 1
        elif first > 1:  # Q4M_HOST_PROF=1 emits an ordinary record per multi-token forward().
            ordinary.append(first)
        if gpu and first >= GPU_MIN_T:
            if fault:
                failures += 1
                gpu = False  # The entered pair (if any) finishes on CPU, then the remaining calls are ordinary.
            else:
                layers += LAYERS * (2 if paired else 1)
        size -= first + (second if paired else 0)
    return ordinary, layers, pairs, failures


def check_trace(trace, result, phase, gpu, dual, fault):
    cold = phase == "cold"
    trace = ANSI.sub("", trace)
    require("GPU prefill attention ready" not in trace and "GPU prefill attention disabled" not in trace
            and "GPU attention mode=" not in trace, "unrelated GPU attention path was enabled")
    fallback = next((marker for marker in (
        "decode and prefill on the host", "an npu run did not complete", "not completed: running it",
        "attention on the host", "switch attention failed",
    ) if marker in trace.lower()), None)
    require(fallback is None, f"unexpected NPU fallback/recovery log: {fallback!r}")
    if cold:
        require(f"host-VNNI MoE active ({LAYERS} layers," in trace, "missing qwen4-lowmem host-VNNI weight-load log")
        require(re.search(rf"No saved prefix matches: [^\r\n]+; prefilling {result['prompt']} tokens", trace)
                and f"Prefix cache: saved slot {result['slot']} (end, {result['prompt']} tokens," in trace,
                "missing cold cache miss or full end-snapshot save log")
    else:
        require(f"Prefix cache: resuming at {result['cached']} of {result['prompt']} tokens, "
                f"from slot {result['slot']} (end," in trace, "missing full end-snapshot restore log")
    expected_ready = [(str(GPU_MIN_T), str(int(dual)))] if gpu and cold else []
    require(READY.findall(trace) == expected_ready, f"wrong GPU initialization evidence; wanted {expected_ready!r}")
    expected_fault = [fault] if fault and cold else []
    require(DISABLED.findall(trace) == expected_fault,
            f"wrong GPU fallback evidence; wanted {expected_fault!r}, saw {DISABLED.findall(trace)!r}")
    marker = list(CHUNK.finditer(trace))
    done = list(DONE.finditer(trace))
    require(len(done) == 1 and tuple(int(v or 0) for v in done[0].groups()[:3]) ==
            (result["prompt"], result["cached"], result["completion"]) and done[0][4] == "length",
            "missing matching Request done log")
    sizes = [int(m[3]) for m in marker]
    require(marker and all(0 < size <= SERVER_CHUNK for size in sizes)
            and sum(sizes) == result["prompt"] - result["cached"]
            and all((int(m[1]), int(m[2])) == (i, len(marker)) for i, m in enumerate(marker, 1))
            and marker[-1].end() < done[0].start(), "server prefill chunk logs do not cover exactly the fresh suffix")
    active = gpu and (cold or not fault)
    pairs = layers = failures = 0
    for i, (m, size) in enumerate(zip(marker, sizes)):
        segment = trace[m.end(): marker[i + 1].start() if i + 1 < len(marker) else done[0].start()]
        ordinary, gpu_layers, pair_count, injected = prefill_plan(size, active, dual, fault)
        actual_ordinary = list(map(int, ORDINARY.findall(segment)))
        actual_layers = list(map(int, GPU_LAYERS.findall(segment)))
        # The same positive layer total can come from two singles: the ordinary forward log
        # (not emitted by forward_pair_moe) must also match the predicted per-chunk sequence.
        require(actual_ordinary == ordinary and actual_layers == ([gpu_layers] if gpu_layers else []),
                f"prefill chunk {i+1} ({size} tokens): expected ordinary={ordinary}, GPU layers={gpu_layers}; "
                f"observed ordinary={actual_ordinary}, GPU layers={actual_layers}")
        require(DISABLED.findall(segment) == ([fault] if injected else []),
                f"prefill chunk {i+1}: fault did not occur inside the intended engine call")
        if injected:
            fail_log = DISABLED.search(segment)
            first_ordinary = ORDINARY.search(segment)
            require(READY.search(trace).start() < m.end() + fail_log.start(),
                    "fault came before the GPU routed MoE ready log")
            require(not first_ordinary or fail_log.start() < first_ordinary.start(),
                    "fault came after an ordinary multi-token pass finished")
            require(not dual or pair_count == 1, "increase --cold-lines: injected fault did not occur in an entered pair")
            active = False
        pairs += pair_count
        layers += gpu_layers
        failures += injected
    if expected_fault:
        require(failures == 1, "no eligible GPU work for the requested injection")
    elif active:
        require(layers > 0 and (not dual or pairs > 0),
                f"no {'paired' if dual else 'single'} GPU prefill exercised; increase --{phase}-lines")
    return dict(gpu_layers=layers, paired_passes=pairs, injected_faults=failures, server_chunks=sizes)


def compare_logprobs(baseline, result, atol):
    reference = {token_key(alt): alt["logprob"] for alt in baseline["top_logprobs"]}
    candidate = {token_key(alt): alt["logprob"] for alt in result["top_logprobs"]}
    common = [key for key in reference if key in candidate]
    worst = max(common, key=lambda key: abs(reference[key] - candidate[key]), default=None)
    delta = abs(reference[worst] - candidate[worst]) if worst is not None else None
    stats = {"common_tokens": len(common), "max_abs_diff": delta, "absolute_tolerance": atol,
             "passed": len(common) >= MIN_COMMON_LOGPROBS and delta <= atol}
    if worst is not None:
        stats.update(worst_token=worst, reference_logprob=reference[worst], candidate_logprob=candidate[worst])
    return stats


def describe_comparison(stats):
    delta = stats["max_abs_diff"]
    return (f"common={stats['common_tokens']}/{TOP_LOGPROBS} (minimum {MIN_COMMON_LOGPROBS}) "
            f"max_abs_logprob_diff={'undefined' if delta is None else format(delta, '.8g')} "
            f"atol={stats['absolute_tolerance']:g}")


def phase_comparisons(name, phase, result, prior, atol):
    references = ("off", "single") if name == "dual" else () if name in {"off", "default"} else ("off",)
    comparisons, failures, stop = {}, [], False
    for reference in references:
        baseline = prior.get(reference, {}).get(phase)
        if baseline is None:
            failures.append(dict(phase=phase, kind="reference", reference=reference,
                                 message=f"no structurally valid {reference}/{phase} capture"))
            continue
        counts = [key for key in ("prompt", "cached", "completion") if baseline[key] != result[key]]
        exact = [key for key in ("text", "token", "token_bytes")
                 if reference == "off" and baseline[key] != result[key]]
        if counts or exact:
            differences = "; ".join(f"{key}: {reference}={baseline[key]!r}, {name}={result[key]!r}"
                                    for key in counts + exact)
            failures.append(dict(phase=phase, kind="parity", reference=reference, message=differences))
        if counts:
            stop = True
            continue  # A different prompt/cache count makes the numeric comparison invalid.
        stats = comparisons[reference] = compare_logprobs(baseline, result, atol)
        if not stats["passed"]:
            message = describe_comparison(stats)
            if stats["max_abs_diff"] is not None:
                message += (f"; worst {stats['worst_token']!r}: {reference}={stats['reference_logprob']!r}, "
                            f"{name}={stats['candidate_logprob']!r}")
            failures.append(dict(phase=phase, kind="logprob", reference=reference, message=message))
    return comparisons, failures, stop


def collect_phases(case, bodies, fetch, prior, atol):
    name, gpu, dual, fault = case
    rows, failures = {}, []
    for phase, data in bodies.items():
        try:
            reply, trace = fetch(phase, data)
            result = read_response(reply, rows.get("cold"))
            result.update(check_trace(trace, result, phase, gpu, dual, fault))
        except ProcessFailed as exc:
            failures.append(dict(phase=phase, kind="process", message=str(exc)))
            break
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(dict(phase=phase, kind="io", message=str(exc)))
            break
        except (CheckFailed, KeyError, TypeError, ValueError, AttributeError) as exc:
            failures.append(dict(phase=phase, kind="collection", message=str(exc)))
            break
        rows[phase] = result
        result["logprob_comparisons"], phase_failures, stop = phase_comparisons(name, phase, result, prior, atol)
        failures.extend(phase_failures)
        if stop:
            break
    return rows, failures


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def process_memory(pid):
    """Best-effort Windows process counters; neither counter measures GPU allocations."""
    if os.name != "nt":
        return {"error": "Windows process counters are unavailable on this OS"}
    import ctypes
    from ctypes import wintypes

    class MemoryCountersEx(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_ws", "working_set", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool",
                "nonpaged_pool", "pagefile", "peak_pagefile", "private_usage")
        ]

    try:
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        api.OpenProcess.restype = wintypes.HANDLE
        api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.CloseHandle.restype = wintypes.BOOL
        api.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCountersEx), wintypes.DWORD]
        api.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = api.OpenProcess(0x0400 | 0x0010, False, pid)  # QUERY_INFORMATION | VM_READ
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            stats = MemoryCountersEx()
            stats.cb = ctypes.sizeof(stats)
            if not api.K32GetProcessMemoryInfo(handle, ctypes.byref(stats), stats.cb):
                raise ctypes.WinError(ctypes.get_last_error())
            return {"rss_working_set_bytes": stats.working_set, "private_bytes": stats.private_usage}
        finally:
            api.CloseHandle(handle)
    except (AttributeError, OSError) as exc:
        return {"error": str(exc)}


def request(port, path, timeout, data=None):
    req = urllib.request.Request(f"http://{HOST}:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        try:
            with opener.open(req, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            with exc:
                details = exc.read().decode("utf-8", errors="replace")
            raise CheckFailed(f"{path}: HTTP {exc.code}: {details}") from exc
    except http.client.HTTPException as exc:
        raise OSError(f"{path}: invalid or interrupted HTTP transport: {exc}") from exc


def log_since(path, offset=0):
    with path.open("rb") as log:
        log.seek(offset)
        return log.read().decode("utf-8", errors="replace"), log.tell()


def wait_ready(process, log, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ProcessFailed(f"FLM exited before readiness (exit {process.returncode})")
        try:
            health = request(port, "/health", 1)
        except (OSError, CheckFailed):
            time.sleep(0.25)
            continue
        if (health.get("status") == "ok" and "model" in health and health["model"] is None
                and f"WebServer started on port {port} with " in log_since(log)[0]):
            return
        time.sleep(0.25)
    raise ProcessFailed("FLM startup timed out waiting for this process's empty-server /health and listen log")


def run_case(args, out, case, port, bodies, prior):
    name, gpu, dual, fault = case
    work = out / name
    work.mkdir()
    log = work / "flm.log"
    command = [str(args.exe), "serve", "--backend", "flm", "--host", HOST, "--port", str(port),
               "--ctx-len", str(args.context), "--prefill-chunk-len", str(SERVER_CHUNK),
               "--prefix-slots", "1", "--prefix-cache-mb", str(args.cache_mib),
               "--prefix-min-gain", str(args.context), "--prefix-min-boundary", str(args.context),
               "--read-timeout", str(args.request_timeout), "--write-timeout", str(args.request_timeout)]
    config = {"FLM_MODEL_PATH": str(args.model_path), "FLM_DISABLE_SPECULATION": "1",
              "Q4M_GPU_HEADS": "0", "Q4M_GPU_MOE": str(int(gpu)), "Q4M_GPU_MOE_DUAL": str(int(dual)),
              "Q4M_GPU_MOE_MIN_T": str(GPU_MIN_T), "Q4M_GPU_MOE_PROF": "1", "Q4M_HOST_PROF": "1",
              "TEMP": str(work), "TMP": str(work), "TMPDIR": str(work)}
    if name == "default":
        del config["Q4M_GPU_MOE"]
        del config["Q4M_GPU_MOE_DUAL"]
    if fault:
        config[fault] = "1"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("Q4M_", "FLM_"))}
    env.update(config)
    save_json(work / "launch.json", {"command": command, "env": config})
    with socket.socket() as probe:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        probe.bind((HOST, port))
    with log.open("wb") as output:
        process = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT)
        rows, failures = {}, []
        offset = 0

        def fetch(phase, data):
            nonlocal offset
            if process.poll() is not None:
                raise ProcessFailed(f"FLM exited before {phase} (exit {process.returncode})")
            before = process_memory(process.pid)
            try:
                reply = request(port, "/v1/chat/completions", args.request_timeout, data)
            finally:
                after = process_memory(process.pid)
                try:
                    save_json(work / f"{phase}.memory.json", {
                        "pid": process.pid, "before_request": before, "after_request": after,
                        "note": "Whole-process observations, not GPU allocation. "
                                "Cold includes model load; working set can include mapped weights and "
                                "either sample can reflect allocator/OS/cache effects.",
                    })
                except OSError as exc:
                    print(f"WARN {name}/{phase}: could not save memory observation: {exc}", file=sys.stderr)
            save_json(work / f"{phase}.json", reply)
            trace, offset = log_since(log, offset)
            return reply, trace

        try:
            wait_ready(process, log, port, args.startup_timeout)
            inventory = request(port, "/v1/models?installed=true", args.startup_timeout)
            require(any(row.get("id") == MODEL and row.get("installed") is True for row in inventory["data"]),
                    f"{MODEL} is not Ready in the provided FLM_MODEL_PATH; intentionally not submitting a request that may download it")
            offset = log.stat().st_size
            rows, failures = collect_phases(case, bodies, fetch, prior, args.logprob_atol)
            if process.poll() is not None and not any(error["kind"] == "process" for error in failures):
                failures.append(dict(phase="server", kind="process", message=f"FLM exited (exit {process.returncode})"))
        except ProcessFailed as exc:
            failures.append(dict(phase="startup", kind="process", message=str(exc)))
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(dict(phase="startup", kind="io", message=str(exc)))
        except (CheckFailed, KeyError, TypeError, ValueError, AttributeError) as exc:
            failures.append(dict(phase="startup", kind="collection", message=str(exc)))
        finally:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired) as exc:
                failures.append(dict(phase="teardown", kind="cleanup", message=str(exc)))
    return rows, failures


def run_matrix(args, out, bodies, execute=run_case, store=save_json, cases=CASES):
    collected, failures = {}, {}
    for port, case in enumerate(cases, start=args.port):
        name = case[0]
        try:
            rows, errors = execute(args, out, case, port, bodies, collected)
        except (OSError, subprocess.TimeoutExpired, ProcessFailed) as exc:
            rows, errors = {}, [dict(phase="startup", kind="process", message=str(exc))]
        collected[name] = rows
        for phase, result in rows.items():
            comparisons = result["logprob_comparisons"]
            numeric = "; ".join(f"vs {reference}: {describe_comparison(stats)}"
                                for reference, stats in comparisons.items())
            print(f"{name:13} {phase:6} prompt={result['prompt']} cached={result['cached']} "
                  f"gpu_layers={result['gpu_layers']} pairs={result['paired_passes']} "
                  f"faults={result['injected_faults']} token={result['token']!r}"
                  + (f"; {numeric}" if numeric else ""), flush=True)
        if errors:
            failures[name] = errors
            for error in errors:
                ref = f" vs {error['reference']}" if "reference" in error else ""
                print(f"FAIL {name}/{error['phase']} ({error['kind']}{ref}): {error['message']}", file=sys.stderr)
            print(f"Server log: {out / name / 'flm.log'}", file=sys.stderr)
        store(out / "collected.json", collected)
        if failures:
            store(out / "failures.json", failures)
        if any(error["kind"] in {"io", "process", "cleanup"} for error in errors):
            break  # A transport/process failure invalidates further execution in this matrix.
    return collected, failures


def self_test():
    class Contracts(unittest.TestCase):
        def setUp(self):
            top = [{"token": "OK", "bytes": [79, 75], "logprob": -1.0}] + [
                {"token": f"token{i}", "bytes": list(f"token{i}".encode()), "logprob": -1.0 - i}
                for i in range(1, TOP_LOGPROBS)]
            self.response = {"object": "chat.completion", "model": MODEL, "choices": [{
                "message": {"role": "assistant", "content": "OK"}, "finish_reason": "length",
                "logprobs": {"content": [{**top[0], "top_logprobs": top}]}}], "usage": {
                "prompt_tokens": 4000, "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens": 1,
                "flm_prefix_cache": {"prompt_tokens": 4000, "lookup": "miss", "saved": [
                    {"slot": 1, "slot_type": "end", "tokens": 4000}]}}}
            self.anchor = read_response(self.response)
            self.cold = ("qwen4_moe: host-VNNI MoE active (40 layers, pre-quantized mmap tensors: IQ3)\n"
                         "[FLM] No saved prefix matches: no snapshots saved yet; prefilling 4000 tokens\n"
                         "[FLM] Prefill chunk 1/1 with 4000 tokens\n")
            self.end = ("[FLM] Prefix cache: saved slot 1 (end, 4000 tokens, from row 0, 200 MiB)\n"
                        "[FLM] Request done: prompt 4000 tokens (prefill 1.000 s), generated 1 tokens "
                        "(decode 0.000 s), kv 4000/16384, finish length\n")
            self.ordinary = "host prof, ms of a pass of 2048 tokens: ...\nhost prof, ms of a pass of 1952 tokens: ...\n"

        def trace(self, side, dual):
            return (self.cold + f"qwen4_moe: GPU routed MoE ready on test (cus=16, min_T=512, dual={int(dual)})\n"
                    + side + self.end)

        def test_strict_cache_and_token(self):
            reply = copy.deepcopy(self.response)
            reply["usage"].update(prompt_tokens=7800, prompt_tokens_details={"cached_tokens": 4000},
                                  flm_prefix_cache={"prompt_tokens": 7800, "lookup": "hit", "matched_tokens": 4000,
                                                    "slot": 1, "slot_type": "end"})
            append = read_response(reply, self.anchor)
            self.assertEqual(append["cached"], 4000)
            reply["usage"]["flm_prefix_cache"]["slot"] = 2
            with self.assertRaisesRegex(CheckFailed, "complete cold end snapshot"):
                read_response(reply, self.anchor)
            self.response["choices"][0]["logprobs"] = None
            with self.assertRaisesRegex(CheckFailed, "one visible token"):
                read_response(self.response)
            prior = {"off": {"cold": self.anchor}}
            _, errors, stop = phase_comparisons("single", "cold", dict(self.anchor, token="not the CPU token"),
                                                 prior, LOGPROB_ATOL)
            self.assertFalse(stop)
            self.assertEqual([error["kind"] for error in errors], ["parity"])
            self.assertIn("token:", errors[0]["message"])
            comparisons, errors, stop = phase_comparisons("single", "cold", dict(self.anchor, prompt=3900),
                                                           prior, LOGPROB_ATOL)
            self.assertTrue(stop)
            self.assertEqual(comparisons, {})
            self.assertIn("prompt:", errors[0]["message"])

        def test_top_logprobs_are_matched_by_token_and_reject_numeric_drift(self):
            self.assertTrue(all(req.get("top_logprobs") == TOP_LOGPROBS for req in payloads(1, 1).values()))
            reply = copy.deepcopy(self.response)
            top = reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            top[1]["logprob"] -= 0.0625
            top[-1] = {"token": "<special>", "bytes": None, "logprob": -20.0}
            top.reverse()
            stats = compare_logprobs(self.anchor, read_response(reply), LOGPROB_ATOL)
            self.assertEqual((stats["common_tokens"], stats["max_abs_diff"], stats["passed"]), (19, 0.0625, True))
            self.assertFalse(compare_logprobs(self.anchor, read_response(reply), 0.05)["passed"])
            top[-2]["logprob"] -= 0.1875
            self.assertFalse(compare_logprobs(self.anchor, read_response(reply), LOGPROB_ATOL)["passed"])

        def test_one_common_logprob_cannot_pass(self):
            reply = copy.deepcopy(self.response)
            top = reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            for alt in top[MIN_COMMON_LOGPROBS:]:
                alt["token"] = "disjoint:" + alt["token"]
            self.assertTrue(compare_logprobs(self.anchor, read_response(reply), LOGPROB_ATOL)["passed"])
            for alt in top[1:MIN_COMMON_LOGPROBS]:
                alt["token"] = "disjoint:" + alt["token"]
            stats = compare_logprobs(self.anchor, read_response(reply), LOGPROB_ATOL)
            self.assertEqual((stats["common_tokens"], stats["max_abs_diff"], stats["passed"]), (1, 0, False))
            top[0]["token"] = "disjoint:OK"
            stats = compare_logprobs(self.anchor, read_response(reply), LOGPROB_ATOL)
            self.assertEqual((stats["common_tokens"], stats["max_abs_diff"], stats["passed"]), (0, None, False))

        def test_bad_top_logprobs_fail_closed(self):
            top = self.response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            for value in (float("nan"), float("inf"), -9999, None):
                with self.subTest(value=value):
                    top[-1]["logprob"] = value
                    with self.assertRaisesRegex(CheckFailed, "finite, unclipped logprob"):
                        read_response(self.response)
            top[-1] = top[0].copy()
            with self.assertRaisesRegex(CheckFailed, "ambiguous duplicate"):
                read_response(self.response)
            top.pop()
            with self.assertRaisesRegex(CheckFailed, "exactly 20 top_logprobs"):
                read_response(self.response)

        def test_cpu_single_and_dual_evidence(self):
            layers = "qwen4_moe: GPU MoE layers=80 pack=1.0 ms gpu=1.0 ms wait=1.0 ms\n"
            check_trace(self.cold + self.ordinary + self.end, self.anchor, "cold", False, False, None)
            check_trace(self.trace(self.ordinary + layers, False), self.anchor, "cold", True, False, None)
            check_trace(self.trace(layers, True), self.anchor, "cold", True, True, None)
            with self.assertRaisesRegex(CheckFailed, "observed ordinary"):
                check_trace(self.trace(self.ordinary + layers, True), self.anchor, "cold", True, True, None)
            with self.assertRaisesRegex(CheckFailed, "observed ordinary"):
                check_trace(self.trace("", True), self.anchor, "cold", True, True, None)

        def test_reported_npu_fallback_is_rejected(self):
            for marker in ("not completed: running it", "attention on the host", "switch attention failed"):
                with self.subTest(marker=marker), self.assertRaisesRegex(CheckFailed, re.escape(marker)):
                    check_trace(self.cold + f"qwen4_moe prefill: {marker}\n" + self.ordinary + self.end,
                                self.anchor, "cold", False, False, None)

        def test_start_and_finish_are_distinct_for_both_paths(self):
            for hook, other in ((START, FINISH), (FINISH, START)):
                for dual in (False, True):
                    with self.subTest(hook=hook, dual=dual):
                        fallback = f"qwen4_moe: GPU routed MoE disabled ({hook}); using CPU VNNI\n"
                        trace = self.trace(fallback + ("" if dual else self.ordinary), dual)
                        check_trace(trace, self.anchor, "cold", True, dual, hook)
                        for bad in (trace.replace(hook, other), trace.replace(fallback, "")):
                            with self.assertRaisesRegex(CheckFailed, "wrong GPU fallback evidence"):
                                check_trace(bad, self.anchor, "cold", True, dual, hook)
                        if dual:
                            with self.assertRaisesRegex(CheckFailed, "observed ordinary"):
                                check_trace(self.trace(fallback + self.ordinary, True), self.anchor, "cold", True, True, hook)

        def fixture_phase(self, phase, mode, delta=0):
            reply = copy.deepcopy(self.response)
            reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1]["logprob"] -= delta
            profile = self.ordinary if mode != "dual" else ""
            if mode != "off":
                profile += "qwen4_moe: GPU MoE layers=80 pack=1.0 ms gpu=1.0 ms wait=1.0 ms\n"
            if phase == "cold":
                return reply, self.cold + profile + self.end if mode == "off" else self.trace(profile, mode == "dual")
            reply["usage"].update(prompt_tokens=8000, prompt_tokens_details={"cached_tokens": 4000},
                                  flm_prefix_cache={"prompt_tokens": 8000, "lookup": "hit", "matched_tokens": 4000,
                                                    "slot": 1, "slot_type": "end"})
            trace = ("[FLM] Prefix cache: resuming at 4000 of 8000 tokens, from slot 1 (end, 1 saved)\n"
                     "[FLM] Prefill chunk 1/1 with 4000 tokens\n" + profile +
                     "[FLM] Request done: prompt 8000 tokens (4000 cached) (prefill 1.000 s), generated 1 tokens "
                     "(decode 0.000 s), kv 8000/16384, finish length\n")
            return reply, trace

        def test_numeric_failure_preserves_append_and_dual_vs_single(self):
            prior = {}
            bodies = {"cold": b"cold", "append": b"append"}
            for case in CASES[:3]:
                mode = case[0]
                deltas = {"off": (0, 0), "single": (0.25, 0.25), "dual": (0.3125, 0.5)}[mode]
                rows, errors = collect_phases(
                    case, bodies, lambda phase, _: self.fixture_phase(phase, mode, deltas[phase == "append"]),
                    prior, LOGPROB_ATOL)
                prior[mode] = rows
                self.assertEqual(list(rows), ["cold", "append"])
                expected = {"off": [], "single": [("cold", "off"), ("append", "off")],
                            "dual": [("cold", "off"), ("append", "off"), ("append", "single")]}[mode]
                self.assertEqual([(e["phase"], e["reference"]) for e in errors], expected)
                self.assertTrue(all(e["kind"] == "logprob" for e in errors))
            single = prior["single"]["cold"]["logprob_comparisons"]["off"]
            dual = prior["dual"]["cold"]["logprob_comparisons"]
            self.assertFalse(single["passed"])
            self.assertFalse(dual["off"]["passed"])
            self.assertTrue(dual["single"]["passed"])
            self.assertEqual(dual["single"]["max_abs_diff"], 0.0625)

        def test_cold_output_and_logprob_drift_do_not_hide_append(self):
            bodies = {"cold": b"", "append": b""}
            off, _ = collect_phases(CASES[0], bodies, lambda phase, _: self.fixture_phase(phase, "off"), {}, LOGPROB_ATOL)

            def fetch(phase, data):
                reply, trace = self.fixture_phase(phase, "single", 0.25)
                if phase == "cold":
                    choice = reply["choices"][0]
                    choice["message"]["content"] = "No"
                    choice["logprobs"]["content"][0].update(token="No", bytes=[78, 111])
                return reply, trace

            rows, errors = collect_phases(CASES[1], bodies, fetch, {"off": off}, LOGPROB_ATOL)
            self.assertEqual(list(rows), ["cold", "append"])
            self.assertEqual([(e["phase"], e["kind"]) for e in errors],
                             [("cold", "parity"), ("cold", "logprob"), ("append", "logprob")])

        def test_http_error_body_preserves_status_or_transport_failure(self):
            from io import BytesIO
            from unittest.mock import patch

            for truncated in (False, True):
                with self.subTest(truncated=truncated), patch.object(urllib.request, "build_opener") as opener:
                    error = urllib.error.HTTPError("http://127.0.0.1/", 400, "Bad Request", {}, BytesIO(b"bad request"))
                    opener.return_value.open.side_effect = error
                    if truncated:
                        with patch.object(error, "read", side_effect=http.client.IncompleteRead(b"bad", 8)):
                            with self.assertRaisesRegex(OSError, "interrupted HTTP transport"):
                                request(52655, "/", 1)
                    else:
                        with self.assertRaisesRegex(CheckFailed, "HTTP 400: bad request"):
                            request(52655, "/", 1)

        def test_transport_or_process_failure_aborts_matrix_but_keeps_cold(self):
            import contextlib
            import io
            from types import SimpleNamespace

            for problem, kind in ((TimeoutError("request timeout"), "io"), (OSError("connection reset"), "io"),
                                  (ProcessFailed("server died"), "process"), (CheckFailed("HTTP 400"), "collection")):
                with self.subTest(problem=problem):
                    called, saved = [], {}

                    def execute(args, out, case, port, bodies, prior):
                        called.append(case[0])
                        if case[0] != "off":
                            return {}, []

                        def fetch(phase, data):
                            if phase == "append":
                                raise problem
                            return self.fixture_phase(phase, "off")

                        return collect_phases(case, bodies, fetch, prior, LOGPROB_ATOL)

                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        rows, errors = run_matrix(SimpleNamespace(port=52655), Path("unused"),
                                                  {"cold": b"", "append": b""}, execute,
                                                  lambda path, doc: saved.update({path.name: copy.deepcopy(doc)}))
                    self.assertEqual(called, [case[0] for case in CASES] if kind == "collection" else ["off"])
                    self.assertEqual(list(rows["off"]), ["cold"])
                    self.assertEqual(errors["off"][0]["kind"], kind)
                    self.assertEqual(saved["collected.json"], rows)
                    self.assertEqual(saved["failures.json"], errors)

        def test_bad_cold_path_never_requests_append(self):
            calls = []

            def fetch(phase, data):
                calls.append(phase)
                reply, trace = self.fixture_phase(phase, "off")
                return reply, trace + "\nqwen4_moe prefill: switch attention failed\n"

            rows, errors = collect_phases(CASES[0], {"cold": b"", "append": b""}, fetch, {}, LOGPROB_ATOL)
            self.assertEqual(calls, ["cold"])
            self.assertEqual(rows, {})
            self.assertEqual(errors[0]["kind"], "collection")

        def test_fault_append_stays_on_cpu(self):
            trace = ("[FLM] Prefix cache: resuming at 4000 of 8000 tokens, from slot 1 (end, 1 saved)\n"
                     "[FLM] Prefill chunk 1/1 with 4000 tokens\n" + self.ordinary +
                     "[FLM] Request done: prompt 8000 tokens (4000 cached) (prefill 1.000 s), generated 1 tokens "
                     "(decode 0.000 s), kv 8000/16384, finish length\n")
            append = dict(self.anchor, prompt=8000, cached=4000)
            check_trace(trace, append, "append", True, True, FINISH)
            with self.assertRaisesRegex(CheckFailed, "restore log"):
                check_trace(trace.replace("resuming at 4000", "resuming at 3999"), append, "append", True, True, FINISH)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="test assertions without FLM, sockets, files or devices")
    parser.add_argument("--default-only", action="store_true", help="verify the CPU MoE path with both GPU MoE variables unset")
    parser.add_argument("--exe", type=Path, help="existing flm.exe with its matched build/package files")
    parser.add_argument("--model-path", type=Path, help=f"installed FLM_MODEL_PATH root, containing models/{MODEL_FOLDER}")
    parser.add_argument("--out-dir", type=Path, help="parent directory for this run's logs, payloads, responses and temp files")
    parser.add_argument("--port", type=int, default=52655,
                        help=f"first of {len(CASES)} unused consecutive loopback ports (default: %(default)s)")
    parser.add_argument("--context", type=int, default=16384, help="server context length (default: %(default)s tokens)")
    parser.add_argument("--cold-lines", type=int, default=395, help="cold prompt repetitions (~10 tokens/line; default: %(default)s)")
    parser.add_argument("--append-lines", type=int, default=390, help="appended prompt repetitions (default: %(default)s)")
    parser.add_argument("--cache-mib", type=int, default=2048, help="server prefix snapshot budget (default: %(default)s MiB)")
    parser.add_argument("--startup-timeout", type=int, default=90, help="server startup timeout in seconds")
    parser.add_argument("--request-timeout", type=int, default=900, help="HTTP timeout in seconds, including first model load")
    parser.add_argument("--logprob-atol", type=float, default=LOGPROB_ATOL,
                        help="maximum absolute logprob difference for shared top-20 tokens (default: %(default)s)")
    args = parser.parse_args()
    if not math.isfinite(args.logprob_atol) or args.logprob_atol < 0:
        parser.error("--logprob-atol must be finite and nonnegative")
    if args.self_test:
        return self_test()
    if any(value is None for value in (args.exe, args.model_path, args.out_dir)):
        parser.error("live runs require --exe, --model-path and --out-dir")
    if not 1 <= args.port <= 65536 - len(CASES):
        parser.error(f"--port must leave room for {len(CASES)} consecutive ports in 1..65535")
    if min(args.context, args.cold_lines, args.append_lines, args.cache_mib,
           args.startup_timeout, args.request_timeout) < 1:
        parser.error("sizes/timeouts must be positive")
    args.exe, args.model_path, args.out_dir = (path.resolve() for path in (args.exe, args.model_path, args.out_dir))
    if not args.exe.is_file() or not (args.model_path / "models" / MODEL_FOLDER).is_dir():
        parser.error("--exe must be an existing file and --model-path must contain models/" + MODEL_FOLDER)
    root = Path(__file__).resolve().parents[3]
    protected = (root / "src" / "lib", root / "src" / "xclbins", args.model_path / "models")
    if any(args.out_dir.is_relative_to(path.resolve()) for path in protected):
        parser.error("--out-dir must not be in the model packages, src/lib, or src/xclbins")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="qwen4-moe-", dir=args.out_dir))
    print(f"Artifacts: {out}", flush=True)
    bodies = {phase: json.dumps(payload, ensure_ascii=True).encode("utf-8")
              for phase, payload in payloads(args.cold_lines, args.append_lines).items()}
    for phase, data in bodies.items():
        (out / f"{phase}.request.json").write_bytes(data)
    _, failures = run_matrix(args, out, bodies, cases=(DEFAULT_CASE,) if args.default_only else CASES)
    if failures:
        return 1
    if args.default_only:
        print("PASS: default CPU routed MoE, with cold prefill and cached append")
    else:
        print("PASS: token, text, cache, and shared top-20 logprob checks; start and finish fallback in both GPU paths. "
              "Full logits equivalence was not tested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
