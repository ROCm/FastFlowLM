"""Opt-in real NPU/GPU residency test. Start one server with both models installed.

Manual-only for now (not wired into build-and-test.yml / npu_test/plan.py):
- Test Windows HIPEP runs npu_test with --backend oga-hipep, where Plan.backend_serves()
  separates NPU and GPU models so one run cannot plan or pull both halves of the pair.
- The standby stx-halo runner dedicates 96 GB of its 128 GB to GPU memory, leaving ~32 GB
  visible to Windows GlobalMemoryStatusEx(). available_host_mib() reads the host memory
  Windows reports (on Linux, MemAvailable), so loading qwen3.5:4b followed by
  qwen3.5-oga-hipep:9b trips the conservative headroom guard and falls back to single-model
  switching on that split.

For producer evidence, start FLM with FLM_TEST_TRACE_DECODE=1, capture its stderr
with stdout and pass --server-log PATH. Without it, overlap is checked on the wire only.
"""
import argparse
import base64
import json
from pathlib import Path
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def request(endpoint, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urllib.request.urlopen(urllib.request.Request(endpoint + path, data,
                                  {"Content-Type": "application/json"}), timeout=180)


def image_data_uri(path):
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
            ".webp": "image/webp"}.get(path.suffix.lower())
    if not mime:
        raise ValueError(f"Unsupported image extension for --image: {path.suffix!r}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def user_content(prompt, image_uri=None):
    if not image_uri:
        return prompt
    return [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_uri}},
    ]


def inventory(ep):
    with request(ep, "/api/ps") as r:
        return {m["name"]: m["details"].get("device") for m in json.load(r)["models"]}


def read_stream(response, model, on_delta=None):
    assert response.headers.get_content_type() == "text/event-stream"
    times, pieces, finish, tokens = [], [], None, 0
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            assert times and finish in ("length", "stop") and tokens > 0, (finish, tokens)
            return times, "".join(pieces), tokens
        chunk = json.loads(data)
        assert not chunk.get("error") and chunk["model"] == model, chunk
        if chunk.get("usage"):
            tokens = chunk["usage"]["completion_tokens"]
        for choice in chunk.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta", {})
            piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if piece:
                times.append(time.monotonic())
                pieces.append(piece)
                if on_delta:
                    on_delta()
    raise AssertionError(f"{model}: stream ended without [DONE]")


def chat(ep, model, stream=False, prompt="What is two plus two? Answer in one word.", image_uri=None):
    body = {"messages": [{"role": "user", "content": user_content(prompt, image_uri)}],
            "max_tokens": 24 if image_uri else 12,
            "temperature": 0, "top_k": 1, "think": False, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    if model:
        body["model"] = model
    begin = time.monotonic()
    with request(ep, "/v1/chat/completions", body) as response:
        if not stream:
            reply = json.load(response)
            assert reply["choices"][0]["message"]["content"] and reply["usage"]["completion_tokens"] > 0, reply
            return reply["model"], reply["choices"][0]["message"]["content"], None
        times, text, _ = read_stream(response, model)
        return model, text, times[0] - begin


def counted_turn(ep, model, budget, on_delta=None, image_uri=None):
    prompt = ("Describe this image and then explain the stages of a four-stroke petrol engine in detail."
              if image_uri else "Describe the stages of a four-stroke petrol engine in detail.")
    body = {"model": model, "messages": [{"role": "user", "content": user_content(prompt, image_uri)}],
            "stream": True, "stream_options": {"include_usage": True}, "think": False,
            "temperature": 0, "top_k": 1, "min_tokens": budget, "max_tokens": budget}
    with request(ep, "/v1/chat/completions", body) as response:
        times, _, tokens = read_stream(response, model, on_delta)
    assert tokens == budget, (model, tokens, budget)
    return times


def producer_turns(path, offset):
    with path.open("rb") as log:
        log.seek(offset)
        text = log.read().decode("utf-8", errors="replace")
    assert "Loading model:" not in text and "Model loaded in" not in text, "warm turn reloaded weights"
    progress, completed = {}, []
    for line in text.splitlines():
        tick = re.search(r"flm\.test_decode model=(\S+) us=(\d+)", line)
        if tick:
            progress.setdefault(tick[1], []).append(int(tick[2]))
        end = re.search(r"flm\.test_decode_end model=(\S+) tokens=(\d+) cancelled=([01])", line)
        if end:
            completed.append((end[1], int(end[2]), end[3] == "1", progress.pop(end[1], [])))
    assert completed and not progress, "incomplete producer trace; start the server with FLM_TEST_TRACE_DECODE=1"
    return completed


def check_turn_admission(ep, order, devices, limit, server_log=None, image_uri=None):
    long, short = order
    offset = server_log.stat().st_size if server_log else 0
    first_long, first_short = threading.Event(), threading.Event()
    epoch = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        a = pool.submit(counted_turn, ep, long, 200, first_long.set, image_uri)
        assert first_long.wait(120), f"no content from {long}"
        b = pool.submit(counted_turn, ep, short, 36, first_short.set, image_uri)
        assert first_short.wait(120), f"no content from {short}"
        # A third request to the busy first device must not share its engine.
        third = pool.submit(counted_turn, ep, long, 8, None, image_uri) if limit == 2 else None
        x, y = a.result(), b.result()
        z = third.result() if third else []
    print(f"{long} long={x[0]-epoch:.3f}..{x[-1]-epoch:.3f}s; "
          f"{short} short={y[0]-epoch:.3f}..{y[-1]-epoch:.3f}s", flush=True)
    if limit == 2:
        assert inventory(ep) == devices
        assert any(y[0] < t < y[-1] for t in x), "warm streams did not interleave"
        assert z[0] > x[-1], (z[0], x[-1])
        if server_log:
            turns = producer_turns(server_log, offset)
            windows = {(m, n): t for m, n, cancelled, t in turns if not cancelled}
            assert len(turns) == len(windows) == 3, [(m, n, c) for m, n, c, _ in turns]
            x, y, z = windows[long, 200], windows[short, 36], windows[long, 8]
            assert any(y[0] < t < y[-1] for t in x) and z[0] > x[-1], "producer progress did not match admission"
            print("producer windows (monotonic us):", {key: (ts[0], ts[-1]) for key, ts in windows.items()})
    else:
        assert x[-1] < y[0] and inventory(ep) == {short: devices[short]}


def check_disconnect(ep, target, survivor, devices, server_log=None):
    target_started, peer_started = threading.Event(), threading.Event()
    offset = server_log.stat().st_size if server_log else 0

    class DropConnection(Exception):
        pass

    def drop_after_peer():
        target_started.set()
        if peer_started.is_set():
            raise DropConnection()

    def drop_mid_decode():
        try:
            counted_turn(ep, target, 240, drop_after_peer)
        except DropConnection:
            # The response context has closed the actual socket.
            return time.monotonic()
        raise AssertionError("target finished before its peer emitted content")

    with ThreadPoolExecutor(max_workers=2) as pool:
        target_turn = pool.submit(drop_mid_decode)
        assert target_started.wait(120), f"no content from {target}"
        peer = pool.submit(counted_turn, ep, survivor, 200, peer_started.set)
        closed = target_turn.result()
        # A new JSON request on the dropped device must run while the survivor is decoding.
        assert chat(ep, target)[0] == target
        recovered = time.monotonic()
        deltas = peer.result()
    assert deltas[0] <= closed < recovered < deltas[-1], (closed, recovered, deltas[-1])
    assert inventory(ep) == devices
    if server_log:
        turns = producer_turns(server_log, offset)
        print("disconnect producer finishes:", [(m, n, c) for m, n, c, _ in turns])
        assert len(turns) == 2
        assert any(m == target and c and 0 < n < 240 and ts for m, n, c, ts in turns)
        assert any(m == survivor and not c and n == 200 and ts for m, n, c, ts in turns)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--npu", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--limit", type=int, choices=(1, 2), required=True, help="expected server setting")
    p.add_argument("--gpu-first", action="store_true")
    p.add_argument("--server-log", type=Path, help="combined FLM stdout/stderr from FLM_TEST_TRACE_DECODE=1")
    p.add_argument("--third-gpu", help="installed model on the GPU, to replace the first GPU model")
    p.add_argument("--third-npu", help="installed replacement on the NPU; the GPU must survive")
    p.add_argument("--bad-frontend", help="installed fixture with a nonexistent frontend_provider")
    p.add_argument("--pressure", action="store_true", help="third GPU package deliberately exceeds coexistence budget")
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--image", type=Path, help="optional JPEG/PNG image for multimodal residency and concurrent turn checks")
    p.add_argument("--expected-color", help="expected color substring (case-insensitive) in first-image replies")
    a = p.parse_args()
    ep = a.endpoint.rstrip("/")
    devices = {a.npu: "npu", a.gpu: "gpu"}
    order = list(devices)
    if a.gpu_first:
        order.reverse()
    reference = {}
    for m in order:
        served, reference[m], _ = chat(ep, m)
        assert served == m
    expected = devices if a.limit == 2 else {order[-1]: devices[order[-1]]}
    got = inventory(ep)
    assert got == expected, f"after warming both: expected {expected}, got {got}"
    assert chat(ep, None)[0] == order[-1]
    try:
        chat(ep, "unknown-wp42:not-installed")
    except urllib.error.HTTPError as err:
        assert err.code == 404, err.code
    else:
        raise AssertionError("unknown model succeeded")
    assert inventory(ep) == expected
    if a.bad_frontend:
        try:
            chat(ep, a.bad_frontend)
        except urllib.error.HTTPError as err:
            assert err.code in (400, 500), err.code
        else:
            raise AssertionError("invalid frontend provider succeeded")
        assert inventory(ep) == expected
    times = {m: [] for m in order}
    for _ in range(a.repeat):
        for m in order:
            served, text, ttft = chat(ep, m, True)
            assert served == m and text == reference[m], (m, served, text, reference)
            assert inventory(ep) == (devices if a.limit == 2 else {m: devices[m]})
            times[m].append(ttft)
    for m, values in times.items():
        print(f"{m} first token median={statistics.median(values):.3f}s "
              f"range={min(values):.3f}..{max(values):.3f}s n={len(values)}")
        if a.limit == 2:
            assert max(values) < 3, values
    check_turn_admission(ep, order, devices, a.limit, a.server_log)
    if a.image:
        image_uri = image_data_uri(a.image)
        image_prompt = ("What is the main color in this image? Answer in one short phrase."
                        if a.expected_color else "Describe this image briefly.")
        for m in order:
            served, text, _ = chat(ep, m, prompt=image_prompt, image_uri=image_uri)
            assert served == m and text.strip(), (m, served, text)
            if a.expected_color:
                assert a.expected_color.lower() in text.lower(), (m, a.expected_color, text)
            print(f"{m} image reply={text!r}", flush=True)
        expected_image_ps = devices if a.limit == 2 else {order[-1]: devices[order[-1]]}
        got = inventory(ep)
        assert got == expected_image_ps, f"after first-image turns: expected {expected_image_ps}, got {got}"
        check_turn_admission(ep, order, devices, a.limit, a.server_log, image_uri=image_uri)
    if a.limit == 2:
        check_disconnect(ep, *order, devices, a.server_log)
        # Plain completions invalidates its own conversation. It must not reset the
        # other model, including on the cancelled stream's cleanup path.
        cached_messages = [{"role": "user", "content":
                           "GPU cache isolation check. Write a sentence explaining why two plus four is six."}]
        cached_body = {"model": a.gpu, "messages": cached_messages,
                       "think": False, "temperature": 0, "max_tokens": 24}
        with request(ep, "/v1/chat/completions", cached_body) as r:
            first = json.load(r)
            primed = first["usage"]["prompt_tokens"]
            reply_content = first["choices"][0]["message"].get("content") or ""
        with request(ep, "/v1/completions", {"model": a.npu, "prompt": "Count:", "max_tokens": 4}) as r:
            assert json.load(r)["choices"]
        followup_body = {
            **cached_body,
            "messages": cached_messages + [
                {"role": "assistant", "content": reply_content},
                {"role": "user", "content": "Repeat the sum."},
            ],
        }
        with request(ep, "/v1/chat/completions", followup_body) as r:
            usage = json.load(r)["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] >= primed > 0, usage
        with request(ep, "/v1/chat/completions",
                     {"model": a.gpu, "stream": True, "max_tokens": 180,
                      "messages": [{"role": "user", "content": "List the integers from 1 to 100."}]}) as r:
            for line in r:
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    choices = json.loads(line[5:]).get("choices", [])
                    if any(c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content") for c in choices):
                        break
            else:
                raise AssertionError("expected a generated token before disconnect")
        served, text, _ = chat(ep, a.npu)
        assert (served, text) == (a.npu, reference[a.npu]) and inventory(ep) == devices
        with request(ep, "/v1/responses", {"model": a.gpu, "input": "Say hello.", "max_output_tokens": 8}) as r:
            assert json.load(r)["model"] == a.gpu
    if a.third_gpu or a.third_npu:
        replacement, device, survivor = ((a.third_gpu, "gpu", a.npu) if a.third_gpu else (a.third_npu, "npu", a.gpu))
        assert chat(ep, replacement)[0] == replacement
        expected = {replacement: device}
        if a.limit == 2 and not a.pressure:
            expected[survivor] = devices[survivor]
        assert inventory(ep) == expected, (inventory(ep), expected)
        served, text, _ = chat(ep, survivor)
        assert (served, text) == (survivor, reference[survivor])
        assert inventory(ep).get(survivor) == devices[survivor]
    print("PASS residency and per-model output")


if __name__ == "__main__":
    main()
