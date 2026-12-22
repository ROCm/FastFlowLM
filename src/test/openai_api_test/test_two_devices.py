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

With --limit 2 the Chat, Messages and Responses protocols are also run against each other on
the two devices. --dual-serve says the server was started as `flm serve <npu> <gpu>` (with
--gpu-first: `<gpu> <npu>`) and has served nothing yet; --flm PATH also starts that flm with
pairs it must refuse.
"""
import argparse
import base64
import json
from pathlib import Path
import os
import re
import statistics
import subprocess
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


PATHS = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}
STORY = "Describe the stages of a four-stroke petrol engine in detail."


def protocol_body(protocol, model, prompt, budget, stream=True, think=False, image_uri=None):
    """One greedy user turn, as a client of the protocol writes it."""
    body = {"model": model, "stream": stream, "temperature": 0}
    if protocol == "chat":
        body.update(messages=[{"role": "user", "content": user_content(prompt, image_uri)}], max_tokens=budget, think=think)
        if stream:
            body["stream_options"] = {"include_usage": True}
    elif protocol == "messages":
        content = prompt
        if image_uri:
            mime, data = re.fullmatch(r"data:(.+);base64,(.+)", image_uri).groups()
            content = [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}},
                       {"type": "text", "text": prompt}]
        body.update(messages=[{"role": "user", "content": content}], max_tokens=budget)
        assert not think  # thinking through Messages needs the Qwen3 NPU backend, which has no calibrated peer
    else:
        # This adapter takes images in function outputs only (docs/instructions/server/responses.md).
        assert not image_uri
        body.update(input=prompt, max_output_tokens=budget, reasoning={"effort": "medium" if think else "none"})
    return body


def add_tool(protocol, body):
    """Offer one function and require a call to it."""
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    if protocol == "chat":
        body["tools"] = [{"type": "function", "function": {"name": "get_weather", "parameters": schema}}]
        body["tool_choice"] = {"type": "function", "function": {"name": "get_weather"}}
    elif protocol == "messages":
        body["tools"] = [{"name": "get_weather", "input_schema": schema}]
        body["tool_choice"] = {"type": "tool", "name": "get_weather"}
    else:
        body["tools"] = [{"type": "function", "name": "get_weather", "parameters": schema}]
        body["tool_choice"] = {"type": "function", "name": "get_weather"}
    return body


class Turn:
    """One request in any of the protocols: when it ran, what it said, and what its usage counted.

    perf_counter(), because monotonic() ticks every 16 ms on Windows, too coarse to order two devices.
    """

    def __init__(self, ep, protocol, body, on_delta=None):
        self.text = self.thinking = self.arguments = ""
        self.times, self.output, self.cached, self.done = [], 0, None, False
        self.begin = time.perf_counter()
        with request(ep, PATHS[protocol], body) as response:
            if not body["stream"]:
                reply = json.load(response)
                assert reply["model"] == body["model"], reply
                self._whole(protocol, reply)
                self.done = True
            else:
                assert response.headers.get_content_type() == "text/event-stream"
                for line in response:
                    data = line[5:].strip() if line.startswith(b"data:") else b""
                    if data == b"[DONE]":
                        self.done = protocol == "chat"
                    elif data and self._event(protocol, json.loads(data)):
                        self.times.append(time.perf_counter())
                        if on_delta:
                            on_delta()
        self.end = time.perf_counter()
        assert self.done and self.output > 0, (protocol, body["model"], self.done, self.output)

    def _whole(self, protocol, reply):
        if protocol == "chat":
            message = reply["choices"][0]["message"]
            self.text, self.thinking = message.get("content") or "", message.get("reasoning_content") or ""
            self.arguments = "".join(c["function"]["arguments"] for c in message.get("tool_calls") or [])
        elif protocol == "messages":
            for block in reply["content"]:
                self.text += block.get("text", "")
                self.thinking += block.get("thinking", "")
                self.arguments += json.dumps(block["input"]) if block["type"] == "tool_use" else ""
        else:
            for item in reply["output"]:
                self.arguments += item.get("arguments", "")
                self.text += "".join(p.get("text", "") for p in item.get("content") or [] if p["type"] == "output_text")
        self._usage(protocol, reply["usage"])

    def _usage(self, protocol, usage):
        if protocol == "chat":
            self.output, self.cached = usage["completion_tokens"], usage["prompt_tokens_details"]["cached_tokens"]
        elif protocol == "messages":
            self.output, self.cached = usage["output_tokens"], usage["cache_read_input_tokens"]
        else:
            self.output, self.cached = usage["output_tokens"], usage["input_tokens_details"]["cached_tokens"]

    def _event(self, protocol, event):
        """Take one stream event; true when it carried generated text."""
        before = len(self.text) + len(self.thinking) + len(self.arguments)
        assert not event.get("error"), event
        if protocol == "chat":
            if event.get("usage"):
                self._usage(protocol, event["usage"])
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                self.text += delta.get("content") or ""
                self.thinking += delta.get("reasoning_content") or ""
                self.arguments += "".join(c["function"].get("arguments") or "" for c in delta.get("tool_calls") or [])
        elif protocol == "messages":
            delta = event.get("delta", {})
            self.text += delta.get("text", "")
            self.thinking += delta.get("thinking", "")
            self.arguments += delta.get("partial_json", "")
            if event["type"] == "message_delta":
                self._usage(protocol, event["usage"])
            self.done |= event["type"] == "message_stop"
        else:
            kind = event["type"]
            if kind == "response.output_text.delta":
                self.text += event["delta"]
            elif kind.startswith("response.reasoning") and kind.endswith(".delta"):
                self.thinking += event["delta"]
            elif kind == "response.function_call_arguments.delta":
                self.arguments += event["delta"]
            elif kind in ("response.completed", "response.incomplete"):
                self._usage(protocol, event["response"]["usage"])
                self.done = True
        return len(self.text) + len(self.thinking) + len(self.arguments) > before


def check_ready(ep, order, devices):
    """`flm serve A B` answers its first request with both models loaded."""
    deadline = time.perf_counter() + 600
    while True:
        try:
            with request(ep, "/health") as r:
                health = json.load(r)
            break
        except (urllib.error.URLError, ConnectionError):  # not listening yet, or 503 while a model loads
            assert time.perf_counter() < deadline, "the server did not become ready"
            time.sleep(1)
    assert health == {"status": "ok", "model": order[0]}, health
    assert inventory(ep) == devices, inventory(ep)
    with request(ep, "/v1/models") as r:
        assert set(devices) <= {m["id"] for m in json.load(r)["data"]}
    print("ready with", devices, flush=True)


def check_startup_refusals(flm, npu, gpu):
    """A pair that cannot stay loaded ends the start with its reason, before any download or load."""
    for tags, env, reason in (
            ([npu, npu], {}, "named twice"),
            ([npu, "no-such-model:1b"], {}, "unknown model 'no-such-model:1b'"),
            ([npu, "llama3.2:1b"], {}, "llama3.2:1b on the npu"),
            (["llama3.2:1b", gpu], {}, "has not been measured"),
            ([npu, "qwen2.5-it-oga-hipep:14b"], {}, "has not been measured"),
            (["embed-gemma:300m", gpu], {}, "is not a chat model"),
            ([npu, gpu, "--max-loaded-models", "1"], {}, "leave out --max-loaded-models 1"),
            ([npu, gpu, "--prefix-slots", "4"], {}, "--prefix-slots"),
            ([npu, gpu, "-c", "65537"], {}, "--ctx-len 65537"),
            ([npu, gpu], {"FLM_BACKEND": "flm"}, f"{gpu} on the npu")):
        done = subprocess.run([str(flm), "serve", *tags], env={**os.environ, **env}, timeout=120,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        said = done.stdout.decode("utf-8", errors="replace")
        assert done.returncode not in (0, None) and reason in said, (tags, env, done.returncode, said)
        assert "Loading model" not in said and "Downloading" not in said, (tags, said)
    print("refused every pair that cannot stay loaded", flush=True)


def check_overlap(ep, long, short, server_log=None, **options):
    """Run all of `short` (model, protocol) inside the stream of `long`; both devices must generate at once."""
    offset = server_log.stat().st_size if server_log else 0
    started = threading.Event()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(Turn, ep, long[1], protocol_body(long[1], long[0], STORY, 220), started.set)
        assert started.wait(120), f"no content from {long}"
        body = protocol_body(short[1], short[0], STORY, options.pop("budget", 24), **options)
        y = Turn(ep, short[1], body)
        x = a.result()
    assert x.times[0] < y.begin and y.end < x.times[-1], f"{short} waited for {long}"
    if server_log and body["stream"]:  # the decode trace covers streamed turns only
        windows = {m: t for m, _, cancelled, t in producer_turns(server_log, offset) if not cancelled}
        x_us, y_us = windows[long[0]], windows[short[0]]
        # Four tokens can fit between two of the other device's; a longer turn has some of them inside.
        inside = any(y_us[0] < t < y_us[-1] for t in x_us) or y.output <= 4
        assert inside and x_us[0] < y_us[0] and y_us[-1] < x_us[-1], "the devices did not generate at the same time"
    return x, y


def check_protocols(ep, order, devices, server_log=None, image_uri=None):
    """Chat, Messages and Responses clients share the two devices as two Chat clients do."""
    with request(ep, "/v1/models") as r:
        can = {m["id"]: set(m["capabilities"]) for m in json.load(r)["data"] if m["id"] in devices}
    first, second = order
    for p in PATHS:
        for q in PATHS:
            check_overlap(ep, (first, p), (second, q), server_log)
            check_overlap(ep, (second, p), (first, q), server_log, stream=False)
    print("every protocol pair generated on both devices at once, streamed or not", flush=True)

    # Named as clients name them, on paths as they write them.
    for p in PATHS:
        with request(ep, PATHS[p] + "/?beta=true", protocol_body(p, "Ollama/" + second, STORY, 4, stream=False)) as r:
            assert json.load(r)

    for p, q in (("chat", "messages"), ("messages", "responses"), ("responses", "chat")):
        if "tools" in can[first] and "tools" in can[second]:
            with ThreadPoolExecutor(max_workers=2) as pool:
                calls = [pool.submit(Turn, ep, protocol, add_tool(protocol, protocol_body(
                    protocol, m, "What is the weather in Paris?", 96))) for m, protocol in ((first, p), (second, q))]
                for call in calls:
                    assert "city" in json.loads(call.result().arguments), call.result().arguments
        if "thinking" in can[second] and q != "messages":
            _, y = check_overlap(ep, (first, p), (second, q), server_log, think=True)
            assert y.thinking, f"no thinking in {q}"
        if image_uri and q != "responses":
            _, y = check_overlap(ep, (first, p), (second, q), server_log, budget=4, image_uri=image_uri)
            assert y.text, f"no answer to an image in {q}"

        # A peer's turn neither uses nor drops the tokens this model kept of its own conversation.
        def ask(number):
            question = f"{number}. Prompt reuse over {q}. " + "Ports, pistons and valves. " * 40 + "Name one engine part."
            return protocol_body(q, second, question, 4)
        alone = [Turn(ep, q, ask(1)).cached for _ in range(2)]
        again = [Turn(ep, q, ask(2)).cached]
        with ThreadPoolExecutor(max_workers=2) as pool:
            peer = pool.submit(Turn, ep, p, protocol_body(p, first, STORY, 24))
            again.append(pool.submit(Turn, ep, q, ask(2)).result().cached)
            peer.result()
        assert again == alone, (q, second, alone, again)

        check_drop_and_errors(ep, (first, p), (second, q), devices)
    # Two clients on each device: all four finish.
    with ThreadPoolExecutor(max_workers=4) as pool:
        burst = [pool.submit(Turn, ep, p, protocol_body(p, m, STORY, 12))
                 for m, p in ((first, "messages"), (second, "responses"), (first, "chat"), (second, "messages"))]
        assert all(b.result().output == 12 for b in burst)
    assert inventory(ep) == devices
    print("tools, thinking, images, prompt reuse, drops, errors and a burst left the peer alone", flush=True)


def check_drop_and_errors(ep, target, peer, devices):
    """While `peer` streams: drop `target`'s stream, cancel one by request_id, and send what must be refused."""
    class Dropped(Exception):
        pass

    def drop():
        raise Dropped()

    started = threading.Event()
    model, protocol = target
    with ThreadPoolExecutor(max_workers=2) as pool:
        stream = pool.submit(Turn, ep, peer[1], protocol_body(peer[1], peer[0], STORY, 400), started.set)
        assert started.wait(120), f"no content from {peer}"
        try:
            Turn(ep, protocol, protocol_body(protocol, model, STORY, 400), drop)
        except Dropped:
            pass
        assert Turn(ep, protocol, protocol_body(protocol, model, STORY, 4)).output == 4
        if protocol != "messages":  # Messages refuses fields it does not know, request_id among them
            running = threading.Event()
            job = {**protocol_body(protocol, model, STORY, 400), "request_id": "two-devices"}
            cancelled = pool.submit(Turn, ep, protocol, job, running.set)
            assert running.wait(60)
            with request(ep, "/api/cancel", {"request_id": "two-devices"}) as r:
                json.load(r)
            try:
                tokens = cancelled.result().output
            except (AssertionError, OSError, ValueError):  # the stream was cut short
                tokens = 0
            assert tokens < 400, "the cancelled turn ran to its end"
        for path, body in ((PATHS["messages"], {**protocol_body("messages", model, STORY, 4), "backend": "flm"}),
                           (PATHS["responses"], {**protocol_body("responses", model, STORY, 4), "previous_response_id": "x"})):
            try:
                request(ep, path, body)
            except urllib.error.HTTPError as err:
                assert err.code == 400, err.code
            else:
                raise AssertionError(f"{path} accepted {sorted(body)}")
        for path in ("/health", "/api/ps", "/v1/models", "/api/npu/status", "/v1/flm/devices"):
            begin = time.perf_counter()
            request(ep, path).close()
            assert time.perf_counter() - begin < 2, f"{path} waited for a turn"
        answered = time.perf_counter()
        x = stream.result()
    assert x.output == 400 and answered < x.times[-1], f"{peer} was disturbed by, or ended before, {target}"
    # These need both devices: they wait for the turn that runs, and leave both models loaded.
    for path, body, status in ((PATHS["messages"], b'{"model"', 400), (PATHS["responses"], b"[]", 400),
                               (PATHS["messages"], json.dumps(protocol_body("messages", "no-such:1b", STORY, 4)).encode(), 404)):
        try:
            urllib.request.urlopen(urllib.request.Request(ep + path, body, {"Content-Type": "application/json"}), timeout=180)
        except urllib.error.HTTPError as err:
            assert err.code == status, (path, err.code)
        else:
            raise AssertionError(f"{path} accepted {body[:40]}")
    assert inventory(ep) == devices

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
    p.add_argument("--dual-serve", action="store_true", help="the server was started with both model tags and is unused")
    p.add_argument("--flm", type=Path, help="flm executable to start with pairs it must refuse (needs --dual-serve)")
    a = p.parse_args()
    ep = a.endpoint.rstrip("/")
    devices = {a.npu: "npu", a.gpu: "gpu"}
    order = list(devices)
    if a.gpu_first:
        order.reverse()
    if a.dual_serve:
        check_ready(ep, order, devices)
        if a.flm:
            check_startup_refusals(a.flm, a.npu, a.gpu)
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
        check_protocols(ep, order, devices, a.server_log, image_data_uri(a.image) if a.image else None)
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
        if a.limit == 2:  # the first pair comes back, and with it the parallel turns
            for m in order:
                chat(ep, m)
            assert inventory(ep) == devices
            check_overlap(ep, (order[0], "messages"), (order[1], "responses"), a.server_log)
    print("PASS residency and per-model output")


if __name__ == "__main__":
    main()
