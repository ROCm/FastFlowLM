"""Anthropic Messages acceptance and route-specific errors."""
import json
import os
from pathlib import Path
import re
import time
import urllib.request

import flm_api
from flm_api import Api, case, expect
from test_http_safety import call, cors_mode

# Why reading the server log does not make these cases OS-sensitive (flm_api.case).
OS_REVIEWED = "reads the server log for token counts; the Messages API is OS-neutral host code"
CALL_REVIEWED = ("sends raw requests through test_http_safety.call (http.client) to read status, "
                 "headers and body; the Messages API is OS-neutral host code")


def messages_body(api, **changes):
    return {"model": api.model, "max_tokens": 48,
            "messages": [{"role": "user", "content": "Say OK."}], **changes}


def thinking_counts(path, offset, timeout=5.0):
    """`Thinking tokens: used/budget` pairs the server logged after `offset`. The server's console
    writer can print a line just after the reply it belongs to, so this waits up to `timeout`."""
    deadline = time.monotonic() + timeout
    while True:
        with Path(path).open("rb") as f:
            f.seek(offset)
            counts = re.findall(rb"Thinking tokens: (\d+)/(\d+)", f.read())
        if counts or time.monotonic() > deadline:
            return counts
        time.sleep(0.05)


def post(api, **changes):
    return api.post(messages_body(api, **changes), url=api.url.removesuffix("/chat/completions") + "/messages")


def post_stream_error(api, **changes):
    status, headers, body = call(api, "POST", "/v1/messages", messages_body(api, stream=True, **changes))
    expect(status >= 400 and headers.get("content-type", "").startswith("application/json"),
           f"expected a JSON error before SSE: {status} {headers.get('content-type')}")
    return flm_api.Response(status, body)


@case(tier="variant", scope="once", os_reviewed=CALL_REVIEWED)
def messages_errors(api: Api):
    for field, changes in [
        ("thinking.budget_tokens", {"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 7}}),
        ("thinking.budget_tokens", {"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
        ("stop_sequences", {"stop_sequences": ["STOP"]}),
        ("tools[0].type", {"tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
        ("messages[0].content[0]", {"messages": [{"role":"user","content":[{"type":"document"}]}]}),
        ("messages[1].role", {"messages": [{"role":"user","content":"Hello"},{"role":"assistant","content":"Pre"}]}),
    ]:
        reply = post_stream_error(api, **changes)
        expect(reply.status == 400 and reply.body.get("type") == "error" and
               reply.body.get("error", {}).get("type") == "invalid_request_error" and
               field in reply.body["error"]["message"], f"{field}: {reply.status} {reply.body}")


@case(tier="variant")
def messages_text(api: Api):
    reply = post(api)
    expect(reply.status == 200 and reply.body["type"] == "message" and
           reply.body["role"] == "assistant" and reply.body["content"], str(reply.body))


@case(tier="variant")
def messages_sse(api: Api):
    payload = messages_body(api, stream=True, temperature=0)
    req = urllib.request.Request(api.url.removesuffix("/chat/completions") + "/messages",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    frames = []
    fields = {}
    with urllib.request.urlopen(req, timeout=api.timeout) as response:
        expect(response.status == 200 and response.headers.get_content_type() == "text/event-stream",
               f"expected SSE, got {response.status} {response.headers.get('Content-Type')}")
        for line in response:
            line = line.decode("utf-8").rstrip("\r\n")
            if not line:
                if fields:
                    expect(fields.keys() == {"event", "data"}, f"incomplete SSE frame: {fields}")
                    try:
                        data = json.loads(fields["data"])
                    except json.JSONDecodeError as error:
                        raise AssertionError(f"malformed SSE data: {fields['data']!r}") from error
                    expect(isinstance(data, dict) and data.get("type") == fields["event"],
                           f"SSE event and data type differ: {fields}")
                    frames.append(data)
                    fields.clear()
            elif not line.startswith(":"):
                name, separator, value = line.partition(":")
                expect(separator and name in {"event", "data"} and name not in fields,
                       f"unexpected SSE field: {line}")
                fields[name] = value.lstrip()
    expect(not fields, f"unterminated SSE frame: {fields}")
    types = [frame["type"] for frame in frames]
    expect(types[:1] == ["message_start"] and types[-2:] == ["message_delta", "message_stop"],
           f"bad SSE message boundaries: {types}")

    message = frames[0].get("message")
    expect(isinstance(message, dict) and message.get("type") == "message"
           and message.get("role") == "assistant" and message.get("content") == [],
           f"bad message_start payload: {frames[0]}")
    terminal, usage = frames[-2].get("delta"), frames[-2].get("usage")
    expect(isinstance(terminal, dict) and terminal.get("stop_reason") in ("end_turn", "max_tokens")
           and isinstance(usage, dict) and type(usage.get("output_tokens")) is int and usage["output_tokens"] > 0,
           f"bad message_delta payload: {frames[-2]}")

    index, active, has_content = 0, None, False
    for frame in frames[1:-2]:
        expect(frame.get("index") == index, f"expected content index {index}: {frame}")
        kind = frame["type"]
        if kind == "content_block_start":
            expect(active is None, f"block {index} started twice")
            block = frame.get("content_block")
            expect(isinstance(block, dict) and block.get("type") in ("text", "thinking")
                   and block.get(block["type"]) == "", f"bad content block start: {frame}")
            active, has_content = block["type"], False
        elif kind == "content_block_delta":
            delta = frame.get("delta")
            expect(active is not None and isinstance(delta, dict), f"bad delta for block {index}: {frame}")
            if active == "thinking" and delta.get("type") == "signature_delta":
                expect(isinstance(delta.get("signature"), str), f"bad thinking signature: {frame}")
            else:
                expect(delta.get("type") == f"{active}_delta" and isinstance(delta.get(active), str),
                       f"bad {active} delta: {frame}")
                has_content |= bool(delta[active])
        elif kind == "content_block_stop":
            expect(active is not None and has_content, f"block {index} stopped without content")
            index, active = index + 1, None
        else:
            raise AssertionError(f"unexpected SSE event inside message: {kind}")
    expect(index > 0 and active is None, "expected one or more complete content blocks")


BUDGET_PROMPT = (
    "Find the last three digits of 7^777. Work through the modular arithmetic carefully and "
    "independently verify it with a second method in your reasoning. In your final answer, "
    "output ONLY the three digits, no explanation or working."
)


@case(tier="core", os_reviewed=OS_REVIEWED)
def messages_pr_budget(api: Api):
    if api.model != "qwen3:0.6b":
        raise flm_api.Skip("requires qwen3:0.6b on NPU")
    log_name = os.environ.get("FLM_TEST_MESSAGES_SERVER_LOG")
    if not log_name:
        raise flm_api.Skip("set FLM_TEST_MESSAGES_SERVER_LOG to the serving process's log (set by NPU CI)")

    budget = 1024
    offset = Path(log_name).stat().st_size
    reply = post(api, max_tokens=budget + 256, temperature=0, top_k=1,
                 messages=[{"role": "user", "content": BUDGET_PROMPT}],
                 thinking={"type": "enabled", "budget_tokens": budget})
    expect(reply.status == 200, f"budget request returned {reply.status}: {reply.body}")
    counts = thinking_counts(log_name, offset)

    expect(counts and tuple(map(int, counts[-1])) == (budget, budget),
           f"expected the request to hit its thinking budget of {budget}, got {counts}")
    blocks = reply.body["content"]
    expect(blocks and blocks[0]["type"] == "thinking" and blocks[0]["thinking"]
           and any(b["type"] == "text" and b["text"].strip() for b in blocks[1:]),
           "expected thinking followed by nonempty text")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def messages_manual_budget(api: Api):
    """Slow NPU fixture: both requests must use the same prompt and total output limit.

    Manual: needs qwen3:4b on the flm NPU backend and FLM_TEST_MESSAGES_BUDGET=1.
    """
    if os.environ.get("FLM_TEST_MESSAGES_BUDGET") != "1":
        raise flm_api.Skip("set FLM_TEST_MESSAGES_BUDGET=1 on the Qwen3-4B FLM NPU backend")
    prompt = BUDGET_PROMPT
    log_name = os.environ.get("FLM_TEST_MESSAGES_SERVER_LOG")
    log = Path(log_name) if log_name else None
    def run(n):
        offset = log.stat().st_size if log else 0
        reply = post(api, max_tokens=4096, temperature=0, messages=[{"role":"user","content":prompt}],
                     thinking={"type":"enabled","budget_tokens":n})
        expect(reply.status==200, f"budget {n} returned {reply.status}")
        blocks=reply.body["content"]
        reason="".join(b["thinking"] for b in blocks if b["type"]=="thinking")
        answer="".join(b["text"] for b in blocks if b["type"]=="text")
        expect(reason and answer and reply.body["usage"]["output_tokens"]>n, "did not return both stages")
        if log:
            counts = thinking_counts(log, offset)
            expect(counts and tuple(map(int,counts[-1]))==(n,n), f"expected a binding {n}-token budget: {counts}")
        return reason,answer,reply.body["stop_reason"]
    low, answer, stop = run(1024)
    high, _, _ = run(1536)
    expect(high.startswith(low) and len(high)>len(low), "the numeric budget did not change the reasoning boundary")
    expect(stop=="end_turn" and "207" in answer[-100:], "small budget did not leave room for the final answer")
    payload={"model":api.model,"messages":[{"role":"user","content":prompt}],"max_tokens":4096,"temperature":0,
             "thinking":{"type":"enabled","budget_tokens":1024},"stream":True}
    req=urllib.request.Request(api.url.removesuffix("/chat/completions")+"/messages",json.dumps(payload).encode(),
                               {"Content-Type":"application/json"})
    reasoning=[]; output=[]; stream_stop=None
    with urllib.request.urlopen(req,timeout=api.timeout) as response:
        for line in response:
            if not line.startswith(b"data: "): continue
            event=json.loads(line[6:])
            delta=event.get("delta",{})
            if delta.get("type")=="thinking_delta": reasoning.append(delta["thinking"])
            if delta.get("type")=="text_delta": output.append(delta["text"])
            if event["type"]=="message_delta": stream_stop=delta["stop_reason"]
    expect(("".join(reasoning),"".join(output),stream_stop)==(low,answer,stop),"JSON/SSE budget responses differ")


@case(tier="variant", scope="once", os_reviewed=CALL_REVIEWED)
def messages_unknown_model(api: Api):
    reply = post_stream_error(api, model="wp47-no-such-model:1b")
    expect(reply.status == 404 and reply.body.get("type") == "error" and
           reply.body.get("error", {}).get("type") == "not_found_error" and
           "model" in reply.body["error"]["message"], str(reply.body))


@case(tier="variant", scope="once", os_reviewed=CALL_REVIEWED)
def messages_invalid_image(api: Api):
    """Malformed inline image reports the Anthropic source path before loading any model."""
    status, _, catalog = call(api, "GET", "/v1/models")
    expect(status == 200 and isinstance(catalog, dict), f"GET /v1/models returned {status}: {catalog}")
    vision_models = [m["id"] for m in catalog.get("data", []) if "vision" in (m.get("capabilities") or [])]
    if not vision_models:
        raise flm_api.Skip("no vision model in the local catalog")
    target = api.model if api.model in vision_models else vision_models[0]
    bad_image = {
        "model": target,
        "system": "Be brief.",
        "messages": [{
            "role": "user",
            "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "!!!not-base64!!!"}}],
        }],
    }
    for reply in (post(api, **bad_image), post_stream_error(api, **bad_image)):
        expect(reply.status == 400 and reply.body.get("type") == "error" and
               reply.body.get("error", {}).get("type") == "invalid_request_error",
               f"expected 400 invalid_request_error: {reply.status} {reply.body}")
        msg = reply.body["error"]["message"]
        expect(msg.count("messages[0].content[0].source.data") == 1 and "image_url" not in msg,
               f"expected single Anthropic source path without OpenAI image_url: {msg!r}")


@case(tier="variant", scope="once", os_reviewed=CALL_REVIEWED)
def messages_unsupported_budget(api: Api):
    # Must refuse at ingress; this model must not be downloaded or made resident.
    reply = post_stream_error(api, model="gpt-oss:20b", max_tokens=2048,
                              thinking={"type": "enabled", "budget_tokens": 1024})
    if reply.status == 404:  # Not in this platform's catalog.
        raise flm_api.Skip("gpt-oss:20b not in the local catalog")
    expect(reply.status == 400 and reply.body.get("type") == "error" and
           "thinking.budget_tokens" in reply.body["error"]["message"], str(reply.body))


@case(tier="variant", scope="once", os_reviewed=CALL_REVIEWED)
def messages_browser_preflight(api: Api):
    status, headers, _ = call(api, "OPTIONS", "/v1/messages", headers={
        "Origin": "http://localhost", "Access-Control-Request-Method": "POST"})
    allowed = headers.get("access-control-allow-headers", "").lower()
    if cors_mode(api) == "off":
        expect(not allowed, allowed)
    else:
        expect(status == 200 and "anthropic-version" in allowed and "x-api-key" in allowed,
               f"{status}: {allowed}")


CASES = flm_api.collect(globals())
if __name__ == "__main__":
    flm_api.main(CASES, __doc__)
