"""Opt-in Windows Qwen4 text server checks. Never select another model or start a server."""
import argparse
from io import BytesIO
import json
import re
from time import perf_counter_ns
import urllib.error
import urllib.request
import uuid


SIBLING_POSTS = ("/v1/responses", "/v1/messages", "/v1/completions", "/api/chat", "/api/generate",
                 "/api/show", "/api/pull", "/v1/embeddings", "/api/embeddings", "/v1/rerank",
                 "/v1/systemone", "/v1/audio/speech", "/tokenize", "/apply-template")
SIBLING_GETS = ("/api/tags", "/api/ps", "/api/version", "/v1/version", "/api/npu/status")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(get):
    data = get("/v1/models")["data"]
    check(len(data) == 1 and data[0].get("backend") == "adaptive-moe",
          "expected exactly one adaptive model")
    model = data[0]
    check(model["id"].endswith("-adaptive-moe:local") and model["device"] == "gpu" and
          model["context_length"] == 2048 and model["capabilities"] == ["completion"] and
          model["supported_parameters"] == [], "unexpected model capabilities")
    for key in ("input_modalities", "output_modalities"):
        check(model["architecture"][key] == ["text"], "expected text-only model")
    return model["id"]


def refusals(request, tag):
    message = {"role": "user", "content": "Hi"}
    for code, change in (
        (404, {"model": "unknown:wrong"}),
        (400, {"model": None, "backend": "flm"}),
        (400, {"model": "model-faker", "think": True}),
        (400, {"model": tag.removesuffix(":local"), "enable_thinking": True}),
        (400, {"tools": [{"type": "function"}]}),
        (400, {"stop": ["x"]}),
        (400, {"reasoning": {"effort": "high"}}),
        (400, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
        (400, {"max_tokens": 2048, "max_completion_tokens": None}),
    ):
        for stream in (False, True):
            body = {"messages": [message], "stream": stream, **change}
            error = request("/v1/chat/completions", body, code)
            check(bool(error["error"]["message"]), "missing structured refusal")
            check(inventory(request) == tag, "rejection changed the loaded model")

    # Only the loaded engine can count the rendered prompt against its context.
    long_prompt = {"role": "user", "content": "word " * 4096}
    for stream in (False, True):
        error = request("/v1/chat/completions", {"messages": [long_prompt], "stream": stream}, 400)
        check("2048" in error["error"]["message"], "expected the fixed-context refusal")

    # The real route wiring. Error bodies differ by protocol; status and JSON type do not.
    for path in SIBLING_POSTS:
        for stream in (False, True):
            request(path, {"model": tag, "messages": [message], "prompt": "Hi", "input": "Hi",
                           "stream": stream}, 400)
    for path in SIBLING_GETS:
        request(path, expected=400)
    request("/v1/route", {"messages": [message]}, 404)  # never registered here
    request("/v1/flm/devices", expected=404)

    check(request("/api/cancel", {"request_id": "adaptive-no-such-request"}).get("cancelled") is False,
          "cancel claimed an unknown request")
    check(request("/health") == {"status": "ok", "model": tag}, "server unhealthy after refusals")
    check(inventory(request) == tag, "rejection changed the loaded model")


def live_cancel(open_stream, request, tag, request_id):
    path = "/v1/chat/completions"
    prompt = {"role": "user", "content": "Count from 1 to 1000, one number per line."}
    body = {"model": tag, "messages": [prompt], "stream": True, "temperature": 0, "top_k": 1,
            "max_tokens": 1024, "request_id": request_id}
    with open_stream(path, body) as response:
        check(response.status == 200 and response.headers.get_content_type() == "text/event-stream",
              f"expected a running SSE response, got HTTP {response.status}")
        head = [response.readline()]
        while head[-1] not in (b"\n", b"\r\n"):
            check(head[-1], "stream ended before its first event")
            head.append(response.readline())
        check(request("/api/cancel", {"request_id": request_id}).get("cancelled") is True,
              "cancel did not find the running request")
        wire = b"".join(head) + response.read()
    # A cancelled turn ends with "stop"; "length" means generation ran on to the cap.
    read_chat_sse(BytesIO(wire), tag)
    check(request("/api/cancel", {"request_id": request_id}).get("cancelled") is False,
          "the finished request is still registered")


def chat_choice(data, tag, kind):
    check(isinstance(data, dict), "expected a Chat JSON object")
    check("error" not in data, f"Chat error: {data.get('error')!r}")
    check(data.get("object") == kind, f"unexpected Chat object {data.get('object')!r}")
    check(data.get("model") == tag, f"expected model {tag!r}, got {data.get('model')!r}")
    response_id = data.get("id")
    check(isinstance(response_id, str) and response_id.startswith("chatcmpl-") and
          response_id[len("chatcmpl-"):].strip(), f"invalid completion id {response_id!r}")
    choices = data.get("choices")
    check(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
          "expected one choice object")
    index = choices[0].get("index")
    check(type(index) is int and index == 0, f"unexpected choice index {index!r}")
    return response_id, choices[0]


def require_stop(reason):
    check(reason != "length", "Chat output truncated (finish_reason='length')")
    check(reason == "stop", f"unexpected finish_reason {reason!r}")


def nonempty_text(text):
    check(isinstance(text, str) and text.strip(), "expected non-empty assistant text")
    return text


def read_chat_json(body, tag):
    response_id, choice = chat_choice(body, tag, "chat.completion")
    require_stop(choice.get("finish_reason"))
    message = choice.get("message")
    check(isinstance(message, dict) and message.get("role") == "assistant" and
          message.keys() <= {"role", "content"}, "expected a plain text assistant message")
    return response_id, nonempty_text(message.get("content"))


def sse_payloads(lines):
    data = []
    for line in lines:
        check(line.endswith(b"\n"), "truncated SSE line")
        line = line[:-1].removesuffix(b"\r")
        if not line:
            if data:
                yield b"\n".join(data)
                data.clear()
        elif not line.startswith(b":"):
            check(line.startswith(b"data:"), "unexpected SSE field")
            data.append(line[5:].removeprefix(b" "))
    check(not data, "truncated SSE event")


def read_chat_sse(lines, tag, on_visible=None):
    stream_id, pieces = None, []
    stopped = done = False
    for payload in sse_payloads(lines):
        check(not done, "SSE data after [DONE]")
        if payload == b"[DONE]":
            check(stopped, "SSE [DONE] before finish_reason")
            done = True
            continue  # read to HTTP body end; don't hide extra events after [DONE]
        chunk_id, choice = chat_choice(json.loads(payload.decode("utf-8")), tag,
                                       "chat.completion.chunk")
        check(not stopped, "SSE chunk after finish_reason")
        first = stream_id is None
        check(first or chunk_id == stream_id, "SSE completion id changed")
        stream_id = chunk_id
        delta = choice.get("delta")
        check(isinstance(delta, dict) and delta.keys() <= {"role", "content"},
              "expected a plain text SSE delta")
        check(delta.get("role") == "assistant" if first else "role" not in delta,
              "expected the assistant role only on the first SSE chunk")
        check("finish_reason" in choice, "SSE chunk lacks finish_reason")
        piece = delta.get("content")
        reason = choice["finish_reason"]
        if reason is None:
            check(isinstance(piece, str) or (first and piece is None), "expected string SSE content")
            if piece:
                pieces.append(piece)
                if on_visible and piece.strip():
                    on_visible()
                    on_visible = None
        else:
            require_stop(reason)
            check(not first and piece in (None, ""), "expected a separate, empty SSE finish chunk")
            stopped = True
    check(done, "SSE ended without [DONE]")
    return stream_id, nonempty_text("".join(pieces))


def check_answer(text, expected):
    # Grade a bounded arithmetic task, not literal output parity between paths.
    match = re.fullmatch(r"\s*([0-9]+)\.?\s*", text)
    check(match is not None and int(match[1]) == expected,
          f"expected the integer {expected}, got {text!r}")


def live_chat(request, tag, attempts=None):
    path = "/v1/chat/completions"
    options = {"model": tag, "backend": "adaptive-moe", "think": False,
               "temperature": 0, "top_k": 1, "max_tokens": 32,
               "some_new_field": 1}  # ignored, as other servers do
    def turn(messages, expected, previous=None):
        stream = previous is not None
        body = dict(options, messages=messages, stream=stream)
        kwargs = {"sse": True} if stream else {}
        if attempts is not None:
            row = dict(attempt_id=2 if stream else 1, stream=stream,
                       first_visible_ns=None, status="failed")

            def visible():
                row["first_visible_ns"] = perf_counter_ns() - start

            if stream:
                kwargs["on_visible"] = visible
            start = perf_counter_ns()
        try:
            reply = request(path, body, **kwargs)
            if attempts is not None:
                row["terminal_ns"] = perf_counter_ns() - start
            response_id, text = reply if stream else read_chat_json(reply, tag)
            check(response_id != previous, "follow-up reused completion id")
            check_answer(text, expected)
            if attempts is not None:
                row["status"] = "ok"
            return response_id, text
        finally:
            if attempts is not None:
                if "terminal_ns" not in row:
                    row["terminal_ns"] = perf_counter_ns() - start
                attempts.write(json.dumps(row) + "\n")
                attempts.flush()

    first = {"role": "user", "content": "What is 17 plus 26? Reply with just the decimal integer."}
    response_id, text = turn([first], 43)
    followup = {"role": "user", "content": "Add 8 to your previous answer. Reply with just the decimal integer."}
    history = [first, {"role": "assistant", "content": text}, followup]
    turn(history, 51, response_id)


def read_http_reply(response, path, expected, *, sse_model=None, on_visible=None):
    check(response.status == expected, f"{path}: HTTP {response.status}, expected {expected}")
    if sse_model is not None:
        check(response.headers.get_content_type() == "text/event-stream", "expected an SSE response")
        if on_visible:
            # Observe the event as it arrives, not from a buffered transcript.
            # HTTPResponse.readline can return EOF with Content-Length outstanding.
            result = read_chat_sse(response, sse_model, on_visible)
            check(response.length in (None, 0), "truncated HTTP body after SSE")
            return result
        # This short smoke reads the whole body so HTTPResponse checks transport truncation too.
        return read_chat_sse(BytesIO(response.read()), sse_model)
    check(response.headers.get_content_type() == "application/json", "unexpected streaming response")
    return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--attempts", help="new client JSONL for --live-chat; one fresh exclusive server")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inventory-only", action="store_true", help="GET only; never posts a request")
    modes.add_argument("--live-chat", action="store_true",
                       help="send two positive Chat turns to an already-running, authorized dedicated server")
    modes.add_argument("--live-cancel", action="store_true",
                       help="cancel one running Chat stream on an already-running, authorized dedicated server")
    args = parser.parse_args()
    if args.attempts is not None and not args.live_chat:
        parser.error("--attempts requires --live-chat")

    def open_reply(path, body=None):
        raw = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.endpoint.rstrip("/") + path, raw,
                                     {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            return error

    def request(path, body=None, expected=200, *, sse=False, on_visible=None):
        with open_reply(path, body) as response:
            return read_http_reply(response, path, expected, sse_model=body["model"] if sse else None,
                                   on_visible=on_visible)

    tag = inventory(request)
    print("PASS dedicated adaptive text inventory")
    if args.live_chat:
        if args.attempts is None:
            live_chat(request, tag)
        else:
            with open(args.attempts, "x", encoding="utf-8") as attempts:
                live_chat(request, tag, attempts)
        check(inventory(request) == tag, "Chat changed the loaded model")
        print("PASS native JSON/SSE chat and follow-up smoke (not model or capacity qualification)")
    elif args.live_cancel:
        live_cancel(open_reply, request, tag, f"adaptive-cancel-{uuid.uuid4().hex}")
        live_chat(request, tag)  # the engine must still serve after the cancel
        check(inventory(request) == tag, "cancel changed the loaded model")
        print("PASS live cancel smoke and follow-up chat")
    elif not args.inventory_only:
        refusals(request, tag)
        print("PASS JSON/SSE pre-stream refusals, sibling routes and unchanged inventory")


if __name__ == "__main__":
    main()
