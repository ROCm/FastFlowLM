"""Opt-in Windows Qwen4 text server checks. Never select another model or start a server."""
import argparse
from io import BytesIO
import json
import re
import urllib.error
import urllib.request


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
        (400, {"reasoning": {"effort": "high"}}),
        (400, {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}),
        (400, {"max_tokens": 2048, "max_completion_tokens": None}),
    ):
        for stream in (False, True):
            body = {"messages": [message], "stream": stream, **change}
            error = request("/v1/chat/completions", body, code)
            check(bool(error["error"]["message"]), "missing structured refusal")
            check(inventory(request) == tag, "rejection changed the loaded model")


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


def read_chat_sse(lines, tag):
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


def live_chat(request, tag):
    path = "/v1/chat/completions"
    options = {"model": tag, "backend": "adaptive-moe", "think": False,
               "temperature": 0, "top_k": 1, "max_tokens": 32}
    first = {"role": "user", "content": "What is 17 plus 26? Reply with just the decimal integer."}
    response_id, text = read_chat_json(request(path, dict(options, messages=[first], stream=False)), tag)
    check_answer(text, 43)
    followup = {"role": "user", "content": "Add 8 to your previous answer. Reply with just the decimal integer."}
    history = [first, {"role": "assistant", "content": text}, followup]
    stream_id, text = request(path, dict(options, messages=history, stream=True), sse=True)
    check(stream_id != response_id, "follow-up reused completion id")
    check_answer(text, 51)


def read_http_reply(response, path, expected, *, sse_model=None):
    check(response.status == expected, f"{path}: HTTP {response.status}, expected {expected}")
    if sse_model is not None:
        check(response.headers.get_content_type() == "text/event-stream", "expected an SSE response")
        # This short smoke reads the whole body so HTTPResponse checks transport truncation too.
        return read_chat_sse(BytesIO(response.read()), sse_model)
    check(response.headers.get_content_type() == "application/json", "unexpected streaming response")
    return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--inventory-only", action="store_true", help="GET only; never posts a request")
    modes.add_argument("--live-chat", action="store_true",
                       help="send two positive Chat turns to an already-running, authorized dedicated server")
    args = parser.parse_args()

    def request(path, body=None, expected=200, *, sse=False):
        raw = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(args.endpoint.rstrip("/") + path, raw,
                                     {"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return read_http_reply(response, path, expected, sse_model=body["model"] if sse else None)

    tag = inventory(request)
    print("PASS dedicated adaptive text inventory")
    if args.live_chat:
        live_chat(request, tag)
        check(inventory(request) == tag, "Chat changed the loaded model")
        print("PASS native JSON/SSE chat and follow-up smoke (not model or capacity qualification)")
    elif not args.inventory_only:
        refusals(request, tag)
        print("PASS 16 JSON/SSE pre-stream refusals and unchanged inventory")


if __name__ == "__main__":
    main()
