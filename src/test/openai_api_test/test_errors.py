#!/usr/bin/env python3
"""Requests the server must refuse with an HTTP 4xx instead of serving loosely.

Each malformed tool_choice / response_format is rejected with a 400, and a
model name the catalog does not have with a 404, before any generation
starts, with an OpenAI style error body
(``{"error": {"message", "type": "invalid_request_error", "code": 400}}``),
for streaming requests too. A good request afterwards must still work:
a rejection must not leave the server in a bad state.

A prompt that cannot be prefilled is refused too, on /v1/chat/completions and
/v1/completions: a prompt longer than the context gets a 4xx naming the
problem, and a prefill that fails in the engine an HTTP 500, never a 200 that
reads as an empty reply. A streamed request gets the same status, or, once
its stream has started, an error event followed by ``[DONE]``.

The engine failure is injected: a server started with
``FLM_TEST_PREFILL_FAULT=throw`` (or ``false``) fails the prefill of every
prompt containing the text ``FLM_TEST_PREFILL_FAULT``, and only those. The
``prefill_fault`` cases skip against a server without it.

Usage::

    python3 test_errors.py <model> [--endpoint URL] [-k NAME] [-v]
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import flm_api
from flm_api import Api, case, expect
from fixtures import WEATHER_TOOLS, function_choice, json_schema_format, user

# Why the cases that send raw HTTP are not OS-sensitive (flm_api.case).
OS_REVIEWED = "http.client only sends raw bodies and reads the status; errors are OS-neutral host code"


def expect_400(api: Api, fields: dict[str, Any], message_part: str) -> None:
    """Non-streaming and streaming both refuse, naming the problem."""
    body = api.body(user("hi"), max_tokens=8, **fields)
    resp = api.post(body)
    expect(resp.status == 400, f"expected HTTP 400, got {resp.status}: {resp.body}")
    err = resp.body.get("error")
    expect(isinstance(err, dict), f"error body is not an object: {resp.body}")
    expect(err.get("type") == "invalid_request_error", f"error type is {err.get('type')!r}")
    expect(message_part in str(err.get("message")), f"message {err.get('message')!r} lacks {message_part!r}")

    s = api.stream(body)
    expect(s.status == 400, f"streaming: expected HTTP 400, got {s.status}")
    expect(not s.chunks, "streaming: chunks were sent before the rejection")


@case(tier="core", scope="once")
def bad_tool_choice_string(api: Api) -> None:
    """An unknown tool_choice string."""
    expect_400(api, {"tools": WEATHER_TOOLS, "tool_choice": "sometimes"}, "tool_choice must be")


@case(tier="core", scope="once")
def bad_tool_choice_object(api: Api) -> None:
    """A tool_choice object without function.name."""
    expect_400(api, {"tools": WEATHER_TOOLS, "tool_choice": {"type": "function"}}, "tool_choice must be")


@case(tier="core", scope="once")
def required_without_tools(api: Api) -> None:
    """required with no tools to call."""
    expect_400(api, {"tool_choice": "required"}, "has no tools")


@case(tier="variant", scope="once")
def function_without_tools(api: Api) -> None:
    """A forced function with no tools at all."""
    expect_400(api, {"tool_choice": function_choice("get_weather")}, "has no tools")


@case(tier="core", scope="once")
def unknown_function(api: Api) -> None:
    """A forced function that is not among the tools."""
    expect_400(api, {"tools": WEATHER_TOOLS, "tool_choice": function_choice("launch_rocket")},
               "not in tools")


@case(tier="core", scope="once")
def bad_response_format_type(api: Api) -> None:
    """An unknown response_format type."""
    expect_400(api, {"response_format": {"type": "xml"}}, "response_format type must be")


@case(tier="core", scope="once")
def json_schema_without_schema(api: Api) -> None:
    """json_schema without its schema."""
    expect_400(api, {"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}},
               "needs json_schema.schema")


@case(tier="variant")
def uncompilable_schema(api: Api) -> None:
    """A schema the grammar compiler cannot build: a dangling $ref."""
    schema = {"type": "object", "properties": {"a": {"$ref": "#/$defs/Missing"}}, "required": ["a"]}
    expect_400(api, {"response_format": json_schema_format("bad", schema)}, "cannot build the decoding grammar")


@case(tier="variant", scope="once")
def unknown_model(api: Api) -> None:
    """A model name the catalog does not have is a 404 on both endpoints, as OpenAI's."""
    model = "no-such-model:1b"

    def expect_404(status: int, body: dict[str, Any], where: str) -> None:
        expect(status == 404, f"{where}: expected HTTP 404, got {status}: {body}")
        err = body.get("error")
        expect(isinstance(err, dict), f"{where}: error body is not an object: {body}")
        expect(err.get("type") == "invalid_request_error", f"{where}: error type is {err.get('type')!r}")
        expect(err.get("param") == "model", f"{where}: error param is {err.get('param')!r}")
        expect(model in str(err.get("message")), f"{where}: message {err.get('message')!r} lacks {model!r}")

    body = api.body(user("hi"), max_tokens=8, model=model)
    resp = api.post(body)
    expect_404(resp.status, resp.body, "chat")
    s = api.stream(body)
    expect_404(s.status, s.error or {}, "streaming chat")
    expect(not s.chunks, "streaming chat: chunks were sent before the rejection")

    url = api.url.replace("/v1/chat/completions", "/v1/completions")
    req = urllib.request.Request(url, data=json.dumps({"model": model, "prompt": "hi", "max_tokens": 8}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=api.timeout) as r:
            status, reply = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, reply = e.code, json.loads(e.read())
    expect_404(status, reply, "completions")


@case(tier="variant")
def null_options_are_unset(api: Api) -> None:
    """Options sent as null, as some clients do for unset ones, are not an error."""
    body = api.body(user("Say hi."), max_tokens=16, tools=WEATHER_TOOLS, tool_choice=None,
                    parallel_tool_calls=None, response_format=None, reasoning_effort=None,
                    presence_penalty=None, stream=None, max_completion_tokens=None)
    flm_api.check_message_contract(api.ok(body))


def stream_error(s: flm_api.Stream, where: str) -> dict[str, Any]:
    """A refused stream: an error status before any chunk, or an error event and then [DONE]."""
    if s.status >= 400:
        err = (s.error or {}).get("error")
        expect(isinstance(err, dict), f"{where}: error body is not an object: {s.error}")
        expect(not s.chunks, f"{where}: chunks were sent before the rejection")
        return err
    expect(s.status == 200 and s.error is None, f"{where}: HTTP {s.status}: {s.error}")
    errors = [c["error"] for c in s.chunks if "error" in c]
    expect(errors, f"{where}: HTTP 200 stream without an error event ({len(s.chunks)} chunks)")
    expect(isinstance(errors[0], dict), f"{where}: error event is not an object: {errors[0]}")
    expect(s.done, f"{where}: error event not followed by data: [DONE]")
    return errors[0]


def error_of(resp: flm_api.Response, where: str) -> dict[str, Any]:
    """The OpenAI error object of a refused non-streaming request, whose code is its status."""
    expect(resp.status >= 400, f"{where}: expected an error status, got {resp.status}: {str(resp.body)[:300]}")
    err = resp.body.get("error")
    expect(isinstance(err, dict), f"{where}: error body is not an object: {resp.body}")
    expect(err.get("code") == resp.status, f"{where}: error code {err.get('code')!r} is not the status {resp.status}")
    return err


def check_too_long(err: dict[str, Any], where: str) -> None:
    message = str(err.get("message") or "")
    expect(message, f"{where}: error without a message: {err}")
    expect("Max length reached" not in message, f"{where}: the fixed message, not the reason: {message!r}")
    expect("token" in message, f"{where}: message {message!r} does not say how long the prompt is")


def context_words(api: Api) -> int:
    """Words (about one token each) in a prompt surely longer than the model's context."""
    resp = api.post(api.body(user("Say hi."), max_tokens=8))
    usage = (resp.body.get("usage") if resp.status == 200 else None) or {}
    held = (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
    pct = usage.get("kv_token_occupancy_rate_percentage")
    if held and isinstance(pct, (int, float)) and pct > 0:
        return max(8192, int(1.25 * held * 100 / pct))  # a quarter over: enough, and the server logs every body
    return 1 << 18


@case(tier="variant")
def prompt_longer_than_context(api: Api) -> None:
    """A prompt the context cannot hold gets an error status naming the problem, on both endpoints."""
    text = "hello " * context_words(api)
    body = api.body(user(text), max_tokens=8)
    check_too_long(error_of(api.post(body), "chat"), "chat")
    check_too_long(stream_error(api.stream(body), "streaming chat"), "streaming chat")
    completion = {"model": api.model, "prompt": text, "max_tokens": 8}
    url = api.completions_url()
    check_too_long(error_of(api.post(completion, url), "completions"), "completions")
    check_too_long(stream_error(api.stream(completion, url), "streaming completions"), "streaming completions")
    flm_api.check_message_contract(api.ok(api.body(user("Say hi."), max_tokens=16)))


FAULT_PROMPT = "FLM_TEST_PREFILL_FAULT: say hi."


@case(tier="variant")
def prefill_fault(api: Api) -> None:
    """A prefill the engine fails is an HTTP 500 with an OpenAI error body, streamed or not, on both endpoints."""
    body = api.body(user(FAULT_PROMPT), max_tokens=8)
    resp = api.post(body)
    if resp.status == 200:
        # a 200 that carries an error is the bug this case is about, not a server without the hook
        expect(not (isinstance(resp.body, dict) and "error" in resp.body),
               f"chat: HTTP 200 with an error body: {str(resp.body)[:300]}")
        raise flm_api.Skip("the server was not started with FLM_TEST_PREFILL_FAULT")
    for where, r in (("chat", resp),
                     ("completions", api.post({"model": api.model, "prompt": FAULT_PROMPT, "max_tokens": 8},
                                              api.completions_url()))):
        err = error_of(r, where)
        expect(r.status == 500, f"{where}: expected HTTP 500, got {r.status}: {err}")
        expect(err.get("message"), f"{where}: error without a message: {err}")
        expect(err.get("type"), f"{where}: error without a type: {err}")
    for where, s in (("streaming chat", api.stream(body)),
                     ("streaming completions", api.stream({"model": api.model, "prompt": FAULT_PROMPT, "max_tokens": 8},
                                                          api.completions_url()))):
        err = stream_error(s, where)
        expect(s.status in (200, 500), f"{where}: expected HTTP 500, got {s.status}: {err}")
        expect(err.get("message"), f"{where}: error without a message: {err}")
    # the failed prefill must not leave anything behind for the next request
    flm_api.check_message_contract(api.ok(api.body(user("Say hi."), max_tokens=16)))
    flm_api.check_stream_contract(api.ok_stream(api.body(user("Say hi."), max_tokens=16)), include_usage=False)


def _raw_request(api: Api, method: str, path: str, body: bytes | None = None, *,
                 content_type: str | None = "application/json",
                 content_length: int | None = None) -> tuple[int, dict[str, str], Any]:
    u = urllib.parse.urlparse(api.url)
    base_path = u.path.removesuffix("/v1/chat/completions").rstrip("/")
    req_path = f"{base_path}{path}" if base_path else path
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname or "127.0.0.1", u.port, timeout=api.timeout)
    try:
        if content_length is not None:
            conn.putrequest(method, req_path)
            if content_type:
                conn.putheader("Content-Type", content_type)
            conn.putheader("Content-Length", str(content_length))
            conn.endheaders()
        else:
            headers = {"Content-Type": content_type} if content_type is not None else {}
            conn.request(method, req_path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        try:
            parsed: Any = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw
        return resp.status, hdrs, parsed
    finally:
        conn.close()


def _check_openai_err(status: int, body: Any, want_status: int, want_type: str, where: str) -> None:
    expect(status == want_status, f"{where}: status {status}, want {want_status} (body {body!r:.200})")
    err = body.get("error") if isinstance(body, dict) else None
    expect(isinstance(err, dict), f"{where}: expected OpenAI error object, got {body!r:.200}")
    expect(err.get("code") == want_status, f"{where}: error.code {err.get('code')!r}, want {want_status}")
    expect(err.get("type") == want_type, f"{where}: error.type {err.get('type')!r}, want {want_type!r}")
    expect("param" in err, f"{where}: OpenAI error missing 'param': {err!r:.200}")
    expect(isinstance(err.get("message"), str) and bool(err["message"]), f"{where}: empty message: {err!r:.200}")


def _check_ollama_err(status: int, body: Any, want_status: int, where: str) -> None:
    expect(status == want_status, f"{where}: status {status}, want {want_status} (body {body!r:.200})")
    err = body.get("error") if isinstance(body, dict) else None
    expect(isinstance(err, str) and bool(err), f"{where}: expected Ollama string error, got {body!r:.200}")


@case(tier="variant", os_reviewed=OS_REVIEWED)
def adaptive_moe_on_ordinary_server(api: Api) -> None:
    """Reject the dedicated backend after model validation, even for a requested stream."""
    status, _, health = _raw_request(api, "GET", "/health")
    expect(status == 200 and "model" in health, f"/health: {status} {health}")
    default = ("model", "No model is loaded") if health["model"] is None else ("backend", "adaptive-moe")
    for path, prompt in (("/v1/completions", {"prompt": "hi"}), ("/api/chat", {"messages": user("hi")}),
                         ("/api/generate", {"prompt": "hi"})):
        for fields, want, param, reason in (
            ({"model": api.model}, 400, "backend", "adaptive-moe"),
            ({"model": "no-such-model:1b"}, 404, "model", "no-such-model:1b"),
            ({}, 400, *default),
            ({"model": "model-faker"}, 400, *default),
        ):
            for stream in (False, True):
                body = {**prompt, **fields, "backend": "adaptive-moe", "stream": stream}
                status, headers, reply = _raw_request(api, "POST", path, json.dumps(body).encode())
                where = f"{path} {fields} stream={stream}"
                expect(headers["content-type"].split(";")[0] == "application/json", where)
                if path.startswith("/api/"):
                    _check_ollama_err(status, reply, want, where)
                    message = reply["error"]
                else:
                    _check_openai_err(status, reply, want, "invalid_request_error", where)
                    expect(reply["error"]["param"] == param, f"{where}: {reply}")
                    message = reply["error"]["message"]
                expect(reason in message, f"{where}: {message!r} lacks {reason!r}")


@case(tier="core", scope="once", os_reviewed=OS_REVIEWED)
def shape_follows_route(api: Api) -> None:
    """Server-layer and guard errors use OpenAI on /v1/*, Ollama on /api/*, and {detail} on System One."""
    for method, body in (("POST", b'{"model":"x"}'), ("GET", None)):
        st, _, parsed = _raw_request(api, method, "/v1/wp02-no-such-route", body,
                                     content_type="application/json" if body else None)
        _check_openai_err(st, parsed, 404, "not_found_error", f"{method} /v1/wp02-no-such-route")

    st, _, parsed = _raw_request(api, "POST", "/api/wp02-no-such-route", b"{}")
    _check_ollama_err(st, parsed, 404, "POST /api/wp02-no-such-route")

    st, _, parsed = _raw_request(api, "POST", "/v1/chat/completions", b'{"model": ')
    _check_openai_err(st, parsed, 400, "invalid_request_error", "malformed JSON /v1")

    st, _, parsed = _raw_request(api, "POST", "/api/chat", b'{"model": ')
    _check_ollama_err(st, parsed, 400, "malformed JSON /api")

    st, _, parsed = _raw_request(api, "POST", "/v1/chat/completions", content_length=300 * 1024 * 1024)
    _check_openai_err(st, parsed, 413, "invalid_request_error", "413 /v1/chat/completions")

    st, _, parsed = _raw_request(api, "POST", "/v1/systemone", content_length=300 * 1024 * 1024)
    expect(st == 413, f"413 /v1/systemone: status {st}, body {parsed!r:.200}")
    expect(isinstance(parsed, dict) and list(parsed.keys()) == ["detail"] and isinstance(parsed["detail"], str),
           f"413 /v1/systemone: expected {{detail}}, got {parsed!r:.200}")

    st, _, parsed = _raw_request(api, "GET", "/v1/systemone/wp02-no-such-route", content_type=None)
    expect(st == 404, f"404 /v1/systemone/wp02-no-such-route: status {st}, body {parsed!r:.200}")
    expect(isinstance(parsed, dict) and list(parsed.keys()) == ["detail"] and isinstance(parsed["detail"], str),
           f"404 /v1/systemone: expected {{detail}}, got {parsed!r:.200}")

    st, _, parsed = _raw_request(api, "POST", "/v1/audio/transcriptions", b'{"file":"x"}')
    _check_openai_err(st, parsed, 400, "invalid_request_error", "non-multipart /v1/audio/transcriptions")

    for path, payload in (("/api/chat", b'{"model":"x"}'), ("/api/embeddings", b'{"model":"x"}')):
        st, _, parsed = _raw_request(api, "POST", path, payload)
        _check_ollama_err(st, parsed, 400, f"missing field {path}")

    st, _, parsed = _raw_request(api, "POST", "/v1/chat/completions", b'{"model":"no-such-model:1b","messages":[]}')
    _check_openai_err(st, parsed, 400, "invalid_request_error", "empty messages /v1/chat/completions")
    expect(parsed["error"]["param"] == "messages", f"empty messages param: {parsed!r:.200}")

    st, _, parsed = _raw_request(api, "POST", "/v1/completions", b'{"model":"no-such-model:1b","prompt":""}')
    _check_openai_err(st, parsed, 400, "invalid_request_error", "empty prompt /v1/completions")
    expect(parsed["error"]["param"] == "prompt", f"empty prompt param: {parsed!r:.200}")


@case(tier="variant", scope="once", os_reviewed=OS_REVIEWED)
def wrong_type_is_400(api: Api) -> None:
    """Wrong field types return 400 on both /v1/* and /api/* instead of 500 or 200."""
    msgs = [{"role": "user", "content": "hi"}]
    for path, payload in (
        ("/v1/chat/completions", {"model": "no-such-model:1b", "messages": msgs, "max_tokens": "x"}),
        ("/v1/chat/completions", {"model": "no-such-model:1b", "messages": msgs, "stream": "yes"}),
        ("/v1/completions", {"model": "no-such-model:1b", "prompt": "hi", "stream": "yes"}),
    ):
        st, _, parsed = _raw_request(api, "POST", path, json.dumps(payload).encode("utf-8"))
        _check_openai_err(st, parsed, 400, "invalid_request_error", f"wrong type {path}")

    for path, payload in (
        ("/api/chat", {"model": "no-such-model:1b", "messages": msgs, "options": {"num_predict": "x"}}),
        ("/api/chat", {"model": "no-such-model:1b", "messages": msgs, "stream": "yes"}),
        ("/api/generate", {"model": "no-such-model:1b", "prompt": "hi", "max_tokens": "x"}),
    ):
        st, _, parsed = _raw_request(api, "POST", path, json.dumps(payload).encode("utf-8"))
        _check_ollama_err(st, parsed, 400, f"wrong type {path}")


@case(tier="variant", scope="once", os_reviewed=OS_REVIEWED)
def invalid_generation_parameters(api: Api) -> None:
    """Reject invalid sampling inputs as JSON even when the caller requested SSE."""
    common = [("n", 2), ("n", 0), ("n", "1"), ("max_tokens", 0), ("max_completion_tokens", 0.5),
              ("top_k", 2**32), ("top_p", 1.1), ("temperature", -0.1), ("min_p", -0.1),
              ("presence_penalty", 2.1), ("frequency_penalty", -2.1), ("repetition_penalty", 0),
              ("think", "true"), ("reasoning_effort", 1), ("stream", "true"), ("model", 1), ("backend", False)]
    for path, prompt, extras in (("/v1/chat/completions", {"messages": user("hi"), "logprobs": True}, [("top_logprobs", 21)]),
                                 ("/v1/completions", {"prompt": "hi"}, [])):
        for field, value in common + extras:
            errors = []
            for stream in (False, True):
                body = {**prompt, "model": api.model, "max_tokens": 4, "stream": stream, field: value}
                status, headers, reply = _raw_request(api, "POST", path, json.dumps(body).encode())
                where = f"{path}: {field}={value!r}, stream={stream}"
                _check_openai_err(status, reply, 400, "invalid_request_error", where)
                expect(headers["content-type"].split(";")[0] == "application/json", where)
                expect(reply["error"]["param"] == field, f"{where}: {reply!r}")
                if field == "n":
                    expect("one choice" in reply["error"]["message"], where)
                errors.append(reply["error"])
            expect(errors[0] == errors[1], f"streaming changed the error for {field}")


@case(tier="variant", os_reviewed=OS_REVIEWED)
def generation_parameter_boundaries(api: Api) -> None:
    """Both routes honor the budget (including its alias) and single-choice boundaries."""
    for path, prompt in (("/v1/chat/completions", {"messages": user("Count to ten.")}),
                         ("/v1/completions", {"prompt": "Count to ten: one,"})):
        for fields in ({"max_completion_tokens": 1, "top_p": 0},
                       {"max_tokens": 1, "max_completion_tokens": 8, "top_p": 1, "n": 1}):
            body = {**prompt, "model": api.model, "think": False, "temperature": 0, "ignore_eos": True,
                    "presence_penalty": -2, "frequency_penalty": -2, **fields}
            status, _, reply = _raw_request(api, "POST", path, json.dumps(body).encode())
            expect(status == 200 and len(reply["choices"]) == 1, f"{path}: {reply!r:.300}")
            expect(reply["usage"]["completion_tokens"] == 1, f"{path}: budget ignored: {reply['usage']}")


@case(tier="variant", scope="once")
def invalid_parameters_precede_model_selection(api: Api) -> None:
    """If validation moves past model selection this gets a model 404, not the parameter 400."""
    for url, prompt in ((api.url, {"messages": user("hi")}), (api.completions_url(), {"prompt": "hi"})):
        reply = api.post({**prompt, "model": "no-such-model:1b", "n": 2, "stream": True}, url)
        expect(reply.status == 400 and reply.body["error"]["param"] == "n", f"{url}: {reply.body}")


@case(tier="variant")
def rejected_request_preserves_settings(api: Api) -> None:
    """A rejected chat between two seeded text completions cannot alter their sampling."""
    body = {"model": api.model, "prompt": "The capital of France is", "max_tokens": 1, "seed": 42}

    def control() -> str:
        reply = api.post(body, api.completions_url())
        expect(reply.status == 200, str(reply.body))
        return reply.body["choices"][0]["text"]

    before = control()
    rejected = api.post(api.body(user("hi"), n=2, temperature=0.1))
    expect(rejected.status == 400 and rejected.body["error"]["param"] == "n", str(rejected.body))
    expect(control() == before, "the seeded control differed after a rejected request")


@case(tier="core")
def server_still_serves(api: Api) -> None:
    """After the rejections a normal request still succeeds."""
    flm_api.check_message_contract(api.ok(api.body(user("Say hi."), max_tokens=16)))


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
