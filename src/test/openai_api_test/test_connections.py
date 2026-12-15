#!/usr/bin/env python3
"""Connection slots: every connection must give its slot back, however it ends.

The server accepts at most ``--socket`` connections at once (default 10) and
turns the rest away with an HTTP 503. A client that hangs up on a streaming reply used to
keep its slot forever, so after that many dropped streams the server turned
every connection away until it was restarted. These cases drop more clients
than the default limit allows, then check the limit is still exactly what it
should be: ``limit - 1`` idle sockets leave room for one request, ``limit``
idle sockets do not. A leaked slot fails the first check, a slot released twice
fails the second.

Needs a server started with the default ``--socket 10``.
For the intentional half-close cases, start it with ``--allow-request-half-close``
and set ``FLM_TEST_ALLOW_REQUEST_HALF_CLOSE=1`` for the test process.

Usage::

    python3 test_connections.py <model> [--endpoint URL] [-k NAME] [-v]
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import flm_api
from flm_api import Api, case, expect
from fixtures import user
from test_http_safety import cors_mode
from test_two_devices import counted_turn, read_stream

LIMIT = 10  # the default --socket
DROPS = LIMIT + 2  # more than the limit, so a leak per drop cannot go unnoticed
BARRIER_S = 180.0  # most we wait for the server to work through the dropped requests


def address(api: Api) -> tuple[str, int]:
    parts = urllib.parse.urlsplit(api.url)
    return parts.hostname or "127.0.0.1", parts.port or 80


def send_chat(api: Api, body: dict[str, Any]) -> socket.socket:
    payload = json.dumps(body).encode("utf-8")
    sock = socket.create_connection(address(api), timeout=api.timeout)
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 b"Content-Type: application/json\r\nContent-Length: " + str(len(payload)).encode()
                 + b"\r\n\r\n" + payload)
    return sock


def drop_clients(api: Api, *, stream: bool, wait_for_reply: bool) -> None:
    """Send DROPS long requests and hang up on each one."""
    body = api.body(user("Write a long story about a dragon."), max_tokens=200, stream=stream)
    for _ in range(DROPS):
        sock = send_chat(api, body)
        if wait_for_reply:
            sock.recv(4096)  # the first streamed bytes, or the whole non-streaming reply
        else:
            time.sleep(0.05)
        sock.close()
        time.sleep(0.2)
    drain(api)


def drain(api: Api) -> None:
    """Wait until the server has unwound every dropped request.

    A short request for the same model waits for earlier turns to unwind. It
    may be turned away while the queue or connection slots are full.
    """
    deadline = time.monotonic() + BARRIER_S
    while time.monotonic() < deadline:
        try:
            if api.post(api.body(user("Say hi."), max_tokens=4)).status == 200:
                time.sleep(0.5)
                return
        except OSError:
            pass  # turned away (limit reached) or reset: try again
        time.sleep(1.0)
    expect(False, f"server did not get through the dropped requests within {BARRIER_S:.0f}s")


def models_ok(api: Api) -> bool:
    """GET /v1/models; False when the server turns the connection away."""
    url = api.url.replace("/chat/completions", "/models")
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            resp.read()
            return resp.status == 200
    except OSError:
        return False


def idle_sockets(api: Api, count: int) -> list[socket.socket]:
    socks = [socket.create_connection(address(api), timeout=5) for _ in range(count)]
    time.sleep(0.3)  # let the server accept them all
    return socks


def expect_exact_limit(api: Api) -> None:
    """The limit still admits LIMIT connections in total, and no more."""
    expect(models_ok(api), "server turns away a lone request")
    for idle, admitted in ((LIMIT - 1, True), (LIMIT, False)):
        socks = idle_sockets(api, idle)
        try:
            if admitted:
                got = models_ok(api)
            else:
                with socket.create_connection(address(api), timeout=5) as peer:
                    peer.sendall(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    with http.client.HTTPResponse(peer) as reply:
                        reply.begin()
                        expect(reply.status == 503, f"socket limit returned {reply.status}")
                        expect(reply.getheader("Retry-After") == "1", "missing Retry-After: 1")
                        expect(reply.getheader("Connection") == "close", "missing Connection: close")
                        expect(json.loads(reply.read())["error"]["type"] == "service_unavailable_error",
                               "unexpected socket-limit error")
                got = False
        finally:
            for sock in socks:
                sock.close()
        time.sleep(0.5)
        expect(got == admitted, f"with {idle} idle connections a request was "
                                f"{'served' if got else 'turned away'}, expected "
                                f"{'served' if admitted else 'turned away'} (leaked or double-released slots)")


def half_closed_chat(api: Api, *, stream: bool, queued: bool) -> None:
    body = api.body(user("Count from one to ten."), stream=stream, min_tokens=16, max_tokens=16)
    if stream:
        body["stream_options"] = {"include_usage": True}
    with send_chat(api, body) as sock:
        if queued:
            url = api.url.replace("/v1/chat/completions", "/v1/flm/devices")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with urllib.request.urlopen(url, timeout=5) as state:
                    if json.load(state)["server"]["queued_requests"] == 1:
                        break
                time.sleep(0.025)
            else:
                raise AssertionError("request never entered the queue before half-close")
        # The complete HTTP request precedes FIN. The receive half is still open.
        sock.shutdown(socket.SHUT_WR)
        with http.client.HTTPResponse(sock) as response:
            response.begin()
            expect(response.status == 200, f"half-closed client got HTTP {response.status}")
            expect(response.getheader("Connection") == "close", "missing Connection: close")
            if stream:
                expect(response.headers.get_content_type() == "text/event-stream", "expected SSE")
                _, _, tokens = read_stream(response, api.model)  # content, finish and [DONE]
            else:
                expect(response.headers.get_content_type() == "application/json", "expected JSON")
                reply = json.load(response)
                choice = reply["choices"][0]
                message = flm_api.check_message_contract(choice)
                expect(reply["model"] == api.model and choice["finish_reason"] in ("stop", "length"), str(choice))
                expect(message.get("content") or message.get("reasoning_content"), "empty half-close reply")
                tokens = reply["usage"]["completion_tokens"]
            expect(tokens == 16, f"half-close truncated the reply to {tokens} tokens")


@case(tier="manual", sensitive=("os",))
def write_half_close_idle(api: Api) -> None:
    """A write half-close on an idle request still gets its reply.

    Manual: needs a server started with --allow-request-half-close, and
    FLM_TEST_ALLOW_REQUEST_HALF_CLOSE=1.
    """
    if os.getenv("FLM_TEST_ALLOW_REQUEST_HALF_CLOSE") != "1":
        raise flm_api.Skip("requires --allow-request-half-close")
    for stream in (True, False):
        half_closed_chat(api, stream=stream, queued=False)


@case(tier="manual", sensitive=("os",))
def write_half_close_queued(api: Api) -> None:
    """A write half-close on a queued request still gets its reply.

    Manual: needs a server started with --allow-request-half-close, and
    FLM_TEST_ALLOW_REQUEST_HALF_CLOSE=1.
    """
    if os.getenv("FLM_TEST_ALLOW_REQUEST_HALF_CLOSE") != "1":
        raise flm_api.Skip("requires --allow-request-half-close")
    endpoint = api.url.removesuffix("/v1/chat/completions")
    for stream in (True, False):
        started = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            leader = pool.submit(counted_turn, endpoint, api.model, 96, started.set)
            expect(started.wait(api.timeout), "no content from leading request")
            half_closed_chat(api, stream=stream, queued=True)
            expect(len(leader.result()) > 1, "leading stream did not finish normally")


@case(tier="variant", sensitive=("os",), guards="#1261, #1254")
def connections_are_reused_up_to_the_cap(api: Api) -> None:
    """Fully read replies keep one TCP connection for --max-requests-per-connection requests.

    FLM_TEST_MAX_REQUESTS names the server's value (default 100); 1 checks close-only mode.
    """
    cap = int(os.environ.get("FLM_TEST_MAX_REQUESTS", "100"))
    host, port = address(api)
    client = http.client.HTTPConnection(host, port, timeout=api.timeout)
    stream = json.dumps(api.body(user("Say hi."), max_tokens=4, stream=True))
    plain = json.dumps(api.body(user("Say hi."), max_tokens=4))
    exchanges = [("GET", "/v1/models", None), ("POST", "/v1/chat/completions", stream),
                 ("POST", "/v1/chat/completions", plain)]
    if cors_mode(api) != "off":  # without CORS, OPTIONS is a 404 and closes
        exchanges.insert(1, ("OPTIONS", "/v1/models", None))
    exchanges += [("GET", "/v1/models", None)] * max(0, cap + 1 - len(exchanges))
    sockets: list[socket.socket] = []  # kept alive: a closed client port may be reused, an object is not
    try:
        for n, (method, path, payload) in enumerate(exchanges, 1):
            headers = {"Content-Type": "application/json"}
            if method == "OPTIONS":
                headers.update({"Origin": "http://localhost", "Access-Control-Request-Method": "GET"})
            client.request(method, path, body=payload, headers=headers)
            sockets.append(client.sock)
            # HTTPConnection drops its reference as soon as it sees Connection: close.
            # Retain a file handle to check that the peer actually sends EOF after the body.
            with client.sock.makefile("rb", buffering=0) as raw, client.getresponse() as reply:
                expect(reply.status == 200, f"request {n} {method} {path}: {reply.status}")
                data = reply.read()
                if payload == stream:
                    expect(b"data: [DONE]" in data, "incomplete SSE stream")
                last = n % cap == 0
                expect((reply.getheader("Connection") == "close") == last,
                       f"request {n} {method} {path}: Connection {reply.getheader('Connection')!r}, cap {cap}")
                if last:
                    expect(raw.read(1) == b"", f"request {n}: expected EOF after Connection: close")
        # Request n travels on connection (n - 1) // cap, and every connection is a new one.
        ids = [id(s) for s in sockets]
        groups = [ids[i:i + cap] for i in range(0, len(ids), cap)]
        expect(all(len(set(g)) == 1 for g in groups) and len({g[0] for g in groups}) == len(groups),
               f"{len(ids)} requests used {len(set(ids))} connections with cap {cap}")
    finally:
        client.close()


@case(tier="core", scope="once", sensitive=("os",), guards="#1226")
def closed_requests_and_errors_end_the_connection(api: Api) -> None:
    """Connection: close, HTTP/1.0 and an error reply each end the connection after the reply."""
    host, port = address(api)
    for request, status in ((b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", 200),
                            (b"GET /v1/models HTTP/1.0\r\nHost: localhost\r\n\r\n", 200),
                            (b"GET /v1/missing HTTP/1.1\r\nHost: localhost\r\n\r\n", 404)):
        with socket.create_connection((host, port), timeout=api.timeout) as sock:
            # A second request on the same socket must not be answered.
            sock.sendall(request + b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            sock.settimeout(3.0)  # well under the 5 s header deadline: the server closes, not its timer
            data = b""
            try:
                while chunk := sock.recv(65536):
                    data += chunk
            except ConnectionResetError:
                pass  # unread pipelined bytes may turn the close into a reset
            expect(data.count(b"HTTP/1.") == 1, f"{request.splitlines()[0]!r}: {data.count(b'HTTP/1.')} replies")
            expect(data[9:12] == b"%d" % status, f"{request.splitlines()[0]!r}: {data[:40]!r}")


OLLAMA_FAULT = "FLM_TEST_PREFILL_FAULT: say hi."  # the test_errors.py hook


@case(tier="full", guards="#1226",
      os_reviewed="Ollama API, unmaintained; the OS-specific close paths are the sensitive cases")
def ollama_failures_end_the_connection(api: Api) -> None:
    """A failed /api/generate or /api/chat ends its connection, even when its reply is a 200.

    Needs a server started with FLM_TEST_PREFILL_FAULT=false: the refused prefill then answers
    {"error": "Max length reached"}, or done_reason "error" on non-streaming /api/chat, with
    HTTP 200. With =throw every reply is a 500, which closes anyway.
    """
    host, port = address(api)
    requests = [("/api/generate", {"model": api.model, "prompt": OLLAMA_FAULT, "stream": stream})
                for stream in (True, False)]
    requests += [("/api/chat", {"model": api.model, "messages": user(OLLAMA_FAULT), "stream": stream})
                 for stream in (True, False)]
    for n, (path, body) in enumerate(requests):
        where = f"{path} stream={body['stream']}"
        payload = json.dumps(body).encode()
        with socket.create_connection((host, port), timeout=api.timeout) as sock:
            # A second request on the same socket must not be answered.
            sock.sendall(f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                         f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload
                         + b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            data = b""
            try:
                while chunk := sock.recv(65536):
                    data += chunk
            except ConnectionResetError:
                pass  # unread pipelined bytes may turn the close into a reset
        first = data.split(b"HTTP/1.1 ")[1] if data.startswith(b"HTTP/1.1 ") else b""
        if not (first.startswith(b"500") or (first.startswith(b"200") and b'"error"' in first)):
            if n == 0:
                raise flm_api.Skip("the server was not started with FLM_TEST_PREFILL_FAULT")
            expect(False, f"{where}: the injected fault did not fail the request: {data[:300]!r}")
        expect(data.count(b"HTTP/1.1 ") == 1, f"{where}: {data.count(b'HTTP/1.1 ')} replies on one connection")


@case(tier="variant", sensitive=("os",), guards="#680, 120ab796, #1197")
def dropped_streams_release_their_slot(api: Api) -> None:
    """More hang-ups mid-stream than the limit allows leave the limit intact."""
    drop_clients(api, stream=True, wait_for_reply=True)
    expect_exact_limit(api)


@case(tier="variant", sensitive=("os",), guards="#680")
def dropped_streams_before_first_chunk(api: Api) -> None:
    """Hanging up straight after sending a streaming request (during prefill)."""
    drop_clients(api, stream=True, wait_for_reply=False)
    expect_exact_limit(api)


@case(tier="variant", sensitive=("os",), guards="#680")
def dropped_non_streaming_requests(api: Api) -> None:
    """Hanging up on a non-streaming request while it generates."""
    drop_clients(api, stream=False, wait_for_reply=False)
    expect_exact_limit(api)


@case(tier="variant",
      os_reviewed="the clean close; the OS-specific close paths are the sensitive cases")
def finished_requests_release_their_slot(api: Api) -> None:
    """Completed streaming and non-streaming requests release exactly once."""
    for stream in (True, False):
        for _ in range(DROPS):
            body = api.body(user("Say hi."), max_tokens=8)
            if stream:
                api.ok_stream(body)
            else:
                api.ok(body)
    expect_exact_limit(api)


@case(tier="core", scope="once", sensitive=("os",), guards="120ab796")
def idle_and_malformed_connections(api: Api) -> None:
    """Connections that open and close, or send garbage, release their slot."""
    host, port = address(api)
    for _ in range(DROPS):
        socket.create_connection((host, port), timeout=5).close()
    for junk in (b"GARBAGE\r\n\r\n", b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc"):
        for _ in range(DROPS):
            sock = socket.create_connection((host, port), timeout=5)
            sock.sendall(junk)
            time.sleep(0.05)
            sock.close()
    time.sleep(1.0)
    expect_exact_limit(api)


@case(tier="core", sensitive=("os",), guards="#680 (after the dropped connections)")
def server_still_serves(api: Api) -> None:
    """After all the hang-ups a normal request still succeeds."""
    flm_api.check_message_contract(api.ok(api.body(user("Say hi."), max_tokens=16)))


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
