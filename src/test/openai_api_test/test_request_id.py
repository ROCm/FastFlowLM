#!/usr/bin/env python3
"""Check the diagnostic ID on the HTTP response, independently of JSON IDs and SSE frames.

Run against an isolated server with FLM_TEST_SERVER_LOG set to the file capturing its stdout. Set
FLM_TEST_LOG_CONTENT to the server's FLM_LOG_CONTENT value (0 or 1) for the concurrent log
case. The wire checks still run without log access; FLM_TEST_NO_ENGINE skips only real chat.
Set FLM_TEST_MAX_REQUESTS to the server's --max-requests-per-connection when it is not 100.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from urllib.parse import urlsplit

import flm_api
from flm_api import Api, Skip, case, expect
from test_http_safety import FOREIGN_ORIGIN, LOCAL_ORIGIN, cors_mode
from test_log_privacy import declared, log_since, log_size

# Why the cases that send raw HTTP are not OS-sensitive (flm_api.case);
# log_join_under_concurrency, which reads a log many threads wrote, is.
OS_REVIEWED = "http.client only reads headers; request IDs are OS-neutral host code"

CHAT = '/v1/chat/completions'
INBOUND = {'X-Request-Id': 'caller-header-marker', 'X-Client-Request-Id': 'client-header-marker',
           'Authorization': 'Bearer auth-marker', 'Content-Type': 'application/json'}


def connect(api):
    u = urlsplit(api.url)
    cls = http.client.HTTPSConnection if u.scheme == 'https' else http.client.HTTPConnection
    return cls(u.hostname, u.port, timeout=api.timeout)


def request(api, method, path, body=None, headers=None):
    with closing(connect(api)) as conn:
        conn.request(method, path, body, {**INBOUND, **(headers or {})})
        resp = conn.getresponse()
        return resp.status, resp.headers, resp.read()


def response_id(headers):
    values = headers.get_all('x-request-id') or []
    expect(len(values) == 1, f'expected exactly one x-request-id, got {values!r}')
    value = values[0]
    expect(bool(re.fullmatch(r'[!-~]{1,128}', value)) and ',' not in value, f'not one bounded opaque ID: {value!r}')
    expect(value not in INBOUND.values() and value != 'cancel-marker', 'server echoed a caller ID')
    return value


def settled_offset(api, log):
    """The log offset past every flm.http_response record queued so far.

    The server's console writer prints the records in order, each queued before its reply, so it can
    print the previous case's last record after that case is done. Once a fresh request's record is
    in the log, every earlier one is too: the records after it belong to the caller.
    """
    offset = log_size(log)
    _, hdr, _ = request(api, 'GET', '/v1/models')
    needle = f'flm.http_response id={response_id(hdr)} '.encode()
    deadline = time.monotonic() + 5
    while True:
        with open(log, 'rb') as f:
            f.seek(offset)
            text = f.read()
        at = text.find(needle)
        end = text.find(b'\n', at) if at >= 0 else -1
        if end >= 0:
            return offset + end + 1
        expect(time.monotonic() < deadline, 'the sentinel request was not logged within 5 s')
        time.sleep(0.05)


@case(tier="variant", scope="once", os_reviewed=OS_REVIEWED)
def normalized_scope_and_errors(api: Api) -> None:
    """Early and routed HTTP errors get IDs; a near-prefix or an Ollama route does not."""
    log = os.getenv('FLM_TEST_SERVER_LOG')
    offset = settled_offset(api, log) if log else 0
    seen = []
    for method, path, route, code, body, headers in [
        ('GET', '/v1/models/?q=1', '/v1/models', 200, None, {}), ('GET', '/v1', 'unmatched', 404, None, {}),
        ('GET', '/v1/systemone/missing', 'unmatched', 404, None, {}), ('POST', CHAT, CHAT, 400, b'{', {}),
        # Valid JSON reaches the embeddings handler; its callback stages a new error response.
        ('POST', '/v1/embeddings', '/v1/embeddings', 400, b'{}', {}),
        ('POST', CHAT, CHAT, 413, None, {'Content-Length': str(300 * 1024 * 1024)}),
    ]:
        status, hdr, payload = request(api, method, path, body, headers)
        expect(status == code, f'{method} {path}: expected {code}, got {status}')
        if path == '/v1/embeddings':
            expect(json.loads(payload)['error']['param'] == 'model', 'expected the embeddings validation error')
        seen.append((response_id(hdr), method, route, code))
    expect(len({r[0] for r in seen}) == len(seen), 'HTTP attempts reused an ID')
    for path in ('/api/version', '/v10/models', '/v1-other'):
        _, hdr, _ = request(api, 'GET', path, headers={'Origin': LOCAL_ORIGIN})
        expect(not hdr.get_all('x-request-id'), f'{path}: ID outside /v1')
        expect('x-request-id' not in exposed(hdr), f'{path}: ID exposed')
    if log:
        check_records(log, offset, seen)


@case(tier="variant", scope="once", os_reviewed=OS_REVIEWED)
def cors_and_preflight_reuse(api: Api) -> None:
    """A preflight and its follow-up GET each get their own ID, CORS headers and log record.

    They share one TCP connection exactly when the preflight succeeds (CORS on; without CORS it is an
    unmatched 404) and FLM_TEST_MAX_REQUESTS, the server's --max-requests-per-connection (default
    100), allows a second request. A reply that announces close must be followed by EOF.
    """
    mode = cors_mode(api)
    cap = int(os.environ.get('FLM_TEST_MAX_REQUESTS', '100'))
    reuse = mode != 'off' and cap > 1
    log = os.getenv('FLM_TEST_SERVER_LOG')
    offset = settled_offset(api, log) if log else 0
    origin = {'Origin': LOCAL_ORIGIN}
    with closing(connect(api)) as conn:
        conn.request('OPTIONS', '/v1/models', headers={**origin, 'Access-Control-Request-Method': 'GET',
                                                      'Access-Control-Request-Headers': 'x-example'})
        first_sock, first_addr = conn.sock, conn.sock.getsockname()
        # HTTPConnection drops its socket on Connection: close; keep a handle to see the server's EOF.
        with first_sock.makefile('rb', buffering=0) as raw:
            first = conn.getresponse()
            first_id = response_id(first.headers)
            expect(closes(first) == (not reuse),
                   f'preflight Connection {first.getheader("Connection")!r} with CORS {mode}, cap {cap}')
            first.read()
            if not reuse:
                expect_eof(first_sock, raw, 'preflight')
        if mode == 'off':
            expect(first.status == 404, f'preflight without CORS: {first.status}')
            expect(not any(k.lower().startswith('access-control-') for k in first.headers), 'CORS off changed')
        else:
            expect(first.status == 200 and first.getheader('Access-Control-Allow-Headers') == 'x-example',
                   'preflight permissions changed')
            expect('x-request-id' not in exposed(first.headers), 'expose the ID only on actual responses')
        conn.request('GET', '/v1/models', headers=origin)
        same = conn.sock is first_sock and conn.sock.getsockname() == first_addr
        expect(same == reuse, f'follow-up GET {"reused" if same else "did not reuse"} the preflight connection '
                              f'with CORS {mode}, cap {cap}')
        second = conn.getresponse()
        second_id = response_id(second.headers)
        expect(second.status == 200 and second_id != first_id, 'GET did not get its own ID')
        # The GET is request 2 on a reused connection, otherwise request 1 on a new one.
        expect(closes(second) == (cap == (2 if reuse else 1)),
               f'GET Connection {second.getheader("Connection")!r} with cap {cap}')
        expect(('x-request-id' in exposed(second.headers)) == (mode != 'off'), 'wrong header exposure on GET')
        if mode == 'off':
            expect(not any(k.lower().startswith('access-control-') for k in second.headers), 'CORS off changed')
        second.read()
    seen = [(first_id, 'OPTIONS', 'unmatched', first.status), (second_id, 'GET', '/v1/models', 200)]
    if mode == 'local':
        status, hdr, _ = request(api, 'GET', '/v1/models', headers={'Origin': FOREIGN_ORIGIN})
        expect(status == 403 and 'x-request-id' not in exposed(hdr), 'denied origin gained permission')
        seen.append((response_id(hdr), 'GET', '/v1/models', 403))
    expect(len({r[0] for r in seen}) == len(seen), f'replies shared an ID: {seen}')
    if log:
        check_records(log, offset, seen)


def closes(reply):
    return (reply.getheader('Connection') or '').lower() == 'close'


def expect_eof(sock, raw, what):
    sock.settimeout(3.0)  # well under the 5 s header deadline: the server closes, not its timer
    try:
        expect(raw.read(1) == b'', f'{what}: data after a Connection: close reply')
    except TimeoutError:
        expect(False, f'{what}: announced Connection: close but kept the connection open')


def exposed(headers):
    return {v.strip().lower() for line in headers.get_all('Access-Control-Expose-Headers', []) for v in line.split(',')}


@case(tier="variant", scope="once", os_reviewed=OS_REVIEWED)
def retry_and_stream(api: Api) -> None:
    if os.getenv('FLM_TEST_NO_ENGINE') == '1':
        raise Skip('needs a model for real chat and SSE')
    mode = cors_mode(api)
    body = api.body([{'role': 'user', 'content': 'Say hello.'}], max_tokens=8, request_id='cancel-marker')
    log = os.getenv('FLM_TEST_SERVER_LOG')
    offset = settled_offset(api, log) if log else 0
    seen = []
    for stream in (False, False, True):
        with closing(connect(api)) as conn:
            headers = {**INBOUND, 'Origin': LOCAL_ORIGIN} if stream else INBOUND
            conn.request('POST', CHAT, json.dumps(dict(body, stream=stream)).encode(), headers)
            reply = conn.getresponse()
            expect(reply.status == 200, f'chat status {reply.status}')
            rid = response_id(reply.headers)  # before reading any body or SSE event
            seen.append((rid, 'POST', CHAT, reply.status))
            if stream:
                expect(reply.getheader('Content-Type', '').startswith('text/event-stream'), 'expected SSE')
                if mode == 'off':
                    expect(not any(k.lower().startswith('access-control-') for k in reply.headers), 'CORS off on SSE')
                else:
                    expect(reply.getheader('Access-Control-Allow-Origin') in (LOCAL_ORIGIN, '*')
                           and 'x-request-id' in exposed(reply.headers), 'browser cannot read the SSE response ID')
                frames = [line[5:].strip() for line in reply if line.startswith(b'data:')]
                expect(len(frames) > 1 and frames[-1] == b'[DONE]', 'stream did not finish normally')
                objects = [json.loads(frame) for frame in frames[:-1]]
            else:
                objects = [json.load(reply)]
            expect(all(obj['id'] != rid and obj.get('choices') is not None for obj in objects),
                   'HTTP ID confused with a completion/chunk ID')
    if mode == 'local':
        status, hdr, _ = request(api, 'POST', CHAT, json.dumps(dict(body, stream=True)).encode(),
                                 {'Origin': FOREIGN_ORIGIN})
        expect(status == 403 and not hdr.get('Access-Control-Allow-Origin') and 'x-request-id' not in exposed(hdr),
               'denied stream request must have no CORS permission or ID exposure')
        seen.append((response_id(hdr), 'POST', CHAT, status))
    expect(len({r[0] for r in seen}) == len(seen), 'repeated chat/stream attempts shared an ID')
    if log:
        check_records(log, offset, seen)


@case(tier="variant", scope="once", sensitive=("os",))
def log_join_under_concurrency(api: Api) -> None:
    """FLM_TEST_SERVER_LOG names the isolated server log; run in both content logging modes."""
    log, _ = declared()
    offset = settled_offset(api, log)
    cases = [('GET', '/v1/models?query-marker', '/v1/models', 200),
             ('PROBEMARKER', '/v1/private-path-marker', 'unmatched', 404)] * 6

    def submit(item):
        method, path, route, code = item
        status, hdr, _ = request(api, method, path, b'{"request_id":"cancel-marker","text":"prompt-marker"}',
                                 {'Origin': LOCAL_ORIGIN})
        expect(status == code, f'{method} status {status}')
        return (response_id(hdr), method if method == 'GET' else 'UNKNOWN', route, str(code))

    with ThreadPoolExecutor(max_workers=4) as pool:
        attempts = list(pool.map(submit, cases))
    expect(len({a[0] for a in attempts}) == len(attempts), 'concurrent attempts shared an ID')
    for path in ('/api/version', '/v10/marker'):
        request(api, 'GET', path)
    check_records(log, offset, attempts)


def check_records(log, offset, attempts):
    # Match *entire* lines, not a substring among unrelated or interleaved output. Equality of
    # multisets checks uniqueness, metadata, no extra lines from controls and no leaked fields.
    # The server's console writer can print a record just after its reply: wait for all of them.
    marker = 'flm.http_response'
    expected = Counter(f'{marker} id={rid} method={method} route={route} status={code}'
                       for rid, method, route, code in attempts)
    deadline = time.monotonic() + 5
    while True:
        actual = Counter(line for line in log_since(log, offset).splitlines() if marker in line)
        if not expected - actual or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    expect(actual == expected, f'correlation log mismatch: extra {actual - expected}; missing {expected - actual}')


CASES = flm_api.collect(globals())

if __name__ == '__main__':
    flm_api.main(CASES, __doc__.splitlines()[0])
