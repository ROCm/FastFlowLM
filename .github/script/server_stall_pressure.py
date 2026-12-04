# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Server reply-stall pressure: the CI request mix, per package arm.

Each arm (name=path to flm) gets its own `flm serve` (the CI harness's FlmServer) and
--clients threads that loop the request patterns of the API suites for --minutes:
  cap    101 requests on one keep-alive connection (GET /v1/models, a stream and a plain
         chat, then GETs up to the per-connection cap) and the EOF after the 100th reply;
  bad    400 replies for bad seed / repeat_last_n, streamed and not, then a 200;
  plain  a plain and a streamed chat.
With several clients, a 503 at the connection cap is a failure: a connection whose client
has closed must free its slot at once, not at the idle deadline.
A request with no reply within --timeout seconds is a stall. Arms named in --expect-clean
must finish with no stall and no other failure; the others are reported only.
Standard library only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from npu_test.server import FlmServer  # noqa: E402


class Mix:
    def __init__(self, port: int, model: str, timeout: float):
        self.port = port
        self.model = model
        self.timeout = timeout
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"

    def body(self, **kw) -> dict:
        b = {"model": self.model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 4,
             "think": False, "top_k": 1, "temperature": 0.0, "repeat_last_n": 64}
        b.update(kw)
        return b

    def post(self, b: dict) -> int:
        req = urllib.request.Request(self.url, data=json.dumps(b).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                r.read()
                return r.status
        except urllib.error.HTTPError as e:
            e.read()
            return e.code

    def cap(self) -> None:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        ex = [("GET", "/v1/models", None),
              ("POST", "/v1/chat/completions", json.dumps(self.body(stream=True))),
              ("POST", "/v1/chat/completions", json.dumps(self.body()))]
        ex += [("GET", "/v1/models", None)] * (101 - len(ex))
        try:
            for n, (method, path, payload) in enumerate(ex, 1):
                c.request(method, path, body=payload, headers={"Content-Type": "application/json"})
                # http.client closes the socket after a "Connection: close" reply; an open
                # makefile() keeps the descriptor alive so the EOF can still be read.
                raw = c.sock.makefile("rb", buffering=0) if n == 100 else None
                with c.getresponse() as r:
                    r.read()
                    if r.status != 200:
                        raise AssertionError(f"request {n}: status {r.status}")
                if raw is not None:
                    with raw:
                        if raw.read(1) != b"":
                            raise AssertionError("no EOF after the 100th reply")
                    c.close()
                    c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        finally:
            c.close()

    def bad(self) -> None:
        for b in (self.body(seed="7"), self.body(seed=1.5), self.body(repeat_last_n=1.5),
                  self.body(repeat_last_n="64")):
            for stream in (False, True):
                st = self.post(dict(b, stream=stream))
                if st != 400:
                    raise AssertionError(f"bad request: status {st}, expected 400")
        st = self.post(self.body(seed=None, stream=False))
        if st != 200:
            raise AssertionError(f"seed null: status {st}")

    def plain(self) -> None:
        for stream in (False, True):
            st = self.post(self.body(stream=stream))
            if st != 200:
                raise AssertionError(f"chat: status {st}")


def is_timeout(e: BaseException) -> bool:
    if isinstance(e, urllib.error.URLError) and isinstance(getattr(e, "reason", None), BaseException):
        e = e.reason
    return isinstance(e, (TimeoutError, socket.timeout))


def run_arm(name: str, flm: str, args, out: Path) -> dict:
    server = FlmServer(flm, name=name, log_dir=out, ready_timeout=600.0)
    server.start()
    # Load the model before the clock starts; a cold load can take longer than --timeout.
    Mix(server.port, args.model, 600.0).plain()
    mix = Mix(server.port, args.model, args.timeout)
    lock = threading.Lock()
    res = {"ok": 0, "stalls": [], "failures": []}
    stop_at = time.time() + args.minutes * 60

    def client(i: int) -> None:
        it = 0
        while time.time() < stop_at:
            it += 1
            for pat in ("cap", "bad", "plain"):
                t0 = time.time()
                try:
                    getattr(mix, pat)()
                    with lock:
                        res["ok"] += 1
                except Exception as e:  # noqa: BLE001 - every failure is counted
                    line = (f"{time.strftime('%H:%M:%S')} client {i} iter {it} {pat} after "
                            f"{time.time() - t0:.1f}s: {type(e).__name__}: {e}")
                    print(f"[{name}] {'STALL' if is_timeout(e) else 'FAIL'} {line}", flush=True)
                    with lock:
                        res["stalls" if is_timeout(e) else "failures"].append(line)

    threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(args.clients)]
    t0 = time.time()
    for t in threads:
        t.start()
    last = t0
    while any(t.is_alive() for t in threads):
        time.sleep(1)
        if time.time() - last >= 120:
            last = time.time()
            print(f"[{name}] {(last - t0) / 60:.0f} min: patterns ok {res['ok']}, stalls {len(res['stalls'])}, "
                  f"failures {len(res['failures'])}", flush=True)
    alive = server.alive()
    server.stop()
    res["minutes"] = round((time.time() - t0) / 60, 1)
    res["server_alive"] = alive
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="name=path/to/flm, run in order")
    ap.add_argument("--expect-clean", action="append", default=[], help="arm that must have no stall/failure")
    ap.add_argument("--minutes", type=float, action="append", help="per arm, in --arm order (last repeats)")
    ap.add_argument("--clients", type=int, action="append", help="per arm, in --arm order (last repeats)")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--model", default="qwen3:0.6b")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    minutes = args.minutes or [30.0]
    clients = args.clients or [1]
    summary = {}
    for k, arm in enumerate(args.arm):
        name, flm = arm.split("=", 1)
        args.minutes = minutes[min(k, len(minutes) - 1)]
        args.clients = clients[min(k, len(clients) - 1)]
        print(f"=== arm {name}: {flm}, {args.minutes} min, {args.clients} clients", flush=True)
        summary[name] = run_arm(name, flm, args, args.out)
        r = summary[name]
        print(f"=== arm {name}: {r['minutes']} min, patterns ok {r['ok']}, stalls {len(r['stalls'])}, "
              f"failures {len(r['failures'])}, server alive at end {r['server_alive']}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    rc = 0
    for name in args.expect_clean:
        r = summary.get(name)
        if r is None or r["stalls"] or r["failures"] or not r["server_alive"]:
            print(f"FAIL: arm {name} is not clean", flush=True)
            rc = 1
    print("PASS" if rc == 0 else "FAILED", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
