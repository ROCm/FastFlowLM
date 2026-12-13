"""CPU-only fixtures for the opt-in Qwen4 context benchmark."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[3] / "src" / "test" / "qwen4_context" / "qwen4_context.py"
sys.path.insert(0, str(RUNNER.parent))
import qwen4_context as bench
sys.path.pop(0)


class Planning(unittest.TestCase):
    def test_matched_and_alternating_with_boundaries(self):
        cases = bench.plan([1024, 4096], 2, 32, True)
        cold = [c for c in cases if c.context == 1024 and c.kind == "cold" and c.workload == "code"]
        self.assertEqual([(c.mode, c.input_tokens) for c in cold],
                         [("plain", 992), ("spec", 992), ("spec", 992), ("plain", 992)])
        self.assertTrue(any(c.kind == "warm" for c in cases))
        self.assertEqual({(c.input_tokens, c.budget) for c in cases if c.kind == "boundary"},
                         {(1024, 1), (1025, 1)})
        for invalid in [[], [1023], [131073], [524288], [4096, 1024], [1024, 1024]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bench.plan(invalid, 1, 32, False)

    def test_uses_the_whole_rendered_prompt(self):
        def render(body):
            return f"system marker \n {body} \n assistant"

        def tokenize(text):
            return [len(word) for word in text.split()]

        body, ids = bench.exact_prompt(render, tokenize, 992, 41, "code")
        self.assertEqual(len(ids), 992)
        self.assertEqual(ids, tokenize(render(body)))
        self.assertEqual((body, ids), bench.exact_prompt(render, tokenize, 992, 41, "code"))
        self.assertNotEqual(body, bench.exact_prompt(render, tokenize, 992, 42, "code")[0])
        with self.assertRaises(bench.Problem) as failure:
            bench.exact_prompt(render, lambda _: [1, 2], 992, 41, "code")
        self.assertEqual(failure.exception.status, "count_mismatch")

    def test_server_flags_and_environment(self):
        cmd = bench.serve_command(Path("/bundle/executable"), Path("/model/base"), "overlay", 1024, 0)
        self.assertEqual(cmd, ["/bundle/executable", "serve", "--model-dir", "/model/base",
                               "--family", "qwen4-dflash2", "--xclbin-folder", "overlay",
                               "--host", "127.0.0.1", "--port", "0", "--ctx-len", "1024",
                               "--prefix-slots", "0"])
        inherited = {"FLM_DISABLE_SPECULATION": "1", "FLM_DFLASH": "0", "FLM_DFLASH_GUARD": "0",
                     "FLM_PROFILE": "1", "PATH": "/bin", "OMP_NUM_THREADS": "4"}
        plain = bench.server_env(inherited, Path("/assets"), Path("/draft"), "plain")
        spec = bench.server_env(inherited, Path("/assets"), Path("/draft"), "spec")
        self.assertEqual(plain.pop("FLM_DISABLE_SPECULATION"), "1")
        self.assertEqual(plain, spec)
        self.assertFalse(set(spec) & {"FLM_DFLASH", "FLM_DFLASH_GUARD", "FLM_PROFILE"})
        self.assertEqual(spec["FLM_DFLASH_PATH"], "/draft")
        self.assertEqual(spec["FLM_XCLBIN_PATH"], "/assets")


class StreamEvidence(unittest.TestCase):
    def stream(self, count=992, cached=0, generated=2, finish="stop", done=True):
        events = [{"choices": [{"delta": {"role": "assistant"}}]},
                  {"choices": [{"delta": {"content": "one"}}]},
                  {"choices": [{"finish_reason": finish}]},
                  {"choices": [], "usage": {"prompt_tokens": count, "completion_tokens": generated,
                    "total_tokens": count + generated, "prompt_tokens_details": {"cached_tokens": cached},
                    "prefill_duration_ttft": 0.1, "decoding_duration": 0.2}}]
        return [f"data: {json.dumps(event)}\n\n".encode() for event in events] + (
            [b"data: [DONE]\n\n"] if done else [])

    def test_real_usage_short_eos_and_observed_spec(self):
        result = bench.read_stream(self.stream(), 0, clock=lambda: 1)
        case = next(c for c in bench.plan([1024], 1, 32, False) if c.mode == "spec")
        row = bench.assess(case, result, "DFlash acceptance length: 1.50, hit rate: 21.4%.")
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["observed_mode"], "spec")
        self.assertEqual(row["generated_tokens"], 2)
        self.assertEqual(row["finish_reason"], "stop")
        self.assertEqual(row["timings_s"]["first_visible_token"], 1)
        self.assertEqual(row["speculation"]["hit_rate_pct"], 21.4)
        self.assertIsNone(row["speculation"]["accepted_tokens"])

    def test_bad_evidence_is_not_a_pass(self):
        case = next(c for c in bench.plan([1024], 1, 32, False) if c.mode == "spec")
        proof = "DFlash acceptance length: 0.00, hit rate: 0.0%."
        for frames, log, status in [
            (self.stream(), "", "spec_unconfirmed"),
            (self.stream(), "DFlash2 drafter is not loaded", "fallback"),
            (self.stream(count=991), proof, "count_mismatch"),
            (self.stream(cached=60), proof, "cache_mismatch"),
            (self.stream(generated=33), proof, "generation_mismatch"),
            (self.stream(finish="length"), proof, "generation_mismatch"),
        ]:
            with self.subTest(status=status):
                result = bench.read_stream(frames, 0, clock=lambda: 1)
                self.assertEqual(bench.assess(case, result, log)["status"], status)
        for frames in [self.stream(done=False), [b"data: {bad}\n\n"], [b"data: []\n\n"]]:
            with self.assertRaises(bench.Problem):
                bench.read_stream(frames, 0, clock=lambda: 1)

    def test_pairs_never_mix_prompt_or_configuration(self):
        case = {"pair_id": "case", "kind": "cold", "workload": "code", "context": 1024,
                "status": "ok", "rendered_id_sha256": "ids", "payload_sha256": "prompt",
                "configuration_sha256": "same", "timings_s": {"completion": 2.0}}
        plain, spec = [dict(case, requested_mode=mode, observed_mode=mode) for mode in ("plain", "spec")]
        self.assertEqual(len(bench.summarize([plain, spec])), 2)
        for key in ["rendered_id_sha256", "payload_sha256", "configuration_sha256", "status", "observed_mode"]:
            self.assertEqual(bench.summarize([plain, dict(spec, **{key: "different"})]), [])


class Cli(unittest.TestCase):
    def test_selects_one_cold_pair_without_launching(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan"
            proc = subprocess.run([sys.executable, str(RUNNER), "--flm-bin", sys.executable,
                                   "--out", str(out), "--contexts", "1024", "--repetitions", "1",
                                   "--workload", "code", "--no-boundaries", "--capture-server-logs"],
                                  capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode())
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "planned")
            self.assertEqual([(c["kind"], c["workload"], c["mode"], c["input_tokens"], c["budget"])
                              for c in manifest["cases"]],
                             [("cold", "code", "plain", 992, 32), ("cold", "code", "spec", 992, 32)])
            self.assertEqual(list(out.glob("*.log")), [])

    def test_default_and_blocked_execution_never_launch_executable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            executable = root / "private-executable"
            marker = root / "launched"
            executable.write_text(f"#!/bin/sh\ntouch '{marker}'\nexit 99\n")
            executable.chmod(0o700)
            for mode, code, status in [([], 0, "planned"), (["--execute"], 2, "blocked")]:
                out = root / status
                proc = subprocess.run([sys.executable, str(RUNNER), "--flm-bin", str(executable),
                                       "--out", str(out), "--contexts", "1024", *mode],
                                      env={**os.environ, "FLM_DFLASH_GUARD": "0"}, capture_output=True)
                self.assertEqual(proc.returncode, code, proc.stderr.decode())
                self.assertFalse(marker.exists())
                text = (out / "manifest.json").read_text()
                self.assertEqual(json.loads(text)["status"], status)
                self.assertNotIn(str(root), text)

    def test_pinned_small_blob_and_lfs_file_are_both_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            (root / "model.q4nx").write_bytes(b"mock weights")
            config = bench.file_hash(root / "config.json", "sha1", git_blob=True)
            weight = bench.file_hash(root / "model.q4nx")
            cat = {"models": {"mock": {"base": {"files": ["config.json", "model.q4nx"]}}}}
            listing = {"mock:base": [{"path": "config.json", "size": 2, "oid": config},
                                     {"path": "model.q4nx", "size": 12, "lfs": {"oid": weight}}]}
            _, files = bench.pinned_package("mock:base", root, cat, listing)
            self.assertEqual(files["config.json"]["algorithm"], "git-blob-sha1")
            self.assertEqual(files["model.q4nx"]["oid"], weight)
            (root / "model.q4nx").write_bytes(b"bad! weights")
            with self.assertRaisesRegex(bench.Problem, "pin mismatch"):
                bench.pinned_package("mock:base", root, cat, listing)

    def test_execution_requires_loopback_only_before_device_or_binary_access(self):
        args = SimpleNamespace(authorize_idle_npu=True, target_dir=Path("/target"), draft_dir=Path("/draft"),
                               assets=Path("/assets"), artifact_lock=Path("/lock"), working_set_gib=48,
                               reserve_gib=8, timeout_s=10, run_timeout_s=30)
        with patch.object(bench.socket, "if_nameindex", return_value=[(1, "lo"), (2, "eth0")]), \
             self.assertRaisesRegex(bench.Problem, "loopback-only"):
            bench.provision(args, {}, [])


FAKE_SERVER = '''
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import sys
import time

def render(body):
    return 'assistant ' + body['messages'][-1]['content']

class Handler(BaseHTTPRequestHandler):
    primed = False

    def send_json(self, status, event):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(event).encode())

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/slow':
            time.sleep(60)
            return
        if self.path in {'/unsupported', '/full'}:
            message = ('unsupported by fixture' if self.path == '/unsupported' else
                       'Prompt does not fit in the context window: 1024 new prompt tokens on top of the '
                       '0 already held exceed the context length of 1024 tokens')
            self.send_json(501 if self.path == '/unsupported' else 400, {'error': {'message': message}})
            return
        if self.path == '/apply-template':
            self.send_json(200, {'prompt': render(request) if 'messages' in request else 'assistant ' + request['text']})
            return
        if self.path == '/tokenize':
            self.send_json(200, {'tokens': [len(word) for word in request['content'].split()]})
            return
        n = len(render(request).split()) if 'messages' in request else 992
        if n >= 1024:
            self.send_json(400, {'error': {'message': 'Prompt does not fit in the context window: '
                           f'{n} new prompt tokens on top of the 0 already held exceed the context length of 1024 tokens'}})
            return
        cached = n - 1 if Handler.primed else 0
        if request.get('max_tokens') == 1:
            Handler.primed = True
        elif request and 'FLM_DISABLE_SPECULATION' not in os.environ:
            print('DFlash acceptance length: 1.50, hit rate: 21.4%.', flush=True)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        events = [{'choices': [{'delta': {'content': 'sample'}, 'finish_reason': 'stop'}]},
                  {'choices': [], 'usage': {'prompt_tokens': n, 'completion_tokens': 1,
                   'total_tokens': n + 1, 'max_kv_token_capacity': 1024,
                   'prompt_tokens_details': {'cached_tokens': cached}}}]
        for event in events:
            self.wfile.write(('data: ' + json.dumps(event) + '\\n\\n').encode())
        self.wfile.write(b'data: [DONE]\\n\\n')

server = HTTPServer(('127.0.0.1', 0), Handler)
print('Model folder /tmp/base runs as fixture:local (family qwen4-dflash2, flm)', flush=True)
print(f'WebServer started on port {server.server_port} with 10 I/O threads', flush=True)
if 'fallback' in sys.argv:
    print('qwen4_moe: decode and prefill on the host (test)', flush=True)
server.serve_forever()
'''


class OwnedProcess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = Path(self.tmp.name)
        self.fixture = self.cwd / "server.py"
        self.fixture.write_text(FAKE_SERVER)
        self.readings = {"available_bytes": 100, "cgroups": [], "pss_bytes": 0,
                         "swap_in_pages": 0, "swap_out_pages": 0}
        mock = patch.object(bench, "memory", return_value=self.readings)
        mock.start()
        self.addCleanup(mock.stop)

    def owned(self, *args, timeout=1):
        return bench.OwnedServer([sys.executable, str(self.fixture), *args], dict(os.environ), self.cwd,
                                 [], 10, 10, timeout, time.monotonic() + 10)

    def test_only_owned_process_and_actual_http(self):
        with self.owned() as server, self.owned(timeout=5) as other:
            port, tag, _, _ = server.ready()
            second_port, _, _, _ = other.ready()
            self.assertNotEqual(second_port, port)
            self.assertEqual(tag, "fixture:local")
            self.assertEqual(bench.request(server, port, "/apply-template", {"text": "test"}),
                             {"prompt": "assistant test"})
            for path, status in [("/unsupported", "unsupported"), ("/full", "context_refusal")]:
                with self.subTest(path=path), self.assertRaises(bench.Problem) as failure:
                    bench.request(server, port, path, {})
                self.assertEqual(failure.exception.status, status)
            result = bench.request(server, port, "/stream", {}, stream=True)
            self.assertEqual(result["usage"]["completion_tokens"], 1)
            with self.assertRaises(bench.Problem) as failure:
                server.set_stage("prefill")
                bench.request(server, port, "/slow", {})
            self.assertEqual(failure.exception.status, "timeout")
            self.assertEqual(server.stage_at_failure, "prefill")
            self.assertIsNone(other.proc.poll())
        self.assertIsNotNone(server.proc.poll())
        self.assertIsNotNone(other.proc.poll())

    def test_refuses_logged_host_fallback(self):
        with self.owned("fallback") as server:
            with self.assertRaises(bench.Problem) as failure:
                server.ready()
            self.assertEqual(failure.exception.status, "fallback")
        self.assertIsNotNone(server.proc.poll())

    def test_opt_in_retains_raw_log_through_failed_load(self):
        log = self.cwd / "server.log"
        command = [sys.executable, str(self.fixture), "fallback"]
        with bench.OwnedServer(command, dict(os.environ), self.cwd, [], 10, 10, 2,
                               time.monotonic() + 10, log_path=log) as server:
            with self.assertRaises(bench.Problem) as failure:
                server.ready()
            self.assertEqual(failure.exception.status, "fallback")
        self.assertRegex(log.read_text(), bench.FALLBACK)
        self.assertEqual(log.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            bench.OwnedServer(command, dict(os.environ), self.cwd, [], 10, 10, 2,
                              time.monotonic() + 10, log_path=log)

    def test_measures_rendered_usage_warm_cache_and_overflow_across_http(self):
        tokenize = lambda text: [len(word) for word in text.split()]
        cases = bench.plan([1024], 1, 32, True)
        subjects = [next(c for c in cases if c.kind == kind and c.mode == "spec")
                    for kind in ("cold", "warm")]
        subjects.extend(c for c in cases if c.kind == "boundary")
        for case in subjects:
            with self.subTest(case=case), self.owned(timeout=5) as server:
                port, tag, _, _ = server.ready()
                row = case.row()
                bench.measure(server, port, tag, case, SimpleNamespace(seed=41), tokenize, row)
                self.assertEqual(row["rendered_prompt_tokens"], case.input_tokens)
                if case.kind == "boundary":
                    self.assertEqual(row["status"], "boundary_observed")
                    self.assertEqual(row["observed_context_capacity"], 1024)
                else:
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["cached_tokens"], 991 if case.kind == "warm" else 0)
                    self.assertEqual(row["observed_mode"], "spec")

    def test_pressure_gate(self):
        with self.owned() as server:
            server.ready()
            # Keep the initial baseline separate from dynamic measurements.
            with patch.object(bench, "memory", return_value={**self.readings, "swap_out_pages": 1}):
                limit = time.monotonic() + 2
                while server.proc.poll() is None and time.monotonic() < limit:
                    time.sleep(0.05)
                with self.assertRaises(bench.Problem) as failure:
                    server.check()
            self.assertEqual(failure.exception.status, "pressure")


if __name__ == "__main__":
    unittest.main()
