"""CPU-only fixtures for the opt-in Qwen4 context benchmark."""

import errno
import json
import os
from pathlib import Path
import signal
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
import retrieval_diagnostics as diag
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
        events = [{"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
                  {"choices": [{"index": 0, "delta": {"content": "one"}}]},
                  {"choices": [{"index": 0, "finish_reason": finish}]},
                  {"choices": [], "usage": {"prompt_tokens": count, "completion_tokens": generated,
                    "total_tokens": count + generated, "prompt_tokens_details": {"cached_tokens": cached},
                    "prefill_duration_ttft": 0.1, "decoding_duration": 0.2}}]
        return [f"data: {json.dumps(dict(event, id='A'))}\n\n".encode() for event in events] + (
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
                "generation_sha256": "sampling", "prompt_evidence": "native", "prompt_tokens": 992, "rendered_prompt_tokens": 992,
                "output_budget": 32, "generated_tokens": 32, "cached_tokens": 0, "finish_reason": "length",
                "observed_context_capacity": 1024, "configuration_sha256": "same", "timings_s": {"completion": 2.0}}
        plain, spec = [dict(case, requested_mode=mode, observed_mode=mode) for mode in ("plain", "spec")]
        self.assertEqual(len(bench.summarize([plain, spec])), 2)
        for key in ["rendered_id_sha256", "payload_sha256", "configuration_sha256", "status", "observed_mode"]:
            self.assertEqual(bench.summarize([plain, dict(spec, **{key: "different"})]), [])
        self.assertEqual(bench.summarize([plain, dict(spec, memory_contamination=["host swap-out observed"])]), [])

        self.assertTrue(bench.summarize([dict(plain, visible_text_sha256="a"), dict(spec, visible_text_sha256="b")]))
        for change in ({"generated_tokens": 2, "finish_reason": "stop"}, {"finish_reason": "stop"},
                       {"cached_tokens": 1}, {"prompt_tokens": 991}, {"rendered_prompt_tokens": None},
                       {"observed_context_capacity": 4096}):
            with self.subTest(change=change):
                self.assertFalse(bench.summarize([plain, dict(spec, **change)]))
        warm = [dict(r, kind="warm", cached_tokens=55) for r in (plain, spec)]
        self.assertTrue(bench.summarize(warm))
        self.assertFalse(bench.summarize([warm[0], dict(warm[1], cached_tokens=56)]))

        short_pair = [dict(r, pair_id="short", generated_tokens=2, finish_reason="stop") for r in (plain, spec)]
        summary = bench.summarize([plain, spec, *short_pair])
        self.assertEqual(len(summary), 4)
        self.assertTrue(all(r["n"] == 1 for r in summary))

    def test_request_verification_and_failure_precedence(self):
        result = bench.read_stream(self.stream(), 0)
        case = bench.Case(1024, 992, 32, "cold", "code", 0, "spec")
        stats = "DFlash acceptance length: 0.00, hit rate: 0.0%"
        for message, status in [
            ("qwen4_moe: the DFlash2 drafter failed (test): decoding one token at a time", "fallback"),
            ("speculation committed 2 token(s) for 2 chosen, first difference at row 1; "
             "speculation is off for the rest of this reply", "chooser_mismatch"),
            ("", "ok"), ("2 declined, 8 tokens decoded plainly (acceptance too low to pay off)", "ok"),
        ]:
            with self.subTest(message=message):
                row = bench.assess(case, result, message + "\n" + stats)
                self.assertEqual(row["status"], status)
                self.assertTrue(row["speculation"]["verification_evidence"])
                self.assertEqual(bool(row["speculation"]["failure"]), status != "ok")
        self.assertEqual(bench.assess(case, result, "")["status"], "spec_unconfirmed")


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

    def test_runner_and_pinned_build_are_independent(self):
        commit = bench.git("rev-parse", "HEAD~1")
        if not commit:
            self.skipTest("requires Git history for two distinct revisions")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "catalog"
            relative = "src/model_list.json"
            path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:{relative}"], cwd=bench.ROOT))
            bench.check_runtime_blob(commit, relative, path)
            path.write_text("changed")
            with self.assertRaises(bench.Problem):
                bench.check_runtime_blob(commit, relative, path)
        runner = bench.runner_identity(None)
        self.assertEqual(runner["sha"], bench.git("rev-parse", "HEAD"))
        self.assertEqual(runner["modules_sha256"][RUNNER.name], bench.file_hash(RUNNER))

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

    def test_direct_model_hash_checks_the_full_file_including_unaligned_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights"
            path.write_bytes(b"abc\x00" * (1024 * 1024) + b"unaligned final read")
            try:
                self.assertEqual(bench.direct_model_hash(path), bench.file_hash(path))
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                    raise
                self.skipTest("fixture filesystem does not support direct reads")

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
    injected = False

    def send_json(self, status, event):
        if 'probe-wire' in sys.argv and self.path == sys.argv[2] and not Handler.injected:
            Handler.injected = True
            with open(sys.argv[3], 'rb') as reply:
                self.wfile.write(reply.read())
            return
        data = json.dumps(event).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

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
            if 'no-preview' in sys.argv:
                self.send_json(501, {'error': {'message': 'Prompt diagnostics are not supported for this frontend'}})
                return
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
        if 'wire' in sys.argv:
            with open(sys.argv[2], 'rb') as reply:
                self.wfile.write(reply.read())
            return
        events = [{'choices': [{'index': 0, 'delta': {'content': 'sample'}, 'finish_reason': 'stop'}]},
                  {'choices': [], 'usage': {'prompt_tokens': n, 'completion_tokens': 1,
                   'total_tokens': n + 1, 'max_kv_token_capacity': 1024,
                   'prompt_tokens_details': {'cached_tokens': cached}}}]
        data = b''.join(('data: ' + json.dumps(dict(event, id='A')) + '\\n\\n').encode() for event in events)
        data += b'data: [DONE]\\n\\n'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

server = HTTPServer(('127.0.0.1', 0), Handler)
print('Model folder /tmp/base runs as fixture:local (family qwen4-dflash2, flm)', flush=True)
print(f'WebServer started on port {server.server_port} with 10 I/O threads', flush=True)
if 'fallback' in sys.argv:
    print('qwen4_moe: decode and prefill on the host (test)', flush=True)
server.serve_forever()
'''


def memory_reading(t=0, available=66 * bench.GIB, pages_in=0, pages_out=0, page_size=4096,
                   psi_us=0, event=None, oom=0):
    events = dict.fromkeys(("high", "max", "oom", "oom_kill", "oom_group_kill"), 0)
    if event:
        events[event] = 1
    return {"memory_time_s": t, "available_bytes": available, "page_size_bytes": page_size,
            "swap_in_pages": pages_in, "swap_out_pages": pages_out, "oom_kills": oom,
            "memory_psi": {"some_total_us": psi_us, "full_total_us": psi_us}, "cgroup_memory_psi": None,
            "hierarchy_verified": True, "pss_bytes": 0, "cgroups": [{"current_bytes": 0, "max_bytes": "max", "high_bytes": "max",
                                         "events": events}]}


class CpuSweep(unittest.TestCase):
    def sweep(self, out, command, driver=bench.main):
        def provision(args, manifest, groups):
            bundle = {"overlay_folder": "cpu", "prefill_chunk": 1}
            manifest.update(bundle=bundle, offline_tokenizer_version="fixture")
            return bundle, {}, lambda text: [len(w) for w in text.split()], time.monotonic() + 15

        argv = ["--execute", "--flm-bin", sys.executable, "--out", str(out), "--contexts", "1024",
                "--assets", str(out.parent), "--target-dir", str(out.parent), "--draft-dir", str(out.parent),
                "--repetitions", "1", "--workload", "prose", "--no-boundaries", "--timeout-s", "5",
                "--working-set-gib", "1", "--reserve-gib", "1", "--capture-server-logs"]
        with (patch.object(sys, "stderr"), patch.object(bench, "provision", provision), patch.object(bench, "check_device"),
              patch.object(bench, "qualify_memory"), patch.object(bench, "verify_loaded", return_value={}),
              patch.object(bench, "memory", side_effect=lambda *a: memory_reading(time.monotonic())),
              patch.object(bench, "serve_command", return_value=command)):
            rc = driver(argv)
        rows = list(map(json.loads, (out / "samples.jsonl").read_text().splitlines()))
        return rc, rows, (out / "summary.csv").read_text().splitlines()[1:]

    def test_monitor_setup_failure_stops_sweep(self):
        command = [sys.executable, "-c", "import time; time.sleep(20)"]
        popen = subprocess.Popen
        children = []

        def launch(argv, *args, **kwargs):
            proc = popen(argv, *args, **kwargs)
            if argv is command:
                children.append((proc, kwargs["stdout"]))
            return proc

        for operation in ("threading.Thread", "threading.Thread.start"):
            children.clear()
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as temp:
                try:
                    with (patch(operation, side_effect=RuntimeError("fixture monitor failure")),
                          patch.object(subprocess, "Popen", side_effect=launch)):
                        rc, (row, skipped), summary = self.sweep(Path(temp) / "out", command)
                    (proc, log), = children
                    self.assertTrue(log.closed)
                    self.assertIsNotNone(proc.returncode)
                    self.assertEqual((rc, row["status"], skipped["status"], summary), (2, "monitor_error", "skipped", []))
                    self.assertIn("fixture monitor failure", row["reason"])
                    self.assertTrue(row["termination"]["reaped"])
                    self.assertFalse(row["termination"]["cleanup_unresolved"])
                    self.assertEqual(row["termination"]["returncode"], proc.returncode)
                finally:
                    for child, log in children:
                        if child.poll() is None:
                            child.kill()
                        child.wait(timeout=2)
                        log.close()

    def test_hangup_during_acquisition_and_shutdown(self):
        command = [sys.executable, "-c", FAKE_SERVER]
        popen, shutdown = subprocess.Popen, bench.OwnedServer._shutdown

        def cancel_on_spawn(argv, *args, **kwargs):
            child = popen(argv, *args, **kwargs)
            if argv is command:
                signal.raise_signal(signal.SIGHUP)
            return child

        def cancel_on_shutdown(server):
            signal.raise_signal(signal.SIGHUP)
            shutdown(server)

        for owner, attr, operation in ((subprocess, "Popen", cancel_on_spawn),
                                       (bench.OwnedServer, "_shutdown", cancel_on_shutdown)):
            with self.subTest(stage=attr), tempfile.TemporaryDirectory() as temp, patch.object(owner, attr, operation):
                rc, (row, skipped), summary = self.sweep(Path(temp) / "out", command)
                self.assertEqual((rc, row["status"], skipped["status"], summary), (2, "interrupted", "skipped", []))
                self.assertTrue(row["termination"]["reaped"])
                self.assertFalse(row["termination"]["cleanup_unresolved"])

    def test_final_request_evidence(self):
        stats = "DFlash acceptance length: 0.00, hit rate: 0.0%, 3 declined, 2 guarded"
        warning = "qwen4_moe: the DFlash2 drafter failed (late): decoding one token at a time"
        mismatch = "speculation committed 1 token(s) for 2 chosen, first difference at row 1"

        def run(*, early=False, startup=False, late="", silence=False):
            server = FAKE_SERVER.replace("DFlash acceptance length: 1.50, hit rate: 21.4%.", stats)
            if early or silence:
                server = server.replace("'FLM_DISABLE_SPECULATION' not in os.environ", str(early))
            if startup:
                server = server.replace("server = HTTPServer", f"print({stats!r}, flush=True)\nserver = HTTPServer")
            if late:
                condition = "'FLM_DISABLE_SPECULATION' not in os.environ" if silence else "True"
                server = server.replace("server.serve_forever()", "try:\n    server.serve_forever()\nfinally:\n"
                                        f"    if {condition}: print({late!r}, flush=True)")
            with tempfile.TemporaryDirectory() as temp:
                return self.sweep(Path(temp) / "out", [sys.executable, "-c", server])

        rc, (plain, spec), summary = run()
        self.assertEqual((rc, plain["observed_mode"], spec["observed_mode"]), (0, "plain", "spec"))
        self.assertEqual(spec["speculation"]["acceptance_length"], 0)
        self.assertTrue(summary)
        for options in ({"startup": True}, {"late": stats}):
            _, rows, _ = run(silence=True, **options)
            self.assertEqual([r["status"] for r in rows], ["ok", "spec_unconfirmed"])
        for options, status in [({"early": True}, "mode_mismatch"),
                                ({"late": stats}, "mode_mismatch"),
                                ({"late": stats + "\n" + warning}, "fallback"),
                                ({"late": warning + "\n" + mismatch + "\n" + stats}, "chooser_mismatch")]:
            with self.subTest(options=options):
                rc, (row, skipped), summary = run(**options)
                self.assertEqual((rc, row["status"], skipped["status"]), (2, status, "skipped"))
                self.assertFalse(summary)
                self.assertFalse(bench.summarize([row, spec]))
                if status == "mode_mismatch":
                    self.assertEqual(row["observed_mode"], "spec")
                    self.assertTrue(row["speculation"]["verification_evidence"])

    @staticmethod
    def synthetic(argv):
        def build(render, encode, target, seed):
            text = "x " * (target - 1)
            facts = [SimpleNamespace(key=k, value=v, depth=i, document_percent=i, rendered_token=i)
                     for i, (k, v) in enumerate((("a", "one"), ("b", "two")))]
            return text, encode(render(text)), facts

        encoder = SimpleNamespace(encode=lambda text: [len(w) for w in text.split()])
        return diag.run_synthetic(argv, build, lambda _: encoder)

    first = {"index": 0, "delta": {"content": '["one",'}}
    last = {"index": 0, "delta": {"content": '"two"]'}}

    @staticmethod
    def event(*choices, **fields):
        return ("data: " + json.dumps({"id": "A", "choices": choices, **fields}) + "\n\n").encode()

    def completion_parts(self):
        content = self.event(self.first) + self.event(self.last)
        finish = self.event({"index": 0, "finish_reason": "stop"})
        usage = self.event(usage={"prompt_tokens": 992, "completion_tokens": 10, "total_tokens": 1002,
                                  "prompt_tokens_details": {"cached_tokens": 0}, "max_kv_token_capacity": 1024})
        return content, finish, usage, b"data: [DONE]\n\n"

    def test_completion_identity_and_framing(self):
        content, finish, usage, end = self.completion_parts()
        valid = content + finish + usage + end
        for name, body in {
            "valid": valid, "chunked": valid, "short_http": valid, "short_chunked": valid,
            "mixed_ids": self.event(self.first) + self.event(self.last, id="B") + finish + usage + end,
            "finish_id": content + finish.replace(b'"A"', b'"B"') + usage + end,
            "usage_id": content + finish + usage.replace(b'"A"', b'"B"') + end,
            "missing_id": valid.replace(b'"id": "A", ', b''),
            "empty_id": valid.replace(b'"A"', b'""'),
            "numeric_id": valid.replace(b'"A"', b'1'),
            "duplicate_index": valid.replace(b'"index": 0', b'"index": 1, "index": 0', 1),
            "duplicate_id": valid.replace(b'"id":', b'"id": "B", "id":', 1),
            "duplicate_cache": valid.replace(b'"cached_tokens":', b'"cached_tokens": 1, "cached_tokens":'),
            "multiple_choices": self.event(self.first, dict(self.last, index=1)) + finish + usage + end,
            "after_finish": content + finish + self.event(self.last) + usage + end,
            "after_done": valid + self.event(self.last),
        }.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as temp:
                out, wire = Path(temp) / "out", Path(temp) / "wire"
                if name.endswith("chunked"):
                    header = b"Transfer-Encoding: chunked"
                    data = b"%x\r\n" % len(body) + body + b"\r\n"
                    if name == "chunked":
                        data += b"0\r\n\r\n"
                else:
                    header = b"Content-Length: %d" % (len(body) + (100 if name == "short_http" else 0))
                    data = body
                wire.write_bytes(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" + header + b"\r\n\r\n" + data)
                rc, rows, summary = self.sweep(out, [sys.executable, "-c", FAKE_SERVER, "wire", str(wire)], self.synthetic)
                evidence = out / rows[0]["retrieval_diagnostics"]
                verdict = json.loads((evidence / "qualification.json").read_text())
                raw = (evidence / "response.body").read_bytes()
                self.assertTrue(raw and body.startswith(raw))
                if name in ("valid", "chunked"):
                    self.assertEqual((rc, verdict["semantic_progression"]), (0, "pass"))
                    self.assertTrue(summary)
                    continue
                self.assertEqual((rc, verdict["semantic_progression"], len(summary)), (2, "blocked", 0))
                self.assertNotEqual(verdict["operational_status"], "ok")
                self.assertNotEqual(verdict["retrieval_disposition"], "pass")
                self.assertEqual((out / rows[0]["raw_response"]).read_bytes(), raw)
                if name.startswith("short_"):
                    self.assertEqual(raw, valid)
                    self.assertEqual(verdict["transport"], "transport_failure")
                else:
                    self.assertIsNotNone(diag.stream_evidence(body.splitlines(True))[-1])
                    with self.assertRaises(bench.Problem):
                        bench.read_stream(body.splitlines(True), 0)

    def check_http(self, name, path, body, *, ending=None, short=0, valid=False):
        stream = path == "/v1/chat/completions"
        content_type = "text/event-stream" if stream else "application/json"
        head = f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n".encode()
        if ending is None:
            reply = head + b"Content-Length: %d\r\n\r\n" % (len(body) + short) + body
        else:
            chunks = b"".join(b"%x\r\n" % len(part) + part + b"\r\n" for part in (body[:3], body[3:]))
            reply = head + b"Transfer-Encoding: chunked\r\n\r\n" + chunks + ending
        for driver in (bench.main, self.synthetic):
            with self.subTest(case=name, driver=driver.__name__), tempfile.TemporaryDirectory() as temp:
                out, wire = Path(temp) / "out", Path(temp) / name
                wire.write_bytes(reply)
                server = FAKE_SERVER.replace("'sample'", repr('["one","two"]'))
                flags = ["wire"] if stream else ["probe-wire", path]
                rc, rows, summary = self.sweep(out, [sys.executable, "-c", server, *flags, str(wire)], driver)
                row, second = rows
                if valid:
                    self.assertEqual((rc, row["status"], second["status"]), (0, "ok", "ok"))
                    self.assertTrue(summary)
                    if driver is self.synthetic:
                        self.assertEqual(row["retrieval_research_gate_v3"]["status"], "pass")
                    continue
                self.assertEqual((rc, row["status"], second["status"], len(summary)),
                                 (2, "malformed_response", "skipped", 0))
                self.assertEqual((out / row["raw_response"]).read_bytes(), body)
                self.assertEqual(bench.pair_disposition(rows), "ineligible_execution")
                if not stream:
                    self.assertEqual(row["failed_probe"], path)
                    self.assertNotIn("prompt_evidence", row)
                    self.assertNotIn("retrieval_diagnostics", row)
                    self.assertNotIn("retrieval_research_gate_v3", row)
                elif driver is self.synthetic:
                    evidence = out / row["retrieval_diagnostics"]
                    verdict = json.loads((evidence / "qualification.json").read_text())
                    self.assertEqual((evidence / "response.body").read_bytes(), body)
                    self.assertEqual((verdict["answer"], verdict["transport"], verdict["semantic_progression"]),
                                     ("pass", "transport_failure", "blocked"))

    def test_chunk_termination(self):
        body = b"".join(self.completion_parts())
        for name, ending in [("complete", b"0\r\n\r\n"), ("trailer", b"0\r\nX-Check: xyz\r\n\r\n"),
                             ("absent", b""), ("partial-zero", b"0"), ("partial-cr", b"0\r"),
                             ("missing-blank", b"0\r\n"), ("partial-trailer", b"0\r\nX-Check: xyz"),
                             ("missing-trailer-end", b"0\r\nX-Check: xyz\r\n")]:
            self.check_http(name, "/v1/chat/completions", body, ending=ending, valid=name in ("complete", "trailer"))

    def test_probe_integrity(self):
        prompt = "assistant Tokenizer parity check: Café and 2048."
        tokens = [len(w) for w in prompt.split()]
        ids = json.dumps({"tokens": tokens}).encode()
        preview = json.dumps({"prompt": prompt}).encode()
        for name, path, data in [("tokens", "/tokenize", ids), ("template", "/apply-template", preview)]:
            self.check_http(name + "-fixed", path, data, valid=True)
            self.check_http(name + "-chunked", path, data, ending=b"0\r\nX-Check: xyz\r\n\r\n", valid=True)
            self.check_http(name + "-short", path, data, short=100)
            self.check_http(name + "-partial", path, data, ending=b"0\r\n")
        for name, data in [("conflicting", b'{"tokens":[99999],' + ids[1:]),
                           ("identical", ids[:-1] + b',' + ids[1:]),
                           ("nested", br'{"meta":{"x":1,"\u0078":1},' + ids[1:]),
                           ("invalid-json", ids[:-1]), ("not-object", b'[]'),
                           ("nonfinite", b'{"extra":NaN,' + ids[1:]),
                           ("non-integer", json.dumps({"tokens": list(map(float, tokens))}).encode())]:
            self.check_http(name, "/tokenize", data)
        self.check_http("bad-template", "/apply-template", b'{"prompt":false}')


class PressurePolicy(unittest.TestCase):
    def guard(self, *, phase="admission", baseline=None, policy=None):
        return bench.MemoryGuard(baseline or memory_reading(), 8 * bench.GIB, 55 * bench.GIB,
                                 phase, policy or bench.MemoryPolicy())

    def test_effective_enclosing_headroom(self):
        row = memory_reading()
        group, = row["cgroups"]
        self.assertEqual(bench.headroom(row), 66 * bench.GIB)
        for groups, verified in [([], True), ([dict(group, current_bytes=None)], True),
                                 ([dict(group, max_bytes=None)], True), ([dict(group, high_bytes=None)], True),
                                 ([dict(group, events={})], True), ([group], False),
                                 ([dict(group, non_root=False, current_bytes=None, max_bytes=None,
                                        high_bytes=None, events={})], True)]:
            sample = dict(row, cgroups=groups, hierarchy_verified=verified)
            self.assertFalse(bench.has_counters(sample))
            self.assertEqual(bench.headroom(sample), 0)
        nested = [group, dict(group, current_bytes=35, max_bytes=70), dict(group, current_bytes=88, high_bytes=100)]
        self.assertEqual(bench.headroom(dict(row, cgroups=nested)), 12)

    def test_host_mount_evidence_is_required_even_for_explicit_leaf(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            leaf = root / "job"
            leaf.mkdir()
            (leaf / "cgroup.procs").write_text(str(os.getpid()))
            (root / "cgroup.controllers").write_text("memory cpu")
            self.assertFalse(bench.visible_hierarchy([leaf, root]))  # Not the cgroup2 filesystem root.
            with patch.object(bench, "kernel_cgroup_root", return_value=True):
                self.assertTrue(bench.visible_hierarchy([leaf, root]))
                (leaf / "cgroup.procs").write_text("0")
                self.assertFalse(bench.visible_hierarchy([leaf, root]))

    def test_idle_and_recorded_isolated_swap_in_get_admitted(self):
        for deltas in ((0, 0, 0), (22, 1, 6)):
            with self.subTest(deltas=deltas):
                g = self.guard()
                pages = 0
                for elapsed, delta in enumerate(deltas, 1):
                    pages += delta
                    r = memory_reading(elapsed * 14, pages_in=pages)
                    self.assertIsNone(g.observe(r))
                    self.assertEqual(r["memory_interval"]["swap_in_bytes"], delta * 4096)
                    self.assertAlmostEqual(r["memory_interval"]["swap_in_bytes_per_s"], delta * 4096 / 14)
                self.assertFalse(g.contamination)

    def test_sustained_swap_in_and_swap_out_fail_but_one_window_does_not(self):
        for field in ("pages_in", "pages_out"):
            with self.subTest(field=field):
                g = self.guard()
                self.assertIsNone(g.observe(memory_reading(3, **{field: 16384})))
                self.assertRegex(g.observe(memory_reading(6, **{field: 32768})), "sustained.*swap")

    def test_declining_headroom_and_insufficient_admission(self):
        g = self.guard()
        self.assertIsNone(g.observe(memory_reading(3, available=65 * bench.GIB)))
        self.assertRegex(g.observe(memory_reading(6, available=64 * bench.GIB)), "sustained.*headroom")
        for limits in (memory_reading(0, available=62 * bench.GIB), memory_reading(0)):
            limits["cgroups"][0]["max_bytes"] = 62 * bench.GIB
            self.assertRegex(self.guard(baseline=limits).observe(limits), "headroom")

    def test_elevated_psi_is_sustained_and_marks_contamination(self):
        g = self.guard()
        self.assertIsNone(g.observe(memory_reading(3, psi_us=180000)))
        self.assertTrue(g.contamination)
        self.assertRegex(g.observe(memory_reading(6, psi_us=360000)), "sustained.*PSI")

    def test_cgroup_and_system_oom_events_fail_immediately(self):
        for event in ("high", "max", "oom", "oom_kill", "oom_group_kill"):
            with self.subTest(event=event):
                self.assertRegex(self.guard(phase="runtime").observe(memory_reading(1, event=event)), "cgroup")
        self.assertRegex(self.guard().observe(memory_reading(1, oom=1)), "system.*OOM")

    def test_missing_essential_and_optional_telemetry(self):
        for field in ("available_bytes", "swap_in_pages", "swap_out_pages", "page_size_bytes"):
            with self.subTest(field=field):
                self.assertRegex(self.guard().observe(dict(memory_reading(1), **{field: None})), "telemetry")
        sample = dict(memory_reading(3), memory_psi=None, oom_kills=None)
        self.assertIsNone(self.guard(baseline=dict(memory_reading(), memory_psi=None, oom_kills=None)).observe(sample))
        self.assertIsNone(sample["memory_interval"]["host_full_psi_percent"])
        missing = memory_reading(1)
        missing["cgroups"][0]["current_bytes"] = None
        self.assertRegex(self.guard().observe(missing), "telemetry")

    def test_partial_overrides_keep_non_overridden_limits(self):
        policy = bench.MemoryPolicy.configured({"admission": {"swap_in_bytes_per_s": 32768}})
        self.assertEqual(policy.admission.swap_in_bytes_per_s, 32768)
        self.assertEqual(policy.runtime, bench.MemoryPolicy().runtime)
        for overrides in ({"window_s": 0}, {"sustained_windows": 1}, {"strict_swap": "false"},
                          {"admission": {"full_psi_percent": 101}}, {"runtime": {"swap_out_bytes_per_s": 0}}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                bench.MemoryPolicy.configured(overrides)

    def test_actual_page_size_and_opt_in_strict_swap(self):
        for size in (4096, 65536):
            baseline = memory_reading(page_size=size)
            r = memory_reading(1, pages_in=3, pages_out=2, page_size=size)
            self.assertIsNone(self.guard(baseline=baseline).observe(r))
            self.assertEqual(r["memory_interval"]["swap_in_bytes"], 3 * size)
            self.assertEqual(r["memory_interval"]["swap_out_bytes_per_s"], 2 * size)
        self.assertRegex(self.guard(policy=bench.MemoryPolicy(strict_swap=True)).observe(memory_reading(1, pages_in=1)),
                         "strict")

    def test_runtime_thresholds_and_hard_reserve_after_admission(self):
        self.assertIsNone(self.guard().observe(memory_reading(6)))
        runtime = self.guard(phase="runtime")
        self.assertIsNone(runtime.observe(memory_reading(3, pages_in=1024, available=61 * bench.GIB)))
        self.assertIsNone(runtime.observe(memory_reading(6, pages_in=2048, available=56 * bench.GIB)))
        self.assertTrue(runtime.contamination)
        self.assertRegex(runtime.observe(memory_reading(7, pages_in=2048, available=7 * bench.GIB)), "reserve")
        runtime = self.guard(phase="runtime")
        self.assertIsNone(runtime.observe(memory_reading(3, pages_in=4096)))
        self.assertRegex(runtime.observe(memory_reading(6, pages_in=8192)), "sustained.*swap in")


class OwnedProcess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = Path(self.tmp.name)
        self.fixture = self.cwd / "server.py"
        self.fixture.write_text(FAKE_SERVER)
        self.readings = memory_reading(available=100)
        mock = patch.object(bench, "memory", side_effect=lambda *a: dict(self.readings, memory_time_s=time.monotonic()))
        mock.start()
        self.addCleanup(mock.stop)

    def owned(self, *args, timeout=1):
        return bench.OwnedServer([sys.executable, str(self.fixture), *args], dict(os.environ), self.cwd,
                                 [], 10, 10, timeout, time.monotonic() + 10)

    def test_unload_exit_dispositions(self):
        for action, expected in [("sys.exit(0)", True), ("sys.exit(73)", False), ("None", False)]:
            with self.subTest(action=action):
                script = ("import signal,sys,time;signal.signal(signal.SIGINT,lambda *_:" + action +
                          ");print('ready',flush=True);time.sleep(10)")
                with bench.OwnedServer([sys.executable, "-c", script], None, self.cwd, [], 1, 1, 1,
                                       time.monotonic() + 5) as server:
                    while not server.log():
                        server.check()
                        time.sleep(.01)
                self.assertEqual(server.termination["successful"], expected)
                self.assertEqual(server.termination["returncode"], {"sys.exit(0)":0, "sys.exit(73)":73, "None":-signal.SIGKILL}[action])
                self.assertEqual(server.failed is None, expected)
        with bench.OwnedServer([sys.executable, "-c", "pass"], None, self.cwd, [], 1, 1, 1,
                               time.monotonic() + 5) as server:
            server.proc.wait(timeout=2)
        self.assertTrue(server.termination["spontaneous"])
        self.assertFalse(server.termination["successful"])

    def test_valid_completion_cannot_mask_abnormal_shutdown(self):
        text = FAKE_SERVER.replace("server.serve_forever()", "import signal\nsignal.signal(signal.SIGINT, lambda *_: sys.exit(73))\nserver.serve_forever()")
        self.fixture.write_text(text)
        with self.owned() as server:
            port, _, _, _ = server.ready()
            self.assertEqual(bench.request(server, port, "/stream", {}, stream=True)["finish_reason"], "stop")
        self.assertEqual(server.failed.status, "unload_failure")
        self.assertEqual(server.termination["returncode"], 73)
        self.assertFalse(server.termination["forced"])

    def test_measured_request_failure_flushed_at_unload(self):
        self.fixture.write_text(FAKE_SERVER.replace("server.serve_forever()", "try:\n    server.serve_forever()\nfinally:\n    print('qwen4_moe: the DFlash2 drafter failed (late): decoding one token at a time', flush=True)"))
        with self.owned() as server:
            port, _, _, _ = server.ready()
            server.measured_log_start = server.log_offset()
            self.assertEqual(bench.request(server, port, "/stream", {}, stream=True)["finish_reason"], "stop")
        self.assertEqual(server.failed.status, "fallback")

    def test_incomplete_reap_is_bounded_and_ineligible(self):
        server = self.owned()
        server.ready()
        try:
            with (patch.object(server.proc, "wait", side_effect=subprocess.TimeoutExpired("fixture", 1)) as wait,
                  patch.object(server.proc, "kill") as kill):
                with server:
                    pass
                kill.assert_called_once()
                self.assertEqual(wait.call_count, 2)
                self.assertTrue(all(call.kwargs["timeout"] == 1 for call in wait.call_args_list))
                self.assertFalse(server.termination["successful"])
                self.assertFalse(server.termination["reaped"])
                self.assertTrue(server.termination["cleanup_unresolved"])
                self.assertEqual(server.failed.status, "unload_failure")
        finally:
            if server.proc.poll() is None:
                server.proc.kill()
            server.proc.wait(timeout=2)

    def test_parent_only_cancel_persists_interruption(self):
        script = """
import os, sys, time
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import qwen4_context as b
from test_qwen4_context import memory_reading
out = Path(sys.argv[1])
case = b.Case(1024, 992, 32, 'cold', 'code', 0, 'plain')
args = SimpleNamespace(out=out, flm_bin=Path(sys.executable), target_dir=out, draft_dir=out, assets=out,
                       working_set_gib=1, reserve_gib=1, capture_server_logs=False, timeout_s=10, memory_policy=b.MemoryPolicy())
cmd = [sys.executable, '-c', 'import os,time;print(os.getpid(),flush=True);time.sleep(20)']
def ready(s):
    while not s.log(): time.sleep(.01)
    (out/'pid').write_text(s.log().strip())
    while True: s.check();time.sleep(.01)
with b.operator_signals(), patch.object(b,'check_device'), patch.object(b,'qualify_memory'), patch.object(b,'serve_command',return_value=cmd), patch.object(b,'memory',side_effect=lambda *a:dict(memory_reading(),memory_time_s=time.monotonic())), patch.object(b.OwnedServer,'ready',ready):
    with (out/'rows').open('w') as stream:
        row=b.run_case(args,case,{'overlay_folder':'x','prefill_chunk':1},{},[],None,time.monotonic()+15,'config')
        b.add_evidence(stream,[],row)
"""
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(RUNNER.parent), str(Path(__file__).parent)])}
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(sig=sig.name), tempfile.TemporaryDirectory() as temp:
                pid = Path(temp) / "pid"
                with subprocess.Popen([sys.executable, "-c", script, temp], env=env) as parent:
                    for _ in range(300):
                        if (pid.exists() and pid.read_text()) or parent.poll() is not None:
                            break
                        time.sleep(.01)
                    self.assertTrue(pid.exists())
                    parent.send_signal(sig)
                    self.assertEqual(parent.wait(timeout=8), 0)
                row = json.loads((Path(temp) / "rows").read_text())
                self.assertEqual(row["status"], "interrupted")
                self.assertIn(sig.name, row["reason"])
                self.assertTrue(row["termination"]["reaped"])
                self.assertFalse(Path("/proc", pid.read_text()).exists())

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
            with patch.object(bench, "memory", side_effect=lambda *a: dict(
                    self.readings, memory_time_s=time.monotonic(), available_bytes=9)):
                limit = time.monotonic() + 2
                while server.proc.poll() is None and time.monotonic() < limit:
                    time.sleep(0.05)
                with self.assertRaises(bench.Problem) as failure:
                    server.check()
            self.assertEqual(failure.exception.status, "pressure")

    def test_invalid_501_never_enables_pinned_template(self):
        error = b'{"error":{"message":"Prompt diagnostics are not supported for this frontend"}}'
        wire = self.cwd / "wire"
        args = SimpleNamespace(pinned_renderer=lambda _: "offline")
        for body, short in [(error, 1), (error[:-1] + b',' + error[1:], 0), (b'{"prompt":"x",' + error[1:], 0)]:
            wire.write_bytes(b"HTTP/1.1 501 Unsupported\r\nContent-Type: application/json\r\n"
                             b"Content-Length: %d\r\n\r\n" % (len(body) + short) + body)
            with self.subTest(body=body), self.owned("probe-wire", "/apply-template", str(wire)) as server:
                port, tag, _, _ = server.ready()
                row = {}
                with self.assertRaises(bench.Problem) as failure:
                    bench.prompt_renderer(server, port, tag, args, None, row)
                self.assertEqual(failure.exception.status, "malformed_response")
                self.assertNotIn("prompt_evidence", row)

    def test_pinned_template_fallback_requires_the_precise_501_and_checks_usage(self):
        case = bench.plan([1024], 1, 32, False, False)[1]
        tokenize = lambda text: [len(word) for word in text.split()]
        args = SimpleNamespace(seed=41)
        with self.owned("no-preview", timeout=5) as server:
            port, tag, _, _ = server.ready()
            with self.assertRaises(bench.Problem) as failure:
                bench.measure(server, port, tag, case, args, tokenize, case.row())
            self.assertEqual(failure.exception.status, "prompt_diagnostics_unavailable")
            args.pinned_renderer = lambda request: "assistant " + request["messages"][-1]["content"]
            row = case.row()
            bench.measure(server, port, tag, case, args, tokenize, row)
            self.assertEqual(row["prompt_evidence"], "pinned_template_and_server_usage")
            self.assertEqual((row["status"], row["prompt_tokens"], row["observed_context_capacity"]), ("ok", 992, 1024))
            args.pinned_renderer = lambda request: request["messages"][-1]["content"]
            mismatched = case.row()
            bench.measure(server, port, tag, case, args, tokenize, mismatched)
            self.assertEqual(mismatched["status"], "count_mismatch")
        self.assertEqual(bench.response_problem({"error": {"message": "unexpected"}}, 501).status, "unsupported")


if __name__ == "__main__":
    unittest.main()
