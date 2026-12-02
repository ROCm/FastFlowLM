"""Tests for npu_test/suites/api.py: python3 .github/script/ci/test_api_suite.py

Checks that the api suite pins content/raw-output logging off on its server and
passes FLM_TEST_SERVER_LOG, FLM_TEST_MESSAGES_SERVER_LOG, and FLM_TEST_LOG_CONTENT
to run_all.py so request-ID and log-privacy log assertions actually run in CI."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.harness import PASS  # noqa: E402
from npu_test.suites import api  # noqa: E402


class _FakeCase:
    def __init__(self) -> None:
        self.status = PASS
        self.data: dict = {}

    def __enter__(self) -> "_FakeCase":
        return self

    def __exit__(self, *exc) -> bool:
        return False


class _FakeServer:
    def __init__(self, log_path: Path, env: dict[str, str] | None = None) -> None:
        self.log_path = log_path
        self.env = dict(env or {})
        self.base_url = "http://127.0.0.1:52625"
        self.client = SimpleNamespace(chat=lambda *a, **kw: None)

    def __enter__(self) -> "_FakeServer":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def alive(self) -> bool:
        return True

    def died(self, grace: float = 0.0) -> bool:
        return False


class ApiSuiteServerLogEnv(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out_dir = self.root / "out"
        self.out_dir.mkdir()
        self.ctx = SimpleNamespace(
            out_dir=self.out_dir,
            flm_bin="flm",
            request_timeout=30.0,
            repo_root=self.root,
            results=[],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _dump_env_script(self, name: str, extra_lines: list[str] | None = None) -> Path:
        script = self.root / name
        lines = [
            "import json, os",
            "keys = ('FLM_TEST_SERVER_LOG', 'FLM_TEST_MESSAGES_SERVER_LOG', 'FLM_TEST_LOG_CONTENT')",
            "print('ENV ' + json.dumps({k: os.environ.get(k) for k in keys}))",
        ] + list(extra_lines or [])
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return script

    def _parse_env(self, out: api.ScriptOutput) -> dict[str, str | None]:
        for line in out.lines:
            if line.startswith("ENV "):
                return json.loads(line[4:])
        self.fail(f"script did not print ENV line: {out.lines!r}")

    def test_run_script_exports_server_log_and_log_content(self) -> None:
        script = self._dump_env_script("dump_env.py")
        server_log = self.out_dir / "server-api.log"
        server_log.write_text("", encoding="utf-8")

        with mock.patch.dict(os.environ, {
            "FLM_TEST_SERVER_LOG": "/stale/server.log",
            "FLM_TEST_MESSAGES_SERVER_LOG": "/stale/messages.log",
            "FLM_TEST_LOG_CONTENT": "1",
        }), contextlib.redirect_stdout(io.StringIO()):
            out = api.run_script(self.ctx, script, [], "qwen3:0.6b", 30.0,
                                 server_log=server_log)

        self.assertEqual(out.returncode, 0)
        got = self._parse_env(out)
        expected_log = str(server_log.resolve())
        self.assertEqual(got, {
            "FLM_TEST_SERVER_LOG": expected_log,
            "FLM_TEST_MESSAGES_SERVER_LOG": expected_log,
            "FLM_TEST_LOG_CONTENT": "0",
        })

    def test_run_script_without_server_log_leaves_env_unset(self) -> None:
        script = self._dump_env_script("dump_env_no_log.py")
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ("FLM_TEST_SERVER_LOG", "FLM_TEST_MESSAGES_SERVER_LOG",
                                  "FLM_TEST_LOG_CONTENT")}
        with mock.patch.dict(os.environ, clean_env, clear=True), contextlib.redirect_stdout(io.StringIO()):
            out = api.run_script(self.ctx, script, [], "qwen3:0.6b", 30.0)

        self.assertEqual(out.returncode, 0)
        self.assertEqual(self._parse_env(out), {
            "FLM_TEST_SERVER_LOG": None,
            "FLM_TEST_MESSAGES_SERVER_LOG": None,
            "FLM_TEST_LOG_CONTENT": None,
        })

    def test_log_content_mode_matches_server_env(self) -> None:
        with mock.patch.dict(os.environ, {"FLM_LOG_CONTENT": "1"}):
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={"FLM_LOG_CONTENT": "0"})), "0")
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={"FLM_LOG_CONTENT": ""})), "0")
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={"FLM_LOG_CONTENT": "1"})), "1")
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={"FLM_LOG_CONTENT": "true"})), "1")
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={})), "1")
        with mock.patch.dict(os.environ, {"FLM_LOG_CONTENT": "0"}):
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={})), "0")
            self.assertEqual(api._log_content_mode(SimpleNamespace(env={"FLM_LOG_CONTENT": "1"})), "1")

    def test_run_pins_server_logging_off_and_wires_run_all_env(self) -> None:
        run_all = self.root / "src" / "test" / "openai_api_test" / "run_all.py"
        usage = self.root / "src" / "test" / "openai_usage" / "test_usage_contract.py"
        run_all.parent.mkdir(parents=True)
        usage.parent.mkdir(parents=True)
        run_all.write_text(
            "import json, os\n"
            "keys = ('FLM_TEST_SERVER_LOG', 'FLM_TEST_MESSAGES_SERVER_LOG', 'FLM_TEST_LOG_CONTENT')\n"
            "print('ENV ' + json.dumps({k: os.environ.get(k) for k in keys}))\n"
            "print('== test_request_id')\n"
            "print('PASS  log_join_under_concurrency (0.1s)')\n"
            "print('1 passed, 0 failed, 0 skipped')\n",
            encoding="utf-8",
        )
        usage.write_text(
            "print('Test 1: non-stream')\n"
            "print('Test 1 PASSED')\n"
            "print('Test 2: stream')\n"
            "print('Test 2 PASSED')\n",
            encoding="utf-8",
        )

        server_log = self.out_dir / "server-api.log"
        server_log.write_text("", encoding="utf-8")
        started_envs: list[dict[str, str]] = []

        @contextmanager
        def fake_server(name: str, env: dict[str, str] | None = None):
            started_envs.append(dict(env or {}))
            yield _FakeServer(server_log, env=env)

        self.ctx.plan = SimpleNamespace(
            suite=lambda name: ["qwen3:0.6b"],
            model=lambda m: SimpleNamespace(always_thinks=False),
        )
        self.ctx.server = fake_server
        self.ctx.case = lambda *a, **kw: _FakeCase()
        self.ctx.record = self.ctx.results.append
        self.ctx.not_attempted = lambda *a, **kw: self.fail(f"unexpected not_attempted: {a}")

        with mock.patch.dict(os.environ, {
            "FLM_LOG_CONTENT": "1",
            "FLM_LOG_RAW_OUTPUT": "1",
            "FLM_TEST_SERVER_LOG": "/wrong/path.log",
            "FLM_TEST_LOG_CONTENT": "1",
        }), contextlib.redirect_stdout(io.StringIO()):
            api.run(self.ctx)

        self.assertEqual(len(started_envs), 1)
        self.assertEqual(started_envs[0]["FLM_TEST_PREFILL_FAULT"], "throw")
        self.assertEqual(started_envs[0]["FLM_LOG_CONTENT"], "0")
        self.assertEqual(started_envs[0]["FLM_LOG_RAW_OUTPUT"], "0")

        run_all_log = (self.out_dir / "api-run_all-qwen3_0.6b.log").read_text(encoding="utf-8")
        env_line = next(l for l in run_all_log.splitlines() if l.startswith("ENV "))
        got = json.loads(env_line[4:])
        expected_log = str(server_log.resolve())
        self.assertEqual(got, {
            "FLM_TEST_SERVER_LOG": expected_log,
            "FLM_TEST_MESSAGES_SERVER_LOG": expected_log,
            "FLM_TEST_LOG_CONTENT": "0",
        })


if __name__ == "__main__":
    unittest.main()
