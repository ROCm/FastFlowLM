"""Tests for npu_test/suites/asr.py: python3 .github/script/ci/test_asr_suite.py

Checks that every Whisper model gets its own server started with -a <its tag>
(the ASR sidecar answers every request with the -a model), and that only the
model expected.json was measured on is checked against it."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.harness import FAIL, PASS, SKIP, Case, ServerGone  # noqa: E402
from npu_test.server import ServerError  # noqa: E402
from npu_test.suites import asr  # noqa: E402

ASSETS = HERE.parent / "npu_test" / "assets"


class _FakeServer:
    def __init__(self, name: str, args: list[str], fail: Exception | None = None) -> None:
        self.name = name
        self.args = args
        self.fail = fail
        self.client = SimpleNamespace()

    def __enter__(self) -> "_FakeServer":
        if isinstance(self.fail, ServerError):
            raise self.fail
        return self

    def __exit__(self, *exc) -> bool:
        return False


class _FakeCtx:
    def __init__(self, whisper: list[str], fail: dict[str, Exception] | None = None,
                 expected_key: str = "") -> None:
        self.plan = SimpleNamespace(suite=lambda name: whisper if name == "whisper" else [])
        self.tier = "pr"
        self.asr_full = False
        self.asr_expected_key = expected_key
        self.assets = ASSETS
        self.verbose = False
        self.fail = fail or {}
        self.servers: list[_FakeServer] = []
        self.results: list = []

    def asset(self, rel: str) -> Path:
        return ASSETS / rel

    def server(self, name: str, args: list[str]) -> _FakeServer:
        model = args[args.index("-a") + 1]
        server = _FakeServer(name, args, self.fail.get(model))
        self.servers.append(server)
        return server

    def case(self, suite, name, model="", server=None):
        return Case(self, suite, name, model, server)

    def record(self, result) -> None:
        self.results.append(result)

    def not_attempted(self, suite: str, models: list[str], reason: str) -> None:
        for model in models:
            self.results.append(SimpleNamespace(suite=suite, case="not-attempted",
                                                status=FAIL, model=model, detail=reason))


class WhisperServers(unittest.TestCase):
    def run_suite(self, ctx: _FakeCtx) -> list[tuple[str, list[str]]]:
        ran = []

        class FakeRun:
            def __init__(self, ctx, server, model, items, all_items):
                self.server, self.model = server, model

            def run(self):
                ran.append((self.model, self.server.args))
                if isinstance(ctx.fail.get(self.model), ServerGone):
                    raise ctx.fail[self.model]

        with mock.patch.object(asr, "WhisperRun", FakeRun):
            asr.run(ctx)
        return ran

    def test_each_whisper_model_gets_its_own_server(self):
        ctx = _FakeCtx(["whisper-v3:turbo", "whisper:medium"])
        ran = self.run_suite(ctx)
        self.assertEqual(ran, [("whisper-v3:turbo", ["-a", "whisper-v3:turbo"]),
                               ("whisper:medium", ["-a", "whisper:medium"])])
        self.assertEqual([s.name for s in ctx.servers],
                         ["asr-whisper-v3-turbo", "asr-whisper-medium"])

    def test_a_failed_server_costs_only_its_own_model(self):
        ctx = _FakeCtx(["whisper-v3:turbo", "whisper:medium", "whisper:small"],
                       fail={"whisper-v3:turbo": ServerError("no start"),
                             "whisper:medium": ServerGone("gone")})
        ran = self.run_suite(ctx)
        self.assertEqual([model for model, _ in ran], ["whisper:medium", "whisper:small"])
        self.assertEqual([(r.case, r.model, r.status) for r in ctx.results],
                         [("server-start", "whisper-v3:turbo", FAIL),
                          ("not-attempted", "whisper:medium", FAIL)])


class ExpectedRates(unittest.TestCase):
    def whisper_run(self, model: str) -> tuple[asr.WhisperRun, _FakeCtx]:
        ctx = _FakeCtx([model], expected_key="linux")
        run = asr.WhisperRun(ctx, _FakeServer("asr", ["-a", model]), model, [], [])
        run.results["items"] = {"en-short-00.mp3": {"set": "en-short", "length": 10}}
        return run, ctx

    def test_other_whisper_models_skip_turbos_rates(self):
        run, ctx = self.whisper_run("whisper:medium")
        run.compare_expected()
        self.assertEqual([(r.case, r.status) for r in ctx.results], [("wer-expected", SKIP)])
        self.assertIn(asr.EXPECTED_MODEL, ctx.results[0].detail)

    def test_turbo_is_still_checked(self):
        run, ctx = self.whisper_run(asr.EXPECTED_MODEL)
        run.results["overall"] = {"error_rate": 0.0}
        run.results["sets"] = {}
        run.items = run.all_items = [{"set": "en-short"}]
        run.compare_expected()
        self.assertEqual([(r.case, r.status) for r in ctx.results], [("wer-expected", PASS)])


if __name__ == "__main__":
    unittest.main()
