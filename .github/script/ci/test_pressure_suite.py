# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for npu_test/suites/pressure.py and run.py's pressure options
(--pressure-day, --pressure-first, --pressure-hammer, --pr-fail-fast), and
how the npu-test action and build-and-test.yml hand them on:
python3 .github/script/ci/test_pressure_suite.py
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import test_merge_queue as tmq  # noqa: E402
from npu_test import run as npu_run  # noqa: E402
from npu_test.client import HttpError  # noqa: E402
from npu_test.harness import FAIL, PASS, SKIP, WARN, Context, KnownFailures, ServerGone  # noqa: E402
from npu_test.plan import PRESSURE_NIGHTLY_ROTATION, PRESSURE_WEEKLY_SOAK_DAY, Model, Plan  # noqa: E402
from npu_test.suites import pressure  # noqa: E402

CATALOG = {m.id: m for m in (
    Model(id="qwen3:0.6b", family="qwen3", size=0.6),
    Model(id="qwen3.5-dflash2:9b", family="qwen3.5-dflash2", size=9.0, think=True),
    Model(id="whisper-v3:turbo", family="whisper-v3", asr=True),
    Model(id="whisper:medium", family="whisper", asr=True),
    Model(id="cohere-transcribe2:nano", family="cohere-transcribe2", asr=True),
    Model(id="parakeet-tdt-v3:0.6b", family="parakeet-tdt-v3", asr=True),
    Model(id="embed-gemma:300m", family="embed-gemma", labels=["embeddings"]),
    Model(id="qwen3-reranker:8b", family="qwen3-reranker", labels=["reranking"]),
    Model(id="qwen3-tts:1.7b-customvoice", family="qwen3-tts", labels=["tts"]),
    Model(id="qwen3-tts:1.7b-base", family="qwen3-tts", labels=["tts"]),
)}

FAKE_WAV = b"RIFF" + b"\x24\x00\x00\x00" + b"WAVE" + b"\x00" * 40


def _fake_server(client):
    return SimpleNamespace(
        client=client,
        proc=SimpleNamespace(pid=424242),
        host="127.0.0.1",
        port=52625,
        alive=lambda: True,
        died=lambda: False,
        tail=lambda: "",
    )


class ServerArgsAndSoak(unittest.TestCase):
    def test_nonchat_server_args_match_each_suite(self):
        self.assertEqual(pressure.nonchat_server_args(CATALOG["whisper-v3:turbo"]), ["-a", "1"])
        self.assertEqual(pressure.nonchat_server_args(CATALOG["whisper:medium"]), ["-a", "whisper:medium"])
        self.assertEqual(pressure.nonchat_server_args(CATALOG["cohere-transcribe2:nano"]),
                         ["-a", "cohere-transcribe2:nano"])
        self.assertEqual(pressure.nonchat_server_args(CATALOG["parakeet-tdt-v3:0.6b"]),
                         ["-a", "parakeet-tdt-v3:0.6b"])
        self.assertEqual(pressure.nonchat_server_args(CATALOG["embed-gemma:300m"]), ["-e", "1"])
        self.assertEqual(pressure.nonchat_server_args(CATALOG["qwen3-reranker:8b"]), ["qwen3-reranker:8b"])
        self.assertEqual(pressure.nonchat_server_args(CATALOG["qwen3-tts:1.7b-customvoice"]),
                         ["qwen3-tts:1.7b-customvoice"])

    def test_weekly_soak_constants_are_longer_than_regular(self):
        self.assertEqual(pressure.SOAK_MIN_SECONDS, 1800)
        self.assertEqual(pressure.SOAK_MAX_SECONDS, 2700)
        self.assertEqual(set(pressure.SOAK_MIN_COUNTS), set(pressure.MIN_COUNTS))
        for k, v in pressure.MIN_COUNTS.items():
            self.assertGreater(pressure.SOAK_MIN_COUNTS[k], v, k)

    def test_model_cases_forwards_weekly_soak_limits(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = Context(flm_bin="flm", label="linux-xrt", tier="full",
                      plan=Plan(CATALOG, "full", [], pressure_day=6),
                      out_dir=Path(tmp.name), request_timeout=1)

        def fake_chat(model, messages, **kw):
            return SimpleNamespace(
                reasoning="",
                content="Natalia sold 72 clips altogether.",
                usage={
                    "max_kv_token_capacity": 8192,
                    "prefill_duration_ttft": 0.1,
                    "decoding_speed_tps": 50.0,
                    "prefill_speed_tps": 500.0,
                    "prompt_tokens": 2000,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            )

        server = _fake_server(SimpleNamespace(chat=fake_chat))
        captured = {}

        def fake_hammer(session, ref, *, min_seconds, max_seconds, min_counts):
            captured.update(min_seconds=min_seconds, max_seconds=max_seconds, min_counts=min_counts)
            return dict(min_counts, busy=0), [], 0.12

        with mock.patch.object(pressure, "_hammer", side_effect=fake_hammer):
            with contextlib.redirect_stdout(io.StringIO()):
                pressure._model_cases(ctx, server, CATALOG["qwen3.5-dflash2:9b"], "qwen3:0.6b",
                                      weekly_soak=True)

        self.assertEqual(captured["min_seconds"], pressure.SOAK_MIN_SECONDS)
        self.assertEqual(captured["max_seconds"], pressure.SOAK_MAX_SECONDS)
        self.assertEqual(captured["min_counts"], pressure.SOAK_MIN_COUNTS)
        hammer_res = [r for r in ctx.results if r.case == "hammer"]
        self.assertEqual(len(hammer_res), 1)
        self.assertEqual(hammer_res[0].status, PASS)
        self.assertTrue(hammer_res[0].data["weekly_soak"])

    def test_chat_hammer_rss_watchdog_allows_single_transient_spike_and_stops_sustained_growth(self):
        fake_reply = SimpleNamespace(reasoning="", content="ok")

        def slow_chat(*a, **kw):
            pressure.time.sleep(0.002)
            return fake_reply

        def slow_hangup(*a, **kw):
            pressure.time.sleep(0.002)

        fake_session = SimpleNamespace(
            server=_fake_server(None),
            model=CATALOG["qwen3:0.6b"],
            partner=None,
            prompts={"gsm": ([{"role": "user", "content": "q"}], 64, False)},
            max_words=lambda n: 10,
            chat=slow_chat,
            hangup=slow_hangup,
        )
        ref = {"gsm": pressure.text_of(fake_reply)}

        # A single transient sample above RSS_MAX_GROWTH_GB that drops right back passes.
        samples = [5_000_000, 11_500_000, 7_000_000, 7_000_000]
        seen_polls = [0]

        def transient_rss(_pid):
            i = seen_polls[0]
            seen_polls[0] += 1
            return samples[i] if i < len(samples) else samples[-1]

        with mock.patch.object(pressure, "rss_kb", side_effect=transient_rss), \
             mock.patch.object(pressure, "avail_kb", return_value=32_000_000):
            with contextlib.redirect_stdout(io.StringIO()):
                _, errors, growth = pressure._hammer(
                    fake_session, ref, min_seconds=0.05, max_seconds=5.0,
                    min_counts={"greedy": 1, "long": 1, "multiturn": 1, "sampled": 1,
                                "prefill_cancel": 1, "decode_cancel": 1, "switch": 0},
                    poll_interval=0.005,
                )
        self.assertGreaterEqual(seen_polls[0], 4)
        self.assertEqual(errors, [])
        self.assertEqual(growth, 2.0)

        # Two consecutive samples above RSS_MAX_GROWTH_GB stop threads and fail.
        sustained_rss = iter([
            5_000_000,   # rss0
            11_500_000,  # +6.5 GB strike 1
            11_600_000,  # +6.6 GB strike 2 -> stop
            11_600_000,  # final rss
        ])
        with mock.patch.object(pressure, "rss_kb", side_effect=lambda _pid: next(sustained_rss, 11_600_000)), \
             mock.patch.object(pressure, "avail_kb", return_value=32_000_000):
            with contextlib.redirect_stdout(io.StringIO()):
                _, errors, growth = pressure._hammer(
                    fake_session, ref, min_seconds=30.0, max_seconds=60.0,
                    min_counts={"greedy": 99999, "long": 99999, "multiturn": 99999, "sampled": 99999,
                                "prefill_cancel": 99999, "decode_cancel": 99999, "switch": 0},
                    poll_interval=0.01,
                )
        self.assertTrue(any("threads stopped" in e for e in errors), errors)
        self.assertEqual(growth, 6.6)


class NonChatProbesAndHammer(unittest.TestCase):
    def _ctx(self) -> Context:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Context(flm_bin="flm", label="linux-hrx", tier="pr",
                       plan=Plan(CATALOG, "pr", []),
                       out_dir=Path(tmp.name), request_timeout=1)

    def test_asr_probe_and_compare(self):
        ctx = self._ctx()
        client = SimpleNamespace(
            post_multipart=lambda path, fields, files, timeout: (
                200, json.dumps({"text": f"hello from {files['file'][0]}"}).encode("utf-8")
            )
        )
        run = pressure._NonChatRun(ctx, _fake_server(client), CATALOG["whisper-v3:turbo"])
        ref0 = run.probe(0)
        self.assertIsNone(run.compare(ref0, ref0))
        self.assertIsNotNone(run.compare(ref0, "completely different transcript"))

    def test_embedding_probe_and_compare(self):
        ctx = self._ctx()

        def post_json(path, body, timeout):
            inp = body["input"]
            n = len(inp) if isinstance(inp, list) else 1
            return {"data": [{"index": i, "embedding": [1.0, 0.0, float(i + 1)]} for i in range(n)]}

        run = pressure._NonChatRun(ctx, _fake_server(SimpleNamespace(post_json=post_json)),
                                   CATALOG["embed-gemma:300m"])
        ref0 = run.probe(0)
        ref1 = run.probe(1)
        self.assertEqual(len(ref0), 1)
        self.assertGreater(len(ref1), 1)
        self.assertIsNone(run.compare(ref0, ref0))
        self.assertIsNotNone(run.compare(ref0, [[0.0, 1.0, 0.0]]))

    def test_rerank_probe_and_compare(self):
        ctx = self._ctx()

        def post_json(path, body, timeout):
            docs = body["documents"]
            return {"results": [{"index": i, "relevance_score": 0.9 - 0.1 * i} for i in range(len(docs))]}

        run = pressure._NonChatRun(ctx, _fake_server(SimpleNamespace(post_json=post_json)),
                                   CATALOG["qwen3-reranker:8b"])
        ref0 = run.probe(0)
        self.assertIsNone(run.compare(ref0, list(ref0)))
        self.assertIsNotNone(run.compare(ref0, list(reversed(ref0))))
        drifted = [(ref0[0][0], ref0[0][1] + 0.05), *ref0[1:]]
        self.assertIsNotNone(run.compare(ref0, drifted))

    def test_tts_clone_fallback_and_skip(self):
        ctx = self._ctx()
        seen = []

        def post_raw_fallback(path, payload_bytes, content_type, timeout):
            payload = json.loads(payload_bytes.decode("utf-8"))
            seen.append(payload)
            if "voice" in payload:
                raise HttpError(400, "model requires ref_audio for voice clone", "POST /v1/audio/speech")
            return 200, FAKE_WAV

        run = pressure._NonChatRun(ctx, _fake_server(SimpleNamespace(post_raw=post_raw_fallback)),
                                   CATALOG["qwen3-tts:1.7b-base"])
        ref = run.probe(0)
        self.assertTrue(run.tts_clone)
        self.assertEqual(len(seen), 2)
        self.assertIn("ref_audio", seen[1])
        self.assertIsNone(run.compare(ref, ref))
        self.assertIsNotNone(run.compare(ref, (len(FAKE_WAV) + 4, "deadbeef")))

        # When even clone returns HTTP 400 (unsupported), nonchat-reference skips cleanly.
        def post_raw_unsupported(path, payload_bytes, content_type, timeout):
            raise HttpError(400, "voice clone ref_audio not supported", "POST /v1/audio/speech")

        server = _fake_server(SimpleNamespace(post_raw=post_raw_unsupported))
        with contextlib.redirect_stdout(io.StringIO()):
            pressure._nonchat_cases(ctx, server, CATALOG["qwen3-tts:1.7b-base"])
        self.assertEqual([r.case for r in ctx.results], ["nonchat-reference"])
        self.assertEqual(ctx.results[0].status, SKIP)

    def test_nonchat_hammer_pass_drift_503_and_rss_watchdog(self):
        ctx = self._ctx()

        # 1) Normal pass + 503 busy tolerance.
        calls = [0]

        def post_json_ok(path, body, timeout):
            calls[0] += 1
            if calls[0] == 4:
                raise HttpError(503, "queue full", "POST /v1/embeddings")
            inp = body["input"]
            n = len(inp) if isinstance(inp, list) else 1
            return {"data": [{"index": i, "embedding": [1.0, 2.0, 3.0]} for i in range(n)]}

        run = pressure._NonChatRun(ctx, _fake_server(SimpleNamespace(post_json=post_json_ok)),
                                   CATALOG["embed-gemma:300m"])
        ref = [run.probe(i) for i in range(run.input_count)]
        with mock.patch.object(pressure, "rss_kb", return_value=1_000_000), \
             mock.patch.object(pressure, "avail_kb", return_value=16_000_000), \
             mock.patch.object(pressure.time, "sleep", return_value=None):
            with contextlib.redirect_stdout(io.StringIO()):
                counts, errors, growth = pressure._nonchat_hammer(
                    run, ref, min_seconds=0.0, max_seconds=5.0, threads=2, min_requests=6, poll_interval=0.01,
                )
        self.assertEqual(errors, [])
        self.assertGreaterEqual(counts["ok"], 6)
        self.assertGreaterEqual(counts["busy"], 1)
        self.assertEqual(growth, 0.0)

        # 2) RSS growth over threshold stops threads immediately.
        rss_values = iter([1_000_000, 4_500_000, 4_500_000, 4_500_000])

        def next_rss(_pid):
            return next(rss_values, 4_500_000)

        with mock.patch.object(pressure, "rss_kb", side_effect=next_rss), \
             mock.patch.object(pressure, "avail_kb", return_value=16_000_000):
            with contextlib.redirect_stdout(io.StringIO()):
                _, errors, growth = pressure._nonchat_hammer(
                    run, ref, min_seconds=30.0, max_seconds=60.0, threads=2, min_requests=99999,
                    rss_max_growth_gb=2.0, poll_interval=0.01,
                )
        self.assertTrue(any("threads stopped" in e for e in errors), errors)
        self.assertEqual(growth, 3.5)

        # 3) Determinism drift fails the hammer.
        def post_json_drift(path, body, timeout):
            inp = body["input"]
            n = len(inp) if isinstance(inp, list) else 1
            return {"data": [{"index": i, "embedding": [0.0, 0.0, -1.0]} for i in range(n)]}

        drifted_run = pressure._NonChatRun(ctx, _fake_server(SimpleNamespace(post_json=post_json_drift)),
                                           CATALOG["embed-gemma:300m"])
        with mock.patch.object(pressure, "rss_kb", return_value=1_000_000), \
             mock.patch.object(pressure, "avail_kb", return_value=16_000_000):
            with contextlib.redirect_stdout(io.StringIO()):
                _, errors, _ = pressure._nonchat_hammer(
                    drifted_run, ref, min_seconds=0.0, max_seconds=5.0, threads=2, min_requests=4,
                    poll_interval=0.01,
                )
        self.assertTrue(any("cosine" in e for e in errors), errors)

    def test_nonchat_cases_end_to_end_records_three_cases(self):
        ctx = self._ctx()

        def post_json(path, body, timeout):
            inp = body["input"]
            n = len(inp) if isinstance(inp, list) else 1
            return {"data": [{"index": i, "embedding": [1.0, 2.0, 3.0]} for i in range(n)]}

        server = _fake_server(SimpleNamespace(post_json=post_json))
        with mock.patch.object(pressure, "_nonchat_hammer", return_value=({"ok": 15, "busy": 0}, [], 0.05)):
            with contextlib.redirect_stdout(io.StringIO()):
                pressure._nonchat_cases(ctx, server, CATALOG["embed-gemma:300m"])
        self.assertEqual([(r.case, r.status) for r in ctx.results], [
            ("nonchat-reference", PASS),
            ("nonchat-hammer", PASS),
            ("nonchat-reference-after", PASS),
        ])

        # Failed hammer with "threads stopped" skips reference-after.
        ctx2 = self._ctx()
        with mock.patch.object(pressure, "_nonchat_hammer",
                               return_value=({"ok": 3, "busy": 0}, ["server memory grew +3.0 GB: threads stopped"],
                                             3.0)):
            with contextlib.redirect_stdout(io.StringIO()):
                pressure._nonchat_cases(ctx2, server, CATALOG["embed-gemma:300m"])
        self.assertEqual([(r.case, r.status) for r in ctx2.results], [
            ("nonchat-reference", PASS),
            ("nonchat-hammer", FAIL),
        ])


class GreedyPrefixCacheComparison(unittest.TestCase):
    def _session(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = Context(flm_bin="flm", label="windows-xrt-chat", tier="full",
                      plan=Plan(CATALOG, "full", []), out_dir=Path(tmp.name), request_timeout=1)
        return ctx, pressure._Run(ctx, _fake_server(SimpleNamespace()), CATALOG["qwen3.5-dflash2:9b"], "")

    def test_cold_mismatch_fails_and_cached_mismatch_warns_then_enforces_consistency(self):
        _, session = self._session()
        session.ref_cached["gsm"] = 0
        cold_ref = "Total: 72"
        cached_alt = "Altogether: 72"

        # Same cache state (cold vs cold) must match exactly.
        err, note = session.compare_greedy("gsm", cold_ref, cached_alt, 0)
        self.assertIsNotNone(err)
        self.assertIsNone(note)

        # First cache-hit divergence warns (matching prefix_cache.py contract).
        err, note = session.compare_greedy("gsm", cold_ref, cached_alt, 46)
        self.assertIsNone(err)
        self.assertIn("cached 46", note)

        # Repeated identical cache-hit reply is accepted silently.
        err, note = session.compare_greedy("gsm", cold_ref, cached_alt, 46)
        self.assertIsNone(err)
        self.assertIsNone(note)

        # Drift between two cache-hit replies with the same hit count fails.
        err, note = session.compare_greedy("gsm", cold_ref, "Different: 72", 46)
        self.assertIsNotNone(err)
        self.assertIn("cached 46", err)

    def test_cached_empty_or_wrong_gsm_answer_fails(self):
        _, session = self._session()
        session.ref_cached["gsm"] = 0
        err, _ = session.compare_greedy("gsm", "Total: 72", "   ", 46)
        self.assertIn("empty", err)
        err, _ = session.compare_greedy("gsm", "Total: 72", "Total: 99", 46)
        self.assertIn("missing 72", err)

    def test_prefill_cancel_checks_short_greedy_determinism(self):
        ok_reply = SimpleNamespace(reasoning="", content="Total: 72", usage={"prompt_tokens_details": {"cached_tokens": 0}})
        bad_reply = SimpleNamespace(reasoning="", content="Total: 99", usage={"prompt_tokens_details": {"cached_tokens": 0}})
        cancelled = [False]

        def fake_hangup(*a, **kw):
            cancelled[0] = True
            pressure.time.sleep(0.002)

        def fake_chat(messages, max_tokens, **kw):
            pressure.time.sleep(0.002)
            # Simulate stale KV rows corrupting the greedy gsm reply after a prefill cancel.
            if cancelled[0] and messages == [{"role": "user", "content": "gsm-q"}]:
                return bad_reply
            return ok_reply

        fake_session = SimpleNamespace(
            server=_fake_server(None),
            model=CATALOG["qwen3:0.6b"],
            partner=None,
            prompts={"gsm": ([{"role": "user", "content": "gsm-q"}], 64, False)},
            max_words=lambda n: 10,
            chat=fake_chat,
            hangup=fake_hangup,
            compare_greedy=lambda name, exp, got, cached: (f"greedy {name} changed: {got!r}", None),
            warnings=[],
        )
        with mock.patch.object(pressure, "rss_kb", return_value=5_000_000), \
             mock.patch.object(pressure, "avail_kb", return_value=32_000_000):
            with contextlib.redirect_stdout(io.StringIO()):
                _, errors, _ = pressure._hammer(
                    fake_session, {"gsm": pressure.text_of(ok_reply)},
                    min_seconds=0.05, max_seconds=2.0,
                    min_counts={"greedy": 1, "long": 1, "multiturn": 1, "sampled": 1,
                                "prefill_cancel": 1, "decode_cancel": 1, "switch": 0},
                    poll_interval=0.01,
                )
        self.assertTrue(any("greedy gsm changed" in e for e in errors), errors)


class CliPressureDay(unittest.TestCase):
    def test_run_py_accepts_pressure_day_0_to_6(self):
        for day in range(7):
            args = npu_run.parse_args(["--label", "t", "--tier", "full", "--pressure-day", str(day)])
            self.assertEqual(args.pressure_day, day)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                npu_run.parse_args(["--label", "t", "--tier", "full", "--pressure-day", "7"])


# The chat models of the runs below, sized in bytes as the catalog sizes
# them: qwen4-dflash2's draft loads the qwen4 target (its base).
CHAT = {m.id: m for m in (
    Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
    Model(id="gemma4-it:e2b", family="gemma4e", size=2.0e9),
    Model(id="gemma4-it:e4b", family="gemma4e", size=4.0e9),
    Model(id="qwen4:35b-a3b", family="qwen4", size=44.95e9),
    Model(id="qwen4-lowmem:35b-a3b", family="qwen4", size=38.44e9),
    Model(id="qwen4-dflash2:35b-a3b", family="qwen4-dflash2", size=0.43e9, base="qwen4:35b-a3b"),
    Model(id="embed-gemma:300m", family="embed-gemma", labels=["embeddings"]),
)}
E2B, E4B = "gemma4-it:e2b", "gemma4-it:e4b"
GOOD = "Natalia sold 72 clips altogether."
CASES = ("reference", "perf", "hammer", "reference-after")


def chat_reply(content: str):
    return SimpleNamespace(reasoning="", content=content, usage={
        "max_kv_token_capacity": 8192, "prefill_duration_ttft": 0.1, "decoding_speed_tps": 50.0,
        "prefill_speed_tps": 500.0, "prompt_tokens": 2000, "prompt_tokens_details": {"cached_tokens": 0}})


def line(models, **kw) -> Plan:
    """A pull request's plan with a Test models line: its models required, and --models."""
    return Plan(CHAT, "pr", [], required=list(models), only_models=list(models), **kw)


class ChatRun:
    """pressure.run on a fake server, as a job labelled label on os_name runs
    it: the bad_reference models answer without the 72 (their reference
    FAILs), the bad_hammer models' hammer finds errors; hammered lists the
    models _hammer ran on, lengths each one's (min_seconds, max_seconds),
    nonchat what _run_nonchat was given."""

    def __init__(self, test, plan, *, label="linux-xrt-portable-chat", os_name="linux",
                 bad_reference=(), bad_hammer=(), known=(), replies=None):
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        self.ctx = Context(flm_bin="flm", label=label, tier=plan.tier, plan=plan, out_dir=Path(tmp.name),
                           request_timeout=1)
        # The test's entries alone, none of known_failures.json's.
        self.ctx.known = KnownFailures(list(known))
        self.os_name = os_name
        self.bad_reference, self.bad_hammer = set(bad_reference), set(bad_hammer)
        self.replies = replies
        self.hammered: list[str] = []
        self.lengths: dict[str, tuple] = {}
        self.nonchat: list = []

    def chat(self, model, messages, **kw):
        if self.replies is not None:
            return chat_reply(self.replies(model))
        return chat_reply("no answer" if model in self.bad_reference else GOOD)

    def hammer(self, session, ref, *, min_seconds, max_seconds, min_counts):
        self.hammered.append(session.model.id)
        self.lengths[session.model.id] = (min_seconds, max_seconds)
        errors = ["greedy gsm changed: 'x'"] if session.model.id in self.bad_hammer else []
        return dict(min_counts, busy=0), errors, 0.1

    def run(self) -> list[tuple]:
        server = _fake_server(SimpleNamespace(chat=self.chat))
        with mock.patch.object(pressure, "_hammer", side_effect=self.hammer), \
                mock.patch.object(pressure, "host", return_value={"os": self.os_name, "cpu": "AMD Ryzen AI 9"}), \
                mock.patch.object(self.ctx, "server", side_effect=lambda *a, **kw: contextlib.nullcontext(server)), \
                mock.patch.object(pressure, "_run_nonchat", side_effect=lambda ctx, models: self.nonchat.append(models)), \
                contextlib.redirect_stdout(io.StringIO()):
            pressure.run(self.ctx)
        return self.results()

    def results(self) -> list[tuple]:
        return [(r.case, r.model, r.status) for r in self.ctx.results]

    def detail(self, case: str, model: str) -> str:
        return next(r.detail for r in self.ctx.results if (r.case, r.model) == (case, model))


class WindowsHammer(unittest.TestCase):
    """--pressure-hammer off (the chat part of Build and Test's Windows XRT
    and HRX jobs on a pull request from a branch of this repository and a
    push to main): each chat model's reference, perf and reference-after
    run, and its hammer is a SKIP that starts "windows hammer skipped" and
    says why, but for the --pressure-hammer-keep models (the change's new
    or republished ones: on Windows XRT, and on a push on Windows HRX)."""

    def test_windows_skips_the_hammer_and_says_why(self):
        r = ChatRun(self, line([E4B, E2B], pressure_hammer=False), label="windows-xrt-chat", os_name="windows")
        self.assertEqual(r.run(), [(case, m, SKIP if case == "hammer" else PASS) for m in (E4B, E2B) for case in CASES])
        self.assertEqual(r.hammered, [])
        for model in (E4B, E2B):
            detail = r.detail("hammer", model)
            self.assertTrue(detail.startswith("windows hammer skipped: "), detail)
            # Where the hammer runs instead, each as the condition it is,
            # none promised for this model: Linux unless its fail-fast
            # skipped it there, and on Windows the merge queue, a push's new
            # models, and the nightly's rotation and catch-up.
            self.assertIn("on a pull request and a push to main Linux hammers the chat models (Linux XRT this one "
                          "in this run, unless a pull request's fail-fast skips it); Windows hammers in a merge "
                          "queue entry, on a push to main the models it adds or republishes, and in the nightly "
                          "its weekday rotation", detail)
            self.assertIn("and, first, up to 2 models a push to main hammered on Linux and not on Windows. The "
                          "repository variable CI_PRESSURE_WIN_HAMMER set to on hammers here again", detail)
        # The rotation's day for a model in it, and when the catch-up leaves it a slot.
        self.assertIn(E4B, PRESSURE_NIGHTLY_ROTATION[0])
        self.assertIn("its weekday rotation (this model on Mondays, when the catch-up leaves it a slot) and, first,",
                      r.detail("hammer", E4B))
        self.assertTrue(all(E2B not in ids for ids in PRESSURE_NIGHTLY_ROTATION.values()))
        self.assertIn("its weekday rotation and, first,", r.detail("hammer", E2B))
        # The reference and perf still feed the Windows vs Linux comparison (merge_reports.py).
        perf = next(x for x in r.ctx.results if (x.case, x.model) == ("perf", E2B))
        self.assertEqual((perf.data["os"], perf.data["runtime"]), ("windows", "xrt"))

    def test_windows_hrx_names_its_runtime(self):
        r = ChatRun(self, line([E2B], pressure_hammer=False), label="windows-hrx-chat", os_name="windows")
        r.run()
        self.assertIn("(Linux HRX this one in this run, unless", r.detail("hammer", E2B))

    def test_the_models_the_change_adds_keep_it(self):
        r = ChatRun(self, line([E4B, E2B], pressure_hammer=False, pressure_hammer_keep=[E2B]),
                    label="windows-xrt-chat", os_name="windows")
        results = r.run()
        self.assertEqual(r.hammered, [E2B])
        self.assertEqual([s for c, m, s in results if c == "hammer"], [SKIP, PASS])

    def test_the_job_summary_names_the_models_left_unhammered(self):
        """summary.md tables FAIL and WARN rows alone, so it says which
        models this job did not hammer; a job that hammered all says nothing."""
        r = ChatRun(self, line([E4B, E2B], pressure_hammer=False, pressure_hammer_keep=[E2B]),
                    label="windows-xrt-chat", os_name="windows")
        r.run()
        summary = (r.ctx.write_report(["pressure"], 60.0).parent / "summary.md").read_text(encoding="utf-8")
        self.assertIn(f"\nNo pressure hammer on {E4B} in this job: on a pull request and a push to main the Windows "
                      f"jobs leave it to Linux (CI_PRESSURE_WIN_HAMMER; results.json says why).\n", summary)
        r = ChatRun(self, line([E4B, E2B]), label="windows-xrt-chat", os_name="windows")
        r.run()
        summary = (r.ctx.write_report(["pressure"], 60.0).parent / "summary.md").read_text(encoding="utf-8")
        self.assertNotIn("No pressure hammer", summary)

    def test_on_it_hammers_as_before(self):
        for label in ("windows-xrt-chat", "windows-hrx", "linux-hrx-portable-chat"):
            with self.subTest(label=label):
                r = ChatRun(self, line([E4B, E2B]), label=label, os_name=label.split("-")[0])
                self.assertEqual(r.run(), [(case, m, PASS) for m in (E4B, E2B) for case in CASES])
                self.assertEqual(r.hammered, [E4B, E2B])

    def test_a_hand_run_elsewhere_says_what_it_was_told(self):
        r = ChatRun(self, line([E2B], pressure_hammer=False), label="linux-xrt")
        r.run()
        self.assertEqual(r.detail("hammer", E2B), "linux hammer skipped: --pressure-hammer off")

    def test_a_merge_queue_entrys_linux_chat_part(self):
        """Build and Test's Linux XRT and HRX chat parts skip the hammer on a
        merge queue entry alone (the merge queue's scope): the detail says
        where it ran instead, and the job summary names the models."""
        for label in ("linux-xrt-portable-chat", "linux-hrx-portable-chat"):
            with self.subTest(label=label):
                r = ChatRun(self, line([E4B, E2B], pressure_hammer=False, pressure_hammer_keep=[E2B]), label=label)
                results = r.run()
                self.assertEqual(r.hammered, [E2B])
                self.assertEqual([s for c, m, s in results if c == "hammer"], [SKIP, PASS])
                detail = r.detail("hammer", E4B)
                self.assertTrue(detail.startswith("linux hammer skipped: in a merge queue entry the pull request's "
                                                  "own run hammered the chat models on its own base in its first "
                                                  "attempt"), detail)
                self.assertIn("Windows XRT hammers them in this entry", detail)
                self.assertIn("The repository variable CI_MQ_SCOPE set to pr hammers here again", detail)
                summary = (r.ctx.write_report(["pressure"], 60.0).parent / "summary.md").read_text(encoding="utf-8")
                self.assertIn(f"\nNo pressure hammer on {E4B} in this job: a merge queue entry's Linux jobs leave it "
                              f"to the pull request's own run (CI_MQ_SCOPE; results.json says why).\n", summary)

    def test_reference_after_without_a_hammer(self):
        """It checks the reference again all the same, after perf: 4 replies
        for the reference (two prompts, plain and streamed), 6 for perf."""
        calls = []

        def replies(model):
            calls.append(model)
            return GOOD if len(calls) <= 10 else "Natalia sold 72 clips in all."
        r = ChatRun(self, line([E2B], pressure_hammer=False), label="windows-xrt-chat", os_name="windows",
                    replies=replies)
        self.assertEqual(r.run(), [("reference", E2B, PASS), ("perf", E2B, PASS), ("hammer", E2B, SKIP),
                                   ("reference-after", E2B, FAIL)])
        self.assertTrue(r.detail("reference-after", E2B).startswith("changed after perf: gsm "))


class PullRequestFailFast(unittest.TestCase):
    """--pr-fail-fast (Build and Test's pull_request runs alone): smallest
    first, no hammer or reference-after after a FAILed reference, reference
    and perf alone for the models after a FAIL, each skip a SKIP and one
    WARN for them all. A known failure stops nothing; without the option (a
    push, a merge queue entry, the nightly) every case runs."""

    WHY = f"pull-request fail-fast after FAIL on {E2B}; the next run tests it"

    def test_smallest_first_on_a_pull_request_alone(self):
        for fast, order in ((True, [E2B, E4B]), (False, [E4B, E2B])):
            with self.subTest(fast=fast):
                r = ChatRun(self, line([E4B, E2B], pr_fail_fast=fast))
                self.assertEqual(r.run(), [(case, m, PASS) for m in order for case in CASES])
                self.assertEqual(r.hammered, order)

    def test_a_draft_goes_by_its_target(self):
        r = ChatRun(self, line(["qwen4-dflash2:35b-a3b", "qwen4-lowmem:35b-a3b"], pr_fail_fast=True))
        r.run()
        self.assertEqual(r.hammered, ["qwen4-lowmem:35b-a3b", "qwen4-dflash2:35b-a3b"])

    def test_a_failed_reference_skips_its_hammer_and_the_models_left_too(self):
        r = ChatRun(self, line([E4B, E2B], pr_fail_fast=True), bad_reference=[E2B])
        self.assertEqual(r.run(), [
            ("reference", E2B, FAIL), ("perf", E2B, PASS), ("hammer", E2B, SKIP), ("reference-after", E2B, SKIP),
            ("reference", E4B, PASS), ("perf", E4B, PASS), ("hammer", E4B, SKIP), ("reference-after", E4B, SKIP),
            ("fail-fast", E2B, WARN)])
        self.assertEqual(r.hammered, [])
        for case in ("hammer", "reference-after"):
            for model in (E2B, E4B):
                self.assertEqual(r.detail(case, model), self.WHY)
        self.assertEqual(r.detail("fail-fast", E2B),
                         f"pull-request fail-fast after FAIL on {E2B}: skipped hammer [{E2B}], reference-after "
                         f"[{E2B}], hammer [{E4B}], reference-after [{E4B}]; the next run tests them")
        # Never ctx.not_attempted, which records a FAIL for a model that did not fail.
        self.assertNotIn("not-attempted", [c for c, _, _ in r.results()])

    def test_after_a_failed_hammer_the_models_left_run_reference_and_perf(self):
        r = ChatRun(self, line([E4B, E2B], pr_fail_fast=True), bad_hammer=[E2B])
        self.assertEqual(r.run(), [
            ("reference", E2B, PASS), ("perf", E2B, PASS), ("hammer", E2B, FAIL), ("reference-after", E2B, PASS),
            ("reference", E4B, PASS), ("perf", E4B, PASS), ("hammer", E4B, SKIP), ("reference-after", E4B, SKIP),
            ("fail-fast", E2B, WARN)])
        self.assertEqual(r.hammered, [E2B])
        self.assertEqual(r.detail("hammer", E4B), self.WHY)

    def test_a_known_failure_does_not_trigger_it(self):
        known = [{"suite": "pressure", "case": "hammer", "models": [E2B], "labels": ["*"], "owner": "someone",
                  "issue": "https://github.com/ROCm/FastFlowLM/issues/1", "expires": "2099-12-31", "why": "a test"}]
        r = ChatRun(self, line([E4B, E2B], pr_fail_fast=True), bad_hammer=[E2B], known=known)
        results = r.run()
        self.assertEqual([(c, m, s) for c, m, s in results if s != PASS], [("hammer", E2B, WARN)])
        self.assertEqual(r.hammered, [E2B, E4B])

    def test_a_push_runs_every_case(self):
        """No --pr-fail-fast (a push to main, a merge queue entry, the
        nightly, a release): the plan's order, and a model whose reference
        FAILed is hammered all the same, and so is the one after it."""
        r = ChatRun(self, line([E4B, E2B]), bad_reference=[E4B])
        self.assertEqual(r.run(), [
            ("reference", E4B, FAIL), ("perf", E4B, PASS), ("hammer", E4B, PASS), ("reference-after", E4B, FAIL),
            ("reference", E2B, PASS), ("perf", E2B, PASS), ("hammer", E2B, PASS), ("reference-after", E2B, PASS)])
        self.assertEqual(r.hammered, [E4B, E2B])

    def test_the_non_chat_models_still_run(self):
        r = ChatRun(self, line([E2B, "embed-gemma:300m"], pr_fail_fast=True), bad_reference=[E2B])
        r.run()
        self.assertEqual(r.nonchat, [["embed-gemma:300m"]])

    def test_server_gone_is_as_before(self):
        r = ChatRun(self, line([E4B, E2B], pr_fail_fast=True))
        gone = ServerGone("server for pressure could not be restarted")
        with mock.patch.object(pressure, "_model_cases", side_effect=gone), self.assertRaises(ServerGone):
            r.run()
        self.assertEqual(r.results(), [("not-attempted", E4B, FAIL)])

    def test_on_windows_without_the_hammer(self):
        """Both options: the hammer's SKIP stays the Windows one, which the
        nightly's catch-up reads, and reference-after's is the fail-fast's."""
        r = ChatRun(self, line([E4B, E2B], pr_fail_fast=True, pressure_hammer=False), label="windows-xrt-chat",
                    os_name="windows", bad_reference=[E2B])
        self.assertEqual(r.run(), [
            ("reference", E2B, FAIL), ("perf", E2B, PASS), ("hammer", E2B, SKIP), ("reference-after", E2B, SKIP),
            ("reference", E4B, PASS), ("perf", E4B, PASS), ("hammer", E4B, SKIP), ("reference-after", E4B, SKIP),
            ("fail-fast", E2B, WARN)])
        for model in (E2B, E4B):
            self.assertTrue(r.detail("hammer", model).startswith("windows hammer skipped: "))
            self.assertEqual(r.detail("reference-after", model), self.WHY)
        self.assertIn(f": skipped reference-after [{E2B}], reference-after [{E4B}];", r.detail("fail-fast", E2B))


class PressureFirst(unittest.TestCase):
    """--pressure-first: those models first, and one this run cannot hammer
    a WARN; on the weekly soak day the soak model first, alone at the soak's
    length; a model the cap leaves out says what took its slot."""

    LINUX = "linux-xrt-portable-chat"
    SOAK = PRESSURE_NIGHTLY_ROTATION[PRESSURE_WEEKLY_SOAK_DAY][0]
    LOWMEM, DRAFT = "qwen4-lowmem:35b-a3b", "qwen4-dflash2:35b-a3b"

    def test_the_models_named_first_and_a_warning_for_the_rest(self):
        p = Plan(CHAT, "full", [], pressure_day=0, pressure_first=["gone:1b", "embed-gemma:300m", E2B])
        r = ChatRun(self, p)
        results = r.run()
        self.assertEqual(results[:2], [("pressure-first", "gone:1b", WARN), ("pressure-first", "embed-gemma:300m", WARN)])
        self.assertEqual(r.detail("pressure-first", "embed-gemma:300m"),
                         "--pressure-first names it, but it is not a chat model: ignored")
        # Monday's rotation as CHAT has it (qwen3.5:9b is not in it), after E2B.
        self.assertEqual(r.hammered, [E2B, E4B])

    def test_one_the_models_line_leaves_out_is_a_warning(self):
        r = ChatRun(self, line([E2B], pressure_first=[E4B]))
        r.run()
        self.assertEqual(r.detail("pressure-first", E4B), "--pressure-first names it, but --models leaves it out: "
                                                          "ignored")
        self.assertEqual(r.hammered, [E2B])

    def test_the_weekly_soak_keeps_its_model_and_length(self):
        """Sunday on Windows (the nightly's catch-up names the models): the
        soak's model first, for the soak's length, as on Linux, then the one
        named first at the usual length; the second named is left out."""
        catalog = dict(CHAT, **{self.SOAK: Model(id=self.SOAK, family="qwen3.5-dflash2", size=9.0e9)})
        soak, usual = (pressure.SOAK_MIN_SECONDS, pressure.SOAK_MAX_SECONDS), (pressure.MIN_SECONDS,
                                                                                pressure.MAX_SECONDS)
        linux = ChatRun(self, Plan(catalog, "full", [], pressure_day=PRESSURE_WEEKLY_SOAK_DAY), label=self.LINUX)
        linux.run()
        self.assertEqual(linux.lengths, {self.SOAK: soak})
        for first in ([self.DRAFT], [self.DRAFT, self.LOWMEM]):
            with self.subTest(first=first):
                plan = Plan(catalog, "full", [], pressure_day=PRESSURE_WEEKLY_SOAK_DAY, pressure_first=first)
                r = ChatRun(self, plan, label="windows-xrt-chat", os_name="windows")
                results = r.run()
                self.assertEqual(r.hammered, [self.SOAK, self.DRAFT])
                self.assertEqual(r.lengths, {self.SOAK: soak, self.DRAFT: usual})
                left = [(c, m) for c, m, s in results if s == WARN]
                self.assertEqual(left, [("not-hammered", self.LOWMEM)] if len(first) == 2 else [])
                if left:
                    self.assertEqual(r.detail("not-hammered", self.LOWMEM),
                                     f"at most 2 models a job: --pressure-first names it, but {self.SOAK} and "
                                     f"{self.DRAFT} took the slots, the weekly soak's model first")
        # The soak's model named first is hammered once, for the soak's length.
        r = ChatRun(self, Plan(catalog, "full", [], pressure_day=PRESSURE_WEEKLY_SOAK_DAY,
                               pressure_first=[self.DRAFT, self.SOAK]), label="windows-xrt-chat", os_name="windows")
        r.run()
        self.assertEqual(r.hammered, [self.SOAK, self.DRAFT])
        self.assertEqual(r.lengths, {self.SOAK: soak, self.DRAFT: usual})

    def test_a_weekday_rotation_model_left_out_says_what_went_ahead(self):
        r = ChatRun(self, Plan(CHAT, "full", [], pressure_day=0, pressure_first=[self.DRAFT, "qwen3:0.6b"]),
                    label="windows-xrt-chat", os_name="windows")
        r.run()
        self.assertEqual(r.hammered, [self.DRAFT, "qwen3:0.6b"])
        self.assertEqual(r.detail("not-hammered", E4B),
                         f"at most 2 models a job: --pressure-first's {self.DRAFT} and qwen3:0.6b went ahead of it "
                         f"(the nightly's Windows catch-up)")
        # Without --pressure-first, the warning is as before.
        r = ChatRun(self, line([E4B, E2B, "qwen3:0.6b"]))
        r.run()
        self.assertEqual(r.detail("not-hammered", "qwen3:0.6b"),
                         "at most 2 models a job: name it first on the Test models line, or run the suite by hand")


class CliPressureOptions(unittest.TestCase):
    """run.py's --pressure-first, --pressure-hammer, --pressure-hammer-keep
    and --pr-fail-fast reach the plan, and the log's header names them."""

    def test_defaults_and_values(self):
        args = npu_run.parse_args(["--label", "t"])
        self.assertEqual((args.pressure_first, args.pressure_hammer, args.pressure_hammer_keep, args.pr_fail_fast),
                         ("", "on", "", False))
        args = npu_run.parse_args(["--label", "t", "--pressure-first", "a,b", "--pressure-hammer", "off",
                                   "--pressure-hammer-keep", "c", "--pr-fail-fast"])
        self.assertEqual((args.pressure_first, args.pressure_hammer, args.pressure_hammer_keep, args.pr_fail_fast),
                         ("a,b", "off", "c", True))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            npu_run.parse_args(["--label", "t", "--pressure-hammer", "false"])

    def main(self, *options) -> tuple:
        plans = []
        suite = SimpleNamespace(NAME="pressure", DESCRIPTION="records the plan", run=lambda ctx: plans.append(ctx.plan))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(npu_run, "load_catalog", return_value=CHAT), \
                mock.patch.object(npu_run.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, "FLM v0.0.0", "")), \
                mock.patch.object(npu_run.Context, "pull", lambda *a, **kw: None), \
                mock.patch.dict(npu_run.SUITES, {"pressure": suite}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            npu_run.main(["--label", "windows-xrt-chat", "--suites", "pressure", "--output-dir", tmp, *options])
        (plan,) = plans
        return plan, out.getvalue().splitlines()[1]

    def test_main_hands_them_to_the_plan_and_the_header(self):
        plan, header = self.main("--pressure-first", f" {E2B} , gone:1b", "--pressure-hammer", "off",
                                 "--pressure-hammer-keep", E4B, "--pr-fail-fast")
        self.assertEqual((plan.pressure_first, plan.pressure_hammer, plan.pressure_hammer_keep, plan.pr_fail_fast),
                         ([E2B, "gone:1b"], False, {E4B}, True))
        self.assertTrue(header.endswith(f", pressure first: {E2B}, gone:1b, no pressure hammer but on {E4B}, "
                                        f"pressure fails fast (pull request)"), header)
        plan, header = self.main()
        self.assertEqual((plan.pressure_first, plan.pressure_hammer, plan.pressure_hammer_keep, plan.pr_fail_fast),
                         ([], True, set(), False))
        self.assertTrue(header.endswith("suites: pressure"), header)


BASH = shutil.which("bash")
ACTION = REPO / ".github/actions/npu-test/action.yml"
PORTABLE = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-win-xrt", "test-win-hrx")
WINDOWS = ("test-win-xrt", "test-win-hrx")
# The events that skip the Windows hammer while CI_PRESSURE_WIN_HAMMER is not
# "on" (push-tag: a tag's push, which only a release makes, as release.yml
# calls this with release: true), a pull request's only when it is from a
# branch of this repository. Not merge_group: the push a merge queue entry
# tested runs no NPU test job, so no nightly catch-up would follow its skip.
CUT = ("pull_request", "push", "push-tag")


class Wiring(unittest.TestCase):
    """The npu-test action passes each option on both systems, only when it
    is set; build-and-test.yml gives pressure-hammer to the Windows XRT and
    HRX jobs, off in their chat part on a pull request from a branch of this
    repository and a push to main while CI_PRESSURE_WIN_HAMMER is not "on"
    (a merge queue entry, a fork's pull request and a release never), the
    new models' hammer to Windows XRT and, on a push, Windows HRX; to the
    Linux XRT and HRX portable jobs, off in their chat part when the merge
    queue's scope says so (a merge queue entry's), the new models keeping
    it; and pr-fail-fast to the four portable test jobs on pull_request
    alone. Never by the tier."""

    OPTIONS = (("pressure-first", "PRESSURE_FIRST", '""'), ("pressure-hammer", "PRESSURE_HAMMER", '"on"'),
               ("pressure-hammer-keep", "PRESSURE_HAMMER_KEEP", '""'), ("pr-fail-fast", "PR_FAIL_FAST", '"false"'))

    @classmethod
    def setUpClass(cls):
        cls.action = tmq.read(ACTION)
        cls.wf = tmq.read(tmq.WORKFLOW)
        cls.jobs = re.findall(r"^  ([A-Za-z0-9_-]+):\n", cls.wf.split("\njobs:\n", 1)[1], re.M)

    def test_the_action_declares_and_passes_them(self):
        for name, env, default in self.OPTIONS:
            with self.subTest(input=name):
                self.assertRegex(self.action, rf"\n  {re.escape(name)}:\n    description: >\n(?:      .*\n)+"
                                              rf"    required: false\n    default: {re.escape(default)}\n")
                self.assertEqual(self.action.count(f"        {env}: ${{{{ inputs.{name} }}}}\n"), 2)
        for passed in ('[ -n "${PRESSURE_FIRST}" ] && args+=(--pressure-first "${PRESSURE_FIRST}")',
                       '[ "${PRESSURE_HAMMER}" = "off" ] && args+=(--pressure-hammer off)',
                       '[ -n "${PRESSURE_HAMMER_KEEP}" ] && args+=(--pressure-hammer-keep "${PRESSURE_HAMMER_KEEP}")',
                       '[ "${PR_FAIL_FAST}" = "true" ] && args+=(--pr-fail-fast)',
                       'if ($env:PRESSURE_FIRST) { $cmdArgs += "--pressure-first=$env:PRESSURE_FIRST" }',
                       "if ($env:PRESSURE_HAMMER -eq 'off') { $cmdArgs += '--pressure-hammer=off' }",
                       'if ($env:PRESSURE_HAMMER_KEEP) { $cmdArgs += "--pressure-hammer-keep=$env:PRESSURE_HAMMER_KEEP" }',
                       "if ($env:PR_FAIL_FAST -eq 'true') { $cmdArgs += '--pr-fail-fast' }"):
            with self.subTest(passed=passed):
                self.assertEqual(self.action.count(passed), 1)
        # No environment fallback: the workflow env reaches the Linux jobs too.
        self.assertNotIn("CI_PRESSURE_WIN_HAMMER }}", self.action)

    @unittest.skipUnless(BASH, "needs bash")
    def test_the_linux_step_builds_the_arguments(self):
        block = self.action.split("    - name: Run tests (Linux)\n", 1)[1].split("\n    - name:", 1)[0]
        lines = [l.strip() for l in block.splitlines() if re.search(r"\$\{(PRESSURE_\w+|PR_FAIL_FAST)\}.*args\+=", l)]
        self.assertEqual(len(lines), 4)
        script = "args=()\n" + "\n".join(lines) + '\nprintf "%s\\n" "${args[@]}"\n'
        for env, want in (({}, []),
                          ({"PRESSURE_HAMMER": "on", "PR_FAIL_FAST": "false"}, []),
                          ({"PRESSURE_FIRST": "a:1b,b:2b", "PRESSURE_HAMMER": "off", "PRESSURE_HAMMER_KEEP": "c:3b",
                            "PR_FAIL_FAST": "true"},
                           ["--pressure-first", "a:1b,b:2b", "--pressure-hammer", "off", "--pressure-hammer-keep",
                            "c:3b", "--pr-fail-fast"])):
            with self.subTest(env=env):
                res = subprocess.run([BASH, "-eo", "pipefail", "-c", script], env={"PATH": "/usr/bin:/bin", **env},
                                     capture_output=True, text=True, check=True)
                self.assertEqual(res.stdout.split(), want)
                self.assertEqual(npu_run.parse_args(["--label", "x", *want]).pressure_hammer,
                                 "off" if want else "on")

    def env_source(self) -> str:
        env = self.wf.split("\nenv:\n", 1)[1].split("\n\n", 1)[0]
        return re.search(r"^  CI_PRESSURE_WIN_HAMMER: (\$\{\{.*\}\})$", env, re.M).group(1)

    def context(self, event: str, variable=None, release: bool = False, part: str = "chat",
                head_repo: str | None = "ROCm/FastFlowLM") -> dict:
        """An event's context; a pull request's head is a branch of
        head_repo (a fork's, or None when its repository was deleted)."""
        ctx = tmq.context(event, outputs={"new-models": "qwen3.5:4b"},
                          variables={} if variable is None else {"CI_PRESSURE_WIN_HAMMER": variable})
        if event == "pull_request":
            ctx["github"]["event"] = json.loads(json.dumps(ctx["github"]["event"]))
            ctx["github"]["event"]["pull_request"]["head"]["repo"] = (
                None if head_repo is None else {"full_name": head_repo})
        if release:
            ctx["inputs"] = {"release": True}
        ctx["matrix"] = {"part": part}
        ctx["env"] = {"CI_PRESSURE_WIN_HAMMER": tmq.text(tmq.evaluate(self.env_source(), ctx))}
        return ctx

    def test_the_workflow_env_per_event(self):
        """off on a pull request from a branch of this repository and a push
        while the variable is not "on" (GitHub compares strings ignoring
        case); on for any other event (a merge queue entry too), for a
        fork's pull request and for a release, whatever it says."""
        source = self.env_source()
        self.assertNotIn("tier", source)
        self.assertNotIn("merge_group", source)
        heads = {"pull_request": ("ROCm/FastFlowLM", "rocm/fastflowlm", "someone/FastFlowLM", None)}
        for event in tmq.EVENTS:
            for head in heads.get(event, ("ROCm/FastFlowLM",)):
                for variable in (None, "", "off", "true", "on", "ON"):
                    for release in (False, True):
                        with self.subTest(event=event, head=head, variable=variable, release=release):
                            ours = (head or "").lower() == "rocm/fastflowlm"
                            cut = event in CUT and ours and not release and (variable or "").lower() != "on"
                            env = self.context(event, variable, release, head_repo=head)["env"]
                            self.assertEqual(env["CI_PRESSURE_WIN_HAMMER"], "off" if cut else "on")

    def test_the_linux_jobs_skip_it_for_the_merge_queues_scope_alone(self):
        """Test Linux XRT and HRX portable pass the merge queue's scope's
        lin-xrt-hammer and lin-hrx-hammer in their chat part (empty: on;
        only a merge queue entry's are ever "off", test_npu_scope.py
        QueueScope), and the change's new models keep the hammer, on every
        event; the rest part hammers."""
        for name, output in (("test-lin-xrt-portable", "lin-xrt-hammer"), ("test-lin-hrx-portable", "lin-hrx-hammer")):
            block = tmq.job(self.wf, name)
            source = tmq.value(block, "pressure-hammer", 10)
            self.assertEqual(source, f"${{{{ matrix.part == 'chat' && needs.changes.outputs.{output} || 'on' }}}}")
            self.assertEqual(tmq.value(block, "pressure-hammer-keep", 10), "${{ needs.changes.outputs.new-models }}")
            for event in tmq.EVENTS:
                for given in ("", "off"):
                    for part in ("chat", "rest"):
                        with self.subTest(job=name, event=event, given=given, part=part):
                            ctx = self.context(event, part=part)
                            ctx["needs"]["changes"]["outputs"][output] = given
                            self.assertEqual(tmq.render(source, ctx), "off" if given and part == "chat" else "on")

    def test_the_windows_jobs_alone_skip_the_hammer(self):
        # The jobs that read the workflow env, and pass the inputs (a
        # comment naming the switch elsewhere is no use of it); the Linux
        # portable jobs pass the inputs for the merge queue's scope (above).
        linux = ("test-lin-xrt-portable", "test-lin-hrx-portable")
        self.assertEqual([j for j in self.jobs if "env.CI_PRESSURE_WIN_HAMMER" in tmq.job(self.wf, j)], list(WINDOWS))
        self.assertEqual([j for j in self.jobs if "pressure-hammer:" in tmq.job(self.wf, j)], [*linux, *WINDOWS])
        self.assertEqual([j for j in self.jobs if "pressure-hammer-keep:" in tmq.job(self.wf, j)], [*linux, *WINDOWS])
        for name in WINDOWS:
            block = tmq.job(self.wf, name)
            source = tmq.value(block, "pressure-hammer", 10)
            # The chat part alone: the rest part, which runs pressure when a
            # change selects non-chat suites alone, hammers as before.
            self.assertEqual(source, "${{ matrix.part == 'chat' && env.CI_PRESSURE_WIN_HAMMER || 'on' }}")
            keep = tmq.value(block, "pressure-hammer-keep", 10)
            for event in tmq.EVENTS:
                for variable in (None, "on"):
                    for part in ("chat", "rest"):
                        with self.subTest(job=name, event=event, variable=variable, part=part):
                            ctx = self.context(event, variable, part=part)
                            want = "off" if part == "chat" and event in CUT and variable != "on" else "on"
                            self.assertEqual(tmq.render(source, ctx), want)
                            # changes new-models: what the change adds or
                            # republishes; Windows HRX keeps them on a push alone.
                            push = ctx["github"]["event_name"] == "push"
                            self.assertEqual(tmq.text(tmq.render(keep, ctx)),
                                             "qwen3.5:4b" if name == "test-win-xrt" or push else "")
            # A release (release.yml: a tag's push with release: true) hammers,
            # and so does a fork's pull request.
            self.assertEqual(tmq.render(source, self.context("push-tag", release=True)), "on")
            self.assertEqual(tmq.render(source, self.context("pull_request", head_repo="someone/FastFlowLM")), "on")
        self.assertEqual(tmq.value(tmq.job(self.wf, "test-win-xrt"), "pressure-hammer-keep", 10),
                         "${{ needs.changes.outputs.new-models }}")
        self.assertEqual(tmq.value(tmq.job(self.wf, "test-win-hrx"), "pressure-hammer-keep", 10),
                         "${{ github.event_name == 'push' && needs.changes.outputs.new-models || '' }}")

    def test_fail_fast_on_a_pull_request_alone(self):
        self.assertEqual([j for j in self.jobs if "pr-fail-fast:" in tmq.job(self.wf, j)], list(PORTABLE))
        for name in PORTABLE:
            source = tmq.value(tmq.job(self.wf, name), "pr-fail-fast", 10)
            self.assertEqual(source, "${{ github.event_name == 'pull_request' }}")
            for event in tmq.EVENTS:
                for part in ("chat", "rest"):
                    with self.subTest(job=name, event=event, part=part):
                        self.assertEqual(tmq.text(tmq.render(source, self.context(event, part=part))),
                                         tmq.text(event == "pull_request"))
            # A release: release.yml's run on a tag's push, or a dispatch of it.
            for event in ("push-tag", "workflow_dispatch"):
                with self.subTest(job=name, release=event):
                    self.assertEqual(tmq.text(tmq.render(source, self.context(event, release=True))), "false")


if __name__ == "__main__":
    unittest.main()
