# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for npu_test/suites/pressure.py and run.py --pressure-day:
python3 .github/script/ci/test_pressure_suite.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test import run as npu_run  # noqa: E402
from npu_test.client import HttpError  # noqa: E402
from npu_test.harness import FAIL, PASS, SKIP, Context  # noqa: E402
from npu_test.plan import Model, Plan  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
