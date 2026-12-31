# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for npu_test/suites/chat.py: python3 .github/script/ci/test_chat_suite.py

The token budget of a model that always reasons: stream-two-turns, the case
that passes on reasoning alone, gets less on the pr tier, but not for a model
the change touches or adds, and the answer case and the full tier keep the
whole budget. Turn 1 of stream-two-turns is not streamed and has its usage
checked, a single-turn model's too. A vision model's vision case is skipped
only when vision-stale, which runs before it, passed with the model naming
both colours, red from the cache of the red square sent alone."""

from __future__ import annotations

import contextlib
import copy
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.client import ChatResult, Client  # noqa: E402
from npu_test.harness import ASSETS, FAIL, PASS, SKIP, WARN, Context, KnownFailures  # noqa: E402
from npu_test.plan import Model, Plan  # noqa: E402
from npu_test.suites import chat  # noqa: E402

CATALOG = {m.id: m for m in (
    Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
    Model(id="nanbeige4.1:3b", family="nanbeige", size=3e9),
    Model(id="qwen3-tk:4b", family="qwen3-tk", size=4e9),
    Model(id="deepseek-r1:8b", family="deepseek-r1", size=8e9),
)}

# The models of the case tests (Cases), beside CATALOG: a vision model, one
# that always reasons, single-turn ones and translators.
CASE_CATALOG = dict(CATALOG, **{m.id: m for m in (
    Model(id="gemma3:4b", family="gemma3", vlm=True, size=4e9),
    Model(id="nanbeige-vl:3b", family="nanbeige", vlm=True, size=3e9),
    Model(id="flash:1b", family="flash", labels=["single-turn"], size=1e9),
    Model(id="qwen3vl-flash:4b", family="qwen3vl-flash", vlm=True, labels=["vision", "single-turn"], size=4e9),
    Model(id="hy-mt2-flash:1.8b", family="hunyuan", labels=["translation", "single-turn"], size=1.8e9),
    Model(id="translategemma:4b", family="gemma3", vlm=True, size=4e9),
)})


def _image_url(path: Path) -> str:
    return chat._image_message(path, "")["content"][1]["image_url"]["url"]


# The colour of each square as the suite sends it.
SQUARES = {_image_url(ASSETS / relative): color for color, relative in chat.COLOR_IMAGES.items()}


class FakeClient:
    """Answers every chat request as a good model would: "Paris." to text,
    "Merci beaucoup." to a translation, `look` to LOOK_PROMPT and the colour
    of the conversation's square to COLOR_PROMPT. Records (stream,
    max_tokens), a copy of the messages and (question, square, message
    count) per request. Each message is 10 prompt tokens, and the cache
    holds the previous request: one that extends its messages (images
    included, as a fixed engine compares them) reports cached tokens, all
    of the previous prompt (cached=True), none (False) or that many (an int).

    usage: the usage of every non-streamed reply instead of a right one.
    stale: a colour question that follows an earlier turn is answered from
    the previous request's square, as an engine that kept turn 1's image
    after it was replaced would (#959). crash_at: the request (0-based)
    under which flm serve dies."""

    def __init__(self, usage=None, look="OK", stale=False, cached=True, crash_at=None) -> None:
        self.requests: list[tuple[bool, int]] = []
        self.messages: list[list] = []
        self.asked: list[tuple[str, str | None, int]] = []
        self.usage, self.look, self.stale, self.cached, self.crash_at = usage, look, stale, cached, crash_at
        self.crashed = False
        self.previous = None

    def chat(self, model, messages, *, stream=True, **extra) -> ChatResult:
        if len(self.requests) == self.crash_at:
            self.crashed = True
            raise ConnectionResetError("flm serve went away")
        self.requests.append((stream, extra["max_tokens"]))
        cache = self.messages[-1] if self.messages else []
        # A copy: the suite extends a conversation's list in place for its next turn.
        self.messages.append(copy.deepcopy(messages))
        square = next((SQUARES.get(part["image_url"]["url"], "photo")
                       for m in messages if isinstance(m["content"], list)
                       for part in m["content"] if part["type"] == "image_url"), None)
        last = messages[-1]["content"]
        question = last if isinstance(last, str) else next(p["text"] for p in last if p["type"] == "text")
        self.asked.append((question, square, len(messages)))
        if question == chat.COLOR_PROMPT:
            color = self.previous if self.stale and len(messages) > 1 else square
            content = f"{color.capitalize()}."
        elif question == chat.LOOK_PROMPT:
            content = self.look
        elif "French" in question:
            content = "Merci beaucoup."
        else:
            content = "Paris."
        self.previous = square
        prompt = 10 * len(messages)
        usage = {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5}
        if self.cached is not False and cache and len(messages) > len(cache) and messages[:len(cache)] == cache:
            hit = 10 * len(cache) if self.cached is True else self.cached
            usage["prompt_tokens_details"] = {"cached_tokens": hit}
        if not stream and self.usage is not None:
            usage = self.usage
        return ChatResult(content=content, reasoning="Let me think.", finish_reason="stop", usage=usage)


class FakeServer:
    """What _model_cases and the harness's Case read of flm serve: it is dead
    after a request the client crashed under, until a restart."""

    def __init__(self, client: FakeClient) -> None:
        self.client = client
        self.restarts = 0
        self.proc = SimpleNamespace(returncode=-9)

    def alive(self) -> bool:
        return not self.client.crashed

    def died(self, grace: float = 0.0) -> bool:
        return self.client.crashed

    def restart(self) -> bool:
        self.restarts += 1
        self.client.crashed = False
        return True

    def log_tail(self) -> str:
        return ""


def run_model(ctx: Context, model_id: str, client: FakeClient) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        # Both kinds rejected already: the reject sweep sends no chat request.
        chat._model_cases(ctx, FakeServer(client), ctx.plan.model(model_id), {"text", "vision"})


class ReasoningOnlyBudget(unittest.TestCase):
    def ctx(self, tier="pr", families=(), **kw) -> Context:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Context(flm_bin="flm", label="t", tier=tier, plan=Plan(CATALOG, tier, list(families), **kw),
                       out_dir=Path(tmp.name), request_timeout=1)

    def budget(self, model_id: str, tier="pr", **kw) -> int:
        return chat.reasoning_only_tokens(self.ctx(tier, **kw), CATALOG[model_id])

    def test_the_pr_tier_cuts_a_model_the_change_neither_touches_nor_adds(self):
        self.assertEqual(self.budget("nanbeige4.1:3b"), chat.PR_REASONING_ONLY_TOKENS)
        self.assertEqual(chat.PR_REASONING_ONLY_TOKENS, 64)
        # Another family touched or added changes nothing for this one.
        self.assertEqual(self.budget("nanbeige4.1:3b", families=["qwen3-tk"], required=["deepseek-r1:8b"]), 64)

    def test_a_touched_family_or_an_added_model_keeps_the_pr_budget(self):
        touched = chat.PR_TOUCHED_REASONING_ONLY_TOKENS
        self.assertEqual(touched, 256)
        self.assertEqual(self.budget("qwen3-tk:4b", families=["qwen3-tk"]), touched)
        # Touched through its frontend alone (--one-model-families) counts too.
        self.assertEqual(self.budget("qwen3-tk:4b", one_model_families=["qwen3-tk"]), touched)
        self.assertEqual(self.budget("deepseek-r1:8b", required=["deepseek-r1:8b"]), touched)
        # A kernel pick (--kernel-models) is a required model.
        self.assertEqual(self.budget("qwen3-tk:4b", kernel_models=["qwen3-tk:4b"]), touched)

    def test_the_stand_in_panel_cuts_none_of_the_models_it_runs(self):
        """--panel model (a model change beside code no family owns) runs the
        stand-in, which does not always reason, beside the touched families'
        and the added models, which keep the touched budget: the cap reaches
        none of the models its chat suite runs."""
        cat = dict(CATALOG, **{"flint1.1:40b-a2.5b": Model(id="flint1.1:40b-a2.5b", family="flint1.1", size=24e9)})
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        plan = Plan(cat, "pr", ["nanbeige"], required=["flint1.1:40b-a2.5b"], panel="model")
        ctx = Context(flm_bin="flm", label="t", tier="pr", plan=plan, out_dir=Path(tmp.name), request_timeout=1)
        models = [plan.model(m) for m in plan.chat()]
        self.assertEqual([m.id for m in models], ["qwen3:0.6b", "nanbeige4.1:3b", "flint1.1:40b-a2.5b"])
        thinking = [m for m in models if m.always_thinks]
        self.assertEqual([m.id for m in thinking], ["nanbeige4.1:3b", "flint1.1:40b-a2.5b"])
        for model in thinking:
            with self.subTest(model=model.id):
                self.assertEqual(chat.reasoning_only_tokens(ctx, model), chat.PR_TOUCHED_REASONING_ONLY_TOKENS)

    def test_other_tiers_keep_the_whole_budget(self):
        for tier in ("full", "install"):
            for kw in ({}, {"families": ["nanbeige"]}):
                with self.subTest(tier=tier, **kw):
                    self.assertEqual(self.budget("nanbeige4.1:3b", tier, **kw), chat.THINKING_TOKENS)

    def requests(self, model_id: str, tier="pr", **kw) -> list[tuple[bool, int]]:
        """The (stream, max_tokens) of each request _model_cases sends."""
        client = FakeClient()
        ctx = self.ctx(tier, **kw)
        run_model(ctx, model_id, client)
        self.assertFalse([r for r in ctx.results if r.status == FAIL], ctx.results)
        return client.requests

    def test_the_budget_reaches_the_requests(self):
        """answer (streamed), then stream-two-turns: turn 1 not streamed, turn 2 streamed."""
        thinking = chat.THINKING_TOKENS
        for model_id, kw, budget in (
            ("nanbeige4.1:3b", {}, 64),
            ("nanbeige4.1:3b", {"families": ["nanbeige"]}, 256),
            ("deepseek-r1:8b", {"required": ["deepseek-r1:8b"]}, 256),
        ):
            with self.subTest(model=model_id, **kw):
                self.assertEqual(self.requests(model_id, **kw),
                                 [(True, thinking), (False, budget), (True, budget)])
        # A model that does not always reason keeps its own short budgets.
        self.assertEqual(self.requests("qwen3:0.6b"),
                         [(True, chat.ANSWER_TOKENS), (False, chat.TURN_TOKENS), (True, chat.TURN_TOKENS)])


class Cases(unittest.TestCase):
    """What _model_cases sends and records for one model on the pr tier."""

    def run_cases(self, model_id: str, client: FakeClient | None = None,
                  known: list | None = None) -> tuple[Context, FakeClient]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = Context(flm_bin="flm", label="t", tier="pr", plan=Plan(CASE_CATALOG, "pr", []),
                      out_dir=Path(tmp.name), request_timeout=1)
        ctx.known = KnownFailures(known or [])
        client = client or FakeClient()
        run_model(ctx, model_id, client)
        return ctx, client

    @staticmethod
    def outcomes(ctx: Context) -> list[tuple[str, str]]:
        return [(r.case, r.status) for r in ctx.results]

    @staticmethod
    def result(ctx: Context, case: str):
        return next(r for r in ctx.results if r.case == case)

    # -- stream-two-turns: turn 1 not streamed ---------------------------------

    def test_turn_1_is_not_streamed_and_has_its_usage_checked(self):
        """The usage checks of the non-stream case it replaces, on a reply
        turn 2 is then built on; no non-stream case is left, run or not."""
        ctx, client = self.run_cases("qwen3:0.6b")
        self.assertEqual(self.outcomes(ctx), [("answer", PASS), ("stream-two-turns", PASS)])
        self.assertEqual(client.requests,
                         [(True, chat.ANSWER_TOKENS), (False, chat.TURN_TOKENS), (True, chat.TURN_TOKENS)])
        self.assertEqual([q for q, _, _ in client.asked], [chat.ANSWER_PROMPT, *chat.TURNS])
        self.assertEqual(client.messages[1], [{"role": "user", "content": chat.TURNS[0]}])
        self.assertEqual(client.messages[2][1], {"role": "assistant", "content": "Paris."})
        self.assertEqual(ctx.deselected, [])
        for usage, detail in (
            ({"completion_tokens": 5, "total_tokens": 5}, "turn 1: usage.prompt_tokens is None"),
            ({"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
             "turn 1: usage.completion_tokens is 0"),
            ({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 16},
             "turn 1: usage.total_tokens 16 != 10 + 5"),
            ({"prompt_tokens": 10, "completion_tokens": 5}, "turn 1: usage.total_tokens None != 10 + 5"),
        ):
            with self.subTest(usage=usage):
                ctx, client = self.run_cases("qwen3:0.6b", FakeClient(usage=usage))
                result = self.result(ctx, "stream-two-turns")
                self.assertEqual((result.status, result.detail), (FAIL, detail))
                # A turn 1 that fails sends no turn 2.
                self.assertEqual(client.requests, [(True, chat.ANSWER_TOKENS), (False, chat.TURN_TOKENS)])

    def test_turn_2_is_built_from_turn_1s_reasoning_when_it_has_no_content(self):
        """A model that always reasons and spends turn 1's budget on reasoning:
        the non-streamed reply's reasoning is turn 2's history."""
        client = FakeClient()
        reply = client.chat

        def reasoning_only(model, messages, **kw):
            result = reply(model, messages, **kw)
            if messages[-1]["content"] == chat.TURNS[0]:
                result.content, result.finish_reason = "", "length"
            return result

        client.chat = reasoning_only
        ctx, client = self.run_cases("nanbeige4.1:3b", client)
        self.assertEqual(self.outcomes(ctx), [("answer", PASS), ("stream-two-turns", PASS)])
        self.assertEqual(client.messages[2][1], {"role": "assistant", "content": "Let me think."})

    def test_a_single_turn_model_gets_the_usage_checks(self):
        """It stops after turn 1, which is now the only non-streamed request it gets."""
        ctx, client = self.run_cases("flash:1b")
        result = self.result(ctx, "stream-two-turns")
        self.assertEqual((result.status, result.detail),
                         (SKIP, "turn 1 passed; turn 2 not sent to a single-turn model"))
        self.assertEqual(client.requests, [(True, chat.ANSWER_TOKENS), (False, chat.TURN_TOKENS)])
        ctx, client = self.run_cases("flash:1b", FakeClient(usage={"prompt_tokens": 10, "completion_tokens": 5,
                                                                   "total_tokens": 0}))
        result = self.result(ctx, "stream-two-turns")
        self.assertEqual((result.status, result.detail), (FAIL, "turn 1: usage.total_tokens 0 != 10 + 5"))

    def test_a_translators_turn_1_is_the_translation_the_non_stream_case_sent(self):
        ctx, client = self.run_cases("hy-mt2-flash:1.8b")
        self.assertEqual(self.outcomes(ctx), [("answer", PASS), ("stream-two-turns", SKIP)])
        prompt = chat._translate_prompt("hy-mt2-flash:1.8b", chat.TRANSLATE_TEXT)
        self.assertEqual(chat.TRANSLATE_TURNS[0], chat.TRANSLATE_TEXT)
        self.assertEqual(client.asked[1], (prompt, None, 1))
        self.assertEqual(client.requests[1], (False, chat.TURN_TOKENS))

    # -- vision after vision-stale ---------------------------------------------

    TEXT = [("answer", PASS), ("stream-two-turns", PASS)]
    # vision-stale's four requests: turn 1, resent with blue, turn 1 again, the control.
    STALE = [(chat.LOOK_PROMPT, "red", 1), (chat.COLOR_PROMPT, "blue", 3),
             (chat.LOOK_PROMPT, "red", 1), (chat.COLOR_PROMPT, "red", 3)]
    VISION = [(chat.COLOR_PROMPT, "red", 1), (chat.COLOR_PROMPT, "blue", 1)]
    PHOTO = [(chat.PHOTO_PROMPT, "photo", 1)]

    def test_vision_is_skipped_after_a_passing_vision_stale(self):
        """The control's cached tokens cover the prompt of `again`, the red
        square sent alone, so its red came from that square as vision sends it."""
        ctx, client = self.run_cases("gemma3:4b")
        self.assertEqual(self.outcomes(ctx), self.TEXT + [("vision-stale", PASS), ("vision", SKIP),
                                                          ("vision-photo", PASS)])
        self.assertIn("vision-stale saw the model name blue and red", self.result(ctx, "vision").detail)
        self.assertEqual(client.asked[3:], self.STALE + self.PHOTO)
        self.assertEqual(len(client.requests), 3 + 4 + 1)
        self.assertEqual(self.result(ctx, "vision-stale").data["control"]["cached_tokens"], 10)

    def test_vision_runs_when_the_controls_red_is_not_from_the_cache_of_the_square_sent_alone(self):
        """vision-stale named both colours, but the control missed the cache
        (a warning: four models did in every job that ran them in the
        2026-12-18 nightly), reused only part of the prompt of `again`, or
        followed a resend that reported cached tokens over the replaced image
        (a warning that leaves the count no proof of reuse)."""

        def resend_reports_cached(client: FakeClient) -> FakeClient:
            reply = client.chat

            def resend_cached(model, messages, **kw):
                result = reply(model, messages, **kw)
                if client.asked[-1] == (chat.COLOR_PROMPT, "blue", 3):
                    result.usage = dict(result.usage, prompt_tokens_details={"cached_tokens": 30})
                return result

            client.chat = resend_cached
            return client

        for why, client, status, detail in (
            ("control missed", FakeClient(cached=False), WARN, "control reported cached_tokens=None"),
            ("part reused", FakeClient(cached=4), PASS, ""),
            ("resend reported cached", resend_reports_cached(FakeClient()), WARN,
             "resent with blue reported cached_tokens=30"),
        ):
            with self.subTest(why):
                ctx, client = self.run_cases("gemma3:4b", client)
                stale = self.result(ctx, "vision-stale")
                self.assertEqual(stale.status, status)
                self.assertIn(detail, stale.detail)
                self.assertEqual(self.outcomes(ctx)[-2:], [("vision", PASS), ("vision-photo", PASS)])
                self.assertEqual(client.asked[3:], self.STALE + self.VISION + self.PHOTO)

    def test_vision_runs_after_a_failing_vision_stale(self):
        """A stale engine answers the resent conversation from turn 1's red square."""
        ctx, client = self.run_cases("gemma3:4b", FakeClient(stale=True))
        self.assertEqual(self.outcomes(ctx), self.TEXT + [("vision-stale", FAIL), ("vision", PASS),
                                                          ("vision-photo", PASS)])
        self.assertIn("stale red image state reused", self.result(ctx, "vision-stale").detail)
        self.assertEqual(client.asked[3:], self.STALE[:2] + self.VISION + self.PHOTO)

    def test_vision_runs_after_a_known_failing_vision_stale(self):
        """The report shows the known failure as a warning; vision still runs."""
        known = [{"suite": "chat", "case": "vision-stale", "models": ["gemma3:4b"], "owner": "someone",
                  "issue": "https://github.com/ROCm/FastFlowLM/issues/1", "expires": "2099-12-31",
                  "why": "a stale image"}]
        ctx, client = self.run_cases("gemma3:4b", FakeClient(stale=True), known)
        self.assertEqual(self.outcomes(ctx), self.TEXT + [("vision-stale", WARN), ("vision", PASS),
                                                          ("vision-photo", PASS)])
        self.assertIn("known failure", self.result(ctx, "vision-stale").detail)
        self.assertEqual(client.asked[3:], self.STALE[:2] + self.VISION + self.PHOTO)

    def test_vision_runs_after_a_skipped_vision_stale(self):
        for model_id, client, why, asked in (
            ("gemma3:4b", FakeClient(look="OK, a red square."), "turn 1 named a colour", self.STALE[:1]),
            ("qwen3vl-flash:4b", FakeClient(), "single-turn model", []),
            ("nanbeige-vl:3b", FakeClient(look=""), "turn 1 had only reasoning", self.STALE[:1]),
        ):
            with self.subTest(model=model_id, why=why):
                ctx, client = self.run_cases(model_id, client)
                stale = self.result(ctx, "vision-stale")
                self.assertEqual(stale.status, SKIP)
                self.assertIn(why, stale.detail)
                self.assertEqual(self.outcomes(ctx)[-2:], [("vision", PASS), ("vision-photo", PASS)])
                text = 2 if model_id == "qwen3vl-flash:4b" else 3
                self.assertEqual(client.asked[text:], asked + self.VISION + self.PHOTO)

    def test_a_translator_skips_both_colour_cases(self):
        ctx, client = self.run_cases("translategemma:4b")
        self.assertEqual(self.outcomes(ctx), self.TEXT + [("vision-stale", SKIP), ("vision", SKIP),
                                                          ("vision-photo", PASS)])
        for case in ("vision-stale", "vision"):
            self.assertEqual(self.result(ctx, case).detail,
                             "translation model: does not answer questions about images")
        self.assertEqual(client.asked[3:], self.PHOTO)

    def test_a_crash_under_vision_stale_ends_the_models_cases(self):
        """The crashed() guards stay: no vision, no photo after a restart."""
        ctx, client = self.run_cases("gemma3:4b", FakeClient(crash_at=4))
        self.assertEqual(self.outcomes(ctx), self.TEXT + [("vision-stale", FAIL), ("server-crash", FAIL)])
        self.assertEqual(client.asked[3:], self.STALE[:1])


class NonStreamedReply(unittest.TestCase):
    def test_it_has_the_fields_stream_two_turns_reads(self):
        """client.chat folds a non-streamed reply into the same ChatResult as
        a stream: turn 2's history (content, else reasoning) and the usage
        checks read the same fields from turn 1 either way."""
        usage = {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        body = {"choices": [{"message": {"role": "assistant", "content": "Red.", "reasoning_content": "Hmm."},
                             "finish_reason": "stop"}], "usage": usage}
        chunks = [{"choices": [{"delta": {"reasoning_content": "Hmm."}}]},
                  {"choices": [{"delta": {"content": "Red."}}]},
                  {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": usage}]
        client = Client("http://127.0.0.1:9")
        with mock.patch.object(Client, "post_json", return_value=body) as post, \
                mock.patch.object(Client, "stream_events", return_value=iter(chunks)):
            plain = client.chat("m", [{"role": "user", "content": "hi"}], stream=False)
            streamed = client.chat("m", [{"role": "user", "content": "hi"}], stream=True)
        self.assertFalse(post.call_args.args[1]["stream"])
        for name in ("content", "reasoning", "finish_reason", "usage", "cached_tokens"):
            self.assertEqual(getattr(plain, name), getattr(streamed, name), name)


class Qwen4PersistBudget(unittest.TestCase):
    """Regression coverage for #1449 / #1798: chat.run launches a dedicated
    Q4M_PERSIST_MAX_MS=1 server for qwen4_moe_npu tags (preferring dflash2)
    and checks greedy equivalence against the default-budget answer."""

    def _run(self, models, *, budget_reply="Paris.", backend=""):
        catalog = {
            "qwen4:35b-a3b": Model(id="qwen4:35b-a3b", family="qwen4", size=35e9),
            "qwen4-dflash2:35b-a3b": Model(id="qwen4-dflash2:35b-a3b", family="qwen4-dflash2", size=35e9),
            "qwen4:4b": Model(id="qwen4:4b", family="qwen4", size=4e9),
            "qwen3:0.6b": Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        }
        plan = SimpleNamespace(
            catalog=catalog,
            touched_families=set(),
            required=set(),
            backend=backend,
            chat=lambda: list(models),
            model=lambda m: catalog[m],
        )
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Context(flm_bin="flm", label="t", tier="pr", plan=plan,
                          out_dir=Path(tmp), request_timeout=1)
            launched: list[tuple[str, dict]] = []

            class _BudgetClient(FakeClient):
                def chat(self, model, messages, *, stream=True, **extra):
                    res = super().chat(model, messages, stream=stream, **extra)
                    return ChatResult(content=budget_reply, reasoning=res.reasoning,
                                      finish_reason=res.finish_reason, usage=res.usage)

            @contextlib.contextmanager
            def fake_server(name, args=None, *, env=None, **_kw):
                launched.append((name, dict(env or {})))
                client = _BudgetClient() if name == "qwen4-persist-budget" else FakeClient()
                srv = FakeServer(client)
                srv.client.get_json = lambda _p: {"models": [{"name": models[0]}]}
                def _post_json(_p, body):
                    from npu_test.client import HttpError
                    tag = body["model"]
                    if tag == "no-such-model:missing":
                        raise HttpError(404, '{"error": {"param": "model", "message": "does not exist"}}')
                    raise HttpError(400, '{"error": {"param": "model", "message": "embedding model"}}')
                srv.client.post_json = _post_json
                yield srv

            ctx.server = fake_server
            with contextlib.redirect_stdout(io.StringIO()):
                chat.run(ctx)
        return ctx, launched

    def test_prefers_dflash2_and_passes_env(self):
        ctx, launched = self._run(["qwen4:35b-a3b", "qwen4-dflash2:35b-a3b"])
        self.assertIn(("qwen4-persist-budget", {"Q4M_PERSIST_MAX_MS": "1"}), launched)
        res = [r for r in ctx.results if r.case == "qwen4-persist-budget"]
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].model, "qwen4-dflash2:35b-a3b")
        self.assertEqual(res[0].status, PASS)

    def test_fails_when_budget_output_diverges_from_baseline(self):
        ctx, _ = self._run(["qwen4-dflash2:35b-a3b"], budget_reply="Paris, France.")
        res = [r for r in ctx.results if r.case == "qwen4-persist-budget"]
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].status, FAIL)
        self.assertIn("diverged from default", res[0].detail)

    def test_skips_dense_qwen4_and_gpu_backend(self):
        _, launched_dense = self._run(["qwen4:4b", "qwen3:0.6b"])
        self.assertEqual([n for n, _ in launched_dense], ["chat"])
        _, launched_gpu = self._run(["qwen4-dflash2:35b-a3b"], backend="oga-hipep")
        self.assertEqual([n for n, _ in launched_gpu], ["chat"])


if __name__ == "__main__":
    unittest.main()
