"""Every chat model answers, streams, holds a second turn and, if it has a
vision encoder, sees.

Replaces the old per-model sweeps, which only checked that a reply arrived:
each check here has a known answer, so a model that loads but emits garbage
fails. One plain server serves the whole suite; the model switches with each
request, which also exercises unload/load between engines. Each case names
its tier (harness.Context.case): which pull request jobs run it, and which
only the nightly does.
"""

from __future__ import annotations

import base64
import importlib.util
import os
import tempfile
from pathlib import Path

from ..client import HttpError
from ..harness import PASS, ServerGone, expect, skip, warn
from ..server import ServerError

NAME = "chat"
DESCRIPTION = ("per-model answer, streaming, two turns (the first not streamed, with its usage), "
               "stale image cache, vision")

# Greedy, so the content checks see the model's single most likely answer.
# FLM keeps sampling and think settings on the loaded model between requests,
# so every request sends them rather than relying on what came before.
GREEDY = {"temperature": 0, "top_k": 1, "top_p": 1.0}

ANSWER_PROMPT = "What is the capital of France? Answer with one word."
ANSWER_WORD = "paris"

TURNS = ("Name one primary color. Answer in one short sentence.",
         "Now name a different primary color. Answer in one short sentence.")

# Translators answer every prompt with a translation, so they get one to do.
TRANSLATE_TEXT = "Thank you very much."
TRANSLATE_WORD = "merci"
TRANSLATE_TURNS = ("Thank you very much.", "Good night.")

COLOR_PROMPT = "What color is the square? Answer with one word."
COLOR_IMAGES = {"red": "vision/red_square.png", "blue": "vision/blue_square.png"}
# Turn 1 of vision-stale: a question whose answer cannot name the colour, so
# the echoed history does not give the later colour question away.
LOOK_PROMPT = "Look at this image. Reply with only the word OK."
PHOTO = "test_image1.jpg"
PHOTO_PROMPT = "Describe this image in one sentence."

# Token budgets. A model that always reasons spends hundreds of tokens before
# any content, so it gets a larger one; everything else stays short to keep
# the NPU runners free.
ANSWER_TOKENS = 64
TURN_TOKENS = 128
THINKING_TOKENS = 1024
# On the pr tier, the case that passes on reasoning alone, stream-two-turns,
# gives such a model less in both its turns (reasoning_only_tokens): it
# checks the non-streamed first turn and its usage, the streamed second turn
# and the cache between them, not the answer. The pr tier's own picks of
# these families, nanbeige4.1:3b and lfm2.5-tk:1.2b, used all 256 tokens
# (finish 'length') in every such request, so 64 checks the same things on
# them. nanbeige4.1:3b's first turn was still reasoning at the cap on both
# OSes, as was lfm2.5-tk:1.2b's on Linux. On Windows lfm2.5-tk:1.2b's ended
# its reasoning before the cap, so its second turn was built from content.
# At 64 it does not; the answer case, 432 tokens there, still crosses from
# reasoning to content. A model of a family the change touches, or one it
# adds, keeps 256: most of these models end their reasoning and answer
# within it. For a touched family PR_CHAT leaves out (qwen3-tk, deepseek-r1,
# gpt-oss, inkling-2, ...) the api suite adds no model on the pr tier, so
# turn 1 of stream-two-turns is its only non-streamed request there that
# ends on its own, and turn 2 its only second turn built from a real answer.
# The answer case keeps THINKING_TOKENS, since it needs the content after the
# reasoning; the full tier keeps it everywhere.
PR_REASONING_ONLY_TOKENS = 64
PR_TOUCHED_REASONING_ONLY_TOKENS = 256

# Families whose vision-photo case runs on the full tier, and on a pull
# request that touches them, only. Their large models take about 20 s per
# photo, and vision-stale (which tests their own image-hash code) still runs
# on every pull request, with vision after it when it cannot stand in for
# vision.
PR_NO_PHOTO_FAMILIES = {"qwen3.8-mtp", "qwen3.6-moe"}

# lfm2-trans is LFM2-2.6B-Transcript, a meeting-transcript summarizer with
# its own input format, not a translator; plan.Model.translation matches it
# by id prefix anyway. It gets the plain question, and a wrong answer is only
# a warning, since the question is outside what it was tuned for.
OFF_FORMAT_PREFIXES = ("lfm2-trans",)

# Families whose 35b-a3b MoE tags use the qwen4_moe_npu persistent pst_run path
# (verify8 + decode). Checked with Q4M_PERSIST_MAX_MS=1 to exercise mid-pass
# pst_end()/pst_start() transitions (#1449, #1798).
QWEN4_PERSIST_FAMILIES = frozenset({"qwen4", "qwen4-dflash2"})

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def run(ctx) -> None:
    models = ctx.plan.chat()
    if not models:
        return
    # The reject-model checks test the server's routing, not the loaded
    # engine: on the pr tier they run with the first text model and the first
    # vision model only (a run that takes the full tier's extras,
    # ctx.runs_full(), runs them with every model).
    rejected: set = set()
    answers: dict[str, str] = {}
    try:
        with ctx.server("chat") as server:
            for index, model_id in enumerate(models):
                try:
                    _model_cases(ctx, server, ctx.plan.model(model_id), rejected, answers)
                except ServerGone as exc:
                    ctx.not_attempted(NAME, models[index + 1:], str(exc))
                    raise
    except ServerError as exc:
        ctx.not_attempted(NAME, models, f"server did not start: {exc}")
        raise

    if "qwen3.5:4b" in models and not getattr(ctx.plan, "backend", ""):
        _switch_arrival_canary(ctx, ctx.plan.model("qwen3.5:4b"))
    if not getattr(ctx.plan, "backend", ""):
        qwen4_moe = [
            ctx.plan.model(m) for m in models
            if m.endswith(":35b-a3b") and ctx.plan.model(m).family in QWEN4_PERSIST_FAMILIES
        ]
        if qwen4_moe:
            # Prefer a dflash2 tag when present: it exercises both verify8 and decode pst_run paths.
            pick = next((m for m in qwen4_moe if "dflash2" in m.family), qwen4_moe[0])
            _qwen4_persist_budget(ctx, pick, answers.get(pick.id))


def _reject_non_generation_models(ctx, server, model_id) -> None:
    client = server.client
    for path, content in (
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}]}),
        ("/v1/completions", {"prompt": "hello"}),
        ("/api/chat", {"messages": [{"role": "user", "content": "hello"}]}),
        ("/api/generate", {"prompt": "hello"}),
    ):
        for tag, status, message in (
            ("embed-gemma:300m", 400, "embedding model"),
            ("Ollama/embed-gemma:300m", 400, "embedding model"),
            ("no-such-model:missing", 404, "does not exist"),
        ):
            with ctx.case(NAME, f"reject-model:{path}:{tag}", model_id, server,
                          tier="variant") as case:
                case.gate()
                before = client.get_json("/api/ps")["models"][0]["name"]
                for stream in (False, True):
                    try:
                        client.post_json(path, dict(content, model=tag, stream=stream))
                    except HttpError as error:
                        expect(error.status == status, f"expected HTTP {status}, got {error.status}")
                        body = error.json()["error"]
                        if path.startswith("/v1/"):
                            expect(body["param"] == "model", f"wrong error parameter: {body}")
                            body = body["message"]
                        expect(message in body, f"wrong model error: {body!r}")
                    else:
                        raise AssertionError(f"{path} accepted {tag}")
                    after = client.get_json("/api/ps")["models"][0]["name"]
                    expect(after == before, f"rejected tag unloaded {before!r}")


def reasoning_only_tokens(ctx, model) -> int:
    """The budget of a model that always reasons in the case that passes on
    reasoning alone (both turns of stream-two-turns): THINKING_TOKENS off the
    pr tier; on it PR_REASONING_ONLY_TOKENS, or PR_TOUCHED_REASONING_ONLY_TOKENS
    for a model the change adds or whose family it touches."""
    if ctx.tier != "pr":
        return THINKING_TOKENS
    if ctx.added(model.id) or model.family in ctx.plan.touched_families:
        return PR_TOUCHED_REASONING_ONLY_TOKENS
    return PR_REASONING_ONLY_TOKENS


def _model_cases(ctx, server, model, rejected: set, answers: dict[str, str] | None = None) -> None:
    client = server.client
    # A model that crashed the server once is likely to again; its remaining
    # cases are dropped to leave the restart budget for the other models.
    restarts = server.restarts

    def crashed():
        return server.restarts > restarts

    thinks = model.always_thinks
    translator = model.translation and not model.id.startswith(OFF_FORMAT_PREFIXES)

    reasoning_only = reasoning_only_tokens(ctx, model)

    def chat(messages, max_tokens, stream=True, thinking=THINKING_TOKENS):
        return client.chat(model.id, messages, stream=stream, think=False,
                           max_tokens=thinking if thinks else max_tokens, **GREEDY)

    def check_reply(reply, what):
        expect(reply.finish_reason, f"{what}: no finish_reason")
        if thinks:
            expect(reply.content.strip() or reply.reasoning.strip(),
                   f"{what}: no content or reasoning")
        else:
            expect(reply.content.strip(), f"{what}: empty content")

    with ctx.case(NAME, "answer", model.id, server, tier="core") as case:
        if translator:
            prompt, word = _translate_prompt(model.id, TRANSLATE_TEXT), TRANSLATE_WORD
        else:
            prompt, word = ANSWER_PROMPT, ANSWER_WORD
        reply = chat([{"role": "user", "content": prompt}], ANSWER_TOKENS)
        case.data.update(_timing(reply), content=reply.content[:200])
        if not reply.content.strip() and thinks and reply.finish_reason == "length":
            # Whether the reasoning fits the budget is the model's doing, not
            # the server's; a reasoning stream that ends cleanly with no
            # answer still fails below.
            warn(f"reasoning used all {THINKING_TOKENS} tokens before an answer")
        expect(reply.content.strip(), "empty content")
        if word not in reply.content.lower():
            message = f"expected {word!r} in {reply.content[:120]!r}"
            if model.id.startswith(OFF_FORMAT_PREFIXES):
                warn(message)
            raise AssertionError(message)
        if answers is not None:
            answers[model.id] = reply.content.strip()

    if crashed():
        return
    kind = "vision" if model.vlm else "text"
    if ctx.runs_full(NAME) or kind not in rejected:
        rejected.add(kind)
        _reject_non_generation_models(ctx, server, model.id)

    with ctx.case(NAME, "stream-two-turns", model.id, server, tier="core") as case:
        # Turn 1 is not streamed, so it is also the check of a non-streamed
        # reply and its usage, which a single-turn model (no turn 2) gets
        # too; turn 2 is streamed, as the answer case is. The case keeps the
        # name it had when both turns streamed: known failures, ci-alert
        # issues and the results' history are keyed on it.
        turns = ([_translate_prompt(model.id, t) for t in TRANSLATE_TURNS] if translator
                 else list(TURNS))
        messages = [{"role": "user", "content": turns[0]}]
        first = chat(messages, TURN_TOKENS, stream=False, thinking=reasoning_only)
        case.data["turn1"] = _timing(first)
        check_reply(first, "turn 1")
        usage = first.usage
        prompt_tokens, completion_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        expect(isinstance(prompt_tokens, int) and prompt_tokens > 0,
               f"turn 1: usage.prompt_tokens is {prompt_tokens!r}")
        expect(isinstance(completion_tokens, int) and completion_tokens > 0,
               f"turn 1: usage.completion_tokens is {completion_tokens!r}")
        expect(usage.get("total_tokens") == prompt_tokens + completion_tokens,
               f"turn 1: usage.total_tokens {usage.get('total_tokens')!r} != "
               f"{prompt_tokens} + {completion_tokens}")
        if model.single_turn:
            skip("turn 1 passed; turn 2 not sent to a single-turn model")
        messages += [{"role": "assistant", "content": first.content or first.reasoning[:500]},
                     {"role": "user", "content": turns[1]}]
        second = chat(messages, TURN_TOKENS, thinking=reasoning_only)
        case.data["turn2"] = _timing(second)
        check_reply(second, "turn 2")
        case.data["cached_tokens"] = second.cached_tokens
        if not second.cached_tokens:
            # Reusing the first turn's KV cache is an optimisation not every
            # engine implements, so its absence is worth seeing, not failing.
            # oga-hipep continues the turn it ran when the reply comes back
            # unchanged and has no reasoning, as it does here unless the model
            # always reasons.
            expect(model.backend != "oga-hipep" or thinks,
                   f"turn 2 reported cached_tokens={second.cached_tokens}")
            warn(f"turn 2 reported cached_tokens={second.cached_tokens}")

    if not model.vlm or crashed():
        return
    # vision-stale runs first, and stands in for vision (each square's
    # colour, the square sent alone) when it passes with the model naming
    # blue (the resend) and red (the control), the red from the cache of
    # `again`: the control's cached tokens cover that request's prompt, the
    # red square sent alone, so the answer came from the square prefilled as
    # vision sends it. vision runs when vision-stale failed (a known failure
    # too), skipped (a single-turn model, a turn 1 that named a colour or
    # gave only reasoning), or warned: a control that missed the cache
    # prefilled the square as the first of three messages, and a resend
    # whose cached tokens covered the replaced image leaves the count no
    # proof of reuse. A translator skips both.
    named = set()  # the colours vision-stale saw the model name
    reused = False  # whether the control's red came from the cache `again` left
    with ctx.case(NAME, "vision-stale", model.id, server, tier="core",
                  guards="#959: a cached image reused for another of the same size") as stale:
        # The red and blue squares are the same size, so they expand to the
        # same tokens: a cache that matches on tokens alone takes a resend
        # with turn 1's image swapped as a hit and answers from the old
        # image. The resend must extend the cached prompt (a strict token
        # prefix); an identical-length resend is the full-match path, which
        # re-prefills anyway and so would pass without the fix.
        if model.translation:
            skip("translation model: does not answer questions about images")
        if model.single_turn:
            skip("single-turn model: the server rejects assistant messages")
        red = _image_message(ctx.asset(COLOR_IMAGES["red"]), LOOK_PROMPT)
        blue = _image_message(ctx.asset(COLOR_IMAGES["blue"]), LOOK_PROMPT)
        first = chat([red], ANSWER_TOKENS)
        stale.data["turn1"] = _timing(first)
        check_reply(first, "turn 1")
        answer = first.content
        if not answer.strip():
            skip("turn 1 had only reasoning; no reply to echo as the assistant turn")
        if any(color in answer.lower() for color in COLOR_IMAGES):
            skip(f"turn 1 named a colour ({answer[:120]!r}), so the history gives the answer away")
        # Echo turn 1's reply verbatim so the cached history is a token prefix.
        tail = [{"role": "assistant", "content": answer},
                {"role": "user", "content": COLOR_PROMPT}]
        notes = []

        # Turn 1's image replaced by a different same-size one. A fixed
        # engine sees the image hashes differ and drops the cache from that
        # image on, so few or no cached tokens is the correct outcome here.
        resent = chat([blue] + tail, ANSWER_TOKENS)
        stale.data["resent"] = {**_timing(resent), "content": resent.content[:120],
                                "cached_tokens": resent.cached_tokens}
        expect(resent.content.strip(), "resent with blue: empty content")
        expect("blue" in resent.content.lower(),
               f"turn-1 image replaced by blue, answer was {resent.content[:120]!r}: "
               f"stale red image state reused")
        named.add("blue")
        if (resent.cached_tokens or 0) >= first.usage.get("prompt_tokens", 1 << 30):
            notes.append(f"resent with blue reported cached_tokens={resent.cached_tokens}, "
                         f"covering all of turn 1's prompt including the replaced image")

        # Control: the same conversation with the original image must still
        # see red, and should reuse the cache. Turn 1 is sent again first so
        # the cache holds red and the control extends it.
        again = chat([red], ANSWER_TOKENS)
        check_reply(again, "turn 1 again")
        control = chat([red] + tail, ANSWER_TOKENS)
        stale.data["control"] = {**_timing(control), "content": control.content[:120],
                                 "cached_tokens": control.cached_tokens}
        expect(control.content.strip(), "control with red: empty content")
        expect("red" in control.content.lower(),
               f"control with the original red image, answer was {control.content[:120]!r}")
        named.add("red")
        reused = (control.cached_tokens or 0) >= (again.usage.get("prompt_tokens") or 1 << 30)
        if not control.cached_tokens:
            # As in stream-two-turns: reuse is an optimisation, so a miss is
            # worth seeing, not failing.
            notes.append(f"control reported cached_tokens={control.cached_tokens}: "
                         f"the cache was not reused for an unchanged image")
        if notes:
            warn("; ".join(notes))

    if crashed():
        return
    with ctx.case(NAME, "vision", model.id, server, tier="core") as case:
        if model.translation:
            # A translator answers the question with its translation, so the
            # colour word is not a fair check; the photo case still runs.
            skip("translation model: does not answer questions about images")
        # A pass, not stale.ok: a warning does not stand in (see above), and
        # a known failure stays a failure here (Context.record makes only the
        # report's copy of it a warning).
        if stale.status == PASS and named == set(COLOR_IMAGES) and reused:
            skip("vision-stale saw the model name blue and red, red from the cache of the red "
                 "square sent alone; not asked again")
        for color, relative in COLOR_IMAGES.items():
            reply = chat([_image_message(ctx.asset(relative), COLOR_PROMPT)], ANSWER_TOKENS)
            case.data[color] = {**_timing(reply), "content": reply.content[:120]}
            expect(reply.content.strip(), f"{color} square: empty content")
            expect(color in reply.content.lower(),
                   f"{color} square: answer was {reply.content[:120]!r}")

    if crashed():
        return
    with ctx.case(NAME, "vision-photo", model.id, server, tier="variant") as case:
        case.gate()
        if (not ctx.runs_full(NAME) and model.family in PR_NO_PHOTO_FAMILIES
                and model.family not in ctx.plan.touched_families):
            skip("pr tier: the photo case of this family runs nightly (the colour cases ran)")
        reply = chat([_image_message(ctx.asset(PHOTO), PHOTO_PROMPT)], TURN_TOKENS)
        case.data.update(_timing(reply), content=reply.content[:200])
        check_reply(reply, "photo")


def _switch_arrival_canary(ctx, model) -> None:
    """Reorders qwen3_5_acc16s.switches so column 4 loads last (the order that
    reproduces #1787 on the first 1K+ token prompt when arrival polling is
    missing) and verifies a ~1.2K-token prefill + decode answers cleanly."""
    with ctx.case(
        NAME, "switch-arrival-order", model.id, tier="full",
        os_reviewed="reorders a .switches file into a temp dir and starts a temporary server with QWEN35_SWITCH_DIR",
        guards="control-packet switches wait for packet arrival before restoring routes (#1787)",
    ) as case:
        case.gate(changed=bool(getattr(ctx, "switch_arrival_canary", False)))
        repo_root = Path(__file__).resolve().parents[4]
        patcher = repo_root / "flm-dev-kit/aie2p-launchlib/launchlib/tools/patch_switches.py"
        if not patcher.is_file():
            skip(f"patch_switches.py not found at {patcher}")
        flm_dir = Path(ctx.flm_bin).resolve().parent
        xclbin_roots = [
            Path(os.environ["FLM_XCLBIN_PATH"]) if os.environ.get("FLM_XCLBIN_PATH") else None,
            flm_dir / "xclbins",
            flm_dir.parent / "xclbins",
            flm_dir.parent / "share" / "flm" / "xclbins",
            repo_root / "src/xclbins",
        ]
        sw_path = None
        for root in xclbin_roots:
            if not root:
                continue
            for fname in ("qwen3_5_acc16s.switches", "qwen3_5_acc16.switches"):
                cand = root / "Qwen3.5-4B-NPU2" / fname
                if cand.is_file():
                    sw_path = cand
                    break
            if sw_path is not None:
                break
        if sw_path is None:
            skip("Qwen3.5-4B-NPU2 .switches file not found beside package")
        spec = importlib.util.spec_from_file_location("_flm_patch_switches", patcher)
        assert spec and spec.loader
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        order = [0, 1, 2, 3, 5, 6, 7, 4]
        with tempfile.TemporaryDirectory(prefix="flm_sw_canary_") as tmpdir:
            _, sw = P.read(str(sw_path))
            out_dir = Path(tmpdir)
            lines = []
            for name, arg, txn, pkt, _ in sw:
                reordered = P.reorder(txn, arg, order)
                (out_dir / f"{name}.txn").write_bytes(reordered)
                (out_dir / f"{name}.pkt").write_bytes(pkt)
                lines.append(f"{name} packet_arg {arg}\n")
            (out_dir / "switches.txt").write_text("".join(lines), encoding="utf-8")
            prompt = (
                "Summarize the following text in one short sentence: "
                + ("The quick brown fox jumps over the lazy dog near the quiet river bank. " * 85)
            )
            with ctx.server("switch-arrival", env={"QWEN35_SWITCH_DIR": tmpdir}) as srv:
                reply = srv.client.chat(
                    model.id,
                    [{"role": "user", "content": prompt}],
                    stream=True,
                    max_tokens=64,
                    think=False,
                    **GREEDY,
                )
            case.data.update(_timing(reply), switches=sw_path.name, content=reply.content[:200])
            expect(reply.finish_reason, "switch-arrival-order: no finish_reason")
            text = (reply.content or reply.reasoning).strip()
            expect(text, "switch-arrival-order: empty reply")
            expect(not text.startswith("!!!!"), f"switch-arrival-order: NaN/token-0 output ({text[:60]!r})")


def _qwen4_persist_budget(ctx, model, baseline: str | None) -> None:
    """Forces mid-pass resident pst_run close+reopen (Q4M_PERSIST_MAX_MS=1)
    on qwen4_moe_npu (verify8 + decode) and verifies greedy output matches
    the default 500 ms budget (#1449, #1798)."""
    with ctx.case(
        NAME, "qwen4-persist-budget", model.id, tier="core",
        sensitive=("os", "runtime"),
        guards="mid-pass pst_end()/pst_start() close+reopen under Q4M_PERSIST_MAX_MS=1 (#1449)",
    ) as case:
        case.gate()
        max_tok = THINKING_TOKENS if model.always_thinks else ANSWER_TOKENS
        with ctx.server("qwen4-persist-budget", env={"Q4M_PERSIST_MAX_MS": "1"}) as srv:
            reply = srv.client.chat(
                model.id,
                [{"role": "user", "content": ANSWER_PROMPT}],
                stream=True,
                think=False,
                max_tokens=max_tok,
                **GREEDY,
            )
        case.data.update(_timing(reply), content=reply.content[:200], persist_max_ms=1)
        expect(reply.finish_reason, "qwen4-persist-budget: no finish_reason")
        expect(reply.content.strip(), "qwen4-persist-budget: empty content")
        expect(ANSWER_WORD in reply.content.lower(),
               f"qwen4-persist-budget: expected {ANSWER_WORD!r} in {reply.content[:120]!r}")
        if baseline is not None:
            expect(reply.content.strip() == baseline,
                   f"qwen4-persist-budget: Q4M_PERSIST_MAX_MS=1 diverged from default "
                   f"({reply.content.strip()[:120]!r} != {baseline[:120]!r})")


def _translate_prompt(model_id: str, text: str) -> str:
    """The prompt format each translator's model card documents."""
    if model_id.startswith("translategemma"):
        return ("You are a professional English (en) to French (fr) translator. Your goal "
                "is to accurately convey the meaning and nuances of the original English "
                "text while adhering to French grammar, vocabulary, and cultural "
                "sensitivities.\nProduce only the French translation, without any "
                "additional explanations or commentary. Please translate the following "
                f"English text into French:\n\n\n{text}")
    return f"Translate the following segment into French, without additional explanation.\n\n{text}"


def _image_message(path: Path, prompt: str) -> dict:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    url = f"data:{MIME.get(path.suffix.lower(), 'image/jpeg')};base64,{encoded}"
    return {"role": "user", "content": [{"type": "text", "text": prompt},
                                        {"type": "image_url", "image_url": {"url": url}}]}


def _timing(reply) -> dict:
    """The server's load/prefill/decode accounting for one request."""
    keys = ("prompt_tokens", "completion_tokens", "load_duration", "prefill_duration_ttft",
            "decoding_duration", "decoding_speed_tps")
    out = {k: reply.usage[k] for k in keys if isinstance(reply.usage.get(k), (int, float))}
    out["seconds"] = round(reply.seconds, 2)
    return out
