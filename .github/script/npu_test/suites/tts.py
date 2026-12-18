# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The text-to-speech models through /v1/audio/speech.

Each model is served alone (`flm serve <tag>`) and src/test/openai_api_test/test_tts.py runs against it: a WAV
of speech, the same seed giving the same bytes, pcm and SSE giving the same samples, HTTP 400 for bad fields and
for chat on the model; a voice-clone model checks only its HTTP 400 until voice cloning lands. Every line that
script prints becomes a case, as in the api suite. No catalog model of a text-to-speech family means nothing to run.
"""

from __future__ import annotations

from . import api
from ..harness import FAIL, PASS, Result, ServerGone, expect

NAME = "tts"
DESCRIPTION = "/v1/audio/speech: test_tts.py against each text-to-speech model served alone"

# test_tts.py makes about ten clips of at most 3.2 s each, about a minute; loading adds the first request's setup.
RUN_TIMEOUT = 20 * 60


def run(ctx) -> None:
    models = ctx.plan.suite(NAME)
    if not models:
        return
    script = ctx.repo_root / "src" / "test" / "openai_api_test" / "test_tts.py"
    with ctx.case(NAME, "script-present", tier="core", scope="once",
                  os_reviewed="checks the checkout holds the script") as case:
        case.gate()
        expect(script.is_file(), f"missing: {script}")
    if case.status != PASS:
        ctx.not_attempted(NAME, models, "test_tts.py missing")
        return
    for done, model in enumerate(models):
        try:
            with ctx.server(NAME, [model]) as server:
                check(ctx, server, model, script)
        except ServerGone as exc:
            ctx.record(Result(NAME, "server-gone", FAIL, model, str(exc)))
            ctx.not_attempted(NAME, models[done + 1:], str(exc))
            return


def check(ctx, server, model: str, script) -> None:
    with ctx.case(NAME, "test_tts", model, server, tier="core") as case:
        parser = api.RunAllParser(ctx, model, server, suite=NAME)
        args = [model, "--endpoint", server.base_url, "--timeout", str(ctx.request_timeout)]
        out = api.run_script(ctx, script, args, model, RUN_TIMEOUT, on_line=parser.feed, suite=NAME)
        case.data.update(out.data())
        parser.flush()
        expect(server.alive(), f"flm serve exited during {script.name}, after "
                               f"{parser.last_case or 'no case'}")
        parser.check(out)
        expect(parser.counts[PASS] > 0, f"{script.name} passed no case: is {model} listed "
                                        "with the tts capability?")
