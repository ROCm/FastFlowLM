"""The reranking models through /v1/rerank.

Each model is served alone (`flm serve <tag>`, the only way a reranking model
is served) and src/test/openai_api_test/test_rerank.py runs against it: the
reply shape, top_n, return_documents, the route aliases, scores that do not
depend on the other documents, a relevant document above unrelated ones, and
HTTP 400 for bad input and for chat on the model. Every line that script
prints becomes a case, as in the api suite. No catalog model of a reranking
family means nothing to run.
"""

from __future__ import annotations

from . import api
from ..harness import FAIL, PASS, Result, ServerGone, expect

NAME = "rerank"
DESCRIPTION = "/v1/rerank: test_rerank.py against each reranking model served alone"

# test_rerank.py takes about 2 minutes on an 8B model, most of it the long mixed-document case.
RUN_TIMEOUT = 30 * 60


def run(ctx) -> None:
    models = ctx.plan.suite(NAME)
    if not models:
        return
    script = ctx.repo_root / "src" / "test" / "openai_api_test" / "test_rerank.py"
    with ctx.case(NAME, "script-present", tier="core", scope="once",
                  os_reviewed="checks the checkout holds the script") as case:
        case.gate()
        expect(script.is_file(), f"missing: {script}")
    if case.status != PASS:
        ctx.not_attempted(NAME, models, "test_rerank.py missing")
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
    # Loading gets its own case, so a model that cannot load is one failure,
    # not a failed script.
    with ctx.case(NAME, "load", model, server, tier="core") as case:
        server.client.post_json("/v1/rerank", {"model": model, "query": "Hi", "documents": ["Hello"]})
    if case.status != PASS:
        return
    with ctx.case(NAME, "test_rerank", model, server, tier="core") as case:
        parser = api.RunAllParser(ctx, model, server, suite=NAME)
        args = [model, "--endpoint", server.base_url, "--timeout", str(ctx.request_timeout)]
        out = api.run_script(ctx, script, args, model, RUN_TIMEOUT, on_line=parser.feed, suite=NAME)
        case.data.update(out.data())
        parser.flush()
        expect(server.alive(), f"flm serve exited during {script.name}, after "
                               f"{parser.last_case or 'no case'}")
        parser.check(out)
        expect(parser.counts[PASS] > 0, f"{script.name} passed no case: is {model} listed "
                                        "with the rerank capability?")
