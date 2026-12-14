#!/usr/bin/env python3
"""`POST /v1/rerank` on a server started with a reranking model (`flm serve qwen3-reranker:8b`).

The request and reply follow the Jina / Cohere / llama.cpp shape: ``{model, query, documents,
top_n?, return_documents?, instruction?}`` in, ``{model, object: "list", results: [{index,
relevance_score, document?}], usage}`` out, results sorted by score. Checked here: the shape,
``top_n``, ``return_documents``, documents given as objects, the order and index of results, the
aliases ``/rerank``, ``/v1/reranking`` and ``/api/rerank``, scores that do not depend on the
other documents of a request or on their order (bit for bit), a relevant document scoring above
an unrelated one, HTTP 400 for malformed requests, and HTTP 400 for chat on the reranking model.

Every case skips when the served model is not listed with the ``rerank`` capability.

Usage::

    python3 test_rerank.py <model> [--endpoint URL] [-k NAME] [-v]
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import flm_api
from fixtures import user
from flm_api import Api, Response, Skip, case, expect

ALIASES = ("/rerank", "/v1/reranking", "/api/rerank")
QUERY = "What is the capital of China?"
BEIJING = "The capital of China is Beijing."
GRAVITY = ("Gravity is a force that attracts two bodies towards each other. It gives weight to physical "
           "objects and is responsible for the movement of planets around the sun.")
WALL = "The Great Wall of China is a series of fortifications built across the historical northern borders."
DOCUMENTS = [GRAVITY, BEIJING, WALL]


def base(api: Api) -> str:
    return api.url.removesuffix("/v1/chat/completions")


def post(api: Api, body: Any, path: str = "/v1/rerank") -> Response:
    req = urllib.request.Request(base(api) + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=api.timeout) as reply:
            return Response(reply.status, json.loads(reply.read().decode("utf-8")))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return Response(e.code, json.loads(raw))
        except json.JSONDecodeError:
            return Response(e.code, {"error": {"message": raw}})


def needs_reranker(api: Api) -> None:
    with urllib.request.urlopen(base(api) + "/v1/models", timeout=api.timeout) as reply:
        listing = json.load(reply).get("data", [])
    entry = next((m for m in listing if m.get("id") == api.model), None)
    if entry is None or "rerank" not in entry.get("capabilities", []):
        raise Skip(f"{api.model} is not a reranking model")


def rerank(api: Api, documents: list[Any], path: str = "/v1/rerank", **fields: Any) -> dict[str, Any]:
    needs_reranker(api)
    reply = post(api, {"model": api.model, "query": QUERY, "documents": documents, **fields}, path)
    expect(reply.status == 200, f"{path}: expected HTTP 200, got {reply.status}: {str(reply.body)[:300]}")
    return reply.body


def scores(body: dict[str, Any]) -> dict[int, float]:
    return {r["index"]: r["relevance_score"] for r in body["results"]}


@case(tier="core")
def reply_has_the_rerank_shape(api: Api) -> None:
    """object/model/results/usage; results sorted by score, each index once, no document by default."""
    body = rerank(api, DOCUMENTS)
    expect(body.get("object") == "list", f"object is not 'list': {body}")
    expect(body.get("model") == api.model, f"model is {body.get('model')!r}, expected {api.model!r}")
    results = body.get("results")
    expect(isinstance(results, list) and len(results) == len(DOCUMENTS), f"results: {results}")
    expect(sorted(r.get("index") for r in results) == list(range(len(DOCUMENTS))),
           f"every index once: {results}")
    for r in results:
        value = r.get("relevance_score")
        expect(isinstance(value, float) and 0.0 <= value <= 1.0, f"relevance_score {value!r}")
        expect("document" not in r, f"document returned without return_documents: {r}")
    values = [r["relevance_score"] for r in results]
    expect(values == sorted(values, reverse=True), f"results not sorted by score: {values}")
    usage = body.get("usage", {})
    expect(isinstance(usage.get("prompt_tokens"), int) and usage["prompt_tokens"] > 0
           and usage.get("total_tokens") == usage["prompt_tokens"], f"usage: {usage}")


@case(tier="core")
def a_relevant_document_scores_above_unrelated_ones(api: Api) -> None:
    """The Beijing sentence ranks first for 'capital of China', the gravity text last."""
    body = rerank(api, DOCUMENTS)
    by_index = scores(body)
    expect(body["results"][0]["index"] == 1, f"Beijing is not first: {body['results']}")
    expect(by_index[1] > 0.5 > by_index[0], f"scores {by_index}")


@case(tier="core")
def top_n_cuts_the_sorted_list(api: Api) -> None:
    """top_n keeps the best n; a top_n above the document count keeps them all."""
    full = rerank(api, DOCUMENTS)["results"]
    one = rerank(api, DOCUMENTS, top_n=1)["results"]
    expect(one == full[:1], f"top_n 1: {one}, full {full}")
    many = rerank(api, DOCUMENTS, top_n=10)["results"]
    expect(many == full, f"top_n 10: {many}, full {full}")


@case(tier="core")
def return_documents_and_object_documents(api: Api) -> None:
    """return_documents adds {"text"}; documents given as {"text": ...} score as the strings do."""
    plain = rerank(api, DOCUMENTS)
    returned = rerank(api, [{"text": d} for d in DOCUMENTS], return_documents=True)
    for r in returned["results"]:
        expect(r.get("document") == {"text": DOCUMENTS[r["index"]]}, f"document: {r}")
    expect(scores(returned) == scores(plain), f"objects {scores(returned)} vs strings {scores(plain)}")


@case(tier="core")
def scores_do_not_depend_on_the_other_documents(api: Api) -> None:
    """Each document alone, all in one request, reversed, and repeated: the same score, bit for bit."""
    together = scores(rerank(api, DOCUMENTS))
    again = scores(rerank(api, DOCUMENTS))
    expect(again == together, f"same request twice: {again} vs {together}")
    reverse = scores(rerank(api, DOCUMENTS[::-1]))
    n = len(DOCUMENTS)
    expect({n - 1 - i: v for i, v in reverse.items()} == together, f"reversed: {reverse} vs {together}")
    for i, document in enumerate(DOCUMENTS):
        alone = scores(rerank(api, [document]))[0]
        expect(alone == together[i], f"document {i}: alone {alone!r}, in the request {together[i]!r}")


@case(tier="core")
def aliases_answer_like_v1_rerank(api: Api) -> None:
    """/rerank, /v1/reranking and /api/rerank give the /v1/rerank reply."""
    reference = rerank(api, DOCUMENTS)
    for path in ALIASES:
        expect(rerank(api, DOCUMENTS, path=path) == reference, f"{path} differs from /v1/rerank")


@case(tier="core")
def instruction_reaches_the_prompt(api: Api) -> None:
    """A custom instruction is accepted and changes the prompt tokens."""
    default = rerank(api, [BEIJING])["usage"]["prompt_tokens"]
    custom = rerank(api, [BEIJING], instruction="Judge whether the passage names a city.")["usage"]["prompt_tokens"]
    expect(custom != default, f"prompt_tokens {custom} with a custom instruction, {default} without")


@case(tier="core")
def malformed_requests_get_400(api: Api) -> None:
    """Missing or mistyped fields, an empty batch and a non-reranking model get HTTP 400."""
    needs_reranker(api)
    good = {"model": api.model, "query": QUERY, "documents": DOCUMENTS}
    bad = {
        "no query": {k: v for k, v in good.items() if k != "query"},
        "query not text": dict(good, query=3),
        "no documents": {k: v for k, v in good.items() if k != "documents"},
        "documents not a list": dict(good, documents="text"),
        "empty documents": dict(good, documents=[]),
        "document not text": dict(good, documents=["a", 2]),
        "object without text": dict(good, documents=[{"title": "t"}]),
        "top_n 0": dict(good, top_n=0),
        "top_n negative": dict(good, top_n=-2),
        "return_documents not bool": dict(good, return_documents="yes"),
        "model not text": dict(good, model=7),
        "unknown model": dict(good, model="no-such-model:1b"),
        "chat model": dict(good, model="llama3.2:1b"),
    }
    for name, body in bad.items():
        reply = post(api, body)
        expect(reply.status == 400, f"{name}: expected HTTP 400, got {reply.status}: {str(reply.body)[:200]}")
        expect(isinstance(reply.body.get("error"), dict) and reply.body["error"].get("message"),
               f"{name}: no error message: {reply.body}")
    expect(post(api, good).status == 200, "the server stopped serving after the malformed requests")


@case(tier="core")
def chat_on_the_reranking_model_gets_400(api: Api) -> None:
    """Chat and text completions name the model a reranking model."""
    needs_reranker(api)
    for url in (api.url, api.completions_url()):
        body = api.body(user("Hello"), max_tokens=8)
        if url != api.url:
            body = {"model": api.model, "prompt": "Hello", "max_tokens": 8}
        reply = api.post(body, url)
        expect(reply.status == 400, f"{url}: expected HTTP 400, got {reply.status}: {str(reply.body)[:200]}")
        expect("reranking model" in reply.error_message(), f"{url}: {reply.error_message()}")


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
