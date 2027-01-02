"""The embedding model through /v1/embeddings.

Well-formed vectors are not enough: a model whose vectors carry no meaning
passes the shape checks, so the similarity case asserts that a paraphrase
outscores an unrelated sentence. Requests select the embedding model by its
catalog tag.
"""

from __future__ import annotations

import base64
import math
import struct

from ..client import HttpError
from ..harness import FAIL, Result, ServerGone, expect

NAME = "embedding"
DESCRIPTION = "/v1/embeddings: shape, batching, determinism and semantic similarity"

SINGLE_INPUT = "Hi, everyone!"

BATCH_INPUTS = [
    "The NPU accelerates matrix multiplication.",
    "Quantized weights reduce memory bandwidth.",
    "She poured the tea into a chipped porcelain cup.",
]

# (anchor, paraphrase, unrelated)
SIMILARITY_TRIPLE = (
    "A man is playing a guitar on the street.",
    "A busker performs guitar music on the sidewalk.",
    "The quarterly earnings report exceeded analyst expectations.",
)
# A working embed-gemma model scores the triple at about 0.76 (paraphrase) and
# 0.01 (unrelated). The mismatched mm.xclbin of #932 scored 0.85 and 0.72: still
# a 0.13 margin, so the margin alone must be wide and the unrelated pair must
# also be near orthogonal. embed-gemma2 scores 0.90 and 0.53, as its BF16
# reference does: its vectors share a wider common direction, so its unrelated
# bound is higher and the margin does the rest.
MIN_SIMILARITY_MARGIN = 0.3
MAX_UNRELATED_SIMILARITY = {
    "embed-gemma": 0.3,
    "embed-gemma2": 0.6,
    "bge-small": 0.45,
    "bge-base": 0.45,
    "all-minilm": 0.45,
}
# The same text through the same weights; anything below this is not noise.
MIN_DETERMINISTIC_COSINE = 0.999


def cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed(server, model: str, text_or_list) -> list[list[float]]:
    """The vectors of one request, checked for shape, in the server's order."""
    body = server.client.post_json("/v1/embeddings", {"model": model, "input": text_or_list})
    data = body.get("data") if isinstance(body, dict) else None
    expect(isinstance(data, list) and data, f"no embedding data in reply: {str(body)[:200]}")
    vectors = []
    for i, item in enumerate(data):
        vector = item.get("embedding")
        expect(isinstance(vector, list) and vector, f"data[{i}] has no embedding vector")
        expect(all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector),
               f"data[{i}] has a non-finite or non-numeric value")
        expect(item.get("index") == i, f"data[{i}] has index {item.get('index')!r}")
        vectors.append(vector)
    return vectors


def run(ctx) -> None:
    models = ctx.plan.suite(NAME)
    if not models:
        return
    with ctx.server("embedding-disabled", ["-e", "0"]) as server:
        with ctx.case(NAME, "disabled", models[0], server, tier="variant") as case:
            case.gate()
            try:
                embed(server, models[0], SINGLE_INPUT)
            except HttpError as error:
                expect(error.status == 400, f"expected 400, got {error.status}")
            else:
                raise AssertionError("embeddings accepted without opt-in")
    with ctx.server(NAME, ["-e", "1"]) as server:
        for done, model in enumerate(models):
            try:
                check(ctx, server, model)
            except ServerGone as exc:
                ctx.record(Result(NAME, "server-gone", FAIL, model, str(exc)))
                ctx.not_attempted(NAME, models[done + 1:], str(exc))
                return

    for model in models:
        with ctx.server("embedding-primary", [model]) as server:
            with ctx.case(NAME, "primary-model", model, server, tier="variant") as case:
                case.gate()
                expect(len(embed(server, model, SINGLE_INPUT)) == 1,
                       "standalone embedding server did not return one vector")


def check(ctx, server, model: str) -> None:
    with ctx.case(NAME, "base64", model, server, tier="variant") as case:
        case.gate()
        check_wire_encoding(server, model)
    with ctx.case(NAME, "invalid-input", model, server, tier="variant") as case:
        case.gate()
        for value in ("", ["valid", ""], [], [123]):
            try:
                server.client.post_json("/v1/embeddings", {"model": model, "input": value})
            except HttpError as exc:
                expect(exc.status == 400, f"invalid input: HTTP {exc.status}")
            else:
                raise AssertionError("accepted an empty string, empty batch, or token array")
    if model == "embed-gemma:300m":
        with ctx.case(NAME, "length-policy", model, server, tier="variant") as case:
            case.gate()
            check_length_policy(server, model)
        with ctx.case(NAME, "dimensions", model, server, tier="variant") as case:
            case.gate()
            req = {"model": model, "input": SINGLE_INPUT}
            native = embed(server, model, SINGLE_INPUT)[0]
            expect(len(native) == 768, "wrong native dimension")
            for dim in (128, 256, 512):
                result = server.client.post_json("/v1/embeddings", {**req, "dimensions": dim})
                v = result["data"][0]["embedding"]
                norm = math.sqrt(sum(x*x for x in native[:dim]))
                expect(len(v) == dim and all(abs(a - b / norm) < 1e-5 for a, b in zip(v, native)),
                       f"{dim}-dimensional vector is not the normalized native prefix")
    with ctx.case(NAME, "single", model, server, tier="variant") as case:
        case.gate()
        vectors = embed(server, model, SINGLE_INPUT)
        expect(len(vectors) == 1, f"expected 1 vector, got {len(vectors)}")
        vector = vectors[0]
        norm = math.sqrt(sum(x * x for x in vector))
        expect(norm > 0.0, "zero vector")
        case.data.update(dim=len(vector), norm=round(norm, 4))

    with ctx.case(NAME, "batch", model, server, tier="variant") as case:
        case.gate()
        vectors = embed(server, model, BATCH_INPUTS)
        expect(len(vectors) == len(BATCH_INPUTS),
               f"expected {len(BATCH_INPUTS)} vectors, got {len(vectors)}")
        dims = sorted({len(v) for v in vectors})
        expect(len(dims) == 1, f"inconsistent dimensions across batch: {dims}")
        case.data["dim"] = dims[0]

    with ctx.case(NAME, "similarity", model, server, tier="core") as case:
        vectors = embed(server, model, list(SIMILARITY_TRIPLE))
        expect(len(vectors) == 3, f"expected 3 vectors, got {len(vectors)}")
        near = cosine(vectors[0], vectors[1])
        far = cosine(vectors[0], vectors[2])
        case.data.update(paraphrase=round(near, 4), unrelated=round(far, 4))
        expect(near - far >= MIN_SIMILARITY_MARGIN,
               f"paraphrase {near:.4f} vs unrelated {far:.4f}: margin "
               f"{near - far:.4f} below {MIN_SIMILARITY_MARGIN}")
        bound = MAX_UNRELATED_SIMILARITY.get(model.split(":")[0], 0.3)
        expect(far <= bound, f"unrelated sentence scored {far:.4f}, above {bound}")

    with ctx.case(NAME, "deterministic", model, server, tier="core") as case:
        first = embed(server, model, SINGLE_INPUT)[0]
        second = embed(server, model, SINGLE_INPUT)[0]
        expect(len(first) == len(second),
               f"dimensions differ between runs: {len(first)} vs {len(second)}")
        similarity = cosine(first, second)
        case.data["cosine"] = round(similarity, 6)
        expect(similarity > MIN_DETERMINISTIC_COSINE,
               f"same input twice gave cosine {similarity:.6f}")


def check_wire_encoding(server, model: str) -> None:
    req = {"model": model, "input": BATCH_INPUTS}
    floats = server.client.post_json("/v1/embeddings", {**req, "encoding_format": "float"})
    encoded = server.client.post_json("/v1/embeddings", {**req, "encoding_format": "base64"})
    expect(len(floats["data"]) == len(encoded["data"]) == len(BATCH_INPUTS), "wrong batch size")
    expect(floats["usage"] == encoded["usage"], "encoding changed usage")
    for i, (src, dest) in enumerate(zip(floats["data"], encoded["data"])):
        expect(src["index"] == dest["index"] == i, "encoding changed the item order")
        data = dest["embedding"]
        expect(isinstance(data, str), f"data[{i}].embedding is not a base64 string")
        values = src["embedding"]
        expect(base64.b64decode(data, validate=True) == struct.pack(f"<{len(values)}f", *values),
               f"data[{i}].embedding does not encode the float32 vector")


def check_length_policy(server, model: str) -> None:
    # Counts from the original EmbeddingGemma package, including query prefix and BOS/EOS.
    for text, count in (("hello", 10), ("<bos>x<eos>", 13)):
        for route in ("/v1/embeddings", "/api/embeddings"):
            result = server.client.post_json(route, {"model": model, "input": text})
            expect(result["usage"]["prompt_tokens"] == count, "EmbeddingGemma token boundaries changed")
    req = {"model": model, "input": " token" * 2300}
    for body in (req, {**req, "input": ["short", req["input"]]}):
        try:
            server.client.post_json("/v1/embeddings", body)
        except HttpError as exc:
            expect(exc.status == 400, f"overlong input: HTTP {exc.status}")
        else:
            raise AssertionError("OpenAI route silently truncated the input")
    legacy = server.client.post_json("/api/embeddings", {**req, "encoding_format": "base64"})
    expect(isinstance(legacy["data"][0]["embedding"], list), "legacy output changed")
    expect(legacy["usage"]["prompt_tokens"] == 2048, "legacy truncation changed")
