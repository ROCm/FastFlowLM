#!/usr/bin/env python3
"""Inspect model availability, prompt diagnostics and Text Completion input."""
import os
from urllib.parse import quote

import flm_api
from flm_api import Api, Skip, case, expect
from test_http_safety import call

OS_REVIEWED = ("every request goes through test_http_safety.call (http.client), which only reads "
               "status, headers and body; model discovery and selection are OS-neutral host code")


@case(tier="core", scope="once", os_reviewed=OS_REVIEWED)
def discovery(api: Api):
    def get(path):
        status, _, body = call(api, "GET", path)
        expect(status == 200, f"{path}: {status} {str(body)[:180]}")
        return body

    catalog = get("/v1/models")["data"]
    expect(all(isinstance(r.get("installed"), bool) for r in catalog), "missing installed flag")
    installed = get("/v1/models?installed=true")["data"]
    expect([r["id"] for r in installed] == [r["id"] for r in catalog if r["installed"]],
           "filter and item flags disagree")
    status, _, body = call(api, "GET", "/v1/models?installed=maybe")
    expect(status == 400 and body["error"]["param"] == "installed", str(body))
    row = catalog[0]
    detail = get("/v1/models/" + quote(row["id"], safe=""))
    expect({k: v for k, v in detail.items() if k != "created"} ==
           {k: v for k, v in row.items() if k != "created"}, "detail differs from list")
    family = row["id"].split(":", 1)[0]
    expect(get("/v1/models/" + quote(family, safe=""))["id"].startswith(family + ":"),
           "family alias does not resolve to a catalog ID")
    status, _, body = call(api, "GET", "/v1/models/no-such-wp11-model")
    expect(status == 404 and body["error"]["param"] == "model", str(body))


@case(tier="variant", os_reviewed=OS_REVIEWED)
def passive_model_selection(api: Api):
    status, _, body = call(api, "POST", "/tokenize", {"model": "no-such-wp11-model", "content": "hi"})
    expect(status == 404 and body["error"]["param"] == "model", str(body))
    status, _, health = call(api, "GET", "/health")
    if os.getenv("FLM_TEST_NO_ENGINE") == "1":
        expect(status == 200 and health == {"status": "ok", "model": None}, str(health))
        status, _, body = call(api, "POST", "/tokenize", {"content": "hi"})
        expect(status == 503 and body["error"]["code"] == 503, str(body))
        status, _, models = call(api, "GET", "/v1/models")
        expect(status == 200 and models["data"], str(models))
        status, _, body = call(api, "POST", "/tokenize", {"model": models["data"][0]["id"], "content": "hi"})
        expect(status == 409 and body["error"]["param"] == "model", str(body))
        return
    status_ps, _, resident = call(api, "GET", "/api/ps")
    expect(status_ps == 200, str(resident))
    loaded = {r["model"] for r in resident["models"] if r["model"] != "model-faker"}
    # Two chat models can be resident (one per device); /health names the most recently used one.
    expect(status == 200 and health.get("status") == "ok" and set(health) == {"status", "model"}
           and (health["model"] in loaded if loaded else health["model"] is None), str(health))
    if not loaded:
        status, _, body = call(api, "POST", "/tokenize", {"content": "hi"})
        expect(status == 503 and body["error"]["code"] == 503, str(body))
    status, _, body = call(api, "GET", "/v1/models")
    expect(status == 200, str(body))
    other = next(r["id"] for r in body["data"] if r["id"] not in loaded)
    status, _, body = call(api, "POST", "/tokenize", {"model": other, "content": "hi"})
    expect(status == 409 and body["error"]["param"] == "model", str(body))
    if api.model in loaded and api.model.startswith("qwen3.5:"):
        status, _, body = call(api, "POST", "/tokenize", {"model": api.model, "content": "hi"})
        expect(status == 501 and body["error"]["param"] == "model", str(body))


@case(tier="core", sensitive=("os",))
def resident_prompt(api: Api):
    if api.model not in ("qwen3:4b", "qwen3:0.6b") or os.getenv("FLM_TEST_NO_ENGINE") == "1":
        raise Skip("requires a loaded built-in Qwen3 frontend")
    status, _, body = call(api, "GET", "/health")
    expect(status == 200 and body == {"status": "ok", "model": api.model}, str(body))

    def post(path, **fields):
        status, _, body = call(api, "POST", path, {"model": api.model, **fields})
        expect(status == 200, f"{path}: {status} {body}")
        return body

    prompt = post("/apply-template", messages=[{"role": "user", "content": "Hello 世界!"}])["prompt"]
    expect("Hello 世界!" in prompt, prompt)
    nulls = post("/apply-template", messages=[{"role": "user", "content": "Hello 世界!"}],
                 tools=None, think=None, model=None)["prompt"]
    expect(nulls == prompt, "null options changed the prompt")
    detail_status, _, default = call(api, "GET", "/v1/models/qwen3")
    expect(detail_status == 200, str(default))
    alias_status, _, result = call(api, "POST", "/tokenize", {"model": "qwen3", "content": "hi"})
    if default["id"] == api.model:
        expect(alias_status == 200 and result == post("/tokenize", content="hi"), str(result))
    else:
        expect(alias_status == 409 and result["error"]["param"] == "model", str(result))
    if api.model == "qwen3:4b":
        # Observed at Qwen3::insert before prefix trimming on the shipped 4B tokenizer.
        expect(post("/tokenize", content=prompt)["tokens"] ==
               [151644, 8948, 198, 151645, 198, 151644, 872, 198, 9707, 220, 99489, 0, 151645, 198, 151644, 77091, 198],
               "preview differs from the chat input for this package")
        messages = [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hello"}]
        tool = {"type": "function", "function": {"name": "diagnostic_lookup",
                "parameters": {"type": "object", "properties": {}}}}
        shown = post("/apply-template", messages=messages, tools=[tool], think=False)["prompt"]
        hidden = post("/apply-template", messages=messages, tools=[tool], tool_choice="none")["prompt"]
        expect("diagnostic_lookup" in shown and "diagnostic_lookup" not in hidden, "tool visibility")
        expect("Be brief." in shown, "lost developer instruction")
    text = "Hello 世界! 🤗"
    tokens = post("/tokenize", content=text)["tokens"]
    expect(post("/tokenize", content=text, with_pieces=None, parse_special=None,
                add_special=None)["tokens"] == tokens, "null flags changed token IDs")
    pieces = post("/tokenize", content=text, with_pieces=True)["tokens"]
    expect(tokens and [p["id"] for p in pieces] == tokens, str(pieces))
    expect(post("/detokenize", tokens=tokens)["content"] == text, str(tokens))
    for fields, param in (({"tool_choice": "bad", "messages": [{"role": "user", "content": "hi"}]}, "tool_choice"),
                          ({"messages": [{"role": "user", "content": [{"type": 123, "text": "hi"}]}]}, "messages"),
                          ({"messages": [{"role": "user", "content": "hi", "images": ["unused"]}]}, "messages"),
                          ({"messages": [{"role": "assistant", "content": "hi", "tool_calls": 123}]}, "messages"),
                          ({"messages": [{"role": "assistant", "content": "hi", "tool_calls": [123]}]}, "messages"),
                          ({"messages": [{"role": "assistant", "content": "hi", "tool_calls": [{"function": 123}]}]}, "messages"),
                          ({"messages": [{"role": "assistant", "content": "hi", "tool_calls": [{"function": {"arguments": "{}"}}]}]}, "messages")):
        status, _, body = call(api, "POST", "/apply-template", fields)
        expect(status == 400 and body["error"]["param"] == param, str(body))
    for path, fields in (("/tokenize", {"parse_special": False, "content": "hello"}),
                         ("/tokenize", {"add_special": True, "content": "hello"}),
                         ("/detokenize", {"tokens": [-1]}),
                         ("/apply-template", {"messages": [{"role": "user", "content":
                             [{"type": "image_url", "image_url": {"url": "unused"}}]}]})):
        status, _, body = call(api, "POST", path, fields)
        expect(status == 400 and body["error"].get("param"), f"{status}: {body}")


@case(tier="core", guards="#1371",
      os_reviewed="ASCII prompts and token counts from the API are independent of OS transport details")
def text_completion_uses_supplied_prefix(api: Api):
    npu_fixture = api.model in ("qwen3:4b", "qwen3:0.6b")
    gpu_fixture = api.model in ("qwen3.8-oga-hipep:27b", "qwen4-oga-hipep:35b-a3b")
    if os.getenv("FLM_TEST_NO_ENGINE") == "1" or not (npu_fixture or gpu_fixture):
        raise Skip("requires a Qwen3 NPU or supported Qwen HIPEP fixture")

    def post(path, **fields):
        status, _, body = call(api, "POST", path, {"model": api.model, **fields})
        expect(status == 200, f"{path}: {status} {body}")
        return body

    def check_completion(prompt, token_count):
        usage = post("/v1/completions", prompt=prompt, max_tokens=1,
                     temperature=0, ignore_eos=True)["usage"]
        expect(usage["prompt_tokens"] == token_count, f"prompt was modified: {usage}")
        expect(usage["completion_tokens"] == 1, f"output budget changed: {usage}")

    # Prime enough tokens for a snapshot, then append to exactly that token prefix.
    plain = "The capital of France is"
    prefix = "<|im_start|>user\n" + " one two three four five six seven eight" * 18 + "\n"
    followup = prefix + plain + "<|im_end|>\n<|im_start|>assistant\n"
    if gpu_fixture:
        status, _, body = call(api, "GET", "/api/ps")
        expect(status == 200, f"/api/ps: {status} {body}")
        expect(any(row["model"] == api.model and row["details"].get("backend") == "oga-hipep"
                   and row["details"].get("device") == "gpu" for row in body["models"]),
               f"expected the HIPEP model to be resident on GPU: {body}")
        # HIPEP lacks /tokenize for these frontends. Counts come from the packaged
        # tokenizers, which also agree that the follow-up begins with the prime IDs.
        plain_count, prefix_count, followup_count = 5, 148, 158
    else:
        rendered = post("/apply-template", messages=[{"role": "user", "content": plain}])["prompt"]
        expect(rendered != plain, "fixture must have a real chat template")
        check_completion(rendered, len(post("/tokenize", content=rendered)["tokens"]))
        plain_count = len(post("/tokenize", content=plain)["tokens"])
        prefix_ids = post("/tokenize", content=prefix)["tokens"]
        followup_ids = post("/tokenize", content=followup)["tokens"]
        expect(followup_ids[:len(prefix_ids)] == prefix_ids, "fixture must preserve the token prefix")
        prefix_count, followup_count = len(prefix_ids), len(followup_ids)

    check_completion(plain, plain_count)
    check_completion(prefix, prefix_count)

    streamed = api.stream({"model": api.model, "prompt": followup, "max_tokens": 1,
                           "temperature": 0, "ignore_eos": True,
                           "stream_options": {"include_usage": True}}, url=api.completions_url())
    expect(streamed.status == 200 and streamed.done and streamed.error is None,
           f"incomplete Text Completion stream: {streamed}")
    usage = streamed.chunks[-1].get("usage", {}) if streamed.chunks else {}
    expect(usage.get("prompt_tokens") == followup_count, f"follow-up was modified: {usage}")
    expect(usage.get("prompt_tokens_details", {}).get("cached_tokens") == prefix_count,
           f"follow-up did not reuse the complete prime: {usage}")


CASES = flm_api.collect(globals())
if __name__ == "__main__":
    flm_api.main(CASES, __doc__)
