#!/usr/bin/env python3
"""WP-41 automatic model routing (`model: "auto"`, `POST /v1/route`) and wrong-kind Chat refusals.

Explicit environment declarations (so misconfigured runs fail instead of silently skipping):
  FLM_TEST_AUTO_MODEL=off|on    Expected server routing mode (default: off when unset).
  FLM_TEST_AUTO_D3=1|0          When AUTO_MODEL=on, whether a d3 decision sidecar is loaded.
  FLM_TEST_AUTO_DUAL=1          When AUTO_MODEL=on, dual-device (NPU + GPU) busy-bypass checks.
  FLM_TEST_AUTO_EMPTY=1         When AUTO_MODEL=on, empty installed candidate pool check.
  FLM_TEST_AUTO_DISJOINT=1      When AUTO_MODEL=on, disjoint-capability 400 check.
  FLM_TEST_NO_ENGINE=1          Skip cases that generate tokens on hardware.
  FLM_TEST_AIE2P=1|0           Require the corresponding non-chat catalog fixtures (otherwise infer from r2t2).
  FLM_TEST_AUTO_OTHER=<tag>    Keep-the-model-in-use checks: the installed chat model that Auto would rather use
                               than <model>.

Usage::

    python3 test_auto_model.py <model> [--endpoint URL] [-k NAME] [-v]
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any
from urllib.parse import urlsplit

import flm_api
from fixtures import WEATHER_TOOLS, user
from flm_api import Api, Skip, case, expect
from test_http_safety import LOCAL_ORIGIN, call, cors_mode

# Why the cases that send raw HTTP are not OS-sensitive (flm_api.case).
OS_REVIEWED = "http.client only reads status and headers; auto routing is OS-neutral host code"

CHAT = "/v1/chat/completions"
ROUTE = "/v1/route"
PIXEL = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
         "hKmMIQAAAABJRU5ErkJggg==")


def auto_mode() -> str:
    return os.getenv("FLM_TEST_AUTO_MODEL", "off").strip().lower()


def uses_capability_policy(preview: dict[str, Any]) -> bool:
    """Whether the eligible candidates in a /v1/route preview use WP-71 capability ranking (scoped to flm/oga-hipep, not core)."""
    elig = [c for c in (preview.get("candidates") or []) if c.get("eligible")]
    if not elig:
        return False
    backends = {c.get("backend") for c in elig}
    return "core" not in backends and bool(backends & {"flm", "oga-hipep"})


def raw_request(api: Api, method: str, path: str, body: bytes | None = None,
                headers: dict[str, str] | None = None) -> tuple[int, http.client.HTTPMessage, bytes]:
    u = urlsplit(api.url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    with closing(cls(u.hostname, u.port, timeout=api.timeout)) as conn:
        conn.request(method, path, body, req_headers)
        resp = conn.getresponse()
        return resp.status, resp.headers, resp.read()


def exposed(headers: http.client.HTTPMessage) -> set[str]:
    return {v.strip().lower() for line in headers.get_all("Access-Control-Expose-Headers", []) for v in line.split(",")}


def ps_models(api: Api) -> list[str]:
    status, _, body = call(api, "GET", "/api/ps")
    expect(status == 200, f"/api/ps: {status} {body}")
    return [m.get("name") for m in body.get("models", [])]


def health_model(api: Api) -> Any:
    status, _, body = call(api, "GET", "/health")
    expect(status == 200, f"/health: {status} {body}")
    return body.get("model")


def read_sse_stream(api: Api, payload: dict[str, Any], headers: dict[str, str] | None = None,
                    on_first_delta=None) -> tuple[int, http.client.HTTPMessage, list[dict[str, Any]], bool]:
    u = urlsplit(api.url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    with closing(cls(u.hostname, u.port, timeout=api.timeout)) as conn:
        conn.request("POST", CHAT, json.dumps(payload).encode(), req_headers)
        resp = conn.getresponse()
        if resp.status != 200:
            return resp.status, resp.headers, [json.loads(resp.read() or b"{}")], False
        chunks: list[dict[str, Any]] = []
        done = False
        signalled = False
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            obj = json.loads(data)
            chunks.append(obj)
            if not signalled and on_first_delta:
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        signalled = True
                        on_first_delta()
                        break
        return resp.status, resp.headers, chunks, done


@case(tier="core", scope="once", os_reviewed=OS_REVIEWED)
def off_by_default_contract(api: Api) -> None:
    """When --auto-model is off: auto is 404, /v1/route is 404, /v1/models has no auto."""
    if auto_mode() != "off":
        raise Skip("FLM_TEST_AUTO_MODEL is not off")
    status, _, body = call(api, "GET", "/v1/models")
    expect(status == 200, str(body))
    ids = [r["id"] for r in body["data"]]
    expect("auto" not in ids, f"disabled server listed auto: {ids}")

    status, _, body = call(api, "GET", "/v1/models/auto")
    expect(status == 404 and body["error"]["param"] == "model", f"/v1/models/auto: {status} {body}")

    status, hdr, raw = raw_request(api, "POST", ROUTE, json.dumps({"model": "auto", "messages": user("hi")}).encode())
    body = json.loads(raw)
    expect(status == 404 and body["error"]["type"] == "not_found_error", f"/v1/route off: {status} {body}")
    expect(not hdr.get_all("x-flm-route"), "disabled /v1/route emitted x-flm-route")

    status, hdr, raw = raw_request(api, "POST", CHAT, json.dumps({"model": "auto", "messages": user("hi"), "max_tokens": 4}).encode())
    body = json.loads(raw)
    expect(status == 404 and body["error"]["param"] == "model", f"chat auto off: {status} {body}")
    expect("flm serve auto" in body["error"]["message"], f"chat auto off missing hint: {body}")
    expect(not hdr.get_all("x-flm-route"), "disabled chat auto emitted x-flm-route")

    # WP-75: Messages and Responses also return 404 hinting `flm serve auto` when --auto-model is off.
    st_m, hdr_m, raw_m = raw_request(api, "POST", "/v1/messages", json.dumps({
        "model": "auto", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}],
    }).encode())
    body_m = json.loads(raw_m)
    expect(st_m == 404 and "flm serve auto" in body_m.get("error", {}).get("message", ""),
           f"messages auto off: {st_m} {body_m}")
    expect(not hdr_m.get_all("x-flm-route") and not hdr_m.get_all("x-flm-warning"),
           "disabled messages auto emitted route/warning header")

    st_r, hdr_r, raw_r = raw_request(api, "POST", "/v1/responses", json.dumps({
        "model": "auto", "input": "hi", "max_output_tokens": 4,
    }).encode())
    body_r = json.loads(raw_r)
    expect(st_r == 404 and "flm serve auto" in body_r.get("error", {}).get("message", ""),
           f"responses auto off: {st_r} {body_r}")
    expect(not hdr_r.get_all("x-flm-route") and not hdr_r.get_all("x-flm-warning"),
           "disabled responses auto emitted route/warning header")

    if any(tag.startswith("qwen3.5") for tag in ps_models(api)):
        st_tok, _, tok_body = call(api, "POST", "/tokenize", {"content": "hello"})
        expect(st_tok == 501, f"qwen3.5 /tokenize with --auto-model off should be 501: {st_tok} {tok_body}")


@case(tier="variant", os_reviewed=OS_REVIEWED)
def q3_wrong_kind_chat_refusals(api: Api) -> None:
    """Known non-chat models (!caps.completion) are refused with 400 param:model in both stream modes, on or off."""
    ps_before = ps_models(api)
    health_before = health_model(api)
    status_m, _, all_models = call(api, "GET", "/v1/models")
    expect(status_m == 200, f"/v1/models: {status_m} {all_models}")
    catalog_ids = {r["id"] for r in all_models["data"]}
    # Unlike d3 and embed-gemma, r2t2 and Whisper are listed by OpenAI discovery.
    # These particular catalog entries are all aie2p-only; none requires installed weights here.
    r2t2 = "r2t2:1.7b"
    is_aie2p = r2t2 in catalog_ids
    expected_platform = os.getenv("FLM_TEST_AIE2P")
    if expected_platform is not None:
        expect(expected_platform == str(int(is_aie2p)), f"unexpected presence of {r2t2} in /v1/models")
    known_non_chat = [
        ("d3:mini", "/v1/systemone"),
        ("d3", "/v1/systemone"),
        ("d1-omni:2b", "/v1/systemone"),
        ("d1:2b", "/v1/systemone"),
        ("d1:3b", "/v1/systemone"),
        ("d1-omni:600m", "/v1/systemone"),
        ("whisper-v3:turbo", "/v1/audio/transcriptions"),
        ("whisper-v3", "/v1/audio/transcriptions"),
        ("whisper:medium", "/v1/audio/transcriptions"),
        ("whisper", "/v1/audio/transcriptions"),
        ("embed-gemma:300m", "embedding model"),
    ]
    cases = [(tag, hint if is_aie2p else None) for tag, hint in known_non_chat]
    cases.append(("no-such-wp41-model:1b", None))
    for tag, expected_hint in cases:
        expected_status = 400 if expected_hint else 404
        for stream in (False, True):
            payload = {"model": tag, "messages": user("hi"), "max_tokens": 4, "stream": stream}
            status, hdr, raw = raw_request(api, "POST", CHAT, json.dumps(payload).encode())
            expect(status == expected_status, f"{tag} stream={stream}: expected {expected_status}, got {status} {raw[:200]!r}")
            expect("application/json" in (hdr.get("Content-Type") or ""), f"{tag} stream={stream}: expected JSON error")
            expect(not hdr.get_all("x-flm-route"), f"{tag}: error emitted x-flm-route")
            body = json.loads(raw)
            err = body.get("error", {})
            expect(err.get("code") == expected_status and err.get("param") == "model" and err.get("type") == "invalid_request_error",
                   f"{tag}: wrong error shape: {body}")
            if expected_hint:
                expect(expected_hint in err.get("message", ""), f"{tag}: missing {expected_hint!r} in {err}")
    expect(ps_models(api) == ps_before and health_model(api) == health_before,
           f"wrong-kind refusal mutated server state: before={ps_before}/{health_before} after={ps_models(api)}/{health_model(api)}")


@case(tier="variant", os_reviewed=OS_REVIEWED)
def q2_enabled_discovery_and_isolation(api: Api) -> None:
    """When --auto-model is on: virtual 'auto' row appended last, detail matches, excluded from installed/Ollama.

    CI runs it on the api suite's rules-only --auto-model server (suites/api.py AUTO_MODEL_CASES).
    """
    if auto_mode() != "on":
        raise Skip("set FLM_TEST_AUTO_MODEL=on for enabled routing checks")
    status, _, full = call(api, "GET", "/v1/models")
    expect(status == 200, str(full))
    rows = full["data"]
    auto_rows = [r for r in rows if r["id"] == "auto"]
    expect(len(auto_rows) == 1 and rows[-1]["id"] == "auto", f"expected single trailing auto row: {[r['id'] for r in rows[-3:]]}")
    row = auto_rows[0]
    expect(row.get("installed") is False, f"auto must have installed=false: {row}")
    expect("backend" not in row and "device" not in row, f"auto must not name backend/device: {row}")

    status, _, detail = call(api, "GET", "/v1/models/auto")
    expect(status == 200, f"/v1/models/auto: {status} {detail}")
    expect({k: v for k, v in detail.items() if k != "created"} ==
           {k: v for k, v in row.items() if k != "created"}, f"detail differs from list: {detail} vs {row}")

    # Absent from ?installed=true and Ollama /api/tags and /api/ps.
    status, _, inst = call(api, "GET", "/v1/models?installed=true")
    expect(status == 200 and all(r["id"] != "auto" for r in inst["data"]), "auto leaked into installed=true")
    status, _, tags = call(api, "GET", "/api/tags")
    expect(status == 200 and all(r.get("name") != "auto" for r in tags.get("models", [])), "auto leaked into /api/tags")
    expect("auto" not in ps_models(api), "auto leaked into /api/ps")

    if os.getenv("FLM_TEST_AUTO_EMPTY") == "1":
        expect(row["capabilities"] == [] and "context_length" not in row, f"empty pool auto row wrong: {row}")
        status, _, body = call(api, "POST", ROUTE, {"model": "auto", "messages": user("hi")})
        expect(status == 404 and body["error"]["param"] == "model", f"empty pool /v1/route: {status} {body}")
        status, _, body = call(api, "POST", CHAT, {"model": "auto", "messages": user("hi"), "stream": True})
        expect(status == 404 and body["error"]["param"] == "model", f"empty pool chat stream: {status} {body}")
        valid_img = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}},
        ]}]
        valid_raw = [{"role": "user", "content": [
            {"type": "image_raw", "image_raw": {
                "pixel_format": "RGB8", "layout": "THWC", "dtype": "uint8",
                "shape": [1, 1, 1, 3],
                "data": base64.b64encode(b"\x00\x00\x00").decode("ascii"),
            }},
        ]}]
        for label, msgs in (("valid image_url", valid_img), ("valid image_raw", valid_raw)):
            for path in (ROUTE, CHAT):
                status, _, body = call(api, "POST", path, {"model": "auto", "messages": msgs})
                expect(status == 404 and body["error"]["param"] == "model",
                       f"empty pool {label} {path}: {status} {body}")
    else:
        expect("completion" in row["capabilities"] and isinstance(row.get("context_length"), int) and row["context_length"] > 0,
               f"non-empty pool auto row missing completion/context: {row}")


@case(tier="variant", os_reviewed=OS_REVIEWED)
def validation_ordering_and_named_preview(api: Api) -> None:
    """Validation runs before routing/d3 on both /v1/route and auto Chat; named preview validates only that tag.

    CI runs it on the api suite's rules-only --auto-model server (suites/api.py AUTO_MODEL_CASES).
    """
    if auto_mode() != "on":
        raise Skip("set FLM_TEST_AUTO_MODEL=on")
    ps_before = ps_models(api)

    # Invalid JSON -> 400 on /v1/route.
    status, _, raw = raw_request(api, "POST", ROUTE, b"{")
    expect(status == 400, f"invalid JSON /v1/route: {status} {raw[:200]!r}")

    bad_payloads = [
        ({"model": "auto", "messages": []}, "messages"),
        ({"model": "auto", "messages": user("hi"), "n": 2}, "n"),
        ({"model": "auto", "messages": user("hi"), "stream": "yes"}, "stream"),
        ({"model": "auto", "messages": user("hi"), "tools": "bad"}, "tools"),
        ({"model": 123, "messages": user("hi")}, "model"),
        ({"model": "auto", "messages": user("hi"), "continue_final_message": True, "add_generation_prompt": True}, None),
        ({"model": "auto", "messages": user("hi"), "reasoning": {"effort": "bogus"}}, "reasoning.effort"),
        ({"model": "auto", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
         "messages[0].content[0].image_url.url"),
        ({"model": "auto", "messages": [{"role": "user", "content": [{"type": "image_raw", "image_raw": {}}]}]},
         "messages[0].content[0].image_raw"),
        ({"model": "auto", "messages": user("hi"), "reasoning_effort": "totally-invalid"}, "reasoning_effort"),
        ({"model": "auto", "messages": user("hi"), "reasoning_effort": "no_think"}, "reasoning_effort"),
    ]
    for payload, expected_param in bad_payloads:
        for path in (ROUTE, CHAT):
            status, hdr, raw = raw_request(api, "POST", path, json.dumps(payload).encode())
            body = json.loads(raw)
            expect(status == 400, f"{path} {payload}: expected 400, got {status} {body}")
            expect(not hdr.get_all("x-flm-route"), f"{path}: error emitted x-flm-route")
            if expected_param:
                expect(body["error"]["param"] == expected_param, f"{path} {payload}: param={body['error']['param']!r}")

    # Named preview refuses non-chat (400 when in catalog), unknown (404), and capability mismatch (WP41-1).
    status_m, _, all_models = call(api, "GET", "/v1/models")
    catalog_rows = all_models["data"] if status_m == 200 else []
    catalog_ids = {r["id"] for r in catalog_rows}
    if "d3:mini" in catalog_ids:
        status, _, body = call(api, "POST", ROUTE, {"model": "d3:mini", "messages": user("hi")})
        expect(status == 400 and body["error"]["param"] == "model", f"named preview d3: {status} {body}")
    status, _, body = call(api, "POST", ROUTE, {"model": "no-such-wp41:1b", "messages": user("hi")})
    expect(status == 404 and body["error"]["param"] == "model", f"named preview unknown: {status} {body}")
    status, _, body = call(api, "POST", ROUTE, {
        "model": "no-such-wp41:1b",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}],
    })
    expect(status == 404 and body["error"]["param"] == "model",
           f"named preview unknown malformed media: {status} {body}")

    # WP-76: Named preview on an installed text-only model rejects image input with 400 (not 404).
    text_only_inst = next(
        (r["id"] for r in catalog_rows
         if r.get("installed") is True and "completion" in r.get("capabilities", [])
         and "vision" not in r.get("capabilities", [])),
        None,
    )
    if text_only_inst:
        img_msg = [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}},
        ]}]
        status, _, body = call(api, "POST", ROUTE, {"model": text_only_inst, "messages": img_msg})
        expect(status == 400 and body["error"]["param"] == "model",
               f"named preview text-only {text_only_inst} with image: {status} {body}")

    expect(ps_models(api) == ps_before, "validation/preview changed /api/ps")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def preview_isolation_and_privacy(api: Api) -> None:
    """POST /v1/route is side-effect-free, handles stream:true as JSON, leaks no prompt text, respects d3/rules-only.

    Manual: needs a server started with --auto-model and installed candidates,
    FLM_TEST_AUTO_MODEL=on, and FLM_TEST_AUTO_D3, FLM_TEST_AUTO_EMPTY and FLM_TEST_NO_ENGINE set
    to match it.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_EMPTY") == "1":
        raise Skip("requires FLM_TEST_AUTO_MODEL=on with installed candidates")
    ps_before = ps_models(api)
    health_before = health_model(api)
    system_marker = "PRIVATE_SYS_MARKER_91827"
    user_marker = "PRIVATE_USER_MARKER_64532"
    payload = {
        "model": "auto",  # exact "auto" previews semantic routing
        "stream": True,  # preview still returns JSON, never SSE
        "messages": [
            {"role": "system", "content": system_marker},
            {"role": "user", "content": f"What is 2+2? {user_marker}"},
        ],
    }
    status, hdr, raw = raw_request(api, "POST", ROUTE, json.dumps(payload).encode())
    expect(status == 200, f"/v1/route: {status} {raw[:300]!r}")
    expect("application/json" in (hdr.get("Content-Type") or ""), f"/v1/route stream:true returned non-JSON: {hdr.get('Content-Type')}")
    expect(not hdr.get_all("x-flm-route"), "/v1/route should not emit Chat x-flm-route header")
    text = raw.decode("utf-8", "replace")
    expect(system_marker not in text and user_marker not in text, f"prompt text leaked in /v1/route: {text[:400]}")
    body = json.loads(text)
    expect({"model", "rule", "signals", "decision", "candidates", "device_state"} <= body.keys(), str(body))
    expect(body["signals"].get("stream") is True, str(body["signals"]))
    reasons = body.get("reasons") or []
    if uses_capability_policy(body):
        expect(any(r.startswith("class:") for r in reasons), f"missing class reason: {reasons}")
        expect(any(r.startswith("selected_tier:") for r in reasons), f"missing selected_tier reason: {reasons}")
    else:
        expect(body["rule"] != "agent-below-target", f"out-of-scope pool emitted agent-below-target: {body}")
    d3_flag = os.getenv("FLM_TEST_AUTO_D3")
    if d3_flag == "0":
        expect(body["decision"] is None and body["rule"] in ("rules-only", "single-candidate"), str(body))
    elif d3_flag == "1":
        # Verify d3 actually runs whenever the policy says d3 can change the winner (fallback != winner_fixed/single_candidate).
        fallback = body["signals"].get("decision_fallback_reason")
        eligible_cnt = sum(1 for c in body["candidates"] if c.get("eligible"))
        if (eligible_cnt > 1 and fallback not in ("winner_fixed", "single_candidate")
                and not body["device_state"].get("npu_busy") and not body["device_state"].get("gpu_busy")):
            expect(isinstance(body["decision"], dict) and body["rule"] != "rules-only", str(body))

    expect(ps_models(api) == ps_before and health_model(api) == health_before,
           f"preview mutated resident state: {ps_before}/{health_before} -> {ps_models(api)}/{health_model(api)}")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def default_and_null_preview_match_chat_default(api: Api) -> None:
    """F2: omitted, null, and model-faker /v1/route preview the current default without d3/auto, matching Chat.

    Manual: needs a server started with --auto-model and installed candidates,
    FLM_TEST_AUTO_MODEL=on, and FLM_TEST_AUTO_D3, FLM_TEST_AUTO_EMPTY and FLM_TEST_NO_ENGINE set
    to match it.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_EMPTY") == "1":
        raise Skip("requires FLM_TEST_AUTO_MODEL=on with installed candidates")

    hard_prompt = (
        "Prove that there are infinitely many primes, then design and prove "
        "the correctness and linearizability of a lock-free concurrent B+ tree "
        "deletion algorithm in C++20 with full memory-ordering invariants."
    )
    if os.getenv("FLM_TEST_AUTO_D3") == "0":
        hard_prompt += " " + ("Verify every invariant carefully across concurrent readers and writers. " * 40)
    hard_msgs = user(hard_prompt)

    default_before = health_model(api)
    if default_before is None:
        # No model loaded: omitted, null, and model-faker match Chat's 400 param:model refusal.
        for payload in (
            {"messages": hard_msgs},
            {"model": None, "messages": hard_msgs},
            {"model": "model-faker", "messages": hard_msgs},
        ):
            st, _, body = call(api, "POST", ROUTE, payload)
            expect(st == 400 and body["error"]["param"] == "model", f"unloaded default preview {payload}: {st} {body}")
        return

    st_auto, _, auto_prev = call(api, "POST", ROUTE, {"model": "auto", "messages": hard_msgs})
    expect(st_auto == 200, f"auto hard preview failed: {st_auto} {auto_prev}")

    # If the current warm default already happens to be auto's hard winner, switch default to another
    # warm resident (when live engine is available) so omitted/null preview and auto genuinely diverge.
    current_default = default_before
    warm_residents = ps_models(api)
    if current_default == auto_prev["model"] and os.getenv("FLM_TEST_NO_ENGINE") != "1":
        alt = next((m for m in warm_residents if m and m != auto_prev["model"]), None)
        if alt:
            st_w, _, raw_w = raw_request(
                api, "POST", CHAT,
                json.dumps({"model": alt, "messages": user("Hi"), "max_tokens": 1, "temperature": 0, "think": False}).encode(),
            )
            expect(st_w == 200, f"failed to select warm default {alt}: {st_w} {raw_w[:200]!r}")
            current_default = health_model(api)
            expect(current_default == alt, f"expected warm default {alt}, got {current_default}")
            st_auto, _, auto_prev = call(api, "POST", ROUTE, {"model": "auto", "messages": hard_msgs})
            expect(st_auto == 200, f"auto hard preview recheck failed: {st_auto} {auto_prev}")

    ps_before = ps_models(api)
    health_before = health_model(api)

    st_named, _, named_prev = call(api, "POST", ROUTE, {"model": current_default, "messages": hard_msgs})
    expect(st_named == 200, f"named default preview failed: {st_named} {named_prev}")
    expect(named_prev["model"] == current_default and named_prev["rule"] == "explicit" and named_prev["decision"] is None,
           f"named default preview shape wrong: {named_prev}")

    for label, payload in (
        ("omitted", {"messages": hard_msgs}),
        ("null", {"model": None, "messages": hard_msgs}),
        ("model-faker", {"model": "model-faker", "messages": hard_msgs}),
    ):
        st_p, hdr_p, raw_p = raw_request(api, "POST", ROUTE, json.dumps(payload).encode())
        expect(st_p == 200, f"{label} preview failed: {st_p} {raw_p[:300]!r}")
        expect(not hdr_p.get_all("x-flm-route"), f"{label} preview emitted x-flm-route")
        prev = json.loads(raw_p)
        expect(prev["model"] == named_prev["model"] == current_default,
               f"{label} preview model {prev['model']!r} != warm default {current_default!r}")
        expect(prev["rule"] == "default" and prev["reasons"] == ["default_model"],
               f"{label} preview rule/reasons wrong: {prev}")
        expect(prev["decision"] is None and prev["signals"].get("decision_fallback_reason") == "default_model",
               f"{label} preview must not invoke d3: {prev}")
        expect(prev["candidates"] == named_prev["candidates"],
               f"{label} preview candidates differed from named default: {prev['candidates']} vs {named_prev['candidates']}")
        if os.getenv("FLM_TEST_AUTO_DUAL") == "1" or auto_prev["model"] != current_default:
            expect(auto_prev["model"] != current_default,
                   f"expected hard auto preview to differ from warm default {current_default!r}: {auto_prev}")
            expect(prev["model"] != auto_prev["model"],
                   f"{label} preview unexpectedly matched auto hard winner {auto_prev['model']!r}")

    expect(ps_models(api) == ps_before and health_model(api) == health_before,
           f"default/null preview mutated resident state: {ps_before}/{health_before} -> {ps_models(api)}/{health_model(api)}")


@case(tier="core", os_reviewed=OS_REVIEWED)
def routed_chat_json_sse_headers_and_named_isolation(api: Api) -> None:
    """Real auto Chat returns canonical executing tag in JSON and every SSE frame (incl usage), plus x-flm-route & CORS."""
    if auto_mode() != "on" or os.getenv("FLM_TEST_NO_ENGINE") == "1" or os.getenv("FLM_TEST_AUTO_EMPTY") == "1":
        raise Skip("requires FLM_TEST_AUTO_MODEL=on with live engine")
    mode = cors_mode(api)
    prompt = user("Answer with one word: what is the capital of France?")

    # 1. Preview first, then compare with real routed Chat JSON.
    st_p, _, prev = call(api, "POST", ROUTE, {"model": "auto", "messages": prompt})
    expect(st_p == 200, str(prev))

    st, hdr, raw = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": "auto", "messages": prompt, "max_tokens": 12, "temperature": 0, "think": False}).encode(),
        headers={"Origin": LOCAL_ORIGIN},
    )
    expect(st == 200, f"routed chat JSON: {st} {raw[:300]!r}")
    reply = json.loads(raw)
    expect(reply["model"] == prev["model"] and reply["model"] != "auto", f"JSON model mismatch: {reply['model']} vs {prev['model']}")
    route_hdrs = hdr.get_all("x-flm-route") or []
    expect(route_hdrs == [prev["rule"]], f"JSON x-flm-route {route_hdrs!r} != {prev['rule']!r}")
    expect(len(hdr.get_all("x-request-id") or []) == 1, "missing x-request-id on routed JSON")
    if mode != "off":
        exp = exposed(hdr)
        expect("x-flm-route" in exp and "x-request-id" in exp, f"CORS expose missing on JSON: {exp}")

    # 2. Routed SSE with stream_options.include_usage=True.
    st_s, hdr_s, chunks, done = read_sse_stream(
        api,
        {"model": "auto", "messages": prompt, "max_tokens": 12, "temperature": 0, "think": False,
         "stream": True, "stream_options": {"include_usage": True}},
        headers={"Origin": LOCAL_ORIGIN},
    )
    expect(st_s == 200 and done and len(chunks) >= 2, f"routed SSE failed: status={st_s} done={done} n={len(chunks)}")
    route_s = hdr_s.get_all("x-flm-route") or []
    expect(len(route_s) == 1 and route_s[0], f"SSE missing x-flm-route: {route_s!r}")
    if mode != "off":
        exp_s = exposed(hdr_s)
        expect("x-flm-route" in exp_s and "x-request-id" in exp_s, f"CORS expose missing on SSE: {exp_s}")
    served_tag = chunks[0]["model"]
    expect(served_tag != "auto" and all(c.get("model") == served_tag for c in chunks),
           f"SSE chunks disagreed on model: {[c.get('model') for c in chunks]}")
    usage_chunks = [c for c in chunks if c.get("choices") == [] and isinstance(c.get("usage"), dict)]
    expect(len(usage_chunks) == 1 and usage_chunks[0]["model"] == served_tag,
           f"usage-only SSE chunk missing canonical model: {usage_chunks}")

    # 3. Named and omitted-model requests get NO x-flm-route header.
    for body in (
        {"model": served_tag, "messages": prompt, "max_tokens": 8, "temperature": 0, "think": False},
        {"messages": prompt, "max_tokens": 8, "temperature": 0, "think": False},
    ):
        st_n, hdr_n, raw_n = raw_request(api, "POST", CHAT, json.dumps(body).encode(), headers={"Origin": LOCAL_ORIGIN})
        expect(st_n == 200, f"named/default chat: {st_n} {raw_n[:200]!r}")
        expect(not hdr_n.get_all("x-flm-route"), f"named/default emitted x-flm-route: {body.get('model')}")
        if mode != "off":
            expect("x-flm-route" not in exposed(hdr_n), "named/default exposed x-flm-route")

    # 4. WP-71 Q1/Q2: client tag reuse stays pinned on named follow-ups (no x-flm-route, exact tag preserved,
    #    errors fail on the pinned tag rather than rerouting), and Agent-class auto preview/Chat surfaces
    #    agent-below-target on scoped pools whenever only Tier 2/3/unranked qualify.
    followup_msgs = [
        {"role": "user", "content": "Answer with one word: what is the capital of France?"},
        {"role": "assistant", "content": "Paris"},
        {"role": "user", "content": "Reply with OK."},
    ]
    st_f, hdr_f, raw_f = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": served_tag, "messages": followup_msgs, "max_tokens": 8, "temperature": 0, "think": False}).encode(),
    )
    expect(st_f == 200 and json.loads(raw_f).get("model") == served_tag, f"Q1 pinned follow-up failed: {st_f} {raw_f[:200]!r}")
    expect(not hdr_f.get_all("x-flm-route"), "Q1 pinned follow-up unexpectedly emitted x-flm-route")
    # Pinned follow-up failure stays an error on the named path and never silently falls back to Auto.
    st_fe, hdr_fe, raw_fe = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": served_tag, "messages": followup_msgs, "reasoning_effort": "totally-invalid", "max_tokens": 4}).encode(),
    )
    expect(st_fe == 400 and not hdr_fe.get_all("x-flm-route"), f"Q1 pinned error fell back or emitted route header: {st_fe} {raw_fe[:200]!r}")

    agent_hist_msgs = [
        {"role": "user", "content": "Check status."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_wp71_1", "type": "function", "function": {"name": "status", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_wp71_1", "content": "OK"},
        {"role": "user", "content": "Reply with OK."},
    ]
    st_ap, _, agent_prev = call(api, "POST", ROUTE, {"model": "auto", "messages": agent_hist_msgs})
    expect(st_ap == 200, f"WP-71 agent history preview failed: {st_ap} {agent_prev}")
    agent_reasons = agent_prev.get("reasons") or []
    if uses_capability_policy(agent_prev):
        expect("class:agent" in agent_reasons and "agent_signal:tool_history" in agent_reasons,
               f"agent preview missing class/signal reasons: {agent_reasons}")
        selected_tier = next((r.split(":", 1)[1] for r in agent_reasons if r.startswith("selected_tier:")), "")
        if selected_tier in ("tier2", "tier3", "unranked"):
            expect(agent_prev.get("rule") == "agent-below-target" and "fallback:agent_below_target" in agent_reasons,
                   f"Q2 weak-only agent preview must report agent-below-target: {agent_prev}")
            st_ac, hdr_ac, raw_ac = raw_request(
                api, "POST", CHAT,
                json.dumps({"model": "auto", "messages": agent_hist_msgs, "max_tokens": 8, "temperature": 0, "think": False}).encode(),
            )
            expect(st_ac == 200 and json.loads(raw_ac).get("model") == agent_prev["model"],
                   f"Q2 weak-only agent chat failed: {st_ac} {raw_ac[:200]!r}")
            expect((hdr_ac.get_all("x-flm-route") or []) == ["agent-below-target"],
                   f"Q2 weak-only agent chat x-flm-route mismatch: {hdr_ac.get_all('x-flm-route')}")
        elif selected_tier in ("tier0", "tier1"):
            expect(agent_prev.get("rule") != "agent-below-target",
                   f"Tier 0/1 agent preview must not report agent-below-target: {agent_prev}")
    else:
        expect(agent_prev.get("rule") in ("single-candidate", "rules-only"),
               f"out-of-scope pool unexpected agent rule: {agent_prev}")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def dual_device_busy_bypass(api: Api) -> None:
    """WP-71 dual-device load policy: same-tier peers bypass busy device with overlap; weaker peer never preempts stronger tier.

    Manual: needs a warm dual-device (NPU and GPU) server started with --auto-model,
    FLM_TEST_AUTO_MODEL=on and FLM_TEST_AUTO_DUAL=1.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_DUAL") != "1" or os.getenv("FLM_TEST_NO_ENGINE") == "1":
        raise Skip("set FLM_TEST_AUTO_MODEL=on FLM_TEST_AUTO_DUAL=1 on a warm dual-device server")
    status, _, ps = call(api, "GET", "/api/ps")
    expect(status == 200, str(ps))
    by_dev = {m["details"].get("device"): m["name"] for m in ps["models"]}
    expect("npu" in by_dev and "gpu" in by_dev, f"expected both NPU and GPU warm: {by_dev}")
    npu_tag, gpu_tag = by_dev["npu"], by_dev["gpu"]

    def probe_while_busy(busy_tag: str, auto_payload: dict[str, Any],
                         expected_model: str) -> tuple[dict[str, Any], http.client.HTTPMessage, float, float]:
        started = threading.Event()
        long_end = [0.0]

        def run_long():
            st, _, long_chunks, done = read_sse_stream(
                api,
                {"model": busy_tag, "messages": user("Explain in detail how a four-stroke petrol engine works."),
                 "stream": True, "think": False, "temperature": 0, "min_tokens": 120, "max_tokens": 120},
                on_first_delta=started.set,
            )
            long_end[0] = time.monotonic()
            expect(st == 200 and done and len(long_chunks) >= 20,
                   f"long stream on {busy_tag} failed or too short: st={st} done={done} chunks={len(long_chunks)}")
            expect(not any(isinstance(c, dict) and "error" in c for c in long_chunks),
                   f"long stream on {busy_tag} contained SSE error: {long_chunks[-3:]}")
            long_reasons = [ch.get("finish_reason") for c in long_chunks if isinstance(c, dict)
                            for ch in (c.get("choices") or []) if ch.get("finish_reason") is not None]
            expect(any(fr in ("stop", "length") for fr in long_reasons),
                   f"long stream on {busy_tag} lacked terminal finish_reason: {long_reasons}")

        busy_dev = "npu" if busy_tag == npu_tag else "gpu"
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(run_long)
            expect(started.wait(120), f"no delta from {busy_tag}")
            st_bp, _, prev_busy = call(api, "POST", ROUTE, auto_payload)
            expect(st_bp == 200 and prev_busy.get("device_state", {}).get(f"{busy_dev}_busy") is True,
                   f"expected {busy_dev}_busy=True while {busy_tag} streaming: {st_bp} {prev_busy.get('device_state')}")
            expect(prev_busy.get("model") == expected_model,
                   f"busy preview while {busy_tag} active expected {expected_model}, got {prev_busy.get('model')}")
            auto_start = time.monotonic()
            st_a, hdr_a, chunks_a, done_a = read_sse_stream(api, auto_payload)
            auto_done = time.monotonic()
            fut.result()
            expect(auto_start < long_end[0],
                   f"long stream on {busy_tag} already ended before Auto Chat started ({auto_start} vs {long_end[0]})")
            expect(st_a == 200 and done_a and chunks_a,
                   f"busy auto stream failed while {busy_tag} streaming: {st_a} {done_a} {chunks_a[:1]!r}")
            expect(not any(isinstance(c, dict) and "error" in c for c in chunks_a),
                   f"busy auto stream contained SSE error chunk: {chunks_a}")
            finish_reasons = [ch.get("finish_reason") for c in chunks_a if isinstance(c, dict)
                              for ch in (c.get("choices") or []) if ch.get("finish_reason") is not None]
            expect(any(fr in ("stop", "length", "tool_calls") for fr in finish_reasons),
                   f"busy auto stream lacked successful terminal finish_reason: {finish_reasons}")
            models = {c["model"] for c in chunks_a if isinstance(c, dict) and "model" in c}
            expect(len(models) == 1, f"expected one canonical model in SSE stream, got {models}")
            return {"model": next(iter(models))}, hdr_a, auto_done, long_end[0]

    # Read authoritative per-device tier, effective context_length, and tool eligibility from idle /v1/route
    # BEFORE probing busy devices so expected winners are derived independently of the busy behavior under test.
    plain_auto = {"model": "auto", "messages": user("What is 2+2? Answer in one word."),
                  "stream": True, "max_tokens": 8, "temperature": 0, "think": False}
    tools_auto = {"model": "auto", "messages": user("What is 2+2? Answer in one word."),
                  "tools": WEATHER_TOOLS, "stream": True, "max_tokens": 8, "temperature": 0, "think": False}
    st_idle, _, prev_idle = call(api, "POST", ROUTE, plain_auto)
    expect(st_idle == 200, f"idle auto preview failed: {st_idle} {prev_idle}")
    preferred_tag = prev_idle["model"]
    other_tag = gpu_tag if preferred_tag == npu_tag else npu_tag

    cand_by_id = {c["id"]: c for c in (prev_idle.get("candidates") or []) if c.get("eligible")}
    expect(npu_tag in cand_by_id and gpu_tag in cand_by_id, f"expected both warm residents eligible: {cand_by_id}")

    # Use a 2-turn plain history so live d3 is deterministically skipped (Reliable class)
    # and the per-backend probe reports the tier of the backend's reliable winner, not a Fast-class model.
    tier_probe_msgs = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Continue."},
    ]

    # Known WP-71 tiers for common dual-device peer packages when shared-family backend override
    # keeps a stronger peer in the per-backend preview (e.g. qwen3.5-oga-hipep:9b under backend="flm").
    KNOWN_PEER_TIERS = {
        "qwen3.5:4b": "tier3",
        "qwen3.5:2b": "tier3",
        "qwen3.5:0.8b": "tier3",
        "gemma3:4b": "tier3",
        "gemma3-oga-hipep:4b": "tier3",
        "gemma4-it:e2b": "tier3",
        "minicpm-v-4.7-oga-hipep:1b": "tier3",
        "qwen3.5:9b": "tier1",
        "qwen3.5-oga-hipep:9b": "tier1",
        "gemma4-it:12b": "tier1",
        "gemma4-it-oga-hipep:12b": "tier1",
    }

    def tier_for_tag(target_tag: str, backend_name: str) -> str:
        st_b, _, prev_b = call(api, "POST", ROUTE, {**plain_auto, "messages": tier_probe_msgs, "backend": backend_name})
        expect(st_b == 200, f"per-backend preview {backend_name} failed: {st_b} {prev_b}")
        if prev_b.get("model") == target_tag:
            return next((r.split(":", 1)[1] for r in (prev_b.get("reasons") or []) if r.startswith("selected_tier:")), "")
        return KNOWN_PEER_TIERS.get(target_tag, "")

    if uses_capability_policy(prev_idle):
        pref_tier = next((r.split(":", 1)[1] for r in (prev_idle.get("reasons") or []) if r.startswith("selected_tier:")), "")
        if not pref_tier:
            pref_tier = tier_for_tag(preferred_tag, cand_by_id[preferred_tag]["backend"])
        other_tier = tier_for_tag(other_tag, cand_by_id[other_tag]["backend"])
        expect(bool(pref_tier) and bool(other_tier), f"missing selected_tier reasons: {pref_tier!r}, {other_tier!r}")
        expect_bypass = (pref_tier == other_tier and
                         cand_by_id[preferred_tag].get("context_length") == cand_by_id[other_tag].get("context_length"))
    else:
        expect_bypass = True

    # 1. While the non-preferred peer is busy, Auto routes immediately to preferred_tag with measured overlap.
    reply1, hdr1, done1, end1 = probe_while_busy(other_tag, plain_auto, preferred_tag)
    expect(reply1["model"] == preferred_tag, f"expected {preferred_tag} while {other_tag} busy, got {reply1['model']}")
    expect((hdr1.get_all("x-flm-route") or []) == ["rules-only"], f"unexpected x-flm-route: {hdr1.get_all('x-flm-route')}")
    expect(done1 < end1, f"auto did not finish on {preferred_tag} before {other_tag} ended ({done1} vs {end1})")

    # 2. While preferred_tag is busy, assert the independently computed winner (bypass ONLY on equal tier + context).
    expected_busy_plain = other_tag if expect_bypass else preferred_tag
    reply2, hdr2, done2, end2 = probe_while_busy(preferred_tag, plain_auto, expected_busy_plain)
    expect(reply2["model"] == expected_busy_plain,
           f"busy {preferred_tag} expected {expected_busy_plain} (expect_bypass={expect_bypass}), got {reply2['model']}")
    expect((hdr2.get_all("x-flm-route") or []) == ["rules-only"], f"unexpected x-flm-route: {hdr2.get_all('x-flm-route')}")
    if expect_bypass:
        expect(done2 < end2, f"same-tier bypass did not overlap ({done2} vs {end2})")

    # 3. Busy preferred_tag + optional tools exercises both multi-candidate and singleton tool pools
    #    (including when only the non-preferred peer supports tools).
    st_tp, _, prev_tools = call(api, "POST", ROUTE, tools_auto)
    expect(st_tp == 200, f"idle tools preview failed: {st_tp} {prev_tools}")
    tool_elig = {c["id"] for c in (prev_tools.get("candidates") or []) if c.get("eligible")}
    expect(bool(tool_elig), f"expected at least one tool-eligible candidate: {prev_tools}")
    if len(tool_elig) == 1:
        expected_tools_tag = next(iter(tool_elig))
        expected_tools_rule = prev_tools.get("rule") or "single-candidate"
        expect_tools_overlap = expected_tools_tag != preferred_tag
    else:
        expect_tools_overlap = expect_bypass and (other_tag in tool_elig) and (preferred_tag in tool_elig)
        expected_tools_tag = (other_tag if expect_tools_overlap
                              else (preferred_tag if preferred_tag in tool_elig else prev_tools["model"]))
        expected_tools_rule = "rules-only"
    reply_t, hdr_t, done_t, end_t = probe_while_busy(preferred_tag, tools_auto, expected_tools_tag)
    expect(reply_t["model"] == expected_tools_tag,
           f"busy {preferred_tag} + tools expected {expected_tools_tag}, got {reply_t['model']}")
    expect((hdr_t.get_all("x-flm-route") or []) == [expected_tools_rule],
           f"busy + tools route header: {hdr_t.get_all('x-flm-route')} (expected {[expected_tools_rule]})")
    if expect_tools_overlap:
        expect(done_t < end_t, f"tools bypass did not overlap ({done_t} vs {end_t})")


@case(tier="manual", os_reviewed="the test reads its WAV fixture itself; routing is OS-neutral host code")
def q3_warm_r2t2_default_and_transcription(api: Api) -> None:
    """Warm r2t2 via /v1/audio/transcriptions preserves named/default audio-via-Chat while literal auto excludes r2t2.

    Manual: needs r2t2 installed and no -a sidecar, FLM_TEST_R2T2_AUDIO (and FLM_TEST_R2T2_MODEL).
    """
    wav_path = os.getenv("FLM_TEST_R2T2_AUDIO")
    r2t2_tag = os.getenv("FLM_TEST_R2T2_MODEL", "r2t2:1.7b")
    if not wav_path:
        raise Skip("set FLM_TEST_R2T2_AUDIO=<wav path> on a server with r2t2 installed and no -a sidecar")
    with open(wav_path, "rb") as f:
        wav_bytes = f.read()

    boundary = "----flmWp41R2t2Boundary"
    mp_body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{r2t2_tag}\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n"
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + wav_bytes + f"\r\n--{boundary}--\r\n".encode()
    mp_headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}

    # 1. Warm r2t2 via /v1/audio/transcriptions.
    st, _, raw = raw_request(api, "POST", "/v1/audio/transcriptions", mp_body, mp_headers)
    expect(st == 200, f"r2t2 transcription warm failed: {st} {raw[:300]!r}")

    audio_msgs = [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav_bytes).decode("ascii"), "format": "wav"}},
    ]}]

    # 2. Named and default Chat audio must still work after transcription warms R2T2.
    for model_field in ({"model": r2t2_tag}, {}, {"model": None}, {"model": "model-faker"}):
        selection = model_field.get("model", "(omitted)")
        payload = {**model_field, "messages": audio_msgs, "max_tokens": 128, "temperature": 0}
        st_c, hdr_c, raw_c = raw_request(api, "POST", CHAT, json.dumps(payload).encode())
        expect(st_c == 200 and not hdr_c.get_all("x-flm-route"),
               f"warm r2t2 chat {selection!r}: {st_c} {raw_c[:300]!r}")
        choice, = json.loads(raw_c)["choices"]
        expect(choice["finish_reason"] == "stop" and choice["message"]["content"].strip(),
               f"warm r2t2 chat {selection!r} returned no completed transcript")
        if auto_mode() == "on":
            st_r, hdr_r, raw_r = raw_request(api, "POST", ROUTE, json.dumps(payload).encode())
            body_r = json.loads(raw_r)
            expected_rule = "explicit" if selection == r2t2_tag else "default"
            expect(st_r == 200 and body_r.get("model") == r2t2_tag and body_r.get("rule") == expected_rule
                   and not hdr_r.get_all("x-flm-route"), f"warm r2t2 /v1/route {selection!r}: {st_r} {body_r}")

    if auto_mode() == "on":
        st_a, _, raw_a = raw_request(api, "POST", ROUTE, json.dumps({"model": "auto", "messages": audio_msgs}).encode())
        body_a = json.loads(raw_a)
        expect((st_a == 200 and body_a.get("model") != r2t2_tag) or (st_a in (400, 404) and body_a.get("error", {}).get("param") == "model"),
               f"literal auto audio /v1/route: {st_a} {body_a}")

    # 3. Transcription still succeeds afterward.
    st2, _, raw2 = raw_request(api, "POST", "/v1/audio/transcriptions", mp_body, mp_headers)
    expect(st2 == 200, f"r2t2 transcription follow-up failed: {st2} {raw2[:300]!r}")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def disjoint_capabilities_return_400(api: Api) -> None:
    """Q2: combined capabilities across models do not satisfy a request needing both on one candidate.

    Manual: needs a server started with --auto-model whose candidates split the capabilities,
    FLM_TEST_AUTO_MODEL=on and FLM_TEST_AUTO_DISJOINT=1.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_DISJOINT") != "1":
        raise Skip("set FLM_TEST_AUTO_MODEL=on FLM_TEST_AUTO_DISJOINT=1")
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Use a tool on this image."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PIXEL}},
        ]}],
        "tools": WEATHER_TOOLS,
        "tool_choice": "auto",
    }
    for path in (ROUTE, CHAT):
        status, _, body = call(api, "POST", path, payload)
        expect(status == 400 and body["error"]["param"] == "model", f"disjoint {path}: {status} {body}")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def pinned_named_promotion_vs_routed_deferred(api: Api) -> None:
    """F11: eligible named pinned Chat restores parent promotion before post-load validation, while auto Chat stays deferred.

    Manual: needs a warm dual-device (NPU and GPU) server started with --auto-model,
    FLM_TEST_AUTO_MODEL=on and FLM_TEST_AUTO_DUAL=1.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_DUAL") != "1" or os.getenv("FLM_TEST_NO_ENGINE") == "1":
        raise Skip("set FLM_TEST_AUTO_MODEL=on FLM_TEST_AUTO_DUAL=1 on a warm dual-device server")
    status, _, ps = call(api, "GET", "/api/ps")
    expect(status == 200, str(ps))
    by_dev = {m["details"].get("device"): m["name"] for m in ps["models"]}
    expect("npu" in by_dev and "gpu" in by_dev, f"expected both NPU and GPU warm: {by_dev}")
    npu_tag, gpu_tag = by_dev["npu"], by_dev["gpu"]

    # 1. Determine which warm resident Auto selects for post-slot validation, then make the OTHER resident default
    #    so the routed-promotion control always exercises its branch positively.
    # An unresolvable json_schema $ref passes media/request preflight and /v1/route, reaches
    # slot selection and named promotion, and fails at post-slot make_constraint() before
    # routed deferred promotion on both native NPU and HiPEP models.
    post_slot_msgs = user("Prove that there are infinitely many primes.")
    bad_schema_fmt = {
        "type": "json_schema",
        "json_schema": {"name": "bad_ref", "schema": {"$ref": "#/$defs/missing"}},
    }
    bad_base_payload = {
        "messages": post_slot_msgs,
        "max_tokens": 4,
        "response_format": bad_schema_fmt,
    }
    bad_auto_payload = {"model": "auto", **bad_base_payload}
    st_p, _, prev = call(api, "POST", ROUTE, bad_auto_payload)
    expect(st_p == 200 and prev.get("model") in (npu_tag, gpu_tag), f"routed preview failed: {st_p} {prev}")
    target_tag = prev["model"]
    elig_ids = {c["id"] for c in (prev.get("candidates") or []) if c.get("eligible") is True}
    expect(npu_tag in elig_ids and gpu_tag in elig_ids,
           f"post-slot schema failure must not filter warm residents before slot selection: {elig_ids}")
    initial_default = gpu_tag if target_tag == npu_tag else npu_tag

    if health_model(api) != initial_default:
        st_w, _, raw_w = raw_request(
            api, "POST", CHAT,
            json.dumps({"model": initial_default, "messages": user("Hi"), "max_tokens": 1, "temperature": 0, "think": False}).encode(),
        )
        expect(st_w == 200, f"failed to make {initial_default} default: {st_w} {raw_w[:200]!r}")
    expect(health_model(api) == initial_default, f"expected default {initial_default}, got {health_model(api)}")

    # Re-preview the exact failing payload AFTER changing default to prove Auto still targets
    # target_tag (!= initial_default), so eager routed promotion cannot hide behind a default flip.
    st_p2, _, prev2 = call(api, "POST", ROUTE, bad_auto_payload)
    expect(st_p2 == 200 and prev2.get("model") == target_tag and prev2.get("model") != initial_default,
           f"default change flipped Auto target away from {target_tag}: {st_p2} {prev2}")

    # Routed Chat that selects target_tag and fails post-slot make_constraint() must NOT promote target_tag.
    st_r, hdr_r, raw_r = raw_request(
        api, "POST", CHAT,
        json.dumps(bad_auto_payload).encode(),
    )
    body_r = json.loads(raw_r)
    err_r = body_r.get("error", {}).get("message", "")
    expect(st_r == 400 and bool(err_r), f"expected post-slot schema refusal, got {st_r} {raw_r[:200]!r}")
    expect(not hdr_r.get_all("x-flm-route"), "failed routed chat emitted x-flm-route")
    expect(health_model(api) == initial_default,
           f"failed routed chat promoted default from {initial_default} to {health_model(api)}")

    # 2. Eligible named pinned Chat on target_tag with the same post-slot failure restores parent promotion to target_tag.
    bad_named_payload = {"model": target_tag, **bad_base_payload}
    st_n, hdr_n, raw_n = raw_request(api, "POST", CHAT, json.dumps(bad_named_payload).encode())
    body_n = json.loads(raw_n)
    err_n = body_n.get("error", {}).get("message", "")
    expect(st_n == 400 and err_n == err_r,
           f"expected identical post-slot refusal on named path ({err_r!r}), got {st_n} {raw_n[:200]!r}")
    expect(not hdr_n.get_all("x-flm-route"), "failed named chat emitted x-flm-route")
    expect(health_model(api) == target_tag,
           f"eligible named pinned chat did not restore parent promotion to {target_tag}: got {health_model(api)}")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def two_model_pinned_handoff_and_unavailable_control(api: Api) -> None:
    """WP-71 Q1 two-model handoff: interleaved pinned tags stay pinned (even for the weaker peer with tool results)
    and an unknown pinned tag returns 404 without silently falling back to another eligible model (non-destructive).

    Manual: needs a warm dual-device (NPU and GPU) server started with --auto-model,
    FLM_TEST_AUTO_MODEL=on and FLM_TEST_AUTO_DUAL=1.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_DUAL") != "1" or os.getenv("FLM_TEST_NO_ENGINE") == "1":
        raise Skip("set FLM_TEST_AUTO_MODEL=on FLM_TEST_AUTO_DUAL=1 on a warm dual-device server")
    status, _, ps = call(api, "GET", "/api/ps")
    expect(status == 200, str(ps))
    by_dev = {m["details"].get("device"): m["name"] for m in ps["models"]}
    expect("npu" in by_dev and "gpu" in by_dev, f"expected both NPU and GPU warm: {by_dev}")
    npu_tag, gpu_tag = by_dev["npu"], by_dev["gpu"]

    # 1. Conversation A starts with literal "auto" and records its canonical tag.
    st_a1, hdr_a1, raw_a1 = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": "auto", "messages": user("Reply with A1."), "max_tokens": 8,
                    "temperature": 0, "think": False}).encode(),
    )
    expect(st_a1 == 200 and bool(hdr_a1.get_all("x-flm-route")), f"conv A turn 1 failed: {st_a1} {raw_a1[:200]!r}")
    tag_a = json.loads(raw_a1)["model"]
    expect(tag_a in (npu_tag, gpu_tag), f"conv A picked unexpected model {tag_a} (warm: {by_dev})")
    tag_b = gpu_tag if tag_a == npu_tag else npu_tag

    # 2. Conversation B pins the OTHER warm resident (which would NOT win fresh Auto) on a named tool-result turn;
    #    FLM must stay pinned to tag_b with no x-flm-route header.
    tool_result_msgs = [
        {"role": "user", "content": "Check status."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_pin_b", "type": "function", "function": {"name": "status", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_pin_b", "content": "OK"},
        {"role": "user", "content": "Reply with B1."},
    ]
    st_b, hdr_b, raw_b = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": tag_b, "messages": tool_result_msgs, "max_tokens": 8,
                    "temperature": 0, "think": False}).encode(),
    )
    expect(st_b == 200 and json.loads(raw_b).get("model") == tag_b,
           f"pinned conv B on {tag_b} failed or switched: {st_b} {raw_b[:200]!r}")
    expect(not hdr_b.get_all("x-flm-route"), "pinned conv B unexpectedly emitted x-flm-route")

    # 3. Conversation A continues pinned to tag_a right after B without losing its pin or emitting x-flm-route.
    conv_a_turn2 = [
        {"role": "user", "content": "Reply with A1."},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Reply with A2."},
    ]
    st_a2, hdr_a2, raw_a2 = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": tag_a, "messages": conv_a_turn2, "max_tokens": 8,
                    "temperature": 0, "think": False}).encode(),
    )
    expect(st_a2 == 200 and json.loads(raw_a2).get("model") == tag_a,
           f"pinned conv A turn 2 on {tag_a} failed or switched: {st_a2} {raw_a2[:200]!r}")
    expect(not hdr_a2.get_all("x-flm-route"), "pinned conv A turn 2 unexpectedly emitted x-flm-route")

    # 4. Unavailable pinned tag must fail with 404 on model and never silently fall back to an eligible peer.
    st_u, hdr_u, raw_u = raw_request(
        api, "POST", CHAT,
        json.dumps({"model": "no-such-pinned-wp71:1b", "messages": user("Hi"), "max_tokens": 4}).encode(),
    )
    body_u = json.loads(raw_u)
    expect(st_u == 404 and body_u.get("error", {}).get("param") == "model",
           f"unavailable pinned tag did not return 404 on model: {st_u} {raw_u[:200]!r}")
    expect(not hdr_u.get_all("x-flm-route"), "unavailable pinned tag emitted x-flm-route")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def tool_image_history_routing(api: Api) -> None:
    """Only route interleaved tool results to a model that preserves their order.

    Manual: needs --auto-model with --auto-models qwen3vl-it:4b,gemma4-it:e2b
    (FLM_TEST_TOOL_IMAGE_POOL=both) or gemma4-it:e2b alone (FLM_TEST_TOOL_IMAGE_POOL=e2b).
    """
    pool = os.getenv("FLM_TEST_TOOL_IMAGE_POOL")
    if pool not in ("both", "e2b"):
        raise Skip("requires an explicit tool-image routing pool")
    from test_images import RED_PNG, data_url, image_part
    qwen, gemma = "qwen3vl-it:4b", "gemma4-it:e2b"
    payload = api.body([{"role":"user", "content":"Name just the dominant color."},
                        {"role":"assistant", "content":None, "tool_calls":[{"id":"A", "type":"function",
                         "function":{"name":"camera", "arguments":"{}"}}]},
                        {"role":"tool", "tool_call_id":"A", "content":[image_part(data_url(RED_PNG)),
                         {"type":"text", "text":"Camera image."}]}], max_tokens=24, model="auto")
    def state():
        status, _, installed = call(api, "GET", "/v1/models?installed=true")
        expect(status == 200, str(installed))
        return ps_models(api), health_model(api), sorted(m["id"] for m in installed["data"])
    before = state()
    for path in (ROUTE, CHAT):
        for tag, param in [(gemma,"messages[2].content[1].text"),
                           ("qwen3vl-flash:4b","messages[2].content[0].image_url")]:
            status, _, body = call(api, "POST", path, dict(payload, model=tag, stream=True))
            expect(status == 400 and body["error"]["param"] == param, f"{path} {tag}: {status} {body}")
    expect(state() == before, "named refusal downloaded or changed a resident model")
    for choice in ({}, {"tool_choice":"none"}):
        for path in (ROUTE, CHAT):
            status, _, body = call(api, "POST", path, dict(payload, **choice), timeout=120)
            if pool == "both":
                expect(status == 200 and body.get("model") == qwen, f"{path}: {status} {body}")
                if path == ROUTE:
                    expect(body.get("rule") == "agent-below-target", f"expected Q2 agent-below-target on Tier 3 tool history: {body}")
                if path == CHAT:
                    expect("red" in body["choices"][0]["message"]["content"].lower(), str(body))
            else:
                expect(status == 400 and "ordered tool images" in body["error"]["message"], f"{path}: {status} {body}")
    if pool == "e2b":
        expect(state() == before, "auto refusal changed resident or installed models")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def candidate_context_fit_tool_history(api: Api) -> None:
    """WP-57: per-candidate exact context check for Qwen3.5 text/tool histories without mutating residency.

    Manual: needs a server started with --auto-model and a live engine, FLM_TEST_AUTO_MODEL=on,
    and a warm qwen3.5 resident.
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_NO_ENGINE") == "1" or os.getenv("FLM_TEST_AUTO_EMPTY") == "1":
        raise Skip("requires FLM_TEST_AUTO_MODEL=on with live engine")
    residents = ps_models(api)
    if not any(tag.startswith("qwen3.5") for tag in residents):
        raise Skip(f"requires a warm qwen3.5 resident, got {residents}")

    def archive_payload(count: int, model: str = "auto", max_tokens: int = 8,
                        user_prompt: str = "Acknowledge with just OK.") -> dict:
        tool = {
            "type": "function",
            "function": {
                "name": "archive",
                "description": "Store IDs.",
                "parameters": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}}},
            },
        }
        args = json.dumps({"ids": list(range(count))}, separators=(",", ":"))
        return {
            "model": model,
            "tools": [tool],
            "max_tokens": max_tokens,
            "think": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "user", "content": "Store the following sample IDs."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "archive", "arguments": args}}],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Stored."},
                {"role": "user", "content": user_prompt},
            ],
        }

    ps_before = ps_models(api)
    health_before = health_model(api)

    st4, _, prev4 = call(api, "POST", ROUTE, archive_payload(4))
    expect(st4 == 200, f"4-ID preview failed: {st4} {prev4}")
    cands4 = {c["id"]: c for c in prev4.get("candidates") or []}
    for tag in residents:
        if tag.startswith("qwen3.5") and tag in cands4:
            row = cands4[tag]
            expect(row.get("context_check") == "exact", f"{tag} should report exact context_check: {row}")
            expect(isinstance(row.get("prompt_tokens"), int) and row["prompt_tokens"] >= 300, str(row))
            expect(isinstance(row.get("max_output_tokens"), int) and row["max_output_tokens"] >= 8, str(row))

    # Media inputs must not advertise exact counts.
    tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
    st_img, _, prev_img = call(api, "POST", ROUTE, {
        "model": "auto",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tiny_png_b64}"}},
        ]}],
    })
    if st_img == 200:
        for row in prev_img.get("candidates") or []:
            expect(row.get("context_check") != "exact", f"media preview advertised exact count: {row}")

    # When every candidate is warm with exact context check at ctx <= 2048, the 640-ID history (~3415 tokens)
    # must refuse 404. If a peer is cold, warm qwen3.5 residents are still excluded while the cold peer stays
    # estimated (never substituting a warm resident's exact count).
    if cands4 and all((c.get("context_length") or 0) <= 2048 for c in cands4.values()):
        st640, _, prev640 = call(api, "POST", ROUTE, archive_payload(640))
        if all(c.get("context_check") == "exact" for c in cands4.values()):
            expect(st640 == 400, f"640-ID preview should refuse 400 when all exact at ctx<=2048, got {st640} {prev640}")
            st640_chat, _, chat640 = call(api, "POST", CHAT, archive_payload(640))
            expect(st640_chat == 400, f"640-ID auto chat should refuse 400 when all exact at ctx<=2048, got {st640_chat} {chat640}")
        else:
            expect(st640 == 200, f"640-ID preview with cold peer failed: {st640} {prev640}")
            cands640 = {c["id"]: c for c in prev640.get("candidates") or []}
            for tag in residents:
                if tag.startswith("qwen3.5") and tag in cands640:
                    expect(not cands640[tag].get("eligible") and cands640[tag].get("context_check") == "exact",
                           f"warm over-window resident {tag} was not excluded: {cands640[tag]}")
            for tag, row in cands640.items():
                if not row.get("warm"):
                    expect(row.get("context_check") != "exact", f"cold peer {tag} copied exact count: {row}")

    # Check preview state isolation BEFORE issuing any Chat turns (Chat may update default_model/caches).
    expect(ps_models(api) == ps_before and health_model(api) == health_before,
           f"context-fit previews mutated resident state: {ps_before}/{health_before} -> {ps_models(api)}/{health_model(api)}")

    # Single-warm NPU + cold GPU at ctx<=2048 with max_tokens=4096: both fit the prompt and clamp output,
    # so both remain eligible under symmetric clamping; /v1/route and auto Chat agree with HTTP 200
    # (picking the same model per WP-71 capability tiering without ping-ponging across turns).
    if "qwen3.5:4b" in residents and "qwen3.5-oga-hipep:9b" in cands4 and "qwen3.5-oga-hipep:9b" not in residents:
        if (cands4["qwen3.5:4b"].get("context_length") or 0) <= 2048 and (cands4["qwen3.5-oga-hipep:9b"].get("context_length") or 0) <= 2048:
            st_c_p, _, c_prev = call(api, "POST", ROUTE, archive_payload(4, model="auto", max_tokens=4096))
            expect(st_c_p == 200 and c_prev.get("model") in ("qwen3.5:4b", "qwen3.5-oga-hipep:9b"),
                   f"cold-peer over-budget preview wrong: {st_c_p} {c_prev}")
            c_rows = {c["id"]: c for c in c_prev.get("candidates") or []}
            expect(c_rows["qwen3.5:4b"].get("eligible") and c_rows["qwen3.5-oga-hipep:9b"].get("eligible"), str(c_rows))
            st_c_chat, _, c_chat = call(api, "POST", CHAT, archive_payload(4, model="auto", max_tokens=4096), timeout=api.timeout)
            expect(st_c_chat == 200 and c_chat.get("model") == c_prev.get("model"),
                   f"cold-peer over-budget auto chat wrong: {st_c_chat} {c_chat}")

    # Reconcile 4-ID preview exact counts with real named and auto Chat execution (SOL-06 / HYDROGEN-3).
    st4_auto, _, chat4_auto = call(api, "POST", CHAT, archive_payload(4, model="auto"), timeout=api.timeout)
    expect(st4_auto == 200 and chat4_auto.get("model") in cands4, f"4-ID auto chat failed: {st4_auto} {chat4_auto}")
    for tag in sorted(t for t in residents if t.startswith("qwen3.5") and t in cands4):
        st_n, _, chat_n = call(api, "POST", CHAT, archive_payload(4, model=tag), timeout=api.timeout)
        expect(st_n == 200 and chat_n.get("model") == tag, f"4-ID named chat failed on {tag}: {st_n} {chat_n}")
        pt = (chat_n.get("usage") or {}).get("prompt_tokens")
        expect(isinstance(pt, int) and cands4[tag]["prompt_tokens"] - 4 == pt,
               f"4-ID count mismatch on {tag}: preview={cands4[tag]['prompt_tokens']} vs usage={pt}")

    # Mixed-fit boundary check when both calibrated Qwen3.5 backends are warm at ctx==2048.
    if {"qwen3.5:4b", "qwen3.5-oga-hipep:9b"} <= set(residents) and all((c.get("context_length") or 0) == 2048 for c in cands4.values()):
        st_mf_p, _, mf_prev = call(api, "POST", ROUTE, archive_payload(365, model="auto", max_tokens=8))
        expect(st_mf_p == 200 and mf_prev.get("model") == "qwen3.5:4b", f"mixed-fit preview wrong: {st_mf_p} {mf_prev}")
        mf_cands = {c["id"]: c for c in mf_prev.get("candidates") or []}
        expect(mf_cands["qwen3.5:4b"].get("eligible") and not mf_cands["qwen3.5-oga-hipep:9b"].get("eligible"), str(mf_cands))
        st_mf_gpu, _, _ = call(api, "POST", CHAT, archive_payload(365, model="qwen3.5-oga-hipep:9b", max_tokens=8), timeout=api.timeout)
        expect(st_mf_gpu == 400, f"expected named GPU 400 on 365-ID fixture, got {st_mf_gpu}")
        st_mf_chat, _, mf_chat = call(api, "POST", CHAT, archive_payload(365, model="auto", max_tokens=8), timeout=api.timeout)
        expect(st_mf_chat == 200 and mf_chat.get("model") == "qwen3.5:4b", f"mixed-fit auto chat failed: {st_mf_chat} {mf_chat}")

        # Cross-backend clamp parity: at 355 IDs both prompts fit ctx=2048 (offered > 0),
        # so max_tokens=4096 clamps to offered output on BOTH GPU and NPU — /v1/route, named GPU,
        # named NPU, and auto Chat all succeed with HTTP 200 and finish_reason="length".
        long_reply_prompt = "Count from 1 to 100 separated by commas."
        st_ob_p, _, ob_prev = call(api, "POST", ROUTE, archive_payload(355, model="auto", max_tokens=4096, user_prompt=long_reply_prompt))
        expect(st_ob_p == 200 and ob_prev.get("model") in ("qwen3.5:4b", "qwen3.5-oga-hipep:9b"),
               f"over-budget preview wrong: {st_ob_p} {ob_prev}")
        ob_cands = {c["id"]: c for c in ob_prev.get("candidates") or []}
        expect(ob_cands["qwen3.5:4b"].get("eligible") and 0 < (ob_cands["qwen3.5:4b"].get("max_output_tokens") or 0) < 4096, str(ob_cands))
        expect(ob_cands["qwen3.5-oga-hipep:9b"].get("eligible") and 0 < (ob_cands["qwen3.5-oga-hipep:9b"].get("max_output_tokens") or 0) < 4096, str(ob_cands))
        st_ob_gpu, _, ob_gpu = call(api, "POST", CHAT, archive_payload(355, model="qwen3.5-oga-hipep:9b", max_tokens=4096, user_prompt=long_reply_prompt), timeout=api.timeout)
        expect(st_ob_gpu == 200 and ob_gpu.get("model") == "qwen3.5-oga-hipep:9b", f"expected named GPU 200 on clamped max_tokens=4096: {st_ob_gpu} {ob_gpu}")
        expect(ob_gpu["choices"][0].get("finish_reason") == "length", f"expected named GPU finish_reason=length: {ob_gpu}")
        st_ob_npu, _, ob_npu = call(api, "POST", CHAT, archive_payload(355, model="qwen3.5:4b", max_tokens=4096, user_prompt=long_reply_prompt), timeout=api.timeout)
        expect(st_ob_npu == 200 and ob_npu.get("model") == "qwen3.5:4b", f"expected named NPU 200 on clamped max_tokens=4096: {st_ob_npu} {ob_npu}")
        expect(ob_npu["choices"][0].get("finish_reason") == "length", f"expected named NPU finish_reason=length: {ob_npu}")
        st_ob_auto, _, ob_auto = call(api, "POST", CHAT, archive_payload(355, model="auto", max_tokens=4096, user_prompt=long_reply_prompt), timeout=api.timeout)
        expect(st_ob_auto == 200 and ob_auto.get("model") in ("qwen3.5:4b", "qwen3.5-oga-hipep:9b"), f"expected auto Chat 200 on clamped max_tokens=4096: {st_ob_auto} {ob_auto}")
        expect(ob_auto["choices"][0].get("finish_reason") == "length", f"expected auto Chat finish_reason=length: {ob_auto}")


@case(tier="variant", os_reviewed=OS_REVIEWED)
def wp75_protocol_parity_and_novice_warnings(api: Api) -> None:
    """WP-75: model='auto' works on /v1/messages & /v1/responses (JSON + SSE), emits x-flm-warning on
    thinking.budget_tokens fallback, applies CJK cold estimation, returns 400 on hard capability
    mismatch when >=1 chat model is installed, and resets headers cleanly across keep-alive reuse.

    CI runs it on the api suite's rules-only --auto-model server (suites/api.py AUTO_MODEL_CASES).
    """
    if auto_mode() != "on" or os.getenv("FLM_TEST_AUTO_EMPTY") == "1" or os.getenv("FLM_TEST_NO_ENGINE") == "1":
        raise Skip("requires FLM_TEST_AUTO_MODEL=on with >=1 installed model and live engine")

    # 1. CJK cold estimate & warnings[] field on /v1/route.
    st_zh, _, body_zh = call(api, "POST", ROUTE, {
        "model": "auto",
        "messages": [{"role": "user", "content": "\u4e2d" * 3000}],
    })
    expect(st_zh == 200, f"/v1/route CJK failed: {st_zh} {body_zh}")
    expect(isinstance(body_zh.get("warnings"), list), f"/v1/route missing warnings array: {body_zh}")
    # When a public-diagnostic Qwen3 resident is warm, evaluate_auto_route replaces the
    # byte heuristic with that resident's tokenizer count (1 token per "\u4e2d" + 4 per message)
    # while keeping prompt_tokens_exact=False. The 4500 floor applies to the cold byte heuristic.
    warm_qwen3_diag = any(
        (name or "").startswith(("qwen3:", "qwen3-it:", "qwen3-tk:", "deepseek-r1-0528:"))
        for name in ps_models(api)
    )
    if not body_zh["signals"].get("prompt_tokens_exact"):
        floor = 3000 if warm_qwen3_diag else 4500
        expect(body_zh["signals"]["estimated_prompt_tokens"] >= floor,
               f"CJK estimate below expected floor {floor} (warm_qwen3_diag={warm_qwen3_diag}): {body_zh['signals']}")

    # 2. Anthropic /v1/messages non-stream + stream with model="auto".
    st_m, hdr_m, raw_m = raw_request(
        api, "POST", "/v1/messages",
        json.dumps({"model": "auto", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok"}]}).encode(),
        {"Origin": "http://localhost:3000"},
    )
    body_m = json.loads(raw_m)
    expect(st_m == 200 and body_m.get("model") and body_m["model"] != "auto", f"/v1/messages auto: {st_m} {body_m}")
    expect(bool(hdr_m.get("x-flm-route")), f"/v1/messages auto missing x-flm-route: {dict(hdr_m.items())}")
    expect(not hdr_m.get("x-flm-warning"), f"/v1/messages plain auto emitted unexpected warning: {dict(hdr_m.items())}")
    expect("x-flm-route" in (hdr_m.get("Access-Control-Expose-Headers") or ""),
           f"/v1/messages auto did not expose x-flm-route: {dict(hdr_m.items())}")

    st_ms, hdr_ms, raw_ms = raw_request(
        api, "POST", "/v1/messages",
        json.dumps({"model": "auto", "max_tokens": 16, "stream": True,
                    "messages": [{"role": "user", "content": "Say ok"}]}).encode(),
    )
    expect(st_ms == 200 and bool(hdr_ms.get("x-flm-route")), f"/v1/messages SSE auto: {st_ms} {raw_ms[:200]!r}")
    expect(b'"model":"auto"' not in raw_ms and b'"model": "auto"' not in raw_ms,
           f"/v1/messages SSE leaked literal auto: {raw_ms[:300]!r}")
    expect(b"event: message_start" in raw_ms and b"event: message_stop" in raw_ms,
           f"/v1/messages SSE missing events: {raw_ms[:300]!r}")

    # WP-83: /v1/responses never read `backend`; choosing again after the wait must not start to.
    st_b, _, body_b = call(api, "POST", "/v1/responses",
                           {"model": "auto", "input": "Say ok", "max_output_tokens": 16, "backend": "no-such-backend"},
                           timeout=api.timeout)
    expect(st_b == 200, f"/v1/responses auto with a field it ignores: {st_b} {body_b}")

    # 3. Invalid Anthropic budget_tokens with stream=True still returns Anthropic JSON 400 (never 404 or SSE).
    st_bad, hdr_bad, raw_bad = raw_request(
        api, "POST", "/v1/messages",
        json.dumps({"model": "auto", "max_tokens": 2048, "stream": True,
                    "thinking": {"type": "enabled", "budget_tokens": 1023},
                    "messages": [{"role": "user", "content": "Hi"}]}).encode(),
    )
    body_bad = json.loads(raw_bad)
    expect(st_bad == 400 and body_bad.get("type") == "error", f"/v1/messages invalid budget: {st_bad} {body_bad}")
    expect(not hdr_bad.get("x-flm-route") and not hdr_bad.get("x-flm-warning"),
           f"400 error emitted route/warning header: {dict(hdr_bad.items())}")

    # 4. Valid Anthropic thinking.budget_tokens on auto: 200 everywhere, x-flm-warning when non-Qwen3-NPU chosen.
    st_tb, hdr_tb, raw_tb = raw_request(
        api, "POST", "/v1/messages",
        json.dumps({"model": "auto", "max_tokens": 2048,
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                    "messages": [{"role": "user", "content": "Reply with 4."}]}).encode(),
        {"Origin": "http://localhost:3000"},
    )
    body_tb = json.loads(raw_tb)
    expect(st_tb == 200 and body_tb.get("model") and body_tb["model"] != "auto",
           f"/v1/messages thinking.budget_tokens auto failed: {st_tb} {body_tb}")
    chosen_tb = body_tb["model"]
    if chosen_tb.startswith("qwen3:"):
        expect(not hdr_tb.get("x-flm-warning"),
               f"unexpected warning on Qwen3 NPU model {chosen_tb}: {dict(hdr_tb.items())}")
    else:
        warn = hdr_tb.get("x-flm-warning") or ""
        expect(warn.startswith("thinking_budget_ignored:"),
               f"expected thinking_budget_ignored warning on {chosen_tb}, got {warn!r}")
        expect("x-flm-warning" in (hdr_tb.get("Access-Control-Expose-Headers") or ""),
               f"x-flm-warning not exposed in CORS: {dict(hdr_tb.items())}")

    # 4b. Pre-routing validation on /v1/messages and /v1/responses returns native 400 before pool checks.
    st_m_bad_img, _, raw_m_bad_img = raw_request(
        api, "POST", "/v1/messages",
        json.dumps({"model": "auto", "max_tokens": 16,
                    "messages": [{"role": "user", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}
                    ]}]}).encode(),
    )
    body_m_bad_img = json.loads(raw_m_bad_img)
    expect(st_m_bad_img == 400 and body_m_bad_img.get("type") == "error",
           f"/v1/messages empty image data should be Anthropic 400: {st_m_bad_img} {body_m_bad_img}")

    st_r_empty, _, raw_r_empty = raw_request(
        api, "POST", "/v1/responses",
        json.dumps({"model": "auto", "input": [{"type": "reasoning", "summary": []}]}).encode(),
    )
    body_r_empty = json.loads(raw_r_empty)
    expect(st_r_empty == 400 and "error" in body_r_empty,
           f"/v1/responses empty converted messages should be 400: {st_r_empty} {body_r_empty}")

    # 5. OpenAI /v1/responses non-stream + stream + invalid stream type with model="auto".
    st_r, hdr_r, raw_r = raw_request(
        api, "POST", "/v1/responses",
        json.dumps({"model": "auto", "input": "Say ok", "max_output_tokens": 16}).encode(),
    )
    body_r = json.loads(raw_r)
    expect(st_r == 200 and body_r.get("model") and body_r["model"] != "auto",
           f"/v1/responses auto: {st_r} {body_r}")
    expect(bool(hdr_r.get("x-flm-route")), f"/v1/responses auto missing x-flm-route: {dict(hdr_r.items())}")

    st_rs, hdr_rs, raw_rs = raw_request(
        api, "POST", "/v1/responses",
        json.dumps({"model": "auto", "input": "Say ok", "max_output_tokens": 16, "stream": True}).encode(),
    )
    expect(st_rs == 200 and bool(hdr_rs.get("x-flm-route")), f"/v1/responses SSE auto: {st_rs} {raw_rs[:200]!r}")
    expect(b'"model":"auto"' not in raw_rs and b'"model": "auto"' not in raw_rs,
           f"/v1/responses SSE leaked literal auto: {raw_rs[:300]!r}")
    expect(b"event: response.created" in raw_rs and
           (b"event: response.completed" in raw_rs or b"event: response.incomplete" in raw_rs),
           f"/v1/responses SSE missing events: {raw_rs[:300]!r}")

    st_rb, _, raw_rb = raw_request(
        api, "POST", "/v1/responses",
        json.dumps({"model": "auto", "input": "hi", "stream": "true"}).encode(),
    )
    body_rb = json.loads(raw_rb)
    expect(st_rb == 400 and body_rb.get("error", {}).get("param") == "stream",
           f"/v1/responses bad stream type: {st_rb} {body_rb}")

    # 6. Keep-alive header isolation: routed warning request followed by named request on same socket.
    parsed = urlsplit(api.url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=api.timeout)
    try:
        conn.request("POST", "/v1/messages", body=json.dumps({
            "model": "auto", "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "Say ok."}],
        }).encode(), headers={"Content-Type": "application/json", "Origin": "http://localhost:3000"})
        r1 = conn.getresponse()
        b1 = json.loads(r1.read())
        expect(r1.status == 200 and b1.get("model") and b1["model"] != "auto", f"keep-alive req1: {r1.status} {b1}")

        conn.request("POST", "/v1/messages", body=json.dumps({
            "model": b1["model"], "max_tokens": 16,
            "messages": [{"role": "user", "content": "Say ok."}],
        }).encode(), headers={"Content-Type": "application/json", "Origin": "http://localhost:3000"})
        r2 = conn.getresponse()
        b2 = json.loads(r2.read())
        expect(r2.status == 200, f"keep-alive req2: {r2.status} {b2}")
        expect(not r2.getheader("x-flm-route") and not r2.getheader("x-flm-warning"),
               f"keep-alive req2 leaked route/warning headers: {r2.getheaders()}")
        expect("x-flm-warning" not in (r2.getheader("Access-Control-Expose-Headers") or ""),
               f"keep-alive req2 leaked x-flm-warning in CORS: {r2.getheaders()}")
    finally:
        conn.close()


# A first turn of about 11,000 tokens: above the 8,192 that an auto request may not unload, below
# the 32,768 that protect a model from a request that names another one.
LONG_FACTS = " ".join(f"Item {i}: shelf {i * 7 % 97} holds {i * 13 % 89} boxes." for i in range(700))


def keep_in_use_other(api: Api) -> str:
    other = os.getenv("FLM_TEST_AUTO_OTHER", "")
    if auto_mode() != "on" or os.getenv("FLM_TEST_NO_ENGINE") == "1" or not other or other == api.model:
        raise Skip("set FLM_TEST_AUTO_MODEL=on and FLM_TEST_AUTO_OTHER=<tag> on a server with one model slot")
    return other


def auto_payloads(thinking: bool = False) -> list[tuple[str, dict[str, Any]]]:
    short = [{"role": "user", "content": "Name a color."}]
    messages = {"model": "auto", "messages": short, "max_tokens": 16}
    rows = [
        (CHAT, {"model": "auto", "messages": short, "max_tokens": 16, "temperature": 0}),
        ("/v1/messages", messages),
        ("/v1/responses", {"model": "auto", "input": "Name a color.", "max_output_tokens": 16}),
    ]
    if thinking:
        rows.append(("/v1/messages", {**messages, "max_tokens": 2048,
                                      "thinking": {"type": "enabled", "budget_tokens": 1024}}))
    return rows


def named_turn(api: Api, model: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    status, _, body = call(api, "POST", CHAT,
                           {"model": model, "messages": messages, "max_tokens": 16, "temperature": 0, "think": False},
                           timeout=api.timeout)
    expect(status == 200, f"named turn on {model}: {status} {body}")
    return body


@case(tier="manual", os_reviewed=OS_REVIEWED)
def auto_keeps_model_in_use(api: Api) -> None:
    """An auto request on any of the three routes uses the loaded model that another conversation is using.

    Manual: needs a server with one model slot started with --auto-model, FLM_TEST_AUTO_MODEL=on and
    FLM_TEST_AUTO_OTHER=<installed chat model Auto would rather use than <model>>.
    """
    other = keep_in_use_other(api)
    first = [{"role": "user", "content": LONG_FACTS + " How many boxes are on the shelf of item 5?"}]
    turn1 = named_turn(api, api.model, first)
    expect(turn1["usage"]["prompt_tokens"] >= 8192, f"the first turn is too short: {turn1['usage']}")

    status, _, preview = call(api, "POST", ROUTE, {"model": "auto", "messages": user("Name a color.")},
                              timeout=api.timeout)
    expect(status == 200 and preview.get("model") == api.model, f"preview left the loaded model: {status} {preview}")
    reasons = {c["id"]: c.get("rejected_reason") for c in preview.get("candidates", [])}
    expect(reasons.get(other) == "residency:hot_context", f"{other} is not held back by the protection: {reasons}")

    for path, payload in auto_payloads():
        status, _, body = call(api, "POST", path, payload, timeout=api.timeout)
        expect(status == 200 and body.get("model") == api.model, f"auto on {path}: {status} {body}")
        expect(ps_models(api) == [api.model], f"auto on {path} unloaded the model in use: {ps_models(api)}")

    again = named_turn(api, api.model, first + [turn1["choices"][0]["message"],
                                                {"role": "user", "content": "And item 6?"}])
    cached = again["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    expect(cached >= 8192, f"the first conversation lost its cache: {again['usage']}")

    # A request that names a model keeps today's rule and replaces it.
    named_turn(api, other, user("Name a color."))
    expect(ps_models(api) == [other], f"the named request did not replace {api.model}: {ps_models(api)}")


@case(tier="manual", os_reviewed=OS_REVIEWED)
def auto_during_first_turn(api: Api) -> None:
    """An auto request that arrives during another conversation's first turn still gets the loaded model.

    Auto chooses before the request waits, when the running turn's tokens are not counted yet. The second choice
    starts again from the client's body, so every protocol is checked both as one reply and as a stream.

    Manual: needs the same server and variables as auto_keeps_model_in_use.
    """
    other = keep_in_use_other(api)
    first = [{"role": "user", "content": LONG_FACTS + " How many boxes are on the shelf of item 5?"}]
    last_event = {CHAT: "data: [DONE]", "/v1/messages": "event: message_stop", "/v1/responses": "event: response.completed"}
    streamed = [(path, {**payload, "stream": True}) for path, payload in auto_payloads()]
    for path, payload in auto_payloads(thinking=True) + streamed:
        # Start from a loaded model that holds next to nothing: replace it, then load it again.
        named_turn(api, other, user("Hi"))
        named_turn(api, api.model, user("Hi"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            turn = pool.submit(named_turn, api, api.model, first)
            time.sleep(1.5)
            expect(not turn.done(), "the first turn ended before the auto request was sent")
            status, headers, body = call(api, "POST", path, payload, timeout=api.timeout)
            turn.result()
        what = f"auto on {path}{' (stream)' if payload.get('stream') else ''} during a first turn"
        expect(status == 200, f"{what}: {status} {body}")
        if payload.get("stream"):  # the events arrive as one text
            expect(f'"model":"{api.model}"' in body and last_event[path] in body, f"{what}: {body[:400]} ... {body[-400:]}")
        else:
            expect(body.get("model") == api.model, f"{what}: {body}")
        expect(headers.get("x-flm-route"), f"{what}: no x-flm-route header: {headers}")
        expect(ps_models(api) == [api.model], f"{what} unloaded the model in use: {ps_models(api)}")


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
