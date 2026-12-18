#!/usr/bin/env python3
"""Image parts: a usable image reaches the model, anything else gets a 400.

An ``image_url`` part the server could not use used to be dropped without a
word: the request got a 200 and the model answered about an image it never saw.
Malformed parts (no ``url``, ``image_url`` given as a string, non-base64 data,
an http URL) got a 500 instead. Now every image is checked before generation
starts, and one that is not a PNG, JPEG or WebP image the server can decode,
within the pixel limit, refuses the whole request with an OpenAI style 400
naming the problem. Typed images are accepted in user messages and in bound tool results on
verified model packages; a legacy top-level tool image remains invalid.

The refusals happen before the model sees anything, so those cases run on any
model. The cases that check an image reaches the model need a vision model:
they send a red and a blue image, and skip when the model cannot name the
colours of a red and a blue PNG (a text model may well guess "red", but not
both). Two colours also keep a dropped image from passing on a lucky guess.

All images are built here, so the module needs only the standard library.

Usage::

    python3 test_images.py <model> [--endpoint URL] [-k NAME] [-v]
"""

from __future__ import annotations

import base64
import json
import re
import struct
import zlib
from typing import Any

import flm_api
from flm_api import Api, case, expect

QUESTION = "What color is this image? Answer in one word."


# ---------------------------------------------------------------- images


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png(width: int, height: int, rgb: tuple[int, int, int] = (255, 0, 0), *, pixels: bool = True) -> bytes:
    """A solid-colour 8-bit RGB PNG. Without ``pixels`` the IDAT is empty: only the header is honest."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = (b"\0" + bytes(rgb) * width) * height if pixels else b""
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


RED_PNG = png(64, 64)
BLUE_PNG = png(64, 64, (0, 0, 255))
# Solid red 64x64 JPEG, generated once so the suite needs no image library.
RED_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAYEBQYFBAYGBQYHBwYIChAKCgkJChQODwwQFxQYGBcUFhYaHSUfGhsjHBYWICwgIyYn"
    "KSopGR8tMC0oMCUoKSj/2wBDAQcHBwoIChMKChMoGhYaKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo"
    "KCgoKCgoKCj/wAARCABAAEADASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAf/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QA"
    "FgEBAQEAAAAAAAAAAAAAAAAAAAYI/8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAwDAQACEQMRAD8AnQCOaRAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAf//Z"
)
# 64 x 64 solid red / blue, lossless WebP (ffmpeg -c:v libwebp -lossless 1)
RED_WEBP = base64.b64decode("UklGRiIAAABXRUJQVlA4TBUAAAAvP8APAAcQ9Y/+B4CE8P+9FtH/1A8A")
BLUE_WEBP = base64.b64decode("UklGRiIAAABXRUJQVlA4TBUAAAAvP8APAAcQ0f/+B4CE8P+9FtH/1A8A")
GIF = (b"GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\x00\x00\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00"
       b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;")
BMP = (b"BM" + struct.pack("<IHHI", 58, 0, 0, 54) + struct.pack("<IiiHHIIiiII", 40, 1, 1, 1, 24, 0, 4, 0, 0, 0, 0)
       + b"\x00\x00\xff\x00")
TIFF = b"II*\x00\x08\x00\x00\x00" + b"\x00" * 16


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def data_url(data: bytes, media_type: str = "image/png") -> str:
    return f"data:{media_type};base64,{b64(data)}"


def image_part(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def ask(*parts: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"role": "user", "content": [{"type": "text", "text": QUESTION}, *parts]}]


# ---------------------------------------------------------------- checks


def expect_400(api: Api, messages: list[dict[str, Any]], message_part: str, *,
               param: str | None = None, **fields: Any) -> None:
    """Refused with an OpenAI style 400 that names the problem, streaming too, before any chunk."""
    def check(status: int, reply: dict[str, Any]) -> None:
        expect(status == 400, f"expected HTTP 400, got {status}: {reply}")
        err = reply.get("error")
        expect(isinstance(err, dict), f"error body is not an object: {reply}")
        expect(err.get("type") == "invalid_request_error", f"error type is {err.get('type')!r}")
        expect(message_part in str(err.get("message")), f"message {err.get('message')!r} lacks {message_part!r}")
        if param is not None:
            expect(err.get("param") == param, f"expected param {param!r}, got {err.get('param')!r}")

    body = api.body(messages, max_tokens=8, **fields)
    resp = api.post(body)
    check(resp.status, resp.body)
    s = api.stream(body)
    check(s.status, s.error or {})
    expect(not s.chunks and not s.done, "streaming: SSE was sent before the rejection")


def answer(api: Api, messages: list[dict[str, Any]]) -> str:
    return str(api.ok(api.body(messages, max_tokens=16))["message"].get("content") or "")


QWEN_OGA_TOOL_IMAGE_MODELS = {
    "qwen3.5-oga-hipep:9b",
    "qwen3.6-oga-hipep:27b",
    "qwen3.6-oga-hipep:35b-a3b",
    "qwen3.8-oga-hipep:27b",
    "qwen4-oga-hipep:35b-a3b",
}
TOOL_IMAGE_MODELS = {"qwen3vl-it:4b", "gemma4-it:e2b"} | QWEN_OGA_TOOL_IMAGE_MODELS


def color_word(text: str, color: str) -> bool:
    return re.search(rf"\b{color}\b", text.lower()) is not None


def red_blue(red: str, blue: str) -> bool:
    return (color_word(red, "red") and not color_word(red, "blue")
            and color_word(blue, "blue") and not color_word(blue, "red"))


def names_colours(api: Api, red_url: str, blue_url: str) -> tuple[bool, str]:
    """Whether the model names both colours right, and what it said."""
    red = answer(api, ask(image_part(red_url)))
    blue = answer(api, ask(image_part(blue_url)))
    ok = "red" in red.lower() and "blue" not in red.lower() and "blue" in blue.lower() and "red" not in blue.lower()
    return ok, f"red image -> {red!r}, blue image -> {blue!r}"


def require_vision(api: Api) -> None:
    """Skip unless the model sees PNGs: a text model answers 200 but cannot tell a red one from a blue one."""
    ok, said = names_colours(api, data_url(RED_PNG), data_url(BLUE_PNG))
    if not ok:
        raise flm_api.Skip(f"the model cannot name the colours of PNG images (not a vision model?): {said}")


def expect_seen(api: Api, red_url: str, blue_url: str) -> None:
    require_vision(api)
    ok, said = names_colours(api, red_url, blue_url)
    expect(ok, f"the images did not reach the model: {said}")


# ---------------------------------------------------------------- accepted


@case(tier="variant")
def webp_data_url(api: Api) -> None:
    """A WebP data URL reaches the model (only png/jpeg prefixes used to be recognised)."""
    expect_seen(api, data_url(RED_WEBP, "image/webp"), data_url(BLUE_WEBP, "image/webp"))


@case(tier="variant")
def media_type_any_case(api: Api) -> None:
    """Media types are case-insensitive: data:image/PNG reaches the model."""
    expect_seen(api, data_url(RED_PNG, "image/PNG"), data_url(BLUE_PNG, "IMAGE/png"))


@case(tier="variant")
def bare_base64(api: Api) -> None:
    """Bare base64 without a data: prefix is still accepted."""
    expect_seen(api, b64(RED_WEBP), b64(BLUE_WEBP))


# ---------------------------------------------------------------- refused


@case(tier="variant", scope="once")
def unsupported_formats(api: Api) -> None:
    """GIF, BMP and TIFF are refused by name."""
    for data, media_type, name in ((GIF, "image/gif", "GIF"), (BMP, "image/bmp", "BMP"), (TIFF, "image/tiff", "TIFF")):
        expect_400(api, ask(image_part(data_url(data, media_type))), f"unsupported image format {name}")


@case(tier="variant", scope="once")
def truncated_png(api: Api) -> None:
    """A PNG cut short."""
    expect_400(api, ask(image_part(data_url(RED_PNG[: len(RED_PNG) // 2]))), "truncated or corrupt")


@case(tier="variant", scope="once")
def not_an_image(api: Api) -> None:
    """Bytes that are no image at all."""
    junk = bytes((i * 151 + 7) % 256 for i in range(2048))
    expect_400(api, ask(image_part(data_url(junk))), "not a PNG, JPEG or WebP image")


@case(tier="variant", scope="once")
def over_pixel_limit(api: Api) -> None:
    """An image larger than the pixel limit is refused from its header, before any decoding."""
    expect_400(api, ask(image_part(data_url(png(20000, 20000, pixels=False)))), "over the limit")


@case(tier="variant", scope="once")
def empty_url(api: Api) -> None:
    expect_400(api, ask(image_part("")), "is empty")


@case(tier="variant", scope="once")
def not_base64(api: Api) -> None:
    expect_400(api, ask(image_part("data:image/png;base64,!!!not*base64###")), "not valid base64")


@case(tier="variant", scope="once")
def remote_url(api: Api) -> None:
    """http(s) URLs are not fetched."""
    expect_400(api, ask(image_part("https://example.com/cat.png")), "remote image URLs are not supported",
               param="messages[0].content[1].image_url.url")
    expect_400(api, ask(image_part("file:///not-a-local-input.png")), "not valid base64",
               param="messages[0].content[1].image_url.url")


@case(tier="variant", scope="once")
def malformed_parts(api: Api) -> None:
    """image_url without url, image_url as a string, a non-image or non-base64 data URL."""
    expect_400(api, ask({"type": "image_url", "image_url": {}}), "'image_url.url' is missing")
    expect_400(api, ask({"type": "image_url", "image_url": data_url(RED_PNG)}), "'image_url' must be an object")
    expect_400(api, ask(image_part(data_url(b"hello world", "text/plain"))), "is not an image")
    expect_400(api, ask(image_part("data:image/png,abc")), "must be base64-encoded")


@case(tier="variant", scope="once")
def image_outside_user_message(api: Api) -> None:
    """Images in a system or assistant message."""
    system = [{"role": "system", "content": [{"type": "text", "text": "Be brief."}, image_part(data_url(RED_PNG))]},
              {"role": "user", "content": "What color is the image?"}]
    expect_400(api, system, "images are only supported in user or tool messages")
    assistant = [{"role": "user", "content": "Hi."},
                 {"role": "assistant", "content": [image_part(data_url(RED_PNG))]},
                 {"role": "user", "content": "What color was it?"}]
    expect_400(api, assistant, "images are only supported in user or tool messages")


@case(tier="variant", guards="#1326")
def tool_image_content_parts(api: Api) -> None:
    """A tool image must affect vision after a matched assistant tool call."""
    if api.model not in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("this model does not support tool-result images")
    tool = {"type": "function", "function": {"name": "read_image", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}

    def tool_answer(image: bytes, mime: str = "image/png") -> str:
        messages = [
            {"role": "user", "content": QUESTION},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_image_1", "type": "function",
                "function": {"name": "read_image", "arguments": '{"path":"test.png"}'}}]},
            {"role": "tool", "tool_call_id": "call_image_1", "content": [
                {"type": "text", "text": "Image returned: "}, image_part(data_url(image, mime))]},
        ]
        return str(api.ok(api.body(messages, max_tokens=64, tools=[tool], tool_choice="none"))
                   ["message"].get("content") or "")

    red, blue = tool_answer(RED_PNG).lower(), tool_answer(BLUE_PNG).lower()
    expect(red_blue(red, blue),
           f"tool images did not affect vision: red -> {red!r}, blue -> {blue!r}")

    for mime in ("image/jpeg", "image/jpg"):
        expect(red_blue(tool_answer(RED_JPEG, mime), blue), f"{mime} tool pixels did not reach the model")


@case(tier="core", guards="#1326")
def tool_image_wrong_call_id(api: Api) -> None:
    messages = [{"role": "assistant", "content": None, "tool_calls": [{"id": "A", "type": "function",
                 "function": {"name": "camera", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "B", "content": [image_part(data_url(RED_PNG))]}]
    expect_400(api, messages, "preceding assistant turn", param="messages[1].tool_call_id")


@case(tier="variant", guards="#1326")
def tool_image_layout(api: Api) -> None:
    """Text-first packages refuse interleaving; ordered Qwen3-VL renders it."""
    if api.model not in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("requires a tool-image model package")
    parts = [image_part(data_url(RED_PNG)), {"type": "text", "text": "first"}, image_part(data_url(BLUE_PNG))]
    messages = [{"role": "user", "content": "Name the two image colors in the order shown, without explanation."},
                {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "id": "a",
                 "function": {"name": "camera", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "a", "content": parts}]
    if api.model == "gemma4-it:e2b" or api.model in QWEN_OGA_TOOL_IMAGE_MODELS:
        expect_400(api, messages, "before its images", param="messages[2].content[1].text")
    else:
        words = re.findall(r"\b(?:red|blue)\b", answer(api, messages).lower())
        expect(words == ["red", "blue"], f"wrong interleaved image order: {words}")


def bound_camera_turn(api: Api, swap: bool, reverse: bool) -> None:
    """May also run as the first request of a freshly started server for a cold control."""
    question = "Read the two camera results. Return just the dominant colors in LEFT, RIGHT order."
    calls = [{"id": side, "type": "function", "function": {"name": "camera", "arguments": json.dumps({"side": side})}}
             for side in ("left", "right")]
    prefix = [{"role": "user", "content": question}, {"role": "assistant", "content": None, "tool_calls": calls}]

    def check_turn(history: list, colors: list[str]) -> dict:
        msg = api.ok(api.body(history, max_tokens=96))["message"]
        answer_colors = re.findall(r"\b(?:red|blue)\b", (msg.get("content") or "").lower())
        expect(answer_colors == colors, f"expected left/right {colors}; got {msg.get('content')!r}")
        return msg

    images = (BLUE_PNG, RED_PNG) if swap else (RED_PNG, BLUE_PNG)
    rows = [{"role": "tool", "tool_call_id": call["id"], "content": [image_part(data_url(image))]}
            for call, image in zip(calls, images)]
    history = prefix + (rows[::-1] if reverse else rows)
    colors = ["blue", "red"] if swap else ["red", "blue"]
    msg = check_turn(history, colors)
    check_turn(history + [msg, {"role": "user", "content": "Repeat only the LEFT and RIGHT colors in that order."}], colors)


@case(tier="variant", guards="#1326")
def tool_image_binding_and_replay(api: Api) -> None:
    """Two invocations of the same function: change arrival order, then change only pixels."""
    if api.model not in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("requires a tool-image model package")
    for swap, reverse in [(False, False), (False, True), (True, True)]:
        bound_camera_turn(api, swap, reverse)


@case(tier="variant", guards="#1326")
def gemma_tool_image_from_audio_caller(api: Api) -> None:
    """Rebuilding an audio-bearing caller must not detach the following tool result."""
    if api.model != "gemma4-it:e2b":
        raise flm_api.Skip("requires Gemma E2B audio and tool-image support")
    samples = bytes(16000 * 2)  # one second of mono PCM16 silence
    wav = (b"RIFF" + struct.pack("<I", len(samples) + 36) + b"WAVEfmt " +
           struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" +
           struct.pack("<I", len(samples)) + samples)
    messages = [{"role": "user", "content": "Name only the dominant color in the camera result."},
                {"role": "assistant", "content": [{"type": "input_audio", "input_audio": {"data": b64(wav), "format": "wav"}}],
                 "tool_calls": [{"type": "function", "id": "cam", "function": {"name": "camera", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "cam", "content": [image_part(data_url(RED_PNG))]}]
    # This caller's audio is valid. Tool audio in the same image batch is not: the
    # package would place that audio before the caller's audio in the token stream.
    mixed_call = dict(messages[1], tool_calls=messages[1]["tool_calls"] + [dict(messages[1]["tool_calls"][0], id="other")])
    audio_result = {"role":"tool", "tool_call_id":"other", "content":messages[1]["content"]}
    expect_400(api, [messages[0], mixed_call, messages[2], audio_result], "only text and inline images",
               param="messages[3].content[0].type")
    expect_400(api, [messages[0], mixed_call, messages[2], dict(audio_result, content="", audios=[b64(wav)])],
               "only text and inline images", param="messages[3].audios")
    shadow = dict(messages[1], tool_responses=[{"name":"other", "response":"shadow"}])
    expect_400(api, [messages[0], shadow, messages[2]], "embedded tool_responses", param="messages[1].tool_responses")
    red = answer(api, messages)
    messages[-1]["content"] = [image_part(data_url(BLUE_PNG))]
    blue = answer(api, messages)
    expect(red_blue(red, blue), f"audio-bearing caller lost its tool images: {red!r}, {blue!r}")


@case(tier="variant", guards="#1326")
def tool_image_generated_call(api: Api) -> None:
    if api.model not in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("requires a tool-image model package")
    tool = {"type": "function", "function": {"name": "camera", "description": "Read the camera picture",
            "parameters": {"type": "object", "properties": {}}}}
    history = [{"role": "user", "content": "Use camera now. When you receive the image, say only its dominant color."}]
    first = api.ok(api.body(history, max_tokens=128, tools=[tool], tool_choice="required"))["message"]
    calls = first.get("tool_calls") or []
    expect(len(calls) == 1 and calls[0].get("id") and calls[0]["function"]["name"] == "camera", f"no camera call: {first}")
    history += [first, {"role": "tool", "tool_call_id": calls[0]["id"], "content": [image_part(data_url(BLUE_WEBP, "image/webp"))]}]
    second = api.ok(api.body(history, max_tokens=64, tools=[tool], tool_choice="none"))["message"]
    for msg in [second, api.ok(api.body(history + [second, {"role": "user", "content": "Repeat that color only."}],
                                         max_tokens=64))["message"]]:
        text = (msg.get("content") or "").lower()
        expect(color_word(text, "blue") and not color_word(text, "red"), f"incorrect generated-call replay: {text}")


@case(tier="core", guards="#1326")
def tool_image_unverified_refused(api: Api) -> None:
    """An unverified VLM rejects a valid tool image before inference."""
    if api.model in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("run on a model without tool-result images")
    require_vision(api)
    messages = [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_image_1", "type": "function",
            "function": {"name": "read_image", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_image_1", "content": [image_part(data_url(RED_PNG))]},
    ]
    expect_400(api, messages, "does not support tool images",
               param="messages[2].content[0].image_url")


@case(tier="core", guards="#1326")
def tool_image_in_batch_refused(api: Api) -> None:
    """batch_messages refuses a tool image: only the Chat path binds tool images and gates them per package."""
    messages = [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_image_1", "type": "function",
            "function": {"name": "read_image", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_image_1", "content": [image_part(data_url(RED_PNG))]},
    ]
    body = api.body(messages, max_tokens=8)
    body["batch_messages"] = [body.pop("messages")]
    resp = api.post(body)
    err = (resp.body or {}).get("error") or {}
    if resp.status == 400 and err.get("param") == "batch_messages" and "is not supported by" in str(err.get("message")):
        raise flm_api.Skip("the model's backend runs no batches")
    expect(resp.status == 400, f"expected HTTP 400, got {resp.status}: {resp.body}")
    expect(err.get("type") == "invalid_request_error", f"error type is {err.get('type')!r}")
    expect("tool images are not supported in 'batch_messages'" in str(err.get("message")),
           f"unexpected message {err.get('message')!r}")
    expect(err.get("param") == "batch_messages[0][2].content[0].image_url", f"param is {err.get('param')!r}")


@case(tier="core", guards="#1326")
def tool_bad_image_refused(api: Api) -> None:
    """A valid tool call does not hide an invalid tool image, including in SSE."""
    messages = [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_image_1", "type": "function",
            "function": {"name": "read_image", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_image_1", "content": [image_part("https://example.com/image.png")]},
    ]
    field = "messages[2].content[0].image_url.url"
    expect_400(api, messages, "remote image URLs are not supported", param=field)
    messages[2]["content"] = [image_part(data_url(RED_PNG, "image/gif"))]
    expect_400(api, messages, "tool images must use", param=field)
    messages[2]["content"] = [image_part(data_url(RED_JPEG[:64], "image/jpg"))]
    expect_400(api, messages, "truncated or corrupt", param=field)
    messages[2]["content"] = "Camera result"
    messages[2]["images"] = [b64(RED_PNG)]
    expect_400(api, messages, "only supported in user messages", param="messages[2].images")


@case(tier="core", guards="#1326")
def responses_bad_tool_image_refused(api: Api) -> None:
    """Responses errors identify the original function output field."""
    endpoint = api.url.removesuffix("/chat/completions") + "/responses"
    history = [
        {"role": "user", "content": QUESTION},
        {"type": "function_call", "name": "read_image", "call_id": "call_image_1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_image_1", "output": [
            {"type": "input_image", "image_url": "https://example.com/image.png"}]},
    ]
    second_call = dict(history[1], call_id="other")
    history[2:2] = [second_call, {"type":"function_call_output", "call_id":"other", "output":"text sibling"}]
    body = {"model": api.model, "input": history}
    reply = api.post(body, url=endpoint)
    error = reply.body.get("error", {})
    expect(reply.status == 400 and error.get("param") == "input[4].output[0].image_url"
           and "remote image URLs are not supported" in str(error.get("message")),
           f"Responses tool image error path: HTTP {reply.status} {reply.body}")
    streamed = api.stream(body, url=endpoint)
    streamed_error = (streamed.error or {}).get("error", {})
    expect(streamed.status == 400 and streamed_error.get("param") == "input[4].output[0].image_url"
           and not streamed.chunks and not streamed.done,
           f"Responses SSE tool image error path: HTTP {streamed.status} {streamed.error}")


@case(tier="variant", guards="#1326")
def responses_function_output_image(api: Api) -> None:
    """Responses input_image in function_call_output must change the answer."""
    if api.model not in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("this model does not support tool-result images")
    endpoint = api.url.removesuffix("/chat/completions") + "/responses"

    def response_answer(image: bytes) -> str:
        history = [
            {"role": "user", "content": "What color is the returned image? Answer in one word."},
            {"type": "function_call", "name": "read_image", "call_id": "call_image_1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_image_1", "output": [
                {"type": "input_text", "text": "Image returned: "},
                {"type": "input_image", "image_url": data_url(image)},
            ]},
        ]
        reply = api.post({"model": api.model, "input": history, "max_output_tokens": 64,
                          "temperature": 0}, url=endpoint)
        expect(reply.status == 200, f"Responses HTTP {reply.status}: {reply.body}")
        return " ".join(str(part.get("text", "")) for item in reply.body.get("output", [])
                        if isinstance(item, dict) for part in item.get("content", [])
                        if isinstance(part, dict) and part.get("type") == "output_text")

    red, blue = response_answer(RED_PNG).lower(), response_answer(BLUE_PNG).lower()
    expect(red_blue(red, blue),
           f"Responses tool images did not affect vision: red -> {red!r}, blue -> {blue!r}")


@case(tier="variant", guards="#1490")
def responses_parallel_tool_image_binding_and_replay(api: Api) -> None:
    """Reverse two same-name results, then swap pixels without changing call IDs."""
    if api.model not in QWEN_OGA_TOOL_IMAGE_MODELS:
        raise flm_api.Skip("requires a verified Qwen OGA tool-image package")
    endpoint = api.url.removesuffix("/chat/completions") + "/responses"
    question = "Read the two camera results. Return just the dominant colors in LEFT, RIGHT order."
    calls = [{"type": "function_call", "name": "camera", "call_id": side,
              "arguments": json.dumps({"side": side})} for side in ("left", "right")]

    def output_text(reply: dict[str, Any]) -> str:
        return " ".join(part.get("text", "") for item in reply.get("output", [])
                        if isinstance(item, dict) for part in item.get("content", [])
                        if isinstance(part, dict) and part.get("type") == "output_text")

    def check(history: list[dict[str, Any]], colors: list[str]) -> dict[str, Any]:
        reply = api.post({"model": api.model, "input": history, "max_output_tokens": 96,
                          "temperature": 0}, url=endpoint)
        expect(reply.status == 200, f"Responses parallel tool HTTP {reply.status}: {reply.body}")
        actual = re.findall(r"\b(?:red|blue)\b", output_text(reply.body).lower())
        expect(actual == colors, f"Responses expected {colors}, got {output_text(reply.body)!r}")
        return reply.body

    for swap, reverse in ((False, False), (False, True), (True, True)):
        images = (BLUE_PNG, RED_PNG) if swap else (RED_PNG, BLUE_PNG)
        results = [{"type": "function_call_output", "call_id": side,
                    "output": [{"type": "input_image", "image_url": data_url(image)}]}
                   for side, image in zip(("left", "right"), images)]
        history = [{"role": "user", "content": question}, *calls, *(results[::-1] if reverse else results)]
        colors = ["blue", "red"] if swap else ["red", "blue"]
        first = check(history, colors)
        check([*history, *first["output"],
               {"role": "user", "content": "Repeat only the LEFT and RIGHT colors in that order."}], colors)


@case(tier="variant", guards="#1326")
def anthropic_tool_result_image(api: Api) -> None:
    """Anthropic tool_result image blocks must survive conversion into tool vision input."""
    if api.model not in TOOL_IMAGE_MODELS:
        raise flm_api.Skip("this model does not support tool-result images")
    endpoint = api.url.removesuffix("/chat/completions") + "/messages"

    def body(image: bytes, media_type: str = "image/png") -> dict[str, Any]:
        return {"model": api.model, "max_tokens": 32,
                "tools": [{"name": "read_image", "description": "Read an image",
                           "input_schema": {"type": "object", "properties": {}}}],
                "messages": [
                    {"role": "user", "content": QUESTION},
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "toolu_image_1", "name": "read_image", "input": {}}]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_image_1", "content": [
                            {"type": "text", "text": "Image returned: "},
                            {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                         "data": base64.b64encode(image).decode("ascii")}}]}]},
                ]}

    answers = []
    for image in (RED_PNG, BLUE_PNG):
        reply = api.post(body(image), url=endpoint)
        expect(reply.status == 200, f"Anthropic tool image HTTP {reply.status}: {reply.body}")
        answers.append(" ".join(part.get("text", "") for part in reply.body.get("content", [])
                                if isinstance(part, dict) and part.get("type") == "text").lower())
    expect(red_blue(answers[0], answers[1]),
           f"Anthropic tool images did not affect vision: {answers}")

    malformed = body(RED_PNG)
    malformed["messages"][2]["content"][0]["content"][1]["source"]["data"] = "not-base64"
    reply = api.post(malformed, url=endpoint)
    expect(reply.status == 400 and "messages[2].content[0].content[1].source.data" in
           str(reply.body.get("error", {}).get("message")),
           f"Anthropic invalid image path: HTTP {reply.status} {reply.body}")
    streamed = api.stream(malformed, url=endpoint)
    expect(streamed.status == 400 and not streamed.chunks and not streamed.done and
           "messages[2].content[0].content[1].source.data" in str(streamed.error),
           f"Anthropic emitted SSE or lost the source field: {streamed}")
    unsupported = body(RED_PNG)
    unsupported["messages"][2]["content"][0]["content"][1]["source"]["media_type"] = "image/bmp"
    reply = api.post(unsupported, url=endpoint)
    expect(reply.status == 400 and "messages[2].content[0].content[1].source.media_type" in
           str(reply.body.get("error", {}).get("message")),
           f"Anthropic unsupported image media type: HTTP {reply.status} {reply.body}")


@case(tier="variant", guards="#1490")
def anthropic_parallel_tool_image_binding_and_replay(api: Api) -> None:
    """Anthropic tool_use IDs must bind reversed results through a follow-up turn."""
    if api.model not in QWEN_OGA_TOOL_IMAGE_MODELS:
        raise flm_api.Skip("requires a verified Qwen OGA tool-image package")
    endpoint = api.url.removesuffix("/chat/completions") + "/messages"
    question = "Read the two camera results. Return just the dominant colors in LEFT, RIGHT order."
    calls = [{"type": "tool_use", "id": side, "name": "camera", "input": {"side": side}}
             for side in ("left", "right")]
    tool = {"name": "camera", "description": "Read one camera image",
            "input_schema": {"type": "object", "properties": {"side": {"type": "string"}}}}

    def check(history: list[dict[str, Any]], colors: list[str]) -> dict[str, Any]:
        reply = api.post({"model": api.model, "messages": history, "tools": [tool],
                          "max_tokens": 96, "temperature": 0}, url=endpoint)
        expect(reply.status == 200, f"Anthropic parallel tool HTTP {reply.status}: {reply.body}")
        answer = " ".join(part.get("text", "") for part in reply.body.get("content", [])
                          if isinstance(part, dict) and part.get("type") == "text")
        actual = re.findall(r"\b(?:red|blue)\b", answer.lower())
        expect(actual == colors, f"Anthropic expected {colors}, got {answer!r}")
        return reply.body

    for swap, reverse in ((False, False), (False, True), (True, True)):
        images = (BLUE_PNG, RED_PNG) if swap else (RED_PNG, BLUE_PNG)
        results = [{"type": "tool_result", "tool_use_id": side,
                    "content": [{"type": "image", "source": {"type": "base64",
                                "media_type": "image/png", "data": b64(image)}}]}
                   for side, image in zip(("left", "right"), images)]
        history = [{"role": "user", "content": question},
                   {"role": "assistant", "content": calls},
                   {"role": "user", "content": results[::-1] if reverse else results}]
        colors = ["blue", "red"] if swap else ["red", "blue"]
        first = check(history, colors)
        check([*history, {"role": "assistant", "content": first["content"]},
               {"role": "user", "content": "Repeat only the LEFT and RIGHT colors in that order."}], colors)


@case(tier="variant", scope="once")
def one_bad_image_refuses_the_request(api: Api) -> None:
    """A good image next to a bad one: the whole request is refused, naming the bad part."""
    expect_400(api, ask(image_part(data_url(RED_PNG)), image_part(data_url(GIF, "image/gif"))), "content[2]")


@case(tier="variant")
def request_indices_before_user_merge(api: Api) -> None:
    """Adjacent user turns merge for the template, not for error attribution."""
    messages = ask(image_part(data_url(RED_PNG))) + ask({"type": "image_url", "image_url": {}})
    expect_400(api, messages, "'image_url.url' is missing", param="messages[1].content[1].image_url.url")


@case(tier="variant", scope="once")
def media_validation_precedes_model_load(api: Api) -> None:
    """The invalid backend would fail model loading, but must not mask the image error."""
    expect_400(api, ask({"type": "image_url", "image_url": {}}), "'image_url.url' is missing",
               param="messages[0].content[1].image_url.url", backend="wp07-test-nonexistent-backend")


@case(tier="full")
def invalid_template_kwargs_still_precede_media(api: Api) -> None:
    """Pre-load media checks do not replace the known Qwen request option error.

    It checks qwen3.5:4b and skips on any other model. The nightly's api plan
    does not test that model, but a pull request that adds it runs every case.
    """
    if api.model != "qwen3.5:4b":
        raise flm_api.Skip("Qwen3.5 template-kwargs ordering control")
    expect_400(api, ask({"type": "image_url", "image_url": {}}), "chat_template_kwargs must be an object",
               param="chat_template_kwargs", chat_template_kwargs="yes")


@case(tier="variant", scope="once")
def malformed_known_text(api: Api) -> None:
    expect_400(api, ask({"type": "text", "text": 42}), "must be a string", param="messages[0].content[1].text")


@case(tier="variant", scope="once")
def malformed_audio_fields(api: Api) -> None:
    prefix = "messages[0].content[1].input_audio"
    expect_400(api, ask({"type": "input_audio", "input_audio": "wav"}), "must be an object", param=prefix)
    expect_400(api, ask({"type": "input_audio", "input_audio": {"format": "wav"}}), "must be a string", param=prefix + ".data")
    empty_wav = (b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt " +
                 struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data\x00\x00\x00\x00")
    for data, why in ((None, "must be a string"), ("", "empty"), ("not base64", "not valid base64"),
                      ("data:audio/wav;base64,AA==", "not a data URL"), (b64(b"not audio"), "unrecognized audio"),
                      (b64(empty_wav), "contains no samples")):
        expect_400(api, ask({"type": "input_audio", "input_audio": {"data": data}}), why, param=prefix + ".data")


@case(tier="variant")
def legacy_inline_paths(api: Api) -> None:
    expect_400(api, [{"role": "user", "content": QUESTION, "images": [""]}], "the image data is empty",
               param="messages[0].images[0]")
    expect_400(api, [{"role": "user", "content": QUESTION, "audios": "wav"}], "must be an array", param="messages[0].audios")
    expect_400(api, [{"role": "system", "content": "Be brief.", "images": [b64(RED_PNG)]},
                     {"role": "user", "content": QUESTION}], "images are only supported in user messages",
               param="messages[0].images")


@case(tier="variant")
def legacy_empty_media_is_unset(api: Api) -> None:
    """Explicit null or empty legacy images/audios keys are treated as absent."""
    api.ok(api.body([{"role": "user", "content": "Say hi.", "images": None, "audios": []}], max_tokens=4))
    api.ok(api.body([{"role": "user", "content": "Say hi.", "images": [], "audios": None}], max_tokens=4))
    messages = [{"role": "user", "content": "Complete this sentence: The sky is"},
                {"role": "assistant", "content": "The sky is", "images": None, "audios": []}]
    resp = api.post(api.body(messages, max_tokens=8, continue_final_message=True, add_generation_prompt=False))
    if resp.status == 400 and "continue_final_message is not supported" in resp.error_message():
        return
    expect(resp.status == 200, f"HTTP {resp.status}: {resp.error_message()}")


@case(tier="variant")
def legacy_inline_image_precedence(api: Api) -> None:
    """Legacy inline images still reach the model, but a typed image wins over a legacy image."""
    require_vision(api)
    legacy = {"role": "user", "content": QUESTION, "images": [b64(RED_PNG)]}
    expect("red" in answer(api, [legacy]).lower(), "the legacy image did not reach the model")
    both = dict(ask(image_part(data_url(BLUE_PNG)))[0], images=legacy["images"])
    result = answer(api, [both]).lower()
    expect("blue" in result and "red" not in result, f"the typed image did not take precedence: {result!r}")


@case(tier="variant")
def serves_after_refusals(api: Api) -> None:
    """The refusals leave the server serving."""
    api.ok(api.body([{"role": "user", "content": "Say hi."}], max_tokens=4))


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
