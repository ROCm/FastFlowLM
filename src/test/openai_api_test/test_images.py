#!/usr/bin/env python3
"""Image parts: a usable image reaches the model, anything else gets a 400.

An ``image_url`` part the server could not use used to be dropped without a
word: the request got a 200 and the model answered about an image it never saw.
Malformed parts (no ``url``, ``image_url`` given as a string, non-base64 data,
an http URL) got a 500 instead. Now every image is checked before generation
starts, and one that is not a PNG, JPEG or WebP image the server can decode,
within the pixel limit, refuses the whole request with an OpenAI style 400
naming the problem. So does an image outside a user message, which OpenAI does
not accept and the chat templates drop.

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


@case(tier="variant")
def unsupported_formats(api: Api) -> None:
    """GIF, BMP and TIFF are refused by name."""
    for data, media_type, name in ((GIF, "image/gif", "GIF"), (BMP, "image/bmp", "BMP"), (TIFF, "image/tiff", "TIFF")):
        expect_400(api, ask(image_part(data_url(data, media_type))), f"unsupported image format {name}")


@case(tier="variant")
def truncated_png(api: Api) -> None:
    """A PNG cut short."""
    expect_400(api, ask(image_part(data_url(RED_PNG[: len(RED_PNG) // 2]))), "truncated or corrupt")


@case(tier="variant")
def not_an_image(api: Api) -> None:
    """Bytes that are no image at all."""
    junk = bytes((i * 151 + 7) % 256 for i in range(2048))
    expect_400(api, ask(image_part(data_url(junk))), "not a PNG, JPEG or WebP image")


@case(tier="variant")
def over_pixel_limit(api: Api) -> None:
    """An image larger than the pixel limit is refused from its header, before any decoding."""
    expect_400(api, ask(image_part(data_url(png(20000, 20000, pixels=False)))), "over the limit")


@case(tier="variant")
def empty_url(api: Api) -> None:
    expect_400(api, ask(image_part("")), "is empty")


@case(tier="variant")
def not_base64(api: Api) -> None:
    expect_400(api, ask(image_part("data:image/png;base64,!!!not*base64###")), "not valid base64")


@case(tier="variant")
def remote_url(api: Api) -> None:
    """http(s) URLs are not fetched."""
    expect_400(api, ask(image_part("https://example.com/cat.png")), "remote image URLs are not supported",
               param="messages[0].content[1].image_url.url")
    expect_400(api, ask(image_part("file:///not-a-local-input.png")), "not valid base64",
               param="messages[0].content[1].image_url.url")


@case(tier="variant")
def malformed_parts(api: Api) -> None:
    """image_url without url, image_url as a string, a non-image or non-base64 data URL."""
    expect_400(api, ask({"type": "image_url", "image_url": {}}), "'image_url.url' is missing")
    expect_400(api, ask({"type": "image_url", "image_url": data_url(RED_PNG)}), "'image_url' must be an object")
    expect_400(api, ask(image_part(data_url(b"hello world", "text/plain"))), "is not an image")
    expect_400(api, ask(image_part("data:image/png,abc")), "must be base64-encoded")


@case(tier="variant")
def image_outside_user_message(api: Api) -> None:
    """Images in a system or assistant message."""
    system = [{"role": "system", "content": [{"type": "text", "text": "Be brief."}, image_part(data_url(RED_PNG))]},
              {"role": "user", "content": "What color is the image?"}]
    expect_400(api, system, "images are only supported in user messages")
    assistant = [{"role": "user", "content": "Hi."},
                 {"role": "assistant", "content": [image_part(data_url(RED_PNG))]},
                 {"role": "user", "content": "What color was it?"}]
    expect_400(api, assistant, "images are only supported in user messages")


@case(tier="variant")
def one_bad_image_refuses_the_request(api: Api) -> None:
    """A good image next to a bad one: the whole request is refused, naming the bad part."""
    expect_400(api, ask(image_part(data_url(RED_PNG)), image_part(data_url(GIF, "image/gif"))), "content[2]")


@case(tier="variant")
def request_indices_before_user_merge(api: Api) -> None:
    """Adjacent user turns merge for the template, not for error attribution."""
    messages = ask(image_part(data_url(RED_PNG))) + ask({"type": "image_url", "image_url": {}})
    expect_400(api, messages, "'image_url.url' is missing", param="messages[1].content[1].image_url.url")


@case(tier="variant")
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


@case(tier="variant")
def malformed_known_text(api: Api) -> None:
    expect_400(api, ask({"type": "text", "text": 42}), "must be a string", param="messages[0].content[1].text")


@case(tier="variant")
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
