#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""`POST /v1/audio/speech` on a server started with a text-to-speech model (`flm serve qwen3-tts:1.7b-customvoice`).

OpenAI's create-speech request: ``{model, input, voice?, instructions?, response_format?, speed?, stream_format?}``
plus FastFlowLM's ``language``, ``seed`` and sampling fields. Checked here: a WAV reply (RIFF header, 24 kHz mono
16-bit, a length that matches the frames, not silent), the same seed giving the same bytes, ``pcm`` giving the WAV's
samples, ``stream_format: sse`` giving the same samples as base64 ``speech.audio.delta`` events and a
``speech.audio.done`` with usage, HTTP 400 for bad fields, and HTTP 400 for chat on the model. The voice-clone model
(qwen3-tts:1.7b-base) gets ``ref_audio`` (base64 in JSON or a multipart file) with or without ``ref_text``: an ICL and
an x-vector clone give WAVs of speech, the same seed the same bytes, multipart the JSON reply's bytes, and a missing or
bad reference clip, a voice or instructions HTTP 400. Its reference clip is a FLEURS clip of the CI assets.

Every case skips when the served model is not listed with the ``tts`` capability.

Usage::

    python3 test_tts.py <model> [--endpoint URL] [-k NAME] [-v]
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import flm_api
from fixtures import user
from flm_api import Api, Skip, case, expect

TEXT = "Hello there. This is a short test of the speech endpoint."
VOICE = "ryan"
SEED = 7
# 40 frames of 80 ms: at most 3.2 s of audio, so each request stays short.
FRAMES = 40
SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 1920
# FLEURS test clip (CC BY 4.0, see the assets README) and its transcript
REF_CLIP = Path(__file__).resolve().parents[3] / ".github/script/npu_test/assets/asr_eval/en-short-00.mp3"
CLONE_SILENCE_RMS = 10 ** (-75 / 20)
# 4,000 different CJK characters (about one token each): input + instructions overflow the 4,096-position context
CJK_4000 = "".join(chr(0x4E00 + (i * 37) % 20000) for i in range(4000))
# long enough that the synthesis runs well past the cancel (about 40 s of speech)
LONG_TEXT = ("The old lighthouse keeper climbed the spiral stairs every evening, counting each of the ninety steps aloud. "
             "Down in the harbour, fishing boats rocked against their moorings while gulls argued over scraps of bait. "
             "Far inland, a farmer checked the sky, hoping the clouds would hold their rain until the barley was in. "
             "At the market square, a baker stacked warm loaves beside jars of honey and small wheels of goat cheese. "
             "Meanwhile, in a quiet library, a student traced the route of an ancient trade road across a faded map.")
REF_TEXT = "Romanticism had a large element of cultural determinism, drawn from writers such as Goethe, Fichte, and Schlegel."
# 413 text tokens: a prompt of more than 384 positions, whose attention the talker runs on the NPU
VERY_LONG_TEXT = LONG_TEXT + (
    " On the hillside above the town, a shepherd whistled to two dogs that circled the flock in wide, patient arcs. "
    "A train crossed the old stone bridge, its carriages half empty, carrying commuters who dozed against the windows. "
    "In a workshop by the river, a carpenter planed a length of oak until the shavings curled like ribbons on the floor. "
    "Children in bright raincoats splashed through puddles on their way home, arguing about which cloud looked like a whale. "
    "A nurse finishing a long shift paused at the hospital door to watch the streetlights flicker on one by one. "
    "Somewhere a radio played an old song about the sea, and a woman hanging laundry hummed along without noticing. "
    "The postman, late as usual, apologised to every house for the delay and blamed the hill, the weather, and his bicycle. "
    "By the time the first stars appeared, the bakery had sold its last loaf and the market stalls were folded away. "
    "Up in the lighthouse, the keeper lit the great lamp, wrote the date in his logbook, and poured himself a cup of tea. "
    "Its beam swept across the dark water, steady and slow, reminding the boats far out at sea exactly where the rocks were. "
    "Nobody in the town thought much about that light anymore, yet every sailor who came home safely owed it a quiet thank you. "
    "Tomorrow the same small routines would begin again, from the baker's first oven to the keeper's last careful step down the stairs.")


def base(api: Api) -> str:
    return api.url.removesuffix("/v1/chat/completions")


def post(api: Api, body: Any) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(base(api) + "/v1/audio/speech", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=api.timeout) as reply:
            return reply.status, {k.lower(): v for k, v in reply.headers.items()}, reply.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


def stream_speech(api: Api, body: Any) -> tuple[float, bytes, dict[str, Any]]:
    """An SSE request: seconds to the first audio event, the samples, and the done event."""
    req = urllib.request.Request(base(api) + "/v1/audio/speech", data=json.dumps(dict(body, stream_format="sse")).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    start = time.monotonic()
    first, pcm, done = 0.0, b"", {}
    with urllib.request.urlopen(req, timeout=api.timeout) as reply:
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[len(b"data: "):])
            if event.get("type") == "speech.audio.delta":
                if not pcm:
                    first = time.monotonic() - start
                pcm += base64.b64decode(event["audio"])
            elif event.get("type") == "speech.audio.done":
                done = event
    return first, pcm, done


def post_multipart(api: Api, fields: dict[str, Any], clip: bytes) -> tuple[int, dict[str, str], bytes]:
    """The same request as multipart/form-data, with the clip as the ref_audio file field."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        text = json.dumps(value) if isinstance(value, bool) else str(value)
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{text}\r\n'.encode("utf-8"))
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="ref_audio"; filename="ref.mp3"\r\n'
                 f"Content-Type: audio/mpeg\r\n\r\n".encode("utf-8") + clip + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    req = urllib.request.Request(base(api) + "/v1/audio/speech", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=api.timeout) as reply:
            return reply.status, {k.lower(): v for k, v in reply.headers.items()}, reply.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


def error_message(raw: bytes) -> str:
    try:
        err = json.loads(raw.decode("utf-8", "replace")).get("error", {})
    except json.JSONDecodeError:
        return ""
    return str(err.get("message", "")) if isinstance(err, dict) else str(err)


def needs_tts(api: Api) -> None:
    with urllib.request.urlopen(base(api) + "/v1/models", timeout=api.timeout) as reply:
        listing = json.load(reply).get("data", [])
    entry = next((m for m in listing if m.get("id") == api.model), None)
    if entry is None or "tts" not in entry.get("capabilities", []):
        raise Skip(f"{api.model} is not a text-to-speech model")


def speech_body(api: Api, **fields: Any) -> dict[str, Any]:
    return {"model": api.model, "input": TEXT, "voice": VOICE, "seed": SEED, "max_new_tokens": FRAMES, **fields}


def clone_only(api: Api) -> bool:
    """A voice-clone model refuses a request without a reference clip with a 400 that asks for ref_audio."""
    status, _, raw = post(api, {"model": api.model, "input": TEXT})
    return status == 400 and "ref_audio" in error_message(raw)


def needs_voices(api: Api) -> None:
    needs_tts(api)
    if clone_only(api):
        raise Skip(f"{api.model} clones voices from a reference clip")


def needs_clone(api: Api) -> bytes:
    """The reference clip's bytes, on a voice-clone model."""
    needs_tts(api)
    if not clone_only(api):
        raise Skip(f"{api.model} speaks with built-in voices")
    if not REF_CLIP.is_file():
        raise Skip(f"no reference clip at {REF_CLIP}")
    return REF_CLIP.read_bytes()


def clone_body(api: Api, clip: bytes, **fields: Any) -> dict[str, Any]:
    return {"model": api.model, "input": TEXT, "seed": SEED, "max_new_tokens": FRAMES,
            "ref_audio": b64(clip), **fields}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def silent_wav(seconds: float) -> bytes:
    data = b"\0\0" * int(seconds * SAMPLE_RATE)
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(data), b"WAVE", b"fmt ", 16, 1, 1, SAMPLE_RATE,
                         2 * SAMPLE_RATE, 2, 16, b"data", len(data))
    return header + data


def expect_speech(status: int, headers: dict[str, str], raw: bytes, name: str) -> bytes:
    """A WAV of whole frames, at most FRAMES of them, not silent; returns its PCM data. A clone copies the reference
    clip's level (the FLEURS clip is at about -59 dBFS), so silence here means below -75 dBFS."""
    expect(status == 200, f"{name}: expected HTTP 200, got {status}: {raw[:300]!r}")
    expect(headers.get("content-type", "").startswith("audio/wav"), f"{name}: content-type {headers.get('content-type')}")
    pcm = wav_samples(raw)
    samples = len(pcm) // 2
    expect(samples % SAMPLES_PER_FRAME == 0, f"{name}: {samples} samples is not whole frames")
    frames = samples // SAMPLES_PER_FRAME
    expect(4 <= frames <= FRAMES, f"{name}: {frames} frames for a {len(TEXT)}-character text (limit {FRAMES})")
    expect(rms(pcm) > CLONE_SILENCE_RMS, f"{name}: the audio is silent: rms {rms(pcm):.6f}")
    return pcm


def wav_samples(raw: bytes) -> bytes:
    """The PCM data of a 44-byte-header WAV, after checking the header."""
    expect(len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:16] == b"WAVEfmt ", f"not a WAV: {raw[:16]!r}")
    riff, fmt_len, tag, channels, rate, byte_rate, align, bits = struct.unpack("<I4x4xIHHIIHH", raw[4:36])
    expect((fmt_len, tag, channels, rate, byte_rate, align, bits) == (16, 1, 1, SAMPLE_RATE, 2 * SAMPLE_RATE, 2, 16),
           f"WAV header: fmt {fmt_len} tag {tag} channels {channels} rate {rate} bits {bits}")
    expect(raw[36:40] == b"data", f"no data chunk: {raw[36:40]!r}")
    (size,) = struct.unpack("<I", raw[40:44])
    expect(size == len(raw) - 44 and riff == len(raw) - 8, f"sizes: data {size}, riff {riff}, file {len(raw)}")
    return raw[44:]


def rms(pcm: bytes) -> float:
    count = len(pcm) // 2
    values = struct.unpack(f"<{count}h", pcm[:2 * count])
    return math.sqrt(sum(v * v for v in values) / max(count, 1)) / 32768.0


@case(tier="core")
def speech_is_a_wav_of_speech(api: Api) -> None:
    """A WAV of 24 kHz mono 16-bit samples, whole frames, at most max_new_tokens of them, not silent."""
    needs_voices(api)
    status, headers, raw = post(api, speech_body(api))
    expect(status == 200, f"expected HTTP 200, got {status}: {raw[:300]!r}")
    expect(headers.get("content-type", "").startswith("audio/wav"), f"content-type {headers.get('content-type')}")
    pcm = wav_samples(raw)
    samples = len(pcm) // 2
    expect(samples % SAMPLES_PER_FRAME == 0, f"{samples} samples is not whole frames")
    frames = samples // SAMPLES_PER_FRAME
    expect(4 <= frames <= FRAMES, f"{frames} frames for a {len(TEXT)}-character text (limit {FRAMES})")
    expect(rms(pcm) > 0.01, f"the audio is (nearly) silent: rms {rms(pcm):.4f}")


@case(tier="core")
def the_same_seed_gives_the_same_audio(api: Api) -> None:
    """Two requests with one seed give the same bytes; pcm gives the WAV's samples."""
    needs_voices(api)
    first = post(api, speech_body(api))
    second = post(api, speech_body(api))
    pcm = post(api, speech_body(api, response_format="pcm"))
    expect(first[0] == second[0] == pcm[0] == 200, f"statuses {first[0]}, {second[0]}, {pcm[0]}")
    expect(first[2] == second[2], "the same request and seed gave different audio")
    expect(pcm[1].get("content-type", "").startswith("audio/pcm"), f"pcm content-type {pcm[1].get('content-type')}")
    expect(pcm[2] == wav_samples(first[2]), "response_format pcm is not the WAV's samples")


@case(tier="core")
def sse_streams_the_same_samples(api: Api) -> None:
    """stream_format sse: speech.audio.delta events (base64 PCM) that join into the pcm reply, then speech.audio.done."""
    needs_voices(api)
    status, headers, raw = post(api, speech_body(api, stream_format="sse"))
    expect(status == 200, f"expected HTTP 200, got {status}: {raw[:300]!r}")
    expect(headers.get("content-type", "").startswith("text/event-stream"), f"content-type {headers.get('content-type')}")
    events = [json.loads(line[len("data: "):]) for line in raw.decode("utf-8").splitlines() if line.startswith("data: ")]
    deltas = [e for e in events if e.get("type") == "speech.audio.delta"]
    done = [e for e in events if e.get("type") == "speech.audio.done"]
    expect(deltas and len(done) == 1 and events[-1] is done[0], f"event types: {[e.get('type') for e in events]}")
    streamed = b"".join(base64.b64decode(e["audio"]) for e in deltas)
    _, _, pcm = post(api, speech_body(api, response_format="pcm"))
    expect(streamed == pcm, f"streamed {len(streamed)} bytes differ from the pcm reply's {len(pcm)}")
    usage = done[0].get("usage", {})
    expect(usage.get("output_tokens") == len(pcm) // 2 // SAMPLES_PER_FRAME and usage.get("input_tokens", 0) > 0,
           f"usage: {usage}")


@case(tier="core")
def bad_requests_get_400(api: Api) -> None:
    """Missing input, an unknown voice or language, mp3, speed 1.5, a bad sampling value or stream_format: HTTP 400."""
    needs_voices(api)
    good = speech_body(api, max_new_tokens=8)
    bad = {
        "no input": {k: v for k, v in good.items() if k != "input"},
        "empty input": dict(good, input=""),
        "input over 4096 characters": dict(good, input="a" * 4097),
        "unknown voice": dict(good, voice="nobody"),
        "unknown language": dict(good, language="klingon"),
        "mp3": dict(good, response_format="mp3"),
        "speed 1.5": dict(good, speed=1.5),
        "temperature 0": dict(good, temperature=0),
        "top_p 2": dict(good, top_p=2),
        "temperature 1e300": dict(good, temperature=1e300),
        "prompt over the context": dict(good, input=CJK_4000, instructions=CJK_4000[::-1]),
        "seed not a number": dict(good, seed="x"),
        "stream_format raw": dict(good, stream_format="raw"),
        "clone field": dict(good, ref_text="hello"),
        "clone clip": dict(good, ref_audio=b64(silent_wav(2.0))),
        "model not text": dict(good, model=7),
        "chat model": dict(good, model="llama3.2:1b"),
    }
    for name, body in bad.items():
        status, _, raw = post(api, body)
        expect(status == 400, f"{name}: expected HTTP 400, got {status}: {raw[:200]!r}")
        expect(error_message(raw), f"{name}: no error message: {raw[:200]!r}")
    expect(post(api, good)[0] == 200, "the server stopped serving after the malformed requests")


@case(tier="core")
def voice_clone_icl_gives_speech(api: Api) -> None:
    """ref_audio + ref_text (ICL clone): a WAV of speech; the same seed gives the same bytes."""
    clip = needs_clone(api)
    first = post(api, clone_body(api, clip, ref_text=REF_TEXT))
    expect_speech(*first, "icl")
    second = post(api, clone_body(api, clip, ref_text=REF_TEXT))
    expect(second[0] == 200 and second[2] == first[2], "the same clone request and seed gave different audio")


@case(tier="core")
def voice_clone_x_vector_gives_speech(api: Api) -> None:
    """ref_audio alone (x-vector clone): a WAV of speech; x_vector_only with ref_text and the multipart form of the
    request give the same bytes."""
    clip = needs_clone(api)
    plain = post(api, clone_body(api, clip))
    expect_speech(*plain, "x-vector")
    forced = post(api, clone_body(api, clip, ref_text=REF_TEXT, x_vector_only=True))
    expect(forced[0] == 200 and forced[2] == plain[2], "x_vector_only with ref_text differs from no ref_text")
    fields = {k: v for k, v in clone_body(api, clip).items() if k != "ref_audio"}
    form = post_multipart(api, fields, clip)
    expect(form[0] == 200 and form[2] == plain[2], f"multipart reply differs from the JSON one: {form[0]} {form[2][:200]!r}")


@case(tier="core")
def voice_clone_bad_requests_get_400(api: Api) -> None:
    """No or a bad reference clip, a clip under 0.5 s or over 30 s, a voice or instructions: HTTP 400."""
    clip = needs_clone(api)
    good = clone_body(api, clip, max_new_tokens=8)
    bad = {
        "no ref_audio": {k: v for k, v in good.items() if k != "ref_audio"},
        "ref_audio not base64": dict(good, ref_audio="%%%"),
        "ref_audio not audio": dict(good, ref_audio=b64(b"this is not an audio file" * 40)),
        "ref_audio too short": dict(good, ref_audio=b64(silent_wav(0.2))),
        "ref_audio too long": dict(good, ref_audio=b64(silent_wav(31.0))),
        "ref_audio not a string": dict(good, ref_audio=7),
        "ref_text not a string": dict(good, ref_text=7),
        "x_vector_only not a bool": dict(good, x_vector_only="yes"),
        "voice": dict(good, voice=VOICE),
        "instructions": dict(good, instructions="Speak slowly."),
    }
    for name, body in bad.items():
        status, _, raw = post(api, body)
        expect(status == 400, f"{name}: expected HTTP 400, got {status}: {raw[:200]!r}")
        expect(error_message(raw), f"{name}: no error message: {raw[:200]!r}")
    expect(post(api, good)[0] == 200, "the server stopped serving after the malformed requests")


@case(tier="core")
def a_cancelled_request_gets_an_answer(api: Api) -> None:
    """POST /api/cancel while the client waits: the speech request ends early with an error reply, not silence."""
    needs_voices(api)
    request_id = "tts-cancel-" + uuid.uuid4().hex
    reply: dict[str, Any] = {}

    def speak() -> None:
        try:
            reply["result"] = post(api, speech_body(api, input=LONG_TEXT, request_id=request_id, max_new_tokens=600))
        except Exception as e:  # a reset or timeout: raised below, not hidden behind a missing result
            reply["error"] = e
        reply["done"] = time.monotonic()

    def cancel_it() -> dict[str, Any]:
        req = urllib.request.Request(base(api) + "/api/cancel", data=json.dumps({"request_id": request_id}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=api.timeout) as answer:
            return json.loads(answer.read())

    worker = threading.Thread(target=speak, daemon=True)
    worker.start()
    time.sleep(2.0)
    cancel: dict[str, Any] = {}
    try:
        cancel = cancel_it()
    finally:
        cancelled_at = time.monotonic()
        if not cancel:
            # the cancel call failed: try once more so the synthesis does not hold the NPU for the next cases
            try:
                cancel_it()
            except Exception:
                pass
        worker.join(timeout=120)
    expect(cancel.get("cancelled") is True, f"/api/cancel answered {cancel}")
    expect(not worker.is_alive(), "no reply within 120 s after the cancel")
    if "error" in reply:
        raise reply["error"]
    status, _, raw = reply["result"]
    expect(status != 200 and error_message(raw), f"expected an error reply, got {status}: {raw[:200]!r}")
    expect(reply["done"] - cancelled_at < 15, f"the request ended {reply['done'] - cancelled_at:.1f} s after the cancel")
    expect(post(api, speech_body(api, max_new_tokens=8))[0] == 200, "the server stopped serving after the cancel")


@case(tier="core")
def a_long_prompt_speaks_the_same_twice(api: Api) -> None:
    """A prompt of more than 384 positions (its attention on the NPU): speech, the same samples twice. The note line
    (time to first audio, sha256) compares runtimes on one machine."""
    needs_voices(api)
    body = speech_body(api, input=VERY_LONG_TEXT, max_new_tokens=60)
    first, pcm, done = stream_speech(api, body)
    again_first, again, _ = stream_speech(api, body)
    tokens = done.get("usage", {}).get("input_tokens", 0)
    expect(tokens >= 384, f"the prompt holds {tokens} text tokens, fewer than 384")
    expect(rms(pcm) > 0.01, f"the audio is (nearly) silent: rms {rms(pcm):.4f}")
    expect(again == pcm, f"the same request gave other samples the second time ({len(again)} vs {len(pcm)} bytes)")
    print(f"note: long prompt, {tokens} text tokens, first audio {first:.2f} s / {again_first:.2f} s, "
          f"sha256 {hashlib.sha256(pcm).hexdigest()[:16]}")


@case(tier="core")
def chat_on_the_tts_model_gets_400(api: Api) -> None:
    """Chat and text completions name the model a text-to-speech model."""
    needs_tts(api)
    for url in (api.url, api.completions_url()):
        body = api.body(user("Hello"), max_tokens=8)
        if url != api.url:
            body = {"model": api.model, "prompt": "Hello", "max_tokens": 8}
        reply = api.post(body, url)
        expect(reply.status == 400, f"{url}: expected HTTP 400, got {reply.status}: {str(reply.body)[:200]}")
        expect("text-to-speech model" in reply.error_message(), f"{url}: {reply.error_message()}")


CASES = flm_api.collect(globals())

if __name__ == "__main__":
    flm_api.main(CASES, __doc__.splitlines()[0])
