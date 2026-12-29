---
layout: docs
title: Qwen3-TTS
nav_order: 27
parent: Models
---

## 🧩 Model Card: [qwen3-tts:1.7b-customvoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) and [qwen3-tts:1.7b-base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)

- **Type:** Text-to-Speech (TTS)
- **Think:** No
- **Tool Calling Support:** No
- **Base Models:** [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) and [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Apache-2.0)
- **Parameters:** 2B (1.7B talker, 5-layer code predictor, speech tokenizer; Base adds a speaker encoder)
- **Quantization:** talker mixed Q4_1 / Q8_0 (Q8_0 for v_proj, down_proj and the codec head; the Q4_1 weights are fitted with GPTQ), read by the NPU; code predictor Q8_0; speech tokenizer as in the original model
- **Weights:** [FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2](https://huggingface.co/FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2), [FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2](https://huggingface.co/FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2)
- **Languages:** 10: Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian
- **Output:** 24 kHz, 16-bit, mono; 12.5 audio frames per second (80 ms each)
- **Limits:** text up to 4,096 characters, and the whole prompt (text, `instructions`, voice reference) inside the model's 4,096 positions; up to about 4,080 frames (about 5.4 min of speech) per request; voice reference 0.5 – 30 s
- **Requires:** FLM v1.0.18 or later

Qwen3-TTS is Qwen's text-to-speech model. FastFlowLM serves two of its versions:

- **`qwen3-tts:1.7b-customvoice`** speaks with 9 named voices. `instructions` in plain words set the style: emotion, pace, tone ("Speak slowly and calmly", "Sound very excited").
- **`qwen3-tts:1.7b-base`** clones a voice from a short recording (the reference). With the reference's transcript (`ref_text`) the copy is closest; without it only the voice's timbre is used (an "x-vector" clone). A clear 5 – 15 s reference works best.

The talker (28 layers) runs on the NPU, for the prompt and for every frame. The code predictor and the speech tokenizer decoder, which turns the codes into sound, run on the CPU; the decoder works on its own thread beside the NPU, so speech comes out faster than real time (see the [benchmarks](../../benchmarks/qwen3-tts_results/)). For a clone, the speaker encoder and the speech tokenizer encoder read the reference once per request on the CPU.

CustomVoice voices (descriptions from the original model card):

| **Voice** | **Description** | **Native language** |
|-----------|-----------------|---------------------|
| `vivian` (default) | Bright, slightly edgy young female voice | Chinese |
| `serena` | Warm, gentle young female voice | Chinese |
| `uncle_fu` | Seasoned male voice with a low, mellow timbre | Chinese |
| `dylan` | Youthful Beijing male voice with a clear, natural timbre | Chinese (Beijing dialect) |
| `eric` | Lively Chengdu male voice with a slightly husky brightness | Chinese (Sichuan dialect) |
| `ryan` | Dynamic male voice with strong rhythmic drive | English |
| `aiden` | Sunny American male voice with a clear midrange | English |
| `ono_anna` | Playful Japanese female voice with a light, nimble timbre | Japanese |
| `sohee` | Warm Korean female voice with rich emotion | Korean |

### CLI

`flm tts <model> "<text>"` writes a WAV file:

```shell
flm tts qwen3-tts:1.7b-customvoice "Hello there, this is the NPU speaking." --voice ryan -o hello.wav
flm tts qwen3-tts:1.7b-customvoice "今天天气很好，我们去公园散步吧。" --voice vivian --language chinese --instructions "Speak slowly and happily" -o zh.wav
flm tts qwen3-tts:1.7b-base "This sentence is spoken in the voice of the reference clip." --ref-audio ref.wav --ref-text "What the reference clip says, word for word." -o clone.wav
flm tts qwen3-tts:1.7b-base "This sentence is spoken in the voice of the reference clip." --ref-audio ref.wav --x-vector-only -o clone.wav
```

| **Option** | **Default** | **Meaning** |
|------------|-------------|-------------|
| `--voice` | `vivian` | CustomVoice: the voice (table above) |
| `--instructions` | none | CustomVoice: how to speak |
| `--language` | `auto` | `auto`, or the language of the text by name (`english`, `chinese`, `german`, …) |
| `--seed` | `0` | The sampling seed: the same seed gives the same audio on the same build |
| `--ref-audio` | none | Base (required): the voice to clone, a WAV, FLAC or MP3 clip of 0.5 – 30 s |
| `--ref-text` | none | Base: what the clip says (closest copy of the voice); without it only the timbre is used |
| `--x-vector-only` | off | Base: use only the timbre, even with `--ref-text` |
| `-o`, `--output` | `speech.wav` | The WAV file to write (24 kHz, 16-bit, mono) |

### Server Mode

Serve a TTS model alone, or next to a chat model with `--tts` (and next to a speech-to-text model with `-a`, see [Qwen3-ASR](../qwen3-asr/#as-the-asr-model--a)):

```shell
flm serve qwen3-tts:1.7b-customvoice
flm serve qwen3:8b --tts qwen3-tts:1.7b-customvoice
```

`POST /v1/audio/speech` (OpenAI-compatible):

```bash
curl http://localhost:52625/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "qwen3-tts:1.7b-customvoice", "input": "Hello from the NPU.", "voice": "ryan"}' -o hello.wav

curl http://localhost:52625/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "qwen3-tts:1.7b-customvoice", "input": "I can not believe we won the game!", "voice": "serena",
       "language": "english", "instructions": "Speak in a very excited, happy voice"}' -o excited.wav
```

> In PowerShell, call `curl.exe` explicitly (`curl` is an alias for `Invoke-WebRequest`), or use `Invoke-RestMethod`.

Streaming: with `"stream_format": "sse"` the audio comes as server-sent events while it is being made (the first one after about half a second). Each `speech.audio.delta` event carries a piece of raw 16-bit PCM (24 kHz, mono) in base64; the last event, `speech.audio.done`, has the usage and the details:

```bash
curl -N http://localhost:52625/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "qwen3-tts:1.7b-customvoice", "input": "Streaming speech arrives in small pieces.", "stream_format": "sse"}'
```

```
data: {"type":"speech.audio.delta","audio":"AAABAAAAAQAB..."}
...
data: {"type":"speech.audio.done","usage":{"input_tokens":15,"output_tokens":42,"total_tokens":57},"model":"qwen3-tts:1.7b-customvoice","voice":"vivian","language":"auto","seed":0,"format":"pcm","sample_rate":24000,"frames":42,"duration":3.36,"max_frames":4079,"capped":false,"ended":true}
```

Voice clone with `qwen3-tts:1.7b-base` (`flm serve qwen3-tts:1.7b-base`), as a multipart form with the reference as a file:

```bash
curl http://localhost:52625/v1/audio/speech \
  -F model=qwen3-tts:1.7b-base -F input="This sentence is spoken in the voice of the reference clip." \
  -F ref_audio=@ref.wav -F ref_text="What the reference clip says, word for word." -o clone.wav
```

or as JSON with the reference in base64 (Python, `pip install requests`):

```python
import base64

import requests

with open("ref.wav", "rb") as f:
    ref_audio = base64.b64encode(f.read()).decode()

resp = requests.post("http://127.0.0.1:52625/v1/audio/speech", json={
    "model": "qwen3-tts:1.7b-base",
    "input": "This sentence is spoken in the voice of the reference clip.",
    "ref_audio": ref_audio,
    "ref_text": "What the reference clip says, word for word.",
})
resp.raise_for_status()
with open("clone.wav", "wb") as f:
    f.write(resp.content)
```

Both forms give the same audio, byte for byte. The commands and scripts on this page were run as shown against a server started with the commands above (with a real reference clip and its transcript).

Request fields:

| **Field** | **Default** | **Meaning** |
|-----------|-------------|-------------|
| `input` | required | The text to speak, up to 4,096 characters |
| `model` | the served TTS model | `qwen3-tts:1.7b-customvoice` or `qwen3-tts:1.7b-base`; naming the other one loads it in its place |
| `voice` | `vivian` | CustomVoice: one of the 9 voices. An unknown voice is answered 400 with the list |
| `instructions` | none | CustomVoice: how to speak, up to 4,096 characters |
| `language` | `auto` | `auto` or a language name: `chinese`, `english`, `japanese`, `korean`, `german`, `french`, `russian`, `portuguese`, `spanish`, `italian` (codes such as `en` are answered 400) |
| `response_format` | `wav` | `wav` (24 kHz, 16-bit, mono) or `pcm` (raw 16-bit little-endian samples, 24 kHz, mono) |
| `stream_format` | `audio` | `audio`: one body; `sse`: server-sent events (above), always PCM |
| `seed` | `0` | The sampling seed: the same text, settings and seed give the same audio on the same build; change it for another take |
| `do_sample`, `temperature`, `top_k`, `top_p`, `repetition_penalty` | `true`, 0.9, 50, 1.0, 1.05 | Sampling of the talker (the original model's settings). `temperature` > 0 and ≤ 2, `top_p` > 0 and ≤ 1, `top_k` ≥ 0 (0: off), `repetition_penalty` > 0 and ≤ 10 |
| `max_new_tokens` | as many as fit | The most frames (80 ms each). More than fit in the model's 4,096 positions (prompt + frames) is cut to what fits |
| `speed` | 1.0 | Only 1.0: the model has no speed control (anything else is answered 400). Ask for a slower or faster delivery in `instructions` |
| `ref_audio` | required on Base | Base: the voice to clone, a WAV, FLAC or MP3 clip of 0.5 – 30 s, in base64 (or a `data:audio/...;base64,` URL) in JSON, or a file field in a multipart form |
| `ref_text` | none | Base: the transcript of `ref_audio`, for the closest copy of the voice |
| `x_vector_only` | `false` | Base: use only the timbre of `ref_audio`, even with `ref_text` |

A `wav` or `pcm` answer carries the headers `X-FLM-Audio-Frames` (frames made), `X-FLM-Audio-Max-Frames` (the limit for this request), `X-FLM-Audio-Capped` (`true` when `max_new_tokens` was cut to what fits), `X-FLM-Audio-Ended` (`true` when the model finished the text by itself, `false` when it reached the frame limit) and `X-FLM-Audio-Seed`.

### Notes

- Errors are answered 400 with a message that says what to change: an unknown voice or language, `voice` or `instructions` sent to Base, a reference sent to CustomVoice, a missing reference on Base, a reference that cannot be decoded or is shorter than 0.5 s or longer than 30 s, text over 4,096 characters, a prompt longer than the model's 4,096 positions (the text, `instructions` and the voice reference together).
- Requests are spoken one at a time; others wait in line.
- With `--preemption`, the talker runs on the CPU instead of the NPU.
- A TTS model only speaks: a chat request to a server that serves only a TTS model is answered 400, and `flm run` does not take it (use `flm tts`).
- Speech comes out of a sampler, so two seeds give two slightly different readings; the default seed 0 makes every answer repeatable.

### License

The models are released by the Qwen team under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (see the original [CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) and [Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) models). The FastFlowLM packages are converted copies (quantized talker and code predictor) of the original weights.
