---
layout: docs
title: Qwen3-ASR
nav_order: 26
parent: Models
---

## 🧩 Model Card: [qwen3-asr:1.7b](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)

- **Type:** Speech-to-Text (ASR: Automatic Speech Recognition)
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) (Apache-2.0)
- **Parameters:** 2B (0.3B audio encoder + 1.7B text decoder)
- **Quantization:** decoder mixed Q4_1 / Q8_0 (Q8_0 for v_proj and down_proj; the Q4_1 weights are fitted with GPTQ on calibration audio), read by the NPU for the prompt and for decoding; audio encoder BF16, run on the NPU in bfp16
- **Weights:** [FastFlowLM/Qwen3-ASR-1.7B-NPU2](https://huggingface.co/FastFlowLM/Qwen3-ASR-1.7B-NPU2)
- **Languages:** 30, with automatic language detection: Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian
- **Max / Default Context Length:** 2k tokens (12.5 audio tokens per second), enough for one piece of about a minute and its text. Requests have no length limit: audio longer than a minute is transcribed in pieces of about a minute, cut at quiet moments.
- **Requires:** FLM v1.0.17 or later

Qwen3-ASR-1.7B is Qwen's speech recognition model. FastFlowLM transcribes **whole audio files**. The audio encoder, the prompt processing and the 28 decoder layers run on the NPU. The model runs on the same engine as [Confucius4-R2T2](../r2t2/), which is a fine-tune of it, but with its own NPU kernels.

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run qwen3-asr:1.7b
```

Then, type (replace `audio.wav` with your audio file path; wav, flac, mp3 and ogg are supported, any sample rate or channel count):

```shell
/input "path\to\audio.wav"
```

### Server Mode

PowerShell:

```powershell
flm serve qwen3-asr:1.7b
curl.exe http://localhost:52625/v1/audio/transcriptions `
  -F file=@audio.wav -F model=qwen3-asr:1.7b
```

bash:

```bash
flm serve qwen3-asr:1.7b
curl http://localhost:52625/v1/audio/transcriptions \
  -F file=@audio.wav -F model=qwen3-asr:1.7b
```

```json
{"model":"qwen3-asr:1.7b","text":"However, due to the slow communication channels, styles in the West could lag behind by 25 to 30 years."}
```

> In PowerShell, `curl` is an alias for `Invoke-WebRequest`, which does not understand `-H`, `-d` or `-F`. Use `Invoke-RestMethod`, or call `curl.exe` explicitly.

The OpenAI-compatible `v1/audio/transcriptions` endpoint accepts:

- `response_format` = `json`, `text`, `verbose_json` (with the detected `language`), `srt` or `vtt`. The `srt` / `vtt` / `verbose_json` formats carry one segment for the whole file; the model does not produce word timestamps.
- `language`: one of the 30 languages by name (e.g. `English`, `Chinese`) or its ISO 639-1 code (e.g. `en`, `zh`); empty = automatic detection; anything else is answered 400 with the supported list.
- `prompt`: context / hot words (names, terms, topic).

Audio that cannot be decoded is answered with HTTP 400. `stream=true` is answered 400 ("this model transcribes whole files only"): live streaming is what [Confucius4-R2T2](../r2t2/) was trained for. A chat completion with an `input_audio` part also gives the transcript.

### As the ASR model (`-a`)

Qwen3-ASR can be the server's speech-to-text model next to a chat model, so that a request for either one never reloads the other. With [Qwen3-TTS](../qwen3-tts/) as well, one server listens, answers and speaks:

```shell
flm serve -a qwen3-asr:1.7b                                                 # speech-to-text only
flm serve qwen3:8b -a qwen3-asr:1.7b --tts qwen3-tts:1.7b-customvoice       # chat + speech-to-text + text-to-speech
```

With `-a qwen3-asr:1.7b` every `v1/audio/transcriptions` request is answered by Qwen3-ASR, whatever `model` it names. The `-a` option of `flm run` accepts Whisper only; use `flm run qwen3-asr:1.7b` (above) on the command line.

Voice to text to answer to voice, against the second server above (Python, `pip install requests`):

```python
import requests

BASE = "http://127.0.0.1:52625/v1"

with open("audio.wav", "rb") as f:
    question = requests.post(f"{BASE}/audio/transcriptions",
                             files={"file": f}, data={"model": "qwen3-asr:1.7b"}).json()["text"]
print("You said:", question)

reply = requests.post(f"{BASE}/chat/completions", json={
    "model": "qwen3:8b",
    "messages": [{"role": "user", "content": "In one short sentence, what does this mean? " + question + " /no_think"}],
}).json()["choices"][0]["message"]["content"]
print("Answer:", reply)

speech = requests.post(f"{BASE}/audio/speech", json={
    "model": "qwen3-tts:1.7b-customvoice", "input": reply, "voice": "ryan",
})
speech.raise_for_status()
with open("answer.wav", "wb") as f:
    f.write(speech.content)
```

The commands and the script were run as shown against a server started with the commands above.

### Notes

- Every request is its own transcription: nothing is kept between requests; the same file gives the same text every time.
- Long recordings: audio longer than a minute is split at quiet moments (within 5 s of each minute) and the pieces are transcribed one by one, the way the reference `qwen_asr` package splits long audio.

### License

The model is released by the Qwen team under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (see the [original model](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)). The FastFlowLM package is a converted copy (quantized decoder, re-ordered encoder weights) of the original weights.
