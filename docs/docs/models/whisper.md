---
layout: docs
title: whisper
nav_order: 7
parent: Models
---

## 🧩 Model Card: [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)

- **Type:** Speech-to-Text (ASR: Automatic Speech Recognition)
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
- **Max Context Length:** NA
- **Default Context Length:** NA

### ⚡ Performance and memory

Whisper processes audio in 30 s windows: the encoder runs once per window, then the decoder writes the text
token by token. Measured on Ryzen AI MAX+ 395 (Strix Halo):

| | before | now |
|---|---|---|
| encoder, per 30 s window | ~1.9 s | **~0.6 s** (Windows: ~0.7 s) |
| 5-minute English recording, wall time | ~44 s | **~25 s** |
| short clip (6 s), wall time | ~2.5 s | **~1.2 s** |

Accuracy is unchanged (FLEURS, 7 languages, 84 files: pooled error 7.50 % before, 7.53 % now; the per-language
differences are single words). FLM v1.0.16 decodes long audio like openai-whisper (window starts and the
temperature fallback below): pooled 6.67 %, and the 5-minute recording no longer loses sentences.

The encoder keeps its dequantised weights in memory: a Whisper-only server uses about **2.3 GB** instead of
~1.0 GB. To trade that memory for speed (~0.8 s per 30 s window instead of ~0.6 s), set
`WHISPER_CACHE_DEQUANT=0` before starting FLM:

```shell
# Linux
WHISPER_CACHE_DEQUANT=0 flm serve --asr whisper-v3:turbo
```
```powershell
# Windows (PowerShell)
$env:WHISPER_CACHE_DEQUANT = "0"; flm serve --asr whisper-v3:turbo
```

`WHISPER_PROFILE=1` prints one line per encoder window with the time spent in each stage (stderr).

Full speed, accuracy and memory tables: [Whisper benchmarks](/docs/benchmarks/whisper_results/).

## 🧩 Model Card: [whisper-medium](https://huggingface.co/openai/whisper-medium)

- **Tag:** `whisper:medium` (`whisper-v3:turbo` stays the default for `--asr 1`)
- **Type:** Speech-to-Text (ASR: Automatic Speech Recognition)
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [openai/whisper-medium](https://huggingface.co/openai/whisper-medium) (769M parameters, 24 encoder and
  24 decoder layers, 80 mel bins), weights in Q4_1 like `whisper-v3:turbo`
- **Package:** [`Whisper-Medium-NPU2`](https://huggingface.co/FastFlowLM/Whisper-Medium-NPU2) (565 MiB; mirror on
  [ModelScope](https://modelscope.cn/models/amd/Whisper-Medium-NPU2)). `flm pull whisper:medium` downloads it
- **Languages:** the 99 languages of openai/whisper-medium; `language` and `prompt` work as with `whisper-v3:turbo`
- **Max Context Length:** NA
- **Default Context Length:** NA
- **FastFlowLM:** 1.0.16 or later

Measured on Ryzen AI 9 HX 370 (Strix Point), same FLEURS set as `whisper-v3:turbo` (84 files, 7 languages):

| | `whisper:medium` | `whisper-v3:turbo` |
|---|---:|---:|
| encoder, per 30 s window | 431 ms | 600 ms |
| decoder, per token | 63.3 ms | 20.4 ms |
| real-time factor (all 84 files) | 0.26 | 0.11 |
| pooled error (WER, CER for Japanese and Chinese) | 9.44 % | 6.67 % |
| Whisper-only server, after transcribing | ~1.95 GB | ~2.4 GB |

`whisper:medium` has 24 decoder layers (turbo has 4), so each token takes about three times as long and a whole
file about 2.3 times as long as with turbo. Its accuracy matches the original model in full precision (pooled
10.00 % on the same files). Use it with
`--asr whisper:medium` / `-a whisper:medium` in every command below.

🧪 **Smoke test** (server mode, any short English recording):

```shell
flm serve --asr whisper:medium
curl http://127.0.0.1:52625/v1/audio/transcriptions -F file=@clip.mp3 -F model=whisper -F response_format=verbose_json
```

Expected: the transcript, with segments that carry `start`/`end`, `avg_logprob`, `compression_ratio` and
`no_speech_prob`.

📝 **Note:**

- Long audio is decoded like openai-whisper (FLM v1.0.16 or later, both Whisper models): a 30 s window whose text
  repeats (compression ratio above 2.4), whose average log-probability is below -1.0, or that skips speech is
  decoded again at temperature 0.2 to 1.0 with a fixed seed, so the same audio always gives the same text.
- Audio FLM cannot decode (for example AAC/M4A) gets HTTP 415 with the reason.
- `flm run ... --timestamps` prints the transcript of `/input <audio>` as `[mm:ss.mmm --> mm:ss.mmm]` lines.
- A text-only build (`-DFLM_ENABLE_AUDIO=OFF`) has no Whisper models.

▶️ Run with FastFlowLM in PowerShell:  

> The ASR model must be used with an LLM (loaded concurrently) in CLI Mode.
> The ASR model can be used as an independent ASR model in Server Mode (flm v0.9.21 and after).

### CLI Mode   

Start with ASR enabled: 

Load the ASR model (whisper-v3:turbo) in the background, with concurrent LLM loading (gemma3:4b).
```shell
flm run gemma3:4b --asr whisper-v3:turbo
```
or
```shell
flm run gemma3:4b -a whisper-v3:turbo
```

`--asr 1` / `-a 1` is the same thing: `1` selects the default ASR model (whisper-v3:turbo).

For whisper-medium:
```shell
flm run gemma3:4b --asr whisper:medium
```

Then, type (replace `filename.mp3` with your audio file path):
```shell
/input "path\to\audio_sample.mp3" summarize it
```

### Server Mode 

Start with ASR enabled: 

- Load the ASR model (whisper-v3:turbo) in the background, with concurrent LLM loading (gemma3:4b).
```shell
flm serve gemma3:4b --asr whisper-v3:turbo
```
or
```shell
flm serve gemma3:4b -a whisper-v3:turbo
```

- Load the ASR model (whisper-v3:turbo) as a standalone ASR model.
```shell
flm serve --asr whisper-v3:turbo
```
or
```shell
flm serve -a whisper-v3:turbo
```

- The same with whisper-medium:
```shell
flm serve gemma3:4b --asr whisper:medium
flm serve --asr whisper:medium
```

`--asr` / `-a` take an ASR model tag (see `flm list`); `1` selects the default (whisper-v3:turbo) and `0` turns it off. An unknown tag, or the tag of a different kind of model, stops flm with an error.

Send audio to `POST /v1/audio/transcriptions` via any OpenAI Client or Open WebUI. The Whisper model loaded with
`--asr` answers every request, whatever `model` name the request gives (only `r2t2:1.7b` is different, see the
[R2T2 page](/docs/models/r2t2/)).

> see more API details here → [/v1/audio/](https://platform.openai.com/docs/api-reference/audio)

**Example 1**: OpenAI Client

```python
# Import the official OpenAI Python SDK (FastFlowLM mirrors the OpenAI API schema)
from openai import OpenAI

# Initialize the client to point at your local FastFlowLM server
# - base_url: FastFlowLM's local OpenAI-compatible REST endpoint
# - api_key: Dummy token; FastFlowLM typically doesn't enforce auth, but the client requires a string
client = OpenAI(
    base_url="http://127.0.0.1:52625/v1",  # FastFlowLM local API endpoint
    api_key="flm",                         # Placeholder key
)

# Open the audio file in binary mode and create a transcription request
# - model: name of the speech-to-text model exposed by FLM (e.g., "whisper-v3")
# - file: file-like object pointing to your audio
with open("audio.mp3", "rb") as f:
    resp = client.audio.transcriptions.create(
        model="whisper-v3",
        file=f,
    )

# Print the transcribed text returned by the server
print(resp.text)
```

**Response formats**: `json` (default), `text`, `verbose_json`, `srt` and `vtt`. `verbose_json` adds the language,
the duration and timed segments. As in openai-whisper, every segment carries the numbers of the 30 s window it was
decoded in: `seek` (the window start, in 10 ms steps), `temperature`, `avg_logprob`, `compression_ratio` and
`no_speech_prob`, plus its own `tokens` (the timestamp tokens around the text included).

**Audio formats**: WAV, FLAC, MP3, Ogg (Vorbis, Opus, FLAC) and WebM/Matroska (Opus). A file that cannot be decoded
(empty, not audio, AAC in `.m4a`) is answered with HTTP 415 and the decoder's reason.

```python
with open("audio.mp3", "rb") as f:
    resp = client.audio.transcriptions.create(model="whisper-v3", file=f, response_format="verbose_json")
for segment in resp.segments:
    print(f"{segment.start:7.2f} {segment.end:7.2f} T={segment.temperature} {segment.text}")
```

**How a window is decoded**: greedy first. A window whose text repeats itself (compression ratio above 2.4), whose
average log probability is below -1.0, or that has a segment of 8 s or more with almost no text (fewer than 4 bytes
per second) is decoded again at temperature 0.2, 0.4, ... 1.0 until it passes; the last try is kept. A window that
looks silent (`no_speech_prob` above 0.6 and average log probability at or below -1.0) is decoded once more at
temperature 0.2 (and on, as above); it gives no text only if it still looks silent, or its text is empty or only
bracketed notes such as `[audio from video]`. The random draws are seeded by the window's position in the audio, so
the same file gives the same text every time. A full window is followed by one that starts at its last timestamp; it
starts at the window's end instead when the 5 s or more after that timestamp are near-digital silence (every sample
below about -72 dBFS).

**Example 2**: Open WebUI

- Follow Open WebUI setup [guide](https://fastflowlm.com/docs/instructions/server/webui/).
- In the bottom-left corner, click User icon, then select Settings.
- In the bottom panel, open Admin Settings.
- In the left sidebar, navigate to Audio.
- Set Speech-to-Text Engine to OpenAI.
- Enter:
> API Base URL: `http://127.0.0.1:52625/v1` (Open WebUI Desktop) or `http://host.docker.internal:52625/v1` (Open WebUI in Docker)   
> API KEY: flm (any value works)    
> STT Model: whisper-large-v3-turbo (type in the model name; can be different)    
- Save the setting.
- You're ready to upload audio files! (Choose an LLM to load and use concurrently)

---