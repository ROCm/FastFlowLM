---
layout: docs
title: Parakeet-TDT
nav_order: 22
parent: Models
---

## 🧩 Model Card: [parakeet-tdt-v2:0.6b](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)

- **Type:** Speech-to-Text (ASR: Automatic Speech Recognition), English only
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) (CC-BY-4.0)
- **Parameters:** 600M (FastConformer encoder, TDT decoder: 2-layer LSTM and joint network)
- **Weights:** BF16 ([FastFlowLM/Parakeet-TDT-0.6B-v2-NPU2](https://huggingface.co/FastFlowLM/Parakeet-TDT-0.6B-v2-NPU2))
- **Languages:** English, with punctuation and capitalization
- **Requires:** FLM v1.0.17 or later

On Linux with XRT, the 24 encoder blocks and the greedy TDT decoding loop run on the NPU; the log-mel front end, the
subsampling and the attention core run on the CPU. On Windows and on the HRX backend the model runs on the CPU by
default. Audio of any length is cut into chunks of at most 30 s, at the quietest moment of each chunk's last 5 s.

### Server Mode

The model is the server's ASR model, beside a chat model; `flm run` does not take it.

```bash
flm serve -a parakeet-tdt-v2:0.6b
curl http://localhost:52625/v1/audio/transcriptions \
  -F file=@audio.wav -F model=parakeet-tdt-v2:0.6b -F response_format=verbose_json
```

> In PowerShell, call `curl.exe` explicitly (`curl` is an alias for `Invoke-WebRequest`).

`v1/audio/transcriptions` accepts `response_format` = `json`, `text`, `verbose_json` (segments and word times), `srt` or
`vtt`, `stream` (OpenAI `transcript.text.delta` events, one per segment with its `start`, `end` and `words`, then
`transcript.text.done` and `[DONE]`) and `language` (empty, `en` or `english`, in any case; any other language is
answered 400). Audio that cannot be decoded is answered with HTTP 415.

---

## 🧩 Model Card: [parakeet-tdt-v3:0.6b](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)

- **Type:** Speech-to-Text (ASR: Automatic Speech Recognition), 25 European languages
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (CC-BY-4.0)
- **Parameters:** 600M (FastConformer encoder, TDT decoder: 2-layer LSTM and joint network)
- **Weights:** BF16 ([FastFlowLM/Parakeet-TDT-0.6B-v3-NPU2](https://huggingface.co/FastFlowLM/Parakeet-TDT-0.6B-v3-NPU2))
- **Languages:** Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek,
  Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish,
  Swedish, Ukrainian; with punctuation and capitalization
- **Requires:** FLM v1.0.17 or later

v3 runs like v2: on Linux with XRT the encoder blocks and the greedy TDT decoding loop run on the NPU, on Windows and on
the HRX backend the model runs on the CPU. Its joint network has 8,198 outputs (v2: 1,030); on the NPU the rows of the
first 1,024 tokens, blank and the durations stay on the cores and the other token rows stream from memory at every step.

```bash
flm serve -a parakeet-tdt-v3:0.6b
curl http://localhost:52625/v1/audio/transcriptions \
  -F file=@audio.wav -F model=parakeet-tdt-v3:0.6b -F language=de -F response_format=verbose_json
```

The endpoint takes the same `response_format` values as v2. The model finds the language itself, so `language` does not
steer it; it may be empty, one of the 25 ISO 639-1 codes (`bg`, `cs`, `da`, `de`, `el`, `en`, `es`, `et`, `fi`, `fr`,
`hr`, `hu`, `it`, `lt`, `lv`, `mt`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`) or the language's English
name, in any case; any other language is answered 400. `verbose_json` reports the name of the language given (`german`
for `de`), or `""` when none is given.
