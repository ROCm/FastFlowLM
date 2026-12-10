---
layout: docs
title: Cohere Transcribe 2
nav_order: 21
parent: Models
---

## 🧩 Model Card: [cohere-transcribe2:nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

- **Type:** Speech-to-Text (ASR: Automatic Speech Recognition)
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache-2.0)
- **Parameters:** 456M (FastConformer encoder, 4-layer decoder, word-timestamp heads)
- **Weights:** BF16, as Cohere publishes them
- **Languages:** 14 (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh)
- **Requires:** FLM v1.0.16 or later

The log-mel front end, the encoder, the batched greedy decoder and the CTC word alignment run on the NPU (Linux, XRT).
On the HRX backend only the encoder's matrix products run on the NPU. Audio of any length is cut into chunks of at most
35 s at quiet moments.

### Server Mode

The model is the server's ASR model, beside a chat model; `flm run` does not take it.

```bash
flm serve -a cohere-transcribe2:nano
curl http://localhost:52625/v1/audio/transcriptions \
  -F file=@audio.wav -F model=cohere-transcribe2:nano -F response_format=verbose_json
```

> In PowerShell, call `curl.exe` explicitly (`curl` is an alias for `Invoke-WebRequest`).

`v1/audio/transcriptions` accepts `response_format` = `json`, `text`, `verbose_json` (segments and word times), `srt` or
`vtt`, `stream` (OpenAI `transcript.text.delta` events, one per segment with its `start`, `end` and `words`, then
`transcript.text.done` and `[DONE]`) and `language` (ISO 639-1 code of one of the 14 languages; empty =
automatic detection; anything else is answered 400 with the list). Audio that cannot be decoded is answered with HTTP 415.
