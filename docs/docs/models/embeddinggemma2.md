---
layout: docs
title: EmbeddingGemma 2
nav_order: 24
parent: Models
---

## 🧩 Model Card: [embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)

- **Type:** Embedding (text, image and audio, interleaved)
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2)
- **Quantization:** BFP16 (vision and audio encoders BF16)
- **Max Input Size:** 8192 tokens
- **Default Context Length:** NA
- **FLM version:** v1.0.17 or later

▶️ Run with FastFlowLM in PowerShell:

> Embedding models run in Server Mode, alone or alongside an LLM.

### Server Mode

Start with the embedding model enabled:

```shell
flm serve gemma3:4b --embed embed-gemma2:740m
```

As a standalone embedding server (no LLM):

```shell
flm serve embed-gemma2:740m
```

Send requests to `POST /v1/embeddings` with `model` set to `embed-gemma2:740m`.
The default embedding model (`-e 1`) is still `embed-gemma:300m`.

### Request options

`input` is a string, an object, or a non-empty array of either, with one vector
returned per input. The vector has 768 dimensions. On `/v1/embeddings`, request
`128`, `256` or `512` for a shorter, L2-normalized vector.

A text object has a `text` string and optional `task` and `title`, as with
[EmbeddingGemma](../embeddinggemma/). An input of up to 8,192 tokens, including the
task prefix and special tokens, is accepted; a longer one returns HTTP 400 on
`/v1/embeddings`, and the legacy `/api/embeddings` route truncates it.

`input.task` is optional and case-sensitive. A string input, or an omitted, null
or empty task, selects `query`:

| Task | Prompt prefix |
|---|---|
| Default, `query` | <code>task: search result &#124; query: </code> |
| `document` | <code>title: &lt;title&gt; &#124; text: </code> (`none` when omitted) |
| `clustering` | <code>task: clustering &#124; query: </code> |
| `classification` | <code>task: classification &#124; query: </code> |
| `code_retrieval` | <code>task: code retrieval &#124; query: </code> |
| `sentence_similarity`, `summarization` | <code>task: sentence similarity &#124; query: </code> |
| `question_answering` | <code>task: question answering &#124; query: </code> |
| `fact_checking` | <code>task: fact checking &#124; query: </code> |
| `none` | no prefix |

### Image and audio input

An object with a `content` array embeds text, images and audio clips together, in
the order given, as one vector. The parts use the chat request shapes:

| Part | Shape |
|---|---|
| Text | `{"type": "text", "text": "..."}` |
| Image | `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`. PNG, JPEG or WebP, as a data URL or plain Base64; about 256 input tokens per image, whatever its size |
| Audio clip | `{"type": "input_audio", "input_audio": {"data": "<Base64>"}}`. WAV, FLAC, MP3 or Ogg; resampled to 16 kHz mono, one input token per 40 ms, at most 30 s (750 tokens) per clip |

A `task` on a `content` object puts its prompt prefix before the first part; without
one, no prefix is added. Web addresses, video parts, corrupt files and text that
spells out image or audio tokens are refused with HTTP 400.

```json
{"model": "embed-gemma2:740m",
 "input": {"task": "document", "content": [
   {"type": "text", "text": "A red bicycle"},
   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}]}}
```

The Linux text-only build (`linux-text-only` preset) accepts text and images and
refuses audio parts.

> see more API details here → [/v1/embeddings/](https://developers.openai.com/api/reference/python/resources/embeddings/methods/create)

**Example**: OpenAI Client

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="flm")

with open("photo.jpg", "rb") as f:
    image = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

query = client.embeddings.create(model="embed-gemma2:740m", input="a red bicycle")
photo = client.embeddings.create(
    model="embed-gemma2:740m",
    input={"task": "document", "content": [{"type": "image_url", "image_url": {"url": image}}]},
)

print(sum(a * b for a, b in zip(query.data[0].embedding, photo.data[0].embedding)))
```
