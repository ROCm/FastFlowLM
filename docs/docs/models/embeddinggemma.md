---
layout: docs
title: EmbeddingGemma
nav_order: 8
parent: Models
---

## 🧩 Model Card: [embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)

- **Type:** Embedding (Sentence Similarity)
- **Think:** No
- **Tool Calling Support:** No
- **Base Model:** [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m)
- **Quantization:** Q4_1
- **Max Chunk Size:** 2048
- **Default Context Length:** NA

▶️ Run with FastFlowLM in PowerShell:  

> Embedding models run in Server Mode, alone or alongside an LLM.

### Server Mode 

Start with embedding model enabled:

```shell
flm serve gemma3:4b --embed embed-gemma:300m
```

As a standalone embedding server (no LLM):

```shell
flm serve embed-gemma:300m
```

`--embed` / `-e` take an embedding model tag (see `flm list`); `1` selects the default (embed-gemma:300m) and `0` disables embeddings alongside a chat model. An unknown tag, or the tag of a different kind of model, stops flm with an error.

Send text to `POST /v1/embeddings` via an OpenAI client or Open WebUI. Set
`model` to `embed-gemma:300m`. Embeddings require `--embed` or an embedding
primary model; requests can select any catalog embedding tag once enabled.

### Request options

`input` is a string, an object with a `text` string and optional `task` and `title`,
or a non-empty array of either, with one vector returned per input. Object inputs
are a FastFlowLM extension to the OpenAI embedding request format; pre-tokenized
input is not supported. The default vector has 768 dimensions. On `/v1/embeddings`,
omit `dimensions`, set it to null, or request `768` for the original vector. Request
`128`, `256` or `512` for a shorter, L2-normalized vector.

`encoding_format` defaults to `float` (a JSON number array). Request `base64` for
the same vector as a Base64 string of little-endian float32 values. Encoding does
not change token usage. Plain string inputs must not be empty. EmbeddingGemma
returns HTTP 400 if an input exceeds 2,048 tokens including the task prefix and
special tokens. Split the text before retrying. The legacy `/api/embeddings`
route keeps its original truncation and numeric output.

For a batch, an invalid item fails the whole request; earlier items may already
have been computed. Extension providers define their own token limits and supported
dimensions.

`input.task` is optional and case-sensitive. A string input, or an omitted, null
or empty task, selects `query`:

| Task | Prompt prefix |
|---|---|
| Default, `query` | <code>task: search result &#124; query: </code> |
| `document` | <code>title: &lt;title&gt; &#124; text: </code> (`none` when omitted) |
| `clustering` | <code>task: clustering &#124; query: </code> |
| `classification` | <code>task: classification &#124; query: </code> |
| `code_retrieval` | <code>task: code retrieval &#124; query: </code> |
| `sentence_similarity` | <code>task: sentence similarity &#124; query: </code> |
| `summarization` | <code>task: summarization &#124; query: </code> |

With `input.task: "document"`, an object input can supply a `title` string; an omitted
or null title uses `none`:

```json
{"model":"embed-gemma:300m","input":{"text":"Paris is in France.","title":"France","task":"document"},"dimensions":768}
```

These input fields and task names describe the built-in `embed-gemma:300m`
model. Every embedding provider accepts a string input; its
object fields, explicit tasks, default task and supported dimensions are
model-specific. Consult the provider's documentation for those details.

> see more API details here → [/v1/embeddings/](https://developers.openai.com/api/reference/python/resources/embeddings/methods/create)

**Example 1**: OpenAI Client

```python

from openai import OpenAI

client = OpenAI(
   base_url="http://127.0.0.1:52625/v1", # FastFlowLM's local API endpoint
   api_key="flm", # Dummy key (FastFlowLM doesn't require authentication)
)

resp = client.embeddings.create(
   model="embed-gemma",
   input="Hi, everyone!"
)

print(resp.data[0].embedding)

```

**Example 2**: Open WebUI  

1. Follow **Open WebUI** setup [guide](https://fastflowlm.com/docs/instructions/server/webui/).  
2. In the **bottom-left corner**, click **`User`** icon, then select **`Settings`**.  
3. In the **bottom panel**, open **`Admin Settings`**.  
4. In the **left sidebar**, navigate to **Documents**.  
5. Set **Embedding Model Engine** to **OpenAI**.  
6. Enter:  
> API Base URL: `http://127.0.0.1:52625/v1` (Open WebUI Desktop) or `http://host.docker.internal:52625/v1` (Open WebUI in Docker)  
> API KEY: `flm` (any value works)    
> Embedding Model: `embed-gemma:300m`     
7. **Save** the setting.   
8. Follow the [RAG + FastFlowLM example](https://fastflowlm.com/docs/instructions/server/webui/#️-example-local-private-database-with-rag--fastflowlm) to launch your **Local Private Database with RAG** all powered by FLM.


---