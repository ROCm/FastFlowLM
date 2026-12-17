---
layout: docs
title: Qwen3-Reranker
nav_order: 23
parent: Models
---

## 🧩 Model Card: [Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B)

- **Type:** Reranker (text ranking: scores how well each document answers a query)
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** No; within one request the instruction and query are computed once and shared by all documents
- **Base Model:** [Qwen/Qwen3-Reranker-8B](https://huggingface.co/Qwen/Qwen3-Reranker-8B) (Apache-2.0)
- **Quantization:** Q4_1
- **Package:** [FastFlowLM/Qwen3-Reranker-8B-NPU2](https://huggingface.co/FastFlowLM/Qwen3-Reranker-8B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Qwen3-Reranker-8B-NPU2))
- **Default Context Length:** 8k tokens per query–document pair (instruction, query, document and prompt template together)
- **Requires:** FLM v1.0.17 or later, XDNA2 NPU

The model reads the instruction, the query and one document, and answers "yes" or "no". The relevance score is
the probability of "yes": sigmoid(logit("yes") − logit("no")), between 0 and 1. A document's score does not depend
on the other documents in the request or on their order. Several documents are scored together in one pass over the
weights, up to 4,096 prompt tokens per pass; a longer document is scored on its own.

### Server Mode

The reranker is served alone, as the server's model. `flm run` and `flm bench` do not take it, and the chat routes
answer HTTP 400.

```shell
flm serve qwen3-reranker:8b
```

Send the query and the documents to `POST /v1/rerank` (also `/rerank`, `/v1/reranking` and `/api/rerank`):

```bash
curl http://localhost:52625/v1/rerank -H "Content-Type: application/json" -d '{
  "model": "qwen3-reranker:8b",
  "query": "What is the capital of China?",
  "documents": ["The capital of China is Beijing.", "Gravity is a force that attracts two bodies towards each other."],
  "top_n": 1,
  "return_documents": true
}'
```

> In PowerShell, call `curl.exe` explicitly (`curl` is an alias for `Invoke-WebRequest`).

The reply lists the documents from the highest score to the lowest:

```json
{"model": "qwen3-reranker:8b", "object": "list",
 "results": [{"index": 0, "relevance_score": 0.9937100410461426, "document": {"text": "The capital of China is Beijing."}}],
 "usage": {"prompt_tokens": 175, "total_tokens": 175}}
```

### Request options

| Field | Meaning |
|---|---|
| `query` | the search query (string, required) |
| `documents` | a non-empty list of strings, or of objects with a `text` string (required) |
| `model` | optional; the served reranker by default |
| `top_n` | return only the best n results (a positive integer; default: all) |
| `return_documents` | `true` adds each document's text to its result (default `false`) |
| `instruction` | the task description in the prompt (default: `Given a web search query, retrieve relevant passages that answer the query`) |

`index` is the document's position in the request. `usage.prompt_tokens` counts the tokens of every
query–document prompt. A document too long for the 8k context is cut so that its prompt fits; the server log
then reports how many documents were cut. Requests are scored one at a time. A request whose client disconnects is
stopped.

The model card recommends an `instruction` written for the task, in English, for example `Given a title of a
scientific paper, retrieve the titles of other relevant papers`.

---
