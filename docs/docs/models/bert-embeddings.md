---
layout: docs
title: BERT Embeddings (BGE & MiniLM)
nav_order: 25
parent: Models
---

## 🧩 Model Cards: BERT Embeddings (`bge-small`, `all-minilm`, `bge-base`)

FastFlowLM includes a fused single-dispatch INT8 BERT encoder on AMD Ryzen™ AI NPU2 (`aie2p`) supporting three widely used text embedding models:

| Model tag | Upstream checkpoint | Dimensions | Layers | Pooling | License |
|---|---|---:|---:|---|---|
| `bge-small:en-v1.5` | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 384 | 12 | CLS | MIT |
| `all-minilm:l6-v2` | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 384 | 6 | Mean | Apache-2.0 |
| `bge-base:en-v1.5` | [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 768 | 12 | CLS | MIT |

- **Type:** Text Embedding (L2-normalized, multi-text batch packing)
- **Quantization:** Row-wise INT8 weights with BF16 scales + FP32 LayerNorm/biases
- **Max Input Size:** 512 tokens for `bge-small:en-v1.5` and `bge-base:en-v1.5`; 256 tokens for `all-minilm:l6-v2` (matching upstream `sentence_bert_config.json`, including `[CLS]` and `[SEP]`)
- **Requires FLM >= v1.0.18**

### Server Mode

As a standalone embedding server (no LLM):

```shell
flm serve bge-small:en-v1.5
```

Alongside an LLM:

```shell
flm serve gemma3:4b --embed bge-small:en-v1.5
```

### Request options

Send requests to `POST /v1/embeddings` with `model` set to `bge-small:en-v1.5`, `all-minilm:l6-v2`, or `bge-base:en-v1.5`.

- `input` can be a string or a non-empty array of strings. Multiple short texts in one request are packed together into a single NPU dispatch while preserving exact per-text attention isolation.
- Inputs up to each model's max input size (512 tokens for BGE, 256 tokens for `all-minilm:l6-v2`, including `[CLS]` and `[SEP]`) are accepted; longer inputs return HTTP 400 on `/v1/embeddings` (and are truncated on `/api/embeddings`).
- Only each model's native dimension (`384` or `768`) is supported; `task` and `title` options are not supported on BERT models.

**Example:** OpenAI Client

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="flm")

resp = client.embeddings.create(
    model="bge-small:en-v1.5",
    input=[
        "FastFlowLM accelerates embeddings on AMD Ryzen AI NPU.",
        "Multiple short texts share a single NPU dispatch.",
    ],
)
print(len(resp.data), len(resp.data[0].embedding))
```
