---
layout: docs
title: EmbeddingGemma 2
parent: Benchmarks
nav_order: 28
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **EmbeddingGemma 2** (`embed-gemma2:740m`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 64 GB, Ubuntu 24.04 XRT), FLM **v1.0.17** (pre-release build), default NPU power mode.
> - End-to-end client times via `POST /v1/embeddings` (single-input times: median of 5 runs after warm-up).

---

### 🚀 Speed

| **Input** | **Tokens** | **Latency (ms)** | **Tokens/s** |
|---|---:|---:|---:|
| Query (short text) | 15 | 40.4 | 371 |
| Document, 512 tokens | 508 | 49.6 | 10,236 |
| Document, 1K tokens | 1,018 | 63.0 | 16,156 |
| Document, 2K tokens | 2,048 | 90.0 | 22,750 |
| Document, 4K tokens | 4,068 | 175.2 | 23,222 |
| Document, 8K tokens | 8,108 | 408.8 | 19,836 |
| Image (12 MP JPEG photo) | 270 | 285.6 | 945 |
| Audio, 5 s | 268 | 86.1 | 3,114 |
| Audio, 30 s | 754 | 129.3 | 5,830 |
| Text + image + audio | 510 | 199.8 | 2,553 |

> Batched: 16 short queries in one request take 607 ms (~38 ms/query).

---

### 🎯 Accuracy vs. Original FP32 Model

**Cosine similarity (1,139 inputs; 1.0 = identical):**

| **Input set** | **Items** | **Cosine mean** | **Cosine min** |
|---|---:|---:|---:|
| Text (short / medium / long / code / multilingual) | 897 | 0.99968 | 0.99859 |
| Truncated dimensions (512 / 256 / 128) | 18 | 0.99975 | 0.99958 |
| Image | 110 | 0.99952 | 0.99892 |
| Audio (speech) | 78 | 0.99918 | 0.99310 |
| Mixed text + image + audio | 36 | 0.99930 | 0.99550 |
| **All** | **1,139** | **0.99962** | **0.99310** |

**Retrieval (Recall@10 & top-10 overlap):**

| **Pool** | **Queries / Docs** | **Top-10 overlap** | **Recall@10 (FP32 / FLM)** |
|---|---:|---:|---:|
| Code search | 50 / 50 | 99.2% | 100 / 100 |
| Caption → image (Flickr) | 100 / 100 | 97.2% | 100 / 100 |
| Multilingual (FLORES) | 20 / 180 | 100.0% | 100 / 100 |
| Scientific claims (SciFact) | 80 / 256 | 96.8% | 100 / 100 |
| Transcript → speech | 78 / 78 | 95.1% | 100 / 100 |
