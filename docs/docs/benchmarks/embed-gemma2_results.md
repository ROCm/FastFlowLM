---
layout: docs
title: EmbeddingGemma 2
parent: Benchmarks
nav_order: 28
---

## ⚡ Accuracy and Performance Benchmarks

This section reports the accuracy and the speed of EmbeddingGemma 2 (`embed-gemma2:740m`, google/embeddinggemma-2
revision `f9972ac2`, package EmbeddingGemma-2-NPU2) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on a FastFlowLM v1.0.17 pre-release build, under FLM's default NPU power mode, Linux (XRT).
> - Times are measured at the client, through `flm serve` and `POST /v1/embeddings`: decoding the input, tokenizing,
>   the encoders, the text model and the HTTP round trip.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point), 24 CPU threads, 64 GB DRAM, Ubuntu 24.04.

---

### 🎯 Accuracy (relative to the original model)

1,139 inputs: text (short queries, SciFact abstracts, long documents up to 8K tokens, FLORES in 10 languages, code,
image captions, speech transcripts, every task prompt and the 512 / 256 / 128 truncated dimensions), 110 images, 78
speech clips (LibriSpeech and FLEURS, up to 30 s) and 36 interleaved text + image + audio inputs. Embedded by the
original model (Hugging Face Transformers, FP32, CPU) and by FLM. Cosine similarity of the two vectors (1 = identical):

| **Input set** | **Items** | **Cosine mean** | **Cosine min** |
|---|---:|---:|---:|
| Text, short (queries) | 80 | 0.99966 | 0.99922 |
| Text, medium (SciFact abstracts) | 240 | 0.99967 | 0.99879 |
| Text, around the 1024-token sliding window | 40 | 0.99971 | 0.99946 |
| Text, long (up to 8K tokens) | 12 | 0.99978 | 0.99974 |
| Text, lengths at the padding edges | 23 | 0.99968 | 0.99956 |
| Text, image captions | 100 | 0.99982 | 0.99970 |
| Text, speech transcripts | 78 | 0.99957 | 0.99891 |
| Text, multilingual (FLORES) | 200 | 0.99967 | 0.99890 |
| Code | 100 | 0.99977 | 0.99964 |
| Task prompts (query / document / code ...) | 24 | 0.99948 | 0.99859 |
| Truncated dimensions (512 / 256 / 128) | 18 | 0.99975 | 0.99958 |
| Image | 110 | 0.99952 | 0.99892 |
| Audio (speech) | 78 | 0.99918 | 0.99310 |
| Mixed text + image + audio | 36 | 0.99930 | 0.99550 |
| **All** | **1,139** | **0.99962** | **0.99310** |

Retrieval inside each pool with the FLM vectors: share of the top-10 neighbours that match the original model's, and
recall@10 of the relevant items:

| **Retrieval pool** | **Queries** | **Documents** | **Top-10 overlap** | **Recall@10 original** | **Recall@10 FLM** |
|---|---:|---:|---:|---:|---:|
| Code search | 50 | 50 | 99.2% | 100 | 100 |
| Caption → image (Flickr) | 100 | 100 | 97.2% | 100 | 100 |
| Multilingual (FLORES) | 20 | 180 | 100.0% | 100 | 100 |
| Scientific claims (SciFact) | 80 | 256 | 96.8% | 100 | 100 |
| Transcript → speech | 78 | 78 | 95.1% | 100 | 100 |

---

### 🚀 Speed: one input per request

Median of 5 requests after a warm-up.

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

The image time includes sending and decoding the 6.6 MB Base64 photo; smaller images are faster. Tokens count the
task prefix, the special tokens and about 256 tokens per image or one per 40 ms of audio.

---

### 🚀 Speed: many inputs per request

An `input` array is embedded one input after the other: 16 short queries in one request take 607 ms (about 38 ms
per query).
