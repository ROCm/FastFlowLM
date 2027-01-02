---
layout: docs
title: BERT Embeddings (BGE & MiniLM)
parent: Benchmarks
nav_order: 29
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **BERT Embeddings** (`all-minilm:l6-v2`, `bge-small:en-v1.5`, `bge-base:en-v1.5`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ 395 (Strix Halo, XRT), FLM **v1.0.18** (pre-release build), default NPU power mode.
> - End-to-end median HTTP latency via `POST /v1/embeddings`. Short text = 63 tokens; 32-text batch averages 17 tokens/text.

---

### 🚀 Speed

| **Model** | **Dims** | **Short text (63 tok)** | **123 tok** | **249 tok** | **499 tok** | **32-text batch** |
|---|---:|---:|---:|---:|---:|---:|
| `all-minilm:l6-v2` | 384 | 3.6 ms | 3.8 ms | 4.0 ms | 9.5 ms | 1,190 texts/s |
| `bge-small:en-v1.5` | 384 | 5.7 ms | 5.6 ms | 6.1 ms | 15.9 ms | 893 texts/s |
| `bge-base:en-v1.5` | 768 | 11.9 ms | 12.2 ms | 57.2 ms | 58.9 ms | 236 texts/s |

- Direct fast kernels serve up to 256 tokens (384d) and 128 tokens (768d); longer inputs up to 512 tokens use the slotted 512-token kernel.

---

### 🎯 Accuracy vs. Original FP32 Model

| **Model** | **Min cosine vs FP32 HF (short / 199 tok / 459 tok)** |
|---|---:|
| `all-minilm:l6-v2` | ≥ 0.9994 |
| `bge-small:en-v1.5` | ≥ 0.9998 |
| `bge-base:en-v1.5` | ≥ 0.9998 |
