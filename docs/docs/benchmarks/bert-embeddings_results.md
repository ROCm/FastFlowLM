---
layout: docs
title: BERT Embeddings (BGE & MiniLM)
parent: Benchmarks
nav_order: 29
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **BERT Embeddings** (`all-minilm:l6-v2`, `bge-small:en-v1.5`, `bge-base:en-v1.5`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI NPU2 (Ubuntu 24.04 XRT), FLM **v1.0.18** (pre-release build), default NPU power mode.
> - End-to-end median HTTP latency via `POST /v1/embeddings` (median of 5 runs after warm-up; 32-text batch uses 15-token sentences).

---

### 🚀 Speed

| **Model** | **Dims** | **56 tok** | **110 tok** | **218 tok** | **434 tok** | **32-text batch** |
|---|---:|---:|---:|---:|---:|---:|
| `all-minilm:l6-v2` | 384 | 2.04 ms | 2.23 ms | 2.50 ms | — (max 256) | 2,717 texts/s |
| `bge-small:en-v1.5` | 384 | 3.55 ms | 3.37 ms | 3.28 ms | 9.38 ms | 2,800 texts/s |
| `bge-base:en-v1.5` | 768 | 7.93 ms | 7.54 ms | 40.37 ms | 41.31 ms | 775 texts/s |

- Direct fast kernels serve up to 256 tokens (384d) and 128 tokens (768d); longer inputs up to 512 tokens use the slotted 512-token kernel.
- Batch packing matches single-item inference with cosine similarity `1.000000`.

---

### 🎯 Accuracy vs. Original FP32 Model

Evaluated on 619 text inputs ≤ 512 tokens (`short`, `mid`, `code`, `multilingual`, `pad`) against FP32 Hugging Face references (1.0 = identical):

| **Model** | **Items** | **Cosine mean** | **Cosine min** | **Code / FLORES / SciFact top-10 overlap** | **Recall@10 (FP32 / FLM)** |
|---|---:|---:|---:|---|---|
| `all-minilm:l6-v2` | 619 | 0.99942 | 0.99845 | 98.4% / 98.5% / 98.0% | 92.0 / 92.0 · 100 / 100 · 82.5 / 82.5 |
| `bge-small:en-v1.5` | 619 | 0.99983 | 0.99957 | 99.2% / 97.5% / 98.6% | 92.0 / 92.0 · 100 / 100 · 82.5 / 82.5 |
| `bge-base:en-v1.5` | 619 | 0.99974 | 0.99934 | 98.6% / 97.0% / 97.9% | 92.0 / 92.0 · 100 / 100 · 83.8 / 83.8 |
