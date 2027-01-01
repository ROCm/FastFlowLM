---
layout: docs
title: Qwen3-Reranker
parent: Benchmarks
nav_order: 27
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **Qwen3-Reranker-8B** (`qwen3-reranker:8b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 64 GB, Ubuntu 24.04 XRT), FLM **v1.0.17** (pre-release build), default **Performance** NPU power mode.
> - End-to-end client times via `POST /v1/rerank` (median of 3 runs).

---

### 🚀 Speed: One Document

| **Prompt length** | **512** | **1k** | **2k** | **4k** | **8k** |
|---|---:|---:|---:|---:|---:|
| **Time to score (s)** | 0.82 | 1.43 | 2.86 | 5.89 | 13.69 |
| **Prompt speed (TPS)** | 621 | 717 | 717 | 695 | 598 |

### 🚀 Speed: One Query, Many Documents

| **Docs × tokens** | **Prompt tokens** | **Request time (s)** | **Prompt speed (TPS)** |
|---|---:|---:|---:|
| 10 × 128 | 2,127 | 2.24 | 951 |
| 50 × 128 | 10,636 | 10.50 | 1,013 |
| 10 × 256 | 3,404 | 4.21 | 808 |
| 50 × 256 | 17,028 | 18.91 | 901 |
| 10 × 512 | 5,966 | 8.15 | 732 |
| 50 × 512 | 29,830 | 38.85 | 768 |

---

### 🎯 Accuracy vs. Original BF16 (NDCG@10)

| **Eval set** | **Queries** | **Pairs** | **BF16** | **FLM (NPU)** |
|---|---:|---:|---:|---:|
| SciDocsRR (English) | 30 | 900 | 96.93 | 96.18 |
| T2Reranking (Chinese) | 20 | 257 | 80.87 | 82.60 |
| **All** | **50** | **1,157** | **90.51** | **90.75** |
