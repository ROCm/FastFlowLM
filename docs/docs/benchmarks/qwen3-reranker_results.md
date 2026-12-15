---
layout: docs
title: Qwen3-Reranker
parent: Benchmarks
nav_order: 27
---

## ⚡ Accuracy and Performance Benchmarks

This section reports the accuracy and the speed of Qwen3-Reranker-8B (`qwen3-reranker:8b`) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on a FastFlowLM v1.0.17 pre-release build (main, 1.0.16-60-ga212556f), under FLM's default NPU power mode (Performance), Linux (XRT).
> - Times are measured at the client, through `flm serve` and `POST /v1/rerank`: tokenizing, scoring and the HTTP round trip.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point), 24 CPU threads, 64 GB DRAM, Ubuntu 24.04.

---

### 🎯 Accuracy (relative to the original model)

50 queries with 1,157 query–document pairs from two public reranking sets: the first 30 test queries of SciDocsRR
(English, 5 relevant and 25 unrelated paper titles each) and the first 20 dev queries of T2Reranking (Chinese, 10 to
17 web passages each), with a task instruction per set. Scored by the original model (Hugging Face Transformers,
BF16, CPU) and by FLM. NDCG@10 (how well the relevant documents are ranked into the top 10; 100 = perfect):

| **Eval set** | **Queries** | **Pairs** | **BF16 original NDCG@10** | **FLM (NPU) NDCG@10** |
|--------------|------------:|----------:|--------------------------:|----------------------:|
| SciDocsRR (English) | 30 | 900 | 96.93 | 96.18 |
| T2Reranking (Chinese) | 20 | 257 | 80.87 | 82.60 |
| **All** | **50** | **1,157** | **90.51** | **90.75** |

Difference FLM − original over all queries: +0.24 points (−0.78 … +1.29, paired 95% bootstrap interval), so no
measurable loss.

---

### 🚀 Speed: one document

One document per request; the prompt (template, instruction, query and document) is L tokens. Median of 3 requests
after a warm-up.

| **Prompt length (tokens)** | **512** | **1k** | **2k** | **4k** | **8k** |
|----------------------------|--------:|-------:|-------:|-------:|-------:|
| Time to score (s)          | 0.82 | 1.43 | 2.86 | 5.89 | 13.69 |
| Prompt speed (tokens/s)    | 621 | 717 | 717 | 695 | 598 |

---

### 🚀 Speed: one query, many documents

One request with 10 or 50 documents of 128, 256 or 512 tokens each. The documents are scored together, several per
pass over the weights. Median of 3 requests after a warm-up.

| **Documents × tokens** | **Prompt tokens** | **Request time (s)** | **Prompt speed (tokens/s)** |
|------------------------|------------------:|---------------------:|----------------------------:|
| 10 × 128 | 2,127 | 2.24 | 951 |
| 50 × 128 | 10,636 | 10.50 | 1,013 |
| 10 × 256 | 3,404 | 4.21 | 808 |
| 50 × 256 | 17,028 | 18.91 | 901 |
| 10 × 512 | 5,966 | 8.15 | 732 |
| 50 × 512 | 29,830 | 38.85 | 768 |

Prompt tokens count the template, instruction and query once per document, as `usage.prompt_tokens` does.
