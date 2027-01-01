---
layout: docs
title: Ornith
parent: Benchmarks
nav_order: 30
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Ornith-1.5-9B** (`ornith1.5:9b`, `ornith1.5-dflash:9b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 64 GB DRAM, Linux), default **Performance** NPU power mode.
> - Prefill measured with `qwen3.5:9b` (same NPU kernels) on **v1.0.18**; decode, vision, and DFlash measured on **v1.0.17**.

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (`ornith1.5:9b`)** | 10.0 | 9.9 | 9.7 | 9.2 | 8.4 | 7.2 |
| **Prefill (v1.0.18)** | 2,000 | 2,089 | 2,086 | 2,037 | 1,988 | 1,774 |

> Image TTFT (720 px photo, 676 tokens): **1.5 s**.

---

### ⚡ DFlash Speculative Decoding (`ornith1.5-dflash:9b`, TPS)

Greedy decode, 72 prompts. An adaptive guard falls back to standard decoding on low-acceptance prompts.

| **Group** | **Prompts** | **`ornith1.5:9b`** | **`ornith1.5-dflash:9b`** | **Speedup** |
|---|---:|---:|---:|---:|
| Tool calls | 6 | 10.4 | 35.8 | 3.43× |
| Extraction / structured output | 6 | 10.5 | 34.9 | 3.32× |
| Math | 8 | 10.6 | 33.1 | 3.13× |
| Math (thinking on) | 6 | 10.7 | 32.3 | 3.02× |
| Code | 8 | 10.6 | 26.4 | 2.49× |
| Code (thinking on) | 6 | 10.7 | 23.3 | 2.18× |
| Chat | 8 | 10.6 | 18.6 | 1.75× |
| Chat (thinking on) | 6 | 10.7 | 17.9 | 1.68× |
| Long documents (2–6k) | 6 | 10.1 | 12.6 | 1.25× |
| Creative writing | 6 | 10.6 | 13.0 | 1.22× |
| CJK | 6 | 10.6 | 11.4 | 1.07× |
| **All** | **72** | **10.6** | **19.3** | **1.82×** |

> With the default sampler (non-greedy), mean decode is **18.4 TPS** (1.73×).

---

### 🎯 Accuracy

Teacher-forced vs. BF16 (top-20 logprobs, 8 task families, 3,751 positions):

| **Variant** | **Mean KL vs. BF16** | **Top-1 Match** |
|---|---:|---:|
| **`ornith1.5:9b`** | 0.0540 | 94.3% |
| **`ornith1.5-dflash:9b`** | 0.052 | 94.4% |
