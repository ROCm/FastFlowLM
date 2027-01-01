---
layout: docs
title: Flint
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Flint 1.1** (`flint1.1:40b-a2.5b`, 39.8B MoE / ~2.5B active) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Linux), FLM **v1.0.17**, default **Performance** NPU power mode.
> - Needs ~28 GB RAM at 32k context (64 GB+ recommended).

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 21.7 | 21.4 | 20.8 | 19.8 | 18.0 | 15.1 |
| **Prefill (TPS)** | 550 | 795 | 1,025 | 955 | 851 | 693 |

---

### 🎯 Accuracy

Teacher-forced vs. BF16 (top-20 logprobs, 3,959 positions over 7 task families):

| **Task family** | **Positions** | **KL vs. BF16** | **Top-1 match** |
|---|---:|---:|---:|
| sweep | 512 | 0.0187 | 95.5% |
| chat | 347 | 0.0235 | 95.1% |
| reason | 1,958 | 0.0201 | 96.5% |
| code | 384 | 0.0176 | 94.8% |
| tools | 310 | 0.0263 | 94.2% |
| long | 192 | 0.0108 | 98.4% |
| multi | 256 | 0.0223 | 94.5% |
| **All** | **3,959** | **0.0202** | **95.9%** |
