---
layout: docs
title: Hy-Memory
parent: Benchmarks
nav_order: 14
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Hy-Memory-30B-A3B** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ (Strix Halo, 128 GB DRAM), FLM **v1.0.13** (pre-release build), default **Performance** NPU power mode.

---

### 🚀 Decoding, Prefill & TTFT

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** |
|---|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 19.3 | 18.4 | 16.9 | 14.5 | 11.4 |
| **Prefill (TPS)** | 181 | 249 | 259 | 223 | 192 |
| **TTFT (s)** | 5.4 | — | 15.7 | 37 | 83 |
