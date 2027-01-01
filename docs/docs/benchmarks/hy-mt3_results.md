---
layout: docs
title: Hy-MT3
parent: Benchmarks
nav_order: 14
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Hy-MT3-1.8B** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 370 (Strix Point, 32 GB DRAM), FLM **v1.0.14**, default **Performance** NPU power mode.
> - Benchmarked up to 8k context (same NPU kernels as [Hy-MT2](../hy-mt2_results/)).

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** |
|---|---:|---:|---:|---:|
| **Decode (TPS)** | 42.3 | 40.5 | 38.4 | 33.8 |
| **Prefill (TPS)** | 1,636 | 1,569 | 1,376 | 1,120 |
