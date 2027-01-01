---
layout: docs
title: Hy-MT2
parent: Benchmarks
nav_order: 13
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Hy-MT2-1.8B** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 370 (Strix Point, 32 GB DRAM), default **Performance** NPU power mode.
> - **1k–4k:** FLM **v1.0.13** (Q4_K); **8k–16k:** FLM **v1.0.5** (Q4_0; not directly comparable with 1k–4k). Benchmarked up to 16k context.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/hy_mt2_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/hy_mt2_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** |
|---|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 43.2 | 41.5 | 38.9 | 28.4 | 19 |
| **Prefill (TPS)** | 1,701 | 1,574 | 1,388 | 912 | 723 |
