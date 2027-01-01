---
layout: docs
title: Nanbeige4.1
parent: Benchmarks
nav_order: 11
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Nanbeige4.1-3B** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 32 GB DRAM), FLM **v0.9.38**, default **Performance** NPU power mode.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/nanbeige4.1_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/nanbeige4.1_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 23.5 | 22.3 | 20.4 | 17.3 | 13.3 | 9.0 |
| **Prefill (TPS)** | 612 | 731 | 742 | 686 | 523 | 343 |
