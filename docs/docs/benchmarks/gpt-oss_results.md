---
layout: docs
title: gpt-oss
parent: Benchmarks
nav_order: 5
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **gpt-oss-20b** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 32 GB DRAM), FLM **v0.9.32**, default **Performance** NPU power mode.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/gpt-oss_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/gpt-oss_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** | **64k** | **128k** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **gpt-oss-20b** | XDNA2 | 18.2 | 18.0 | 17.4 | 16.3 | 14.5 | 12.0 | 8.7 | 5.7 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **gpt-oss-20b** | XDNA2 | 221 | 326 | 415 | 477 | 473 | 391 |
