---
layout: docs
title: LLaMA 3.x
parent: Benchmarks
nav_order: 1
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for LLaMA 3.x on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 32 GB DRAM), FLM **v0.9.30**, default **Performance** NPU power mode.
> - Fine-tuned models perform comparably to their base models.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/llama3_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/llama3_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** | **64k** | **128k** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LLaMA 3.2 1B** | XDNA2 | 64.5 | 62.2 | 58.9 | 53.9 | 45.5 | 35.0 | 24.1 | 13.6 |
| **LLaMA 3.2 3B** | XDNA2 | 26.3 | 25.5 | 24.1 | 21.7 | 18.0 | 13.6 | 9.0 | OOM |
| **LLaMA 3.1 8B** | XDNA2 | 12.8 | 12.6 | 12.2 | 11.5 | 10.2 | 8.5 | OOM | OOM |

> `OOM`: Out of Memory (NPU can access <50% of system DRAM; systems with >32 GB RAM support longer contexts).

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **LLaMA 3.2 1B** | XDNA2 | 1,686 | 2,136 | 2,339 | 2,212 | 1,706 | 1,157 |
| **LLaMA 3.2 3B** | XDNA2 | 766 | 910 | 991 | 933 | 721 | 500 |
| **LLaMA 3.1 8B** | XDNA2 | 403 | 472 | 495 | 467 | 381 | 281 |
