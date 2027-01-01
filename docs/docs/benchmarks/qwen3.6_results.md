---
layout: docs
title: Qwen 3.6
parent: Benchmarks
nav_order: 10
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Qwen3.6-35B-A3B** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 96 GB DRAM), FLM **v0.9.45**, default **Performance** NPU power mode.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/qwen36_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/qwen36_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 17.5 | 17.2 | 16.6 | 15.6 | 13.8 | 11.2 |
| **Prefill (TPS)** | 102 | 145 | 202 | 246 | 277 | 281 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---|---:|---:|---:|---:|
| **Qwen3.6-35B-A3B** | XDNA2 | 11.3 | 17.8 | 28.5 | 59.2 |

> Prompt: `"Describe this image."`
