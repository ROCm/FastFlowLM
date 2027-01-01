---
layout: docs
title: Qwen2.5
parent: Benchmarks
nav_order: 8
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for Qwen2.5 on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 32 GB DRAM), FLM **v0.9.33**, default **Performance** NPU power mode.
> - Fine-tuned models perform comparably to their base models.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/qwen25_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/qwen25_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-3B-Instruct** | XDNA2 | 23.5 | 22.5 | 19.8 | 16.8 | 12.5 | 8.4 |
| **Qwen2.5-VL-3B-Instruct** | XDNA2 | 23.5 | 22.5 | 19.8 | 16.8 | 12.5 | 8.4 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-3B-Instruct** | XDNA2 | 660 | 809 | 899 | 891 | 741 | 532 |
| **Qwen2.5-VL-3B-Instruct** | XDNA2 | 660 | 809 | 899 | 891 | 741 | 532 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-VL-3B-Instruct** | XDNA2 | 4.3 | 7.9 | 13.3 | 36.4 |

> Prompt: `"Describe this image."`
