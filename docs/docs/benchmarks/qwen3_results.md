---
layout: docs
title: Qwen 3
parent: Benchmarks
nav_order: 2
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for Qwen 3 on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 32 GB DRAM), FLM **v0.9.31**, default **Performance** NPU power mode.
> - Fine-tuned models perform comparably to their base models.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/qwen3_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/qwen3_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3 0.6B** | XDNA2 | 66.5 | 57.5 | 44.5 | 31.0 | 19.6 | 14.1 |
| **Qwen 3 1.7B** | XDNA2 | 40.2 | 35.8 | 30.8 | 23.7 | 16.4 | 12.5 |
| **Qwen 3 4B** | XDNA2 | 19.6 | 18.1 | 16.3 | 13.7 | 10.6 | 8.5 |
| **Qwen 3 8B** | XDNA2 | 11.9 | 11.5 | 11.1 | 10.4 | 8.7 | 7.2 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen 3 0.6B** | XDNA2 | 1,494 | 2,003 | 2,165 | 1,981 | 1,485 | 907 |
| **Qwen 3 1.7B** | XDNA2 | 956 | 1,263 | 1,434 | 1,411 | 1,143 | 768 |
| **Qwen 3 4B** | XDNA2 | 509 | 582 | 615 | 576 | 448 | 303 |
| **Qwen 3 8B** | XDNA2 | 357 | 435 | 457 | 442 | 367 | 260 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---|---:|---:|---:|---:|
| **Qwen3-VL-4B** | XDNA2 | 3.3 | 7.4 | 13.7 | 41.2 |

> Prompt: `"Describe this image."`
