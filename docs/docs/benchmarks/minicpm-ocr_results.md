---
layout: docs
title: MiniCPM-OCR
parent: Benchmarks
nav_order: 16
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **MiniCPM-OCR 1.0** (`minicpm-ocr:1.0`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ 395 (Strix Halo, 64 GB DRAM, Windows 11), FLM **v1.0.16**, default **Performance** NPU power mode.

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 62.9 | 61.2 | 59.7 | 56.2 | 49.8 | 29.2 |
| **Prefill (TPS)** | 4,144 | 4,575 | 4,995 | 5,853 | 5,682 | 5,289 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---|---:|---:|---:|---:|
| **MiniCPM-OCR-1.0** | XDNA2 | 2.4 | 3.7 | 3.4 | 3.4 |

> Prompt: `"Describe this image."` (median of 3 runs, prefix cache off).
