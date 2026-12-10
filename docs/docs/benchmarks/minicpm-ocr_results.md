---
layout: docs
title: MiniCPM-OCR
parent: Benchmarks
nav_order: 16
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of MiniCPM-OCR 1.0 (`minicpm-ocr:1.0`) on NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on FastFlowLM v1.0.16, under FLM's default NPU power mode (Performance), with the Windows
>   "High performance" power plan.
> - One request at a time.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI MAX+ 395 (Strix Halo) with 64 GB DRAM, Windows 11.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-OCR-1.0** | XDNA2 | 62.9 | 61.2 | 59.7 | 56.2 | 49.8 | 29.2 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-OCR-1.0** | XDNA2 | 4144 | 4575 | 4995 | 5853 | 5682 | 5289 |

---

### 🚀 Prefill TTFT with Image Input (Seconds)

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|----------------:|------------------:|---------------:|---------------:|
| MiniCPM-OCR-1.0 | XDNA2 | 2.4 | 3.7 | 3.4 | 3.4 |

> This test uses a short prompt: “Describe this image.”, median of 3 runs with the prefix cache off.

> TTFT is about the same from 1080p up.
