---
layout: docs
title: MiniCPM-V 4.7
parent: Benchmarks
nav_order: 15
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for MiniCPM-V 4.7 on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode.
> - **1B Q4_K:** Ryzen™ AI MAX+ PRO 395 (128 GB, **v1.0.13**).
> - **1B Q8_0 / BF16:** Ryzen™ AI MAX+ 395 (64 GB, Windows 11, **v1.0.16**).
> - **35B-A3B MoE:** Ryzen™ AI MAX+ PRO 395 (128 GB, **v1.0.12**).

---

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM-V-4.7-1B (Q4_K)** | XDNA2 | 63.9 | 61.7 | 58.1 | 51.5 | 41.5 | 31.5 |
| **MiniCPM-V-4.7-1B (Q8_0)** | XDNA2 | 52.4 | 51.0 | 48.5 | 44.2 | 37.5 | 28.7 |
| **MiniCPM-V-4.7-1B (BF16)** | XDNA2 | 31.1 | 30.7 | 29.7 | 28.1 | 25.1 | 20.9 |
| **MiniCPM-V-4.7-35B-A3B** | XDNA2 | 16.2 | 16.1 | 15.2 | 14.6 | 13.1 | 10.9 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM-V-4.7-1B (Q4_K)** | XDNA2 | 5,675 | 6,517 | 6,793 | 6,473 | 6,307 | 5,938 |
| **MiniCPM-V-4.7-1B (Q8_0)** | XDNA2 | 6,334 | 6,815 | 7,607 | 6,697 | 7,197 | 6,075 |
| **MiniCPM-V-4.7-1B (BF16)** | XDNA2 | 5,042 | 6,398 | 6,377 | 6,503 | 6,218 | 5,652 |
| **MiniCPM-V-4.7-35B-A3B** | XDNA2 | 148 | 219 | 278 | 288 | 284 | 269 |

### 🖼️ Image Input TTFT (Seconds)

Prompt: `"Describe this image."` (Q8_0/BF16 rows: median of 3 runs, prefix cache off). TTFT stays flat from 1080p up because images are capped at 9 tiles.

| **Model** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---:|---:|---:|---:|
| **MiniCPM-V-4.7-1B (Q4_K)** | 1.1 | 1.4 | 1.4 | 1.4 |
| **MiniCPM-V-4.7-1B (Q8_0)** | 0.71 | 0.87 | 0.85 | 0.90 |
| **MiniCPM-V-4.7-1B (BF16)** | 1.10 | 1.30 | 1.31 | 1.28 |
| **MiniCPM-V-4.7-35B-A3B** | 7.8 | 9.1 | 8.8 | 8.4 |

---

### ⚡ Concurrent Batching (`minicpm-v-4.7-q80:1b`)

1080p image + `"Describe this image."`, 128 new tokens. Batching on is default (`8`); off is `FLM_MINICPM_V_BATCH=1`.

| **Clients** | **On (img/min)** | **Off (img/min)** | **Speedup** | **Median Time (on / off)** |
|---:|---:|---:|---:|---:|
| 1 | 18.9 | 19.1 | 1.0x | 3.2 / 3.2 s |
| 8 | 44.8 | 19.1 | 2.3x | 10.7 / 25.1 s |
| 16 | 45.5 | 19.1 | 2.4x | 21.0 / 31.4 s |

---

### 🎯 Accuracy

**1B variants (VLMEvalKit, greedy, thinking off; FLM v1.0.16):**

| **Model** | **MMBench-CN** | **OCRBench** |
|---|---:|---:|
| Original (FP32, CPU) | 73.97 | 76.30 |
| `minicpm-v-4.7-q80:1b` (NPU) | 74.05 | 75.90 |
| `minicpm-v-4.7-bf16:1b` (NPU) | 74.31 | 76.20 |
| `minicpm-v-4.7:1b` (Q4_K, NPU) | 72.59 | 75.60 |

**35B-A3B MoE (greedy):**

| **Check** | **FLM (NPU)** | **llama.cpp Q4_K_M** | **BF16** |
|---|---:|---:|---:|
| GSM8K (100 problems, thinking off) | 98 / 100 | 97 / 100 | 99 / 100 |
| DocVQA (50 questions, ANLS) | 97.50 | 97.42 | 97.42 |
