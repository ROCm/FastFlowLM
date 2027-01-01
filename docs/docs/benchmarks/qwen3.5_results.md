---
layout: docs
title: Qwen 3.5
parent: Benchmarks
nav_order: 9
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for Qwen 3.5 on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode.
> - **0.8B**: Ryzen™ AI 7 350 (Kraken Point, 32 GB, v0.9.38).
> - **2B / 4B / DFlash 2**: Ryzen™ AI MAX+ 395 (Strix Halo, 64 GB, Linux, v1.0.15–v1.0.18).
> - **9B**: Ryzen™ AI 9 HX 370 (Strix Point, Linux, v1.0.18). Multi-resolution image rows for 0.8B/2B/9B from v0.9.38 (Kraken Point).

---

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **FLM** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-0.8B** | XDNA2 | v0.9.38 | 44.8 | 43.8 | 40.3 | 36.5 | 30.2 | 22.8 |
| **Qwen3.5-2B** | XDNA2 | v1.0.18 | 29.2 | 28.9 | 27.8 | 26.4 | 23.9 | 19.9 |
| **Qwen3.5-4B** | XDNA2 | v1.0.15+ | 18.8 | 18.4 | 17.6 | 16.1 | 13.9 | 10.9 |
| **Qwen3.5-9B** | XDNA2 | v1.0.18 | 10.0 | 9.9 | 9.6 | 9.2 | 8.4 | 7.2 |

> `flm bench <tag> -c 32768` (2B / 9B: mean of 2 runs; 4B: mean of 3 runs).

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **FLM** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-0.8B** | XDNA2 | v0.9.38 | 851 | 1,285 | 1,744 | 2,008 | 2,085 | 1,913 |
| **Qwen3.5-2B** | XDNA2 | v1.0.18 | 7,406 | 9,130 | 9,654 | 9,352 | 8,538 | 7,123 |
| **Qwen3.5-4B** | XDNA2 | v1.0.17 | 2,268 | 2,382 | 2,444 | 2,405 | 2,597 | 2,339 |
| **Qwen3.5-9B** | XDNA2 | v1.0.18 | 2,000 | 2,089 | 2,086 | 2,037 | 1,988 | 1,774 |

> - TTFT (1k / 2k / 4k / 8k / 16k / 32k): **2B** 0.14 / 0.22 / 0.41 / 0.84 / 1.83 / 4.39 s; **4B** 0.45 / 0.83 / 1.61 / 3.24 / 5.99 / 13.28 s; **9B** 0.50 / 0.94 / 1.87 / 3.82 / 7.81 / 17.5 s.
> - Accuracy vs. BF16 (teacher-forced): **2B** KL 0.056 (91.1% top-1); **9B** KL 0.021 (96.2% top-1).
> - `-dflash2` variants share prefill speed with their base model.

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **FLM** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---|---|---:|---:|---:|---:|
| **Qwen3.5-0.8B** | XDNA2 | v0.9.38 | 1.3 | 2.6 | 5.0 | 13.3 |
| **Qwen3.5-2B** | XDNA2 | v0.9.38 | 2.1 | 4.6 | 9.1 | 29.1 |
| **Qwen3.5-4B** | XDNA2 | v1.0.15+ | 1.7 | 3.9 | 8.1 | 27.8 |
| **Qwen3.5-9B** | XDNA2 | v0.9.38 | 4.4 | 9.4 | 16.2 | 47.3 |

> Prompt: `"Describe this image."` On Strix Point (FLM v1.0.17), `qwen3.5:9b` reaches first token in **1.5 s** on a 720 px photo (676 prompt tokens).

---

## ⚡ DFlash 2 Speculative Decoding (TPS)

Strix Halo (Linux, greedy decode). An adaptive guard falls back to standard decoding on low-acceptance prompts (and past ~16k context) so speed stays at or near baseline.

### `qwen3.5-dflash2:4b` vs. `qwen3.5:4b` (v1.0.15, 104 prompts)

| **Group** | **Prompts** | **`qwen3.5:4b`** | **`qwen3.5-dflash2:4b`** | **Speedup** |
|---|---:|---:|---:|---:|
| Math | 16 | 20.2 | 51.1 | 2.53× |
| Tool calls | 8 | 20.2 | 42.8 | 2.12× |
| Reasoning (thinking on) | 6 | 20.2 | 36.9 | 1.83× |
| Code | 16 | 20.2 | 32.9 | 1.63× |
| Chat | 14 | 20.2 | 24.1 | 1.19× |
| Long documents | 7 | 19.0 | 21.8 | 1.14× |
| Long code | 3 | 19.1 | 21.1 | 1.10× |
| Translation | 10 | 20.2 | 21.1 | 1.04× |
| CJK | 10 | 20.2 | 19.8 | 0.98× |
| Creative writing | 14 | 20.2 | 19.6 | 0.97× |
| **All** | **104** | **20.1** | **27.6** | **1.37×** |

> On v1.0.17, greedy GSM8K decode reaches **48.4 TPS**. Mean top-100 KL vs. `qwen3.5:4b`: 0.0016.

### `qwen3.5-dflash2:9b` vs. `qwen3.5:9b` (v1.0.17, 104 prompts)

| **Group** | **Prompts** | **`qwen3.5:9b`** | **`qwen3.5-dflash2:9b`** | **Speedup** |
|---|---:|---:|---:|---:|
| Math | 12 | 10.7 | 35.5 | 3.32× |
| Math (thinking on) | 8 | 10.7 | 32.8 | 3.06× |
| Code (thinking on) | 6 | 10.7 | 32.4 | 3.02× |
| Extraction / structured output | 12 | 10.5 | 27.8 | 2.64× |
| Code | 12 | 10.7 | 26.0 | 2.43× |
| Chat (thinking on) | 6 | 10.7 | 23.6 | 2.20× |
| Chat | 12 | 10.7 | 20.7 | 1.94× |
| Long documents (2–4k) | 8 | 10.4 | 15.6 | 1.51× |
| Creative writing | 10 | 10.7 | 16.0 | 1.50× |
| Tool calls | 8 | 10.5 | 15.2 | 1.46× |
| CJK | 10 | 10.7 | 11.8 | 1.11× |
| **All** | **104** | **10.6** | **21.4** | **2.01×** |

> Mean top-20 KL vs. `qwen3.5:9b`: 0.0007 (99.5% top-1 match); vs. BF16: 0.027 (95.6% top-1 match; `qwen3.5:9b` 0.024, 96.1%).
