---
layout: docs
title: Muse Glimmer
parent: Benchmarks
nav_order: 30
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Muse Glimmer 1.5** (`muse-glimmer1.5:30b`, `muse-glimmer1.5-dflash2:30b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Linux), default **Performance** NPU power mode. Needs ~30 GB RAM at 32k context (64 GB+ recommended).
> - Prefill updated on **v1.0.18**; decode, vision, accuracy, and DFlash 2 measured on **v1.0.17**.

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (`muse-glimmer1.5:30b`)** | 3.56 | 3.53 | 3.52 | 3.48 | 3.43 | 3.32 |
| **Prefill (v1.0.18)** | 462 | 512 | 589 | 559 | 539 | 495 |

### 🖼️ Image & Video Added TTFT

| **Input** | **Tokens** | **Added TTFT** |
|---|---:|---:|
| Image 448×448 | 256 | 0.52 s |
| Image 896×896+ (capped) | 1,024 | 3.95 s |
| Video, 10.8 s clip (2 fps, 20 frames) | 1,080 | 10.2 s |

> Added on top of a short text prompt (~160 tokens, 1.34 s TTFT alone).

---

### ⚡ DFlash 2 Speculative Decoding (`muse-glimmer1.5-dflash2:30b`, TPS)

Greedy decode, 104 prompts, `reasoning_effort` low (thinking-on groups use default). Prefill is unchanged.

| **Group** | **Prompts** | **`muse-glimmer1.5:30b`** | **`muse-glimmer1.5-dflash2:30b`** | **Speedup** |
|---|---:|---:|---:|---:|
| Math | 12 | 3.5 | 14.4 | 4.14× |
| Tool calls | 8 | 3.5 | 13.1 | 3.78× |
| Math (thinking on) | 8 | 3.5 | 13.0 | 3.75× |
| Extraction / structured output | 12 | 3.5 | 11.2 | 3.20× |
| Code | 12 | 3.5 | 9.8 | 2.82× |
| Code (thinking on) | 6 | 3.5 | 9.2 | 2.64× |
| Long documents (2–3.5k) | 8 | 3.4 | 8.1 | 2.37× |
| Chat | 12 | 3.5 | 8.1 | 2.31× |
| Chat (thinking on) | 6 | 3.5 | 7.8 | 2.23× |
| Creative writing | 10 | 3.5 | 6.1 | 1.76× |
| CJK | 10 | 3.5 | 5.5 | 1.57× |
| **All** | **104** | **3.48** | **8.72** | **2.50×** |

> At long context, summarization/extraction achieves 1.9×–2.4× at 7k, 1.6×–2.3× at 14k, and 1.5×–2.1× at 25k.

---

### 🎯 Accuracy

Teacher-forced vs. BF16 (top-20 logprobs, 8 task families):

| **Variant** | **Positions** | **Mean KL vs. BF16** | **Top-1 Match** |
|---|---:|---:|---:|
| **`muse-glimmer1.5:30b`** | 3,652 | 0.0238 | 95.1% |
| **`muse-glimmer1.5-dflash2:30b`** | 3,579 | 0.0244 | 95.0% |
