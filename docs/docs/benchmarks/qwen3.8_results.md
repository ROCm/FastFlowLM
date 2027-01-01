---
layout: docs
title: Qwen 3.8
parent: Benchmarks
nav_order: 14
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Qwen3.8-27B** (`qwen3.8-mtp:27b`, `qwen3.8-dflash2:27b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 5 340 (Kraken Point, 64 GB DRAM), FLM **v1.0.7**, default **Performance** NPU power mode.
> - Benchmarked up to 8k context (max context is 16k / 16,377 tokens).
> - Both variants use speculative decoding, so decode speed depends on prompt predictability.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/qwen38_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/qwen38_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding, Prefill & TTFT

| **Metric** | **1k** | **2k** | **4k** | **8k** |
|---|---:|---:|---:|---:|
| **Decode (TPS)** | 2.04 | 2.23 | 2.70 | 2.31 |
| **Prefill (TPS)** | 105 | 111 | 113 | 113 |
| **TTFT (s)** | 9.35 | 17.62 | 34.34 | 68.71 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **720p (1280×720)** | **1080p (1920×1080)** |
|---|---|---:|---:|
| **Qwen3.8-27B** | XDNA2 | 15.4 | 34.7 |

> Prompt: `"Describe this image."`

---

### ⚡ DFlash 2 vs. Built-in MTP (`qwen3.8-dflash2:27b`, TPS)

Greedy decode, 160 new tokens, short prompts, thinking off. Prefill speed is identical for both tags.

| **Prompt** | **`qwen3.8-mtp:27b`** | **`qwen3.8-dflash2:27b`** | **Speedup** |
|---|---:|---:|---:|
| Hash map + Python code | 2.95 | 3.09 | 1.05x |
| TCP vs UDP | 3.39 | 3.48 | 1.03x |
| Short story (creative) | 1.71 | 1.96 | 1.14x |
| Train catch-up word problem | 4.12 | 4.91 | 1.19x |
| French Revolution bullets | 2.42 | 2.89 | 1.19x |
| SQL query + explanation | 4.10 | 4.42 | 1.08x |
| C linked-list reversal | 3.57 | 5.25 | 1.47x |
| Math word problem | 3.40 | 4.24 | 1.25x |
| Translation (French / German, 60 tokens) | 2.65 | 2.30 | 0.87x |
| JSON object | 3.98 | 4.87 | 1.22x |
| **Mean** | **3.23** | **3.74** | **1.16x** |

#### Long Context (96 new tokens, 8k context)

| **Prompt length** | **Answer** | **`qwen3.8-mtp:27b`** | **`qwen3.8-dflash2:27b`** |
|---|---|---:|---:|
| ~1k | code | 5.02 | 4.41 |
| ~1k | prose | 1.70 | 1.90 |
| ~2k | code | 4.95 | 4.52 |
| ~2k | prose | 1.61 | 1.44 |
| ~4k | code | 4.79 | 4.91 |
| ~4k | prose | 2.07 | 2.08 |
| ~7k | code | 4.09 | 3.98 |
| ~7k | prose | 1.56 | 1.63 |
