---
layout: docs
title: Gemma 3
parent: Benchmarks
nav_order: 3
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for Gemma 3 on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode.
> - **Kraken Point** (Ryzen™ AI 7 350, 32 GB DRAM): measured on **v0.9.31**.
> - **Strix Halo** decode update for Gemma 3 4B (also applies to MedGemma 4B, MedGemma 1.5 4B, TranslateGemma 4B): latest one-xclbin decode.

---

## 🖥️ Kraken Point (Ryzen™ AI 7 350, 32 GB)

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/gemma3_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/gemma3_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** | **64k** | **128k** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemma 3 1B** | XDNA2 | 41.1 | 40.5 | 39.5 | 37.3 | 33.6 | 27.9 | OOC | OOC |
| **Gemma 3 4B** | XDNA2 | 18.2 | 18.0 | 17.8 | 17.3 | 16.3 | 14.8 | 13.2 | 11.2 |

> `OOC`: Out of Context (`gemma3:1b` max context is 32k tokens).

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 3 1B** | XDNA2 | 1,004 | 1,321 | 1,546 | 1,720 | 1,785 | 1,755 |
| **Gemma 3 4B** | XDNA2 | 528 | 654 | 771 | 881 | 936 | 926 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **Image** |
|---|---|---:|
| **Gemma 3 4B** | XDNA2 | 2.6 |

> Prompt: `"Describe this image."`

---

## 🖥️ Strix Halo (Decode Update)

| **Model** | **HW** | **1k** | **4k** |
|---|---|---:|---:|
| **Gemma 3 4B** | XDNA2 (Strix Halo) | 19.9 TPS | 19.7 TPS |

> Median of 3 rounds of 128 tokens (50.13 ms/token at 1k, 50.81 ms/token at 4k).
