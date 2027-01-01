---
layout: docs
title: LiquidAI/LFM2
parent: Benchmarks
nav_order: 7
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for LiquidAI LFM2 / LFM2.5 on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode.
> - **`lfm2.5-tk:2.6b`** measured on **v1.0.18** (Strix Halo, 128 GB); **LFM2-1.2B & 2.6B** from **v0.9.30**.

---

## 🖥️ Strix Halo (Ryzen™ AI MAX+ PRO 395, 128 GB, v1.0.18)

| **Metric (`lfm2.5-tk:2.6b`)** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 30.8 | 30.5 | 29.8 | 28.4 | 25.9 | 22.1 |
| **Prefill (TPS)** | 3,773 | 4,308 | 3,963 | 3,407 | 2,724 | 1,895 |

---

## 🖥️ Kraken Point (Ryzen™ AI 7 350, 32 GB, v0.9.30)

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/lfm2_decoding_krk.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/lfm2_prefill_krk.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **LFM2-1.2B** | XDNA2 | 62 | 61 | 59 | 56 | 52 | 46 |
| **LFM2-2.6B** | XDNA2 | 30 | 30 | 30 | 29 | 27 | 25 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **LFM2-1.2B** | XDNA2 | 1,537 | 2,172 | 2,521 | 2,677 | 2,359 | 1,916 |
| **LFM2-2.6B** | XDNA2 | 747 | 1,004 | 1,193 | 1,284 | 1,210 | 1,053 |

---

## 🖥️ Strix Point (Ryzen™ AI 9 370, 32 GB, v0.9.30)

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/lfm2_decoding_stx.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/lfm2_prefill_stx.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **LFM2-1.2B** | XDNA2 | 56 | 55 | 54 | 51 | 49 | 45 |
| **LFM2-2.6B** | XDNA2 | 27 | 26 | 26 | 25 | 24 | 22 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **LFM2-1.2B** | XDNA2 | 1,487 | 1,992 | 2,436 | 2,518 | 2,257 | 1,839 |
| **LFM2-2.6B** | XDNA2 | 715 | 932 | 1,107 | 1,206 | 1,152 | 1,008 |
