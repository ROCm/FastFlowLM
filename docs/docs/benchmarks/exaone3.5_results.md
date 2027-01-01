---
layout: docs
title: EXAONE
parent: Benchmarks
nav_order: 11
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **EXAONE-3.5-2.4B-Instruct** (`exaone3.5:2.4b` Q4_K, `exaone3.5-q80:2.4b` Q8_0) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Ubuntu 24.04 XRT), FLM **v1.0.18** (development build), default NPU power mode.
> - Weights are for **research and non-commercial use only**.

---

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B Q4_K** | XDNA2 | 32.4 | 30.6 | 27.8 | 23.5 | 17.9 | 12.2 |
| **EXAONE-3.5-2.4B Q8_0** | XDNA2 | 20.5 | 19.7 | 18.3 | 16.5 | 13.4 | 9.9 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B Q4_K** | XDNA2 | 4,050 | 4,071 | 3,456 | 2,736 | 1,925 | 1,115 |
| **EXAONE-3.5-2.4B Q8_0** | XDNA2 | 3,641 | 3,587 | 3,046 | 2,399 | 1,733 | 1,059 |

### 🎯 Accuracy vs. BF16

| **Build** | **Top-1 match** | **Positions** | **Mean KL** |
|---|---:|---:|---:|
| Q4_K | 94.5% | 3,569 | 0.029 |
| Q8_0 | 97.5% | 3,909 | 0.0065 |
