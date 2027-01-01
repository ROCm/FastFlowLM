---
layout: docs
title: Bonsai
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Bonsai-8B** (`bonsai:8b`, 1-bit) and **Ternary Bonsai 2.5 27B** (`bonsai2.5:27b`, 2-bit `PQ2_0`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Ubuntu 24.04 XRT), default **Performance** NPU power mode.
> - **`bonsai:8b`** measured on a **v1.0.17 pre-release** build (`-c 16384`); **`bonsai2.5:27b`** on a **v1.0.18 pre-release** build (`-c 32768`); `flm bench`, 2 iterations each.

---

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Bonsai-8B** | XDNA2 | 33.5 | 31.3 | 27.8 | 22.6 | 16.3 | — |
| **Bonsai-2.5-27B** | XDNA2 | 6.44 | 6.35 | 6.17 | 5.83 | 5.26 | 4.39 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Bonsai-8B** | XDNA2 | 1,547 | 1,613 | 1,482 | 1,276 | 988 | — |
| **Bonsai-2.5-27B** | XDNA2 | 89.6 | 85.5 | 84.6 | 85.2 | 83.8 | 74.2 |
