---
layout: docs
title: Bonsai
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Bonsai-8B (`bonsai:8b`, 1-bit weights) and Ternary Bonsai 2.5 27B (`bonsai2.5:27b`, 2-bit ternary weights) on the NPU with FastFlowLM (FLM).

> **Note:**
> - **Bonsai-8B** results are based on a FastFlowLM v1.0.17 pre-release build (1.0.16-168-gbab4d8af3 with its CI-built engine and kernels), `flm bench bonsai:8b -c 16384`, 2 iterations; prefill speed is prompt tokens divided by prefill time.
> - **Bonsai 2.5 27B** results are based on a FastFlowLM v1.0.18 pre-release build, `flm bench bonsai2.5:27b -c 32768`, 2 iterations.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Ubuntu 24.04 (XRT), power profile Balanced.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**          | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|--------------------|--------|-------:|-------:|-------:|-------:|--------:|--------:|
| **Bonsai-8B**      | XDNA2  |   33.5 |   31.3 |   27.8 |   22.6 |    16.3 |       — |
| **Bonsai 2.5 27B** | XDNA2  |   6.52 |   6.42 |   6.24 |   5.90 |    5.31 |    4.44 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**          | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|--------------------|--------|-------:|-------:|-------:|-------:|--------:|--------:|
| **Bonsai-8B**      | XDNA2  |  1,547 |  1,613 |  1,482 |  1,276 |     988 |       — |
| **Bonsai 2.5 27B** | XDNA2  |  124.5 |  102.4 |  109.9 |  120.7 |   115.7 |   104.9 |

---
