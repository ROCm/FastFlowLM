---
layout: docs
title: Bonsai
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Bonsai-8B (`bonsai:8b`, 1-bit weights) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on a FastFlowLM v1.0.17 pre-release build (1.0.16-160-g6a1a3711c with its CI-built engine and kernels), `flm bench bonsai:8b -c 8192`, 2 iterations; prefill speed is prompt tokens divided by prefill time.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Ubuntu 24.04 (XRT), power profile Balanced.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** |
|------------------|--------------|-------:|-------:|-------:|-------:|
| **Bonsai-8B**    | XDNA2        | 33.7 | 31.9 | 28.3 | 22.7 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** |
|------------------|--------------|-------:|-------:|-------:|-------:|
| **Bonsai-8B**    | XDNA2        | 1,301 | 1,587 | 1,447 | 1,237 |

---
