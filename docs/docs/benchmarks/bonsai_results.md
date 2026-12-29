---
layout: docs
title: Bonsai
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Bonsai-8B (`bonsai:8b`, 1-bit weights) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on a FastFlowLM v1.0.17 pre-release build (1.0.16-168-gbab4d8af3 with its CI-built engine and kernels), `flm bench bonsai:8b -c 16384`, 2 iterations; prefill speed is prompt tokens divided by prefill time.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Ubuntu 24.04 (XRT), power profile Balanced.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** |
|------------------|--------------|-------:|-------:|-------:|-------:|--------:|
| **Bonsai-8B**    | XDNA2        | 33.5 | 31.3 | 27.8 | 22.6 | 16.3 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** |
|------------------|--------------|-------:|-------:|-------:|-------:|--------:|
| **Bonsai-8B**    | XDNA2        | 1,547 | 1,613 | 1,482 | 1,276 | 988 |

---

## ⚡ Ternary Bonsai 2.5 27B (`bonsai2.5:27b`)

This section reports the performance of Ternary Bonsai 2.5 27B (`bonsai2.5:27b`, native 2-bit `PQ2_0` ternary weights) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on a FastFlowLM v1.0.18 pre-release build, `flm bench bonsai2.5:27b -c 32768`, 2 iterations; prefill speed is prompt tokens divided by prefill time.
> - Under FLM's default NPU power mode (Performance).
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Ubuntu 24.04 (XRT), power profile Balanced.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**               | **HW**  | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|-------------------------|---------|-------:|-------:|-------:|-------:|--------:|--------:|
| **Bonsai-2.5-27B**      | XDNA2   | 6.44   | 6.35   | 6.17   | 5.83   | 5.26    | 4.39    |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**               | **HW**  | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|-------------------------|---------|-------:|-------:|-------:|-------:|--------:|--------:|
| **Bonsai-2.5-27B**      | XDNA2   | 89.6   | 85.5   | 84.6   | 85.2   | 83.8    | 74.2    |

---
