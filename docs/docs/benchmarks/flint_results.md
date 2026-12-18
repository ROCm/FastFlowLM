---
layout: docs
title: Flint
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:**
> - Flint 1.1 is supported from FastFlowLM v1.0.17, the version these numbers were measured on (`flm bench`, mean of 3 runs, idle machine); prefill speed is prompt tokens divided by time to first token.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.
> - Flint 1.1 is a mixture-of-experts model (39.8B parameters, about 2.5B active per token: 256 experts, 6 per token, plus a shared expert).

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Linux. The model needs about 28 GB of memory at the default 32k context, so use a system with 64 GB or more.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Flint 1.1**  | XDNA2    | 21.7 | 21.4 | 20.8 | 19.8 | 18.0 | 15.1 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Flint 1.1**  | XDNA2    | 550 | 795 | 1,025 | 955 | 851 | 693 |

---

### 🎯 Accuracy

Next-token distribution of `flint1.1:40b-a2.5b` on the NPU against the BF16 model (teacher-forced, top-20 logprobs, 3,959 positions over 7 task families): mean KL divergence 0.0202 (lower is better), same top token at 95.9% of the positions.

| Task family | Positions | KL vs BF16 | Top-1 match |
|---|---:|---:|---:|
| sweep | 512 | 0.0187 | 95.5% |
| chat | 347 | 0.0235 | 95.1% |
| reason | 1,958 | 0.0201 | 96.5% |
| code | 384 | 0.0176 | 94.8% |
| tools | 310 | 0.0263 | 94.2% |
| long | 192 | 0.0108 | 98.4% |
| multi | 256 | 0.0223 | 94.5% |
| **all** | **3,959** | **0.0202** | **95.9%** |

The quantized weights alone (Q4_K with the unsloth importance matrix, on the CPU) are at KL 0.0178 and top-1 96.1% against BF16; the NPU adds KL 0.0057 on top of them (top-1 97.6% against the quantized model).
