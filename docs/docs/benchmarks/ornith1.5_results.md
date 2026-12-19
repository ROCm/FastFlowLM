---
layout: docs
title: Ornith
parent: Benchmarks
nav_order: 30
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:**
> - Ornith-1.5 is supported from FastFlowLM v1.0.17, the version these numbers were measured on (`flm bench`, mean of 3 runs, idle machine); prefill speed is prompt tokens divided by time to first token.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.
> - Ornith-1.5-9B runs on the Qwen3.5-9B NPU kernels, so its speed matches `qwen3.5:9b`.

---

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point) with 64 GB DRAM, Linux.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Ornith-1.5-9B**  | XDNA2    | 10.0 | 9.9 | 9.7 | 9.2 | 8.4 | 7.2 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Ornith-1.5-9B**  | XDNA2    | 395 | 424 | 442 | 444 | 451 | 419 |

An image prompt (a 720 px photo, 676 prompt tokens) gets its first token after 3.3 s.

---

### 🎯 Accuracy

Next-token distribution of `ornith1.5:9b` on the NPU against the BF16 model (teacher-forced, top-20 logprobs, 3,751 positions over 8 task families): mean KL divergence 0.0540 (lower is better), same top token at 94.3% of the positions.

| Task family | Positions | KL vs BF16 | Top-1 match |
|---|---:|---:|---:|
| sweep | 446 | 0.0855 | 86.5% |
| chat | 177 | 0.0386 | 94.4% |
| reason | 1,846 | 0.0247 | 96.9% |
| code | 323 | 0.0368 | 94.4% |
| tools | 191 | 0.2177 | 93.7% |
| long | 192 | 0.0709 | 92.7% |
| vision | 320 | 0.0757 | 94.7% |
| multi | 256 | 0.0812 | 90.2% |
| **all** | **3,751** | **0.0540** | **94.3%** |

The quantized weights alone (Q4_K with the bartowski importance matrix, on the CPU) are at KL 0.0477 and top-1 94.7% against BF16; against that quantized model the NPU is at KL 0.0336 and top-1 94.6%.
