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
| **Ornith-1.5-9B**  | XDNA2    | 9.2 | 9.1 | 8.9 | 8.4 | 7.8 | 6.8 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Ornith-1.5-9B**  | XDNA2    | 397 | 425 | 441 | 445 | 451 | 419 |

An image prompt (a 720 px photo, 676 prompt tokens) gets its first token after 3.2 s.

---

### 🎯 Accuracy

Next-token distribution of `ornith1.5:9b` on the NPU against the BF16 model (teacher-forced, top-20 logprobs, 3,754 positions over 8 task families): mean KL divergence 0.0515 (lower is better), same top token at 94.2% of the positions.

| Task family | Positions | KL vs BF16 | Top-1 match |
|---|---:|---:|---:|
| sweep | 446 | 0.0857 | 85.4% |
| chat | 177 | 0.0359 | 94.9% |
| reason | 1,846 | 0.0232 | 97.2% |
| code | 384 | 0.0370 | 95.1% |
| tools | 191 | 0.2206 | 93.7% |
| long | 192 | 0.0703 | 92.2% |
| vision | 320 | 0.0597 | 94.1% |
| multi | 198 | 0.0867 | 87.4% |
| **all** | **3,754** | **0.0515** | **94.2%** |

The quantized weights alone (Q4_K with the bartowski importance matrix, on the CPU) are at KL 0.0477 and top-1 94.7% against BF16; against that quantized model the NPU is at KL 0.0314 and top-1 95.0%.
