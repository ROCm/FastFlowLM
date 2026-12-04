---
layout: docs
title: MiniCPM5
parent: Benchmarks
nav_order: 24
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on the FastFlowLM release that adds MiniCPM5-15B-A2.5B (v1.0.15).
> - Under FLM's default NPU power mode (Performance)  
> - Decoding runs every layer (attention, router, the 16 routed experts and the shared expert) and the LM head on the NPU.
> - Newer versions may deliver improved performance.

---

### **Test System:** 

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; performance is comparable to other Strix Halo and Strix Point systems.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM5-15B-A2.5B**  | XDNA2    | 24.9 | 24.2 | 22.7 | 20.2 | 16.7 | 12.4 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM5-15B-A2.5B**  | XDNA2    | 1032 | 1267 | 1331 | 1132 | 867 | 594 |

---

## 🎯 Accuracy

The FLM package quantizes the BF16 model to Q4_K throughout (Q8_0 LM head), using the importance matrix published by
bartowski. KL divergence of the next-token distribution against the BF16 model (100 windows of 512 tokens):

| **Weights**                                   | **WikiText-2** | **Code** |
|-----------------------------------------------|---------------:|---------:|
| Official Q4_K_M GGUF (mixed Q4_K / Q6_K)      | 0.053 | 0.032 |
| All Q4_K, no importance matrix                | 0.189 | 0.095 |
| All Q4_K with the importance matrix (FLM)     | 0.097 | 0.052 |

> **Note:** 
> - The importance matrix halves the error of a plain all-Q4_K quantization; all-Q4_K keeps every layer on the
>   fast Q4_K NPU kernels.
> - On the NPU (bf16 compute) the logits match a CPU run of the same Q4_K weights closely: KL 0.005 to 0.020 over
>   short chat, multi-turn, math, code, tool-call and 2.7k-token document prompts.
