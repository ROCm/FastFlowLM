---
layout: docs
title: Muse Glimmer
parent: Benchmarks
nav_order: 30
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:**
> - Muse Glimmer 1.5 is supported from FastFlowLM v1.0.17, the version these numbers were measured on (`flm bench`, mean of 3 runs, idle machine); prefill speed is prompt tokens divided by time to first token; the "2k" prompt is 2,090 tokens.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.
> - Muse Glimmer 1.5 is a dense 30B vision-language model (52 layers, Q4_K quantization-aware weights); it always reasons before it answers, and `reasoning_effort` sets how long.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Linux. The model needs about 30 GB of memory at the default 32k context, so use a system with 64 GB or more.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Muse Glimmer 1.5**  | XDNA2    | 3.56 | 3.53 | 3.52 | 3.48 | 3.43 | 3.32 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Muse Glimmer 1.5**  | XDNA2    | 303 | 347 | 419 | 398 | 382 | 351 |

---

### 🖼️ Image and Video

| **Input** | **Tokens** | **Added time to the first token** |
|---|---:|---:|
| Image 448×448 | 256 | 0.52 s |
| Image 896×896 or larger (capped) | 1,024 | 3.95 s |
| Video, a 10.8 s clip (2 fps: 20 frames) | 1,080 | 10.2 s |

> The time each one adds to a one-sentence question (about 160 tokens, 1.34 s to the first token on its own): the vision tower (about 1.6 s for a 1,024-token image) plus prefilling the picture's tokens.

---

### 🎯 Accuracy

Next-token distribution of `muse-glimmer1.5:30b` on the NPU against the BF16 model (teacher-forced, top-20 logprobs, 3,652 positions over 8 task families): mean KL divergence 0.0238 (lower is better), same top token at 95.1% of the positions.

| Task family | Positions | KL vs BF16 | Top-1 match |
|---|---:|---:|---:|
| sweep | 512 | 0.0482 | 92.8% |
| chat | 325 | 0.0189 | 94.8% |
| reason | 1,612 | 0.0150 | 96.1% |
| code | 384 | 0.0218 | 96.4% |
| tools | 87 | 0.0179 | 95.4% |
| long | 192 | 0.0359 | 93.2% |
| vision | 320 | 0.0350 | 95.3% |
| multi | 220 | 0.0179 | 92.7% |
| **all** | **3,652** | **0.0238** | **95.1%** |

The quantization-aware Q4_K weights alone (on the CPU) are at KL 0.0218 and top-1 95.3% against BF16, so the NPU adds KL 0.0020.
