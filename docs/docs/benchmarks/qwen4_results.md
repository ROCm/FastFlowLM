---
layout: docs
title: Qwen4
parent: Benchmarks
nav_order: 25
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Qwen4 on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on the FastFlowLM release that adds Qwen4-35B-A3B (v1.0.15).
> - Qwen4-35B-A3B-lowmem (`qwen4-lowmem:35b-a3b`, routed experts on the CPU) and `qwen4-dflash2:35b-a3b` were measured with v1.0.16, the first release that supports them.
> - Under FLM's default NPU power mode (Performance)  
> - Decoding runs the step's matrix work (the 8 routed experts and the shared expert, the dense projections and the LM head) on the NPU.
> - Newer versions may deliver improved performance.

---

### **Test System:** 

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; performance is comparable to other Strix Halo and Strix Point systems.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen4-35B-A3B**  | XDNA2    | 15.1 | 15.0 | 14.9 | 14.5 | 14.4 | 14.1 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | 14.5 | 14.6 | 14.1 | 14.2 | 14.0 | 13.4 |

---

### 🚀 DFlash 2 draft: decode speed against `qwen4:35b-a3b` (TPS, greedy, 256 new tokens, thinking on)

`qwen4-dflash2:35b-a3b` is the same model decoded with a [DFlash 2 draft](https://fastflowlm.com/docs/models/qwen/#-model-card-qwen4-35b-a3b-with-a-dflash-2-draft) (FLM v1.0.16 or later). Both columns ran on the same machine, one request at a time.

| **Prompt** | **`qwen4:35b-a3b`** | **`qwen4-dflash2:35b-a3b`** | **Speedup** | **Accepted per step (of 7)** |
|---|--------:|--------:|--------:|--------:|
| Open chat | 14.75 | 17.6 | 1.19x | 2.1 |
| Code | 14.81 | 29.3 | 1.98x | 4.2 |
| Word problem 1 | 14.95 | 40.1 | 2.68x | 6.1 |
| Word problem 2 | 14.92 | 36.4 | 2.44x | 5.4 |
| Math | 14.94 | 32.7 | 2.19x | 4.6 |
| **Mean** | **14.87** | **31.4** | **2.11x** | |

One speculative step takes about 175 ms (the draft about 18 ms, the NPU check of 8 positions about 150 ms), against about 67 ms for a plain token. With thinking off, answers the draft predicts poorly are decoded at about the plain speed by the adaptive guard (image description 14.6, a poem 14.4 against 14.8 to 14.9 plain), and code reaches 32.3 TPS.

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen4-35B-A3B**  | XDNA2    | 625 | 735 | 682 | 670 | 658 | 643 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | 350 | 353 | 338 | 331 | 329 | 324 |

> `flm bench`, mean of 3 runs.

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) for Qwen4-35B-A3B on NPU (FastFlowLM) with different image resolutions.

**Mid Resolution Images:**

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 
|--------------|-----------|----------------:|------------------:|
| **Qwen4-35B-A3B**  | XDNA2 |       3.1      |      6.5      |


**High Resolution Images:**

| Model        | HW  | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|---------------:|---------------:|
| **Qwen4-35B-A3B**  | XDNA2 |      13.6       |    43.2            |


> This test uses a short prompt: “Describe this image.” The image is sent at its original size (`-r 0`), with the prefix cache off; median of 3 runs.
