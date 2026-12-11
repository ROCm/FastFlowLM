---
layout: docs
title: Qwen4
parent: Benchmarks
nav_order: 25
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Qwen4 on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on FastFlowLM v1.0.16, which speeds up Qwen4-35B-A3B prefill (11% to 20% over v1.0.15) and the DFlash 2 draft's decode.
> - Qwen4-35B-A3B-lowmem (`qwen4-lowmem:35b-a3b`, routed experts on the CPU) and `qwen4-dflash2:35b-a3b` need v1.0.16, the first release that supports them.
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
| **Qwen4-35B-A3B**  | XDNA2    | 14.8 | 14.7 | 14.5 | 14.3 | 14.1 | 13.9 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | 15.4 | 15.3 | 15.0 | 14.8 | 14.4 | 14.3 |

---

### 🚀 DFlash 2 draft: decode speed against `qwen4:35b-a3b` (TPS, greedy, 256 new tokens, thinking on)

`qwen4-dflash2:35b-a3b` is the same model decoded with a [DFlash 2 draft](https://fastflowlm.com/docs/models/qwen/#-model-card-qwen4-35b-a3b-with-a-dflash-2-draft) (FLM v1.0.16 or later). Both columns ran on the same machine, one request at a time.

| **Prompt** | **`qwen4:35b-a3b`** | **`qwen4-dflash2:35b-a3b`** | **Speedup** | **Accepted per step (of 7)** |
|---|--------:|--------:|--------:|--------:|
| Open chat | 14.57 | 22.8 | 1.56x | 1.7 |
| Code | 14.75 | 27.6 | 1.87x | 2.3 |
| Word problem 1 | 14.89 | 55.2 | 3.71x | 5.9 |
| Word problem 2 | 15.15 | 45.7 | 3.02x | 4.7 |
| Math | 14.65 | 48.8 | 3.33x | 4.5 |
| **Mean** | **14.80** | **40.0** | **2.70x** | |

One speculative step (the draft plus the NPU check of 8 positions) takes about 127 ms, against about 68 ms for a plain token. A step pays off once it commits about 2 tokens; when the draft predicts worse than that, the adaptive guard decodes plainly, so no answer runs below the plain speed. Over a wider mix of 27 prompts (math, code, chat, writing, Chinese and Japanese, translation, tools, thinking off, long documents) the mean is 28.5 against 14.8 TPS, 1.14x to 3.7x per prompt.

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen4-35B-A3B**  | XDNA2    | 728 | 884 | 806 | 762 | 742 | 714 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | 359 | 373 | 358 | 352 | 349 | 344 |

> `flm bench`, mean of 3 runs.

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) for Qwen4-35B-A3B on NPU (FastFlowLM) with different image resolutions.

**Mid Resolution Images:**

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 
|--------------|-----------|----------------:|------------------:|
| **Qwen4-35B-A3B**  | XDNA2 |       2.7      |      6.0      |


**High Resolution Images:**

| Model        | HW  | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|---------------:|---------------:|
| **Qwen4-35B-A3B**  | XDNA2 |      12.4       |    41.1            |


> This test uses a short prompt: “Describe this image.” The image is sent at its original size (`-r 0`), with the prefix cache off; mean of 2 runs.
