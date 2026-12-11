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
| Open chat | 14.57 | 17.1 | 1.17x | 1.8 |
| Code | 14.75 | 23.8 | 1.61x | 2.4 |
| Word problem 1 | 14.89 | 55.6 | 3.73x | 5.9 |
| Word problem 2 | 15.15 | 42.0 | 2.77x | 4.7 |
| Math | 14.65 | 45.1 | 3.08x | 4.5 |
| **Mean** | **14.80** | **36.7** | **2.48x** | |

One speculative step (the draft plus the NPU check of 8 positions) takes about 127 ms, against about 68 ms for a plain token. When the draft predicts poorly (open chat, parts of the code answer), the adaptive guard decodes those tokens plainly, so such answers run at about the plain speed or a little above it.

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
