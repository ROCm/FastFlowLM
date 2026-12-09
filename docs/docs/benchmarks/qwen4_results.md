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
> - Qwen4-35B-A3B-lowmem (`qwen4-lowmem:35b-a3b`, routed experts on the CPU) was measured with v1.0.16, the first release that supports it.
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
