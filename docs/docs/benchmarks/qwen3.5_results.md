---
layout: docs
title: Qwen 3.5
parent: Benchmarks
nav_order: 9
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Qwen 3.5 on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on FastFlowLM v0.9.38.  
> - Qwen3.5-4B prefill, decoding and image input are faster from v1.0.15: see [Test System 2](#test-system-2-qwen35-4b-from-v1015) below.  
> - Under FLM's default NPU power mode (Performance)    
> - Newer versions may deliver improved performance.
> - Fine-tuned models show performance comparable to their base models.   

---

### **Test System 1:** 

AMD Ryzen™ AI 7 350 (Kraken Point) with 32 GB DRAM; performance is comparable to other Kraken Point systems.

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/qwen35_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/qwen35_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen3.5-0.8B**    | XDNA2    | 44.83 | 43.84 | 40.3 | 36.5 | 30.21 | 22.8| 
| **Qwen3.5-2B**    | XDNA2    | 28.92 | 28.33 | 27.18 | 25.34 | 22.3 | 17.98| 
| **Qwen3.5-4B**    | XDNA2    | 15.9 | 15.6 | 15.02 | 14.03 | 12.35 | 9.98| 
| **Qwen3.5-9B**    | XDNA2    | 9.9 | 9.8 | 9.56 | 9.15 | 8.41 | 7.24| 

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen3.5-0.8B**    | XDNA2    | 851.21 | 1285.09 | 1744.47 | 2007.97 | 2084.64 | 1912.63|
| **Qwen3.5-2B**    | XDNA2    | 625.99 | 929.93 | 1198.04 | 1367.84 | 1443.05 | 1381.91|
| **Qwen3.5-4B**    | XDNA2    | 322.37 | 445.63 | 543.15 | 599.95 | 616.35 | 571.6|
| **Qwen3.5-9B**    | XDNA2    | 248.76 | 328.1 | 391.6 | 420.5 | 436.25 | 416.65|

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) for Qwen3.5-4B on NPU (FastFlowLM) with different image resolutions.

**Mid Resolution Images:**

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 
|--------------|-----------|----------------:|------------------:|
| Qwen3.5-0.8B  | XDNA2 |            1.3 |               2.6 |
| Qwen3.5-2B  | XDNA2 |            2.1 |               4.6 |
| Qwen3.5-4B  | XDNA2 |            3.4 |               6.8 |
| Qwen3.5-9B  | XDNA2 |            4.4 |               9.4 |

**High Resolution Images:**

| Model        | HW  | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|---------------:|---------------:|
| Qwen3.5-0.8B  | XDNA2 |            5.0 |               13.3 |
| Qwen3.5-2B  | XDNA2 |           9.1 |             29.1 |
| Qwen3.5-4B  | XDNA2 |           12.6 |             36.1 |
| Qwen3.5-9B  | XDNA2 |           16.2 |             47.3 |

> This test uses a short prompt: “Describe this image.”

---

### **Test System 2: Qwen3.5-4B from v1.0.15**

AMD Ryzen™ AI MAX+ 395 (Strix Halo) with 64 GB of system memory, Linux, FLM's default NPU power mode (Performance). Before is the v1.0.14 release package; both columns were measured on this machine, in the same run, in the same way.

From v1.0.15, Qwen3.5-4B runs its prefill matrix multiplications on the bfp16 NPU kernel (up/gate and GLU in one dispatch), the gated delta rule in chunks, and the short convolution, delta rule and attention inside the matrix-multiplication hardware context (control-packet switches instead of context switches). The vision tower runs its attention and patch embedding the same way. The prefill and vision-tower matrix multiplications keep each output block's running sum in bf16 between k slices (the multiply-accumulate itself stays fp32), which gives them up to about twice the throughput (up to ~30 TOPS on the prefill projections). Decoding uses a 4-bit (q4_k) output projection (about half the bytes of the 8-bit one), runs it inside the decoder layers' hardware context, and overlaps the layer weight transfers.

**Decoding Speed (TPS, starting @ different context lengths)**

| **Qwen3.5-4B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| Before (v1.0.14) | 15.17 | 14.91 | 14.35 | 13.37 | 11.79 | 9.56 |
| v1.0.15 | 18.81 | 18.38 | 17.59 | 16.12 | 13.93 | 10.89 |
| Speed-up | 1.24× | 1.23× | 1.23× | 1.21× | 1.18× | 1.14× |

**Prefill Speed (TPS, with different prompt lengths)**

| **Qwen3.5-4B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| Before (v1.0.14) | 541.81 | 596.31 | 632.61 | 638.93 | 625.82 | 568.74 |
| v1.0.15 | 1547.27 | 1582.53 | 1533.24 | 1455.11 | 1325.98 | 1066.61 |
| Speed-up | 2.86× | 2.65× | 2.42× | 2.28× | 2.12× | 1.88× |

A 1k-token prompt now answers in 0.65 s instead of 1.82 s.

**Prefill TTFT with Image Input (Seconds)**

| **Qwen3.5-4B** | 720p (1280×720) | 1080p (1920×1080) | 2K (2560×1440) | 4K (3840×2160) |
|----------------|----------------:|------------------:|---------------:|---------------:|
| Before (v1.0.14) | 3.4 | 7.0 | 12.7 | 37.0 |
| v1.0.15 | 1.7 | 3.9 | 8.1 | 27.8 |
| Speed-up | 1.94× | 1.80× | 1.57× | 1.33× |

> - Decoding and prefill: `flm bench qwen3.5:4b -c 32768`, mean of 3 runs.
> - Images: one photo cropped to 16:9 and scaled to each resolution (JPEG), the prompt “Describe this image.”, `flm serve -r 0` (no pre-resize), prefix cache off; streamed time to the first token, median of 5 runs after a warm-up.
> - The answers do not change beyond quantization noise: top-100 KL divergence against v1.0.14 over 35 prompts (text, multi-turn chat, images), mean 0.018; the bf16 running sums alone add mean 0.0016 against the build before them.