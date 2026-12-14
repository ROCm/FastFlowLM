---
layout: docs
title: MiniCPM-V 4.7
parent: Benchmarks
nav_order: 15
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of MiniCPM-V 4.7 on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on FastFlowLM v1.0.13 (main, 2026-11-09).  
> - Under FLM's default NPU power mode (Performance)    
> - Newer versions may deliver improved performance.
> - Fine-tuned models show performance comparable to their base models.   
> - Decoding speed at long contexts occasionally varies by a few tokens per second between runs.

---

### **Test System 1:** 

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; performance is comparable to other Strix Halo systems.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-V-4.7-1B**    | XDNA2    | 63.9 | 61.7 | 58.1 | 51.5 | 41.5 | 31.5 | 

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-V-4.7-1B**    | XDNA2    | 5675 | 6517 | 6793 | 6473 | 6307 | 5938 |

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) for MiniCPM-V-4.7-1B on NPU (FastFlowLM) with different image resolutions.

**Mid Resolution Images:**

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 
|--------------|-----------|----------------:|------------------:|
| MiniCPM-V-4.7-1B  | XDNA2 | 1.1 | 1.4 |

**High Resolution Images:**

| Model        | HW  | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|---------------:|---------------:|
| MiniCPM-V-4.7-1B  | XDNA2 | 1.4 | 1.4 |

> This test uses a short prompt: “Describe this image.”

> TTFT stays flat from 1080p up: MiniCPM-V splits large images into at most 9 tiles, so higher resolutions add no extra image tokens.

---

---

## MiniCPM-V-4.7-1B Q8_0 and BF16 (`minicpm-v-4.7-q80:1b`, `minicpm-v-4.7-bf16:1b`)

The same 1B model with higher-precision weights: Q8_0 language model and BF16 vision tower (`q80`), or BF16
throughout (`bf16`). `minicpm-v-4.7-q80:1b` also decodes up to 8 server requests together (see the
[model card](https://fastflowlm.com/docs/models/minicpm/)).

> **Note:**
> - Results are based on FastFlowLM v1.0.16, under FLM's default NPU power mode (Performance), with the Windows
>   "High performance" power plan.
> - Decoding, prefill and image numbers are one request at a time.

### **Test System 3:**

AMD Ryzen™ AI MAX+ 395 (Strix Halo) with 64 GB DRAM, Windows 11.

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-V-4.7-1B Q8_0** | XDNA2 | 52.4 | 51.0 | 48.5 | 44.2 | 37.5 | 28.7 |
| **MiniCPM-V-4.7-1B BF16** | XDNA2 | 31.1 | 30.7 | 29.7 | 28.1 | 25.1 | 20.9 |

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-V-4.7-1B Q8_0** | XDNA2 | 6334 | 6815 | 7607 | 6697 | 7197 | 6075 |
| **MiniCPM-V-4.7-1B BF16** | XDNA2 | 5042 | 6398 | 6377 | 6503 | 6218 | 5652 |

### 🚀 Prefill TTFT with Image Input (Seconds)

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|----------------:|------------------:|---------------:|---------------:|
| MiniCPM-V-4.7-1B Q8_0 | XDNA2 | 0.71 | 0.87 | 0.85 | 0.90 |
| MiniCPM-V-4.7-1B BF16 | XDNA2 | 1.10 | 1.30 | 1.31 | 1.28 |

> This test uses a short prompt: “Describe this image.”, thinking off, median of 3 runs with the prefix cache off.

### 🚀 Many requests at once: `minicpm-v-4.7-q80:1b` with batching on and off

Each client sends a 1080p picture with “Describe this image.” and asks for 128 new tokens, then sends the next
request as soon as it gets the answer. Batching on is the `flm serve` default (8); off is `FLM_MINICPM_V_BATCH=1`.

| **Clients** | **Batching on: pictures per minute** | **Batching off: pictures per minute** | **Speedup** | **Median time per request, on / off (s)** |
|---:|---:|---:|---:|---:|
| 1  | 18.9 | 19.1 | 1.0x | 3.2 / 3.2 |
| 8  | 44.8 | 19.1 | 2.3x | 10.7 / 25.1 |
| 16 | 45.5 | 19.1 | 2.4x | 21.0 / 31.4 |

A single request runs as fast with batching on as off; it never waits for a batch to fill. With batching off the
server accepts 10 connections by default, so at 16 clients some requests were refused (HTTP 503) until `--socket`
is raised.

### 🎯 Accuracy

Greedy decoding, thinking off, the [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) direct-answer prompts and
scoring. MMBench-CN is the dev split v1.0 in circular mode (1,164 questions, each asked with the choices rotated);
OCRBench has 1,000 questions. "Original" is the upstream checkpoint run with Hugging Face Transformers in FP32 on the
CPU.

| **Model** | **MMBench-CN** | **OCRBench** |
|-----------|---------------:|-------------:|
| Original (FP32, CPU) | 73.97 | 76.30 |
| `minicpm-v-4.7-q80:1b` (NPU) | 74.05 | 75.90 |
| `minicpm-v-4.7-bf16:1b` (NPU) | 74.31 | 76.20 |
| `minicpm-v-4.7:1b`, Q4_K (NPU) | 72.59 | 75.60 |

Against the original, `q80` is +0.09 points on MMBench-CN (95% confidence interval −0.86 to +1.03) and −0.40 on
OCRBench (−1.50 to +0.70): the same accuracy within what these sets can measure.

---

## MiniCPM-V-4.7-35B-A3B (`minicpm-v-4.7-moe:35b-a3b`)

The Mixture-of-Experts model (35B parameters, about 3B active per token). Same text engine and NPU kernels as
[Qwen3.6-35B-A3B](qwen3.6_results/), MiniCPM's own picture handling.

> **Note:**
> - Results are based on FastFlowLM v1.0.12, under FLM's default NPU power mode (Performance).
> - One run per cell; this box is shared and decoding speed varies by about ±15 % between runs.

### **Test System 2:**

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM.

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-V-4.7-35B-A3B** | XDNA2 | 16.2 | 16.1 | 15.2 | 14.6 | 13.1 | 10.9 |

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM-V-4.7-35B-A3B** | XDNA2 | 148 | 219 | 278 | 288 | 284 | 269 |

### 🚀 Prefill TTFT with Image Input (Seconds)

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|----------------:|------------------:|---------------:|---------------:|
| MiniCPM-V-4.7-35B-A3B | XDNA2 | 7.8 | 9.1 | 8.8 | 8.4 |

> This test uses a short prompt: “Describe this image.” TTFT stays flat from 1080p up: pictures are split into at most 9 tiles.

---

### 🎯 Accuracy

The weights are converted from the llama.cpp Q4_K_M release, with the token embedding and the output head taken from the BF16
checkpoint (see the [model card](https://huggingface.co/FastFlowLM/MiniCPM-V-4.7-35B-A3B-NPU2)). Greedy decoding; "BF16" is the
upstream checkpoint run with Hugging Face Transformers on the CPU.

| **Check** | **FastFlowLM (NPU)** | **llama.cpp Q4_K_M (same GGUF)** | **BF16** |
|-----------|---------------------:|---------------------------------:|---------:|
| GSM8K, first 100 test problems (thinking off) | 98 / 100 | 97 / 100 | 99 / 100 |
| DocVQA, 50 validation questions (ANLS) | 97.50 | 97.42 | 97.42 |

GSM8K allows up to 1024 new tokens. Paired with the BF16 model on those 100 problems, the NPU build is 1.0 point lower (95% confidence interval −2.4 to +4.4 points; 2 problems only BF16 solves, 1 only the NPU build). With 50–100 questions these checks cannot tell a loss of a point or two from none; they show that nothing is broken.
