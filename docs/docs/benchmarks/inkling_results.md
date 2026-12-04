---
layout: docs
title: Inkling
parent: Benchmarks
nav_order: 24
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:**
> - Inkling-2-Mini is supported from FastFlowLM v1.0.14, the version these numbers were measured on (`flm bench`, 2 iterations, Q4_K weights); prefill speed is prompt tokens divided by time to first token.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.
> - Inkling-2-Mini is a mixture-of-experts model (26.4B parameters, 3.4B active) whose 12 middle layers run three times per token.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Linux. The model needs about 20 GB of memory, so use a system with 64 GB or more.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Inkling-2-Mini**  | XDNA2    | 11.6 | 11.5 | 11.3 | 10.8 | 9.7 | 8.3 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Inkling-2-Mini**  | XDNA2    | 742 | 975 | 955 | 1,080 | 1,029 | 931 |

---

### 🖼️ Image encoding

The vision tower runs its matrix multiplications and attention on the NPU: about 0.3 s for a 640 × 480 image (192 image tokens), 0.6 s at 525 tokens and 7.6 s at the 4,096-token maximum (2560 × 2560 pixels).

---

### 🎯 Accuracy

Mean KL divergence of the next-token distribution against the BF16 model, 32 × 512 tokens (lower is better):

| Text | Q4_K | Q4_K with the unsloth imatrix (shipped) |
| :--- | ---: | ---: |
| wikitext-2 | 0.0184 | 0.0162 |
| code and documentation | 0.0135 | 0.0115 |

Image embeddings: relative L2 error 0.11 to 0.15 against the BF16 reference (48 to 4,096 image tokens); the BF16 reference itself is 0.06 away from FP32.

---

### 🚀 DFlash 2 draft: decode speed

`inkling-2-dflash2:mini` is the same model decoded with Inco AI's [DFlash 2 draft](https://fastflowlm.com/docs/models/inkling/#-model-card-inkling-2-mini-with-the-dflash-2-draft) (FLM v1.0.15 or later). Decode tokens per second through `flm serve`, one request at a time, greedy unless noted, NPU power mode Performance, same machine and build for both tags:

| **Prompt** | **`inkling-2:mini`** | **`inkling-2-dflash2:mini`** | **Speedup** |
|---|--------:|--------:|--------:|
| Code | 12.3 | 30.2 | 2.46x |
| Math | 12.4 | 25.2 to 33.8 | 2.0x to 2.7x |
| Reasoning (high effort) | 12.4 | 27.8 | 2.24x |
| Tool calls | 12.3 | 19.8 | 1.61x |
| JSON schema | 12.5 | 18.5 | 1.48x |
| Prose, 1.7k-token prompt | 11.8 | 17.1 | 1.45x |
| Multi-turn chat | 12.5 | 16.6 | 1.33x |
| Image question | 12.3 | 16.1 | 1.31x |
| Short chat | 12.4 | 15.0 | 1.21x |
| Sampling (temperature above 0) | 12.5 | 14.3 | 1.14x |
| Document, 4k-token prompt | 11.5 | 13.5 | 1.17x |
| Document, 8k-token prompt | 11.1 | 12.1 | 1.09x |

On a mixed set of 71 requests (code, math, reasoning, tools, JSON, chat, documents, images, sampling) the total request time was 804 s against 1,176 s for `inkling-2:mini` (-32%).

One step drafts 7 tokens and checks 8 positions; on a short code prompt it takes about 190 ms, 89% of it the check (about 13 ms is the draft), and commits about 5 tokens. Gains come from the draft predicting what the model will say, so they follow the text: code, math and reasoning gain most, open chat and long documents least (the draft attends to the last 2,048 tokens, and the check of 8 positions grows with the context like plain decoding does). Time to first token is the same as `inkling-2:mini` plus about 0.1 s to pass the prompt to the draft.
