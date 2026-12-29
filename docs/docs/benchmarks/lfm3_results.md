---
layout: docs
title: LiquidAI/LFM3
parent: Benchmarks
nav_order: 22
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:** 
> - Decode results are based on the FastFlowLM release that adds LFM3-1.7B (v1.0.11); prefill was re-measured with v1.0.18 (`flm bench`, mean of 2 runs, AMD Ryzen™ AI 9 HX 370 Strix Point, Linux XRT; decode speed and accuracy unchanged: KLD vs previous v1.0.18 build macro mean 0.00068, pooled top-1 99.63%, exact 2048-token prefill 9,950 tok/s).
> - `lfm3-dspark:1.7b` was measured with v1.0.16, the first release that supports it, on Test System 2 below (in v1.0.18 its prefill reaches 9,208 tok/s at 2k in `flm bench` and 9,811 tok/s on exact 2048-token prompts).
> - Under FLM's default NPU power mode (Performance)  
> - Prefill and every decoder layer (conv, sliding-window attention, full attention) and the LM head run on the NPU.
> - Newer versions may deliver improved performance.

---

### **Test System:** 

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; performance is comparable to other Strix Halo and Strix Point systems. The v1.0.18 prefill row was measured on an AMD Ryzen™ AI 9 HX 370 (Strix Point), Linux.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM3-1.7B**  | XDNA2    | 41	|40	|39	|36	|31	|24|

---

### 🚀 DSpark draft: decode speed against `lfm3:1.7b` (TPS, greedy, 256 new tokens, thinking on)

`lfm3-dspark:1.7b` is the same model decoded with a [DSpark draft](https://fastflowlm.com/docs/models/lfm/#-model-card-liquidailfm3-17b-with-a-dspark-draft) (FLM v1.0.16 or later). Both columns ran on Test System 2, one request at a time, mean of 2 runs.

**Test System 2:** AMD Ryzen™ AI MAX+ 395 (Strix Halo) with 64 GB DRAM, Windows 11, "High performance" power plan.

| **Prompt** | **`lfm3:1.7b`** | **`lfm3-dspark:1.7b`** | **Speedup** |
|---|--------:|--------:|--------:|
| Open chat | 42.3 | 50.7 | 1.20x |
| Code | 42.3 | 74.2 | 1.75x |
| Word problem 1 | 42.1 | 59.7 | 1.42x |
| Word problem 2 | 42.3 | 118.4 | 2.80x |
| Math | 42.4 | 120.0 | 2.83x |
| **Mean** | **42.3** | **84.6** | **2.00x** |

Answers the draft predicts poorly (open prose, explanations, translation) gain least, and fall back to one token at a time when the draft stops paying for its step. `flm bench` shows no gain: its synthetic prompt rarely accepts drafts.

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**                   | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|-----------------------------|--------|-------:|-------:|-------:|-------:|--------:|--------:|
| **LFM3-1.7B (v1.0.18)**     | XDNA2  | **7207** | **9277** | **9054** | **8033** | **6895** | **5558** |
| LFM3-1.7B (Before, v1.0.11) | XDNA2  | 1092   | 1543   | 1467   | 1397   | 1346    | 1223    |

> v1.0.17 was measured with `lfm3-dspark:1.7b`, which shares this prefill, on Strix Halo (Linux XRT, `flm bench`): 1,239 / 1,657 / 1,588 tokens/s at 1k / 2k / 4k.

---

## 🎯 Accuracy

LFM3-1.7B runs the vendor's quantization-aware-distilled Q4_0 weights. The NPU computes in bf16, so its logits differ slightly from a
PyTorch reference run on the same quantized weights.

| **Test**                                   | **PyTorch reference** | **FLM on NPU** |
|--------------------------------------------|----------------------:|---------------:|
| WikiText-2 perplexity (6.1k tokens, 8 windows) | 19.23 | 20.16 |
| GSM8K, first 150 test questions (greedy, thinking off) | n/a | 81.3% |

> **Note:** 
> - The CPU engine that shares the weights reaches 87.3% on the same 150 GSM8K questions; attention on the NPU accounts for the difference.
> - `LFM3_DECODE=conv` runs the attention layers on the host (conv layers and LM head stay on the NPU): 84.0% on the same questions, at a lower decoding speed (about 12 TPS at 32k).
> - The default (all NPU) is the faster mode, especially at long context.
