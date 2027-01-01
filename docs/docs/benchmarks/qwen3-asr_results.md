---
layout: docs
title: Qwen3-ASR
parent: Benchmarks
nav_order: 30
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **Qwen3-ASR-1.7B** (`qwen3-asr:1.7b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 64 GB, Ubuntu 24.04 XRT), FLM **v1.0.18**, default **Performance** NPU power mode.
> - Audio encoder, prompt processing, and all 28 decoder layers run on the NPU.

---

### 🚀 Speed (302 recordings, 3,052 s audio)

| **Metric** | **Result** |
|---|---:|
| Whole set, wall time | 388 s (**7.9× real time**, 0.13× RTF) |
| Decoding | 26.0 ms/token (38.4 TPS) |
| Prompt processing (encoder + prefill) | 1.5 ms/prompt token (~0.2 s for 10 s audio) |

---

### 🎯 Accuracy vs. Original FP32 Model

WER (CER for Chinese and Japanese), lower is better. 219 of 302 transcripts match the original model verbatim.

| **Eval set** | **Recordings** | **Words / chars** | **FP32 (%)** | **FLM (NPU) (%)** | **Diff** |
|---|---:|---:|---:|---:|---:|
| English (FLEURS, LibriSpeech) | 38 | 716 | 2.79 | 3.07 | +0.28 |
| Short English clips (1.7–4 s) | 48 | 390 | 4.10 | 4.10 | 0.00 |
| Long recordings (87–96 s) | 5 | 950 | 4.32 | 4.63 | +0.32 |
| Romance (es, fr, it, pt, ro) | 32 | 708 | 7.63 | 8.76 | +1.13 |
| Germanic (da, de, nl, sv) | 37 | 717 | 13.11 | 11.99 | −1.12 |
| Slavic & other | 40 | 706 | 22.38 | 21.53 | −0.85 |
| Arabic | 42 | 705 | 10.50 | 11.06 | +0.57 |
| Chinese (Mandarin), CER | 30 | 946 | 6.55 | 6.55 | 0.00 |
| Japanese, CER | 30 | 1,398 | 7.51 | 6.94 | −0.57 |
| **All** | **302** | **7,236** | **8.62** | **8.55** | **−0.07** |
