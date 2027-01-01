---
layout: docs
title: Cohere Transcribe 2
parent: Benchmarks
nav_order: 25
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **Cohere Transcribe 2 Nano** (`cohere-transcribe2:nano`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Linux XRT), FLM **v1.0.16**, default **Performance** NPU power mode.
> - Runs in `bfp16` from BF16 weights (no 4-bit quantization). Memory: ~2.3 GB loaded, ~2.5 GB peak (5-minute recording with word timestamps).

---

### 🚀 Speed (`v1/audio/transcriptions`, FLEURS English)

| **Audio length** | **Recordings** | **Time** | **Per second of audio** |
|---|---:|---:|---:|
| 4–8 s | 77 | 0.27 s | 42 ms |
| 8–12 s | 84 | 0.32 s | 32 ms |
| 12–20 s | 35 | 0.38 s | 27 ms |
| 20–30 s | 4 | 0.54 s | 23 ms |

- **200-recording FLEURS totals:** **31× real time** (English), **26× real time** (French).
- **Long recordings:** 85 s → 1.1 s (**75× real time**); 308 s → 4.0 s (**78× real time**; 4.3 s with word timestamps).

---

### 🎯 Accuracy vs. Original BF16 (FLEURS, 200 recordings each)

| **Language** | **BF16 WER (%)** | **FLM (NPU) WER (%)** | **Diff** | **Identical** |
|---|---:|---:|---:|---:|
| English | 5.17 | 5.22 | +0.05 | 198 / 200 |
| French | 5.90 | 5.96 | +0.06 | 195 / 200 |
