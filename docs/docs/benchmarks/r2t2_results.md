---
layout: docs
title: Confucius4-R2T2
parent: Benchmarks
nav_order: 23
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **Confucius4-R2T2** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 59 GB DRAM), FLM **v1.0.14**, default **Performance** NPU power mode.
> - Memory: ~3.2 GB loaded, ~3.6 GB after first request, ~4.5 GB peak streaming.

---

### 🚀 Speed

| **Audio length** | **Encode + prefill** | **Per sec of audio** | **Decode (TPS)** |
|---|---:|---:|---:|
| 0–4 s | 0.13 s | 42 ms | 38.4 |
| 4–8 s | 0.15 s | 27 ms | 38.3 |
| 8–12 s | 0.20 s | 21 ms | 38.0 |
| 12–20 s | 0.25 s | 17 ms | 37.9 |

> End-to-end (~0.11× real time): 68 s → ~8 s, 205 s → 23 s, 410 s → 46 s.

**Streaming (`stream=true`, RTF — below 1 keeps up with live speech):**

| **Chunk size** | **160 ms** | **200 ms** | **240 ms** | **320 ms** | **480 ms** | **1000 ms** | **2000 ms** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11–18 s clips | 0.88 | 0.70 | 0.62 | 0.50 | 0.37 | 0.22 | — |
| 205 s clip | — | — | — | — | 0.43 | — | 0.18 |

---

### 🎯 Accuracy vs. Original BF16

| **Eval set** | **Metric** | **BF16** | **FLM (NPU)** | **Diff** |
|---|---|---:|---:|---:|
| LibriSpeech test-clean (2,620 utt) | WER (%) | 2.22 | 2.30 | +0.08 |
| English (120 utt) | WER (%) | 2.89 | 2.81 | −0.09 |
| Mandarin (60 utt, FLEURS) | CER (%) | 8.96 | 9.30 | +0.34 |
