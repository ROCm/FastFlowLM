---
layout: docs
title: Parakeet-TDT
parent: Benchmarks
nav_order: 26
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **Parakeet-TDT 0.6B v2** (`parakeet-tdt-v2:0.6b`) and **v3** (`parakeet-tdt-v3:0.6b`, 25 European languages) on NPU with FastFlowLM (FLM).

> **Note:**
> - **FLM v1.0.17**, Linux (XRT), default **Performance** NPU power mode.
> - **v2:** Ryzen™ AI 5 340 (Krackan Point, 96 GB). **v3:** Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB).
> - NPU computes in `bfp16` from BF16 weights (no 4-bit quantization); front end, subsampling, and attention core run on the CPU.

---

### 🚀 Speed

| **Model** | **Audio length** | **Time** | **Real-time factor** |
|---|---|---:|---:|
| **v2** | 5 s | 0.040 s | 127× real time |
| **v2** | 30 s | 0.170 s | 177× real time |
| **v2** | 10 min (603.5 s) | 3.55 s | 170× real time |
| **v3** | 87–96 s (EN/DE/RU) | 0.51–0.54 s | 171–180× real time |
| **v3** | 78 files (977 s total) | 6.78 s | 144× real time |

> **v2 memory:** ~2.2 GB resident while serving (~3.3 GB peak while loading).

---

### 🎯 Accuracy vs. Original FP32 Model

**v2 (435 English recordings, 13,173 words, WER):**

| **Eval set** | **Words** | **FP32 (%)** | **FLM (NPU) (%)** |
|---|---:|---:|---:|
| LibriSpeech test-clean (200) | 4,048 | 2.22 | 2.17 |
| LibriSpeech test-other (200) | 3,389 | 3.30 | 3.25 |
| Long recordings, 31 s–10 min (11) | 4,191 | 1.69 | 1.67 |
| FLEURS English (24) | 1,545 | 9.77 | 9.71 |
| **All** | **13,173** | **3.22** | **3.17** |

**v3 (78 recordings, 1,955 words, 25 European languages, WER):**

| **Eval set** | **Recordings** | **Words** | **FP32 (%)** | **FLM (NPU) (%)** |
|---|---:|---:|---:|---:|
| English (FLEURS, LibriSpeech) | 14 | 300 | 3.00 | 3.00 |
| Romance | 15 | 325 | 6.46 | 5.85 |
| Germanic | 12 | 216 | 9.72 | 9.26 |
| Slavic | 16 | 288 | 10.07 | 10.76 |
| Other European | 14 | 251 | 17.93 | 17.93 |
| Long recordings (87–96 s) | 3 | 546 | 7.33 | 7.14 |
| Short clips (1.7–3.6 s) | 4 | 29 | 6.90 | 6.90 |
| **All** | **78** | **1,955** | **8.54** | **8.44** |
