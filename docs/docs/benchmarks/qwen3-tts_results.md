---
layout: docs
title: Qwen3-TTS
parent: Benchmarks
nav_order: 31
---

## ⚡ Accuracy and Performance Benchmarks

Latest results for **Qwen3-TTS-12Hz-1.7B** (`qwen3-tts:1.7b-customvoice`, `qwen3-tts:1.7b-base`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 64 GB, Ubuntu 24.04 XRT), FLM **v1.0.18**, default **Performance** NPU power mode.
> - Talker runs on the NPU; code predictor and speech tokenizer decoder run on the CPU. Real-time factor > **1×** means faster than real time (80 ms/frame).

---

### 🚀 Speed (`qwen3-tts:1.7b-customvoice`, `v1/audio/speech`)

| **Speech length** | **Frames** | **Time / frame** | **Real-time factor** | **First audio (SSE)** |
|---|---:|---:|---:|---:|
| 7.0 s | 88 | 60.6 ms | 1.32× | 0.52 s |
| 60.7 s | 759 | 60.7 ms | 1.32× | 0.59 s |
| 175.0 s | 2,187 | 63.0 ms | 1.27× | 0.67 s |

### 🚀 Voice Clone Speed (`qwen3-tts:1.7b-base`)

| **Reference** | **Clone mode** | **Extra setup time** | **Real-time factor** |
|---|---|---:|---:|
| 10 s | With transcript (`ref_text`) | 0.44–0.54 s | 1.17–1.31× |
| 10 s | Timbre only | 0.06–0.07 s | 1.30–1.36× |
| 30 s | With transcript (`ref_text`) | 1.40–1.46 s | 1.02–1.25× |
| 30 s | Timbre only | 0.16–0.22 s | 1.28–1.34× |

---

### 🎯 Accuracy (Round-Trip Whisper Error Rate & Speaker Similarity)

Lower error rate (WER/CER) and higher speaker similarity (cosine, max 1.0) are better.

**`qwen3-tts:1.7b-customvoice` (14 texts, 571 words/chars):**

| **Model** | **Error rate (%)** |
|---|---:|
| Original BF16 (mean of 3 seeds) | 3.56 |
| FLM (NPU), seed 0 | 3.33 |

**`qwen3-tts:1.7b-base` (20 clones, seeds 0–2):**

| **Clone mode** | **WER/CER Orig (%)** | **WER/CER FLM (%)** | **Similarity Orig** | **Similarity FLM** |
|---|---:|---:|---:|---:|
| With transcript (10) | 5.01 | 4.87 | 0.708 | 0.725 |
| Timbre only (10) | 1.33 | 1.22 | 0.599 | 0.599 |
| **All (20)** | **3.01** | **2.89** | **0.654** | **0.662** |
