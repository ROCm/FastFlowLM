---
layout: docs
title: Whisper
parent: Benchmarks
nav_order: 23
---

## ⚡ Performance and Efficiency Benchmarks

Latest speech-to-text benchmarks for **`whisper-v3:turbo`** and **`whisper:medium`** on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode (**v1.0.16**; the Strix Halo 6.4 s clip row, Windows note, and turbo `WHISPER_CACHE_DEQUANT=0` figures are from the FastFlowLM#941 release).
> - Both encoder (30 s windows) and decoder run on the NPU.
> - **Real-time factor (RTF)** = processing time / audio time (lower is faster).

---

## 🖥️ Speed (FLEURS, Strix Point / Strix Halo)

`whisper-v3:turbo` and `whisper:medium` measured on AMD Ryzen™ AI 9 HX 370 (Strix Point, Linux); `whisper-v3:turbo` Strix Halo speeds are virtually identical.

| **Metric** | **`whisper-v3:turbo`** | **`whisper:medium`** |
|---|---:|---:|
| Encoder, per 30 s window | 600 ms | 431 ms |
| Decoder, per token | 20.4 ms | 63.3 ms |
| 5-minute recording (308 s), wall time | 26.2 s | 73.2 s |
| 6.4 s clip, wall time (Strix Halo) | 1.16 s | — |

| **FLEURS Set** | **Audio** | **`whisper-v3:turbo` RTF** | **`whisper:medium` RTF** |
|---|---:|---:|---:|
| English, 20 clips | 194 s | 0.130 | 0.252 |
| English, 3 files (~80 s) | 252 s | 0.083 | 0.200 |
| English, 1 file (308 s) | 308 s | 0.085 | 0.238 |
| German | 139 s | 0.111 | 0.233 |
| Spanish | 122 s | 0.123 | 0.258 |
| French | 105 s | 0.145 | 0.317 |
| Japanese | 142 s | 0.121 | 0.274 |
| Chinese | 104 s | 0.148 | 0.318 |
| Arabic | 107 s | 0.172 | 0.402 |
| **All 84 files** | **1,473 s** | **0.115** | **0.261** |

> On Windows, `whisper-v3:turbo` encoder runs CPU steps on one thread (~0.7 s per 30 s window; RTF 0.17 on English clips, 0.11 on the 308 s file).

---

## 🎯 Accuracy (FLEURS, 84 files, 7 languages)

Word error rate (WER; CER for Japanese and Chinese), lower is better.

| **Set** | **Metric** | **`whisper-v3:turbo` (FLM)** | **`whisper:medium` (FLM)** | **`whisper:medium` (fp32 ref)** |
|---|---|---:|---:|---:|
| English, 20 clips | WER | 3.39% | 3.39% | 3.39% |
| English, 3 files (~80 s) | WER | 4.68% | 5.26% | 4.48% |
| English, 1 file (308 s) | WER | 6.97% | 11.02% | 11.35% |
| German | WER | 6.98% | 6.51% | 6.51% |
| Spanish | WER | 2.92% | 3.75% | 2.92% |
| French | WER | 6.61% | 11.98% | 9.92% |
| Japanese | CER | 6.03% | 8.85% | 8.29% |
| Chinese | CER | 11.59% | 18.60% | 27.49% |
| Arabic | WER | 15.51% | 20.86% | 19.79% |
| **Pooled** | | **6.67%** | **9.44%** | **10.00%** |

> `whisper:medium` outputs Traditional characters on some Chinese clips (references are Simplified). Excluding Chinese, FLM is 8.30% vs. 7.83% fp32 reference.

---

## 💾 Memory

| **Server (`flm serve --asr <tag>`)** | **`whisper-v3:turbo`** | **`whisper:medium`** |
|---|---:|---:|
| Loaded | 1.0 GB | 1.2 GB |
| After transcribing | 2.3–2.4 GB | 1.9–2.0 GB |
| With `WHISPER_CACHE_DEQUANT=0` | 1.0 GB | 1.2 GB |

> `WHISPER_CACHE_DEQUANT=0` drops the dequantized encoder cache (encoder takes ~0.8 s/window on turbo vs. 606 ms cached, adding ~0.2 s/window; ~0.66 s/window on medium vs. 431 ms cached, adding ~0.23 s/window).
