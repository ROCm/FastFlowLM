---
layout: docs
title: LiquidAI/LFM3
parent: Benchmarks
nav_order: 22
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **LFM3-1.7B** (`lfm3:1.7b`, `lfm3-dspark:1.7b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode. All decoder layers and the LM head run on the NPU.
> - Prefill measured on **v1.0.18** (Ryzen™ AI 9 HX 370, Strix Point, Linux); decode from **v1.0.11** (Strix Halo); DSpark from **v1.0.16** (Ryzen™ AI MAX+ 395, 64 GB, Windows 11).

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (`lfm3:1.7b`)** | 41 | 40 | 39 | 36 | 31 | 24 |
| **Prefill (v1.0.18)** | 7,207 | 9,277 | 9,054 | 8,033 | 6,895 | 5,558 |

> Exact 2,048-token prefill reaches **9,950 tok/s**. `lfm3-dspark:1.7b` shares this prefill (v1.0.18: **9,208 tok/s** at 2k in `flm bench`, 9,811 tok/s on exact 2,048-token prompts).

---

### ⚡ DSpark Speculative Decoding (`lfm3-dspark:1.7b`, TPS)

Greedy, 256 new tokens, thinking on, Ryzen™ AI MAX+ 395 (64 GB, Windows 11).

| **Prompt** | **`lfm3:1.7b`** | **`lfm3-dspark:1.7b`** | **Speedup** |
|---|---:|---:|---:|
| Open chat | 42.3 | 50.7 | 1.20x |
| Code | 42.3 | 74.2 | 1.75x |
| Word problem 1 | 42.1 | 59.7 | 1.42x |
| Word problem 2 | 42.3 | 118.4 | 2.80x |
| Math | 42.4 | 120.0 | 2.83x |
| **Mean** | **42.3** | **84.6** | **2.00x** |

---

### 🎯 Accuracy

| **Test** | **PyTorch reference** | **FLM on NPU** |
|---|---:|---:|
| WikiText-2 perplexity (6.1k tokens, 8 windows) | 19.23 | 20.16 |
| GSM8K, first 150 questions (greedy, thinking off) | n/a | 81.3% |

> `LFM3_DECODE=conv` moves attention to the host: 84.0% on the same 150 GSM8K questions at lower decode speed (~12 TPS at 32k).
