---
layout: docs
title: Nemotron Bolt
parent: Benchmarks
nav_order: 21
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **NVIDIA Nemotron-3.5-Bolt-E4B** (`nemotron3.5-bolt:e4b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM), FLM **v1.0.10** + Nemotron Bolt changes (local build), default **Performance** NPU power mode.
> - Supports up to 64k context (default 32k). Runs on the same engine and kernels as `gemma4-it:e4b`.

---

### 🚀 Decoding, Prefill & TTFT

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 12.8 | 12.5 | 11.9 | 10.9 | 9.2 | 7.2 |
| **Prefill (TPS)** | 438 | 542 | 606 | 643 | 611 | 516 |
| **TTFT (s)** | 2.2 | 3.6 | 6.4 | 12.1 | 25.4 | 60.1 |

> Prefill and TTFT above were measured before the block-float prefill kernel (`dequant_mm_bfp.xclbin`) and shared-layer shortcut (with them, prefill is ~42% faster at 1k, ~38% at 4k, and ~29% at 16k on the CI runner; decode unchanged). For the latest Gemma 4 E4B engine speedups, see [Gemma 4](../gemma4_results/).

---

### 🎯 Accuracy

- **GSM8K (CI bench, 50 problems, greedy, thinking off):** **94.0%** (XRT and HRX).
- **GSM8K (100 problems vs. BF16):** 87 vs. 90 solved.
- **Closeness to BF16 (6,317 positions, CPU simulation with an 8-bit output head):** 94.1% top-1 match, mean KL 0.054 (upstream Q4_K_M GGUF: 94.7% top-1, KL 0.044).
