---
layout: docs
title: Phi4
parent: Benchmarks
nav_order: 6
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Phi-4-mini-instruct** on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 7 350 (Kraken Point, 32 GB DRAM), FLM **v0.9.30**, default **Performance** NPU power mode.
> - Fine-tuned models perform comparably to their base models.

---

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/phi4_mini_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/phi4_mini_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 21.8 | 21.2 | 19.9 | 18.1 | 14.9 | 11.2 |
| **Prefill (TPS)** | 643 | 787 | 857 | 809 | 644 | 447 |

---

## 🧪 Core Backend (`phi4-mini-it-core:4b`, Q8_0 GGUF)

Single-run measurements on Windows 11 (`dev04`, FLM commit `16943bc4`, corelib `0.11.0`, 2026-10-01, `-c 4096`, `max_tokens: 8`, model load 1.0–1.2 s); not comparable to the NPU2 tables above.

| **Prompt tokens** | **Prefill** | **Prefill rate** | **Decode (8 tokens)** |
|---:|---:|---:|---:|
| 67 | 0.16 s | ~410 tok/s | 42.7 tok/s |
| 259 | 0.12 s | ~2,100 tok/s | 47.3 tok/s |
| 1,027 | 0.62 s | ~1,660 tok/s | 42.1 tok/s |
| 2,051 | 1.59 s | ~1,290 tok/s | 40.7 tok/s |

> The first (67-token) row is the server's first request and includes one-time setup.
