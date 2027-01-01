---
layout: docs
title: Sweep Next-Edit
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance Benchmarks

Latest benchmark results for **Sweep Next-Edit 1.5B** (`sweep-next-edit:1.5b`) and **0.5B** (`sweep-next-edit:0.5b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 5 340 (Krackan Point, 96 GB DRAM, Ubuntu 24.04), default **Performance** NPU power mode.
> - From **v1.0.18**, greedy requests use speculative decoding by default (token-identical output to plain greedy decoding; disables automatically on novel text).

---

### 🚀 Decoding Speed (TPS, Speculative vs. Plain)

Greedy decode, up to 512 reply tokens (`POST /api/generate`); the 0.5B's tokenizer makes the same prompts slightly shorter.

| **Model / Mode** | **157 tok** | **0.5k–1.4k** | **2k** | **6.6k** | **7.6k** | **Median (19 prompts)** |
|---|---:|---:|---:|---:|---:|---:|
| **1.5B, speculative (default)** | 53.8 | 118–157 | 108–133 | 80–102 | 69–71 | **115 TPS** |
| 1.5B, plain | 38.5 | 34.9–36.7 | 33.8–34.3 | 27.9–28.3 | 26.7–26.8 | 34.0 TPS |
| **0.5B, speculative (default)** | 311 | 215–332 | 180–249 | 118–153 | 106–111 | **220 TPS** |
| 0.5B, plain | 83.4 | 72.4–80.6 | 68.0–71.4 | 52.6–53.3 | 50.0–50.1 | 68.9 TPS |

> Speculative decoding adds ~1.5 GB RAM on 1.5B and ~0.6 GB on 0.5B.

---

### 🚀 Time to First Token (Seconds, Plain `flm serve`)

| **Model** | **156–157 tok** | **1k** | **2k** | **6.4k–6.6k** | **7.6k** |
|---|---:|---:|---:|---:|---:|
| **1.5B** | 0.10 | 0.41 | 0.74–0.89 | 3.27–3.35 | — |
| **0.5B** | 0.06 | 0.20 | 0.39–0.41 | 2.07–2.24 | — |

> On `flm bench sweep-next-edit:1.5b` (fixed 8k context, 1k stage): 0.33 s TTFT, 2,923 tok/s prefill, 36.9 tok/s decode.
