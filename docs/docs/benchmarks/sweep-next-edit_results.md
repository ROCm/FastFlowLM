---
layout: docs
title: Sweep Next-Edit
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance Benchmarks

This section reports the speed of Sweep Next-Edit 1.5B (`sweep-next-edit:1.5b`) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on a FastFlowLM v1.0.17 pre-release build (1.0.16-122-g033b7e3e4), under FLM's default NPU power mode (Performance), Linux (XRT).
> - Times are from the server log of `flm serve` (`POST /v1/chat/completions`; the 7.6k prompts `POST /v1/completions`), greedy, prefix cache missed.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 5 340 (Krackan Point), 12 CPU threads, 96 GB DRAM, Ubuntu 24.04.

---

### 🚀 Speed

| **Prompt length (tokens)** | **157** | **1k** | **2k** | **6.6k** | **7.6k** |
|----------------------------|--------:|-------:|-------:|---------:|---------:|
| Time to first token (s)    | 0.10 | 0.40 | 0.75–0.90 | 3.1–3.4 | 3.6–3.9 |
| Decoding speed (tokens/s)  | 38.5 | 35.5 | 33.4–34.1 | 27.6–28.1 | 26.7–26.9 |

Each column is one to six next-edit prompts of that length (ranges: lowest–highest). `flm bench sweep-next-edit:1.5b`
runs the 1k stage only (the context is fixed at 8k): TTFT 0.33 s, prefill 2,923 tokens/s, decoding 36.9 tokens/s
(mean of 2 iterations).

---
