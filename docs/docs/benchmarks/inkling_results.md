---
layout: docs
title: Inkling
parent: Benchmarks
nav_order: 24
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **Inkling-2-Mini** (`inkling-2:mini`, `inkling-2-dflash2:mini`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Linux), default **Performance** NPU power mode. Needs ~20 GB RAM (64 GB+ recommended).
> - Base numbers from **v1.0.14**; DFlash 2 from **v1.0.15+**.

---

### 🚀 Decoding & Prefill Speed (TPS)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (`inkling-2:mini`)** | 11.6 | 11.5 | 11.3 | 10.8 | 9.7 | 8.3 |
| **Prefill (`inkling-2:mini`)** | 742 | 975 | 955 | 1,080 | 1,029 | 931 |

> Vision tower encoding: ~0.3 s at 640×480 (192 tokens), ~0.6 s at 525 tokens, ~7.6 s at 2560×2560 (4,096 tokens).

---

### ⚡ DFlash 2 Speculative Decoding (`inkling-2-dflash2:mini`, TPS)

| **Prompt** | **`inkling-2:mini`** | **`inkling-2-dflash2:mini`** | **Speedup** |
|---|---:|---:|---:|
| Code | 12.3 | 30.2 | 2.46x |
| Math | 12.4 | 25.2–33.8 | 2.0x–2.7x |
| Reasoning (high effort) | 12.4 | 27.8 | 2.24x |
| Tool calls | 12.3 | 19.8 | 1.61x |
| JSON schema | 12.5 | 18.5 | 1.48x |
| Prose (1.7k prompt) | 11.8 | 17.1 | 1.45x |
| Multi-turn chat | 12.5 | 16.6 | 1.33x |
| Image question | 12.3 | 16.1 | 1.31x |
| Short chat | 12.4 | 15.0 | 1.21x |
| Sampling (temp > 0) | 12.5 | 14.3 | 1.14x |
| Document (4k prompt) | 11.5 | 13.5 | 1.17x |
| Document (8k prompt) | 11.1 | 12.1 | 1.09x |

> Over 71 mixed requests, total time dropped 32% (804 s vs. 1,176 s). TTFT adds ~0.1 s for the draft.

---

### 🎯 Accuracy

Mean KL divergence vs. BF16 (32 × 512 tokens; lower is better):

| **Text** | **Q4_K** | **Q4_K + imatrix (shipped)** |
|---|---:|---:|
| WikiText-2 | 0.0184 | 0.0162 |
| Code & docs | 0.0135 | 0.0115 |
