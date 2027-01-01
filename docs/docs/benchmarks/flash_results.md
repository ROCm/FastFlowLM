---
layout: docs
title: Flash Models
parent: Benchmarks
nav_order: 22
---

## ⚡ Flash Model Benchmarks

Latest benchmark results for single-turn **Flash** models (fixed 1k context) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 370 (Strix Point, 32 GB DRAM), default **Performance** NPU power mode (TTFT/prefill: `flm serve`, median of 7 runs; `nemotron3.5-bolt-dflash-flash:e4b` on Strix Halo, where `gemma4e-flash:e4b` measures 0.32 / 0.32 / 0.58 / 1.17 / 2.52 s).
> - FLM **v1.0.12** (`hy-mt2-flash:1.8b` from **v1.0.13**). Flash optimizes prefill only; decode matches the base model.

---

### 🚀 Time to First Token (Seconds)

| **Model** | **HW** | **64** | **128** | **256** | **512** | **1024** |
|---|---|---:|---:|---:|---:|---:|
| **`gemma4e-flash:e2b`** | XDNA2 | 0.20 | 0.22 | 0.36 | 0.73 | 1.53 |
| **`gemma4e-flash:e4b`** | XDNA2 | 0.33 | 0.34 | 0.62 | 1.20 | 2.57 |
| **`nemotron3.5-bolt-dflash-flash:e4b`** | XDNA2 | 0.32 | 0.33 | 0.60 | 1.18 | 2.53 |
| **`qwen3vl-flash:4b`** | XDNA2 | 0.24 | 0.24 | 0.45 | 0.85 | 1.83 |
| **`hy-mt2-flash:1.8b`** | XDNA2 | 0.08 | 0.11 | 0.16 | 0.30 | 0.60 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **64** | **128** | **256** | **512** | **1024** |
|---|---|---:|---:|---:|---:|---:|
| **`gemma4e-flash:e2b`** | XDNA2 | 322 | 593 | 721 | 705 | 668 |
| **`gemma4e-flash:e4b`** | XDNA2 | 193 | 373 | 412 | 427 | 398 |
| **`nemotron3.5-bolt-dflash-flash:e4b`** | XDNA2 | 201 | 392 | 427 | 434 | 405 |
| **`qwen3vl-flash:4b`** | XDNA2 | 271 | 526 | 570 | 601 | 558 |
| **`hy-mt2-flash:1.8b`** | XDNA2 | 804 | 1,181 | 1,559 | 1,723 | 1,701 |

### 🚀 Decoding Speed (TPS @ 1k)

| **Model** | **HW** | **1k** | **Source** |
|---|---|---:|---|
| **`gemma4e-flash:e2b`** | XDNA2 | 22.6 | [Gemma 4](../gemma4_results/) |
| **`gemma4e-flash:e4b`** | XDNA2 | 12.6 | [Gemma 4](../gemma4_results/) |
| **`nemotron3.5-bolt-dflash-flash:e4b`** | XDNA2 | 18.2 | [Nemotron Bolt DFlash](../nemotron3.5-bolt-dflash_results/) |
| **`qwen3vl-flash:4b`** | XDNA2 | 19.6 | [Qwen 3](../qwen3_results/) |
| **`hy-mt2-flash:1.8b`** | XDNA2 | 43.2 | [Hy-MT2](../hy-mt2_results/) |

> `nemotron3.5-bolt-dflash-flash:e4b` uses speculative decoding: its 18.2 TPS above is `flm bench` (~30 decoded tokens, mean of 3 runs; code/structured answers reach 33–40 TPS, open prose ~20 TPS).
