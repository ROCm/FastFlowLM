---
layout: docs
title: Nemotron Bolt DFlash
parent: Benchmarks
nav_order: 22
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **`nemotron3.5-bolt-dflash:e4b`** (Nemotron-3.5-Bolt-E4B with NVIDIA's DFlash draft) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM, Linux), FLM **v1.0.12** (local build of the release branch), default **Performance** NPU power mode.
> - Draft proposes 7 tokens per step; NPU verifies all 8 positions in one pass. Prefill speed matches `nemotron3.5-bolt:e4b`.

---

### 🚀 Decoding Speedup vs. `nemotron3.5-bolt:e4b` (`flm serve`, 512 tokens)

`AL` = tokens kept per step (acceptance length).

| **Prompt context** | **Baseline (TPS)** | **Greedy, think off** | **Greedy, think on** | **Sampled, think off** | **Sampled, think on** |
|---|---:|---:|---:|---:|---:|
| ~30 tokens | 13.3 | 1.74x (AL 2.87) | 1.89x (AL 2.95) | 1.59x (AL 2.59) | 1.71x (AL 2.66) |
| 1k | 12.7 | 1.54x (AL 2.49) | 1.78x (AL 2.86) | 1.51x (AL 2.44) | 1.76x (AL 2.74) |
| 4k | 11.8 | 1.33x (AL 2.10) | 1.55x (AL 2.52) | 1.27x (AL 2.01) | 1.38x (AL 2.35) |
| 16k | 9.1 | 1.43x (AL 2.03) | 1.64x (AL 2.31) | 1.40x (AL 1.97) | 1.61x (AL 2.27) |

> Per-prompt speedup ranges from 1.1x to 3.1x (coding reaches 40.6 TPS).

### 🚀 `flm bench` Decode (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Bolt E4B DFlash** | XDNA2 | 17.9 | 18.9 | 18.3 | 21.9 | 11.0 | 7.3 |
| Bolt E4B | XDNA2 | 13.2 | 12.8 | 12.2 | 11.1 | 9.5 | 7.4 |

> `flm bench` decodes ~30 tokens of one prompt per length, a coarse measure of speculative decoding; see the `flm serve` table above. At 32k, speculation turns off automatically to match baseline speed.

---

### 🎯 Draft Quality & Agreement

- **MT-Bench / SPEED-Bench (40 prompts, greedy, thinking on):** **3.71** tokens kept per step (identical to llama.cpp).
- **Agreement vs. token-by-token decoding:** **97.9%** top-1 match at 1k, **97.6%** at 4k, **96.5%** at 16k (mean logit cosine 0.9995).
