---
layout: docs
title: EXAONE
parent: Benchmarks
nav_order: 11
---

## ⚡ Performance and Efficiency Benchmarks

[LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct) in two builds, `exaone3.5:2.4b` (4-bit, Q4_K) and `exaone3.5-q80:2.4b` (8-bit, Q8_0), on FastFlowLM v1.0.18 or later. The weights are for **research and non-commercial use only**.

> **Note:**
> - AMD Ryzen AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM), Ubuntu 24.04.
> - FLM's default NPU power mode, XRT runtime, a FastFlowLM 1.0.18 development build.
> - `flm bench`, mean of 3 runs.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B Q4_K** | XDNA2 | 32.4 | 30.6 | 27.8 | 23.5 | 17.9 | 12.2 |
| **EXAONE-3.5-2.4B Q8_0** | XDNA2 | 20.5 | 19.7 | 18.3 | 16.5 | 13.4 | 9.9 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B Q4_K** | XDNA2 | 4050 | 4071 | 3456 | 2736 | 1925 | 1115 |
| **EXAONE-3.5-2.4B Q8_0** | XDNA2 | 3641 | 3587 | 3046 | 2399 | 1733 | 1059 |

---

### 🎯 Accuracy against the BF16 model

Measured on the NPU over 7 task families (teacher-forced, top-20 logprobs):

| **Build** | **Same top token as BF16** | **Positions** | **Mean KL divergence** |
|---|---:|---:|---:|
| Q4_K | 94.5% | 3,569 | 0.029 |
| Q8_0 | 97.5% | 3,909 | 0.0065 |
