---
layout: docs
title: EXAONE
parent: Benchmarks
nav_order: 11
---

## ⚡ Performance and Efficiency Benchmarks

### `exaone3.5:2.4b` (4-bit, Q4_K)

FastFlowLM v1.0.18 or later, research and non-commercial use only. AMD Ryzen AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM), Ubuntu 24.04, FLM's default NPU power mode, XRT runtime, a 1.0.18 development build; measured through `flm serve`, median of 5 requests (not `flm bench`, so not directly comparable with the 8-bit tables below).

| **Model** | **HW** | **Decode @128** | **Decode @1k** | **Decode @2k** | **Prefill, 2k prompt** | **First token, 2k prompt** |
|---|---|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B** | XDNA2 | 33.4 tok/s | 31.7 tok/s | 29.9 tok/s | 4280 tok/s | 0.55 s |

On the NPU, the same top token as the BF16 model at 94.5% of 3,569 positions over 7 task families, with a mean KL divergence of 0.029 (teacher-forced, top-20 logprobs).

---

The tables below are for the 8-bit model.

`exaone3.5-q80:2.4b` ([LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct), 8-bit) on FastFlowLM v1.0.18 or later. The weights are for **research and non-commercial use only**.

> **Note:**
> - AMD Ryzen AI MAX+ PRO 395 (Strix Halo, 128 GB DRAM), Ubuntu 24.04.
> - FLM's default NPU power mode, XRT runtime, a FastFlowLM 1.0.18 development build.
> - `flm bench`, mean of 3 runs.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B** | XDNA2 | 20.5 | 19.7 | 18.3 | 16.5 | 13.4 | 9.9 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **EXAONE-3.5-2.4B** | XDNA2 | 3641 | 3587 | 3046 | 2399 | 1733 | 1059 |

---

### 🎯 Accuracy against the BF16 model

On the NPU, the same top token as the BF16 model at 97.5% of 3,909 positions over 7 task families, with a mean KL divergence of 0.0065 (teacher-forced, top-20 logprobs).
