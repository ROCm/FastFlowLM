---
layout: docs
title: MiniCPM5
parent: Benchmarks
nav_order: 24
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **MiniCPM5-15B-A2.5B** (`minicpm5:15b-a2.5b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Strix Halo:** FLM's default **Performance** NPU power mode, **v1.0.18** (`flm bench minicpm5:15b-a2.5b -c 32768 --bench-iterations 3`).
> - **Krackan Point:** AC power with OS **Performance** platform profile, **v1.0.16**.
> - All layers (attention, router, 16 routed experts, shared expert, LM head) run on the NPU.

---

## 🖥️ Strix Halo (Ryzen™ AI MAX+ PRO 395, 128 GB)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 28.7 | 27.4 | 25.8 | 22.6 | 18.3 | 13.2 |
| **Prefill (TPS)** | 1,869 | 2,214 | 2,143 | 1,846 | 1,455 | 1,011 |
| **TTFT (s)** | 0.53 | 0.88 | 1.82 | 4.21 | 10.67 | 30.69 |

> At `-c 4096`, 2k decode reaches **27.7 TPS**.

---

## 🖥️ Krackan Point (Ryzen™ AI 7 350, 24 GB, Linux)

| **Metric** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---:|---:|---:|---:|---:|---:|
| **Decode (TPS)** | 28.9 | 27.5 | 25.7 | 22.3 | 18.3 | 13.0 |
| **Prefill (TPS)** | 935 | 1,090 | 1,139 | 997 | 782 | 552 |
| **TTFT (s)** | 1.05 | 1.79 | 3.41 | 7.79 | 19.82 | 56.13 |

- **Memory tip:** On 24 GB RAM, launch with `-c 8192` or `-c 32768` instead of the 128k default. Peak RSS is 10.4 GiB at `-c 8192` and 11.7 GiB at `-c 32768` (leaving >7.4 GiB available).

---

## 🎯 Accuracy

KL divergence vs. BF16 (100 windows of 512 tokens; lower is better):

| **Weights** | **WikiText-2** | **Code** |
|---|---:|---:|
| Official Q4_K_M GGUF (mixed Q4_K / Q6_K) | 0.053 | 0.032 |
| All Q4_K, no importance matrix | 0.189 | 0.095 |
| All Q4_K with importance matrix (FLM) | 0.097 | 0.052 |
