---
layout: docs
title: MiniCPM5
parent: Benchmarks
nav_order: 24
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are measured with FastFlowLM v1.0.18 (`main`, after PR #1753; requires FLM >= v1.0.15 to load the model). Previous v1.0.15 numbers are kept in the "Before" rows for comparison.
> - Under FLM's default NPU power mode (Performance), measured with `flm bench minicpm5:15b-a2.5b -c 32768 --bench-iterations 3` (mean of 3 runs).
> - Both prefill and decoding run every layer (attention, router, the 16 routed experts and the shared expert) and the LM head on the NPU.
> - Accuracy: decode is bit-identical to v1.0.15; the switched prefill path matches v1.0.15 closely (macro mean KL 0.0226, pooled top-1 96.9% across 7 task families; run-to-run KL 0.0000).
> - Newer versions may deliver improved performance.

---

### **Test System:** 

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; performance is comparable to other Strix Halo and Strix Point systems.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM5-15B-A2.5B** (v1.0.18) | XDNA2 | **28.7** | **27.4** | **25.8** | **22.6** | **18.3** | **13.2** |
| MiniCPM5-15B-A2.5B (Before, v1.0.15) | XDNA2 | 24.9 | 24.2 | 22.7 | 20.2 | 16.7 | 12.4 |

> At `-c 4096`, 2k decode measures 27.7 TPS (80.1% of the 57 GB/s memory roof).

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM5-15B-A2.5B** (v1.0.18) | XDNA2 | **1869** | **2214** | **2143** | **1846** | **1455** | **1011** |
| MiniCPM5-15B-A2.5B (Before, v1.0.15) | XDNA2 | 1032 | 1267 | 1331 | 1132 | 867 | 594 |

> Corresponding mean TTFT (v1.0.18): 0.53 s (1k), 0.88 s (2k), 1.82 s (4k), 4.21 s (8k), 10.67 s (16k), 30.69 s (32k).

---

## 🎯 Accuracy

The FLM package quantizes the BF16 model to Q4_K throughout (Q8_0 LM head), using the importance matrix published by
bartowski. KL divergence of the next-token distribution against the BF16 model (100 windows of 512 tokens):

| **Weights**                                   | **WikiText-2** | **Code** |
|-----------------------------------------------|---------------:|---------:|
| Official Q4_K_M GGUF (mixed Q4_K / Q6_K)      | 0.053 | 0.032 |
| All Q4_K, no importance matrix                | 0.189 | 0.095 |
| All Q4_K with the importance matrix (FLM)     | 0.097 | 0.052 |

> **Note:** 
> - The importance matrix halves the error of a plain all-Q4_K quantization; all-Q4_K keeps every layer on the
>   fast Q4_K NPU kernels.
> - On the NPU (bf16 compute) the logits match a CPU run of the same Q4_K weights closely: KL 0.005 to 0.020 over
>   short chat, multi-turn, math, code, tool-call and 2.7k-token document prompts.

---

## 🖥️ Krackan Point / 24 GB RAM / Linux

### **Test System:**

ASUS Vivobook S 16 M5606KA — AMD Ryzen™ AI 7 350 (Krackan Point, 8 cores / 16 threads, Radeon 860M, XDNA2 `aie2p` 8-column NPU) with 24 GB LPDDR5X (~22.6 GiB usable after the iGPU carveout), running CachyOS Linux (kernel 7.3.8, `amdxdna` 0.10, NPU firmware 1.1.2.64, XRT 2.21.75) and FastFlowLM `main` (v1.0.16, XRT backend), on AC power with the Performance platform profile.

> **Note:**
> - Measured with `flm bench minicpm5:15b-a2.5b --bench-iterations 3` (default 32k benchmark context cap, mean of 3 runs). All layers, including the 16 routed experts, run on the NPU.
> - On 24 GB RAM, launch with `-c 8192` or `-c 32768` instead of the default 128k context (~16 GB idle, up to ~21.5 GB with a full 128k prompt). Capping at `-c 8192` lowers peak RSS from 11.73 GiB to 10.35 GiB; a cold-cache `-c 8192` run measured 27.21 / 25.45 / 24.66 / 21.49 TPS decode and 898 / 1050 / 1102 / 970 TPS prefill at 1k / 2k / 4k / 8k (~4–5% run-to-run variance).
> - On Linux kernel 7.3 (`amdxdna`), NPU-pinned buffers appear in `RssShmem`, not `VmPin`: 10.50 GiB `RssShmem` + 1.17 GiB `RssAnon` at 32k, with minimum `MemAvailable` of 7.45 GiB.

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM5-15B-A2.5B**  | XDNA2    | 28.88 | 27.54 | 25.68 | 22.29 | 18.34 | 12.98 |

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **MiniCPM5-15B-A2.5B**  | XDNA2    | 935 | 1090 | 1139 | 997 | 782 | 552 |

> Corresponding mean TTFT: 1.05 s (1k), 1.79 s (2k), 3.41 s (4k), 7.79 s (8k), 19.82 s (16k), 56.13 s (32k).
