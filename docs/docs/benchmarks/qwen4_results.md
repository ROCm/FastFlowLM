---
layout: docs
title: Qwen4
parent: Benchmarks
nav_order: 25
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for Qwen4-35B-A3B on NPU with FastFlowLM (FLM).

> **Note:**
> - Measured with FastFlowLM **v1.0.18** under the default **Performance** NPU power mode (Windows and image results are from v1.0.17; Krackan Point and full-NPU DFlash 2 from v1.0.16).
> - **`qwen4:35b-a3b`**: Full NPU (22.2 GB pinned, requires ≥ 32 GB RAM).
> - **`qwen4-lowmem:35b-a3b`**: NPU + CPU routed experts (4.0 GB pinned, fits 24 GB RAM).
> - **`-dflash2` variants**: Same models with DFlash 2 speculative decoding for faster generation.

---

## 🖥️ Strix Halo (Ryzen™ AI MAX+ 395, 128 GB)

Measured on AMD Ryzen™ AI MAX+ PRO 395 (Linux) and Ryzen™ AI MAX+ 395 (Windows) with `flm bench` (mean of 2–3 runs). Performance is comparable across Strix Halo and Strix Point systems.

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **OS** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`qwen4:35b-a3b`** | XDNA2 | Linux | 14.9 | 14.8 | 14.5 | 14.4 | 14.1 | 13.9 |
| **`qwen4:35b-a3b`** | XDNA2 | Windows | 14.7 | 14.6 | 14.4 | 14.2 | 13.9 | 13.7 |
| **`qwen4-lowmem:35b-a3b`** | XDNA2 + CPU | Linux | 15.1 | 15.1 | 15.1 | 14.6 | 14.4 | 14.2 |
| **`qwen4-lowmem:35b-a3b`** | XDNA2 + CPU | Windows | 12.8 | 12.7 | 12.4 | 12.3 | 12.1 | 11.7 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **OS** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`qwen4:35b-a3b`** | XDNA2 | Linux | 1075 | 1362 | 1188 | 1102 | 1039 | 974 |
| **`qwen4:35b-a3b`** | XDNA2 | Windows | 875 | 1169 | 1042 | 975 | 914 | 837 |
| **`qwen4-lowmem:35b-a3b`** | XDNA2 + CPU | Linux | 389 | 414 | 398 | 391 | 385 | 377 |
| **`qwen4-lowmem:35b-a3b`** | XDNA2 + CPU | Windows | 287 | 293 | 284 | 278 | 274 | 267 |

> For `qwen4:35b-a3b` on Linux, TTFT is **1.44 s** at 2k and **31.8 s** at 32k.

### 📏 Long-Context Scaling (64k – 1M, Linux)

Measured with `flm bench qwen4:35b-a3b -c 1048576 --bench-iterations 1`.

| **Metric** | **64k** | **128k** | **256k** | **512k** | **1M** |
|---|---:|---:|---:|---:|---:|
| **Prefill (TPS)** | 892 | 797 | 663 | 463 | 277 |
| **TTFT (s)** | 69.4 | 155.5 | 373.7 | 1070.2 | 3580.2 |
| **Decode (TPS)** | 13.3 | 12.6 | 11.1 | 9.1 | 7.2 |

### 🖼️ Image Input TTFT (Seconds, Windows)

Prompt: `"Describe this image."` at original resolution (`-r 0`), prefix cache off, mean of 2 runs.

| **Model** | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|---|---:|---:|---:|---:|
| **`qwen4:35b-a3b`** | 1.8 s | 3.8 s | 7.1 s | 19.2 s |

---

## ⚡ DFlash 2 Speculative Decoding (TPS)

DFlash 2 speeds up generation while preserving output quality. An adaptive guard falls back to standard decoding on low-acceptance prompts so speed never drops below baseline. Prefill speed is unchanged.

### Full NPU (`qwen4-dflash2:35b-a3b`)

Strix Halo (128 GB, Linux), greedy, 256 new tokens, thinking on.

| **Prompt** | **`qwen4:35b-a3b`** | **`qwen4-dflash2:35b-a3b`** | **Speedup** |
|---|---:|---:|---:|
| Open chat | 14.6 | 22.8 | 1.56x |
| Code | 14.8 | 27.6 | 1.87x |
| Word problem 1 | 14.9 | 55.2 | 3.71x |
| Word problem 2 | 15.2 | 45.7 | 3.02x |
| Math | 14.7 | 48.8 | 3.33x |
| **Mean** | **14.8** | **40.0** | **2.70x** |

> Across a broader 27-prompt mix (code, math, chat, multilingual, tools, long docs), mean decode is **28.5 vs. 14.8 TPS** (1.14x–3.7x).

### Low-Memory (`qwen4-lowmem-dflash2:35b-a3b`)

Strix Point (AMD Ryzen™ AI 9 HX 370, 32 GB, Linux), greedy, 256 new tokens, thinking off.

| **Prompt** | **`qwen4-lowmem:35b-a3b`** | **`qwen4-lowmem-dflash2:35b-a3b`** | **Speedup** |
|---|---:|---:|---:|
| Coding (BST) | 12.6 | 32.4 | 2.57x |
| Math word problem | 12.6 | 31.1 | 2.47x |
| Structured JSON | 12.6 | 40.1 | 3.18x |
| Technical Q&A | 12.6 | 16.2 | 1.29x |
| Creative prose | 12.6 | 12.5 | 1.00x |
| Code refactoring | 12.6 | 40.8 | 3.24x |
| **Mean** | **12.6** | **28.9** | **2.29x** |

> With thinking on over the same 6 prompts, mean decode is **25.2 vs. 13.0 TPS** (1.94x).

---

## 🖥️ Krackan Point (Ryzen™ AI 7 350, 24 GB, Linux)

On 24 GB RAM, use **`qwen4-lowmem:35b-a3b`** with `-c 8192` (`qwen4:35b-a3b` requires 22.2 GB pinned and does not fit). Measured with `flm bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 3`.

| **Metric** | **1k** | **2k** | **4k** | **8k** |
|---|---:|---:|---:|---:|
| **Decode (TPS)** | 14.2 | 14.2 | 14.0 | 13.5 |
| **Prefill (TPS)** | 154 | 160 | 154 | 148 |
| **TTFT (s)** | 6.4 | 12.2 | 25.3 | 52.6 |

- **Memory (`-c 8192`):** ~5.0 GiB non-reclaimable (3.8 GiB NPU-pinned + 1.1 GiB host); peak RSS 16.8 GiB (mostly reclaimable page cache), leaving >13 GiB available.
- **Cold vs. warm (`flm serve`):** First cold request takes 6.64 s TTFT (12.5 TPS); warm repeat drops to 0.56 s TTFT (14.6 TPS), and a new warm prompt takes 0.76 s TTFT (13.5 TPS).
- **CPU load sensitivity:** Because routed experts run on the CPU, competing CPU work slows warm decode from 14.6 TPS (idle) to 8.0 TPS (4 busy cores), 5.9 TPS (8 cores), and 1.6 TPS (all 16 threads).
