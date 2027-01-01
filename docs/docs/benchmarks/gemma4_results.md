---
layout: docs
title: Gemma 4
parent: Benchmarks
nav_order: 4
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for Gemma 4 on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode.
> - **Gemma 4 E2B** updated for **v1.0.18** (8-bit KV cache for global attention on decode); **E4B** v1.0.18 rows below were measured before the 8-bit KV cache change.
> - **Gemma 4 26B-A4B** measured on **v1.0.17**; **12B** and image TTFT tables (except 26B-A4B) from **v1.0.4**.

---

## 🖥️ Strix Halo / Strix Point (Latest)

- **Gemma 4 E2B:** AMD Ryzen™ AI 9 HX 370 (Strix Point, 64 GB, FLM v1.0.18, `flm bench -c 32768`)
- **Gemma 4 E4B:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB, FLM v1.0.18, `flm bench -c 8192`)
- **Gemma 4 26B-A4B:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB, FLM v1.0.17, `flm bench -c 32768`)

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 E2B** | XDNA2 | 25.1 | 25.0 | 25.2 | 24.5 | 23.7 | 21.8 |
| **Gemma 4 E4B** | XDNA2 | 13.8 | 13.4 | 12.6 | 11.7 | — | — |
| **Gemma 4 26B-A4B** | XDNA2 | 17.6 | 17.4 | 17.2 | 16.6 | 15.8 | 14.2 |

> On E4B at 64k context (Ryzen AI MAX+ 395), the v1.0.18 8-bit KV cache speeds up decode by 1.5x at 32k and 1.8x at 64k while cutting peak memory by ~0.95 GB.

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 E2B** | XDNA2 | 7,385* | 9,499 | 9,597 | 9,420 | 7,555 | 5,580 |
| **Gemma 4 E4B** | XDNA2 | 3,219 | 3,922 | 4,355 | 4,366 | — | — |
| **Gemma 4 26B-A4B** | XDNA2 | 1,201 | 1,537 | 1,533 | 1,479 | 1,367 | 1,189 |

> - `*` E2B 1k prefill (`7,385`) predates the v1.0.18 8-bit KV cache; after it, 1k prefill is **6,590 tok/s** (2k+ within 2%).

> - On exact 2k-token `/api/chat` requests (warm median, prefix cache off), E2B reaches **11,676 tok/s** (175.4 ms TTFT) and E4B reaches **4,794 tok/s** (427.2 ms TTFT; **5,102 tok/s** at 4k).
> - **Gemma 4 26B-A4B** peak memory is 19.8 GB; accuracy vs. BF16: 96.0% top-1, mean KL 0.0444.

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **Image** |
|---|---|---:|
| **Gemma 4 26B-A4B** | XDNA2 | 1.35 |

> Prompt: `"Describe this image."` (1000×813 PNG, 280 image tokens, prefix cache off, mean of 4 runs).

---

## 🖥️ Kraken Point (Ryzen™ AI 7 350, 32 GB, v1.0.4)

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/gemma4_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/gemma4_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

### 🚀 Decoding Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 E2B** | XDNA2 | 22.6 | 21.7 | 20.0 | 17.5 | 14.1 | 10.1 |
| **Gemma 4 E4B** | XDNA2 | 12.6 | 12.3 | 11.6 | 10.6 | 9.0 | 6.8 |
| **Gemma 4 12B** | XDNA2 | 6.3 | 6.3 | 6.2 | 6.1 | 5.9 | 5.6 |

### 🚀 Prefill Speed (TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 E2B** | XDNA2 | 721 | 945 | 1,086 | 1,124 | 1,028 | 783 |
| **Gemma 4 E4B** | XDNA2 | 441 | 572 | 668 | 720 | 695 | 586 |
| **Gemma 4 12B** | XDNA2 | 155 | 217 | 272 | 298 | 297 | 261 |

### 🖼️ Image Input TTFT (Seconds)

| **Model** | **HW** | **Image** |
|---|---|---:|
| **Gemma 4 E2B** | XDNA2 | 1.7 |
| **Gemma 4 E4B** | XDNA2 | 1.75 |
| **Gemma 4 12B** | XDNA2 | 3.4 |

> Prompt: `"Describe this image."` `gemma4-it:e2b` supports up to 128k context.
