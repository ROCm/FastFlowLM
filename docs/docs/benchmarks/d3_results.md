---
layout: docs
title: Decision 3.0 (d3)
parent: Benchmarks
nav_order: 20
---

## ⚡ Performance and Efficiency Benchmarks

Latest accuracy and latency results for Decision 3.0 (`d3:edge`, `d3:nano`, `d3:mini`, `d3:lite`, `d3:flash`, `d3:turbo`, `d3:ultra`) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo, 128 GB, Ubuntu 24.04, XRT), default **Performance** NPU power mode.
> - Context cap is **32,768 tokens** (32,769 is refused on `edge`, `nano`, `mini`, `flash`, `turbo`, and `ultra`). Attention runs on the NPU from 1,536 tokens on `lite`, `nano`, `mini`, `turbo`, and `ultra` (512 on `d3:edge`).
> - Measured on FLM **v1.0.11–v1.0.14** (latest per model). `d3:edge` latencies below predate the 1.0.14 control-packet switch (engine-only medians with the switch: ~131 ms at 1,024 tokens, ~281 ms at 2,048 tokens).

---

## 📊 Quick Comparison (Latency & Memory)

| **Request** | **`d3:edge`** | **`d3:nano`** | **`d3:mini`** | **`d3:lite`** | **`d3:flash`** | **`d3:turbo`** | **`d3:ultra`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 q, 128 tok | 41 ms | 210 ms | 473 ms | 109 ms | 846 ms | 2.85 s | 3.10 s (241 tok) |
| 1 q, 330 tok | 55 ms | 252 ms | 536 ms | 151 ms | 983 ms | 3.22 s | 3.43 s (441 tok) |
| 1 q, 1,024 tok | 178 ms | 584 ms | 1.32 s | 430 ms | 2.34 s | 6.86 s | 9.50 s (1,131 tok) |
| 1 q, 4,096 tok | 710 ms | 2.47 s | 5.28 s | 1.59 s | 9.01 s | 27.4 s | 30.6 s (4,201 tok) |
| 1 q, 32,768 tok | 15.2 s (32,767 tok) | 28.4 s | 66.5 s | 22.7 s | 96.1 s | 314 s | 314 s (32,750 tok) |
| 4 q, 330 tok each / shared state* | 173 ms | 796 ms | 1.77 s | 536 ms | 3.14 s | 6.09 s* | 6.33 s* |
| 16 q, 330 tok each / shared state* | 670 ms | 2.89 s | 6.58 s | 2.07 s | 11.7 s | 9.52 s* | 12.8 s* |
| 1,024×768 image, 1 q | 0.50 s | 1.3 s | 2.1 s | 0.66 s (640×480) | 3.3 s | 7.6 s | 4.1 s (31-req med) |
| **Resident memory** | 2.0–4.8 GB | — | — | — | 6.8–14.1 GB | 17.4–29.4 GB | 15.9–27.0 GiB (17.1–29.0 GB) |

> `*` `d3:turbo` and `d3:ultra` run 4 / 16 questions against one shared 330-token state (state-once). The other five models ran 330 tokens per question. `d3:turbo` soak peak: 29.4 GB.

---

## 🎯 Accuracy vs. Upstream BF16

| **Model** | **Text Suite (NPU vs. BF16)** | **Text Top-1 Match** | **Vision Suite (NPU vs. BF16)** | **Vision Top-1 Match** |
|---|---|---:|---|---:|
| **`d3:edge`** | 49.8% vs. 47.2% (1,600 req) | 93.8% | 53.0% vs. 55.7% (300 q) | 82.3% |
| **`d3:nano`** | 55.5% vs. 56.7% (3,240 req) | 96.5% | 64.0% vs. 64.3% (600 q) | 84.3% |
| **`d3:mini`** | 62.8% vs. 63.8% (1,600 req) | 97.0% | 69.2% vs. 71.7% (600 q) | 89.8% |
| **`d3:lite`** | 60.5% vs. 61.2% (6,824 q) | 90.5% | 61.7% vs. 60.2% (600 q) | 84.5% |
| **`d3:flash`** | 67.4% vs. 67.8% (1,600 req) | 97.0% | 72.7% vs. 75.0% (300 q) | 90.0% |
| **`d3:turbo`** | 77.2% vs. 76.1% (782 req) | 98.9% | 79.0% vs. 81.0% (600 q) | 88.8% |
| **`d3:ultra`** | 95.1% vs. 94.8% (100 rows)* | 99.0% | 77.8% vs. 80.7% (600 q) | 85.7% |

> `*` `d3:ultra` text score is a 100-row regression subset of the Decision Index sample.

---

## 🖼️ Image, Video, Box & Track Details

### `d3:turbo` & `d3:ultra`

| **Task** | **`d3:turbo` vs. BF16** | **`d3:turbo` Time** | **`d3:ultra` vs. BF16** | **`d3:ultra` Time** |
|---|---|---:|---|---:|
| Image questions (31 req, 60 ans) | 93.3% top-1 | 7.6 s (1,024×768) / 15.3 s (2,000×1,500) | 93.3% top-1 | 1–16 s (med 4.1 s) |
| Video questions (11 req, 45 ans) | 100% top-1 | 4–27 s (med 18 s) | 97.8% top-1 | 4–27 s (med 18 s) |
| Box at video moment (22 boxes) | IoU 0.77 | 7–41 s (med 22 s) | IoU 0.77 | 7–41 s (med 10 s) |
| Track (120 moments) | IoU 0.84, 99% `visible` | 7–103 s (med 14 s) | IoU 0.83, 100% `visible` | 7–103 s (med 11 s) |
| Box on images (99 boxes) | IoU 0.91 | 3–20 s (med 11 s) | IoU 0.86 | 3–20 s (med 11 s) |
| `assets` (15 req) | 100% top-1, IoU 0.98 | 11–114 s (med 28 s) | 100% top-1, IoU 0.95 | 11–113 s (med 28 s) |

> Video limits: max 60 s clip, 256 video moments, 16,384 video tokens. Encoded videos require system FFmpeg shared libraries; frame lists work without them.

### `d3:edge`, `d3:nano`, `d3:mini`, `d3:lite`, `d3:flash` Images (HTTP)

| **Model** | **1 image (1,024×768)** | **2 images** | **1 image (2,000×1,500)** | **8 questions, 1 image** |
|---|---:|---:|---:|---:|
| **`d3:edge`** | 0.50 s | 0.93 s | 1.2 s | 1.5 s |
| **`d3:nano`** | 1.3 s | 2.4 s | 3.0 s | 5.0 s |
| **`d3:mini`** | 2.1 s | 3.8 s | 4.4 s | 10.8 s |
| **`d3:lite`** | 0.66 s (640×480) | — | 1.65 s (1.6 MP) | 6.4 s (1.6 MP) |
| **`d3:flash`** | 3.3 s | 5.2 s | 7.0 s | 18.3 s |

> Images larger than 1.6 MP are downscaled to 1.6 MP. All questions in a request share a single image encoding. PNG, JPEG, and WebP data URLs are accepted.
