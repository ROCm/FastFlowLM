---
layout: docs
title: Decision d1
parent: Benchmarks
nav_order: 20
---

## ⚡ Performance and Efficiency Benchmarks

Latest accuracy and latency results for Decision d1 (`d1:2b`, `d1-omni:2b`, `d1-omni:600m`, `d1:3b`) on NPU with FastFlowLM (FLM).

> **Note:**
> - Under FLM's default **Performance** NPU power mode (Linux XRT, median HTTP latency on an idle system).
> - **`d1:2b` & `d1-omni:2b`** latest text speedups measured on **v1.0.18** (Strix Point); full latency sweeps from **v1.0.16–v1.0.17** (Strix Halo, 128 GB).
> - **`d1-omni:600m`** (Strix Point) and **`d1:3b`** (Strix Halo, 128 GB) measured on **v1.0.17**.

---

## ⚡ `d1-omni:2b` & `d1:2b`

### v1.0.18 Text Speedup (Strix Point)

AMD Ryzen™ AI 9 HX 370 (Strix Point), Ubuntu 24.04, FLM **v1.0.18** (`Q4_0` linear layers by default; `D1_NO_Q4_0=1` keeps `bfp16`).

| **Workload** | **Input tokens** | **`d1-omni:2b`** | **`d1:2b`** | **% Roof (50 TOPS)** |
|---|---:|---:|---:|---:|
| 1 question, 1K text (HTTP) | 960 | 117 ms | 120 ms | 48–49% |
| 1 question, 2K text (engine / HTTP) | 2,040 | **204 ms** eng / **210 ms** HTTP | **210 ms** HTTP | **61.0% eng** / 59.0% HTTP |
| 5 questions, 2K text (HTTP) | 1,946 | 242 ms | 241 ms | 49% |
| 1 question, 4K text (HTTP) | 4,029 | 478 ms | 475 ms | 53% |

- **Memory:** ~1.1–1.3 GB (`d1-omni:2b`), ~1.0–1.1 GB (`d1:2b`).
- **Agreement vs. v1.0.17:** 17/18 (`d1-omni:2b`, 1 near-tie) and 16/16 (`d1:2b`).

### Accuracy vs. Upstream BF16 (Strix Halo; `d1:2b` v1.0.17, `d1-omni:2b` v1.0.16)

| **Model** | **Requests** | **Answers** | **Same answer** | **Ties excluded** |
|---|---|---:|---:|---:|
| **`d1:2b`** | Text only (111) | 264 | 96.2% | 97.2% |
| **`d1:2b`** | With pictures (24) | 106 | 96.2% | 97.1% |
| **`d1-omni:2b`** | Text only (111) | 264 | 98.5% | 99.6% |
| **`d1-omni:2b`** | Pictures, audio or speech (54) | 199 | 96.5% | 96.9% |
| **`d1-omni:2b`** | ↳ of which audio clips / spoken questions (27) | 84 | 100% | 100% |

### Full Context & Media Latency (Strix Halo; `d1:2b` v1.0.17, `d1-omni:2b` v1.0.16)

| **Request** | **Input tokens** | **`d1:2b`** | **`d1-omni:2b`** |
|---|---:|---:|---:|
| 1 question | 59 | 81 ms | 80 ms |
| 1 question | 121 | 82 ms | 81 ms |
| 5 questions | 1,199 | 225 ms | 225 ms |
| 5 questions | 2,107 | 374 ms | 373 ms |
| 16 questions | 2,692 | 457 ms | 458 ms |
| 5 questions | 5,844 | 0.99 s | 0.99 s |
| 5 questions | 11,315 | 2.18 s | 2.19 s |
| 1 question | 32,739 / 32,768 | 8.98 s | 8.99 s |
| 639×480 picture, 3 questions | 462 | 194 ms | 177 ms |
| 800×600 picture, 5 questions | 884 | 307 ms | 310 ms |
| 640×480 picture, 20 questions | 1,625 | 417 ms | 419 ms |
| 4 s audio clip, 3 questions | 152 | — | 110 ms |
| Speech WAV, 3 questions | 220 | — | 122 ms |
| 640×480 picture + speech, 6 questions | 644 | — | 276 ms |

---

## ⚡ `d1-omni:600m` (Strix Point, v1.0.17)

### Accuracy vs. Upstream FP32

| **Requests** | **Answers** | **Same answer** | **Mean KL** |
|---|---:|---:|---:|
| Text only (133) | 294 | 98.98% | 0.0025 |
| With pictures (54) | 106 | 100.00% | 0.0066 |
| With audio (48) | 99 | 97.98% | 0.0024 |

### Latency (Median HTTP)

| **Request** | **Positions / question** | **Latency** |
|---|---:|---:|
| 1 question, short text | 44 | 28 ms |
| 5 questions, short text | 107 | 51 ms |
| 1 question | 893 | 49 ms |
| 1 question | 1,817 | 85 ms |
| 5 questions | 1,823 | 393 ms |
| 1 question | 7,295 | 376 ms |
| 1 question | 15,875 | 1.19 s |
| 640×426 picture, 5 questions | 280 | 125 ms |
| 2560×1704 picture (tiled), 5 questions | 1,816 | 543 ms |
| 4 s clip, 3 questions | 82 | 98 ms |
| 30 s clip, 3 questions | 403 | 153 ms |

> Resident memory: 0.3 GB loaded, ~1.8 GB in use.

---

## ⚡ `d1:3b` (Strix Halo, 128 GB, v1.0.17)

### Accuracy vs. Upstream FP32

| **Requests** | **Answers** | **Same answer** | **Ties excluded** |
|---|---:|---:|---:|
| Text only (129) | 351 | 96.9% | 98.8% |
| With pictures (31) | 111 | 99.1% | 99.1% |

### Latency (Median HTTP)

| **Request** | **Input tokens** | **Latency** |
|---|---:|---:|
| 1 question | 57 | 121 ms |
| 4 questions | 238 | 128 ms |
| 5 questions | 1,138 | 339 ms |
| 5 questions | 2,038 | 472 ms |
| 16 questions | 2,751 | 711 ms |
| 5 questions | 5,738 | 1.66 s |
| 5 questions | 11,138 | 3.94 s |
| 1 question | 30,027 | 20.3 s |
| 640×480 picture, 3 questions | 321 | 358 ms |
| 800×600 picture, 5 questions | 372 | 351 ms |
| 640×480 picture, 20 questions | 744 | 557 ms |
| 1920×1080 picture, 3 questions | 854 | 730 ms |

> Resident memory: 4.5 GB loaded, up to 6.5 GB under load.
