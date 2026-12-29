---
layout: docs
title: Qwen 3.5
parent: Benchmarks
nav_order: 9
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Qwen 3.5 on NPU with FastFlowLM (FLM).

> **Note:**
> - Results reflect the latest measured FastFlowLM performance for each model (`Qwen3.5-0.8B` from v0.9.38; `Qwen3.5-4B` updated through v1.0.17; `Qwen3.5-2B` and `Qwen3.5-9B` updated through v1.0.18).
> - Under FLM's default NPU power mode (Performance).
> - Newer versions may deliver improved performance.
> - Fine-tuned models show performance comparable to their base models.

---

### **Test Systems**

- **Qwen3.5-0.8B** (FLM v0.9.38): AMD Ryzen™ AI 7 350 (Kraken Point) with 32 GB DRAM; performance is comparable to other Kraken Point systems.
- **Qwen3.5-2B** (FLM v1.0.18), **Qwen3.5-4B, `qwen3.5-dflash2:4b`, `qwen3.5-dflash2:9b`** (FLM v1.0.15–v1.0.17): AMD Ryzen™ AI MAX+ 395 (Strix Halo) with 64 GB DRAM, Linux (multi-resolution image table for `Qwen3.5-2B` from FLM v0.9.38 on Kraken Point).
- **Qwen3.5-9B** (FLM v1.0.18): AMD Ryzen™ AI 9 HX 370 (Strix Point), Linux (multi-resolution image table from FLM v0.9.38 on Kraken Point).

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW** | **FLM**  | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------|----------|-------:|-------:|-------:|-------:|--------:|--------:|
| **Qwen3.5-0.8B** | XDNA2  | v0.9.38  | 44.83  | 43.84  | 40.3   | 36.5   | 30.21   | 22.8    |
| **Qwen3.5-2B**   | XDNA2  | v1.0.18  | 29.24  | 28.87  | 27.84  | 26.37  | 23.85   | 19.91   |
| **Qwen3.5-4B**   | XDNA2  | v1.0.15+ | 18.81  | 18.38  | 17.59  | 16.12  | 13.93   | 10.89   |
| **Qwen3.5-9B**   | XDNA2  | v1.0.18  | 10.00  | 9.88   | 9.64   | 9.19   | 8.43    | 7.23    |

> `flm bench <tag> -c 32768` (`qwen3.5:2b` and `qwen3.5:9b`: mean of 2 runs; `qwen3.5:4b`: mean of 3 runs, unchanged in v1.0.17). `qwen3.5:2b` keeps its 8-bit (`q8_0`) output projection; `qwen3.5:4b` (from v1.0.15) and `qwen3.5:9b` (from v1.0.17) use a 4-bit (`q4_k`) output projection.

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW** | **FLM** |  **1k** |  **2k** |  **4k** |  **8k** | **16k** | **32k** |
|------------------|--------|---------|--------:|--------:|--------:|--------:|--------:|--------:|
| **Qwen3.5-0.8B** | XDNA2  | v0.9.38 |  851.21 | 1285.09 | 1744.47 | 2007.97 | 2084.64 | 1912.63 |
| **Qwen3.5-2B**   | XDNA2  | v1.0.18 | 7405.76 | 9130.03 | 9654.39 | 9351.72 | 8537.77 | 7122.84 |
| **Qwen3.5-4B**   | XDNA2  | v1.0.17 | 2267.51 | 2381.80 | 2443.81 | 2405.35 | 2597.41 | 2339.41 |
| **Qwen3.5-9B**   | XDNA2  | v1.0.18 | 2000.13 | 2089.25 | 2085.62 | 2036.98 | 1987.87 | 1774.38 |

> - `flm bench <tag> -c 32768` (`qwen3.5:2b` and `qwen3.5:9b`: mean of 2 runs; `qwen3.5:4b`: mean of 3 runs).
> - Corresponding TTFT at 1k / 2k / 4k / 8k / 16k / 32k: `qwen3.5:2b` 0.14 / 0.22 / 0.41 / 0.84 / 1.83 / 4.39 s; `qwen3.5:4b` 0.45 / 0.83 / 1.61 / 3.24 / 5.99 / 13.28 s; `qwen3.5:9b` 0.50 / 0.94 / 1.87 / 3.82 / 7.81 / 17.5 s.
> - `qwen3.5:9b` on FLM v1.0.17 (Strix Point, mean of 2 runs): 1434 / 1544 / 1566 / 1563 / 1616 / 1510 tokens/s at 1k–32k, TTFT 0.70 / 1.28 / 2.50 / 4.98 / 9.61 / 20.6 s; v1.0.18 is about 1.35× faster at 2k.
> - `qwen3.5-dflash2:4b` uses the same prefill as `qwen3.5:4b`; `qwen3.5-dflash2:9b`, `ornith1.5:9b`, and `ornith1.5-dflash:9b` use the same prefill as `qwen3.5:9b`.
> - Teacher-forced against the BF16 model over 39 prompts (1,283 positions across 8 task families: sweep, chat, reasoning, code, tool calls, long context, vision, multi-turn), `qwen3.5:2b` scores mean KL divergence 0.056 (top-1 token match 91.1%).
> - Teacher-forced against the BF16 model over 55 prompts (text, code, tool calls, long documents, images, multi-turn chat), `qwen3.5:9b` scores mean KL divergence 0.021 (top-1 token match 96.2%).

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) on NPU (FastFlowLM) with different image resolutions.

| **Model**        | **HW** | **FLM**  | **720p (1280×720)** | **1080p (1920×1080)** | **2K (2560×1440)** | **4K (3840×2160)** |
|------------------|--------|----------|--------------------:|----------------------:|-------------------:|-------------------:|
| **Qwen3.5-0.8B** | XDNA2  | v0.9.38  | 1.3                 | 2.6                   | 5.0                | 13.3               |
| **Qwen3.5-2B**   | XDNA2  | v0.9.38  | 2.1                 | 4.6                   | 9.1                | 29.1               |
| **Qwen3.5-4B**   | XDNA2  | v1.0.15+ | 1.7                 | 3.9                   | 8.1                | 27.8               |
| **Qwen3.5-9B**   | XDNA2  | v0.9.38  | 4.4                 | 9.4                   | 16.2               | 47.3               |

> - Prompt: “Describe this image.” (`qwen3.5:4b`: 16:9 JPEG scaled to each resolution, `flm serve -r 0`, prefix cache off, streamed TTFT, median of 5 runs after warm-up).
> - On FLM v1.0.17 (Strix Point), `qwen3.5:9b` reaches first token in **1.5 s** on a 720 px photo (676 prompt tokens).

---

### 🚀 DFlash 2 draft: `qwen3.5-dflash2:4b` against `qwen3.5:4b` (TPS, greedy, decode)

AMD Ryzen™ AI MAX+ 395 (Strix Halo), Linux, FLM v1.0.15, NPU power mode Performance. `qwen3.5-dflash2:4b` is Qwen3.5-4B decoded with the [DFlash 2 draft](https://huggingface.co/vllm/Qwen3.5-4B-DFlash2): the draft proposes 7 tokens per step and the NPU checks them in one 8-row pass (about 4 tokens per step on average here). Decoding speed is **prompt-dependent**: predictable text gains the most.

| **Group** | **Prompts** | **`qwen3.5:4b`** | **`qwen3.5-dflash2:4b`** | **Speed-up** |
|-----------|------------:|-----------------:|-------------------------:|-------------:|
| Math | 16 | 20.2 | 51.1 | 2.53× |
| Tool calls | 8 | 20.2 | 42.8 | 2.12× |
| Reasoning (thinking on) | 6 | 20.2 | 36.9 | 1.83× |
| Code | 16 | 20.2 | 32.9 | 1.63× |
| Chat | 14 | 20.2 | 24.1 | 1.19× |
| Long documents | 7 | 19.0 | 21.8 | 1.14× |
| Long code | 3 | 19.1 | 21.1 | 1.10× |
| Translation | 10 | 20.2 | 21.1 | 1.04× |
| Chinese / Japanese / Korean | 10 | 20.2 | 19.8 | 0.98× |
| Creative writing | 14 | 20.2 | 19.6 | 0.97× |
| **All 104 (total tokens / total time)** | **104** | **20.1** | **27.6** | **1.37×** |

> - Up to 256 new tokens per prompt, `temperature 0`, `top_k 1`, no penalties; both tags in the same run.
> - From v1.0.17, the 8-row verify step is faster as well (greedy GSM8K decoding rises from 43.4 to 48.4 tokens/s on this machine).
> - When a reply turns out to be unpredictable (fewer than 2 tokens per step after 8 steps), the tag decodes it one token at a time, which keeps open writing and CJK text within about 3% of `qwen3.5:4b`.
> - The prompts here are short (up to 3k tokens). A step costs more as the context grows, so the gain shrinks with it and the 2-token bar rises (2.7 at 8k tokens of context): from 8k to 16k expect about 0.93× to 1.2×. Past about 16k tokens of context the tag decodes one token at a time, at the speed of `qwen3.5:4b`.
> - The answers do not change beyond near-ties: top-100 KL divergence of the checked rows against one-token decoding, mean 0.0016. With `FLM_DISABLE_SPECULATION=1` the output is bit for bit that of `qwen3.5:4b`.

---

### 🚀 DFlash 2 draft: `qwen3.5-dflash2:9b` against `qwen3.5:9b` (TPS, greedy, decode)

AMD Ryzen™ AI MAX+ 395 (Strix Halo), Linux, FLM v1.0.17, NPU power mode Performance. `qwen3.5-dflash2:9b` is Qwen3.5-9B decoded with SpaceB Lab's [DFlash 2 draft](https://huggingface.co/SpaceB-Lab/Qwen3.5-9B-DFlash2): the draft proposes 7 tokens per step and the NPU checks them in one 8-row pass (about 3.2 tokens per step on average here). Decoding speed is **prompt-dependent**: predictable text gains the most.

| **Group** | **Prompts** | **`qwen3.5:9b`** | **`qwen3.5-dflash2:9b`** | **Speed-up** |
|-----------|------------:|-----------------:|-------------------------:|-------------:|
| Math | 12 | 10.7 | 35.5 | 3.32× |
| Math (thinking on) | 8 | 10.7 | 32.8 | 3.06× |
| Code (thinking on) | 6 | 10.7 | 32.4 | 3.02× |
| Extraction / structured output | 12 | 10.5 | 27.8 | 2.64× |
| Code | 12 | 10.7 | 26.0 | 2.43× |
| Chat (thinking on) | 6 | 10.7 | 23.6 | 2.20× |
| Chat | 12 | 10.7 | 20.7 | 1.94× |
| Long documents (2-4k tokens) | 8 | 10.4 | 15.6 | 1.51× |
| Creative writing | 10 | 10.7 | 16.0 | 1.50× |
| Tool calls | 8 | 10.5 | 15.2 | 1.46× |
| Chinese / Japanese / Korean | 10 | 10.7 | 11.8 | 1.11× |
| **All 104 (total tokens / total time)** | **104** | **10.6** | **21.4** | **2.01×** |

> - At most 256 to 384 new tokens per prompt (by group), `temperature 0`, `top_k 1`, no penalties; both tags on the same machine, one after the other.
> - When a reply turns out to be unpredictable (fewer than about 1.5 tokens per step after 8 steps), the tag decodes it one token at a time, which keeps CJK text close to `qwen3.5:9b`.
> - Long context gains less. A step checks its 8 positions against the whole context, which costs more per token of context than decoding one token (about 0.21 s per step at 8k tokens of context, against 0.10 s per token), so the bar rises with the context: about 1.6 tokens per step at 2k, 2.0 at 8k and 2.5 at 16k. On predictable replies expect about 1.9× of `qwen3.5:9b` at 2k tokens of context, 1.6× to 1.8× at 4k and 1.2× at 8k. Past about 16k tokens of context the tag decodes one token at a time, at the speed of `qwen3.5:9b`.
> - The answers do not change beyond near-ties: over 55 prompts (text, code, tool calls, long documents, images, multi-turn chat) the mean top-20 KL divergence from `qwen3.5:9b` is 0.0007 (same top-1 token 99.5% of the time); against the BF16 model it scores 0.027 (same top-1 token 95.6% of the time), `qwen3.5:9b` 0.024 (96.1%). With `FLM_DISABLE_SPECULATION=1` the output is bit for bit that of `qwen3.5:9b`.
