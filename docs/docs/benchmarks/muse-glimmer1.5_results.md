---
layout: docs
title: Muse Glimmer
parent: Benchmarks
nav_order: 30
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:**
> - Muse Glimmer 1.5 is supported from FastFlowLM v1.0.17, the version these numbers were measured on (`flm bench`, mean of 3 runs, idle machine), except the v1.0.18 prefill row (the same prefill as `muse-glimmer1.5-dflash2:30b`); prefill speed is prompt tokens divided by time to first token; the "2k" prompt is 2,090 tokens.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.
> - Muse Glimmer 1.5 is a dense 30B vision-language model (52 layers, Q4_K quantization-aware weights); it always reasons before it answers, and `reasoning_effort` sets how long.
> - `muse-glimmer1.5-dflash2:30b` (v1.0.17) decodes Muse Glimmer 1.5 with a DFlash 2 draft, 2.5× faster on average and up to 4.1× on math: see [DFlash 2 draft](#-dflash-2-draft-muse-glimmer15-dflash230b-against-muse-glimmer1530b-tps-greedy-decode) below.

---

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo) with 128 GB DRAM, Linux. The model needs about 30 GB of memory at the default 32k context, so use a system with 64 GB or more.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Muse Glimmer 1.5**  | XDNA2    | 3.56 | 3.53 | 3.52 | 3.48 | 3.43 | 3.32 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Muse Glimmer 1.5 (v1.0.18)**  | XDNA2    | 462 | 512 | 589 | 559 | 539 | 495 |
| Muse Glimmer 1.5 (Before, v1.0.17)  | XDNA2    | 303 | 347 | 419 | 398 | 382 | 351 |

---

### 🖼️ Image and Video

| **Input** | **Tokens** | **Added time to the first token** |
|---|---:|---:|
| Image 448×448 | 256 | 0.52 s |
| Image 896×896 or larger (capped) | 1,024 | 3.95 s |
| Video, a 10.8 s clip (2 fps: 20 frames) | 1,080 | 10.2 s |

> The time each one adds to a one-sentence question (about 160 tokens, 1.34 s to the first token on its own): the vision tower (about 1.6 s for a 1,024-token image) plus prefilling the picture's tokens.

---

### 🎯 Accuracy

Next-token distribution of `muse-glimmer1.5:30b` on the NPU against the BF16 model (teacher-forced, top-20 logprobs, 3,652 positions over 8 task families): mean KL divergence 0.0238 (lower is better), same top token at 95.1% of the positions.

| Task family | Positions | KL vs BF16 | Top-1 match |
|---|---:|---:|---:|
| sweep | 512 | 0.0482 | 92.8% |
| chat | 325 | 0.0189 | 94.8% |
| reason | 1,612 | 0.0150 | 96.1% |
| code | 384 | 0.0218 | 96.4% |
| tools | 87 | 0.0179 | 95.4% |
| long | 192 | 0.0359 | 93.2% |
| vision | 320 | 0.0350 | 95.3% |
| multi | 220 | 0.0179 | 92.7% |
| **all** | **3,652** | **0.0238** | **95.1%** |

The quantization-aware Q4_K weights alone (on the CPU) are at KL 0.0218 and top-1 95.3% against BF16, so the NPU adds KL 0.0020.

---

### 🚀 DFlash 2 draft: `muse-glimmer1.5-dflash2:30b` against `muse-glimmer1.5:30b` (TPS, greedy, decode)

Same machine, FLM v1.0.17, NPU power mode Performance. `muse-glimmer1.5-dflash2:30b` is Muse Glimmer 1.5 decoded with Meta's [DFlash 2 draft](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant): the draft proposes 7 tokens per step and the NPU checks them in one 8-row pass (about 3.2 tokens per step on average here). Decoding speed is **prompt-dependent**: predictable text gains the most.

| **Group** | **Prompts** | **`muse-glimmer1.5:30b`** | **`muse-glimmer1.5-dflash2:30b`** | **Speed-up** |
|-----------|------------:|--------------------------:|----------------------------------:|-------------:|
| Math | 12 | 3.5 | 14.4 | 4.14× |
| Tool calls | 8 | 3.5 | 13.1 | 3.78× |
| Math (thinking on) | 8 | 3.5 | 13.0 | 3.75× |
| Extraction / structured output | 12 | 3.5 | 11.2 | 3.20× |
| Code | 12 | 3.5 | 9.8 | 2.82× |
| Code (thinking on) | 6 | 3.5 | 9.2 | 2.64× |
| Long documents (2-3.5k tokens) | 8 | 3.4 | 8.1 | 2.37× |
| Chat | 12 | 3.5 | 8.1 | 2.31× |
| Chat (thinking on) | 6 | 3.5 | 7.8 | 2.23× |
| Creative writing | 10 | 3.5 | 6.1 | 1.76× |
| Chinese / Japanese / Korean | 10 | 3.5 | 5.5 | 1.57× |
| **All 104 (total tokens / total time)** | **104** | **3.48** | **8.72** | **2.50×** |

> - At most 256 to 384 new tokens per prompt (by group), `temperature 0`, `top_k 1`, no penalties, `reasoning_effort` low (the "thinking on" groups: the default); both tags on the same machine, one after the other. Time to the first token is the same for both tags (within 2%).
> - When a reply turns out to be unpredictable (too few tokens per step after 8 steps), the tag decodes the rest of it one token at a time; no reply of this mix came to that (the slowest gained 1.43×).
> - Long context gains less, but the tag stays ahead: a step checks its 8 positions against the whole context, and the draft sees only the last 2,048 tokens. Summarizing a long novel excerpt and listing its characters (at most 512 new tokens), the tag decodes 1.9× and 2.4× as fast as `muse-glimmer1.5:30b` (3.4 tokens/s) with 7k tokens of context, 1.6× and 2.3× at 14k and 1.5× and 2.1× at 25k (3.3 tokens/s); time to the first token is the same.
> - Accuracy is the same as `muse-glimmer1.5:30b`: against the BF16 model (teacher-forced, top-20 logprobs, 3,579 positions over the same 8 task families, every position from the 8-row check) mean KL divergence 0.0244 and the same top token at 95.0% of the positions (`muse-glimmer1.5:30b`: 0.0238 and 95.1%). The 8-row check rounds slightly differently from decoding one token at a time, so greedy replies can part at near-ties.
