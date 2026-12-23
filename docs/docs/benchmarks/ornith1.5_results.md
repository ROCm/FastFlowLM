---
layout: docs
title: Ornith
parent: Benchmarks
nav_order: 30
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:**
> - Ornith-1.5 is supported from FastFlowLM v1.0.17 (decode and DFlash measured on v1.0.17, `flm bench`, mean of 3 runs, idle machine; prefill updated on v1.0.18); prefill speed is prompt tokens divided by time to first token.
> - Under FLM's default NPU power mode (Performance)
> - Newer versions may deliver improved performance.
> - Ornith-1.5-9B runs on the Qwen3.5-9B NPU kernels, so its speed matches `qwen3.5:9b`. The prefill row was measured with `qwen3.5:9b` on FLM v1.0.18 (mean of 2 runs); the image time was measured on FLM v1.0.17.

---

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point) with 64 GB DRAM, Linux.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Ornith-1.5-9B**  | XDNA2    | 10.0 | 9.9 | 9.7 | 9.2 | 8.4 | 7.2 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Ornith-1.5-9B**  | XDNA2    | 2000 | 2089 | 2086 | 2037 | 1988 | 1774 |

An image prompt (a 720 px photo, 676 prompt tokens) gets its first token after 1.5 s.

---

### 🚀 DFlash draft: `ornith1.5-dflash:9b` against `ornith1.5:9b` (TPS, greedy, decode)

The same test system, Linux, FLM v1.0.17. `ornith1.5-dflash:9b` is Ornith-1.5-9B decoded with Ornith AI's [DFlash draft](https://huggingface.co/ornith-ai/Ornith-1.5-9B-DFlash): the draft proposes 7 tokens per step and the NPU checks them in one 8-row pass (about 2.9 tokens per step on average here). Decoding speed is **prompt-dependent**: predictable text gains the most.

| **Group** | **Prompts** | **`ornith1.5:9b`** | **`ornith1.5-dflash:9b`** | **Speed-up** |
|-----------|------------:|-------------------:|--------------------------:|-------------:|
| Tool calls | 6 | 10.4 | 35.8 | 3.43× |
| Extraction / structured output | 6 | 10.5 | 34.9 | 3.32× |
| Math | 8 | 10.6 | 33.1 | 3.13× |
| Math (thinking on) | 6 | 10.7 | 32.3 | 3.02× |
| Code | 8 | 10.6 | 26.4 | 2.49× |
| Code (thinking on) | 6 | 10.7 | 23.3 | 2.18× |
| Chat | 8 | 10.6 | 18.6 | 1.75× |
| Chat (thinking on) | 6 | 10.7 | 17.9 | 1.68× |
| Long documents (2-6k tokens) | 6 | 10.1 | 12.6 | 1.25× |
| Creative writing | 6 | 10.6 | 13.0 | 1.22× |
| Chinese / Japanese / Korean | 6 | 10.6 | 11.4 | 1.07× |
| **All 72 (total tokens / total time)** | **72** | **10.6** | **19.3** | **1.82×** |

> - At most 256 to 384 new tokens per prompt (by group), `temperature 0`, `top_k 1`, no penalties; both tags on the same machine, one after the other.
> - A step costs about 140 ms here (the 8-row check 111 ms, the draft 24 ms), against 94 ms for one token of `ornith1.5:9b`, so a step pays off from about 1.5 tokens.
> - When a reply turns out to be unpredictable (fewer than about 1.5 tokens per step after 8 steps), the tag decodes it one token at a time, which keeps CJK text close to `ornith1.5:9b`.
> - With the model's default sampler (no `temperature` / `top_k` in the request) the tag averages 18.4 tokens/s over the 72 prompts, 1.73× `ornith1.5:9b` (10.6); sampling accepts a few fewer drafts than greedy decoding.
> - Teacher-forced on the FLM accuracy set, against the BF16 model the tag scores mean KL 0.052 and top-1 94.4% (`ornith1.5:9b`: 0.054, 94.3%); against `ornith1.5:9b` itself mean KL 0.003, top-1 99.3%. With `FLM_DISABLE_SPECULATION=1` the output is bit for bit that of `ornith1.5:9b`.

---

### 🎯 Accuracy

Next-token distribution of `ornith1.5:9b` on the NPU against the BF16 model (teacher-forced, top-20 logprobs, 3,751 positions over 8 task families): mean KL divergence 0.0540 (lower is better), same top token at 94.3% of the positions.

| Task family | Positions | KL vs BF16 | Top-1 match |
|---|---:|---:|---:|
| sweep | 446 | 0.0855 | 86.5% |
| chat | 177 | 0.0386 | 94.4% |
| reason | 1,846 | 0.0247 | 96.9% |
| code | 323 | 0.0368 | 94.4% |
| tools | 191 | 0.2177 | 93.7% |
| long | 192 | 0.0709 | 92.7% |
| vision | 320 | 0.0757 | 94.7% |
| multi | 256 | 0.0812 | 90.2% |
| **all** | **3,751** | **0.0540** | **94.3%** |

The quantized weights alone (Q4_K with the bartowski importance matrix, on the CPU) are at KL 0.0477 and top-1 94.7% against BF16; against that quantized model the NPU is at KL 0.0336 and top-1 94.6%.
