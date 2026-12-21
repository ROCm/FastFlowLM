---
layout: docs
title: Qwen 3.5
parent: Benchmarks
nav_order: 9
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Qwen 3.5 on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on FastFlowLM v0.9.38.  
> - Qwen3.5-4B prefill, decoding and image input are faster from v1.0.15: see [Test System 2](#test-system-2-qwen35-4b-from-v1015) below.  
> - Coming in v1.0.17: Qwen3.5-4B prefill (`qwen3.5:4b` and `qwen3.5-dflash2:4b`) is a further 1.5× to 2.2× faster, and `qwen3.5-dflash2:4b` decodes faster too: see [v1.0.17](#coming-in-v1017-faster-prefill) below.  
> - Coming in v1.0.17: Qwen3.5-9B prefill (`qwen3.5:9b`, `qwen3.5-dflash2:9b`) is about 3.5× faster: see [v1.0.17, Qwen3.5-9B](#coming-in-v1017-faster-qwen35-9b-prefill) below.  
> - `qwen3.5-dflash2:4b` (v1.0.15) decodes Qwen3.5-4B with a DFlash 2 draft, 1.37× faster on average and up to 2.5× on math: see [DFlash 2 draft](#-dflash-2-draft-qwen35-dflash24b-against-qwen354b-tps-greedy-decode) below.  
> - `qwen3.5-dflash2:9b` (v1.0.17) decodes Qwen3.5-9B with a DFlash 2 draft, 2.0× faster on average and up to 3.3× on math: see [DFlash 2 draft](#-dflash-2-draft-qwen35-dflash29b-against-qwen359b-tps-greedy-decode) below. From v1.0.17 `qwen3.5:9b` itself decodes about 9% faster (a 4-bit output projection).  
> - Under FLM's default NPU power mode (Performance)    
> - Newer versions may deliver improved performance.
> - Fine-tuned models show performance comparable to their base models.   

---

### **Test System 1:** 

AMD Ryzen™ AI 7 350 (Kraken Point) with 32 GB DRAM; performance is comparable to other Kraken Point systems.

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/qwen35_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/qwen35_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen3.5-0.8B**    | XDNA2    | 44.83 | 43.84 | 40.3 | 36.5 | 30.21 | 22.8| 
| **Qwen3.5-2B**    | XDNA2    | 28.92 | 28.33 | 27.18 | 25.34 | 22.3 | 17.98| 
| **Qwen3.5-4B**    | XDNA2    | 15.9 | 15.6 | 15.02 | 14.03 | 12.35 | 9.98| 
| **Qwen3.5-9B**    | XDNA2    | 9.9 | 9.8 | 9.56 | 9.15 | 8.41 | 7.24| 

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen3.5-0.8B**    | XDNA2    | 851.21 | 1285.09 | 1744.47 | 2007.97 | 2084.64 | 1912.63|
| **Qwen3.5-2B**    | XDNA2    | 625.99 | 929.93 | 1198.04 | 1367.84 | 1443.05 | 1381.91|
| **Qwen3.5-4B**    | XDNA2    | 322.37 | 445.63 | 543.15 | 599.95 | 616.35 | 571.6|
| **Qwen3.5-9B**    | XDNA2    | 248.76 | 328.1 | 391.6 | 420.5 | 436.25 | 416.65|

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) for Qwen3.5-4B on NPU (FastFlowLM) with different image resolutions.

**Mid Resolution Images:**

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 
|--------------|-----------|----------------:|------------------:|
| Qwen3.5-0.8B  | XDNA2 |            1.3 |               2.6 |
| Qwen3.5-2B  | XDNA2 |            2.1 |               4.6 |
| Qwen3.5-4B  | XDNA2 |            3.4 |               6.8 |
| Qwen3.5-9B  | XDNA2 |            4.4 |               9.4 |

**High Resolution Images:**

| Model        | HW  | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|---------------:|---------------:|
| Qwen3.5-0.8B  | XDNA2 |            5.0 |               13.3 |
| Qwen3.5-2B  | XDNA2 |           9.1 |             29.1 |
| Qwen3.5-4B  | XDNA2 |           12.6 |             36.1 |
| Qwen3.5-9B  | XDNA2 |           16.2 |             47.3 |

> This test uses a short prompt: “Describe this image.”

---

### **Test System 2: Qwen3.5-4B from v1.0.15**

AMD Ryzen™ AI MAX+ 395 (Strix Halo) with 64 GB of system memory, Linux, FLM's default NPU power mode (Performance). Before is the v1.0.14 release package; both columns were measured on this machine, in the same run, in the same way.

From v1.0.15, Qwen3.5-4B runs its prefill matrix multiplications on the bfp16 NPU kernel (up/gate and GLU in one dispatch), the gated delta rule in chunks, and the short convolution, delta rule and attention inside the matrix-multiplication hardware context (control-packet switches instead of context switches). The vision tower runs its attention and patch embedding the same way. The prefill and vision-tower matrix multiplications keep each output block's running sum in bf16 between k slices (the multiply-accumulate itself stays fp32), which gives them up to about twice the throughput (up to ~30 TOPS on the prefill projections). Decoding uses a 4-bit (q4_k) output projection (about half the bytes of the 8-bit one), runs it inside the decoder layers' hardware context, and overlaps the layer weight transfers.

**Decoding Speed (TPS, starting @ different context lengths)**

| **Qwen3.5-4B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| Before (v1.0.14) | 15.17 | 14.91 | 14.35 | 13.37 | 11.79 | 9.56 |
| v1.0.15 | 18.81 | 18.38 | 17.59 | 16.12 | 13.93 | 10.89 |
| Speed-up | 1.24× | 1.23× | 1.23× | 1.21× | 1.18× | 1.14× |

**Prefill Speed (TPS, with different prompt lengths)**

| **Qwen3.5-4B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| Before (v1.0.14) | 541.81 | 596.31 | 632.61 | 638.93 | 625.82 | 568.74 |
| v1.0.15 | 1547.27 | 1582.53 | 1533.24 | 1455.11 | 1325.98 | 1066.61 |
| Speed-up | 2.86× | 2.65× | 2.42× | 2.28× | 2.12× | 1.88× |

A 1k-token prompt now answers in 0.65 s instead of 1.82 s.

**Prefill TTFT with Image Input (Seconds)**

| **Qwen3.5-4B** | 720p (1280×720) | 1080p (1920×1080) | 2K (2560×1440) | 4K (3840×2160) |
|----------------|----------------:|------------------:|---------------:|---------------:|
| Before (v1.0.14) | 3.4 | 7.0 | 12.7 | 37.0 |
| v1.0.15 | 1.7 | 3.9 | 8.1 | 27.8 |
| Speed-up | 1.94× | 1.80× | 1.57× | 1.33× |

> - Decoding and prefill: `flm bench qwen3.5:4b -c 32768`, mean of 3 runs.
> - Images: one photo cropped to 16:9 and scaled to each resolution (JPEG), the prompt “Describe this image.”, `flm serve -r 0` (no pre-resize), prefix cache off; streamed time to the first token, median of 5 runs after a warm-up.
> - The answers do not change beyond quantization noise: top-100 KL divergence against v1.0.14 over 35 prompts (text, multi-turn chat, images), mean 0.018; the bf16 running sums alone add mean 0.0016 against the build before them.

#### Coming in v1.0.17: faster prefill

Same machine and method as above. Before is the v1.0.16 Qwen3.5-4B engine. Prefill runs more of its work on the NPU and overlaps it: the short convolution and the gated norm are fused into the gated delta rule window, attention runs in bfp16 chunks, the MLP matrix multiplications overlap the weight dequantization with the multiply, and the next layer's work starts while the current one finishes. Decoding speed is unchanged.

**Prefill Speed (TPS, with different prompt lengths)**

| **Qwen3.5-4B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| v1.0.16 | 1542.85 | 1594.60 | 1548.03 | 1454.05 | 1315.18 | 1065.99 |
| v1.0.17 | 2267.51 | 2381.80 | 2443.81 | 2405.35 | 2597.41 | 2339.41 |
| Speed-up | 1.47× | 1.49× | 1.58× | 1.65× | 1.97× | 2.19× |

**Time to First Token (Seconds)**

| **Qwen3.5-4B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| v1.0.16 | 0.65 | 1.24 | 2.52 | 5.35 | 11.80 | 29.09 |
| v1.0.17 | 0.45 | 0.83 | 1.61 | 3.24 | 5.99 | 13.28 |

> - `flm bench qwen3.5:4b -c 32768`, mean of 3 runs, both builds in the same session.
> - `qwen3.5-dflash2:4b` uses the same prefill, and its verify step (the NPU pass that checks the draft's tokens) is faster as well: greedy GSM8K decoding goes from 43.4 to 48.4 tokens/s on this machine.
> - The answers do not change beyond near-ties: KL divergence against v1.0.16 over 39 prompts (text, code, tool calls, long documents, images, multi-turn chat), mean 0.0013, top-1 token match 99.3%.

---

#### Coming in v1.0.17: faster Qwen3.5-9B prefill

AMD Ryzen™ AI 9 HX 370 (Strix Point), Linux, NPU power mode Performance. Before is the Qwen3.5-9B prefill just before this change. Qwen3.5-9B now runs its prompt on the same NPU path as Qwen3.5-4B (bfp16 matrix multiplications with bf16 running sums, chunked gated delta rule, short convolution and attention inside the matrix-multiplication hardware context, plus overlapped host/NPU pipelining and buffer/instruction reuse across prompt lengths). Decoding speed is unchanged.

**Prefill Speed (TPS, with different prompt lengths)**

| **Qwen3.5-9B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| Before | 401 | 425 | 440 | 443 | 450 | 419 |
| v1.0.17 | 1758 | 1815 | 1816 | 1779 | 1737 | 1569 |
| Speed-up | 4.4× | 4.3× | 4.1× | 4.0× | 3.9× | 3.7× |

**Time to First Token (Seconds)**

| **Qwen3.5-9B** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|----------------|--------:|--------:|--------:|--------:|---------:|---------:|
| Before | 2.45 | 4.59 | 8.83 | 17.5 | 34.4 | 74.0 |
| v1.0.17 | 0.56 | 1.08 | 2.15 | 4.37 | 8.93 | 19.8 |

> - `flm bench qwen3.5:9b -c 32768`, mean of 2 runs, both builds on the same machine.
> - An image prompt (a 720 px photo, 676 prompt tokens) gets its first token after 1.5 s (before: 3.3 s).
> - `qwen3.5-dflash2:9b`, `ornith1.5:9b` and `ornith1.5-dflash:9b` use the same prefill.
> - The answers do not change beyond quantization noise: teacher-forced against the BF16 model over 55 prompts (text, code, tool calls, long documents, images, multi-turn chat), mean KL divergence 0.021 (before: 0.026), same top-1 token 96.2% of the time (before: 95.7%).

---

### 🚀 DFlash 2 draft: `qwen3.5-dflash2:4b` against `qwen3.5:4b` (TPS, greedy, decode)

Same machine as Test System 2, FLM v1.0.15, NPU power mode Performance. `qwen3.5-dflash2:4b` is Qwen3.5-4B decoded with the [DFlash 2 draft](https://huggingface.co/vllm/Qwen3.5-4B-DFlash2): the draft proposes 7 tokens per step and the NPU checks them in one 8-row pass (about 4 tokens per step on average here). Decoding speed is **prompt-dependent**: predictable text gains the most.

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
> - Long context gains less. A step checks its 8 positions against the whole context, which costs more per token of context than decoding one token (about 0.21 s per step at 8k tokens of context, against 0.10 s per token), so the bar rises with the context: about 1.6 tokens per step at 2k, 2.0 at 8k and 2.5 at 16k. On predictable replies expect about 1.9x of `qwen3.5:9b` at 2k tokens of context, 1.6x to 1.8x at 4k and 1.2x at 8k. Past about 16k tokens of context the tag decodes one token at a time, at the speed of `qwen3.5:9b`.
> - The answers do not change beyond near-ties: over 55 prompts (text, code, tool calls, long documents, images, multi-turn chat) the mean top-20 KL divergence from `qwen3.5:9b` is 0.0007 (same top-1 token 99.5% of the time); against the BF16 model it scores 0.027 (same top-1 token 95.6% of the time), `qwen3.5:9b` 0.024 (96.1%). With `FLM_DISABLE_SPECULATION=1` the output is bit for bit that of `qwen3.5:9b`.
