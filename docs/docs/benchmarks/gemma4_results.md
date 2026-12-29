---
layout: docs
title: Gemma 4
parent: Benchmarks
nav_order: 4
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on FastFlowLM v1.0.4.
> - Under FLM's default NPU power mode (Performance)  
> - Newer versions may deliver improved performance.
> - Fine-tuned models show performance comparable to their base models. 

---

### **Test System 1:** 

AMD Ryzen™ AI 7 350 (Kraken Point) with 32 GB DRAM; performance is comparable to other Kraken Point systems.

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/gemma4_decoding.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/gemma4_prefill.png" style="width:15%; min-width:300px; margin:4px;">
</div>

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Gemma 4 E2B**  | XDNA2    | 22.6	| 21.7	| 20.0	| 17.5	| 14.1 |	10.1 |
| **Gemma 4 E4B**  | XDNA2    | 12.6 | 12.3 | 11.6 | 10.6 | 9.0 | 6.8 |
| **Gemma 4 12B**  | XDNA2    | 6.3 | 6.3 | 6.2 | 6.1 | 5.9 | 5.6 | 

> Each LLM has a maximum supported context window. For example, the gemma4-it:e2b model supports up to 128k tokens.

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Gemma 4 E2B**   | XDNA2    | 721 |	945 |	1086 |	1124 |	1028 |	783|
| **Gemma 4 E4B**   | XDNA2    | 441 | 572 | 668 | 720 | 695 | 586 |
| **Gemma 4 12B**   | XDNA2    | 155 | 217 | 272 | 298 | 297 | 261 |

---

### 🚀 Prefill TTFT with Image (Seconds)

| **Model**        | **HW**       | **Image** |
|------------------|--------------------|--------:|
| **Gemma 4 E2B**   | XDNA2    | 1.7|
| **Gemma 4 E4B**   | XDNA2    | 1.75|
| **Gemma 4 12B**   | XDNA2    | 3.4|

> This test uses a short prompt: “Describe this image.”

---

### **Test System 2:** 

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; performance is comparable to other Strix Halo and Strix Point systems.

> **Note:** Gemma 4 26B-A4B results are based on FastFlowLM v1.0.17.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Gemma 4 26B-A4B**  | XDNA2    | 17.6 | 17.4 | 17.2 | 16.6 | 15.8 | 14.2 |

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Gemma 4 26B-A4B**   | XDNA2    | 1201 | 1537 | 1533 | 1479 | 1367 | 1189 |

---

### 🚀 Prefill TTFT with Image (Seconds)

| **Model**        | **HW**       | **Image** |
|------------------|--------------------|--------:|
| **Gemma 4 26B-A4B**   | XDNA2    | 1.35 |

> This test uses a short prompt: “Describe this image.”

> - `gemma4-it:26b-a4b`: decoding and prefill `flm bench gemma4-it:26b-a4b -c 32768 --bench-iterations 3`, mean of 3 runs; peak memory 19.8 GB. Image: 1000x813 PNG (280 image tokens) + "Describe this image.", prefix cache off, server-reported time to the first token (`prefill_duration_ttft`), mean of 4 runs.
> - Accuracy against the BF16 model (teacher-forced, 3,591 positions over 8 task families: chat, reasoning, code, tool calls, long documents, images, multi-turn): top-1 token match 96.0%, mean KL divergence 0.0444.

---

### **Test System 3 (Gemma 4 E2B Prefill Update):**

AMD Ryzen™ AI 9 HX 370 (Strix Point) with 64 GB DRAM; measured with FastFlowLM v1.0.18 under default NPU Performance mode.

#### 🚀 Gemma 4 E2B Prefill Speed (`flm bench gemma4-it:e2b -c 32768`, TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 E2B (Before, v1.0.17)** | XDNA2 | 1,406 | 2,048 | 2,490 | 2,625 | — | — |
| **Gemma 4 E2B (After, v1.0.18)** | XDNA2 | **7,385** | **9,499** | **9,597** | **9,420** | **7,555** | **5,580** |

#### 🚀 Gemma 4 E2B Decoding Speed (`flm bench gemma4-it:e2b -c 32768`, TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 E2B (After, v1.0.18)** | XDNA2 | **25.1** | **25.0** | **25.2** | **24.5** | **23.7** | **21.8** |
| **Gemma 4 E2B (v1.0.18 before the 8-bit KV cache)** | XDNA2 | 23.8 | 23.6 | 21.6 | 19.1 | 15.4 | 11.2 |

> - On exact 2,048-token `/api/chat` requests (interleaved warm A/B, prefix cache off), median prefill TTFT drops from **813.4 ms** (`2,518 tok/s`) in v1.0.17 to **175.4 ms** (`11,676 tok/s`, **4.64x faster**, 40.0% of the 69.85 ms roofline) in v1.0.18.
> - Accuracy vs stock v1.0.17 (plain greedy, 35 prompts over 7 text families: sweep, chat, reasoning, code, tool calls, long documents, multi-turn): macro mean KL divergence `0.0116`, pooled top-1 token match `97.95%`; run-to-run reproducibility KL `0.00000` (35/35 identical). No changes to model files or quantization.
> - Decoding: v1.0.18 keeps the KV cache of the global attention layers in 8-bit block floating point (about half the memory of bf16), so decoding slows down less as the context grows: 1.95x faster at 32k than before this change (second decode row). Measured after it with the same command, prefill was 6,590 tok/s at 1k and within 2% of the prefill row above from 2k up.

---

### **Test System 4 (Gemma 4 E4B Prefill Update):**

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM; measured with FastFlowLM v1.0.18 under default NPU Performance mode.

#### 🚀 Gemma 4 E4B Prefill Speed (`flm bench gemma4-it:e4b -c 8192 --bench-iterations 3`, TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** |
|---|---|---:|---:|---:|---:|
| **Gemma 4 E4B (Before, v1.0.17)** | XDNA2 | 907 | 1,210 | 1,400 | 1,493 |
| **Gemma 4 E4B (After, v1.0.18)** | XDNA2 | **3,219** | **3,922** | **4,355** | **4,366** |

#### 🚀 Gemma 4 E4B Decoding Speed (`flm bench gemma4-it:e4b -c 8192 --bench-iterations 3`, TPS)

| **Model** | **HW** | **1k** | **2k** | **4k** | **8k** |
|---|---|---:|---:|---:|---:|
| **Gemma 4 E4B (Before, v1.0.17)** | XDNA2 | 13.9 | 13.6 | 12.8 | 11.7 |
| **Gemma 4 E4B (v1.0.18 before the 8-bit KV cache)** | XDNA2 | 13.8 | 13.4 | 12.6 | 11.7 |

> - On exact 2,048-token `/api/chat` requests (warm medians, prefix cache off), median prefill TTFT drops from **1,375.8 ms** (`1,489 tok/s`) in v1.0.17 to **427.2 ms** (`4,794 tok/s`, **3.22x faster**, **51.8%** of the 221.40 ms roofline) in v1.0.18; at 4,096 tokens, prefill reaches `5,102 tok/s` (`802.8 ms`).
> - Accuracy vs stock v1.0.17 (plain greedy, 39 prompts over 8 task families: sweep, chat, reasoning, code, tool calls, long documents, images, multi-turn): macro mean KL divergence `0.00820`, pooled top-1 token match `98.44%`; run-to-run reproducibility KL `0.00000` (39/39 identical). No changes to model files or quantization. Note: `flm bench` uses synthetic prompts on Linux XRT (capped at `-c 8192` due to device BO allocation limit on this host).
> - Decoding: v1.0.18 keeps the KV cache of the global attention layers in 8-bit block floating point (about half the memory of bf16). That change came after the measurements above and was not measured with this setup. With a 64k context on a Ryzen AI MAX+ 395, it made `gemma4-it:e4b` decode 1.5x faster at 32k and 1.8x faster at 64k, with about 0.95 GB less peak memory.
