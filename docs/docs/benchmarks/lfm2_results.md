---
layout: docs
title: LiquidAI/LFM2
parent: Benchmarks
nav_order: 7
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance on NPU with FastFlowLM (FLM).

> **Note:** 
> - Results are based on FastFlowLM v0.9.30.
> - Under FLM's default NPU power mode (Performance)  
> - Newer versions may deliver improved performance.
> - Fine-tuned models show performance comparable to their base models (e.g., LFM2-1.2B vs. LFM2.5-Instruct-1.2B/LFM2.5-Thinking-1.2B, and LFM2-2.6B vs. LFM2-2.6B-Transcript). 

---

### **Test System 1:** 

AMD Ryzen™ AI 7 350 (Kraken Point) with 32 GB DRAM; performance is comparable to other Kraken Point systems.

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/lfm2_decoding_krk.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/lfm2_prefill_krk.png" style="width:15%; min-width:300px; margin:4px;">
</div>

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM2-1.2B**  | XDNA2    | 62	|61	|59	|56	|52	|46|
| **LFM2-2.6B**  | XDNA2    | 30	|30	|30	|29	|27	|25|

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM2-1.2B**  | XDNA2    | 1537	| 2172	| 2521	| 2677	| 2359	| 1916 |
| **LFM2-2.6B**  | XDNA2    | 747 |	1004 |	1193 |	1284 |	1210 |	1053 | 

---

### **Test System 2:** 

AMD Ryzen™ AI 9 370 (Strix Point) with 32 GB DRAM; performance is comparable to other Strix Point and Strix Halo systems.

<div style="display:flex; flex-wrap:wrap;">
  <img src="/assets/bench/lfm2_decoding_stx.png" style="width:15%; min-width:300px; margin:4px;">
  <img src="/assets/bench/lfm2_prefill_stx.png" style="width:15%; min-width:300px; margin:4px;">
</div>

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM2-1.2B**  | XDNA2    | 56	|55	|54	|51	|49	|45|
| **LFM2-2.6B**  | XDNA2    | 27	|26	|26	|25	|24	|22|

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM2-1.2B**  | XDNA2    | 1487	| 1992	| 2436	| 2518	| 2257	| 1839 |
| **LFM2-2.6B**  | XDNA2    | 715	| 932	| 1107	|	1206	|	1152	|	1008	|

---

## ⚡ LFM2.5-2.6B (`lfm2.5-tk:2.6b`)

> **Note:**
> - AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo) with 128 GB DRAM, Ubuntu 24.04.
> - FastFlowLM v1.0.18, default NPU power mode (Performance).
> - `flm bench`, mean of 3 runs.

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM2.5-2.6B**  | XDNA2    | 30.8 | 30.5 | 29.8 | 28.4 | 25.9 | 22.1 |

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|---------:|---------:|
| **LFM2.5-2.6B**  | XDNA2    | 3773 | 4308 | 3963 | 3407 | 2724 | 1895 |

---