---
layout: docs
title: SmolVLA
parent: Benchmarks
nav_order: 12
---

## ⚡ Performance and Efficiency Benchmarks

Latest benchmark results for **SmolVLA** (robotics vision-language-action policy) on NPU with FastFlowLM (FLM).

> **Note:**
> - **Test system:** AMD Ryzen™ AI 9 370 (Strix Point, 32 GB DRAM, Linux), FLM **v1.0.14**, default **Performance** NPU power mode.
> - Measured as end-to-end latency per inference (camera images + instruction → action chunk), median of 20 runs.

---

### 🚀 Inference Latency (ms per inference)

| **Model** | **HW** | **1 image** | **2 images** | **3 images** |
|---|---|---:|---:|---:|
| **SmolVLA** | XDNA2 | 186 | 216 | 254 |

---

### 📦 Package and Model Download

- HuggingFace: [FastFlowLM/smolvla-NPU2](https://huggingface.co/FastFlowLM/smolvla-NPU2)
- ModelScope: [amd/smolvla](https://modelscope.cn/models/amd/smolvla)
- Model card: [SmolVLA](/docs/models/smolvla/)
