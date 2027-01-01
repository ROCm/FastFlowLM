---
layout: docs
title: Benchmarks
nav_order: 4
has_children: true
---

# 📊 Benchmarks Overview

Browse detailed NPU benchmark results for each major model family supported by FastFlowLM:

- [LLaMA3](llama3_results/)
- [Gemma3](gemma3_results/)
- [Gemma4](gemma4_results/) (`gemma4-it:26b-a4b` FLM v1.0.17 or later)
- [Qwen2.5](qwen2.5_results/)
- [Qwen3](qwen3_results/)
- [Qwen3.5](qwen3.5_results/) (`qwen3.5-dflash2:4b` v1.0.15 or later, `qwen3.5-dflash2:9b` v1.0.17 or later)
- [Qwen3.6](qwen3.6_results/)
- [Qwen3.8](qwen3.8_results/)
- [Qwen4](qwen4_results/) (FLM v1.0.15 or later; `qwen4-lowmem:35b-a3b` and `qwen4-dflash2:35b-a3b` v1.0.16 or later; `qwen4-lowmem-dflash2:35b-a3b` v1.0.18 or later)
- [gpt-oss](gpt-oss_results/)
- [Decision 3.0 (d3)](d3_results/)
- [Decision d1 (d1, d1-omni)](d1_results/) (FLM v1.0.16 or later; `d1:2b`, `d1-omni:600m` and `d1:3b` 1.0.17)
- [LiquidAI/LFM2](lfm2_results/) (`lfm2.5-tk:2.6b` FLM v1.0.18 or later)
- [LiquidAI/LFM3](lfm3_results/) (`lfm3-dspark:1.7b` FLM v1.0.16 or later)
- [Microsoft/Phi4](phi4_results/)
- [Nanbeige4.1](nanbeige4.1_results/)
- [EXAONE](exaone3.5_results/) (FLM v1.0.18 or later)
- [SmolVLA](smolvla_results/)
- [Hy-MT2](hy-mt2_results/)
- [Hy-MT3](hy-mt3_results/) (FLM v1.0.14 or later)
- [Hy-Memory](hy-memory_results/)
- [MiniCPM-V 4.7](minicpm-v-4.7_results/) (`minicpm-v-4.7-q80:1b` and `minicpm-v-4.7-bf16:1b` measured with FLM v1.0.16)
- [MiniCPM-OCR](minicpm-ocr_results/) (FLM v1.0.13 or later)
- [MiniCPM5](minicpm5_results/) (FLM v1.0.15 or later)
- [Nemotron Bolt](nemotron3.5-bolt_results/)
- [Nemotron Bolt DFlash](nemotron3.5-bolt-dflash_results/)
- [Flash Models](flash_results/)
- [Whisper](whisper_results/) (`whisper:medium` v1.0.16 or later)
- [Confucius4-R2T2](r2t2_results/)
- [Cohere Transcribe 2](cohere-transcribe2_results/) (FLM v1.0.16 or later)
- [Parakeet-TDT](parakeet-tdt-v2_results/) (FLM v1.0.17 or later)
- [Qwen3-ASR](qwen3-asr_results/) (FLM v1.0.18 or later)
- [Qwen3-TTS](qwen3-tts_results/) (FLM v1.0.18 or later)
- [Qwen3-Reranker](qwen3-reranker_results/) (FLM v1.0.17 or later)
- [EmbeddingGemma 2](embed-gemma2_results/) (FLM v1.0.17 or later)
- [Sweep Next-Edit](sweep-next-edit_results/) (FLM v1.0.17 or later)
- [Inkling](inkling_results/) (FLM v1.0.14 or later; `inkling-2-dflash2:mini` v1.0.15 or later)
- [Bonsai](bonsai_results/) (`bonsai:8b` FLM v1.0.17 or later; `bonsai2.5:27b` FLM v1.0.18 or later)
- [Flint](flint_results/) (FLM v1.0.17 or later)
- [Ornith](ornith1.5_results/) (FLM v1.0.17 or later; `ornith1.5-dflash:9b` with DFlash speculative decoding)
- [Muse Glimmer](muse-glimmer1.5_results/) (FLM v1.0.17 or later; `muse-glimmer1.5-dflash2:30b` too)

Each page includes decoding and prefill speed metrics (tokens per second; real-time factor for Whisper and Qwen3-TTS) and notes about the test setup and hardware.

> **Style convention:** Benchmark pages show the **latest** results only in a concise, easy-to-follow layout — compact tables grouped by hardware/model, a brief note with FLM version/power mode/variant legend, and no historical "Before"/"After" clutter. See [`CONTRIBUTING.md`](https://github.com/ROCm/FastFlowLM/blob/main/CONTRIBUTING.md) when updating benchmark pages. 