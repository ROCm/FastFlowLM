---
layout: docs
title: Qwen3-ASR
parent: Benchmarks
nav_order: 30
---

## ⚡ Accuracy and Performance Benchmarks

This section reports the accuracy and the speed of Qwen3-ASR-1.7B (`qwen3-asr:1.7b`) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on FastFlowLM v1.0.17, under FLM's default NPU power mode (Performance), Linux (XRT).
> - The audio encoder, the prompt processing and the 28 decoder layers run on the NPU.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point), 24 CPU threads, 64 GB DRAM, Ubuntu 24.04.

---

### 🎯 Accuracy (relative to the original model)

302 recordings (51 minutes, 7,236 words / characters): FLEURS test recordings in 19 languages, LibriSpeech test-clean and test-other, very short LibriSpeech clips (1.7 – 4 s) and five long recordings of 87 – 96 s (FLEURS clips of one language joined). Transcribed by the original model (Hugging Face Transformers, FP32, CPU, greedy) and by FLM through `v1/audio/transcriptions`, with the language given. Error rates are against the reference text after Unicode normalization, lower-casing and removing punctuation (numbers are not normalized: "2011" and "二零一一" count as different); word error rate (WER) for most languages, character error rate (CER) for Chinese and Japanese. The difference is paired per recording (95% bootstrap interval).

| **Eval set** | **Recordings** | **Words / characters** | **FP32 original (%)** | **FLM (NPU) (%)** | **Difference** |
|--------------|---------------:|-----------------------:|----------------------:|------------------:|---------------:|
| English (FLEURS, LibriSpeech), WER | 38 | 716 | 2.79 | 3.07 | +0.28 (+0.00 … +0.68) |
| Short English clips, WER | 48 | 390 | 4.10 | 4.10 | 0.00 |
| Long recordings, 87 – 96 s (de, en, es, fr, ru), WER | 5 | 950 | 4.32 | 4.63 | +0.32 (+0.10 … +0.57) |
| Romance (es, fr, it, pt, ro), WER | 32 | 708 | 7.63 | 8.76 | +1.13 (−0.14 … +2.84) |
| Germanic (da, de, nl, sv), WER | 37 | 717 | 13.11 | 11.99 | −1.12 (−2.77 … +0.29) |
| Slavic and other (cs, el, fi, hu, pl, ru), WER | 40 | 706 | 22.38 | 21.53 | −0.85 (−3.55 … +1.54) |
| Arabic, WER | 42 | 705 | 10.50 | 11.06 | +0.57 (−0.43 … +1.74) |
| Chinese (Mandarin), CER | 30 | 946 | 6.55 | 6.55 | 0.00 |
| Japanese, CER | 30 | 1,398 | 7.51 | 6.94 | −0.57 (−2.70 … +0.83) |
| **All** | **302** | **7,236** | **8.62** | **8.55** | **−0.07 (−0.67 … +0.38)** |

So no measurable loss over all recordings. FLM gives the same text as the original model for 219 of the 302 recordings. Where they differ, it is mostly one word or the style of a number, after which the rest of the sentence can take a slightly different path, in both directions.

The NPU reads the decoder in mixed precision, for the prompt and for decoding alike: Q4_1 for q/k/o/gate/up (fitted with GPTQ on calibration audio), Q8_0 for v_proj and down_proj. The audio encoder runs on the NPU in bfp16 (block floating point) from its BF16 weights.

---

### 🚀 Speed

The 302 recordings above (3,052 s of audio, 1.7 – 96 s each), one request after the other through the server, median of 3 rounds:

| **Measure** | **Result** |
|-------------|-----------:|
| Whole set, wall time | 388 s (0.13 × real time, 7.9× faster than real time) |
| Decoding | 26.0 ms per token (38.4 tokens/s) |
| Prompt processing (audio encoder + prefill) | 1.5 ms per prompt token |

Each second of audio becomes 12.5 prompt tokens, so a 10 s recording needs about 0.2 s of prompt processing before the first word.
