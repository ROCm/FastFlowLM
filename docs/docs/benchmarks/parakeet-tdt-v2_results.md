---
layout: docs
title: Parakeet-TDT
parent: Benchmarks
nav_order: 26
---

## ⚡ Accuracy and Performance Benchmarks

This section reports the accuracy and the speed of Parakeet-TDT 0.6B v2 (`parakeet-tdt-v2:0.6b`) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on FastFlowLM v1.0.17, under FLM's default NPU power mode (Performance), Linux (XRT).
> - The 24 encoder blocks and the greedy TDT decoding loop run on the NPU; the log-mel front end, the subsampling and the attention core run on the CPU. On Windows and on the HRX backend the model runs on the CPU by default.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 5 340 (Krackan Point), 12 CPU threads, 96 GB DRAM, Ubuntu 24.04.

---

### 🎯 Accuracy (relative to the original model)

435 recordings (13,173 words): 200 utterances each of LibriSpeech test-clean and test-other (a fixed random subset), 11 long recordings of 31 s to 10 min (consecutive LibriSpeech utterances of one chapter, joined), and 24 English FLEURS recordings. Transcribed by the original model (Hugging Face Transformers, FP32, CPU, greedy) and by FLM, both in chunks of at most 30 s. Word error rate after Whisper's English text normalizer; the difference is paired per recording (95% bootstrap interval).

| **Eval set** | **Words** | **FP32 original WER (%)** | **FLM (NPU) WER (%)** |
|--------------|----------:|--------------------------:|----------------------:|
| LibriSpeech test-clean (200) | 4,048 | 2.22 | 2.17 |
| LibriSpeech test-other (200) | 3,389 | 3.30 | 3.25 |
| Long recordings, 31 s – 10 min (11) | 4,191 | 1.69 | 1.67 |
| FLEURS English (24) | 1,545 | 9.77 | 9.71 |
| **All** | **13,173** | **3.22** | **3.17** |

Difference FLM − original over all recordings: −0.05 points (−0.11 … +0.02), so no measurable loss. The NPU computes in bfp16 (block floating point) from the BF16 weights, with no 4-bit quantization.

---

### 🚀 Speed

Whole file (front end, encoder and decoder), median of 5 processes × 10 runs:

| **Audio length** | **Time** | **Real-time factor** |
|------------------|---------:|---------------------:|
| 5 s              | 0.040 s | 127× real time |
| 30 s             | 0.170 s | 177× real time |
| 10 min (603.5 s) | 3.55 s  | 170× real time |

The encoder takes about 95% of the time (161 ms of the 170 ms for 30 s). The model loads in about 1.2 – 1.5 s; the first request after more than 5 s idle takes 0.12 – 0.17 s more while the NPU wakes up.

---

### 🧠 Memory

About 2.2 GB resident while serving; at most about 3.3 GB while loading.

---

## ⚡ Parakeet-TDT 0.6B v3

Accuracy and speed of `parakeet-tdt-v3:0.6b` (25 European languages), FastFlowLM v1.0.17, default NPU power mode,
Linux (XRT). The encoder blocks and the TDT decoding loop run on the NPU, as for v2.

### **Test System:**

AMD Ryzen™ AI Max+ PRO 395 (Strix Halo), 128 GB DRAM, Ubuntu 24.04.

### 🎯 Accuracy (relative to the original model)

78 recordings (977 s, 1,955 words): FLEURS in all 25 languages, LibriSpeech test-clean and test-other, three 87 – 96 s
recordings (FLEURS clips of one language joined: English, German, Russian) and four 1.7 – 3.6 s clips. Transcribed by
the original model (Hugging Face Transformers, FP32, CPU, greedy) and by FLM, both in chunks of at most 30 s. Word error
rate after Unicode (NFKC) normalisation, lower case, punctuation removed.

| **Eval set** | **Recordings** | **Words** | **FP32 original WER (%)** | **FLM (NPU) WER (%)** |
|--------------|---------------:|----------:|--------------------------:|----------------------:|
| English (FLEURS, LibriSpeech) | 14 | 300 | 3.00 | 3.00 |
| Romance (es, fr, it, pt, ro) | 15 | 325 | 6.46 | 5.85 |
| Germanic (de, nl, da, sv) | 12 | 216 | 9.72 | 9.26 |
| Slavic (bg, cs, hr, pl, ru, sk, sl, uk) | 16 | 288 | 10.07 | 10.76 |
| Other (el, et, fi, hu, lt, lv, mt) | 14 | 251 | 17.93 | 17.93 |
| Long recordings, 87 – 96 s | 3 | 546 | 7.33 | 7.14 |
| Short clips, 1.7 – 3.6 s | 4 | 29 | 6.90 | 6.90 |
| **All** | **78** | **1,955** | **8.54** | **8.44** |

60 of the 78 transcripts are identical to the original model's. The NPU computes in bfp16 (block floating point) from
the BF16 weights, with no 4-bit quantization.

### 🚀 Speed

| **Audio** | **Time** | **Real-time factor** |
|-----------|---------:|---------------------:|
| 87 – 96 s recordings (English, German, Russian; median of 3 each) | 0.51 – 0.54 s | 171 – 180× real time |
| The 78 recordings (977 s), one request each | 6.78 s | 144× real time |

The encoder takes about 80% of the time, the decoder about 15%. The decoder takes about 30 ms per 30 s of audio, v2's
about 14 ms, because v3's larger joint network is read from memory at every step.
