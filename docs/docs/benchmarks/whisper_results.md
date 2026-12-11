---
layout: docs
title: Whisper
parent: Benchmarks
nav_order: 23
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the speech-to-text performance of **whisper-v3:turbo** (whisper-large-v3-turbo) and
**whisper:medium** (whisper-medium, [below](#whispermedium)) on NPU with FastFlowLM (FLM).

> **Note:**
> - "Before" is the Whisper engine and kernels shipped up to FLM v1.0.12; "now" is the release that includes
>   FastFlowLM#941.
> - Under FLM's default NPU power mode (Performance).
> - Whisper works on 30 s windows: the encoder runs once per window (and on every chunk shorter than 30 s), then the
>   decoder writes the text token by token. Both run on the NPU.
> - Same runner, same FLM build, only the Whisper engine and kernels differ between the two columns.

---

### **Test System:**

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo); performance is comparable to other Strix Halo and Strix Point systems.

---

### 🚀 Speed

| **Metric** | **Before** | **Now** |
|---|---:|---:|
| Encoder, per 30 s window | 1889 ms | **606 ms** |
| Decoder, per token | 20.3 ms | 20.0 ms |
| 5-minute recording (308 s, 15 windows), wall time | 44.7 s | **25.3 s** |
| 6.4 s clip, wall time | 2.51 s | **1.16 s** |

Real-time factor (processing time / audio time, lower is faster) on the FLEURS evaluation set:

| **Set** | **Audio** | **Before** | **Now** |
|---|---:|---:|---:|
| English, 20 clips | 194 s | 0.259 | **0.130** |
| English, 3 files of ~80 s | 252 s | 0.140 | **0.082** |
| English, 1 file of 308 s | 308 s | 0.146 | **0.082** |
| German | 139 s | 0.203 | **0.109** |
| Spanish | 122 s | 0.230 | **0.123** |
| French | 105 s | 0.269 | **0.144** |
| Japanese | 142 s | 0.215 | **0.121** |
| Chinese | 104 s | 0.275 | **0.148** |
| Arabic | 107 s | 0.292 | **0.171** |

> **Note:** On Windows the encoder's CPU steps run on one thread; expect about 0.7 s per 30 s window there
> (RTF 0.17 on the English clips, 0.11 on the 308 s file).

---

## 🎯 Accuracy

FLEURS test recordings (84 files, 7 languages), word error rate (character error rate for Japanese and Chinese),
lower is better:

| **Set** | **Metric** | **Before** | **Now** | **v1.0.16** |
|---|---|---:|---:|---:|
| English, 20 clips | WER | 3.39 % | 3.39 % | 3.39 % |
| English, 3 files of ~80 s | WER | 4.68 % | 4.68 % | 4.68 % |
| English, 1 file of 308 s | WER | 12.48 % | 11.83 % | **6.97 %** |
| German | WER | 6.05 % | 6.51 % | 6.98 % |
| Spanish | WER | 2.92 % | 2.92 % | 2.92 % |
| French | WER | 6.61 % | 6.61 % | 6.61 % |
| Japanese | CER | 5.27 % | 6.03 % | 6.03 % |
| Chinese | CER | 11.59 % | 11.59 % | 11.59 % |
| Arabic | WER | 15.51 % | 15.51 % | 15.51 % |
| **Pooled** | | **7.50 %** | **7.53 %** | **6.67 %** |

> **Note:** The German and Japanese differences between "Before" and "Now" are one file each (one word, one
> compound). 79 of the 83 short files are transcribed identically.
>
> **v1.0.16** changes how long audio is cut into windows (as in openai-whisper, the next window starts right after
> the last words of the previous one, not at a later timestamp with no text before it) and decodes a window again at
> a higher temperature when its text repeats itself or is unlikely (see [How a window is decoded](/docs/models/whisper/)). The 308 s file no
> longer loses sentences at window ends. German gains one word (a trailing "1."); 78 of the 84 files are transcribed
> as before, the others differ by a punctuation mark or a word at a window edge. Speed is unchanged (RTF within
> 1.5 %). Measured on Ryzen AI 9 HX 370; the accuracy does not depend on the machine.

---

## 💾 Memory

| | **Before** | **Now** |
|---|---:|---:|
| Whisper-only server (`flm serve --asr whisper-v3:turbo`), after transcribing | 1.0-1.1 GB | 2.3-2.4 GB |
| ... with `WHISPER_CACHE_DEQUANT=0` | | 1.0 GB |

The extra memory holds the encoder's dequantised weights. With `WHISPER_CACHE_DEQUANT=0` they are dequantised for
every window instead (about 0.8 s per 30 s window).

---

## whisper:medium

**whisper:medium** is [openai/whisper-medium](https://huggingface.co/openai/whisper-medium) (769M parameters, 24
encoder and 24 decoder layers, 80 mel bins), with Q4_1 weights like whisper-v3:turbo. Both columns below come from
the same machine and the same FLM build (v1.0.16).

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point), FLM's default NPU power mode (Performance). Linux.

### 🚀 Speed

| **Metric** | **whisper:medium** | **whisper-v3:turbo** |
|---|---:|---:|
| Encoder, per 30 s window | 431 ms | 600 ms |
| Decoder, per token | 63.3 ms | 20.4 ms |
| 5-minute recording (308 s), wall time | 73.2 s | 26.2 s |

Real-time factor (processing time / audio time, lower is faster) on the FLEURS evaluation set:

| **Set** | **Audio** | **whisper:medium** | **whisper-v3:turbo** |
|---|---:|---:|---:|
| English, 20 clips | 194 s | 0.252 | 0.130 |
| English, 3 files of ~80 s | 252 s | 0.200 | 0.083 |
| English, 1 file of 308 s | 308 s | 0.238 | 0.085 |
| German | 139 s | 0.233 | 0.111 |
| Spanish | 122 s | 0.258 | 0.123 |
| French | 105 s | 0.317 | 0.145 |
| Japanese | 142 s | 0.274 | 0.121 |
| Chinese | 104 s | 0.318 | 0.148 |
| Arabic | 107 s | 0.402 | 0.172 |
| **All 84 files** | 1473 s | **0.261** | **0.115** |

The encoder of whisper:medium is faster than turbo's (24 smaller layers instead of 32), but its decoder has 24 layers
instead of 4, so every token takes about three times as long.

### 🎯 Accuracy

FLEURS test recordings (84 files, 7 languages), word error rate (character error rate for Japanese and Chinese),
lower is better. "Reference" is openai/whisper-medium in full precision (fp32, CPU, Hugging Face transformers) with
the same decoding loop and no fallback.

| **Set** | **Metric** | **whisper:medium (FLM)** | **Reference (fp32)** | **whisper-v3:turbo (FLM)** |
|---|---|---:|---:|---:|
| English, 20 clips | WER | 3.39 % | 3.39 % | 3.39 % |
| English, 3 files of ~80 s | WER | 5.26 % | 4.48 % | 4.68 % |
| English, 1 file of 308 s | WER | 11.02 % | 11.35 % | 6.97 % |
| German | WER | 6.51 % | 6.51 % | 6.98 % |
| Spanish | WER | 3.75 % | 2.92 % | 2.92 % |
| French | WER | 11.98 % | 9.92 % | 6.61 % |
| Japanese | CER | 8.85 % | 8.29 % | 6.03 % |
| Chinese | CER | 18.60 % | 27.49 % | 11.59 % |
| Arabic | WER | 20.86 % | 19.79 % | 15.51 % |
| **Pooled** | | **9.44 %** | **10.00 %** | **6.67 %** |

> **Note:** whisper-medium writes some Chinese clips in Traditional characters (the references are Simplified, and
> the score does not convert them): 5 of the 10 clips in the reference, 3 with FLM. That is the model, not FLM.
> Without Chinese, FLM is 0.5 points above the reference (8.30 % vs 7.83 %), the cost of the 4-bit weights.

### 💾 Memory

| | **whisper:medium** | **whisper-v3:turbo** |
|---|---:|---:|
| Whisper-only server (`flm serve --asr <tag>`), loaded | 1.2 GB | 1.0 GB |
| ... after transcribing | 1.9-2.0 GB | 2.3-2.4 GB |
| ... with `WHISPER_CACHE_DEQUANT=0`, after transcribing | 1.2 GB | |

Memory = the process's resident memory plus its NPU buffers. The growth after the first request is the encoder's
cache of dequantised weights (smaller for whisper-medium). With `WHISPER_CACHE_DEQUANT=0` whisper:medium stays at
1.2 GB and its encoder takes about 0.66 s per 30 s window instead of 0.43 s; the text is the same.
