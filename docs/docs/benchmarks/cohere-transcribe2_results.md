---
layout: docs
title: Cohere Transcribe 2
parent: Benchmarks
nav_order: 25
---

## ⚡ Accuracy and Performance Benchmarks

This section reports the accuracy and the speed of Cohere Transcribe 2 Nano (`cohere-transcribe2:nano`) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on FastFlowLM v1.0.16, under FLM's default NPU power mode (Performance), Linux (XRT).
> - The log-mel front end, the encoder, the batched greedy decoder and the word alignment run on the NPU, from the BF16 weights Cohere publishes.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI MAX+ PRO 395 (Strix Halo), 32 CPU threads, 128 GB DRAM.

---

### 🎯 Accuracy (relative to the original BF16 model)

**FLEURS** test sets, the first 200 recordings of English (en_us, 4294 words) and of French (fr_fr, 5099 words), transcribed by the original BF16 model (Hugging Face Transformers, CPU, greedy) and by FLM with the language given. Word error rate against the raw transcription after Whisper's text normalizer (English normalizer for English, basic normalizer for French); the difference is paired per recording (95% bootstrap interval).

| **Language** | **BF16 original WER (%)** | **FLM (NPU) WER (%)** | **Difference** | **Identical transcripts** |
|--------------|--------------------------:|----------------------:|---------------:|--------------------------:|
| English      | 5.17 | 5.22 | +0.05 (+0.00 … +0.14) | 198 / 200 |
| French       | 5.90 | 5.96 | +0.06 (+0.00 … +0.16) | 195 / 200 |

The NPU computes in bfp16 (block floating point) from the BF16 weights, with no 4-bit quantization: the transcripts that differ change one to three words.

---

### 🚀 Speed

End to end through the server (`v1/audio/transcriptions`, JSON response), per recording length (FLEURS English):

| **Audio length** | **Recordings** | **Time** | **per second of audio** |
|------------------|---------------:|---------:|------------------------:|
| 4 – 8 s          | 77 | 0.27 s | 42 ms |
| 8 – 12 s         | 84 | 0.32 s | 32 ms |
| 12 – 20 s        | 35 | 0.38 s | 27 ms |
| 20 – 30 s        | 4  | 0.54 s | 23 ms |

Over the 200 recordings, 31× real time for English (32 min of audio in 63 s) and 26× for French (33 min in 76 s).

Long recordings are cut into chunks of at most 35 s at quiet moments, encoded ahead of the decoder and decoded in a batch: an 85 s recording takes 1.1 s (75× real time) and a 308 s recording 4.0 s (78×), or 4.3 s with word timestamps (`response_format=verbose_json`, `timestamp_granularities[]=word`).

---

### 🧠 Memory

About 2.3 GB resident after loading; at most about 2.5 GB while transcribing a 5-minute recording with word timestamps.
