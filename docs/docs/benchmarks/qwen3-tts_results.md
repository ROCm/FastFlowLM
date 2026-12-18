---
layout: docs
title: Qwen3-TTS
parent: Benchmarks
nav_order: 31
---

## ⚡ Accuracy and Performance Benchmarks

This section reports the speed and the accuracy of Qwen3-TTS-12Hz-1.7B (`qwen3-tts:1.7b-customvoice`, `qwen3-tts:1.7b-base`) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on FastFlowLM v1.0.17, under FLM's default NPU power mode (Performance), Linux (XRT).
> - The talker runs on the NPU; the code predictor and the speech tokenizer decoder run on the CPU (the decoder on its own thread, beside the NPU).
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 9 HX 370 (Strix Point), 24 CPU threads, 64 GB DRAM, Ubuntu 24.04.

---

### 🚀 Speed

The model makes one audio frame (80 ms of speech) per step, so less than 80 ms per frame is faster than real time. The real-time factor is seconds of speech per second of work: above 1×, playback never has to wait once it has started.

`qwen3-tts:1.7b-customvoice` through `v1/audio/speech`, seed 0, after one warm-up request:

| **Speech length** | **Frames** | **Time per frame** | **Real-time factor** | **First audio (SSE)** |
|-------------------|-----------:|-------------------:|---------------------:|----------------------:|
| 7.0 s             | 88         | 60.6 ms            | 1.32×                | 0.52 s                |
| 60.7 s            | 759        | 60.7 ms            | 1.32×                | 0.59 s                |
| 175.0 s           | 2,187      | 63.0 ms            | 1.27×                | 0.67 s                |

"First audio" is the time from the request to the first `speech.audio.delta` event with `"stream_format": "sse"`. Per frame, the talker takes about 24 ms on the NPU and the code predictor about 36 ms on the CPU; the speech tokenizer decoder runs at the same time on its own thread. About 8 CPU threads are busy while speaking. Steps get a little slower on very long texts, because each one looks back over more positions.

**Voice clone** (`qwen3-tts:1.7b-base`): reading the reference costs time once per request, before the first frame. The real-time factor below includes it, for a short and a long text (about 6 – 8 s and 34 – 41 s of speech):

| **Reference** | **Clone** | **Extra time, once per request** | **Real-time factor** |
|---------------|-----------|---------------------------------:|---------------------:|
| 10 s | with its transcript (`ref_text`) | 0.44 – 0.54 s | 1.17 – 1.31× |
| 10 s | timbre only                     | 0.06 – 0.07 s | 1.30 – 1.36× |
| 30 s | with its transcript (`ref_text`) | 1.40 – 1.46 s | 1.02 – 1.25× |
| 30 s | timbre only                     | 0.16 – 0.22 s | 1.28 – 1.34× |

Most of the extra time is the speech tokenizer encoder, which turns the reference into codes; a timbre-only clone needs just the speaker encoder. With the transcript, the reference's codes also become part of the prompt, so every frame looks back over more positions (61 – 65 ms per frame on long texts). A 5 – 15 s reference keeps both costs small.

---

### 🎯 Accuracy (relative to the original model)

**How it is measured.** Round trip: the speech made by FLM, and by the original model (Hugging Face `qwen-tts`, BF16, CPU) for the same texts, voices and references, is transcribed by Whisper large-v3-turbo. The error rate is against the text that was meant to be spoken: word error rate (WER) for English, character error rate (CER) for Chinese, over all items together. It shows whether the words come out right; lower is better. For clones, speaker similarity compares the voice of the clone with the voice of the reference (cosine similarity of SpeechBrain ECAPA speaker embeddings, 1.0 = the same voice); higher is better. Both models sample, so the original model's numbers are the mean of seeds 0, 1 and 2.

The texts are FLEURS test sentences in English and Chinese, short phrases, long texts and texts with a style instruction; the clone references are FLEURS recordings of 5 – 10 s (English and Chinese speakers).

`qwen3-tts:1.7b-customvoice`, 14 texts (571 words / characters):

| **Model** | **Error rate (%)** |
|-----------|-------------------:|
| Original (mean of 3 seeds; 3.15 – 4.20 per seed) | 3.56 |
| FLM (NPU), seed 0 | 3.33 |

`qwen3-tts:1.7b-base`, 20 clones (10 with the reference's transcript, 10 timbre only), seeds 0, 1 and 2 for both:

| **Clone** | **Error rate (%), original** | **Error rate (%), FLM** | **Similarity, original** | **Similarity, FLM** |
|-----------|-----------------------------:|------------------------:|-------------------------:|--------------------:|
| With transcript (10) | 5.01 | 4.87 | 0.708 | 0.725 |
| Timbre only (10)     | 1.33 | 1.22 | 0.599 | 0.599 |
| **All (20)**         | **3.01** | **2.89** | **0.654** | **0.662** |

No clone failed (no silent, cut-off or runaway speech) in either model. FLM speaks the words as accurately as the original model and its clones sound as much like the reference. The same request gives the same audio, byte for byte, every time.

The NPU reads the talker in mixed precision: Q4_1 for q/k/o/gate/up (fitted with GPTQ), Q8_0 for v_proj, down_proj and the codec head. The code predictor is Q8_0. The speaker encoder and the speech tokenizer encoder run on the CPU in FP32.
