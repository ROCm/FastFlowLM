---
layout: docs
title: Sweep Next-Edit
parent: Benchmarks
nav_order: 29
---

## ⚡ Performance Benchmarks

This section reports the speed of Sweep Next-Edit 1.5B (`sweep-next-edit:1.5b`) and 0.5B (`sweep-next-edit:0.5b`,
[below](#sweep-next-edit-05b)) on the NPU with FastFlowLM (FLM).

> **Note:**
> - Results are based on FastFlowLM v1.0.17 pre-release builds (1.5B: 1.0.16-122-g033b7e3e4; 0.5B: a pre-release build of this change), under FLM's default NPU power mode (Performance), Linux (XRT).
> - Times are from the server log of `flm serve` (1.5B: `POST /v1/chat/completions`, the 7.6k prompts `POST /v1/completions`; 0.5B: `POST /v1/completions`), greedy, prefix cache missed.
> - Newer versions may deliver improved performance.

---

### **Test System:**

AMD Ryzen™ AI 5 340 (Krackan Point), 12 CPU threads, 96 GB DRAM, Ubuntu 24.04.

---

### 🚀 Speed

#### Sweep Next-Edit 1.5B

| **Prompt length (tokens)** | **157** | **1k** | **2k** | **6.6k** | **7.6k** |
|----------------------------|--------:|-------:|-------:|---------:|---------:|
| Time to first token (s)    | 0.10 | 0.40 | 0.75–0.90 | 3.1–3.4 | 3.6–3.9 |
| Decoding speed (tokens/s)  | 38.5 | 35.5 | 33.4–34.1 | 27.6–28.1 | 26.7–26.9 |

Each column is one to six next-edit prompts of that length (ranges: lowest–highest). `flm bench sweep-next-edit:1.5b`
runs the 1k stage only (the context is fixed at 8k): TTFT 0.33 s, prefill 2,923 tokens/s, decoding 36.9 tokens/s
(mean of 2 iterations).

#### Sweep Next-Edit 0.5B

| **Prompt length (tokens)** | **156** | **1k** | **2k** | **6.4k** |
|----------------------------|--------:|-------:|-------:|---------:|
| Time to first token (s)    | 0.06 | 0.20 | 0.39–0.41 | 2.07–2.24 |
| Decoding speed (tokens/s)  | 90.4 | 80.4 | 74.1–76.0 | 55.3–56.4 |

The same next-edit prompts as the 1.5B (the 0.5B's tokenizer makes them slightly shorter): one prompt each in the
156 and 1k columns, six in the 2k and 6.4k columns (ranges: lowest–highest). On the same box and build, the 1.5B
measured for the same prompts 0.10 / 0.41 / 0.74–0.89 / 3.27–3.35 s time to first token and 38.4 / 35.6 / 33.8–34.3 /
27.7–28.1 tokens/s decoding.

---

### ⚡ Speculative decoding

From FLM v1.0.18, greedy requests use speculative decoding by default: FLM guesses up to 8 next tokens from text
that appeared earlier in the prompt (a next-edit reply repeats much of the current file) and checks all of them in one
NPU pass. Only tokens that plain greedy decoding would produce are kept, so the reply is the same, token for token.
The tables above are plain decoding (`FLM_DISABLE_SPECULATION=1`, or FLM v1.0.17).

Decoding speed (tokens/s), the same next-edit prompts, speculative / plain, on a pre-release build of this change
(`POST /api/generate`, greedy, up to 512 reply tokens):

| **Prompt length (tokens)** | **157** | **0.5k–1.4k** | **2k** | **6.6k** | **7.6k** |
|----------------------------|--------:|--------------:|-------:|---------:|---------:|
| 1.5B, speculative          | 53.8 | 118–157 | 108–133 | 80–102 | 69–71 |
| 1.5B, plain                | 38.5 | 34.9–36.7 | 33.8–34.3 | 27.9–28.3 | 26.7–26.8 |
| 0.5B, speculative          | 311 | 215–332 | 180–249 | 118–153 | 106–111 |
| 0.5B, plain                | 83.4 | 72.4–80.6 | 68.0–71.4 | 52.6–53.3 | 50.0–50.1 |

Each column is one to six prompts (the 0.5B's tokenizer makes them slightly shorter). Over all 19 prompts the median
is 115 tokens/s for the 1.5B (plain 34.0) and 220 tokens/s for the 0.5B (plain 68.9). How much it gains depends on
how much of the reply can be copied from the prompt: a reply that writes new code gets about the plain speed (it never
checks guesses that are unlikely to be kept), and not measurably less. The check pass keeps a second copy of the layer weights
in memory (1.5B about +1.5 GB, 0.5B about +0.6 GB).

---
