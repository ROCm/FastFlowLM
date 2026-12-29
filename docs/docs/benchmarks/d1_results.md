---
layout: docs
title: Decision d1
parent: Benchmarks
nav_order: 20
---

## ⚡ d1:2b on the NPU

Accuracy and latency of `d1:2b` (LiquidAI/d1-2B revision `8d1a2371`, package D1-2B-NPU2) served by FastFlowLM 1.0.17.

> **Note:**
> - AMD Ryzen AI MAX+ PRO 395 (Strix Halo, XDNA 2 NPU), 128 GB, Ubuntu 24.04, XRT, FLM's default NPU power mode (Performance).
> - Latency is per request over HTTP on an otherwise idle machine, median of 7 (32,739 tokens: median of 3).

### Accuracy against the upstream BF16 model

Same top answer as the upstream BF16 model run with its own code, on 135 requests covering every question type, with
and without pictures:

| Requests | Answers | Same answer | Ties excluded |
|---|---:|---:|---:|
| Text only (111 requests) | 264 | 96.2% | 97.2% |
| With pictures (24 requests) | 106 | 96.2% | 97.1% |

Counted as for `d1-omni:2b` below. All read-outs (`text`, `number`, `date`) and single boxes agree; of the 14 misses,
four are near-tie yes / no or choice answers, one is a score, six are estimates (44 of 50 agree) and three are box
lists (9 of 12 agree). The estimates move by a bin or two when the weights are rounded to bfp16: the BF16 model run on
the CPU agrees on all 50, the same model with its weights rounded to bfp16 misses 5 (4 of them the same as on the NPU). The answer probabilities
differ from the reference by about 0.01 on average.

The package stores the weights pre-packed in bfp16; loading the BF16 weights instead and packing them at load time
gives bit-identical answers. As for `d1-omni:2b`, answers repeated 10 times (up to 22,359 tokens, with pictures), in
any order, under 8 clients that hang up at random and next to a chat model are bit-identical, and the XRT and HRX
builds give bit-identical answers.

### Latency

| Request | Input tokens | Median latency |
|---|---:|---:|
| 1 question | 59 | 81 ms |
| 1 question | 121 | 82 ms |
| 4 questions (the refund example) | 190 | 85 ms |
| 5 questions | 1,199 | 225 ms |
| 5 questions | 2,107 | 374 ms |
| 16 questions | 2,692 | 457 ms |
| 5 questions | 5,844 | 0.99 s |
| 5 questions | 11,315 | 2.18 s |
| 1 question | 32,739 | 8.98 s |
| a 639 × 480 picture, 3 questions (choice, estimate, box) | 462 | 194 ms |
| an 800 × 600 picture, 5 questions | 884 | 307 ms |
| a 640 × 480 picture, 20 questions | 1,625 | 417 ms |

The backbone and the vision tower are the same shape as `d1-omni:2b`'s and run the same NPU kernels, so latency
matches `d1-omni:2b` at the same number of input tokens. The server is ready about 2 s after start. Resident memory:
3.1 GB after loading, about 4.0 GB in use and up to 4.6 GB with 32,768-token requests in the mix.

## ⚡ d1-omni:2b on the NPU

Accuracy and latency of `d1-omni:2b` (LiquidAI/d1-Omni-2B revision `a0b7ef8e`, package D1-Omni-2B-NPU2) served by
FastFlowLM 1.0.16.

> **Note:**
> - AMD Ryzen AI MAX+ PRO 395 (Strix Halo, XDNA 2 NPU), 128 GB, Ubuntu 24.04, XRT, FLM's default NPU power mode (Performance).
> - Latency is per request over HTTP on an otherwise idle machine, median of 7 (1-question rows: median of 5; 32,768 tokens: 3).

### Accuracy against the upstream BF16 model

Same top answer as the upstream BF16 model run with its own code, on 165 requests covering every question type, with
and without media:

| Requests | Answers | Same answer | Ties excluded |
|---|---:|---:|---:|
| Text only (111 requests) | 264 | 98.5% | 99.6% |
| With pictures, audio clips or spoken questions (54 requests) | 199 | 96.5% | 96.9% |
| of which audio clips and spoken questions (27 requests) | 84 | 100% | 100% |

An estimate (`number` with `range`) counts as the same answer within 5% of the reference interval's width, a box at an
overlap (IoU) of 0.9 or more. All yes / no, choice and score answers with pictures or audio agree (one choice is a near
tie); the misses with pictures are one count estimate, one single box of 21 and four box lists of 12. The answer
probabilities differ from the reference by about 0.01 on average.

The answers do not depend on what else the server does: every request repeated 10 times (up to 32,768 tokens, with
pictures and audio), in any order after other requests, during a 20-minute run of 8 clients that hang up at random, and
next to two chat models in the same server gives bit-identical answers. The XRT and HRX builds give bit-identical
answers.

### Latency

Text:

| Request | Input tokens | Median latency |
|---|---:|---:|
| 1 question | 59 | 80 ms |
| 1 question | 121 | 81 ms |
| 1 question | 1,027 | 211 ms |
| 5 questions | 1,199 | 225 ms |
| 1 question | 2,137 | 351 ms |
| 5 questions | 2,107 | 373 ms |
| 16 questions | 2,692 | 458 ms |
| 1 question | 4,234 | 673 ms |
| 5 questions | 5,844 | 0.99 s |
| 1 question | 8,431 | 1.41 s |
| 5 questions | 11,315 | 2.19 s |
| 1 question | 16,820 | 3.41 s |
| 1 question | 32,768 | 8.99 s |

Pictures and audio:

| Request | Input tokens | Median latency |
|---|---:|---:|
| a 639 × 480 picture, 3 questions (choice, estimate, box) | 462 | 177 ms |
| an 800 × 600 picture, 5 questions | 884 | 310 ms |
| a 640 × 480 picture, 20 questions | 1,625 | 419 ms |
| a 4 s clip as a waveform, 2 questions | 113 | 123 ms |
| a 4 s clip, 3 questions | 152 | 110 ms |
| a speech recording (WAV file), 3 questions | 220 | 122 ms |
| 1 spoken question | 63 | 115 ms |
| a 640 × 480 picture and a spoken order, 6 questions | 644 | 276 ms |

No tokens are generated, so a request's time follows its input tokens rather than the number of questions: 16
questions in 2,692 tokens take 458 ms, 1 question in 2,137 tokens 351 ms. On top of its tokens, a 639 × 480 picture costs about 90 ms (decoding and the vision tower: 177 ms against 90 ms for text of the same
462 tokens) and a 4 s clip sent as a waveform about 55 ms (reading its 64,000 numbers, resampling and the audio
encoder). The first request after `flm serve` is ready takes 233 ms (steady state 83 ms).

Resident memory of the server: 3.2 GB after loading, about 4.2 GB in use and up to 4.9 GB with 32,768-token requests in
the mix; 1,500 requests each of text, pictures, audio and hung-up connections add nothing.

### FastFlowLM v1.0.18 speedup (`d1-omni:2b` and `d1:2b`)

Measured on AMD Ryzen AI 9 HX 370 (Strix Point, 50 TOPS / 57 GB/s roof), Ubuntu 24.04, XRT, default Performance power
mode (`SHARE_Q4_0` + compact `act == 7` GLU, 32-core `attn_gqa4` set-mask attention, zero-bubble 2K pipeline):

| Workload | Input tokens | `d1-omni:2b` (median) | `d1:2b` (median) | % Roof (50 TOPS) |
|---|---:|---:|---:|---:|
| 1 question, 1K text (HTTP) | 960 | 117 ms | 120 ms | 48–49% |
| 1 question, 2K text (engine / HTTP) | 2,040 | **204 ms** eng / **210 ms** HTTP | **210 ms** HTTP | **61.0% eng** / 59.0% HTTP |
| 5 questions, 2K text with pointer readouts (HTTP) | 1,946 | 242 ms | 241 ms | 49% |
| 1 question, 4K text (HTTP) | 4,029 | 478 ms | 475 ms | 53% |

Before this change (the v1.0.17 engine, same machine), 1 question took 337 ms on 1,983 tokens of text and 729 ms on
4,029 tokens (`d1:2b`: 339 and 731 ms), so v1.0.18 is 1.5–1.6× faster on text. Resident memory drops from about 3–4 GB
to ~1.1–1.3 GB (`d1-omni:2b`) and ~1.0–1.1 GB (`d1:2b`). The linear layers now run in 4-bit (Q4_0) blocks, converted
from the package's weights at load (`D1_NO_Q4_0=1` keeps bfp16): on text, picture and audio requests checked against
the v1.0.17 engine, `d1-omni:2b` gives the same answer for 17 of 18 questions (the other is a three-way near-tie
score) and `d1:2b` for 16 of 16, with answer probabilities about 0.02 apart on average.

## ⚡ d1-omni:600m on the NPU

Accuracy and latency of `d1-omni:600m` (LiquidAI/d1-omni-600M revision `02b55d70`, package D1-Omni-600M-NPU2) served
by FastFlowLM 1.0.17.

> **Note:**
> - AMD Ryzen AI 9 HX 370 (Strix Point, XDNA 2 NPU), Ubuntu 24.04, XRT, FLM's default NPU power mode (Performance).
> - Latency is per request over HTTP on an otherwise idle machine, median of 7.

### Accuracy against the upstream FP32 model

Same top answer as the upstream model run in float32 with its own code, on 235 requests covering every question type:

| Requests | Answers | Same answer | Mean KL |
|---|---:|---:|---:|
| Text only (133 requests) | 294 | 98.98% | 0.0025 |
| With pictures (54 requests) | 106 | 100.00% | 0.0066 |
| With an audio clip (48 requests) | 99 | 97.98% | 0.0024 |

Every answer that differs (three text answers and two with an audio clip) is a close call for the upstream model
too: its top two options are at most 0.054 apart (within 0.05 in 4 of the 5). Picture questions near a tie can still
change answer: on upstream's example picture of two cats ("How many cats are there?", one / two / three or
more) upstream in float32 answers two (0.53) over three or more (0.36), and this package three or more (0.58) over two
(0.31); the difference comes from the 8-bit vision tower.

Answers repeated 10 times, in any order after other requests and under clients that hang up at random, are
bit-identical.

### Latency

Each question is read in its own pass over the state, so a request costs about one pass per question:

| Request | Positions per question | Median latency |
|---|---:|---:|
| 1 question, short text | 44 | 28 ms |
| 5 questions, short text | 107 | 51 ms |
| 1 question | 893 | 49 ms |
| 1 question | 1,817 | 85 ms |
| 5 questions | 1,823 | 393 ms |
| 1 question | 7,295 | 376 ms |
| 1 question | 15,875 | 1.19 s |
| a 640 × 426 picture, 5 questions | 280 | 125 ms |
| a 2560 × 1704 picture (tiled), 5 questions | 1,816 | 543 ms |
| a 4 s clip, 3 questions | 82 | 98 ms |
| a 30 s clip, 3 questions | 403 | 153 ms |

Resident memory of the server: 0.3 GB after loading (the vision tower and the audio encoder load on their first
request), about 1.8 GB in use.

## ⚡ d1:3b on the NPU

Accuracy and latency of `d1:3b` (LiquidAI/d1-3B revision `05b80faf`, package D1-3B-NPU2) served by FastFlowLM 1.0.17.

> **Note:**
> - AMD Ryzen AI MAX+ PRO 395 (Strix Halo, XDNA 2 NPU), 128 GB, Ubuntu 24.04, XRT, FLM's default NPU power mode (Performance).
> - Latency is per request over HTTP on an otherwise idle machine, median of 7 (30,027 tokens: median of 3).

### Accuracy against the upstream FP32 model

Same top answer as the upstream model run in float32 with its own code, on 160 requests covering every question type
(yes / no, choice and score; one or many questions, long states, pictures):

| Requests | Answers | Same answer | Ties excluded |
|---|---:|---:|---:|
| Text only (129 requests) | 351 | 96.9% | 98.8% |
| With pictures (31 requests) | 111 | 99.1% | 99.1% |

A tie is an answer whose reference leads its runner-up by less than 0.05. Of the confident answers (a lead of 0.20 or
more) one flips, a text yes / no question. The answer probabilities differ from the reference by about 0.02 on average.
For comparison, the d1-3B Q4_K_M GGUF weights run in float32 give the same top answer on 97.1% of the answers without
ties (this package: 98.9%): the layers the GGUF keeps at higher precision are run from its Q8_0 file in bfp16.

Answers do not depend on what else is in a request or on the server: during a 10-minute run of 4 clients that send
text and pictures, invalid requests and requests they hang up on, all 1,401 finished answers are bit-identical to the
same requests sent alone; the same holds with a chat model served and used next to `d1:3b`. The XRT and HRX builds
give bit-identical answers. On Windows (Ryzen AI 9 HX 370) the answers differ slightly from these (by 0.006 on average; only near ties
change their top answer), with the same accuracy: 98.6% without ties and no confident answer flipped.

### Latency

| Request | Input tokens | Median latency |
|---|---:|---:|
| 1 question | 57 | 121 ms |
| 1 question | 107 | 123 ms |
| 4 questions | 238 | 128 ms |
| 5 questions | 1,138 | 339 ms |
| 5 questions | 2,038 | 472 ms |
| 16 questions | 2,751 | 711 ms |
| 5 questions | 5,738 | 1.66 s |
| 5 questions | 11,138 | 3.94 s |
| 1 question | 30,027 | 20.3 s |
| a 640 × 480 picture, 3 questions | 321 | 358 ms |
| an 800 × 600 picture, 5 questions | 372 | 351 ms |
| a 640 × 480 picture, 20 questions | 744 | 557 ms |
| a 1920 × 1080 picture, 3 questions | 854 | 730 ms |

A request's time follows its input tokens. Above about 8,000 tokens most of it is attention over the long state (at
30,027 tokens, 15 of the 20.3 s). On top of its tokens, a picture costs its pass through the vision tower: 358 ms for a
640 × 480 photo with 3 questions, against 128 ms for 238 tokens of text.

Resident memory of the server: 4.5 GB after loading and up to 6.5 GB with pictures and long requests from 4 clients.
