<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Gemma3/prefill_attention_DH256 (gemma3 copy of generic_prefill_attention, DH 256, GQA 1:2)

A copy of `FLM_Xclbin/generic_prefill_attention/attention_DH_256_GQA_1_2` (shared by several models; that folder stays as it
is), to try the rounding and the bfp16 multiplies of the prefill attention for gemma3:4b. **The four gemma3 4B models (gemma3:4b, medgemma:4b, medgemma1.5:4b, translategemma:4b) load the
`GEMMA3_4B_RNE` build as `attn.xclbin`** (accuracy trial; the engine and RTP addresses are unchanged). The
build `GEMMA3_4B` is the original's source: the engine gives byte-identical logits with it and with the shipped
`attn.xclbin` (128 and 1024-token prompts, 2 prefills + 20 decode steps).

## Variants (`MODEL_TYPE` suffixes)

| build | Q.K and P.V | rounding |
|---|---|---|
| `GEMMA3_4B` (A) | bf16 `aie::mmul` emulated through bfp16 (`AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`): both operands converted inside every multiply | the core's default (floor) |
| `GEMMA3_4B_RNE` (B) | as A | `aie::set_rounding(conv_even)` at kernel entry (`ATTN_ROUND_EVEN`) |
| `GEMMA3_4B_BFP_RNE` (C) | native `aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8>` with `mac(A, op_transpose(B))` (`ATTN_PURE_BFP16`): Q and K tiles as stored (their blocks run along the head dim, the reduction), S tiles converted once a call, each V tile transposed 8x8 so its blocks run along the keys | round half to even |
| `GEMMA3_4B_BFP` (D) | as C | floor |

`calculate_l` (the row sums of P) still uses the emulated bf16 multiply in every variant.

The bitstream rule writes `rtp_addresses.txt` and stops when `L_begin` / `L_end` / `window_size` are not at 61568 / 11904 /
61600, the addresses `FLM_DLL/detail/mha/mha_detail.hpp` writes for `mha_d256_q2` (the engine's shared MHA module), and when a
core program is over 16 KB. All four builds keep those addresses; programs 6.9-7.4 KB (the native builds are ~500 bytes
smaller).

## Results (2026-11-30, gemma3:4b engine, Strix Halo, Performance mode, Peano 22.0.0.2026090201)

**C gives the same bytes as B, and D the same as A** (engine logits of 3 x 50 prefills): the emulation already converts the
operands to bfp16 with the core's rounding mode and runs the same native multiply, so doing it explicitly changes where the
conversion runs, not the numbers. Only the rounding changes them.

Against exact attention on the same inputs (the engine's host attention, fp32, which matches fp64 to cos 0.999998;
4 rows x 8 heads x 34 layers):

| | 128-token prompt: cos min / mean, layers below 0.99, largest mean err / mean abs err | 1024 tokens: same |
|---|---|---|
| A, D (floor) | 0.718 / 0.960, 19, 0.95 | 0.789 / 0.968, 19, 0.96 |
| B, C (round half to even) | 0.932 / 0.989, 10, 0.11 | 0.967 / 0.992, 10, 0.10 |

Worst layers, 128 tokens, A -> B: layer 9 0.842 -> 0.970, 11 0.718 -> 0.932, 12 0.910 -> 0.969, 28 0.900 -> 0.949, 29
0.915 -> 0.968. What is left is the block format itself: a small value (the first token's V, a small probability next to
P = 1) loses its bits next to a large one in its block of 8. The hi + lo split (corelib: 3 bfp16 products) is the known fix.

Mean negative log-likelihood of the true continuation of book text (three passages; BOS + text, no chat template):

| | 100 forced decode tokens, mean of 9 cases (prefixes 128 / 256 / 512) | 50 tokens scored by prefills only, passages 0 / 1 / 2 |
|---|---|---|
| A, D (floor) | 2.980 | 2.823 / 2.932 / 3.227 |
| B, C (round half to even) | 3.037 | 2.984 / 3.072 / 3.216 |
| exact (host attention) | 3.053 | 3.021 / 3.021 / 3.276 |

The closer the attention is to exact, the higher this score, in both tests. Which one is closer to the model needs a reference
outside the engine (the original weights on a CPU, or llama.cpp with a GGUF, on the same text); one guess to test: other
roundings of the engine (the host's fp32 -> bf16 truncation in the norms and residual adds, decode attention with floor)
push the other way and the floor in this kernel partly cancels them.

Prefill time does not change (median of 3 rounds, ms; 128 / 256 / 1024 / 4096 tokens): A 376 / 389 / 843 / 2976, B 375 /
388 / 860 / 2978, C 380 / 381 / 861 / 2966, D 376 / 383 / 858 / 2964. At 128 tokens the attention kernel is ~8 ms of the
prefill (the two context switches a layer around it are ~170 ms); this first native version also converts each Q tile once
per pass instead of once per Q block.

## Kernel contract (plan section 3)

| # | item | state |
|---|---|---|
| 1 | Peano, program <= 16 KB, conv_even | yes; 7.4 KB max; conv_even in B and C |
| 2 | own folder, standalone test, stub build | own folder; tested in the engine against exact attention (the unit's `host/` test is unchanged); no stub build yet |
| 3 | `--aie-generate-txn` + `make_package.py` | not yet (plan Phase 4) |
| 4 | at most 5 buffer arguments | 3 (o, q, k/v), as the original |
| 5 | runs on today's engine path first | yes: same slot, same RTP addresses as `attn.xclbin` |
| 6 | no zeroed `.bss` / leftover data | ping / pong flags in `.data` (`AIE_PERSIST_ZERO`), as the original |
| 7 | locks acquire >= n, no cross-column chain | unchanged from the original |
| 8 | every shim task waited | unchanged (the engine's `mha` sequence) |
| 9 | RTP addresses in `rtp_addresses.txt` | yes, and checked against the engine's constants at build time |
