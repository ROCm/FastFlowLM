<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->
<!-- Portions of this file consist of AI-generated content. -->

# exaone_npu

EXAONE-3.5-2.4B-Instruct: 30 layers, hidden 2560, SwiGLU FFN 7168, 32 query / 8 K-V heads of 80, RMSNorm,
rope (theta 1e6, llama3 scaling), tied embeddings, vocabulary 102400. The layer matrices are all Q8_0
(`exaone3.5-q80:2.4b`) or all Q4_K (`exaone3.5:2.4b`), read from the package; `lm_head` is Q8_0 in both, and the
norms and the embedding table are BF16. The dimensions are checked at load (`exaone_npu_def.hpp`), because the
kernels are built for them.

## Kernel slots

| Slot | `FLM_Xclbin/EXAONE3_5` unit | Used for |
|---|---|---|
| `layer.xclbin` | `decoding` (`MODEL_TYPE=EXAONE_2_4B`, or `EXAONE_2_4B_Q4K`) | one decode token: all layers, then `lm_head` |
| `dequant_mm.xclbin` | `prefill_mm` | prefill matmuls: q/k/v, o, up and gate, down |
| `attn.xclbin` | `attention_prefill` | prefill attention (bfp16 q, K and V^T) |
| `exaone.switches` | `prefill_switches` | control-packet switches between the two prefill kernels |

## Decode

One run holds all 30 layers; with preemption on, one run per layer. The embedding row is read from the BF16 table
mapped from `model.q4nx` (`MADV_RANDOM`). The tied `lm_head` is a Q8_0 copy of that table.

## Prefill

`decoder/exaone_cpu_decoder.cpp` runs the norms, rope and residuals on the host and hands each matrix product and
attention to `exaone_prefill::npu_projections`. Prompts go in pieces of at most 2048 rows. Pieces below 160 rows
stay on the host, which is faster than the NPU's fixed launch cost there.

- The matmuls read the decode layer's weight buffers in place (`exaone_acc16.hpp`). Q4_K uses the shared
  `dequant_mm_bfp16_acc16_512x1024` (`SHARE`) kernel and the `prefill_switches_q4k` switches.
- Each layer's K and V cache has a packed bfp16 copy in buffers of its own. It is extended as the context grows and
  dropped past the point where a restore or a new conversation rewrites the cache.
- Attention runs in the matmul's hardware context: one runlist of switch in, attention, switch back
  (`exaone_launch.hpp`). A window always starts with a cold load, so a failed one is not carried into the next.
  On HRX the window is one executable whose entry points share the matmul's context (`CONTEXT_MODE_REUSE`).
  Preemption and `EXAONE_NO_SWITCH=1` use `attn.xclbin`'s own context.

The K/V rows the host computed are then copied into the NPU's cache, so decode and saved states see one cache
(`cpu_kv_length` tracks how many rows the host copy still matches).

## Host constants that must match the kernels

| Host | Kernel |
|---|---|
| `exaone_desc` dimensions | `decoding/models/exaone-2.4b.h`, `exaone-2.4b-q4k.h` |
| `exaone_desc::QKV_PAD` (256 zero rows between V and Q) | the decode kernel's 1536-element K-V chunk |
| `UP_GATE_OUTDIM_REORDER` (512) | the decode kernel's up/gate interleave |
| RTP addresses in `gen_attention` | `attention_prefill/host/seq_gen.hpp` |

## Debugging

- `EXAONE_PROF=1`: time and dispatches per prefill stage, printed after each piece; the steps of a decode token,
  printed every 32 tokens.
- `EXAONE_NO_SWITCH=1`: attention in its own hardware context.
