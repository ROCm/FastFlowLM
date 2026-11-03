# attn_prefill — prefill attention (causal, L rows at pos, all 12 cores)

```
out[L][16][256] = sigmoid(gate) * softmax(q K^T / 16, causal) V    token t at cache row pos + t
```

FLM_Xclbin_AIE4 `gated_attention`'s 12-core prefill (attn_prefill image),
made position-independent, on the shared per-block math of
`attn/kernel/attn_core.hpp`. The cache must already hold this chunk's
k and v (qk_norm_rope writes them).

## Floorplan

An item is (group n of 4 tokens, kv head g). Column c takes groups n = c, c+3,
.. (all KV_HEADS heads, g inner); core r of the column takes token 4n + r; the
mem tile broadcasts each 64-key block of the item's K / V prefix to the four
cores. A core computes the GROUP = Q_HEADS / KV_HEADS q heads of its kv head.
The numbers below are the default config (Qwen3.6-35B: KV_HEADS 2, GROUP 8).

```
shim c MM2S 0 / 1: K / V prefix of each item -> mem S2MM 0 / 1 (2 block slots) -> MM2S 0 -> all 4 cores' S2MM 1
shim c MM2S 2: pos, then q of the column's items (one strided BD) -> mem S2MM 4 (2 item slots) -.
shim c MM2S 3: gate of the column's items (one strided BD)         -> mem S2MM 5 (2 item slots) -+-> MM2S 1/2/3/5 -> core r S2MM 0
core r MM2S 0 -> 8 heads x 256 out -> mem S2MM 2/3/6/7 -> MM2S 4 (cores 0..3 in turn) -> shim c S2MM 1 (one strided BD)
```

Blocks wholly after a core's token are taken and given back without work.
Blocks are summed in runs of 8 from zero, each run merged into the token's
partial (`merge_partial`, attn_core.hpp): the AIE4's biased fp32 adds would
otherwise drift linearly with the prefix (6.6e-2 rel L2 at 30k keys; 9.1e-3
with runs).

## Position independence

The sequence is built per L. Each item's prefix is two transfers:

- **A**: blocks [0, P), P = pos / 64 — start fixed (head base), length P blocks
  (pos-dependent, the same for every item; 0 is a legal zero-length BD);
- **B**: blocks [P, P + m_n), m_n = (4n + 66) / 64 + 1 (enough for every
  pos % 64) — start pos-dependent (the same for every item), length fixed per item.

Core (0, 0) gets the K / V base addresses (`rtp_write_bd_address` of column
0's A-BDs), kv_rows and pos; it writes A's length and B's starts (64-bit add,
the BD's upper word bits kept) and releases `ap_bdw_lock_0_0`. The uC waits for
it, copies the words into every column's A-BDs and its `SLOTS` (1) B-BDs per
head (READ_32 / WRITE_32_D), then per item writes the B-BD's static length
(WRITE_32) and pushes A and B. B carries a token; before rewriting a B-BD the
uC waits for the token of the item that used it (KV_HEADS x SLOTS items back).
K (and V) has 8 shim BDs (0..7, 8..15): an A and SLOTS B BDs of each kv head,
so KV_HEADS <= 4 with SLOTS 1. SLOTS 3 (the old value, 2 kv heads) added ~12
us a call (L 64 pos 0: 130 against 118 us) and no gain at large pos.

## More kv heads (Qwen3.5-4B: KV_HEADS 4, GROUP 4)

The engine gives its config (`make package CONFIG=.../attn_prefill.toml
OP_BLD=...`). One call does all kv heads. The kernel, the mem tile and the
sequence take GROUP, Q_WORDS and ITEM_WORDS from the config; BDW_LEN grows to
2 + 4 KV_HEADS words. The test makes its CPU reference from the config's
numbers. Its chain runs qk_norm_rope and attn with the 35B numbers, so the
Makefile gives them (TEST_OPS) only with the default config:

    make -C attn_prefill test CONFIG=/abs/qwen3_5vl_npu/config/attn_prefill.toml OP_BLD=/abs/bld \
        ARGS="--prefill 256@0,1024@0,64@16384 --max-l 16640"

`kernel/attn_prefill.cc` includes `../../attn/kernel/attn_core.hpp` (the
Makefile tracks it).

## Sequence

```cpp
#include "attn_prefill_seq.hpp"
attn_prefill::prefill(seq, L, kv_rows, gate_stride, pos, q, gate, k_cache, v_cache, out);
```

| Bind | layout |
|---|---|
| pos | int32 pos at word 0; 8 words read |
| q | [L4][Q_HEADS][256] bf16 (L4 = L rounded up to 4) |
| gate | L4 rows of `gate_stride` bf16 (35B: 9216, 4B: 10240 when it is qkv's gate: Bind at qkv + 4096 elements) |
| k_cache, v_cache | [KV_HEADS][kv_rows][256] bf16, rows 0..pos+L-1 valid |
| out | [L4][Q_HEADS][256] bf16 (rows >= L: garbage) |

The last items read whole blocks up to ~126 rows past pos + L4 (masked keys):
keep pos + L4 + 126 <= kv_rows, or the read runs into the next head / tensor
(read only).

## Measured on Peano (2026-11-02, `make test`, host/test_attn_prefill.cpp)

Random q, gate (qkv-like rows), K, V; rows past pos + L NaN; against the
test's CPU loop. us/call = a runlist of 4 calls / 4, best of 2.

| L | pos | 35B (KV_HEADS 2) us/call | 4B (KV_HEADS 4) us/call |
|---:|---:|---:|---:|
| 64 | 0 | 118 | 153 |
| 37 | 5 | 96 | 128 |
| 128 | 300 | 438 | 639 |
| 256 | 0 | 483 | 677 |
| 1024 | 0 | 4,105 | 6,126 |
| 256 | 1000 | 2,047 | 3,121 |
| 1024 | 1000 | 10,224 | |
| 1024 | 2000 | 16,402 | 25,493 |
| 64 | 16384 | hangs (see below) | 11,386 |
| 256 | 16000 | | 40,348 |

rel L2 3.2e-3 .. 6.0e-3. The 4B is ~1.5x the 35B: it has twice the items,
each with half the q heads, and the per-block cost (V transposes, DMA) does
not get smaller with GROUP.

Hangs (ERT_CMD_STATE_TIMEOUT, HWSCH_FAILURE), 35B only, intermittent, more
often at large pos (failed runs / runs): 64@4096 3 / 18, 64@8192 12 / 19,
64@16384 7 / 7, 1024@2000 4 / 9, the 6-case set (L <= 1024, pos <= 1000)
1 / 16, the default `make test` 0 / 22. SLOTS 1 and 3 hang alike. The 4B
config: 0 / 27 runs (64@8192 x 6, 64@16384 x 7, 1024@2000, 256@16000
included). Cause not known; it is not the A length (P >= 128 hangs and
passes on the same build).

## Measured on chess (2026-10-29, `make run_attn`, test/test_attn.cpp)

Random q, gate (read from [L][9216] rows: gate_stride 9216), K, V; rows past
pos + L NaN; against `cpux::attention`. us/call = a runlist of 4 calls / 4.

| L | pos | rel L2 | us/call |
|---:|---:|---:|---:|
| 37 | 5 | 3.2e-3 | 85.9 |
| 256 | 0 | 3.3e-3 | 328 |
| 1024 | 0 | 3.4e-3 | 2,648 |
| 256 | 1000 | 3.7e-3 | 1,288 |
| 1024 | 2000 | 3.8e-3 | 10,254 |
| 64 | 16384 | 5.9e-3 | 4,502 |
| 256 | 30000 | 9.1e-3 | 29,920 - 30,040 |

Compute-bound in the kernel: ~1,600 cycles per (64-key block, token) and a
3.1 k-cycle sigmoid-gated finalize per token (old engine: L = 1024 at pos 0
~2.7 ms/layer, the same). At pos 2000 every token streams ~40 blocks per head
from DDR as well (each column its own copy, ~130 GB/s): both limits meet near
10 ms. The way past it is a kernel that keeps 2-4 tokens per core against one
K / V block (V transposes and DDR traffic shared), not done here.

One run of the long-context set timed out once (ERT_CMD_STATE_TIMEOUT on the
L = 256, pos 30000 call, HWSCH_FAILURE, no uC report); three reruns and a
60 ms call (L = 512, pos 30000) passed. Not understood.
