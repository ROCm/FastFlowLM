<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe_gather — the prefill MoE's gather into the token pool

`pool[8 q + r] = x[token r of set q]` for the sets q of a table: the expert jobs' x rows, each a
data-dependent token of post_attn_norm, into data-dependent 8-row sets of the pool. No CPU copy.

One core a column (row 2) steers; the rows pass through it (never touched by the kernel):
- per set: 8 control packets write the addresses of a chained set of shim MM2S 2 BDs (16..31,
  two sets alternate), one more pushes it: the 8 rows come to core S2MM 0 (one BD, BD iteration
  2 over two 32 KB slots);
- then the set's pool address into shim S2MM 0 BD 8 + i % 8, its push, and the 32 KB set
  (packet ids 16 control, 17 data). Set i's reads are in flight while set i - 1 goes out.
- The counts are in the table (per column: sets n >= 1, scratch set, then [pool set, 8 tokens]
  per set): one app serves every call. Iteration 0 sends a set of nothing to the scratch set
  (the MM2S data BD starts at slot 1). The last push asks a token; the sequence waits for it.

Config: `D`, `SETS` (sets of a column a call; 352: 8448 pool rows a call).

Measured (2026-11-20, `make test`): every set right, nothing written outside; 1056 sets (8448
rows) 610-644 us = 13.1-13.9 M rows/s; 3 sets 40 us. ~3,600 calls, no hang.

---

# moe_gather_mxint8 — the prefill MoE's gather into the token pool, MXINT8 rows

A copy of `moe_gather` for MX36 rows (the dqmm_mxint8 x edge): `pool[8 q + r] = x[token r of set q]`.
A row is D / 32 units of 36 B (4 x `[E8M0][8 int8]`, E written 4 times), `ROW_BYTES = 36 D / 32`
(2304 B at D 2048). The core never reads the bytes: only the row size changed (`ROW_WORDS` in the
design; D must be a multiple of 128). The steering, BDs, locks, table and sequence are those of
`moe_gather` (see its README).

Buffers: x `[tokens][D / 32][36]`; pool `[sets][8][D / 32][36]` (plus the scratch set);
tab `[COLS][TAB_COL_WORDS]` int32 (as `moe_gather`).

Config: `D`, `SETS` (as `moe_gather`).

Test: `make test` (x rows from `common/mxint8_ref.hpp` quantize + pack36 of random fp32; byte compare
of every pool row; rows outside the sets must keep 0xa5). Results: NOTES.md.
