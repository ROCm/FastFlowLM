<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe_gather_mxint8: notes

The op copies expert rows of x into the token pool: `pool[8 q + r] = x[token r of set q]`. x and pool rows are MX36
(D / 32 units of 36 B: 4 x [E][8 int8], the dqmm_mxint8 edge), 2304 B a row at D 2048. The core never reads the bytes.
Edge contract (W3): moe_gather_mxint8 (x36 rows by expert) -> dqmm_mxint8 jobs -> y/h -> moe_combine_mxint8 (fp32 accumulate, bf16 h out).

All numbers: us a call, HW, D = 2048, test exe: a runlist of 4 calls, time / 4, best of 20, unless a line says something else.

## 1. Programs

| Program | Cores | PM (largest) | Serves |
|---|---|---|---|
| `moe_gather_mxint8` | 3 (one a column, row 2) | 1760 B | every call: 1 .. SETS sets a column (SETS 352: 8448 pool rows a call) |

Lineage:

| Date | Change | Result |
|---|---|---|
| 2026-11-23 | Copy of `moe_gather`; `ROW_WORDS = D / 32 * 33 / 4` (MX33 row) | bit-exact, all cases PASS |
| 2026-11-24 | MX36 rows: `ROW_BYTES = D / 32 * 36`, `ROW_WORDS = D / 32 * 9`; test packs with `mxint8_ref::pack36` | bit-exact, sets 3, 4, 64, 100, 1024, 1056 PASS |

## 2. Progress log

- 2026-11-23: MX33 copy of `moe_gather`. DDR bound, 0.58x the bf16 time at 1056 sets.
- 2026-11-24: MX36 edge (the dqmm_mxint8 x format). Steering, BDs, locks, table and sequence unchanged. HW PASS.
  A/B with the MX33 build and the bf16 twin in one session (section 3).
- 2026-11-29: Single-uC sequence bundling in both `moe_gather_seq.hpp` and `moe_gather_mxint8_seq.hpp` (verified 2026-11-29, HW run).
  Prologue (`BD_TABLE` + `BD_POOL` templates) runs as one `DES_SYNC` + queue pushes per column; the 8-row `BD_ROW` template
  writes once per column; the steering loop bundles all `Read32 + Write32D + Write32` ops of up to 48 rows into one uC job
  (150 uC jobs -> 10 jobs). Small-L time drops by 42 %: `bf16` sets 3/4/64/100/1024/1056 `39.8/40.1/70.6/93.5/622.3/631.3 -> 23.0/23.4/64.8/87.8/603.2/616.4 us`;
  `mxint8` `39.1/39.2/53.2/67.2/373.3/384.4 -> 22.2/22.5/48.2/62.5/368.1/371.6 us`. Bit-exact (`make test` PASS for both packages).

## 3. Speed today

A/B 2026-11-24, one session, two passes, best of the two (`$W/ab.log` of agent W2-moe). bf16 = `moe_gather`, old = MX33 build.
L column: the pool rows of a prefill MoE round are about 8 L (top 8), so sets = L.

| L (sets, rows) | bf16 us | MX33 us | MX36 us | MX36 GB/s (read + write) |
|---|---|---|---|---|
| 1 (3, 24) | 39.4 | 39.1 | 39.2 | launch bound |
| 64 (64, 512) | 69.8 | 51.1 | 52.5 | 45 |
| 1024 (1024, 8192) | 608.2 | 351.3 | 373.1 | 101 |
| 4096 (4 calls of 1024) | 2433 (4 x) | 1405 (4 x) | 1492 (4 x) | derived, not one call |

- MX36 / MX33 = 1.06 at 1024 sets: the row is 36 / 33 = 1.09x the bytes. MX36 / bf16 = 0.61.
- L 4096: one call holds at most 8448 rows; the engine runs about 4 rounds. The value is 4 x the 1024-set call.

## 4. What limits the speed now

- 1024 sets: DDR. 8192 rows x 2304 B read + write = 37.7 MB in 373 us = 101 GB/s (DDR model write 108 GB/s, read
  137 GB/s: 94 % of the write model). bf16 twin: 67 MB in 608 us = 110 GB/s.
- 3 sets: about 22.2 us (`mxint8`) / 23.0 us (`bf16`) after uC job bundling (was 39 us with 150 separate uC jobs; verified 2026-11-29, HW run).
- Trace: not taken. `make trace` builds the design's Python runtime sequence; this op's C++ sequence writes the
  core-computed DDR addresses into shim BDs (`rtp_write_bd_address`). The Python sequence has no equivalent, and the
  twin has no trace either. The bound above comes from the byte count and the DDR model.

## 5. Tries that did not work

- None in this op. The core does no compute, so a kernel or asm change cannot help.

## 6. Open items

- Rerun (`rerun` metadata): not set. The op is not rerun-safe: the in_prod lock ends at 2 and the shim BD iteration
  parity of the next call depends on the set count of the call before. A rerun needs a fixed end state (as the twin).
- Mixed runlist with the bf16 twin: not run. Mixed with dqmm_mxint8 jobs and moe_combine_mxint8: `test_moe_pool`
  of moe_combine_mxint8, L 8, 256, 2048, 1 .. 20 rounds, all PASS bit-exact (2026-11-24).

- L 4096 in one call: needs SETS > 352 (a mem tile or pool size choice; the engine splits into rounds today).

## 7. Known faults and limits

- No hang in the 2026-11-24 runs (4 test runs, sets 3 .. 1056, runlists of 1 and 4 calls, 20 iterations each).

- D must be a multiple of 128 (ROW_WORDS whole BD words).

## 8. Engine change list

- x (post_attn_norm out) and the pool are MX36 rows: `[tokens][D / 32][36]`, `[sets][8][D / 32][36]`. Pool size:
  `(pool rows + 8) x 2304 B` (the scratch set). The table and the host calls are those of `moe_gather`:
  `table_column(tab, c, n, scratch_set)`, `sequence(seq, Bind x, Bind tab, Bind pool)`, `metadata(x, tab, pool)`.

## 9. How to build, test, trace; where the detail is

- `make -C moe_gather/mxint8 package host`, then
  `flock /tmp/npu_hw.lock build/test_moe_gather_mxint8.exe --package build/pkg --sets 3,64,1024 --iters 20`.
- `make test`: default sets; byte compare of every pool row; rows outside the sets keep 0xa5.
- The whole MoE through the pool: `moe_combine/mxint8/host/test_moe_pool.cpp`.
- Design: `iron/moe_gather_mxint8_design.py`; sequence: `host/moe_gather_mxint8_seq.hpp`; steering: README of `moe_gather`.
