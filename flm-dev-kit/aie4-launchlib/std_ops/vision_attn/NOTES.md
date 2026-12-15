<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# vision_attn: notes

> STATE 2026-11-18 (verified 2026-11-23, git + code grep): 1 program, `vision_attn_row`. Runtime sequence on uC 0 only
> (single-uC rule, user 2026-11-18, commit `b3be78ff9`; was one uC a column): the tokens of all shims go to column 0, the
> out pieces of the 3 columns are interleaved in one wait list. NOT measured after that change. Last speed (2026-11-14):
> S 129 47.5, S 1024 359.0, S 4096 4463, S 16384 66489 us (17.3 to 18.6 TFLOP/s at S >= 4096, 88 to 94 % of model).
> The tower test is `mm/bf16/host/test_vision.cpp` (the op `vision_mm` was merged into `mm`). Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Full text before 2026-11-23: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).

vision_attn computes the full (not causal) attention of one image in the vision tower:
`out = softmax(q k^T / sqrt(72)) v` for 16 heads of head dim 72 and S tokens. The rows are padded to R (a multiple of 256).
The op uses 12 cores. The engine calls it one time in each of the 27 vision blocks.
No limit on S (user rule, 2026-11-12): `MAX_ROWS` is gone. S up to 65536 ran (1.06 s, 18.7 TFLOP/s). Above that the limits
are of the platform (one launch above about 1.1 to 1.6 s times out) and of a BD field (S 638,976), not of the design (section 7).
All numbers: us a call, HW, 1 cold call + N reruns (N = 100; 20 from 2304 rows on), median of 5 runlists; the timed out is
equal to the cold out bit for bit. TFLOP/s = 4 x 16 x S x S x 72 flop / time.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `vision_attn_row` | each S | row form: the scores stay in the accumulators, P comes straight from them, y rows natural (no transpose); hand asm leaves; K / V^T through a FIFO in the mem tile; `rerun`; one-pass softmax with a rescale of a row between passes; the reference of a row comes from the host | main; the engine calls it |

- Removed 2026-11-12 19:16 (git history): `vision_attn` (64 q rows of a head against all key blocks; y^T in L1 and a transpose;
  C kernel). It was core bound: 1626 cycles a block.
- Entry points in `host/vision_attn_seq.hpp` (`namespace vision_attn_row`): `pack_block`, `padded_rows(S)`, `key_blocks(S)`,
  `q_bytes(R)`, `kv_bytes(S)`, `piece_rounds(S)`, `metadata(S, R, q, kv, out, o_row)` with `rerun = true`.
- Program memory: 14336 B of 16128 B (1792 B free, 2026-11-12); `STACK_BYTES` 4096.

## 2. Progress log

Rows 11-10 are the old program `vision_attn`; rows from 11-11 are `vision_attn_row`.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-10 | baseline | first Peano kernel, new test | S 256 344.3; S 1024 3883 (1.2 TFLOP/s); S 4096 56443 | - |
| 11-10 | steps A-E (old program): QK with K images loaded once, native bf16 exp2; PV on y^T in L1; finalize 4 rows a trip; `pv_pass` with two restrict pointers; skip padding blocks | kernel + host pack | S 256 344.3 -> 53.6; S 1024 3883 -> 568.4 (8.5 TFLOP/s); S 4096 56443 -> 8342 (9.3) | 6.4 to 9.1 x |
| 11-11 | new program `vision_attn_row` v1 | row form, asm leaves, K / V^T broadcast to 4 cores, one uC a column, `rerun`, one-pass softmax | S 1024 571.9 -> 414.5; S 4096 8358 -> 5466 (14.1 TFLOP/s); S 129 46.0 -> 57.0 | no transpose, no score copy |
| 11-11 | v2 | K / V^T FIFO of 16 key-block buffers in the mem tile; rounds split evenly over columns; reference = score of key 0 | S 1024 414.5 -> 350.6; S 4096 5466 -> 4514 (17.1 TFLOP/s) | FIFO 3-8 %; column 0 was 12 % over the mean |
| 11-11 | v3 | odd key block counts; word stores in `row_ref` | S 129 52.0 -> 48.6; S 513 204.2 -> 199.4 | 3 key blocks, not 4, at S 129-192 |
| 11-12 | FIX: softmax range (`rescale`) | `attn_s` / `attn_merge` give the largest sum l; after a pass with l above 2^-56 rows get y, l x 2^-(10.9 k) and the bias goes down 64 k | `300s` 47 of 128 units NaN -> PASS 105.8 us; `1024s` 248 of 256 NaN -> PASS 539.9; normal cases no cost | the check is in free slots |
| 11-12 | reference from the host | `pack_block` writes BIAS0 and -(score of key 0) into the q row | 834 cycles a unit less; no time change; PM 15904 -> 14336 B; L1 8 KiB less | room in PM for the rescale |
| 11-12 | no limit on S (user rule) | `MAX_ROWS` gone; `sequence()` checks BD fields (`check_base`, `KV_REPEAT_MAX`) | S 4352 .. 65536 PASS (17.0 -> 18.7 TFLOP/s) | no kernel change |
| 11-12 | out in pieces, a token each | out BD of a head on a column cut into pieces of `piece_rounds(S)` rounds (about 100 ms); ring of `COL_SEGS` BDs | S 39424: TIMEOUT -> PASS 383.6 ms; S 65536 PASS 1058.6 ms | the firmware stops a uC that waits about 0.36-0.4 s for one token |
| 11-12 | engine switch; old program removed | engine tower calls `vision_attn_row`: one app and runlist a (row count, key block count) | tower 4096 patches 407.8 -> 320.7 ms; 256 patches 17.6 -> 19.3 (27 more runlist submits) | faster from 1024 rows |
| 11-14 | final benchmark after `fill_idle` | no code change | S 129 47.5; 257 106.0; 1024 359.0; 4096 4463; 16384 66489 | no change (list-order effect at S 257 / 1024) |
| 11-18 | FIX: single uC (user rule, `b3be78ff9`) | sequence on uC 0; out pieces of all columns in one wait list | not measured | a per-column sequence hangs at random |

- General config 8 heads x head dim 76 (11-12, old | row us, all PASS): S 129 28.4 | 26.4; 257 68.1 | 53.1; 1024m 456.1 | 279.6.

## 3. Speed today

Final benchmark 2026-11-14 (before the single-uC change; 1 cold + 100 reruns, median of 5 runs, median of 3 rounds;
method in `../../BENCHMARK_2026-11-14.md`). `% of model` = the larger of (K / V GB/s / 120) and (TFLOP/s / 59).

| case | warm us | rerun us | min | TFLOP/s | % of model |
|---|---:|---:|---:|---:|---:|
| S 129 | 52.8 | 47.5 | 46.6 | 1.6 | 24 |
| S 257 | 112.0 | 106.0 | 104.2 | 2.9 | 36 |
| S 1024 | 363.6 | 359.0 | 357.5 | 13.5 | 68 |
| S 4096 | 4460 | 4463 | 4421 | 17.3 | 88 |
| S 16384 | 66458 | 66489 | 66404 | 18.6 | 94 |

Long S (2026-11-12, 1 cold + 10 reruns). K / V GB/s = `rounds x kv_bytes(S)` / time.

| S (rows R) | us | TFLOP/s | K / V read GB/s | K / V traffic | rel L2 (floor 1.65e-3) |
|---|---:|---:|---:|---:|---|
| 8192 | 16824 | 18.38 | 111.7 | 1.88 GB | 2.22e-3 |
| 16384 | 66449 | 18.61 | 113.1 | 7.52 GB | 2.23e-3 |
| 32768 | 264937 | 18.68 | 113.5 | 30.1 GB | 2.27e-3 |
| 65536 | 1058620 | 18.70 | 113.6 | 120.3 GB | 2.26e-3 |
| 8192a (range) | 28928 | 10.69 | 65.0 | - | 0 (out = v of the last key) |
| 16384s (range) | 105163 | 11.76 | 71.5 | - | 1.16e-3 (floor 1.13e-3) |

- The time grows as R x S. TFLOP/s rises from 17.0 to 18.7 (the fixed cost of a round is smaller against more key blocks).
- Numerics against fp64: cosine 0.9999976 to 0.9999995, rel L2 1.05e-3 to 2.18e-3 (bf16 out alone: 1.66e-3).
  rel L2 row / old 1.00 to 1.08. Range cases `m`, `s`, `a`: definitions and the full A/B table in [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 3.
- S 129 to 192 is 0.3 to 2.7 us slower than the old program was (run noise about 1.5 us).

## 4. What limits the speed now

- From 1024 rows on: the core and the DDR feed are bounds of about the same size. At R 8192 to 65536 the time is 94-98 % of
  both: 113 GB/s of K / V reads, 18.4 to 18.7 TFLOP/s.
- Core: about 930 cycles a block (64 q rows x 64 keys), fit of R 1024 and 4096. Leaf schedules: QK 283 + exp 148 + PV 302 +
  merge 74 = 807, plus calls. MMAC work 448 cycles (head dim 72 padded: QK 96 lanes, PV 128); the minimum is 338.
- Feed: K / V^T come from DDR one time a round through ONE shim channel a column (R / 256 times a head). The 3 columns run
  different heads, so each reads its own K / V. Floor: `rounds x kv_bytes / 120 GB/s` = 62.7 ms at S 16384.
- Small S (up to 256): launch, DDR and one round a head, 41 to 54 us; floor (model) 28 us. Removing 834 core cycles a unit did
  not change the time: small S is feed bound. Trace R 256 (11-11): STREAM 37 %, LOCK 13 %.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Old program: one uC a column (11-10) | a rerun runlist hangs at the first rerun | reverted |
| Old program: softmax fast path in place of the max pass | S 1024 568 -> 594 | keep the max pass (3 cycles a row) |
| PV as a plain row loop with one pointer | 17 cycles a row | two restrict pointers for a load / store pair |
| Reference = row max of block 0 (`aie::reduce_max`) | 1404 cycles a unit | the reference is the score of key 0 |
| 16-bit stores in `row_ref` | 1200 cycles a unit (read-modify-write) | 32-bit word stores |
| K / V^T straight from the shim, no FIFO | 3 to 8 % slower from 1024 rows | keep the FIFO in the mem tile |
| Warm runs of the one-core plain-XRT bench | wrong data (cosine 0.317) | only the cold run of a plain-XRT bench is valid |
| Inline `release(q)` before inline loads of q | Peano moved the release in front of the loads | keep the q reads in calls |
| Old program: trace of 4 cores + the mem tile | failed 4 of 6 runs | trace core 0 of column 0 only |
| `vmax_lt.fp32` with an accumulator half as source | assembler refuses | read the half with `vmul.f y, cm half, r0` (r0 = 1.0), max 6 cycles later |
| A zero tile in L1 for the first `attn_merge` | L1 full: 131076 of 131072 B | - |
| Rescale step 43.5 log2 units, multiply loop, `minsize` | 120 cycles a row and step; one unit of `1024s` still out of range | step 10.9, count from the exponent of l |
| `for (; k > 0; k -= 9)` | Peano calls `__muldi3` for the trip count (no stack size info) | `k -= min(k, 9)` |
| q on shim MM2S 2 (the other AXI interface) | no gain at small S | not landed |

## 6. Open items

1. Measure all S after the single-uC change (11-18).
2. Softmax range with no limit of a pass: a running max of the scaled scores in `attn_expn` (+64 cycles a block, +7 %) and a
   redo of a flagged block. Not built.
3. The feed: (a) K / V^T resident in the mem tile with a run-time repeat count (about -20 % at R 1024, model); (b) K and V^T
   on two shim channels; (c) 8 + 3 KiB of the 28 KiB of a key block are padding at head dim 72.
4. K / V of one head for the 3 columns from one DDR read (multicast): traffic to a third; then the core is the bound (65 ms at S 16384).
5. Kernel 930 -> about 800 cycles a block (stage the first image of `attn_qk` / `attn_mm` in the leaf before). Pays after 3 or 4.
6. Calls above about 1.1 s (S above about 65000): passes by groups of heads (`metadata(..., h0, h1)`). Not built: no engine call needs it.
7. The 4-step QK path (HEAD_DIM 90 to 94) has no HW result. HEAD_DIM % 64 >= 32 is not supported.
8. The host cost of the reference in `pack_block` (a dot of 72 a q row) is not measured in the engine.

## 7. Known faults and limits

- LIMIT, softmax range. P = 2^(scale (score - reference) - 100) is a bf16. Over a call the scores can grow 2775 log2 units above
  key 0. The keys of ONE pass (2 to 4 key blocks) can be at most about 214 log2 units above the row sum before that pass
  (pass 0: 228 above key 0). Above it the kernel sets ALL 64 rows of the unit to NaN (not silent). The `s` test data are near
  this limit: with other lists, 2 of 3 lists had one bad row on earlier builds of 11-12. The limit does not depend on S.
- LIMITS of S (no key limits S; R = S padded to 256; rows after S read as zeros):
  1. One launch: S 65536 (1.06 s) ran; S 81920 (about 1.65 s) and more fail with `ERT_CMD_STATE_TIMEOUT` (platform limit).
  2. The wait of a uC: about 0.36 to 0.4 s for one token. Solved by out pieces (`piece_rounds`, about 100 ms a piece).
  3. The 32-bit base offset of a shim BD: K / V of the last head passes 4 GiB at S 638,977; `check_base` throws first.
  4. 12-bit fields (K / V repeat count, out piece D2) and the 16-bit key block count are all behind limit 3.
- Limit. The out is bf16: rel L2 cannot go below 1.66e-3.
- A q buffer is changed only in the core (bias lane in a rescale): the host buffer can be used again.
- An app serves one (key block count, row count) pair: the sequence depends on `key_blocks(S)`.
- `bench_row/`: only its cold run is a valid test.

## 8. Engine change list

Done 2026-11-12: the engine (`qwen3_6_moe_vision.hpp`) calls `vision_attn_row`; one app and runlist a (rows, key blocks).
1. Package: program `vision_attn/vision_attn_row`, `vision_attn_seq.hpp`, `vision_attn_row_params.hpp`.
   `config/vision_attn.toml`: `HEADS`, `HEAD_DIM` only (no `MAX_ROWS`: the design stops on an unknown key).
2. Buffers: `q_bytes(max_rows)`, `kv_bytes(max_rows)` (28672 B a key block and head; a call uses `kv_bytes(S)`). out = `[R][o_row]`.
3. Pack for each head and b < rows / 64: `pack_block(patches, rows, head, b, qkv, kQkvPadded, 0, kHidden, 2 * kHidden, cs, sn, q, kv)`.
4. Op: `metadata(patches, rows, q, kv, attention_out, kInputPadded)` with `rerun = true`.
5. One launch must stay below about 1 s: S up to about 65,000 (a 4K image has 32,000 to 42,000 patches).

## 9. How to build, test, trace; where the detail is

- `make -C vision_attn/bf16 package | test | trace | dataflow`. `make test ARGS="--attn 256,1024s --calls 100 --iters 5"`.
  `--rerun 0|1`. Gate: cosine >= 0.99999 and excess over the bf16 rounding <= 2e-3. Suffix `m`, `s`, `a` = range case;
  `p<N>` = out pieces of N rounds. The data of a case depend on the cases before it in the list.
  By hand: `build/test_vision_attn_row.exe --package build/pkg --attn 65536 --calls 2 --iters 2`.
- `make trace`: core 0 of column 0, one round, R 256 (fixed 2026-11-12: the trace host reads out rows `TRACE_O_ROW` 1152 apart).
- `python3 kernel/asm_row/gen_attn_asm.py` writes `kernel/asm_row/attn_asm.s` (the leaves) again.
- `config.toml`: `HEADS`, `HEAD_DIM`. Tuned 16 x 72. General: an even HEAD_DIM of 2 to 30 or 64 to 94, up to 18 heads.
  Tested on HW: 16 x 72 and 8 x 76.
- Detail: [README.md](README.md), `../../redesign/attention/REPORT.md` sections 1 and 5,
  `../../redesign/notes_archive_2026-11-12/vision_attn_NOTES.md`.
- The leaves came from the generator of `attn_prefill` (a dedicated copy). There is no prototype in `aie4-prototypes`.

## 2026-11-30: sequence, `rerun = true`, and fused `attn_qk_expn`

- `vision_attn_seq.hpp`: sets `rerun = true` in `vision_attn_row::metadata` (matching the doc comment) and batches `SHIM_Q`, `SHIM_KV` (with `repeat_count` queue pushes), and the initial ring of `SHIM_O` BDs with `std_ops::BdBatch` (`-36 %` ELF size: `9.03 -> 5.78 MB` for the 32-case test) (verified 2026-11-30, HW run).
- `Makefile`: adds `kernel/asm_row/attn_asm.s` to `ALL_DESIGN_ASMS` so package cache keys track asm edits.
- `gen_attn_asm.py` and `vision_attn_row.cc`:
  - Adds fused `attn_qk_expn` (`393` bundles, `3,394 B`) for `QK_STEPS == 3`: starts `vmul.f + vexp2.bf16 + vst` on `cma` at cycle `E = 173` while step 2's `mmac.f` finishes `dmb7..dmb31` (`cma` and `dmb` are separate accumulator banks; reading `cma` at `E = 148` while `mmac.f` writes `dma` corrupts `cma`, verified 2026-11-30, HW run). Saves ~56 cycles per 64 x 64 block and lowers largest PM image from `14,208` to `14,080 B` (`2,048 B` free).
  - `finalize` walks `__restrict` row pointers `y0`, `y1`, `po`.
- Results (all 32 cases `S = 1 .. 65536` PASS, verified 2026-11-30, HW run): `S = 256`: `54.8 -> 53.6 us`, `S = 1024`: `372.0 -> 357.0 us` (`1024 p1`: `349.4 -> 331.6 us`), `S = 2048`: `1264.5 -> 1252.3 us`, `S = 16001`: `64.49 -> 62.50 ms`, `S = 16384`: `66.43 -> 64.70 ms` (`19.12 TFLOP/s`, `116.2 GB/s`), `S = 8192a`: `30.06 -> 28.14 ms` (`-6.4 %`), `S = 16384s`: `107.08 -> 101.90 ms` (`-4.8 %`).

## 2026-12-01: Dual-AXI shim split and 4-bank Core L1 placement

- `vision_attn_row_design.py`: dedicates Shim AXI 0 (`SHIM_KV = 0`, `BD_KV = 0..15`, supporting up to `COL_SEGS = 15` / 42 heads) exclusively to K/V^T reads and moves `SHIM_Q = 2` (`BD_Q = 16`) and `SHIM_O = 1` (`BD_O = 17..31`) onto Shim AXI 1. Places Core L1 buffers into 4 dedicated 32 KiB banks (`q[0..1]` Bank 0, `o` Bank 1, `p` Bank 2, `y` Bank 3) for `HEAD_DIM = 72`, removing the Bank 0 conflict between `vr_q0` and `vr_o`.
- PM: `14,080 B` (`2,048 B` free). All 32 test cases PASS (`S = 1`: 45.1 us, `S = 127`: `44.6 -> 41.8 us`, `S = 256`: `51.6 -> 50.1 us`, `S = 257`: `105.2 -> 98.3 us`, `S = 1000`: `341.9 -> 334.9 us`, `S = 4352`: `5062.6 -> 4988.2 us`, `S = 8192`: `16729.1 -> 16621.5 us` at `18.60 TFLOP/s` / `113.0 GB/s`) (verified 2026-12-01, HW run).
