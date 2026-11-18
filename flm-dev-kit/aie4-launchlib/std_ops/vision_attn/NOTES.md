# vision_attn: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `vision_attn_row`. `make test` 35 PASS, 0 timeouts. Final speed: S 129 47.5, S 1024 359.0, S 4096 4463, S 16384 66489 us (17.3 to 18.6 TFLOP/s at S >= 4096, 88 to 94 % of model;
> [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). The tower test is `mm/host/test_vision.cpp` (the op `vision_mm` was merged into `mm`). Overview: [../HANDOVER.md](../HANDOVER.md).

vision_attn computes the full (not causal) attention of one image in the vision tower:
`out = softmax(q k^T / sqrt(72)) v` for 16 heads of head dim 72 and S tokens. The rows are padded to R (a multiple of
256). The op uses 12 cores. The engine calls it one time in each of the 27 vision blocks.
State today: one program, `vision_attn_row`, for each S. It has the softmax range handling since 2026-11-12, it is 1.6 to
1.9 times faster than the old program from S 1024 on, 1.1 to 1.4 times faster at S 257 to 513 and equal below (S 129 to 192:
about 1.5 us slower). The engine calls it since 2026-11-12 19:00 (section 8), and the old program `vision_attn` went to
`../deprecated/vision_attn/` at 19:16 (now removed).
No limit on S (2026-11-12, user rule): `MAX_ROWS` is gone (config key, design check, host check). `vision_attn_row` ran S up
to 65536 (R 65536: 1.06 s, 18.7 TFLOP/s). Above that the limits are of the platform and of a BD field, not of the
design: a launch of more than about 1.1 to 1.6 s times out (S 81920 and more), and the 32-bit base offset of a shim BD
ends the range at S 638,976 (section 7).

All numbers: us a call, measured on HW, 1 cold call + N reruns (N = 100; 20 from 2304 rows on), median of 5
runlists. The out of the timed calls is equal to the out of the cold call bit for bit.
TFLOP/s = 4 x 16 x S x S x 72 flop / time (QK and PV, a multiply and an add each). It is computed here from the us.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `vision_attn_row` | each S (1 to 65536 ran; section 7 for the limits) | row form: the scores stay in the accumulators, P comes straight from them, y rows are natural (no transpose); hand asm leaves; K / V^T through a FIFO in the mem tile; one uC a column; `rerun`; one-pass softmax with a rescale of a row between passes; the reference of a row comes from the host | main; the engine calls it |
| `vision_attn` | (moved) | a unit = 64 q rows of a head against all key blocks; PV gives y^T in L1 and a transpose at the end; online softmax with a running max of each block; C kernel; one uC | moved to `../deprecated/vision_attn/` on 2026-11-12 19:16 (now removed) |

- Entry points in `host/vision_attn_seq.hpp` (only `namespace vision_attn_row` now): `pack_block`, `padded_rows(S)`,
  `key_blocks(S)`, `q_bytes(R)`, `kv_bytes(S)`, `metadata(S, R, q, kv, out, o_row)` with `rerun = true`. The old namespace
  `vision_attn` was `../deprecated/vision_attn/host/vision_attn_old_seq.hpp`.
- The engine calls `vision_attn_row::pack_block` and `vision_attn_row::metadata` (`qwen3_6_moe_vision.hpp`). The tower test
  of the op `vision_mm` includes that engine header, so it runs the row program.
- Program memory: `vision_attn_row` 14336 B of 16128 B (1792 B free); aiecc stack number: no warning, `STACK_BYTES` 4096.

## 2. Progress log

All dates are 2026. Times are us a call. Rows 11-10 are the program `vision_attn`. Rows from 11-11 are `vision_attn_row`.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-10 | baseline | the first Peano kernel, measured with the new test (1 cold + N reruns, out poisoned, median of 5) | S 256 344.3; S 1024 3883 (1.2 TFLOP/s); S 4096 56443 (1.4 TFLOP/s) | - |
| 11-10 | step A: QK and softmax | kernel: K images go into the matrix register one time a half, 32 accumulators live; softmax = a row max pass, then p = 2^x with the native bf16 exp2 | S 1024 3883 -> 1124; S 4096 56443 -> 15708 (1.4 -> 4.9 TFLOP/s) | the old code loaded the K images again for each row (105 of 147 cycles a row) |
| 11-10 | step B: PV on y^T in L1 | kernel: the MMAC accumulates on the y^T rows in L1 (no vector add), 8 rows a trip | S 1024 1124 -> 741.8; S 4096 15708 -> 9765 | 17 -> 5.25 cycles a row (the plain loop alone gave no gain: 1123 / 15685 us) |
| 11-10 | step C: finalize | kernel: the transpose does 4 rows a trip with the 4 stores unrolled | S 256 88.5 -> 58.1; S 1024 741.8 -> 630.9; S 4096 9765 -> 9333 | finalize was 7k cycles a unit |
| 11-10 | step D: `pv_pass` | kernel: a noinline loop with two restrict pointers | S 256 58.1 -> 54.1; S 1024 630.9 -> 566.6; S 4096 9333 -> 8302 | Peano pipelines the loop: 5.25 -> 2 to 3 cycles a row (2 in the listing, 3 in the trace) |
| 11-10 | step E: skip the padding | kernel + host pack: the valid block count is in the q item; no compute for key blocks with no valid key and for units of padding rows | S 1 53.3 -> 45.7; S 63 to 65 54 -> 44.7; S 257 157 -> 117.7; S = R: no change | fewer blocks to compute when S is below R |
| 11-10 | sum of the day | - | S 256 344.3 -> 53.6-53.8; S 1024 3883 -> 568.4 (1.2 -> 8.5 TFLOP/s); S 2304 18068 -> 2663; S 4096 56443 -> 8342 (1.4 -> 9.3 TFLOP/s) | 6.4 to 9.1 times |
| 11-11 | new program `vision_attn_row`, version 1 | design + kernel + sequence: row form with asm leaves; K / V^T from the shim as a broadcast to the 4 cores, read one time a round; one uC a column; `rerun`; one-pass softmax | old -> row: S 1024 571.9 -> 414.5; S 2304 2689 -> 1750; S 4096 8358 -> 5466 (9.3 -> 14.1 TFLOP/s); S 256 54.6 -> 51.2; S 129 46.0 -> 57.0 | no transpose at the end and no copy of the scores to L1 (old program: 1626 cycles a block in the trace) |
| 11-11 | version 2 | dataflow: K / V^T FIFO of 16 key-block buffers in the mem tile. Sequence: the rounds split evenly over the columns (was 6 / 5 / 5 heads). Kernel: the softmax reference is the score of key 0 (`row_ref`) | row: S 1024 414.5 -> 350.6; S 2304 1750 -> 1562.4; S 4096 5466 -> 4514 (14.1 -> 17.1 TFLOP/s) | the FIFO alone gave 3 to 8 % from 1024 rows; column 0 was 12 % over the mean |
| 11-11 | version 3 | kernel + host pack: odd key block counts (a pass has 2 to 4 blocks); word stores in `row_ref`; integer check of the sums | version 2 -> 3 (2 runs each): S 129 52.0, 52.8 -> 48.6, 48.6; S 257 113.4, 119.9 -> 110.6, 106.0; S 513 204.2, 204.7 -> 199.4, 194.8; from S 1024: equal | S 129 to 192 needs 3 key blocks, not 4; `row_ref` 1200 -> 580 cycles a unit |
| 11-12 | FIX: softmax range (`rescale`) | kernel + leaves + design: `attn_s` / `attn_merge` give the largest sum l of the unit (a `vmax_lt.fp32` in a free slot). After a pass with more passes to come, if a row has l above 2^-56: each row with l >= 2^-87 gets y and l times 2^-(10.9 k) (k from the exponent of l, tables) and the bias lane of its q row goes down by 64 k (exact in bf16; 255 steps a row). The NaN flag is only for a sum that is not a number. Test: a flag is a failure; new cases `300a`, `1024a`, `2304a` | `300s` 47 of 128 units NaN -> PASS, 105.8 us (old 149.3); `1024s` 248 of 256 NaN -> PASS, 539.9 (old 824.6); `1024a` PASS 611.5 (old 636.4). Normal cases, baseline row -> new row in turn (3 rounds): S 256 52.0 -> 52.1; S 1024 360.2 -> 360.2; S 4096 4504 -> 4474 | the scale of a row follows its sum from pass to pass; the check is in slots that were free, so the normal cases do not pay |
| 11-12 | reference from the host | host pack + kernel + design: `pack_block` writes BIAS0 and - (score of the row and key 0) into the q row (a dot of 72 a row). No `attn_s` of the scores, `row_ref`, `attn_bias`, bias rows and image in the core | a unit has 834 cycles less; S <= 256: no change of the time (not core bound); PM 15904 B (with version 1 of the rescale) -> 14336 B; L1 8 KiB less | it made the room in the PM for the maximum in `attn_s` and for a `rescale` that is not built for size (the range cases: 1024m 798 -> 497 us, 1024a 1304 -> 612) |
| 11-12 | no limit on S (user rule): `MAX_ROWS` removed | config, design schema (both designs), host: the key `MAX_ROWS` (4096), the design check (rounds <= 4095) and the throw of `check` for R > MAX_ROWS are gone. `sequence()` checks the BD fields that depend on S or R and says which one (`check_base`, `KV_REPEAT_MAX`; section 7). Test: long cases in the default list, TFLOP/s and GB/s printed, the old program only up to R 4096 | S 4096 was the largest call -> S 4352, 8192, 16001, 16384 (and 32768, 65536 by hand) PASS: 5124, 16824, 64104, 66449 us (17.0 -> 18.6 TFLOP/s) | the BD fields that depend on R are not reached below S 638,976 (section 7); no kernel change |
| 11-12 | out in pieces, a token for each (S above 38016 had a timeout) | host `sequence()`: the out BD of a head on a column is cut into pieces of `piece_rounds(S)` rounds (about 100 ms of work: 131072 / key blocks, at most 4095), each with its own token. The out BDs are a ring of `COL_SEGS` BDs: before the uC writes a BD again it waits for the token of the piece that used it last. The q and the K / V BDs are pushed first. Option `piece_override` (the test case suffix `p<N>`) for the test of the ring at small S | S 39424 (a 384 ms call): ERT_CMD_STATE_TIMEOUT -> PASS 383.6 ms; S 65536: PASS 1058.6 ms (18.70 TFLOP/s); S 1024 with 1-round pieces 374.0 (default piece 350). The normal cases are equal within the run noise (16:58, `make test`, 15:19 before): S 1 41.6 (43.4), 256 49.9 (49.7), 1024 355.7 (347.9), 2304 1557.8 (1565.5), 4096 4574.7 (4508.2; +1.5 %), 16384 66454 (66449) | the firmware stops a uC that waits more than about 0.36 to 0.4 s in ONE wait for a token. Before, each column waited once at the end of the call (S 38016, 358 ms, was the last that ran) |
| 11-12 | engine switch and move of the old program (19:00 - 19:16) | the engine tower (`qwen3_6_moe_vision.hpp`) calls `vision_attn_row`: one app and one runlist for each (row count, key block count), shared by the 27 blocks. The old program, its design, kernel, test and host namespace went to `../deprecated/vision_attn/`; `Makefile` `PROGRAMS := vision_attn_row`; the test has no A/B; the trace host reads the out rows `TRACE_O_ROW` (1152) apart (it read 1536, the old program's) | tower on random weights, old program -> row program in the engine, NPU ms of the runlists (1 run, best of 3 for the total): 748 patches 48.4 -> 47.2; 1024 64.5 -> 60.5; 4096 407.8 -> 320.7 (total 685 -> 658 ms); 256 patches 17.6 -> 19.3 (27 more runlist submits: the attention has its own runlist now). All tower checks PASS at 256, 748, 1024 and 4096 patches (S 748 in 768 rows: keys 748 .. 767 masked): embedding rel L2 2e-5 .. 3e-5, block 0 2.2e-3 .. 2.5e-3, block 1 1.6e-3 .. 1.9e-3, merger 1.25e-3, the same as with the old program | the row program is faster from 1024 rows on; the separate runlist costs about 65 us a block |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | S 129 47.1 -> 47.5; S 257 100.1 -> 106.0; S 1024 347.9 -> 359.0; S 4096 4508 -> 4463; S 16384 66449 -> 66489. Unit: us a call. | no change (S 257 / 1024 in a list +6 % / +3 %, alone equal to the notes) |

- Version 2, the FIFO alone (before the other two changes): S 1024 412-419 -> 394.4; S 2304 1746-1771 -> 1613.9;
  S 4096 5257-5493 -> 5153.9; S 256 51-58 -> 52.8.
- Step E, stress cases of the old program (the running max moves in most blocks): S 300s 148.9 us; S 1024s 826 us.
- General config, 8 heads x head dim 76 (11-11, old | row): S 1 24.4 | 25.1; 65 25.7 | 24.3; 300 67.5 | 54.7;
  1024 322.8 | 203.3; 300m 87.3 | 52.8. 11-12: section 3.
- Rescale, steps on the way (11-12, private builds). Version 1 (step 43.5 log2 units, a loop of multiplies, built for
  size): all range cases right but one unit of `1024s` (a jump of more than 184 log2 units in one pass), and slow:
  `1024a` 1875 us, `2304a` 10765 us. Version 2 (step 10.9, the count from the exponent): `1024a` 1304 us. With the
  table for the count and no `minsize`: 612 us.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | TFLOP/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| S 129 | 52.8 | 47.5 | 46.6 | 1.6 | 24 | 47.1 | +0.8 % |
| S 257 | 112.0 | 106.0 | 104.2 | 2.9 | 36 | 100.1 | +5.9 % |
| S 1024 | 363.6 | 359.0 | 357.5 | 13.5 | 68 | 347.9 | +3.2 % |
| S 4096 | 4460 | 4463 | 4421 | 17.3 | 88 | 4508 | -1.0 % |
| S 16384 | 66458 | 66489 | 66404 | 18.6 | 94 | 66449 | +0.1 % |

- `% of model` = the larger of (K / V GB/s / 120) and (TFLOP/s / 59). The warm column is a call with no rerun (`--rerun 0`). S 257 and 1024 are 6 % and 3 % above the notes in this list; run alone they are 100.1 / 98.5 / 99.7 and 349.2 / 344.7 / 352.1 us (the notes: 100.1, 347.9): a list-order effect, not a code change.
- A warm call (no rerun) minus a rerun call, us: S 129 +5.3, S 257 +6.0, S 1024 +4.6, S 4096 -3.3, S 16384 -30.9.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-12 in place on a quiet machine: the A/B test, both programs in turn on the same data
(100 reruns; 20 from S 2304 on). "row before" is the row program of the morning (no range handling; the same method).

| S (rows R) | `vision_attn` us | row before us | `vision_attn_row` us | row / old | TFLOP/s row (old) | cosine row | rel L2 row (old) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 (256) | 45.0 | 42.6 | 43.4 | 0.96 | - | 1.0000000 | 0 (0) |
| 64 (256) | 42.7 | 42.7 | 41.1 | 0.96 | - | 0.9999980 | 1.99e-3 (1.84e-3) |
| 127 (256) | 43.2 | 43.9 | 43.4 | 1.00 | - | 0.9999979 | 2.06e-3 (1.92e-3) |
| 129 (256) | 44.7 | 48.9 | 47.1 | 1.05 | - | 0.9999979 | 2.04e-3 (1.93e-3) |
| 160 (256) | 45.0 | - | 45.3 | 1.01 | - | 0.9999979 | 2.04e-3 (1.95e-3) |
| 192 (256) | 45.8 | - | 46.2 | 1.01 | - | 0.9999979 | 2.04e-3 (1.97e-3) |
| 255 (256) | 53.7 | 51.0 | 49.6 | 0.92 | - | 0.9999979 | 2.06e-3 (2.00e-3) |
| 256 (256) | 53.7 | 52.4 | 49.7 | 0.93 | 6.1 (5.6) | 0.9999979 | 2.05e-3 (2.00e-3) |
| 257 (512) | 114.3 | 100.2 | 100.1 | 0.88 | - | 0.9999979 | 2.07e-3 (1.99e-3) |
| 511 (512) | 158.1 | 127.0 | 124.3 | 0.79 | - | 0.9999978 | 2.10e-3 (2.06e-3) |
| 513 (768) | 263.3 | 186.6 | 190.0 | 0.72 | - | 0.9999978 | 2.08e-3 (2.05e-3) |
| 1024 (1024) | 571.9 | 354.3 | 347.9 | 0.61 | 13.9 (8.4) | 0.9999977 | 2.13e-3 (2.10e-3) |
| 2304 (2304) | 2687.5 | 1571.7 | 1565.5 | 0.58 | 15.6 (9.1) | 0.9999977 | 2.15e-3 (2.14e-3) |
| 4096 (4096) | 8357.5 | 4562.7 | 4508.2 | 0.54 | 17.1 (9.2) | 0.9999976 | 2.18e-3 (2.14e-3) |
| 300m (512) | 149.2 | 106.7 | 105.0 | 0.70 | - | 0.9999988 | 1.56e-3 (1.54e-3) |
| 1024m (1024) | 829.6 | 354.0 | 496.6 | 0.60 | - | 0.9999987 | 1.59e-3 (1.57e-3) |
| 300s (512) | 149.3 | 101.9, 47 of 128 units NaN | 105.8 | 0.71 | - | 0.9999995 | 1.05e-3 (1.04e-3) |
| 1024s (1024) | 824.6 | 345.0, 248 of 256 units NaN | 539.9 | 0.65 | - | 0.9999994 | 1.09e-3 (1.08e-3) |
| 300a (512) | 122.7 | - | 113.7 | 0.93 | - | 1.0000000 | 0 (0) |
| 1024a (1024) | 636.4 | - | 611.5 | 0.96 | - | 1.0000000 | 0 (0) |
| 2304a (2304) | 2997.4 | - | 3207.6 | 1.07 | - | 1.0000000 | 0 (0) |

- Other sizes of that run (old | row): S 2 43.8 | 41.6; 63 45.2 | 41.0; 65 43.6 | 43.7; 1000 573.9 | 345.2; 4095 8352.8 | 4536.7.
- Range cases. `m`: later keys about 100 log2 units above the first keys. `s`: up to 300 log2 units, the scores grow with
  the key index. `a` (adversarial): for every q row the last key has the largest score and each key 256 before it is
  141 log2 units (98 in the natural-log score) lower: 283 (S 300), 566 (S 1024), 1273 (S 2304) log2 units above key 0. The
  out of an `a` case is the v of the last key: both programs give it bit for bit (rel L2 0).
- Cost of the range handling in the normal cases (baseline row | new row in turn, 3 rounds, 100 reruns): S 256 52.0,
  52.7, 51.8 | 52.1, 52.3, 50.3; S 1024 364.2, 358.4, 360.2 | 369.2, 358.7, 360.2; S 4096 4479, 4518, 4504 | 4474, 4496, 4449.
  No cost above the run noise. The rescale runs only in a unit with a row sum above 2^-56 (a key about 2^44 times key 0).
- S 129 to 192 (3 key blocks, one core of a column has a padding unit): row - old in 5 runs of the day: S 129 +0.6 to
  +2.4; S 160 +0.3 to +2.7; S 192 +0.4 to +2.7 us (the run noise is about 1.5 us). The goal "at most 1 us slower" is not
  met in each run.
- Numerics against the fp64 reference. Row: cosine 0.9999976 to 0.9999995, rel L2 1.05e-3 to 2.18e-3. The ratio row / old
  of rel L2 is 1.00 to 1.08. The out is bf16: its rounding alone gives rel L2 1.66e-3 (1.03e-3 for the `s` data).
- Test gates. Old program: cosine >= 0.99999 and excess over the bf16 rounding <= 2e-3. Row program: cosine >= 0.99999,
  rel L2 <= 2 x the rel L2 of the old program, and no unit with the NaN flag.
- General config, 8 heads x head dim 76 (HW 2026-11-12 15:24, the same test, old | row us; all PASS; log
  `<work>/r2/vattn/logs/g76r.log`; not run again after the host change of 16:30, which only cuts the out BD into
  pieces): S 129 28.4 | 26.4; 257 68.1 | 53.1; 300m 87.9 | 63.3; 1024m 456.1 | 279.6; 1024s 455.3 | 303.7; 300a 73.8 | 68.5;
  1024a 355.2 | 338.2. (11-11, S 1 to 1024: section 2.)

### Long S (HW, 2026-11-12 16:25 - 16:37; the row program only)

No cap on S. Times: us a call, 1 cold call + 10 reruns (S <= 16384: median of 5 runlists), the out poisoned before each
runlist and equal to the cold call bit for bit; the cold call against the fp64 CPU reference (256 rows, all heads) in each
case. TFLOP/s = 4 x 16 x S x S x 72 / time. K / V GB/s = the K / V bytes that the shim reads (`rounds x kv_bytes(S)`: each
round of 256 rows of a head reads the K / V of the head again, 28672 B a key block and head) / time. Log:
`<work>/r2/attn_final/logs/t2.log` (default list), `t3`, `t6`, `t8`, `t11`, `t12` (by hand).

| S (rows R) | us | TFLOP/s | K / V read GB/s | K / V traffic | cosine | rel L2 (floor 1.65e-3) |
|---|---:|---:|---:|---:|---|---|
| 2304 | 1543.4 | 15.85 | 96.3 | 0.15 GB | 0.9999977 | 2.15e-3 |
| 4096 | 4542.6 | 17.02 | 103.4 | 0.47 GB | 0.9999976 | 2.18e-3 |
| 4352 | 5124.0 | 17.03 | 103.5 | 0.53 GB | 0.9999976 | 2.19e-3 |
| 8192 | 16824.4 | 18.38 | 111.7 | 1.88 GB | 0.9999975 | 2.22e-3 |
| 16001 (16128) | 64104.1 | 18.40 | 113.2 | 7.26 GB | 0.9999975 | 2.23e-3 |
| 16384 | 66449.2 | 18.61 | 113.1 | 7.52 GB | 0.9999975 | 2.23e-3 |
| 32768 | 264936.8 | 18.68 | 113.5 | 30.1 GB | 0.9999974 | 2.27e-3 |
| 36864 | 335235.5 | 18.68 | 113.5 | 38.1 GB | 0.9999975 | 2.22e-3 |
| 38016 (38144) | 357853.5 | 18.61 | 113.5 | 40.6 GB | 0.9999975 | 2.24e-3 |
| 39424 | 383604.2 | 18.67 | 113.4 | 43.5 GB | 0.9999975 | 2.26e-3 |
| 65536 | 1058620.1 | 18.70 | 113.6 | 120.3 GB | 0.9999974 | 2.26e-3 |
| 8192a (range, 16 keys 141 log2 units apart) | 28928.3 | 10.69 | 65.0 | - | 1.0000000 | 0 (the out is the v of the last key) |
| 16384s (range, scores grow to 300 log2 units) | 105163.0 | 11.76 | 71.5 | - | 0.9999993 | 1.16e-3 (floor 1.13e-3) |

- The time grows as R x S (the K / V traffic as R^2): S 4096 -> 8192 -> 16384 -> 32768 -> 65536 is x3.70, x3.95, x3.99, x4.00.
  TFLOP/s rises from 17.0 to 18.7 (the fixed cost of a round is smaller against more key blocks).
- Floor (model). The 3 shim channels of K / V read at about 113 GB/s at each long S (the DDR read rate of the other ops is
  103 to 120 GB/s): `rounds x kv_bytes / 120 GB/s` = 62.7 ms at S 16384 (7.52 GB). The core: 87,381 key blocks (64 rows
  x 64 keys) a core at S 16384 (256 x 256 x 16 heads / 12 cores). At 930 cycles a block (section 4) the core needs about
  as long as the feed: the measured 66.4 ms is 760 ns a block, which is 930 cycles at 1.22 GHz. So the program is at
  94 % of the DDR floor, and the core is at its measured speed too. With a perfect core (338 cycles a block, the MMAC
  minimum of section 4: about 24 ms) the DDR feed would stay at 63 ms.
- To go below 63 ms the K / V of a head must be read less often: the 3 columns run different heads at the same time, so
  each reads its own K / V. K / V for the 3 columns of one head (a multicast of one shim channel to 3 mem tiles; a column
  takes rounds of the same head) cuts the traffic to a third; then the core (930 cycles a block) is the bound at 65 ms.
  Both must go down together. Not built (section 6).
- The range cases cost more: `16384s` is 1.58 x the time of `16384` (the rescale runs in most passes; the scores grow all
  along) and `8192a` 1.7 x of 8192 (the 16 jumps). Their data are tests of the range, not of the speed (section 7).
- Failed above 38016 until the out was cut into pieces (section 2, 16:30): S 39424, 40960, 49152 and 65536 timed out
  (ERT_CMD_STATE_TIMEOUT, CTRL_HANG at `wait_tcts`). Failed on the final code: S 81920 (about 1.65 s), 98304, 131072 (4.2 s):
  the same message with the uCs in their last waits (a platform limit on the time of one launch, section 7).

## 4. What limits the speed now

- `vision_attn_row` from 1024 rows on: the core and the DDR feed are bounds of about the same size. At long S (R 8192 to
  65536) the time is 94 to 98 % of both bounds: 113 GB/s of K / V reads, 18.4 to 18.7 TFLOP/s (section 3, long S).
- Core: about 930 cycles for a block (64 q rows x 64 keys), from the fit of R 1024 and R 4096. The leaf schedules give
  QK 283 + exp 148 + PV 302 + merge 74 = 807 cycles, plus the calls. The MMAC work of a block is 448 cycles, because
  head dim 72 is padded (QK 96 lanes, PV 128 lanes). The minimum is 338.
- Core, each unit: `finalize` 525 cycles, unit body 261, 2 x `attn_s` 145 (trace of 11-11 for the first two). The 834
  cycles of the reference (`attn_s` of the scores 128, `row_ref` 580, `attn_bias` 126) are gone since 11-12: the time did
  not change at any S. So the feed is the bound, at small S too.
- Feed: K / V^T come from DDR one time a round through ONE shim channel a column (R / 256 times a head). R 256: 28672 B a
  key block and head; the time follows the key blocks (2, 3, 4 blocks: 43, 47, 50 us). R 1024: 30 MB. R 4096: 470 MB.
- Stalls in the trace (cold run, R 256, 11-11): STREAM 37 % (K / V^T from DDR), LOCK 13 % (start of the launch).
- Up to S 256 both programs are at 41 to 54 us: launch, DDR and one round a head. The floor (model) is 28 us.
- `vision_attn` (old) is core bound: 1626 cycles a block in the trace (softmax 550, PV 480, QK 440, rest 160).
- When the rescale runs in each pass (the `a` cases), it costs about as much as the gain over the old program.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Old program: one uC a column (11-10) | warm calls work (S 256: 68.7 us); a rerun runlist hangs at the first rerun (the rerun ran the sequence of uC 0 only) | Reverted. The row program has one uC a column and `rerun`, and it works. |
| Old program: softmax fast path, `p_too_big` check in place of the max pass | slower: S 1024 568 -> 594; S 4096 8342 -> 8523 | Keep the max pass on each block (3 cycles a row). |
| Old program: `unroll_count(4)` on `pv_pass`; `pv_pass` with 2 rows a trip | not pipelined (7 bundles a row); the same code as 1 row a trip | Not run on HW. |
| PV as a plain row loop with one pointer | 17 cycles a row | Use two restrict pointers for a load / store pair of the same rows. |
| Row program: reference = row max of block 0 (`row_max`, version 1) | 1404 cycles a unit (`aie::reduce_max`, 70 cycles a row) | The reference is the score of key 0. |
| Row program: 16-bit stores in `row_ref` (version 2) | 1200 cycles a unit (each store is a read-modify-write) | Use 32-bit word stores (580 cycles). Since 11-12 the host writes the reference. |
| Row program: K / V^T straight from the shim, no FIFO (version 1) | 3 to 8 % slower from 1024 rows | Keep the FIFO in the mem tile. |
| Warm runs of the one-core plain-XRT bench | wrong data in the units 2 to 13 of 16 (cosine 0.3171634); the package program with `rerun` is right | Only the cold run of a plain-XRT bench is a valid test. |
| Inline `release(q)` before inline loads of q | Peano moved the release in front of the loads | Keep the q reads in calls. |
| Old program: trace of 4 cores + the mem tile | failed in 4 of 6 runs ("walk stopped", "trace overrun") | Trace core 0 of column 0 only. |
| Row program, trace out check: 5 forms of the out BD; one wait for each out BD | the check still fails | Cause open (section 7). |
| 11-12: `vmax_lt.fp32` with an accumulator half as a source (the maximum of l in `attn_s`) | the assembler refuses the operand | Read the half with `vmul.f y, cm half, r0` (r0 = 1.0) in the v slot, take the maximum 6 cycles later in the m slot. |
| 11-12: a zero tile in L1 as the source of `attn_merge` for the first pass | L1 is full: 131076 B of 131072 B | - |
| 11-12: rescale with a step of 43.5 log2 units, a multiply loop, `minsize` | 120 cycles a row and step; one unit of `1024s` still out of range | A step of 10.9, the count from the exponent of l, one multiply a row. |
| 11-12: `for (; k > 0; k -= 9)` in the kernel | Peano computes the trip count with `__muldi3` (a library call; aiecc: "no stack size information") | Write the loop so that the step is not a constant (`k -= min(k, 9)`). |
| 11-12: the unit without the 834 cycles of the reference, as a speed step for S 129 to 192 | no change of the time at any S | Small S is feed bound, not core bound. |
| 11-12: q on shim MM2S 2 (the other AXI interface than K / V^T) | S 129 46.2 (old 45.6), 160 47.1 (45.4), 192 48.0 (45.3), 1024 347.3, 4096 4451: no gain at small S | Not landed. |

## 6. Open items

1. Softmax range with no limit of a pass (section 7). It needs the largest score of a block before the exp. Design
   (not built): a running maximum of the scaled scores in `attn_expn` (64 cycles a block more, +7 %: its m and v slots
   are full), and for a flagged block a redo from the accumulators (`attn_bias` with a row bias, then `attn_expn` again).
2. The feed. (a) K / V^T resident in the mem tile, read one time a head, replayed with a run-time repeat count (the task
   mode of `../redesign/single_pdi/REPORT.md`): about -20 % at R 1024 (model). (b) K images and V^T images on two shim
   channels (two AXI interfaces) and two core stream ports (`attn_mm` takes the port). (c) Tile 1 of V^T has 9 useful
   rows of 64 at head dim 72 and K step 2 has 12 useful lanes of 32: 8 + 3 KiB of 28 KiB a key block are padding.
3. S 129 to 192 is about 1.5 us slower than the old program (section 3). Cause: the feed of the third key block.
4. Kernel, 930 -> about 800 cycles a block (model): stage the first image of `attn_qk` / `attn_mm` inside the leaf before
   (the prologue is 64 cycles a call). It pays only after item 2.
5. (DONE 2026-11-12 19:19) The out check of the trace run of `vision_attn_row` (section 7): the trace host read the out rows 1536
   apart, the design writes them 1152 apart; the host is fixed, `make trace` passes.
8. Calls of more than about 1.1 s (S above about 65000: a 4K image has 32,000 to 42,000 patches and runs; an 8K image does
   not). Passes by groups of heads: the heads are independent, and the q, K / V and out of a head are contiguous (q and K / V:
   `[head][..]`; out: the column offset `HEAD_DIM h`), so a pass = a range of heads `[h0, h1)` as one app (one launch each, a
   few ms of host cost), with `metadata(S, R, q, kv, out, o_row, h0, h1)` and `sequence()` over `h1 - h0` heads. 16 heads give
   16 times the headroom (S about 250,000 for a launch of 1 s); S 638,976 is the limit of the 32-bit BD offset (section 7).
   Not built: no engine call needs it.
9. K / V for the 3 columns of one head from one DDR read (section 3, long S): the traffic goes to a third; the core becomes
   the bound (65 ms at S 16384).
6. The 4-step QK path (HEAD_DIM 90 to 94) has no HW result. A HEAD_DIM with HEAD_DIM % 64 from 32 on is not supported
   (the leaves take the maximum of l in the low half of the last d tile).
7. The host cost of the reference in `pack_block` (a dot of 72 for each q row) is not measured in the engine.

## 7. Known faults and limits

- LIMIT (was a fault until 11-12). Softmax range of `vision_attn_row`. P = 2^(scale (score - reference) - 100) is a bf16:
  2^-126 to 2^128. The reference of a row is its score of key 0. After each pass (2 to 4 key blocks) the scale of a row
  follows its sum l. Over a call the scores can grow by 2775 log2 units (1923 in the natural-log score) above key 0.
  What stays: the keys of ONE pass can be at most about 214 log2 units (148 in the natural-log score; a weight ratio of
  10^64) above the sum of the row before that pass (pass 0: 228 above key 0; in a unit where no row is above 2^-56: 184).
  Above it a P is infinite, the sum l of the row is not a number, and the kernel sets ALL 64 rows of the unit to NaN
  (not silent). A P near 2^127 times a v can also overflow y alone: then values of that row are infinite. No parameter
  choice gives more: 254 bits less 26 for the precision of the sums. `vision_attn` (old) has no such limit.
- The `s` data of the test are near this limit. The test data come from one generator in list order. With the default
  list all cases pass (3 x `make test`, 20 cold starts). With another list (other data), 2 of 3 lists had one bad row in
  an `s` case on earlier builds of the day: `1024s` 1 of 256 units NaN (window 184), `300s` values not finite (a 5 sigma
  key in the first pass).
- FIXED (2026-11-12 19:19: `make trace` rc 0, `trace 256 tokens: out cos 0.9999976 rel L2 2.19e-03  NaN 0  PASS`; the plain trace sequence was right, the host was wrong), was OPEN: the out check of the trace run. Cause: `host/trace_vision_attn.cpp`
  took `TRACE_O_ROW` of the OLD program (1536) for the row program (1152). The design's trace sequence writes the out rows 1152 apart,
  so the host saw rows 192 .. 255 as not written (192 x 1536 = 256 x 1152 values). The host uses `vision_attn_row::TRACE_O_ROW` now.
  What was written here before: `make trace TRACE_PROGRAM=vision_attn_row` (one round, R 256, core 0 of column 0): the build and the run work and
  `make trace_view` shows the loops and the hot functions (59165 cycles; 2026-11-12 15:26; run again on the final code at
  17:03: same result, `make trace` rc 2, `make dataflow` rc 0 with 53 flows that reach their ends), but the CPU check of the traced
  run fails: `trace 256 tokens: out cos -nan rel L2 -nan NaN 73728 FAIL`; in each of the 16 heads the rows 192 .. 255 (the out
  of the 4th core of the column) are not written, the other 3 cores' rows are. The same out passes in `make test` (the
  host sequence of `vision_attn_seq.hpp`); only the plain trace sequence of the design (`--plain`) is wrong. 5 forms of the
  out BD and one wait for each out BD did not change it. Cause open. The trace itself (core 0) is valid.
- The platform fault (CAUSE FOUND 2026-11-14: a uC with no work in a call of a runlist; fixed in the launch library, see `../rms_add/NOTES.md` section 7; the old record follows) `ERT_CMD_STATE_TIMEOUT` + `UC_CRITICAL_ERROR` in a rerun kernel when another process
  used the NPU just before (seen in other ops on 2026-11-11 and 11-12). Not seen in this op on 11-12 (about 60 process
  starts before 16:00; then on the final code, 16:55 - 17:16, while other agents used the NPU: `make test` x 3 (80 PASS each),
  20 cold starts of `test_vision_attn_row.exe` (S 129, 1024, 4096 with pieces of 3 rounds, 2304a: 9 PASS each), about 25
  starts of long S, `make -C vision_mm test` (62 PASS, the engine tower with the old program), `make dataflow`). The only
  failures of that time are the probes above the time limits (section 7, limits 1 and 2) and the trace out check.
- A q buffer of the row program is changed by the kernel only in the core (the bias lane of a row in a rescale): the host buffer
  can be used again.
- Engine (2026-11-12): a call is for one S; its sequence depends on `key_blocks(S)` (the shim BDs stream that many blocks). The
  engine builds one attention app for each key block count of the patch counts of a row count (a row count of 4096 has the key
  block counts 17 .. 64 above a row count of 1024), so a new image size needs no new sequence as long as it fits a row count.
  Cost: 63 apps and runlists for the default row counts 256 .. 4096, +3 MB of ELF and +1.1 s of build (tower test).
- LIMITS OF S (2026-11-12; no key or constant limits S: `MAX_ROWS` is gone). R is S padded to a multiple of 256 (rows after S
  are read as zeros and written: finite values, the out padding past `HEADS HEAD_DIM` stays untouched). What stops a big call:
  1. The time of one launch. S 65536 (1.06 s) ran; S 81920 (about 1.65 s), 98304 and 131072 failed with
     `ERT_CMD_STATE_TIMEOUT` and `UC_CRITICAL_ERROR` (the uCs in `wait_tcts` at the end of their code; the NPU answered
     normally afterwards). A platform limit (the driver or firmware stops a launch that takes about 1.1 to 1.6 s: the
     exact value is not measured). No S limit follows from it for the design, but one launch can serve S up to about
     65,000 to 80,000 (a 4K image has 32,000 to 42,000 patches). More: passes by groups of heads (section 6 item 8, not built).
  2. The wait of a uC. The firmware stops a uC that waits more than about 0.36 to 0.4 s for one token (S 38016, a call of
     358 ms with one wait at its end, ran; S 39424 failed). `sequence()` cuts the out into pieces with a token each: a wait is
     at most about 100 ms (`piece_rounds`). Solved up to the limit 1. Without the pieces the limit was S about 38,500.
  3. The 32-bit base offset of a shim BD (4 GiB; `launch::build_shim_bd` masks a larger value without an error, so
     `sequence()` throws before: `check_base`, which names the BD). The K / V BD of the last head starts at
     15 x key_blocks(S) x 28672 B: it passes 4 GiB at key_blocks 9985, S 638,977. The q BD of column 2 starts at 524,288 B
     a round (R 2.1 million) and the last out BD at 2 x 256 x o_row B a round (R about 1.7 million at o_row 1280): later.
     The offset counts from the start of the buffer, so an engine arena with an offset above 0 loses that offset from the
     range. The buffers of S 638,976 are 4.6 GB (K / V), 2.0 GB (q), 1.5 GB (out): they fit the DDR of this machine (30 GB),
     but the call takes about 100 s at 18.7 TFLOP/s (limit 1).
  4. The 12-bit fields: the repeat count of the K / V BD is the rounds of a head on a column (at most 4096: R 1,048,576)
     and the D2 size of an out piece (at most 4095 rounds a piece: `piece_rounds` stays below it). The 22-bit stride of the out
     BD (`GROUP_ROWS x o_row / 2` words) does not depend on R: `o_row` up to 32766. The key block count is a 16-bit word of the
     q item (S 4,194,240). All of them are behind limit 3.
  So the design has no cap below limit 1 (about 65,000 to 80,000). Passes by groups of heads would reach S about 250,000
  (16 launches of 1 s); passes by q rows too would reach limit 3 (S 638,976, a call of about 100 s).
- Softmax range at long S (2026-11-12). The statements of the first bullet do not depend on S: the 214 log2 units of a pass
  window and the 2775 log2 units over a call (255 rescale steps of 10.9; the test generator for `a` stays below it: the 16
  keys of `8192a` are 2256 log2 units above key 0). Tested: `8192a` (the out is the v of the last key, bit for bit, rel L2 0)
  and `16384s` (scores to 300 log2 units; rel L2 1.16e-3 against the floor 1.13e-3), PASS; no unit flag (a NaN unit) in
  any long case. A long S with MANY passes in the range (S 16384 = 64 passes) costs time (1.6 x), not accuracy.
  Nothing in the range handling counts keys: after each pass the sum l of a row is brought below 2^-56 (below 2^-87 after a
  rescale), so l does not grow with the number of passes.
- Limit. The out is bf16, so rel L2 cannot be below 1.66e-3. A gate of 1e-3 on rel L2 cannot hold.
- `bench_row/` (one-core bench of the row design): only its cold run is a valid test. Not run on 11-12.

## 8. Engine change list and the move of the old program

STATE 2026-11-12 19:16: DONE (the engine, the move). The engine builds the apps as item 4 says, with this difference: the
sequence needs `key_blocks(S)`, not only R, so `qwen3_6_moe_vision.hpp` makes one app and one RUNLIST of the attention alone for
each key block count of each row count (the attention reads and writes the activations only, the 27 blocks share the runlist),
and runs `qkv`, `attention`, `proj`, `fc1 | fc2` as four runlists a block. The list below stays as the interface of the op.

REQUIRED FIRST (2026-11-12): in the engine, `FLM_DLL/detail/aie_next/qwen3_6_moe_npu/config/vision_attn.toml` has the key
`MAX_ROWS = 4096` (and its comment "Maximum rows (patches) of a call of vision_attn_row"). The designs do not read that key
any more and stop with an error for a key that is not in their schema, so `make copy` of the op fails until the two lines are
removed. The file keeps `HEADS` and `HEAD_DIM`. No other engine source uses `MAX_ROWS` of this op (the old program never
used it).

The engine builds and runs as it is after that: the old program and its API did not change. To use `vision_attn_row` for
each S (`qwen3_6_moe_vision.hpp`; no fallback call, no check of the out):
1. Package: program `vision_attn/vision_attn_row`, `include/vision_attn_seq.hpp`, `include/vision_attn_row_params.hpp`.
   `config/vision_attn.toml`: two keys, `HEADS` and `HEAD_DIM`, no `MAX_ROWS`. The `static_assert` of the sizes:
   `vision_attn_row::HEADS`, `vision_attn_row::HEAD_DIM`.
2. Buffers. `activations.reserve("q", vision_attn_row::q_bytes(max_rows))` (the size of today),
   `activations.reserve("kv", vision_attn_row::kv_bytes(max_rows))` (28672 B for a key block and head; a call of S tokens
   uses `kv_bytes(S)`: `key_blocks(S)` = S / 64 rounded up, 2 or more; not R / 64). out = `[R][o_row]` as today.
3. Pack, for each head and each b < rows / 64 (the loop of today):
   `vision_attn_row::pack_block(patches, rows, head, b, qkv, kQkvPadded, 0, kHidden, 2 * kHidden, cs, sn, q, kv)`.
   The arguments are those of today. Then `sync_to_device("q", vision_attn_row::q_bytes(rows))` and
   `sync_to_device("kv", vision_attn_row::kv_bytes(patches))`.
4. Op: `vision_attn_row::metadata(patches, rows, q, kv, attention_out, kInputPadded)`, and `rerun = true` on it. The
   sequence depends on S only through `key_blocks(S)`: an app is for one (key block count, rows) pair.
5. Remove nothing else: there is no range fallback. (A unit that is all NaN means an input out of the limit of section 7.)
6. No cap on the image size in the engine from the op: `padded_rows(S)` is any multiple of 256 (the rows S .. R - 1 are
   read as zeros and written with finite values; each o_row past `HEADS HEAD_DIM` stays untouched). The reserve of the
   engine (`row_counts.back()` today) sets the buffers. One launch must take less than about 1 s: S up to about 65,000 (section 7, limit 1;
   a 4K image has 32,000 to 42,000 patches). For more, the engine splits the image into calls by head groups (not built:
   section 6 item 8) or limits it.

The move of the old program, one step after the engine switch (then `vision_mm`'s tower test uses the row program too):
- To `../deprecated/vision_attn/`: `iron/vision_attn_design.py`, `kernel/vision_attn.cc`, `host/test_vision_attn.cpp`,
  `trace.toml` (the trace config of the old program), and a new header `host/vision_attn_old_seq.hpp` with the
  `namespace vision_attn` part of `host/vision_attn_seq.hpp` (`padded_rows`, `q_bytes`, `kv_bytes`, `pack_block`,
  `sequence`, `metadata`); the README sections "Floorplan", "Kernel", "Numbers" of the old program.
- Edits in place: `Makefile` `PROGRAMS := vision_attn_row`; `host/vision_attn_seq.hpp` keeps `namespace vision_attn_row`
  (with `bf16_bits` in it, no include of `vision_attn_params.hpp`); `host/test_vision_attn_row.cpp` without the old runs
  (`--ab`; the gate becomes cosine >= 0.99999 and excess over the bf16 rounding <= 2e-3, the gate of the old test);
  `host/trace_vision_attn.cpp` without the old program.
- Shared pieces that stay: `config.toml`, `kernel/asm_row/`, `bench_row/`, `README.md`, `NOTES.md`; `vision_mm/Makefile`
  keeps `TEST_OPS := vision_attn`. `../PROGRAMS.md` and `../PROGRESS.md` need the new state (not files of this op).
- The row for `../deprecated/README.md` at the move: `| <date> | vision_attn/: program vision_attn (design `iron/vision_attn_design.py`,
  kernel `kernel/vision_attn.cc`, the old `namespace vision_attn` of the host header, `host/test_vision_attn.cpp`, the
  `trace.toml` of the old program) | `vision_attn_row` is faster from S 257 on (1.6 to 1.9 x from S 1024) and equal below (S 129 to
  192: 1.5 us slower), has the softmax range handling (a rescale of a row between passes) and no limit on S. User rule: an
  old design does not stay for a small gain at some L. |`. The `vision_mm` tower test (`make -C vision_mm test`) runs the engine
  header, so it runs whatever program the engine calls: after the engine switch it runs `vision_attn_row`.

## 9. How to build, test, trace; where the detail is

- `make -C vision_attn package | test | trace | dataflow`. `make test ARGS="--attn 256,1024s --calls 100 --iters 5"`.
  `test_vision_attn_row` tests the row program (`--rerun 0|1`); its gate: cosine >= 0.99999 and the excess over the bf16
  rounding <= 2e-3. A size with `m`, `s` or `a` is a range case (section 3). A suffix `p<N>` (`1024p1`) cuts the out of the
  sequence into pieces of N rounds (the ring of out BDs at a small S). The default list (S 1 to 16384, the range cases, two
  `p` cases) takes about 1 minute. The old program and its test: git history, `../deprecated/vision_attn`. By hand: `build/test_vision_attn_row.exe --package build/pkg
  --attn 65536 --calls 2 --iters 2` (under `flock /tmp/iron_npu.lock`). The data of a case depend on the cases before it
  in the list.
- `make trace`: the row program, core 0 of column 0, one round, R 256 (see section 7; then `make trace_view`).
  `make dataflow` works for it.
- `python3 kernel/asm_row/gen_attn_asm.py` writes `kernel/asm_row/attn_asm.s` (the leaves of the row program) again.
- `config.toml`: `HEADS`, `HEAD_DIM` (no row count). Tuned: HEADS 16, HEAD_DIM 72. General (row design):
  an even HEAD_DIM of 2 to 30 or 64 to 94, up to 18 heads. Tested on HW: 16 x 72 and 8 x 76. The old design: HEAD_DIM 64
  to 78. The designs stop with a message for a size that they cannot build.
- Detail: [README.md](README.md) (floorplans, pack layouts, kernel steps of both programs),
  `../redesign/attention/REPORT.md` section 1 (floor, gap, candidates, the design of the row program) and section 5 (softmax),
  `../redesign/notes_archive_2026-11-12/vision_attn_NOTES.md` (the full old log: audit, lineage, review, landing steps).
- The leaves came from the generator of `attn_prefill` (a dedicated copy). There is no prototype in `aie4-prototypes`.
