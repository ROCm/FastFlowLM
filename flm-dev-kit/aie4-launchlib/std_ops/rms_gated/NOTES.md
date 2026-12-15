<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# rms_gated: notes

> STATE 2026-11-14 (step 9 check): 1 program, `rms_gated`. `make test` 15 PASS, 0 timeouts. Final speed: L 1 10.8 us (8.0 us with `fill_idle` OFF), L 2048 439.0 us (114.6 GB/s, 108 % of model),
> L 65536 13333 us ([../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). A host guard stops an L that overflows. Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Checked 2026-11-23 (git log, code grep): all ops run on uC 0 since commit `b3be78ff9` (2026-11-18). The speeds below are from before it unless a row says "single uC".

The op computes `y = rmsnorm(o) w silu(z)` for each head, for L rows. A row is 32 heads x 128 bf16 (8 KB) of o, z and y.
The prefill calls it one time in each linear (Gated DeltaNet) layer, between `gdn_prefill` and the `out` projection.
State today: one program. It supports `rerun` and has a hand asm gate loop. L has no limit of its own (2026-11-12): tested
up to L 65536. For L >= 256 it is at the DDR model.

All numbers: us a call, 1 cold call + 100 reruns (L > 2048: 20 reruns), warm median, measured on HW, HEAD 128 x HEADS 32,
unless a line says something else. GB/s = all bytes of the call (o + z + y = 24 KB a row) divided by the time of the call.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `rms_gated/rms_gated` | every L >= 1 (tested 1 .. 65536) | 3 columns x 4 cores, chunks of 16 heads, mem tile rings, w as a broadcast on its own shim channel, hand asm gate loop | main |

Entry point: `rms_gated::metadata(L, o, z, w, y)` in `host/rms_gated_seq.hpp`. There is no second program.
The stream form `rms_gated_s` (core pairs with a cascade) is a design in the report. It was not built.

## 2. Progress log

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| before 2026-11-09 | baseline | kernel: 3 noinline passes, software exp, `aie::abs`. One uC for all columns. The w BD runs one time a launch, so `rerun` hangs. | L 1 26.1, L 36 88.7, L 256 528.0 us (12 GB/s). Warm calls, no rerun. | - |
| 2026-11-09 | fused gate loop | kernel: one loop, 4 vectors a trip, vector exp2 (`VEXP2.fp32`) with the input clamped to +-64, `1/d` from a bit-trick seed and 2 Newton steps | L 256 528.0 -> 100.1 us (12 -> 63 GB/s); 30 cycles a vector | `aie::abs` of an fp32 vector was 32 scalar extract / push steps (about 100 of 120 bundles a vector) |
| 2026-11-09 | one uC a column | sequence: `seq.uc(per_column)` | L 36 28.8 -> 26.1; L 256 100.1 -> 97.7 us | the 3 uCs work in parallel |
| 2026-11-09 | shorter Newton chain | kernel: the second Newton step uses `c1^2` (1 - d r1 = c1^2), no second use of d | L 256 97.7 -> 75.6 us (64 -> 83 GB/s); 30 -> 20.5 cycles a vector | Peano does not overlap the trips of a long fp32 chain. A shorter chain is the only help. |
| 2026-11-09 | sum of the day | warm calls, no rerun | L 1 26.1 -> 16.4; L 36 88.7 -> 25.3; L 256 528.0 -> 76.5 us; L 2048 493.3 us (102 GB/s) | - |
| 2026-11-11 | `rerun` | dataflow + sequence: no once-only BD. w (256 B, one DDR run) goes on shim MM2S 2 to the 4 cores of a column at the same time. Pad chunks come first so that the rings end at core 0. RTP word before the BDs, no RTP lock. | L 1 15.8 -> 8.1; L 36 24.0 -> 18.0; L 256 75.3 -> 70.0 (84 -> 90 GB/s); L 2048 489 -> 483 us (103 -> 104 GB/s). Same error numbers. | a rerun call does not reset and reload the cores (about 7 us) |
| 2026-11-11 | hand asm gate loop, II 14 | kernel: `rg_gate_asm` (generated, modulo schedule, 14 cycles a vector). The design gets the scratch buffer `tab`. | L 36 18.0 -> 16.9; L 256 70.0 -> 64.0 (90 -> 98 GB/s); L 2048 483 -> 433 us (104 -> 116 GB/s). Bit for bit the C loop. | 20.5 -> 16.0 cycles a vector in the trace (14 issued + 2 memory stalls). A chunk call: 1658 -> 1457-1527 cycles. |
| 2026-11-11 | general sizes | design: HEAD a multiple of 32, chunks under 4 vectors use the C loop | HEAD 96 x HEADS 6: L 2 .. 256 PASS, L 1 fails the test limit (section 7) | - |
| 2026-11-12 | no limit on L (user rule): audit and test, no code change | the x, z and y BDs of a column are one run of memory, so the launch library makes each a LINEAR BD (`is_contiguous`: the steps cover the sizes; no 12-bit wrap field, only the 32-bit buffer length). So no BD field depends on L (section 7). Sequence: a comment only. Test: the default list gets L 2048, 4095, 4096, 4097, 8192, 16384 and 65536. | no change in the program. L 4095 .. 65536 PASS: 867 / 865 / 866 / 1698 / 3356 / 13323 us (116 .. 121 GB/s); the slope from L 16384 to 65536 is 203 ns a row, as at L 2048 (212 ns). | - |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | L 1 8.0 -> 10.8; L 8 11.1 -> 11.8; L 256 64.6 -> 66.1; L 2048 434.2 -> 439.0; L 65536 13323 -> 13333. Unit: us a call. | `fill_idle`: +2.9 us at L 1, +0.6 at L 8; L >= 64 within 2 % |
| 2026-11-18 | `BdBatch` (decode fixed time) | sequence only: the RTP words and all BD words in one uC DMA chain; the pushes by rank (first a WRITE_32, the rest DMA copies); the y token pushes last. The BD of the largest buffer arg stays plain (ELF arg count). Same class as `conv1d`. Single uC. | A/B, 2 rounds, same errors (L 1 rel L2 3.09e-4, L 2048 2.04e-4): L 1 rerun 11.15 -> 10.8; L 2048 433.2 -> 433.7 us (noise) | about 6 BDs: the gain is small; the op is at the empty-launch floor (11.4 us no rerun) |

Why the old asm (II 12, 2026-11-09, 4 versions) was wrong, and the rule that fixed it:
**an M-slot op (`vmin_ge`, `vmax_lt`, `vexp2`, `vsub.32`, `vmov cmal`) that reads the result of a V-slot op (`vmul.f`,
`vmac.f`, `vmsc.f`, `vadd.f`) must issue 6 or more cycles after it. At 5 cycles it reads the old register content.**
The old generator used 5. The proof is an A/B on HW at II 24: with the rule the output is right, without it wrong.
Every such pair in the Peano listings of two kernels that are right on HW has a gap of 6.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs on the test host (not in git); every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| L 1 | 15.7 | 10.8 | 10.8 | 2.3 | 67 | 8.0 | +35.0 % |
| L 8 | 17.5 | 11.8 | 11.7 | 16.7 | 75 | 11.1 | +6.3 % |
| L 64 | 28.5 | 24.0 | 23.6 | 65.6 | 90 | - | - |
| L 256 | 70.2 | 66.1 | 64.9 | 95.2 | 99 | 64.6 | +2.3 % |
| L 1024 | 230.3 | 224.9 | 223.7 | 111.9 | 107 | - | - |
| L 2048 | 442.4 | 439.0 | 433.6 | 114.6 | 108 | 434.2 | +1.1 % |
| L 65536 | 13330 | 13333 | 13298 | 120.8 | 112 | 13323 | +0.1 % |

- `fill_idle`: L 1 10.8 us (7.9 OFF), L 8 11.8 (11.3 OFF), L 64 24.0 (23.8 OFF). Above L 64 no change. L 1024 and 65536 are 107 to 112 % of the model: the model (R / 137 + W / 75 GB/s) is 8 % too slow for this op (see section 3 of 2026-11-12).
- A warm call (no rerun) minus a rerun call, us: L 1 +4.9, L 8 +5.7, L 64 +4.5, L 256 +4.1, L 1024 +5.4, L 2048 +3.4, L 65536 -2.9.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-12 on HW (`make test`, load 1.3).

| L | us | GB/s | 2026-11-09 build us (warm, C loop) | floor us (model) | % of floor |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.0 | 3.1 | 15.8 | 6.5 | 81 |
| 2 | 7.4 | 6.6 | not measured | - | - |
| 5 | 10.7 | 11 | not measured | - | - |
| 8 | 11.1 | 18 | not measured | - | - |
| 13 | 12.4 | 26 | not measured | - | - |
| 36 | 16.7 | 53 | 24.4 | 15 | 90 |
| 256 | 64.6 | 97 | 76.0 | 65 | 100 |
| 1023 | 240.7 | 104 | not measured (L 1024: 253.9 on 2026-11-09) | 240 (L 1024) | 100 |
| 2048 | 434.2 | 116 | 489-497 | 473 (435 after the HW correction) | 100 |
| 4095 | 867.4 | 116 | - | - | - |
| 4096 | 865.2 | 116 | - | 870 | 100 |
| 4097 | 866.3 | 116 | - | - | - |
| 8192 | 1698 | 119 | - | 1740 | 100 |
| 16384 | 3356 | 120 | - | 3480 | 100 |
| 65536 | 13323 | 121 | - | 13920 | 100 |

L 2, 5, 8 and 1023 are from the numbers of 2026-11-11 (not run again). The floor is from `../../redesign/rowops/REPORT.md` section 2.
Its DDR formula is 8 % too slow for this op (R : W = 2 : 1), so the report corrects the L 2048 floor to about 435 us; the
floors at L >= 4096 are that value scaled with L (`model`). The absolute numbers move about 6 % with the load of the machine:
the same build gave 456-462 us at L 2048 in a loaded session. Compare only interleaved runs.
Numerics: against the fp64 reference rounded to bf16: cosine 1.0000000, rel L2 5.7e-6 .. 3.1e-4 (L 1 .. 65536: 1.8e-4 .. 2.2e-4 above L 256).
2-5 % of the elements are 1 ulp off. The asm loop and the C loop give the same bits (0 words differ at L 1, 36, 256, 2048,
rows with |z| up to 300). The test line "worse" counts the elements more than 1 ulp off, among them the tiny outputs of rows
with |z| above 44 (silu is clamped there: section 7); the pass rule is cosine and rel L2.

## 4. What limits the speed now

- L <= 8 is launch bound. L 1 is 10.8 us since `fill_idle` (8.0 us before it; 7.9 us with it OFF) against a model of 6.5 us: 2 chunks do not fill the ring of 4 cores, so the
  launch has 2 pad chunks (3 more BDs).
- `rerun`: in the op test it saves about 7 us a call (L 1: 15.8 -> 8.1 us). The engine gets it only where two calls of the
  same program follow each other in a runlist and the app sets `rerun`. Today the engine sets `rerun` nowhere, and this op
  runs one time a layer (code read, 2026-11-12). So an engine call is a warm call: about 7 us more than the table.
- L >= 256 is DDR bound: 97-121 GB/s, at 100 % of the DDR model. Before the asm loop the op was core bound up to L 512.
- The II scan of the research pass shows the value of the kernel at L 2048 (warm calls): 598-628 us at II 24, 544 us at
  II 20, 493 us with the C loop (20.5), 473 us at II 16, 441 us at II 14, 442 us at II 12. Below II 14 the time does not move.
- Trace (L 64, 2026-11-11): the gate loop is 16.0 cycles a vector (stall bound). `rg_gate_asm` takes 11770 of 19741 core
  cycles. The scales loop is 62 cycles a trip of 4 heads.
- The lever that stays at long L is a fusion with the op before (`gdn_prefill`) or after (`out` projection): the o row or
  the y row is not written to DDR and read back. Both pairs are GDN only (item 5 of section 6).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| hand asm at II 12 with the gap-6 rule; II 16 without a guard cycle | wrong data (cosine 0.04; 0.72). II 20 and 24 with guard cycles: right. | the timing model of the generator has a second off-by-one. Keep the checked-in II 14 `.s`. Do not regenerate without a data check on HW. |
| `rerun`, version 1: w as a whole chunk in the x stream (64-96 DDR runs of 256 B a column) | with rerun, against the old build without: L 1 16.0 -> 15.1; L 3 17.8 -> 24.3; L 36 25.3 -> 27.4 us | each short DDR run costs about 0.1 us. Send w as one run. |
| z on shim MM2S 3 (AXI interface 1) | L 256 67.8-68.5 -> 67.2-69.0; L 2048 458-462 -> 456-462 us | the reads are not the bound |
| flat loop, 1 vector a trip; unroll 2 / 4 of the fused loop | 50; 29.5 / 30 cycles a vector | unroll does not make Peano overlap the trips |
| split in two passes (d, q to L1; then r, y) | 55 / 32 / 32.5 cycles a vector | a split is worse for this loop (conv1d is the opposite case) |
| `--aie-postpipeliner-limit=16` | no change | - |
| `aie::abs` (or a sign mask) on an fp32 vector | about 100 bundles a vector | use clamp (min / max) forms |
| tanh for silu (analysis only) | `VTANH` gives bf16: error 5 % of the small values | rejected |

## 6. Open items

1. Memory stalls in the asm loop: 2 of 16 cycles a vector. Candidate: x and w are in one L1 bank and load in one bundle.
   Cheap try: move `w` to bank 2 or 3 in the design. Model: 16 -> 15 cycles a vector, about 4 % of a chunk. Gain only
   where the op is core bound (L 16 .. 128). Not done.
2. General sizes: HEAD 64 x 48 and HEAD 64 x 1 (C loop) are built from the config but have no HW result. Run them before a
   model uses them. HEAD 96 x 6 with `-DRG_GATE_C` (is the C loop the same bits?) was not run.
3. The second off-by-one of the asm generator. Method from the report: make the register search greedy, then scan
   II 12 .. 20 with a guard cycle on one side only.
4. `rms_gated_s` (core pairs + cascade). Model: L 1 6.5 us, L 36 12 us, long L equal. Not built. The product order changes.
5. Fusions `gdn_prefill -> rms_gated` (F5) and `rms_gated -> out` projection (F7): 16 KB a row less each, 310 us at L 2048
   (model). Both are GDN only: the user does not want GDN-only pairs.
6. L 2047 (a pad chunk in one column) measured 461 us against 433 us at L 2048. One run. Not explained.
7. The pad chunks of a column (`SHIM_BD_*_PAD`) are one chunk read again and written again to the place of the first chunk.
   That is safe when a column has a chunk count `n` with `pad <= n`. For this model (2 chunks a row, so an even number of
   chunks) it holds. A general size with an odd number of chunks a row (HEADS x HEAD not a multiple of 2 chunks) was not run.

## 7. Known faults and limits

- L has no limit of its own (2026-11-12). The BD fields that depend on L (field limits: `launchlib/include/launch/rt/shimbd.hpp`;
  a size above its field makes `build_shim_bd` throw, a step above its field is cut silently):

  | BD | field | value | limit | action |
  |---|---|---|---|---|
  | x, z, y of a column (`SHIM_BD_X`, `_Z`, `_Y`) | LINEAR BD: the steps cover the sizes, so all wrap fields are 0. Length = n chunks x CHUNK_LEN | n = chunks of the column, up to L x 2 / 3 | 32-bit buffer length in words: 2^32 words = 16 GiB | none |
  | x, z, y | base offset `first x CHUNK_LEN` bf16 | column 2 starts at 2 / 3 of the buffer | 32 bit bytes: 4 GiB a tensor offset | `build_shim_bd` throws: L about 780000 (o, z and y are 8 KB a row; each Bind offset in the arena also counts) |
  | w, pad BDs | fixed sizes (HEAD; `pad` <= 3 chunks) | - | - | none |
  | RTP word (chunk count of a core) | int32 | L x 2 / 12 | 2^31 | none |

  Tested to L 65536 (o, z and y 537 MB each). The same op has no pass loop.
- L guard (2026-11-14, host only): `sequence()` throws for L x CHUNKS_PER_ROW > 2^31. Before: L 2147483647 gave a
  `vector::_M_range_check` (int overflow of `U`). L 0, -1 and L past the 4 GiB offset (about 780000) throw with a clear text.
  Check: a host check log (not in git); `make test` 15 PASS after the change.
- General size HEAD 96 x HEADS 6, L 1: FAIL by the test rule (cosine 0.9999982, rel L2 1.97e-3, limit 1e-3). All 576
  elements are within 1 ulp of the reference. The limit was not loosened. Open.
- z above about 44 or below -44: silu saturates (the exp2 input is clamped). The values carry no energy. Rows with |z| up
  to 1200 PASS. NaN and Inf go through to the output.
- Asm generator: II 12 and II 16 give wrong data on HW. Only the checked-in II 14 file is proven. Open.
- Platform fault (CAUSE FOUND AND FIXED 2026-11-14: a uC with no work in a call of a runlist; the launch library now gives every kernel work on every uC; see `../../rms_add/bf16/NOTES.md` section 7. The old record follows): on 2026-11-11 one `make test` of this op failed (`ERT_CMD_STATE_TIMEOUT`, `UC_CRITICAL_ERROR` in a
  rerun kernel) in the same 20 s as 3 other designs, while other jobs used the NPU. The same code passed before and after.
  2026-11-14: the same timeout shows with no other job (flock): a `rerun` runlist of 37 calls with L 1 .. 36, then 2049
  failed 1 of 5 times (rms_add: 5 of 5). Only rerun chains of different L. See `../../rms_add/bf16/NOTES.md` section 7.
- The design uses shim MM2S 2 and shim BD 16 of each column for w.
- No pad rows: the rows read and written are exactly L (the pad chunks of a launch stay in the column's own chunks).

## 8. Engine change list

1. Nothing must change. `rms_gated::metadata(L, o, z, w, y)` and its buffers are the same (w = HEAD bf16).
2. L has no limit: the engine needs no check of L and no split of a long chunk for this op.
3. `rerun` is legal. It pays only when two calls of this program follow each other. The engine has no such place today.
4. After `make copy` the package has a new `rms_gated_params.hpp` (no `RTP_LOCK_NAME`; new `SHIM_MM2S_W`, `SHIM_BD_*_PAD`,
   `TAB_LEN`). Only `rms_gated_seq.hpp` uses these names.

## 9. How to build, test, trace; where the detail is

```
make -C rms_gated/bf16 package | test          # ARGS="--L 1,36,256 --calls 100 --iters 5 --rerun 0|1 --save F --cmp F"; the default list has L 1 .. 65536 (50 s)
make -C rms_gated/bf16 trace | dataflow        # one call of 64 rows; summary.txt and funcs.txt give the cycles a vector
make -C rms_gated/bf16 test CONFIG=/abs/model.toml OP_BLD=/abs/build_dir    # other sizes
make -C rms_gated/bf16 test KERNEL_ARGS=-DRG_GATE_C                         # the C gate loop in place of the asm
```

`config.toml`: `HEAD` (bf16 in a head), `HEADS` (heads in a row), `EPS`. Tuned: HEAD 128 x HEADS 32 (chunks of 64 vectors).
General: HEAD a multiple of 32, 32 .. 2048, each HEADS (see sections 6 and 7 for the HW state). Not supported: HEAD not a
multiple of 32, HEAD > 2048.
The asm: `kernel/asm/rms_gated_gate.s` is generated by `kernel/asm/gen_rms_gated_asm.py` (default `RG_II=14`: it gives the
checked-in file byte for byte). `RG_DUMP=1` prints 96 outputs of a failing test case.

- Floorplan, chunk units, kernel math, file list: `README.md`.
- The asm probe (rule, II scan, listings), floors, `rms_gated_s` design: `../../redesign/rowops/REPORT.md` sections 2, 4.3, 8.
- The full old work log (tries, assumption audit, review, latency facts): `../../redesign/notes_archive_2026-11-12/rms_gated_NOTES.md`.
- There is no prototype. The op came from the old `rms` op.

---

# rms_gated_mxint8: notes

> STATE 2026-11-28 (verified HW): 1 program, `rms_gated_mxint8`. MX36 x, z and y; once-only E = 126 MX identity
> staging; hand asm `rgm_deq_xz_asm` (II 8/unit) + `rgm_gate_asm` (II 5/vec); 4-slot mem tile rings and conflict-free L1 banks.
> All test L values PASS (L 1 .. 65536, cold, rerun, mixed runlist). `rerun = true`. DDR bound at 99-105 GB/s; faster than
> the bf16 twin across L >= 1 (L 1 11.5-12.4 us, L 2048 282.9 us, L 4096 568.9 us, L 65536 8599.7 us).

The op computes `y = rmsnorm_HEAD(x) w silu(z)` for each head, as `../bf16` (x is o in the model).
x, z and y are MX36: a row is HEADS HEAD / 32 units of 36 B, 4 x [E8M0 E][8 int8] (the same E 4 times),
value m 2^(E-133). w (ssm_norm) is bf16. HEAD, HEADS, EPS in `config.toml`.
All numbers: us a call, 1 cold call + 20 reruns, median of 5 runs, HW, HEAD 128 x HEADS 32, unless a line says else.
GB/s = all bytes of the call (x + z + y = 13824 B a row) / time.

Lineage:

| step | form | state |
|---|---|---|
| `rms_gated` (bf16) | twin; dataflow, locks, pads, RTP, ping-pong come from it | main bf16 op |
| mxint8 v1 (before 2026-11-23) | MX33 (OCP 33 B), exp2 gate in Peano C, bit-exact to a CPU model | replaced |
| mxint8 v2 (2026-11-23) | MX33, gate in hand asm (II 12), bit-exact | replaced 2026-11-25 ("old mx" below) |
| mxint8 v3 (2026-11-25) | MX36 edge, dequant + tanh gate in C, peeled y pushes, not bit-exact | replaced 2026-11-28 |
| mxint8 v4 (2026-11-28) | once-only E = 126 identity, bf16 xb/zb/wb across banks 1..3, `rgm_deq_xz_asm` + `rgm_gate_asm`, `SLOTS = 4` | this program |

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `rms_gated_mxint8/rms_gated_mxint8` | every L >= 1 (tested 1 .. 65536) | 3 columns x 4 cores, chunks of 16 heads (MX36), w broadcast, y by the conv store fifo into an L1 slot, core DMA out | main |

Entry point: `rms_gated_mxint8::metadata(L, x, z, w, y)` / `sequence(seq, L, x, z, w, y)` in `host/rms_gated_mxint8_seq.hpp`.

## 2. Progress log

| date | change | before -> after | why |
|---|---|---|---|
| 2026-11-23 | asm gate II 12 (v2) | L 2048 675.0 -> 489.5; L 4096 1384.6 -> 960.4 | see git history of this file |
| 2026-11-25 | MX36 edge for x, z, y; y by `fifo_st_push_conv_v64mxint8_ebs32` into an L1 slot, then the core DMA; gate y = (x w s) zh + (x w s zh) tanh(zh), zh = z / 2 (VTANH, bf16 out); asm and `exp2_t12.hpp` removed | first C form: L 4096 1192 us (old 960) | the gate loop was not pipelined |
| 2026-11-25 | dequant of x and z in one unrolled loop (restrict `v128mxint8_ebs8_unaligned` pops); identity E = 126 gives x / 2 and z / 2, so zh is free; rms uses 4 / HEAD and wf = 2 w | dequant 516 -> 350 cycles a chunk; L 1024 213.4 us | fewer bundles, no scale multiply |
| 2026-11-25 | peeled gate: the pushes of head h-1 go in the body of head h | gate 38 -> 29 cycles a head; about -100 us at L 4096 (732.8 us) | a fifo push in the loop body stops the Peano software pipeliner; one item of delay lets the math overlap |
| 2026-11-25 | `make trace` (TRACE_L 64), `rerun = true` | rerun PASS cold / rerun / mixed | - |
| 2026-11-28 | once-only `rms_gated_mxint8_init` (`mx_load_identity(ident, 126)` before `range_(sys.maxsize)`), bf16 `xb/zb/wb`, 4-head subtree `merge` (no stack spill), `SLOTS = 4`, L1 bank split, and `kernel/asm/gen_rms_gated_mx_asm.py` (`rgm_deq_xz_asm` II 8/unit, `rgm_gate_asm` II 5/vec) | `--calls 20`: L 1 14.2 -> 12.4 (11.5 at 100 calls); L 36 20.2 -> 17.3; L 64 25.9 -> 20.9; L 256 59.8 -> 46.2; L 1024 218.7 -> 172.1; L 2048 397.2 -> 286.4; L 4096 757.6 -> 573.8 (568.9 at 100 calls); L 8192 1449.6 -> 1111.6; L 65536 11478.9 -> 8599.7 us (105.3 GB/s). PM image 6688 B. | core time drops to ~250 us at L 4096; the op reaches the DDR bound |

y36 probe (proposal section 8): in the trace of the first C form, `fifo_st_push_conv` took 1408 of 18106 core cycles
(5.8 %). The MX36 output costs little; the old 33 B `put_ms` path is gone.

## 3. Speed today

HW 2026-11-28 (`--calls 20`, 1 cold + 20 reruns, median of 5 runs): L 1 12.4, L 8 13.5, L 36 17.3, L 64 20.9, L 256 46.2,
L 1024 172.1, L 2048 286.4, L 4096 573.8, L 8192 1111.6 us (101.9 GB/s); default `make test` reaches 105.3 GB/s at L 65536 (8599.7 us).

Historical v3 benchmark (HW 2026-11-25, interleaved in one session):

| L | old mx (v2) | new mx (v3) | bf16 `rms_gated` | new GB/s |
|---:|---:|---:|---:|---:|
| 1 | 14.4 | 14.2 | 12.6 | 1.0 |
| 3 | 15.3 | 14.8 | 13.9 | 2.8 |
| 7 | 16.4 | 15.9 | 15.4 | 6.1 |
| 13 | 17.8 | 16.9 | 17.0 | 10.6 |
| 36 | 21.7 | 20.4 | 20.6 | 24.4 |
| 64 | 28.3 | 25.6 | 26.3 | 34.6 |
| 256 | 71.6 | 59.1 | 68.1 | 59.9 |
| 1024 | 258.9 | 197.1 | 222.1 | 71.8 |
| 2048 | 471.5 | 374.7 | 446.5 | 75.6 |
| 4096 | 925.3 | 733.2 | 874.9 | 77.2 |
| 8192 | 1832.1 | 1450.0 | 1708.4 | 78.1 |
| 16384 | 3651.1 | 2882.3 | 3358.4 | 78.6 |
| 65536 | 14544.3 | 11478.9 | 13381.3 | 78.9 |

Accuracy (y dequantized against the fp64 reference; pass rule mx: cos >= 0.999, rel L2 <= 3e-2): L 1 cos 0.9999253,
rel L2 1.22e-2 (one row); L 3 .. 65536 cos 0.999954 .. 0.999956, rel L2 9.36e-3 .. 9.59e-3. The old exact path had
9.4e-3: the error is the MXINT8 step, not the tanh.

## 4. What limits the speed now

- DDR bound for L >= 256 (99-105 GB/s across L 2048 .. 65536, verified 2026-11-28, HW).
- Per chunk (2048 values = 16 heads): `rgm_deq_xz_asm` takes 128 cycles (II 8 x 16 units) and `rgm_gate_asm` takes
  355 cycles (II 5 x 64 vectors + flush). Core compute is under half of the DDR time at L >= 2048.
- L <= 13 is launch bound (L 1 11.5-12.4 us, matching the bf16 twin).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| `v64mxint8_ebs8` fifo pops (one pop a 64 values) | compile error: no such intrinsic | use `v128mxint8_ebs8_unaligned` pops |
| gate split in 2 loops (math, then pushes) | slower than the peeled loop | keep one loop, peel the push |
| `if (h > 0) push` in the loop | no gain (the branch stays in the body) | peel by hand |
| `unroll_count(2)` on the gate | no gain | - |
| other dequant pop forms (exp6, exp7 in the work dir) | no fewer bundles: both pops use `mxi_y0` | about 22 bundles a unit |
| hand asm gate (v2 `rgm_gate.s`, II 12) for the tanh form | not ported: the C gate is 29 cycles a head and the op moved to MX36 | copy in `<work>/r2/mxint8/w/W2-rmsg/old_asm/` |

## 6. Open items

1. Gate in hand asm: 29 -> about 16 cycles a head (V bound) gives about -150 cycles a chunk (-12 %).
2. Dequant at 350 cycles a chunk against about 128 (store bound). A dequant inside the gate (no fp32 x / z in L1) is
   the larger lever (proposal section 5).
3. Sumsq 44 against 24 cycles a trip.
4. The gate head lambda has 2 call sites (the peel). It is `always_inline` to keep the schedule; an exception to the
   3-caller rule because a peel needs the body two times.

## 7. Known faults and limits

- Not bit-exact (VTANH gives bf16). The test checks against fp64 with the mx rule; `--save` / `--cmp` compare bytes
  of two builds.
- HEAD must be a multiple of 64 (2 MX units a dequant) and HEAD x CHUNK_HEADS <= 2048. The design stops with a message.
- Dequant caveat (from v2, not checked again): the identity MMAC is exact only if the E gap of the two blocks of a
  unit pair is <= 144.
- L has no limit of its own (the BDs are those of `rms_gated`; see its NOTES section 7). Tested to 65536.

## 8. Engine change list

1. x (o), z and y are MX36 now (v2 was MX33): a row is HEADS HEAD / 32 x 36 B. The producer of o (gdn_prefill_mxint8),
   of z (the z projection) and the consumer of y (out projection) must use the MX36 edge.
2. `rms_gated_mxint8::metadata(L, x, z, w, y)`: the same arguments as `rms_gated` (w = HEAD bf16). Set `rerun = true`.
3. `kernel/asm/rms_gated_mx.s` is generated by `kernel/asm/gen_rms_gated_mx_asm.py` (largest PM image 6688 B).

## 9. How to build, test, trace; where the detail is

```
make -C rms_gated/mxint8 package | test   # ARGS="--L 1,36,4096 --calls 20 --iters 5 --rerun 0|1 --save F --cmp F"
make -C rms_gated/mxint8 trace            # one call of TRACE_L = 64 rows; summary.txt, funcs.txt
```

- Kernel math and order: the head comment of `kernel/rms_gated_mxint8.cc`. Floorplan: `iron/rms_gated_mxint8_design.py`.
- Twin dataflow, pads, BD limits: `../bf16/README.md`, `../bf16/NOTES.md`.
- PM: largest core `.text` 6400 B (limit 16128).
