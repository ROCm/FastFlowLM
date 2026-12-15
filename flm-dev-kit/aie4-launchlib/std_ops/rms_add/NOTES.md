<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# rms_add: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `rms_add`. `make test` 24 PASS, 0 timeouts; the 39-L mixed list: 0 of 30 faults since `fill_idle` (section 7). Final speed: L 1 10.5 us (7.6 us with `fill_idle` OFF),
> L 2048 310.7 us (108 GB/s, 102 % of model), L 65536 9431 us ([../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). Overview: [../../HANDOVER.md](../../HANDOVER.md).

The op computes `h = x + r` and `y = rmsnorm(h) w` for L rows of D = 2048 bf16 (4 KB a row). The output is `[y rows | h rows]`.
The prefill calls it two times a layer (input norm, post-attention norm) and one time a chunk (final norm, L = 1).
State today: ONE program serves every L >= 1. L has no limit of its own (2026-11-12): tested up to L 65536. The y rows and the
h rows go on two shim S2MM channels, as two linear BDs: that removed the old limit L <= 4095 and made the op 7-16 % faster
from L 64 up. The small-L program `rms_add_s` moved to `../deprecated/rms_add/` on 2026-11-12 (user decision U4).

All numbers: us a call, 1 cold call + 100 reruns (L > 2048: 20 reruns), warm median, measured on HW, D = 2048, unless a line says
something else. GB/s = all bytes of the call (x + r + y + h = 16 KB a row) divided by the time of the call.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `rms_add/rms_add` | every L >= 1 (L 1: 10.5 us, 7.6 us before `fill_idle`; L 32: 13.1 us; L 256: 45.8 us; L 2048: 309.6 us; 114 GB/s at L 65536) | 3 columns x 4 cores, mem tile rings of 2 slots, core DMA; out: the mem tile reads the y part, then the h part of each slot on two channels to shim S2MM 0 (y rows) and 1 (h rows); runtime sequence on uC 0 | main |

Entry point: `rms_add::metadata(L, x, r, w, out)` in `host/rms_add_seq.hpp`. There is no second program.

## 2. Progress log

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| before 2026-11-09 | baseline | C kernel, loops not pipelined (15.1 and 17.0 cycles a trip of 64 elements). One uC for all columns. The w BD runs one time a launch, so `rerun` hangs. | L 1 14.4, L 12 18.8, L 36 21.3, L 256 57.5 us (73 GB/s). Warm calls, no rerun. | - |
| 2026-11-09 | one uC a column | sequence: `seq.uc(per_column)`, the tokens of shim c go to its own controller | time above the empty launch: L 12 7.0 -> 4.7 us; L 36 9.6 -> 8.4 us; L 256 no change | the 3 uCs work in parallel. The empty launch is 0.4-0.5 us longer. Later replaced: single uC 0 (user 2026-11-18; a per-column sequence hangs at random) |
| 2026-11-09 | pipelined loops | kernel: walking pointers; `y` and `h` are two `restrict` pointers | 15.1 / 17.0 -> 4.0 / 4.0 cycles a trip. Above the empty launch: L 12 4.7 -> 3.6 us; L 36 8.4 -> 7.3 us; L 256 no change (feed bound) | Peano can prove that the stores of y do not hit the loads of h. The loops are now at the V slot bound. |
| 2026-11-09 | L limit | sequence: throws for L > 4095 | fault fix: before, the shim BD cut the 22-bit step and h went to the wrong place | - |
| 2026-11-09 | sum of the day | interleaved A/B, old build against new build, warm calls | L 1 14.3 -> 14.0; L 12 18.5 -> 16.2; L 36 21.1 -> 19.6; L 256 57.8 -> 56.9 us. Bit for bit the same output. | - |
| 2026-11-11 | `rerun` | dataflow + sequence: no once-only BD. The first x buffer of each core in a launch is w. Pad rows come first so that the mem tile rings end at core 0. One RTP word (row count) a core, written before the BDs. | L 1 13.9 -> 7.0; L 36 19.0 -> 14.0; L 256 58.1 -> 52.9 (72 -> 79 GB/s); L 2048 375 -> 370 us (89 -> 91 GB/s). Bit for bit. | a rerun call does not reset and reload the cores (about 7 us) |
| 2026-11-11 | `rms_add_s` | new small-L program: shim-direct streams, 6 cores, hand asm output leaf | against `rms_add`: L 1 7.0 -> 6.0; L 8 10.4 -> 8.8; L 32 13.9 -> 13.1; it lost above L 64 | fewer BDs, no pad rows |
| 2026-11-12 | no limit on L; y and h on two shim S2MM channels (user rule) | design + sequence + trace sequence: the mem tile has two out channels. MM2S 2 x CORES reads the y part (the first D bf16) of each core's slot, and MM2S 2 x CORES + 1 reads the h part; a lock `mid` between them (the y read releases it, the h read acquires it and frees the slot). They feed shim S2MM 0 and shim S2MM 1. So each of the x, r, y and h BDs of a column is ONE LINEAR BD (`shim_linear`): no 12-bit size field, no step. The pad BDs: r, y and h each (`SHIM_BD_OUT_Y_PAD`, `SHIM_BD_OUT_H_PAD`: the pad rows go to the place of row `first` of their plane). Before: one BD for y and h with D1 = 2 and a step of L rows between them: the step has 22 bits, so L <= 4095 (D = 2048) and the sequence threw above. Kernel unchanged. | bit for bit the same y and h as the old build (`--save` / `--cmp`: 0 words differ in 12 cases, L 1 .. 4095). Time (A/B, 3 interleaved rounds, medians): L 1 7.0 -> 7.6; L 8 10.5 -> 10.2; L 32 13.9 -> 13.1; L 64 19.5 -> 17.6; L 256 52.7 -> 45.8; L 2048 367.2 -> 309.6 (91 -> 108 GB/s); L 4095 710.2 -> 641.1 us. L 4096 .. 65536 PASS (section 3). | the two write streams are long linear runs of 4 KB rows in place of 4 KB runs that alternate between two places L rows apart (cause of the gain: not isolated; the write rate of the DDR is the bound of this op) |
| 2026-11-12 | U4: `rms_add_s` removed (user decision) | the program, its design, kernel, asm leaf, host namespace and test moved to `../deprecated/rms_add/`; `PROGRAMS := rms_add`. `rms_add::metadata` serves every L. | L 1 6.0 -> 7.6 us (1.6 us lost; the user accepted 6.0 -> 7.0 and the dual-channel out cost 0.6 us more); L 2 6.6 -> 7.5; L 8 8.8 -> 10.2; L 16 11.0 -> 11.5; L 32 13.1 -> 13.1 (equal); L 64 19.3 -> 17.6 (faster) | rule of the user: an old design does not stay for a small gain at some L |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | L 1 7.6 -> 10.5; L 8 10.2 -> 11.0; L 64 17.6 -> 18.0; L 256 45.8 -> 46.0; L 2048 309.6 -> 310.7; L 65536 9377 -> 9431. Unit: us a call. | small L: `fill_idle` (+3.0 us at L 1, +0.8 at L 8); L >= 256 within 1 % |

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| L 1 | 15.2 | 10.5 | 10.4 | 1.6 | 68 | 7.6 | +38.2 % |
| L 8 | 15.1 | 11.0 | 10.4 | 11.9 | 75 | 10.2 | +7.8 % |
| L 64 | 22.5 | 18.0 | 17.7 | 58.2 | 93 | 17.6 | +2.3 % |
| L 256 | 50.4 | 46.0 | 45.6 | 91.2 | 100 | 45.8 | +0.4 % |
| L 1024 | 163.5 | 160.5 | 159.5 | 104.5 | 101 | - | - |
| L 2048 | 313.0 | 310.7 | 309.3 | 108.0 | 102 | 309.6 | +0.4 % |
| L 65536 | 9473 | 9431 | 9409 | 113.9 | 106 | 9377 | +0.6 % |

- `fill_idle`: L 1 10.5 us (7.6 us with `fill_idle` OFF, A/B 3 rounds), L 8 11.0 (10.2 OFF), L 64 18.0 (17.5 OFF), L 256 46.0 (45.2 OFF). Above L 256 no change. Columns 2 and 3 have no rows for L < 9 and the library gives their uCs a NOP job (cost 3 us a call; check: may predate single-uC rule). The engine ELFs use all 6 uCs: the engine pays 0.
- A warm call (no rerun) minus a rerun call, us: L 1 +4.7, L 8 +4.1, L 64 +4.5, L 256 +4.4, L 1024 +3.0, L 2048 +2.3, L 65536 +42.0.

Reference 2026-11-12 (the `11-12` column above; before `fill_idle`). Full table with the old build and the removed
`rms_add_s`: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 3. A/B rows: 3 interleaved rounds against the old build, medians.

| L | us | GB/s | old `rms_add` us (A/B) | `rms_add_s` us (11-11, removed) | floor us (model) | % of floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.6 (A/B) | 2.2 | 7.0 | 6.0 | 5.9 | 78 |
| 32 | 13.1 (A/B) | 40 | 13.9 | 13.1 | - | - |
| 256 | 45.8 (A/B) | 92 | 52.7 | 56.0 | 46 | 100 |
| 2048 | 309.6 (A/B) | 108 | 367.2 | 394 | 318 | 103 |
| 4095 | 641.1 (A/B) | 105 | 710.2 | - | 628 | 98 |
| 8192 | 1208 | 111 | not allowed | - | 1256 | 104 |
| 65536 | 9377 | 114 | not allowed | - | 10048 | 107 |

Floor: `../../redesign/rowops/REPORT.md` section 2 (DDR model R / 137 + W / 75 GB/s + 7 us). The op is AT or ABOVE that model:
the two linear write streams write faster than 75 GB/s. Floors at L >= 4096: the L 4095 value scaled with L (`model`).
Linear time: 0.1431 us a row from L 16384 (2417 us) to L 65536. No step at L 4096 / 4097 / 8192.
Numerics: h is bit-exact. y: no element more than 1 ulp off, cosine 1.0000000, rel L2 <= 2e-5 against the bf16-rounded fp64
reference (23 cases). The new build gives the same bits as the old build (12 cases, L 1 .. 4095).

## 4. What limits the speed now

- L <= 32 is launch bound. L 1 is 10.5 us since `fill_idle` (2026-11-14; 7.6 us before it, 7.6 us with it OFF in the A/B of the final benchmark). The model floor is 5.9 us (5.4 us of it is the launch). The step at L 5 (7.5 -> 10 us) is
  the second column: one more uC with its BDs (check: may predate single-uC rule).
- `rerun`: in the op test it saves about 7 us a call (L 1: 13.9 -> 7.0 us). The engine gets it only where two calls of the
  same program follow each other in a runlist and the app sets `rerun`. Today the engine sets `rerun` nowhere, and no row op
  follows itself in a prefill layer (code read, 2026-11-12). So an engine call is a warm call: about 7 us more than the table.
- L >= 256 is DDR bound: 92 .. 114 GB/s of mixed read and write traffic, at 100 % of the DDR model. The slope is 0.143 us a row
  (16 KB at 114 GB/s).
- The bound is the DDR write rate, and the write pattern matters: the same bytes as two linear streams of 4 KB rows (y and h) are
  written 16 % faster at L 2048 than as one stream that alternates between two places L rows apart.
- The cores are not the bound. Trace at L 96 (2026-11-09): a core is busy 340 of 1341 cycles a row.
- The lever that stays is a fusion with the op after it: y goes to the projection and is not written to DDR (item 1 of section 6).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| one `restrict` out pointer (`h = out + OFFSET` inside) | loop 2 stays at 14 cycles a trip | stores and loads of one buffer need two `restrict` pointers |
| `#pragma unroll_count` 2 / 4 on the index loops | same cycles a trip | unroll does not make Peano pipeline a loop |
| no RTP word and no RTP lock (2026-11-09) | L 1 14.1 -> 14.0, L 256 57.2 -> 58.0 us: no effect | uC register writes overlap the DMA latency |
| out on 2 shim S2MM split by cores (y, h rows of cores 0, 1 and 2, 3 on 2 mem tile MM2S, 2026-11-10) | L 1024 191 against 185-195 us; L 36 +0.6 us | the split by cores keeps the alternating write pattern. The split by plane (y rows / h rows, 2026-11-12) is the one that gains 16 %. |
| mem tile slots 3 (4 does not build: 17 BDs, a channel has 16) | L 256 56.3 against 56.9 us | ring depth is not the bound |
| stride 0 on the x and r BDs (diagnostic, wrong data) | L 1024 185-191 -> 164 us; stride 0 on the out BD: 184 us | hot reads help 12 %; writes to one place do not help |
| `rms_add_s` with a Peano C stream leaf (the removed program) | 1150 cycles a row; L 36 21.9 us | Peano does not pipeline stream loops (8.5 cycles a vector): use hand asm |
| `rms_add_s` with a mem tile FIFO of 2 rows a stream | L 2048 398.3 against 393.9; L 1 6.1 against 5.9 us | a missing buffer was not the cause of the long-L time |
| `rms_add_s`: 2 S2MM a column, on both AXI interfaces | L 2048 394 against 370 us of `rms_add` | the old `rms_add` out BD, not the channel count, held the write rate down (see the 2026-11-12 row) |
| `BdBatch` sequence (2026-11-18; the class of `conv1d`: RTP + BD words in one uC DMA chain, pushes by rank) | A/B 2 rounds, same bits: L 1 10.8 -> 11.35, L 2048 311.5 -> 310.4 us. Reverted. | with few BDs the DMA-copy job costs more than it saves; L 1 is at the empty-launch floor (11.5-11.7 us no rerun) |
| r on shim MM2S 2 (AXI interface 1) in `rms_add` | L 256 53.7-54.7 -> 52.8-54.6; L 2048 368-375 -> 367-377 us | the reads are not the bound |

Refuted old rule: "shim MM2S 2 and 3 are 32 bit". They are 512 bit.
Refuted old statement of `README.md`: "a separate h stream needs more mem tile S2MM channels than the 8 that the mem tile has". The
h stream is a second MM2S channel of the mem tile that reads the other half of the slot of the same core S2MM; it needs no S2MM.

## 6. Open items

1. Fusion "rms_add -> projection" (REPORT section 6, F1): y is not written and not read back. Model: 8 KB a row less
   and one launch less. REPORT gives 78 us at L 2048; 8 KB a row at its 108 GB/s is 155 us. Blocked: user decision;
   it needs the x path of the matmul program.
2. Prefill final norm (L = 1) + lm_head: the decode path does both in one `mvm` launch (`mvm::norm_metadata`). The prefill
   can use the same call. Gain: one launch a chunk (model). Not measured.
3. L 1 .. 4: 7.6 us against 6.0 us of the removed `rms_add_s`. The dual out costs 2 BDs (y pad + h pad) and 1 token more a column.
   A launch with `pad` 0 (n a multiple of 4) has no pad BDs already; L 1 has pad 3 (3 pad BDs: r, y, h). A mem tile fan-out
   with fewer BDs a column could give part of it back. Not built.
4. The same write-pattern gain may exist for the other ops that write two planes (`qk_norm_rope` K / V, `rms_gated`: one plane).
   Not measured here.
5. Warm-call A/B against the old program: all numbers are rerun calls. Not measured.

## 7. Known faults and limits

- L has no limit of its own (2026-11-12). The BD fields that depend on L (field limits: `launchlib/include/launch/rt/shimbd.hpp`;
  a size above its field makes `build_shim_bd` throw, a step above its field is cut silently). n = rows of a column:

  | BD | field | value | limit | action |
  |---|---|---|---|---|
  | x, r rows (`SHIM_BD_X`, `SHIM_BD_R`) | LINEAR BD: length = n x D bf16 | n up to L / 3 | 32-bit buffer length in words | none (no size field, no step) |
  | y rows (`SHIM_BD_OUT_Y`), h rows (`SHIM_BD_OUT_H`) | LINEAR BDs: length = n x D bf16 each | n | 32 bit | none |
  | y / h base offset | `first x D` bf16; the h plane starts L x D bf16 further | up to 2 (L + first) D bytes | 32 bit: 4 GiB | `sequence()` throws: L about 628000 at D 2048 (the out buffer is then 5 GiB) |
  | the step between y and h (the old BD's D1 step L x D / 2 words) | gone: two BDs | - | was 22 bit: L 4095 | removed |
  | pad BDs (r, y, h) | `pad` <= 3 rows, step 0 (the same row again) | - | 12 bit size | none |
  | w BD | CORES + pad rows of w (step 0) | - | - | none |
  | RTP word (row count of a core) | int32 | n / 4 | 2^31 | none |

- Pad rows: the pad rows of a launch are written to row `first` of the y plane and of the h plane of the column (the real
  row comes later on the same channel and stays). They are never written outside the column's own rows. (The old single out BD
  wrote `2 pad` rows with step 0 to the place of row `first` of y: the same.) No pad rows are read or written outside [0, L).
- Timeout of a `rerun` runlist of different L: ROOT CAUSE FOUND AND FIXED 2026-11-14.
  The fault was `ERT_CMD_STATE_TIMEOUT`, `UC_CRITICAL_ERROR`, `LEADER_POST_WORK_BARRIER`
  (kernel `k10` in 40 of 42 faults), in the last "mixed" runlist of the test (12 or more L; short L first). Also in 2026-11-11
  (the old record said: "while other jobs used the NPU": wrong).
  Cause: a uC with NO work in some call of a runlist and work in a later call. A column with no rows has no op, so for L below
  9 the uC of column 2 (below 5: column 1) has no job. In the CERT firmware (repo `cert/`) a worker uC reads its work entry
  through a one-line cache; it refreshes the line only when it has work AND the lead has just read the queue header again
  (`hsa/work.c` `get_worker_packet`, `dpu/cache.c`, `hsa/host_queue.c`). GUESS (code read, not seen in the firmware): the host
  fills the queue while the lead polls it, so the lead reads the header again in the middle of the runlist; the idle uC keeps
  an old line, reads a stale entry at its next call and runs old control code. VERIFIED by experiments (all one process each,
  the 12 L list 1..9, 15, 16, 65536):
  an op on each idle uC: 0 of 22 faults (baseline 11 of 22); op only on uC 2 (uC 4 idle for 7 calls, then busy): 11 of 12 fault;
  op only on uC 4: 0 of 12; a gap of 3 ms or more before the runlist: 0 of 36 (no gap: 17 of 18); a fresh process (no earlier
  run): 0 of 16. Test list of 39 L (the test's own flow): baseline 7 of 10 fault, all `k10`; with the fix 0 of 30.
  FIX (launch library, all ops): `launch::build` gives every kernel one NOP job on every uC that any kernel of the ELF uses
  (`cert::fill_idle(instances)`, `ConfigList::fill_idle_ucs`, default true; switch in `npu_utils::npu_app_manager`, 4th argument). COST (ELF: about 8.4 KB for each added job, MEASURED 2026-11-16; run command: 24 B for each uC with code): a kernel that used one uC now uses all: rms_add L 1
  7.5 -> 10.6 us, L 4 6.9 -> 9.9, L 8 9.8 -> 11.2, L 64 17.2 -> 18.2 us, L 256 +1 us, L 2048 +1 %.
  Rule for this op: `rerun` calls of different L are now safe. Section 3 has the numbers after the fix (final benchmark 2026-11-14); the table of 2026-11-12 below it has the numbers before the fix.
- `make trace` of this op uses the D2 form for the y, h, x and r BDs of the call of 96 rows (TRACE_L): a copy of the host
  sequence with the same BD ids and channels; the sequence of the aiecc trace build cannot use the D3 form.
- Two builds in this folder at the same time break the package step (the tests of `mvm` and `moe` build this op). Run make again.
- The `mvm` norm mode and the `moe` norm mode have their own copy of this arithmetic and compare bit for bit with this op.
  Do not change the arithmetic of one copy only.
- NaN or Inf in a row stays in that row.
- The mem tile of a column uses 56 BDs now (before: 48; counted from the design: S2MM x, r, out 8 + 8 + 8, MM2S x, r 8 + 8, out y, h
  8 + 8). The package builds; no BD limit was hit.

## 8. Engine change list

1. Nothing must change. `rms_add::metadata(L, x, r, w, out)` and its buffers are the same: `out` is still `[2][L][D]`, y rows then
   h rows. The engine calls only `rms_add::metadata`, for every L (code read, 2026-11-12; it never called `rms_add_s`).
2. L has no limit: the engine needs no check of L and no split of a long chunk for this op (the old limit was L 4095).
3. No pad rows: the rows read and written are exactly [0, L).
4. After `make copy` the package has one program. `rms_add_params.hpp` has new names (`SHIM_S2MM_OUT_Y`, `SHIM_S2MM_OUT_H`,
   `SHIM_BD_OUT_Y`, `SHIM_BD_OUT_H`, `SHIM_BD_OUT_Y_PAD`, `SHIM_BD_OUT_H_PAD`; `SHIM_S2MM_OUT`, `SHIM_BD_OUT`, `SHIM_BD_OUT_PAD` are gone).
   Only the seq header uses them. `rms_add_s_params.hpp` in the engine's `pkg/rms_add/include` is stale: delete it.
5. `rerun` is legal. It pays only when two calls of this program follow each other.
6. The tests of `mvm` and `moe` call `rms_add::metadata(1, ...)`: the call is unchanged. They were not run in this pass (`make -C mvm/bf16 test`
   builds this package). Their out buffer for L 1 is [y | h] of 2 rows; the pad rows now go to row 0 of the y and the h plane.

## 9. How to build, test, trace; where the detail is

```
make -C rms_add/bf16 package | test                      # ARGS="--L 1,36,256 --calls 100 --rerun 0|1 --save F --cmp F"; the default list has L 1 .. 65536 (70 s)
make -C rms_add/bf16 trace | dataflow                    # one call of 96 rows
make -C rms_add/bf16 test CONFIG=/abs/model.toml OP_BLD=/abs/build_dir   # other sizes
```

`config.toml`: `D` (hidden size) and `EPS`. Tuned: D = 2048. General: each D that is a multiple of 64, 64 .. 2048.
Not supported: D not a multiple of 64, D > 2048.

- Floorplan, data layout, file list: `README.md`.
- Floors, the DDR model, the stream design candidates, the fusion list: `../../redesign/rowops/REPORT.md`.
- The removed program `rms_add_s` and how to build it again: git history, `../deprecated/rms_add/README.md`.
- The full text of these notes before 2026-11-23: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).
- The full old work log (tries, assumption audit, review): `../../redesign/notes_archive_2026-11-12/rms_add_NOTES.md`.
- There is no prototype. The op came from the old `rms` op.

---

# rms_add_mxint8: notes

> STATE 2026-11-25 (W2-rmsg): 1 program, `rms_add_mxint8`. h bf16 (exact), y MX36. All test L values PASS
> (L 1 .. 65536, cold, rerun, mixed runlist). `rerun = true`. DDR bound at 107-115 GB/s for L >= 2048.
> 11-14 % faster than the bf16 twin `rms_add` at L >= 2048 (14592 B a row against 16384 B).

The op computes h = bf16(x + r) and y = rmsnorm(h) w, as `../bf16`. x, r, w and h are bf16. y is MX36: D / 32 units
of 36 B, 4 x [E8M0 E][8 int8] (the same E 4 times), value m 2^(E-133). D and EPS in `config.toml`.
All numbers: us a call, 1 cold call + 20 reruns, median of 5 runs, HW, D 2048, unless a line says else.

Lineage:

| step | form | state |
|---|---|---|
| `rms_add` (bf16) | twin; dataflow, pads, RTP, out places `[2][L][D]`, rerun come from it | main bf16 op |
| mxint8 v1 (before 2026-11-25) | y as MX33 (OCP 33 B) by `put_ms_v32mxint8_ebs32` on the stream; separate y and h binds | replaced |
| W1 (2026-11-25) | y MX36 by `fifo_st_push_conv_v64mxint8_ebs32` into L1, then `put_ms`; interface of `rms_add` | replaced by W2 (same interface) |
| W2 (2026-11-25) | W1 + peeled y loop, `make trace`, `--save` / `--cmp` | this program |

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `rms_add_mxint8/rms_add_mxint8` | every L >= 1 (tested 1 .. 65536) | 3 columns x 4 cores, rows round robin; core streams [h \| y] a row to its mem tile slot; two mem MM2S send h and y to two shim S2MM | main |

Entry point: `rms_add_mxint8::metadata(L, x, r, w, out)` / `sequence(...)` in `host/rms_add_mxint8_seq.hpp`.

## 2. Progress log

| date | change | before -> after | why |
|---|---|---|---|
| 2026-11-25 (W1) | MX36 y: the conv store fifo writes y into the L1 buffer (72 B for 64 values), `fifo_st_flush`, then Y_ROW_BYTES / 64 `put_ms(v16int32)`; y at out byte 0, h at out + L D bf16; single uC | L 4096 544.1 (MX33) -> 540.9 | MX36 edge of the MX plan |
| 2026-11-25 (W2) | y loop peeled: the push of block i-1 is in the body of block i | y loop 24 -> 12 bundles (trace 27 -> 15 cycles a trip); output bit for bit the same (`--cmp`) | a fifo push in the loop body stops the Peano software pipeliner |
| 2026-11-25 (W2) | `make trace` (TRACE_L 96), `--save` / `--cmp` in the test | - | W2 cleanup |
| 2026-11-26 (step 3) | option sw: sw = bf16(sigmoid(dot(bf16(y), gate))) into a device buffer; RTP flag; passes of COLS CORES SW_SLOTS rows | +1..+8 us a call (README); PM 2400 -> 5952 B; y, h bit for bit; sw = ref for 100 % of rows | engine: no host shared gate. REMOVED 2026-11-27 (user): sw moves to the op `vec_dot_proj` (reusable; rms_add keeps one interface in all variants) |
| 2026-11-27 (task D) | option no_h: noh image (static h chain removed) + RTP word no_h in the kernel | L 2048: 279.6 -> 193.4 us (-30.8 %); kernel .text 5952 -> 6072 B, PM 6944 B a core (9184 B free); y bit for bit; op test L 1..65536 PASS | engine input norm of linear layers does not read h. REMOVED 2026-11-27 (user): rms_add always writes h; one interface for both variants |

Exact order of operations (the test models it; the pass rule is the mx tolerance):
1. h = bf16_RNE(fp32(x) + fp32(r)) for each element.
2. s0 (even 32-element vectors), s1 (odd vectors): fp32 mac of h h, vectors in order 0, 1, 2 ... per lane.
3. t32 = s0 + s1; t16 = t32[0:16] + t32[16:32]; then t += shuffle_down(t, 8), 4, 2, 1 (lane 0 is the sum).
4. m = t (1/D as fp32); m = m + EPS.
5. half = 0.5 m; y0 = as_float(0x5f3759df - (as_int(m) >> 1)); 3 Newton steps: y = y (1.5 - half (y y)).
6. p = fp32(h) fp32(w) (exact); v = p s (fp32 RNE); y = MXINT8 of v (HW conv = `mxint8_ref::quantize`).
- Rounding: `set_rounding(conv_even)`. aie::reduce_add and aie::invsqrt are not used: their order is not known.

## 3. Speed today

HW 2026-11-25, one session (logs `<work>/r2/mxint8/w/W2-rmsg/ab2_ra_*.log`). W1 = before the peel.

| L | W1 | W2 (now) | bf16 `rms_add` | W2 GB/s |
|---:|---:|---:|---:|---:|
| 1 | 12.7 | 12.4 | 12.3 | 1.2 |
| 37 | 19.3 | 18.4 | 17.9 | 29.3 |
| 256 | 47.5 | 47.1 | 49.0 | 79.3 |
| 2048 | 302.2 | 285.6 | 317.7 | 104.6 |
| 4096 | 543.3 | 544.7 | 622.0 | 109.7 |
| 65536 | 8323.0 | 8488.2 | 9553.3 | 112.7 |

GB/s = 14592 B a row (x, r, h 4096 B each, y 2304 B) / time. Empty warm launch: 12.8 us. All other test L values
(2 .. 16384, 4095, 4097) PASS; times in `ab2_ra_new.log`. W1 and W2 are equal within noise: the op is DDR bound.
rerun lever (W1): `--rerun 0` gives L 1 16.5 us, L 2048 286.9 us (vs 11.7, 275.2 with rerun).

Accuracy (all L): h exact (cos 1, rel L2 0); y cos 0.99995, rel L2 9.3e-3 .. 9.8e-3 (the MX step); the 4 E bytes of
each unit equal; y bytes equal the kernel model.

## 4. What limits the speed now

DDR. Trace (`make trace`, L 96, core 0,2): 1465 cycles a row, of which about 140-190 are LOCK stall (wait for x / r).
Loops: add + sumsq + h put_ms 16 cycles a trip (bound 6, binding S slot: 2 put_ms), y loop 15 (bound 4, 2 MEMORY
stalls), y put_ms 4 (bound 1). Core model without stalls: about 1290 cycles a row = 367 us at L 4096 on 12 cores,
against 544.7 us measured (109.7 GB/s). No asm pass: the core is not the bound.

## 5. Tries that did not work

| try | result |
|---|---|
| (W1) aie::reduce_add / aie::invsqrt | not used: the order is not known, the test model needs it |

## 6. Open items

- Kernel speed has slack (16 vs 6, 15 vs 4 a trip). It matters only if the DDR rate goes up.

## 7. Known faults and limits

- D a multiple of 128, 128 .. MAX_D 4096 (L1: 52.5 KiB at 4096). Else the design script stops with a message.
- The h plane byte offset is 32 bits: the same L limit as `rms_add` (about 628000 at D 2048).
- y fills 9 / 16 of `out[0]`; the rest of that plane is not written.

## 8. Engine change list

- 2026-11-27: `qwen3_6_moe_mxint8_npu` post_attn_norm = this op; y MX36 feeds the router and the shared expert.
  The shared gate sw is the op `vec_dot_proj` (step 3 option sw and task D no_h removed, user).

## 9. How to build, test, trace; where the detail is

```
make -C rms_add/mxint8 package
make -C rms_add/mxint8 test ARGS="--L 1,256,4096 --calls 20 --iters 5 [--rerun 0|1] [--save F] [--cmp F]"
make -C rms_add/mxint8 trace     # build/trace/rms_add_mxint8/summary.txt, funcs.txt
```

Core ELF `.text` 2400 B (limit 16128). No asm. L1 y buffer 2304 B at D 2048.

## 10. 2026-11-28: separate `(y, h)` Binds, `out_h = "none"`, and `r = "mx36"`

- `host/rms_add_seq.hpp` and `host/rms_add_mxint8_seq.hpp` add 6-argument `metadata(L, x, r, w, y, h)` and
  `sequence(seq, L, x, r, w, y, h)`. The 5-argument `metadata(L, x, r, w, yh)` and `sequence` delegate to `y = yh` and
  `h = yh.at(L * D * 2)` (or `Bind{}` when `FMT_OUT_H == FMT_NONE`), removing the `[y MX36 | dead hole | h bf16]` hazard.
- `[io] out_h = "none"` (`WRITE_H = 0`) in both `bf16` and `mxint8` designs omits `MT_MM2S_OUT_H`, `SHIM_S2MM_OUT_H`,
  and core `h` writes/puts. Warm median (`D = 2048`, 1 cold + 20 reruns, verified 2026-11-28, HW run):
  - `bf16`: `L = 2048` 310.5 -> 221.5 us (113.6 GB/s); `L = 4096` 625.2 -> 449.3 us.
  - `mxint8` (`r = "bf16"`): `L = 2048` 288.6 -> 194.6 us (110.5 GB/s); `L = 4096` 549.6 -> 384.4 us.
- `[io] r = "mx36"` in `mxint8` (`FMT_R == FMT_MX36`) streams `r` as `D / 32 * 36` B/row and dequantizes `r` on the core
  with an identity 64x64 MX MMAC (`rms_add_mxint8_init`, `rms_add_mxint8_rmx_row`), matching `bf16(fp32(x) + dequant_mx36(r))`
  bit for bit (`h` off = 0, cos = 1.0; verified 2026-11-28, HW run).
  Warm median (`D = 2048`, HW run): `r = "mx36", out_h = "bf16"` gives `L = 2048` 256.5 us, `L = 4096` 483.6 us (108.4 GB/s);
  `r = "mx36", out_h = "none"` gives `L = 2048` 182.5 us, `L = 4096` 330.9 us (107.7 GB/s); PM 2976 B.
  `make test_io` tests all four non-default `[io]` builds (`rms_noh`, `rms_post_mx`, `rms_noh_mx`, `rms_post_noh_mx`).
- Co-review fix (2026-11-28, verified on HW at `D = 384` and `D = 2048`): `finish_norm` in `kernel/rms_add_mxint8.cc`
  replaced the `v4int32` tail loop (`@llvm.aie4.put.ms.v4` is not selectable on AIE4) and missing `TLAST` with
  `if constexpr (nw == 0)` (`v16int32` beats ending with `TLAST = 1`) and `nw > 0` (`int32_t` words ending with
  `put_ms(qy[nw - 1], 1)` so `MT_S2MM_Y` flushes partial 64 B beats at `D % 512 != 0`).

## 2026-12-09: Grouped RMSNorm, scaled residual, and bf16 ssq assembly (verified 2026-12-09, HW run)

- Added optional `GROUPS`, `[io] r = "none|bf16|mx33"`, `[io] scale = "none|bf16_word"` (multiplexed onto `CT_S2MM_R` via `SHIM_MM2S_S=3 -> MT_S2MM_S=5`), and unified `put_ms` stream-out with 2D MemTile `MM2S_OUT_Y/H`.
- Added `kernel/asm/gen_ra_bf16_asm.py` -> `ra_bf16.s` (`ra_ssq_bf16`, `II=2` cyc / 64 elems).
- HW results (`L=1024`, 10/10 variants PASS): default bf16 314.5 us (106.7 GB/s), default mxint8 273.3 us (107.9 GB/s), Qwen4 MHC `D=2048 GROUPS=4`: `r=none` 602.9 us (111.3 GB/s) bf16 / 450.9 us (112.8 GB/s) mxint8; `scale` 1006.2 us (108.4 GB/s) bf16 / 847.9 us (109.5 GB/s) mxint8; `scale, r=mx33` 826.8 us (107.4 GB/s).
