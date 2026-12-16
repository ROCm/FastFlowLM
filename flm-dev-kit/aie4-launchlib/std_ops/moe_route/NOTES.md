<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe_route: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `moe_route`. `make test` 26 PASS, 0 timeouts. Final speed: L 1 15.7 us (12.7 us with `fill_idle` OFF), L 2048 43.3 us, L 1.7 M 22272 us (core bound;
> [../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Checked 2026-11-23 (git log, code grep): all ops run on uC 0 since commit `b3be78ff9` (2026-11-18). The speeds below are from before it unless a row says "single uC".

The op is the MoE routing of the prefill. For each of L rows of router logits (256 bf16 used of a row of 512) it gives the
top 8 experts, largest first (of equal logits the lower expert first), and their softmax weights. The output is 16 words a row.
State today: one program serves every L >= 1. It has `rerun`. L has no limit of its own (2026-11-12): tested up to L 3 million.
This op is core bound at long L, not DDR bound (a row is only 512 B in and 64 B out).

All numbers: us a call, 1 cold call + 100 reruns (L > 4096: 5 reruns), warm median of 5, measured on HW, EXPERTS 256, TOP_K 8,
logits rows of 512 bf16, unless a line says something else.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `moe_route/moe_route` | every L >= 1 (L 1: 12.7 us; L 256: 15.9 us; L 2048: 42.8 us; 13 ns a row at long L) | 3 columns x 4 cores; blocks of 32 rows; 2 shim streams a column through the mem tile; the core DMAs transpose the block; hand asm insertion network | main |

Entry point: `moe_route::metadata(L, logits_cols, logits, out)` in `host/moe_route_seq.hpp`. There is no second program: the
short-L program `moe_route_s` moved to `../deprecated/moe_route/` on 2026-11-12 (user decision U4; section 2).
Padding: the op reads and writes rows up to L rounded up to 32 (BLOCK_ROWS).

## 2. Progress log

"L 2048" numbers in the rows of 2026-11-09 / 10 come from the session of each change. They are not interleaved.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| before 2026-11-09 | baseline | first version of the kernel (one row at a time). The op has no once-only BD: `rerun` worked from the start. | L 1 .. 128 52.6-58.3; L 256 53.9-58.7; L 1024 150-156; L 2048 288 us (140 ns a row) | - |
| 2026-11-09 | 4 lanes a row + transposing DMA | dataflow: the core DMAs transpose a block of 32 rows (pairs of 32-bit words), so a 64-lane bf16 vector has 4 experts of 16 rows. Kernel: 8 levels of an insertion network over 128 vectors (C++). | L 1 52.8 -> 18.4; L 256 54.1 -> 21.5; L 1024 150.7 -> 45.3; L 2048 288.4 -> 76.9 us | 16 rows a vector op in place of one |
| 2026-11-09 | hand asm level loop | kernel: `moe_route_level.s` (generated): 4 M-slot ops a vector, II 4 | L 1 18.4 -> 15.0; L 1024 45.3 -> 34.9; L 2048 76.9 -> 55.8 us | the loop is at the M slot bound |
| 2026-11-09 | int32 keys + bitonic merge | kernel: keys (value, expert), a bitonic merge of the 4 lists of a row | L 2048 55.8 -> 57.7 us (the merge loops were not unrolled) | base for the next two rows |
| 2026-11-10 | unroll the merge, key and out loops | kernel: `#pragma unroll` | L 2048 57.6 -> 49.9 -> 47.1 us; L 1 15.3 -> 14.0 us | straight-line vector code |
| 2026-11-10 | two value buffers | kernel + design: the level values go tx0 -> tx1 -> tx0; the buffers of a level are in different L1 banks | L 1 13.6 -> 12.7; L 1024 30.9 -> 28.5; L 2048 46.7 -> 42.5 us; 3.55 -> 0.6 stall cycles a trip | a store and the next load of one buffer stall the core 1 cycle |
| 2026-11-10 | sum of the two days | interleaved A/B against the first version | L 1 .. 128 52.6-58.3 -> 12.8; L 256 53.9-58.7 -> 16.0; L 1024 150-156 -> 29.2; L 2048 288 -> 43.0 us (140 -> 21 ns a row). Bit-exact. | - |
| 2026-11-10 | fault fixes | host: range check of the shim BD step and wrap (throws; before: a silent cut). Stack 13824 -> 9216 B. Test: 18 shapes, ties, guard block. | - | - |
| 2026-11-12 | `moe_route_s` (short L) | new program: blocks of 16 rows, 2 cores a column, shim-direct, no mem tile buffer | against `moe_route`: L 1 12.7 -> 9.1; L 8 12.8 -> 9.0; L 64 12.7 -> 12.0 us; it lost above 96 rows | 1 BD in, 1 BD out, 1 token a core |
| 2026-11-12 | no limit on L (user rule) | sequence: the rounds of a stream are the D3 dimension of the in BD (`{rounds, 1, CORES_PER_STREAM x BLOCK_ROWS, EXPERTS / 2}`). D3 has no size field. Before: the rounds were D2 with a 12-bit wrap, so `sequence()` threw when a column had more than 4095 rounds (L above 1.57 million). Now it throws only for a logits buffer above 4 GiB (32-bit BD byte offset) and for a logits row of more than 65536 bf16 (22-bit step). Kernel, dataflow, program unchanged. | before: L <= 1.57 M. After: L 4097 .. 3 M PASS (section 3). Time of L 2048 / 4096 unchanged (42.8 / 68.7 us). | D3 counts rounds with the buffer length (32 bit) |
| 2026-11-12 | U4: `moe_route_s` removed (user decision) | the program, its design, kernel, host namespace and test moved to `../deprecated/moe_route/`; `PROGRAMS := moe_route`. `moe_route::metadata` serves every L. | small L, `moe_route` against `moe_route_s`: L 1 12.7 against 9.1 us (3.6 us lost; the user accepts it); L 8 12.8 against 9.0; L 16 12.8 against 9.1; L 32 12.9 against 9.6; L 64 12.8 against 12.0; L 96 12.7 against 12.4. Nothing changes above L 96. | rule of the user: an old design does not stay for a small gain at some L |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | L 1 12.7 -> 15.7; L 8 12.8 -> 15.8; L 64 12.8 -> 15.8; L 256 15.9 -> 16.8; L 1024 28.5 -> 29.4; L 2048 42.8 -> 43.3; L 1700000 22202 -> 22272. Unit: us a call. | `fill_idle`: +3.0 us at L <= 64, +1.0 at L 256; L >= 1024 within 3 % |
| 2026-11-29 | ZOL key pack + register merge + sequence bundle + `rerun=true` | kernel (`moe_route.cc`): replace unrolled `split4` x 4 + `aie::downshift` (`vups`/`vsrs`) + `key[4][8]` stack array with `lt`/`select` key pack (`interleave_zip` before `filter_even/odd`) into dead `ti` scratch (bank 3, ZOL II 43, 0 spills) and 3-pass in-register bitonic merge (ZOL II 56, 0 spills); host (`moe_route_seq.hpp`): 1 `DES_SYNC` bundle a column, `metadata` sets `rerun = true` | PM `8196 -> 5060 B` (-3136 B); stack ~8.5 KB -> ~4 KB; L 1024 `29.9 -> 28.1`, L 2048 `42.8 -> 39.9`, L 4096 `73.7 -> 65.5`, L 16384 `252 -> 218.0`, L 65536 `960 -> 814.6`, L 1700000 `24251 -> 20481.8 us` (-15.5 %); bit-exact (`--cmp` 0 differing experts, max `|dw| 0.0` for `ROUTER_X="mx36"` and `"bf16"`; verified 2026-11-29, HW run) | post-level C++ dropped from ~1360 to ~840 cycles a 32-row block |

How `moe_route_s` was made right (2026-11-11 / 12), kept as a lesson: the first build gave `ERT_CMD_STATE_TIMEOUT` and wrong rows.
The cause was the out BD of the core: it had `sizes` and `strides` but no `length`. A tile BD with no `length` sends the WHOLE
buffer (512 words), not the product of its sizes (256 words). Fix: `length = OUT_BLOCK_WORDS` on the BD. The first theory
(stack too small) was wrong.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs on the test host (not in git); every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| L 1 | - | 15.7 | 15.6 | 0.0 | 45 | 12.7 | +23.6 % |
| L 8 | - | 15.8 | 15.7 | 0.3 | 45 | 12.8 | +23.4 % |
| L 64 | - | 15.8 | 15.7 | 2.3 | 46 | 12.8 | +23.4 % |
| L 256 | - | 16.8 | 16.7 | 8.8 | 50 | 15.9 | +5.7 % |
| L 1024 | - | 29.4 | 29.3 | 20.1 | 42 | 28.5 | +3.2 % |
| L 2048 | - | 43.3 | 43.1 | 27.2 | 41 | 42.8 | +1.2 % |
| L 1700000 | - | 22272 | 22194 | 44.0 | 40 | 22202 | +0.3 % |

- `fill_idle`: L 1 .. 64 15.7 to 15.8 us (12.7 OFF), L 256 16.8 (15.8 OFF), L 1024 29.4 (28.6 OFF). One column works at L <= 128. Above L 1024 no change.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-12 on HW (`make test`, quiet machine, load 2). All 26 cases PASS: wrong experts 0, guard block untouched,
max |dw| 2.3e-5 .. 7.5e-5, cosine 1.00000000, rel L2 4.3e-5 .. 9.6e-5.

| L | us | ns a row | first version us | floor us (model) | % of floor |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.7 | - | 52.6-58.3 | 5.2 | 41 |
| 8 | 12.8 | - | 52.6-58.3 | - | - |
| 16 | 12.8 | - | 52.6-58.3 | - | - |
| 32 | 12.9 | 400 | 52.6-58.3 | 7.5 (L 36) | 58 |
| 64 | 12.8 | 200 | 52.6-58.3 | - | - |
| 96 | 12.7 | 132 | 52.6-58.3 | - | - |
| 128 | 12.7 | 99 | 52.6-58.3 | - | - |
| 129 | 15.9 | 123 | 52.6-58.3 | - | - |
| 256 | 15.9 | 62 | 53.9-58.7 | 7.5 | 47 |
| 385 | 21.7 | 56 | - | - | - |
| 1024 | 28.5 | 28 | 150-156 | 12.6 | 44 |
| 2048 | 42.8 | 21 | 288 | 18 | 42 |
| 4096 | 68.7 | 17 | not measured | 29 (L 4095) | 42 |
| 4097 | 73.7 | 18 | - | - | - |
| 8192 | 128.4 | 16 | - | - | - |
| 16384 | 234.4 | 14 | - | - | - |
| 65536 | 882 (one run of 958 in the test, load) | 13.5 | - | - | - |
| 800000 | 10536 | 13.2 | - | - | - |
| 1700000 (more than 4095 rounds a column) | 22202 | 13.1 | - | - | - |
| 3000000 (probe, not in the test) | 39266 | 13.1 | - | - | - |

The slope from L 65536 to L 1.7 million is 13.05 ns a row: no visible cost of a large round count. The time is linear, so
the D3 count has no hidden step. GB/s of the DDR: 44 (576 B a row at 13 ns).
Floor: `../../redesign/rowops/REPORT.md` section 2. It assumes a top-k kernel that was not built (see section 4).
Numerics: experts and weights of `moe_route` are bit for bit those of the first version.

## 4. What limits the speed now

- L <= 128 is launch bound. `moe_route` is flat at 15.7-15.8 us since `fill_idle` (12.7-12.9 us before it and with it OFF; 1 column, 1 block a core). The removed `moe_route_s` was 9.1 us
  for L <= 16 (3.6 us less).
- Each more active column adds 1.5-3 us (L 128: 12.7, L 256: 15.9, L 384: 16.9 us). L 385 needs a second round in column 0: 21.7 us.
- `rerun`: all numbers of this file are rerun calls. This op had `rerun` from the start, so there is no before / after.
  The engine gets `rerun` only where two calls of the same program follow each other in a runlist and the app sets it. Today
  the engine sets `rerun` nowhere, and this op runs one time a layer (code read, 2026-11-12). So an engine call is a warm
  call. Its time was not measured; the other row ops show about 6-8 us more.
- L >= 1000 is core bound. Model: T = 8-12 us (launch) + 4.6 us for each round of a column. A block of 32 rows is 5.9k core
  cycles: 4.25k in the 8 levels (the asm loop uses the M slot 16 of 16 cycles) + 1.45k for keys, merges, softmax and out.
- The DDR is not the bound: 2048 rows read 1 MB. Contiguous rows (`--cols 256`) are only 2 us faster.
- So this op is at 41-47 % of its floor at long L, not at 85-100 % as the other row ops. The levers are (a) a new top-k
  kernel and (b) a fusion with the router matmul, which saves the launch (items 1 and 2 of section 6).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| `BdBatch` sequence (2026-11-18; the class of `conv1d`: all BD words in one uC DMA chain, then the pushes by rank) | A/B 2 rounds, same results: L 1 16.0 -> 16.35, L 2048 42.45 -> 44.3 us. Reverted (the copy is on the test host, not in git). | L 1 has 5 BDs: no gain. At L 2048 the first column starts later (all BD words go before the first push) |
| transposing DMA with an inner dimension of size 1 | wrong data | aiecc folds size-1 dimensions; the inner dimension of a tile BD is linear. Move pairs of words. |
| unroll of the exp2 / softmax loop | L 2048 47.1 -> 46.3 us, but wrong weights (cosine 0.958; experts right) | do not unroll that loop. Peano defect; the cause was not found. |
| asm: load x 8 cycles ahead with 2 more registers | the assembler rejects `y8` | only y0 .. y7 exist |
| explicit L1 banks only (no second value buffer) | L 2048 57.6 against 57.3 us | banks alone do not help; the store -> load of ONE buffer is the stall |
| contiguous logits rows (`--cols 256`) | 2 us faster | DDR is not the bound |
| `moe_route_s` above 96 rows (the removed program) | L 128 15.4 against 12.8; L 2048 82.6 against 42.6 us | 6 cores and 16-row blocks lose when each core has more than one block |
| a new dataflow checked by "the launch ends" | missed the BD `length` fault for a day | check a new dataflow with an echo kernel and a pattern kernel |
| value-only network + threshold scan (analysis, not built) | the scan is about 10 cycles a hit, 256 hits a block = 2.5k cycles (no vector compress); ties lose their order | the report's 2.4x model does not hold |

## 6. Open items

1. Top-k kernel: a sort-8 + merge-keep-8 network on int32 keys (value << 16 | 255 - expert). Model: 2112 M ops a block
   against 4096 today, about 1.5x for the block, bit-exact order. Needs a new asm generator. Not built.
2. Fusion "router matmul -> moe_route" (REPORT section 6, F6): the logits are not written and not read back, and one launch
   less. Model: the launch (7-13 us) + 20 us at L 2048. Blocked: user decision; needs a small-N matmul program with this
   kernel as a post stage. The decode path has this form (`moe`).
3. Small L (L <= 96): the 3.6 us the removed `moe_route_s` saved came from 1 BD in, 1 BD out and 1 token a core. A mem tile
   fan-out with fewer BDs a column could give part of it back. Not built.
4. The cost of each active column (1.5-3 us) and the round grain at L 385 .. 512: no action.
5. L above 4 GiB of logits (4.19 million rows at 512 bf16 a row) needs the BD base offset in more than 32 bits: not possible
   in one call. A caller can split the call.

## 7. Known faults and limits

- Logits must be finite. NaN and +-inf are not tested. A row of all -inf is not tested.
- The caller sizes `logits` and `out` for the padded L (32 rows). Rows past L are read and written.
- L has no limit of its own. The BD fields that depend on L (2026-11-12; field limits: `launchlib/include/launch/rt/shimbd.hpp`;
  a size or step above its field makes `build_shim_bd` throw, except a step, which is cut silently):

  | BD | field | value | limit | action |
  |---|---|---|---|---|
  | in, full rounds of a stream | D3 size = rounds of the column | up to L / 384 | none (D3 has no size field; the BD ends at its 32-bit buffer length) | none |
  | in, full rounds | D3 step = CORES x block_in words | 4 x 32 x row words | 22 bit: 4194303 words | `sequence()` throws for a logits row of more than 65536 bf16; does not depend on L |
  | in, a half round / the spare blocks | D2 / D1 size = at most CORES_PER_STREAM x BLOCK_ROWS rows | 64 | 12 bit | none |
  | in, all BD base offsets | byte offset of a block | blocks x 32 x row bytes | 32 bit (4 GiB) | `sequence()` throws for a logits buffer above 4 GiB |
  | out (linear) | buffer length = real blocks of a column x OUT_BLOCK_WORDS | up to L / 3 x 16 words | 32 bit words | none |
  | out, base offset | CORES x first round x OUT_BLOCK_WORDS words | - | 32 bit bytes: out above 4 GiB | none in practice (L above 67 million) |
  | RTP | none (the kernel gets its block count from the lock count) | - | - | none |

- Stack: 9216 B (needs 8576 B). PM 8356 B of 16128 B.
- General sizes: EXPERTS a multiple of 4, TOP_K a power of 2. Only 256 / 8 ran on HW.
- Platform fault (CAUSE FOUND AND FIXED 2026-11-14: a uC with no work in a call of a runlist; the launch library now gives every kernel work on every uC; see `../../rms_add/bf16/NOTES.md` section 7. The old record follows): on 2026-11-11 the OLD program (also its build of 2026-11-10) gave `UC_CRITICAL_ERROR` in a random
  rerun kernel while 7 job chains used the NPU. Not reproduced on a quiet machine.
- `README.md` says "only shim MM2S 0 and 1 are on the fast network". That is out of date: all 4 are 512 bit.

## 8. Engine change list

1. Nothing must change. The engine calls `moe_route::metadata(L, MOE_ROUTER_ROWS, logits, out)` for every L (code read,
   2026-11-12: it never called `moe_route_s`). Same arguments, Binds and layouts.
2. L has no limit: the caller needs no check of L. The rows read and written are L rounded up to 32 (as before): the
   buffers for L rows must have room for the padded rows.
3. After `make copy` the package has one program and `moe_route_params.hpp` only. `moe_route_s_params.hpp` in the engine's
   `pkg/moe_route/include` is stale: delete it.
4. `rerun` is legal. It pays only when two calls of this program follow each other.

## 9. How to build, test, trace; where the detail is

```
make -C moe_route/bf16 package | test    # ARGS="--L 1,256 --calls 100 --runs 5 --cols 512 --save F --cmp F"; the default list has L 1 .. 4096 and 4097 .. 1.7 million (60 s)
make -C moe_route/bf16 trace | dataflow  # one call of 1024 rows, column 0
python3 kernel/asm/gen_level_asm.py # only after a change of the asm level loop (writes moe_route_level.s)
```

`config.toml`: `EXPERTS` and `TOP_K`. Tuned: 256 / 8. General and not supported: section 7.
The test has 6 row kinds (normal, negative, all ties, 0.5 grid, +0 / -0 / tiny, large) and a guard block after the output.
The experts are compared with the CPU's in the CPU's order (ties: the lower expert first), the weights with the fp64 softmax.

- Floorplans, the output layout, the result tables: `README.md`.
- Floors, the top-k candidates, the fusion list: `../../redesign/rowops/REPORT.md` sections 2, 4.6, 6.
- The removed program `moe_route_s`: git history, `../deprecated/moe_route/README.md`.
- The full old work log (trace, assumption audit, review, the debug of `moe_route_s`):
  `../../redesign/notes_archive_2026-11-12/moe_route_NOTES.md`.
- There is no prototype of this op. The asm method came from `aie4-prototypes/Gate_Delta_Net_decode_single_tile/asm`.
