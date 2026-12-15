<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# conv1d: notes

> STATE 2026-11-14 (step 9 check): 1 program, `conv1d`. `make test` 23 PASS, 0 timeouts. Final speed: L 1 12.0, L 2048 663.5, L 65536 20008 us (101 GB/s at L 2048, 95 % of model;
> [../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). Small-L calls are about 0.3 us slower than on 2026-11-12 (`fill_idle`). Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Checked 2026-11-23 (git log, code grep): all ops run on uC 0 since commit `b3be78ff9` (2026-11-18). The speeds below are from before it unless a row says "single uC".

The op is the causal depthwise conv1d + SiLU of the linear (Gated DeltaNet) layers in prefill:
`y[t][c] = act(sum_k w[k][c] xs[t + k][c])` with 4 taps over D = 8192 channels (q | k | v, 16 KB a row), for L rows.
`act` is `ACTIVATION` in `config.toml` (build time): `"silu"` (the model) or `"none"` (y = the sum, a plain depthwise conv).
The 3 state rows come from the conv cache and go back to it.
State today: one program. It supports `rerun`. L has no limit of its own (2026-11-12): tested up to L 65536. For L >= 256 it is
at the DDR model.

All numbers: us a call, 1 cold call + 100 reruns (L > 2048: 20 reruns), warm median, measured on HW, unless a line says
something else. GB/s = all bytes of the call (x + y = 32 KB a row) divided by the time of the call.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `conv1d/conv1d` | every L >= 1 | 3 columns x 4 cores; each core takes a band of channels on its own shim MM2S; 2 rows a step in 4 short loops (conv in hand asm); one shim S2MM a column for y | main |

Entry point: `conv1d::metadata(L, x, w, state_in, y, state_out)` in `host/conv1d_seq.hpp`. There is no second program.
The stream form `conv1d_s` (one fused pass, fp32 rows in registers) is a design in the report. It was not started.
The decode path does not use this op: `gdn_decode` does the decode conv itself.

## 2. Progress log

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| before 2026-11-09 | baseline | kernel: one long loop for conv + silu, not pipelined (41 cycles a vector, 2520 cycles a pair of rows). One uC for all columns. The w BD runs one time a launch, so `rerun` hangs. | L 1 28.0; L 37 65.3; L 256 295.6 (28 GB/s); L 2048 2175.8 us (31 GB/s). Warm calls. | - |
| 2026-11-09 | short loops + one uC a column | kernel: 2 rows a step; loops conv, d (exp2), rc (seed), r1y; the fp32 rows stay in L1 between the loops. The clamp is `max(s, -44)` before the mac. Sequence: `seq.uc(per_column)`. | L 1 28.0 -> 17.6; L 256 295.6 -> 120.0 (28 -> 70 GB/s); L 2048 2175.8 -> 832 us (31 -> 81 GB/s) | Peano pipelines each short loop. It does not pipeline one long fp32 chain. |
| 2026-11-09 | loops merged where it helps | kernel: exp2 + add of 1 in one loop (II 2); seed + c in one loop (II 4) | L 256 120.0 -> 115.4; L 2048 832 -> 795.7 us | fewer passes over L1 |
| 2026-11-10 | `pass_rc2` | kernel: the rc loop does 2 vectors a trip | 4 -> 2 cycles a vector; L 256 115.5 -> 106.5; L 2048 796 -> 724 us (84 -> 93 GB/s). Same y bits. | a vector register lives longer than a trip of 1 vector; 2 vectors use distinct registers |
| 2026-11-10 | hand asm conv, II 8 | kernel: `cv_conv2` (generated): 8 MACs a trip of 2 rows, the V slot is full | 13 -> 8 cycles a trip; L 256 106.5 -> 96.2; L 2048 724 -> 646 us (93 -> 104 GB/s, quiet machine). Same y hash. | Peano reaches 13 cycles a trip for 8 MACs with each pointer layout |
| 2026-11-10 | fixed ring pointers | kernel: `slot(k)` for the x rows, a fixed y slot for a pair | a pair 735 -> 713 cycles; the time is inside the noise | no reads of the ping-pong words |
| 2026-11-10 | one y stream a column | dataflow: one shim S2MM and one mem tile MM2S a column carry y and state_out (runs of 5.6 KB). Before: 2 S2MM with 2.8 KB runs. | loaded machine: L 2048 872-894 -> 642-668 us; L 4095 1273-1690 -> 1238-1254 us; L 1 17.4-17.8 -> 16.8 us. Stable. | long write runs; 2 BDs and 1 wait less a column |
| 2026-11-10 | sum of the two days | interleaved A/B against the first version, warm calls | L 1 28.0 -> 17.0; L 37 65.3 -> 27.7; L 256 295.6 -> 98.1; L 2048 2175.8 -> 667.8 (31 -> 100 GB/s); L 4095 4325.7 -> 1245.8 us | - |
| 2026-11-11 | `rerun` | dataflow + kernel: no w BD. w comes as the first 4 rows of the ring of a core in each launch; the kernel copies it. RTP words first, no RTP lock. | L 1 17.0 -> 11.4; L 36 27.6 -> 23.8; L 256 97.0-100.1 -> 91.3-95.1; L 2048 662-689 -> 653-680 us. Same y hashes. | a rerun call does not reset and reload the cores (about 6 us) |
| 2026-11-12 | no limit on L (user rule) | sequence: the rows of the x and y BDs are the D3 dimension (`{n, 1, 1, W}`, step D). D3 has no size field: the BD ends at its 32-bit buffer length. Before: the rows were D2 with a 12-bit wrap, so `MAX_ROWS` = 4095 (design constant) and `sequence()` threw above. `MAX_ROWS` is gone from the design and the params header. Kernel, dataflow, program unchanged. | L 4095 / 4096 / 4097 / 8192 / 16384 / 65536 PASS (state bit-exact): 1304 / 1270 / 1264 / 2478 / 4916 / 19614 us (103 .. 109.5 GB/s). L <= 2048 unchanged within the noise (the y bits of the old build were not compared again: the CPU reference and the bit-exact state hold in all 23 cases). | D3 counts rows with the buffer length; no pass is needed |
| 2026-11-12 | `ACTIVATION` in the config | design + kernel: key `ACTIVATION` ("silu" or "none") gives `ACT` in the params header; the kernel uses `if constexpr` (no RTP word, no branch at run time, the loops of the other function are not in the object). `none`: `pass_cvt` (y = bf16(s)) after the conv. Kernel symbol `conv1d_silu` is now `conv1d_core`. Tests follow `ACT` (CPU reference, fp64 reference). | silu: same y hash at all 6 L tried (1, 37, 37o, 256, 256o, 2048) and 22 of 22 cases PASS; time unchanged. none: all 22 L (1 .. 65536) PASS, y bit-exact against the fp32 CPU sum (rel cpu 0), state exact; L 1 11.2, L 256 91, L 2048 652, L 65536 19878 us. PM image: silu 6068 B, none 5236 B. | one binary per function needs no run time branch; the user chose the config over an RTP word |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | L 1 11.7 -> 12.0; L 256 90.3 -> 91.7; L 2048 641.8 -> 663.5; L 65536 19614 -> 20008. Unit: us a call. | `fill_idle`: +0.6 us at L 1 (conv1d uses all 3 columns); the rest is noise |
| 2026-11-18 | `BdBatch` (decode fixed time) | sequence only, one `emit()` a column: the RTP words and the BD words of the column are one uC DMA chain (DES_SYNC); the pushes without a token are DMA copies to the queue registers, one chain per push rank, each rank starts with a WRITE_32; the token pushes last. The BD of the largest buffer arg stays a plain `npu_dma_memcpy_nd` (the ELF arg count = largest plain arg + 1). Single uC. | A/B vs HEAD, same hashes (L 1 y 038f14d3fc6987e7, L 2048 a0a9fc84b5df34b5): L 1 rerun 20.6 -> 14.5 (3 rounds), warm 25.4 -> 18.9; L 2048 rerun 657.1 -> 651.5 (4 rounds, new first), warm 657.8 -> 653.7. One `emit()` for all 3 columns: L 1 rerun 13.8, but L 2048 +5..+10 us in 8 rounds (both orders): column 0 starts late. | each BD as its own DES_SYNC costs 0.12-0.15 us more than in one chain; each push as Write32 about 0.03 us more than a copy in a chain |

Fault found on the way (2026-11-09): with `t = min(mac(...), cap); e = exp2(t)` Peano put the `vmin_ge` and the `vexp2`
that reads it in adjacent bundles. The exp2 values were wrong on HW (cosine 0.77). Rule: a `vmin_ge` / `vmax_lt` result
must not feed a `vexp2.fp32` in the next bundle (gap >= 2). A `vmac.f` -> `vexp2.fp32` pair is safe.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs on the test host (not in git); every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| L 1 | 16.6 | 12.0 | 12.0 | 2.7 | 83 | 11.7 | +2.6 % |
| L 8 | 18.7 | 14.2 | 14.1 | 18.4 | 73 | - | - |
| L 64 | 36.6 | 32.2 | 32.1 | 65.1 | 85 | - | - |
| L 256 | 98.3 | 91.7 | 91.6 | 91.5 | 93 | 90.3 | +1.6 % |
| L 1024 | 346.7 | 341.0 | 336.6 | 98.4 | 93 | - | - |
| L 2048 | 666.7 | 663.5 | 662.7 | 101.1 | 95 | 641.8 | +3.4 % |
| L 65536 | 19982 | 20008 | 19970 | 107.3 | 99 | 19614 | +2.0 % |

- `fill_idle`: 0.4 to 1.2 us a call at L <= 256 (L 1 12.0, 11.4 OFF). Above L 256 no change (L 2048 +3.4 %, L 65536 +2.0 % against the notes: inside the noise of the notes, 7a had 659.5 and 19673).
- A warm call (no rerun) minus a rerun call, us: L 1 +4.6, L 8 +4.5, L 64 +4.4, L 256 +6.6, L 1024 +5.7, L 2048 +3.2, L 65536 -26.0.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-12 on HW (`make test`, 1 cold + 100 reruns, 20 above L 2048; load 3 from other jobs: the numbers
can be 3 % slower than on a quiet machine).

| L | us | GB/s | build of 2026-11-10 us (warm) | first version us (warm) | floor us (model) | % of floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.7 | launch bound | 16.9-17.3 | 28.0 | 10 | 85 |
| 5 | 12.9 | - | 18.1 | 32.4 | - | - |
| 36 / 37 | 23.7 | 51 | 27.5-27.7 | 65.3 (L 37) | 21 | 89 |
| 256 | 90.3 | 93 | 97.0-100.1 | 295.6 | 87 | 96 |
| 2048 | 641.8 | 105 | 661.7-688.6 | 2175.8 | 631 | 98 |
| 4095 | 1304 | 103 | 1245.8 (2026-11-10, quiet) | 4325.7 | 1252 | 96 |
| 4096 | 1270 | 106 | - (not allowed) | - | 1252 | 99 |
| 4097 | 1264 | 106 | - | - | 1255 | 99 |
| 8192 | 2478 | 108 | - | - | 2470 | 100 |
| 16384 | 4916 | 109 | - | - | 4920 | 100 |
| 32768 (probe, 3 runs) | 10128 | 106 | - | - | 9830 | 97 |
| 65536 | 19614 (19608 in a probe) | 109.5 | - | - | 19660 | 100 |

The time fits T = 17 us + 0.299 us x L from L 4096 up (the slope of L 16384 to 65536 is 0.2995 us a row). A pass or a BD
split would show as a step: there is none. The floor at long L is the model of `../../redesign/rowops/REPORT.md` section 2 scaled
with L (`model`, not measured again).
Numerics: y rel L2 6.5e-4 .. 8.7e-4 against the bf16 CPU reference, cosine 0.9999986 against fp64, state bit-exact in every
case (L 1 .. 65536). The y bits were those of the first version on normal data (same hash, 2026-11-10). Where |s| > 44 the
far tail differs (below 3.5e-18).

## 4. What limits the speed now

- L <= 9 is launch bound. L 1 is 12.0 us (11.7 us on 2026-11-12; `fill_idle` adds 0.6 us here): 3 columns, each with 14 shim BDs and 4 RTP words on its uC. All 3 columns
  always work, because the channels of a row are split over the 12 cores.
- `rerun`: in the op test it saves about 6 us a call (L 1: 17.0 -> 11.4 us). The engine gets it only where two calls of
  the same program follow each other in a runlist and the app sets `rerun`. Today the engine sets `rerun` nowhere, and this
  op runs one time a layer (code read, 2026-11-12). So an engine call is a warm call: the time of 2026-11-10.
- L >= 256 is DDR bound: 99-109 GB/s mixed read + write, at 96-100 % of the DDR model. The old time model still holds
  for warm calls: T = 17 us + 0.300 us x L.
- The core is as fast as the DDR. A pair of rows is 713-730 cycles = 0.60 us, which is the DDR time of a pair.
  After the first data a core never waits on a lock (trace, L 256, 2026-11-10).
- Where a pair goes (730 cycles): `cv_conv2` 215, `pass_r1y` 151, the row step 117 (4 lock operations), `pass_d` 110, `pass_rc2` 103.
- The lever that stays at long L is a fusion with the op before (the qkv projection) or after (`gdn_prefill`): the qkv row
  or the conv row (16 KB) is not written to DDR and read back. Both pairs are GDN only (item 1 of section 6).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| one fused loop (conv + silu) with `restrict` and walking pointers | 62 cycles a vector, not pipelined | split a long fp32 chain into short loops |
| clamp with `min` after the mac, before `vexp2` | wrong y on HW (cosine 0.77) | see the fault above |
| unroll by 2 of `pass_d` / `pass_r1y`; rc by 4 vectors | 3.5 cycles a vector (was 2 / 3); 3 (was 2) | find the trip size by compile probes |
| merge loops: conv + d; d + rc; rc + r1y | 28 against 17 cycles a trip; 9 against 6; 11 against 7 a vector | merged loops lose the pipeline |
| 4-row steps (two designs, 2 days) | L 2048 650-667 against 653-668 us; L 37 26.7 against 27.7 us | no gain at long L (DDR bound) |
| y on 2 shim S2MM with 2.8 KB runs | L 2048 872-894 us and 645-920 us from process to process | one y stream of long runs a column. Cause of the slow case: not found (all 4 DDR lanes were in use). |
| column split 704 / 704 / 640 (each y run starts on a 512 B boundary) | L 2048 672-681 against 667-674 us | no gain; 2 columns get 5 % more work |
| no-compute build as a "floor" | L 2048 702 us: slower than the real op | 12 idle cores in lock step burst the DDR. A no-compute build is not a floor. |
| x and y as linear regions (diagnostic, wrong data) | L 2048: both strided 856-908, y linear 651-661 us | the strided y writes cost the most |
| `aie::tanh` for the sigmoid (analysis only) | error estimate 1.2e-3 (limit 1e-3) | rejected |

## 6. Open items

1. Fusions `qkv projection -> conv1d` (F4) and `conv1d -> gdn_prefill` (F8): 32 KB a row less each, 620 us at L 2048
   (model; the op is 668 us). Both are GDN only: the user does not want GDN-only pairs.
2. L 1: half of the BDs of a column on its minor uC. The platform report gives about 1 us. Not tried.
3. Mem tile fan-out of x, w, state (1 shim MM2S a column): 9 of 14 BDs less a column, about 2 us at L <= 37 (model). Limits:
   at most 3 row slots in a mem tile channel (16 BDs), stale-slot risk with a broadcast. Not built.
4. `conv1d_s` (one fused asm pass): model 0-3 % at long L, equal at L 1. Only useful as a stage of a fusion. Not started.
5. One asm loop for d + rc2 and fewer lock operations: no gain at L >= 256 today. Not built.
6. General sizes: built from the config, not run on HW.
7. A buffer of more than 4 GiB (L 262144 rows of 16 KB) was not run: the D3 address walk of the x and y BDs is tested to
   1 GiB (L 65536). Section 7.

## 7. Known faults and limits

- L has no limit of its own (2026-11-12). The BD fields that depend on L (field limits: `launchlib/include/launch/rt/shimbd.hpp`;
  a size above its field makes `build_shim_bd` throw, a step above its field is cut silently):

  | BD | field | value | limit | action |
  |---|---|---|---|---|
  | x of a core (`SHIM_BD_X`) | D3 size = rows | L | none: D3 has no size field; the BD ends at its 32-bit buffer length (words = L x band / 2) | none |
  | x, y | D3 step | D = 8192 bf16 = 4096 words | 22 bit: 4194303 words (D <= 8.3 M channels) | none; does not depend on L |
  | x, y | D0 | band width W of a core (about 683 channels); y: CORES x W | 12 bit words | none; does not depend on L |
  | y (`SHIM_BD_Y`) | D3 size = rows | L | none | none |
  | w, state in, state out | fixed sizes (TAPS or STATE_ROWS rows) | - | - | none |
  | all base offsets | `COL_BASE`, `k x COL_WIDTH` of the band: bytes in a row | at most 16 KB | 32 bit | none; the Bind offsets of the arena (x, y, state) must stay below 4 GiB |
  | RTP word (row count) | int32 | L | 2^31 | none |
  | the walk of the x and y addresses (row x step) | not a BD field | up to L x 16 KB | not known: tested to 1 GiB (L 65536) | a call above 4 GiB (L 262144) was not run. A caller can split such a call into two (the state rows carry over: state_out of the first call is state_in of the second). |

- TAPS must be 4 (the asm conv and the w layout). D must be a multiple of 128, 4608 .. 24576. The test needs the CPU
  reference of the model (`static_assert` on D).
- Numerics: s < -44: silu is clamped to its value at -44. s > 265: silu = s. NaN goes through. Outlier rows (conv sums
  up to +-1000) PASS.
- Build trap: `make test` does not rebuild `build/*.exe` when `host/conv1d_seq.hpp` changes. Remove the exe files after a
  sequence change. A stale exe made a host-only diagnostic look valid one time.
- Build trap: after you add `-g`, remove the cached kernel object, or the old object is linked.
- `cv_conv2` needs 12 or more vectors a core (`static_assert`). It saves p6, p7, r8. Stack 128 B.
- Platform fault (CAUSE FOUND AND FIXED 2026-11-14: a uC with no work in a call of a runlist; the launch library now gives every kernel work on every uC; see `../../rms_add/bf16/NOTES.md` section 7. The old record follows): on 2026-11-11 one test of this op failed (`ERT_CMD_STATE_TIMEOUT`, `UC_CRITICAL_ERROR` in a rerun
  kernel) while 7 job chains used the NPU. The same code passed `make test` 3 times and 20 cold starts before it.
- The y of the last row has one guard row after it in the test (poisoned 0xff): an out of range write is an error. No pad rows
  are read or written: the rows read and written are exactly L.

## 8. Engine change list

0. `config/conv1d.toml` of the engine needs the key `ACTIVATION = "silu"` (added 2026-11-12; a config with a missing or unknown key stops the build).
1. Refresh `pkg/conv1d` (`make copy`). The call `conv1d::metadata(L, x, w, state_in, y, state_out)` is the same.
   `RTP_LOCK_NAME` and `MAX_ROWS` are gone from `conv1d_params.hpp` (the engine does not use them: code grep, 2026-11-12).
2. L has no limit: the engine needs no check of L and no split of a long chunk for this op.
3. No pad rows: the rows read and written are exactly L.
4. `rerun` is legal. It pays only when two calls of this program follow each other. The engine has no such place today.

## 9. How to build, test, trace; where the detail is

```
make -C conv1d/bf16 package | test     # ARGS="--L 1,37,256,37o --calls 100 --rerun 0|1"; `o` = an L with outliers; the default list has L 1 .. 65536 (90 s)
make -C conv1d/bf16 test CONFIG=$PWD/conv1d/config_none.toml OP_BLD=$PWD/conv1d/build/none   # the ACTIVATION none build (test both after a kernel change)
make -C conv1d/bf16 trace | dataflow   # one call of 256 rows, column 0
PEANO_BIN=<peano>/bin python3 kernel/asm/gen_conv_asm.py kernel/asm/cv_conv2.s    # only after a change of the asm loop
```

The test prints an FNV hash of the timed y: the same hash means the same bits. Compare builds with it.
`config.toml`: `D` (channels), `TAPS` and `ACTIVATION` (`"silu"` or `"none"`). Tuned: D 8192, TAPS 4, silu. A new function is a new
`ACT_*` value in `iron/conv1d_design.py` (`ACTIVATIONS`), an `if constexpr` branch in `kernel/conv1d.cc` and a reference in the tests. General: D a multiple of 128, 4608 .. 24576 (not run on
HW). Not supported: TAPS other than 4.

- Floorplan, Bind layouts, the two result tables: `README.md`.
- Floors, the DDR model, `conv1d_s`, the fusion list: `../../redesign/rowops/REPORT.md` sections 2, 4.5, 6.
- The full old work log (all tries, trace table, assumption audit, lineage, review):
  `../../redesign/notes_archive_2026-11-12/conv1d_NOTES.md`.
- Prototype: `FLM_Xclbin_AIE4/Conv1d_bf16_single_tile/` (1 tile, 3 taps, no SiLU), deleted in an earlier commit.

---

# conv1d_mxint8: notes

> STATE 2026-11-25 (wave 2): 1 program, `conv1d_mxint8`. x in MX36 (the y of `dqmm_mxint8`), y out in MXINT8 33 B
> blocks (the qkv of `gdn_prefill_mxint8`), w and state bf16. Peano C kernel plus hand asm `cv_conv2` and
> `rcy_deq_put` (silu + MX put + the dequant of the next x rows in one loop). `rerun` works; `make trace` works.
> Bit-exact to the kernel model at all L, mixed runlist PASS, chain `conv1d_mxint8 -> gdn_prefill_mxint8` PASS (HW run).
> Speed: equal to or faster than the old mx op (bf16 x) from L 37 up; 2-6 % slower than bf16 `conv1d` (section 4).

The op is `conv1d` (the causal depthwise conv + SiLU of the Gated DeltaNet layers in prefill) with MX rows in and out:
`y[t][c] = MX(act(sum_k w[k][c] xs[t + k][c]))` (fp32 into the MX conversion of the stream port), 4 taps, D = 8192 channels, L rows (run-time value, no limit).
All numbers: us a call, 1 cold call + 100 reruns (above L 2048: 20), median of 5, HW run, unless a line says other.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `conv1d_mxint8/conv1d_mxint8` | every L >= 1 | 3 columns x 4 cores, bands 768 / 640 / 640 channels; x MX36 into a ring of 8 slots a core; the kernel makes x bf16 (identity MX MMAC), convolves 4 rows a step, y goes out on the core stream as MXINT8 (port conversion) | main |

Entry point: `conv1d_mxint8::metadata(L, x, w, state_in, y, state_out)` in `host/conv1d_mxint8_seq.hpp`, the same
call as `conv1d`. Config: `config.toml` (silu), `config_none.toml` (ACTIVATION none). D must be a multiple of 512.

Interface against the twin `conv1d` (bf16):

| tensor | `conv1d` | `conv1d_mxint8` |
|---|---|---|
| x | `[L][D]` bf16 (16 KB a row at D 8192) | `[L][X_ROW_BYTES]`, X_ROW_BYTES = 36 D / 32 (9216 B): D / 32 MX36 units (4 x [E][8 int8], the same E) |
| y | `[L][D]` bf16 | `[L][Y_ROW_BYTES]`, Y_ROW_BYTES = 33 D / 32 (8448 B): D / 32 OCP blocks [E8M0][32 int8] |
| w, state_in, state_out | bf16 | the same (state bit-exact; state_out may alias state_in) |
| config keys | D, TAPS, ACTIVATION | the same |
| `rerun` | yes | yes |

## 2. Progress log

| date | change | before -> after | why |
|---|---|---|---|
| 2026-11-23 | first version: bf16 x, MX y (port conversion), asm `rcy_put` II 6 | L 65536: Peano 44526 -> 21503 us | the stream port quantizes; one fused loop at the port rate |
| 2026-11-25 | x in MX36 (wave 2): ring of RING slots of MX36 rows; the kernel dequantizes (identity MX MMAC) into a bf16 ring xb | interface of the chain (dqmm_mxint8 -> conv -> gdn) | 44 % less x bytes; the identity MMAC is exact |
| 2026-11-25 | lever 1: the dequant inside the rcy loop (`rcy_deq_put`: pop in A, MMAC in V2, free slots of the II 24 / 4 vectors loop) | about 9 % at long L (separate deq pass -> 0 extra cycles) | the rcy loop is port bound, its A and V2 slots were free |
| 2026-11-25 | lever 1b: 2 rows a call of `rcy_deq_put` (when the 2 ring slots are back to back) | about 7 % | half the prologue / epilogue and lock calls |
| 2026-11-25 | lever 2: a step table (`Step`: conv args, ring slots, xb row, pair flag) of XB / 2 entries | L 65536 22268 -> 20802 us (6.6 %); y bit-exact (hash) | no modulo math and no pointer build a step (rows2 overhead was 17.5k of 117k cycles) |
| 2026-11-25 | ACTIVATION none: asm `cvt_deq_put` (y = MX(s) put + the same deq as `rcy_deq_put`, one loop; replaces `pass_cvt_mx` + the C deq) | L 65536 26344 -> 16670 us (old none, bf16 x: 20116); y hash unchanged | the none path had a separate C deq pass a row |
| 2026-11-25 | lever 3: the identity bytes and the step table are built before the header lock wait | no change measured (L 1 15.4 us) | they were already short |
| 2026-11-26 | lever A: 4 rows a step (`step4`: 2 `cv_conv2`, 1 `pass_d` and 1 `rcy_deq_put` call (2 at the ring wrap) for 4 rows; step table of XB / 4 entries, STEP_ROWS 4) | L 1024 340 -> 306 us, L 65536 20659 -> 18760 us (about 8-10 %); y hashes unchanged (20 L) | half the step glue and lock calls a row |
| 2026-11-26 | `put_words` (state out): 4 x 16-word vector loads before 4 puts, then 16-word and 4-word unrolled tails | trace L 1: 1209 -> 771 cycles; L 1 15.4-15.9 -> 15.2-15.4 us; y hashes unchanged | the scalar loop waited on each load |

## 3. Speed today

HW run 2026-11-26 (`<work>/r2/mxint8/w/W4-lin/q3_c*.log`): `make test`, 1 cold + 100 reruns, median of 5; two
runs of each op, mx and bf16 alternate. Range = the two runs.

| L | mx 2026-11-25 | mx now | bf16 `conv1d` | now / bf16 |
|---|---|---|---|---|
| 1 | 15.4 | 15.2-15.4 | 14.5-14.7 | 1.04-1.06 |
| 32 | - | 23.2-23.3 | 24.0-24.3 | 0.96 |
| 128 | - | 48.3-48.4 | 53.0-53.8 | 0.90 |
| 1024 | 340.1 (L 1023) | 305.9-306.2 | 327.7-330.9 | 0.93 |
| 2048 | 658.1 | 599.2-604.2 | 643.6-652.9 | 0.93 |
| 4096 | 1308.3 | 1210.2-1212.0 | 1268.1-1285.1 | 0.95 |
| 65536 | 20658.5 | 18762.7-18781.6 | 19527.2-19546.5 | 0.96 |

Accuracy (HW run 2026-11-25, `full5.log`): all 20 L (1..9, 37, 100, 256, 1023, 2048, 4095..4097, 8192, 16384,
65536) PASS: blocks off 0 against the kernel model, state exact, guard ok; dequantized y vs fp64: cos 0.99992-0.99993,
rel L2 1.18e-2 .. 1.23e-2 (the MX step); mixed runlist (60 calls, rerun) PASS.
ACTIVATION none (`none_test6.log`, 13 L, 1 cold + 20 reruns): ALL PASS, mixed runlist (39 calls) PASS, y hashes the same as
before `cvt_deq_put`. us: L 1 15.3, 8 17.1, 37 23.7, 100 37.7, 256 78.4, 1023 276.7, 2048 539.1, 4097 1093.5,
8192 2118.9, 65536 16670.2 (old none with bf16 x: L 65536 20116).
After lever A + `put_words` (2026-11-26, `W4-lin/q3_none.log`, 1 cold + 100 reruns, median of 5): ALL PASS, the 13 y
hashes the same; us: L 1 15.5, 8 17.3, 37 23.2, 100 36.4, 256 74.0, 1023 260.1, 2048 503.0, 4097 1024.9, 8192 1964.4,
65536 15612.3.
Chain test (`host/test_conv1d_gdn_chain.cpp`, L 1, 37, 256, 2048): chain = split bit for bit (y, conv state, o, S);
o vs the fp32 CPU chain cos 0.99990 rel 1.4e-2 .. 1.5e-2; S vs fp32 on the NPU y cos 0.999997 rel 2.4e-3.
Time of a pair: L 1 99.2, L 37 163.6, L 256 576.0, L 2048 4135.9 us.

## 4. What limits the speed now

- Core bound at all L >= 37. The time is the time of the 768-channel cores (column 0). The MX y band of a core must
  be whole 32-bit words: a multiple of 4 blocks = 128 channels. D 8192 = 64 x 128, so 4 of the 12 cores get 6 x 128
  = 768 channels (bf16 `conv1d`: 704). Per channel the new op is about 3 % faster than bf16 `conv1d`.
- The loops (after 2026-11-28 optimization, section 11): `rcy_deq_put` and `rcy_put` run at L = 21 cycles per 4 vectors
  = 5.25 cycles a vector (14-cycle prologue, `lc = nq - 1`; bound by 8 M-slot `vsub.32` ops and 5 temp y registers, not
  the stream port: 4 MX33 blocks = 132 B = 2.06 stream beats, and `cvt_deq_put` runs 4 blocks in 10 cycles = 2.50 cyc/vec).
  `cv_conv4`: single 16-cycle ZOL across 4 rows (V slot full, 11 L1 loads vs 18 in 2x `cv_conv2`, zero bank conflicts).
  `pass_d`: 2 cycles a vector (V bound).
- `make trace` (L 256, column 0, HW run 2026-11-25, `build/trace/conv1d_mxint8/summary.txt`): 104.3k cycles (117.1k
  before lever 2), issue 94 %. Core 0,3: `rcy_deq_put` 43.0k (41 %, 24.3 cycles a trip of 4 vectors, the port rate),
  `cv_conv2` 29.6k (28 %, 8.0 a trip, V bound), `pass_d` 15.1k (14.5 %, 2.0 a vector, V bound), the step glue 7.7k
  (7.4 %: lock calls, loop), the header lock wait 4.4k (the launch), `put_words` (state out) 1.9k.
  The core waits on the x lock only about 0.1k cycles: the DDR feed is not the bound.
- Small L (1..9): launch bound, 0.5-0.9 us above bf16 `conv1d`. Trace L 1 (2026-11-26): the core waits 3.5-5.9k cycles
  on the header lock; the work after it is about 2.2k cycles. The op runs its sequence on uC 0 (single-uC rule);
  bf16 `conv1d` still uses one uC a column. Not fixable inside the op under the single-uC rule.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| `pass_d` inside the rcy loop | no schedule: the M slot is full at II 24 | check the slot table before a fusion |
| `pass_d` inside `cv_conv2` | V bound: 8 -> more cycles a trip | - |
| x rows before the header lock | no gain; ordering risk | - |
| lever 3: setup before the header wait | equal within noise | the setup was short |
| one asm loop for conv + silu + MX put (2026-11-24) | no register allocation at II 12..14 | see `<work>/r2/mxint8/opt/cv/` |
| point latency models for rcy (II 6) | wrong bits | use a window [+1, +2] for each multiplicand and vsub.32 write (generator docstring) |
| `vconv.bf16.fp32` 1 cycle after `vmov.conv.mxint8.fp32` | wrong mantissas | gap of 3 cycles |

## 6. Open items

1. 768-channel bands: 5-6 % against bf16 at long L. A 704 band needs y units of fewer than 4 blocks (not whole words).
   An idea, not tried: 2 cores of a column share one stream word at their border.
2. The `rcy_deq_put` prologue (about 44 cycles a call, 2 calls a pair of rows): about 1-2 % at long L.
3. L 1..9: 0.5-0.9 us slower than bf16 `conv1d`: sequence / launch bound (section 4), not core work.
4. Fusion with `gdn_prefill_mxint8` (the y row is its qkv row): GDN only, the user does not want GDN-only pairs.

## 7. Known faults and limits

1. Hang in the first call (2026-11-23, HW run, FIXED). The core output stream sends 512-bit beats; a shorter put waits
   until the beat is full or TLAST comes (AIE4 spec 5.3.2, p.257). A launch sends (L + 6) U words; with U = 165 it can
   end in a partial beat. Fix: TLAST on the last word of the launch.
2. L has no limit (the x and y BDs walk rows in D3, as `conv1d`). Tested to L 65536.
3. TAPS must be 4. D a multiple of 512. `cv_conv2` needs 12 or more vectors a core; `rcy_deq_put` 2 or more units of 128.
4. The ring of x slots and xb must have the same size (`static_assert(RING == XB)`): the step table uses one index.
5. Build trap: a test with a CONFIG other than `config.toml` needs `gdn_prefill_mxint8.toml` and `gdn_decode.toml`
   beside the config (makefiles/op.mk `other_config`; the test reads their params headers).

## 8. Engine change list

1. x is MX36 and y is MXINT8 (section 1). The producer of x is `dqmm_mxint8`, the consumer of y is
   `gdn_prefill_mxint8`. The call `conv1d_mxint8::metadata(L, x, w, state_in, y, state_out)` keeps the signature.
2. `rerun` is legal.

## 9. How to build, test, trace; where the detail is

```
make -C conv1d/mxint8 package | test | trace        # test: ARGS="--L 1,37,256 --calls 100 --runs 5"
# ACTIVATION none: a config folder with the other configs beside it (section 7.5)
N=/tmp/none; mkdir -p $N; cp conv1d/mxint8/config_none.toml $N/conv1d_mxint8.toml
cp gdn_prefill/mxint8/config.toml $N/gdn_prefill_mxint8.toml; cp gdn_decode/bf16/config.toml $N/gdn_decode.toml
make -C conv1d/mxint8 test CONFIG=$N/conv1d_mxint8.toml OP_BLD=$N/conv1d_mxint8
# chain test: build gdn_prefill_mxint8 and link its package into build/pkg
build/test_conv1d_gdn_chain.exe --package build/pkg [--L 1,37,256,2048]
```

- Asm generators: `kernel/asm/gen_conv_asm.py` (cv_conv2), `kernel/asm/gen_rcy_asm.py` (rcy_put, rcy_deq_put, cvt_deq_put; the
  schedule and timing rules are in its docstring). The Makefile assembles the checked-in `.s` files.
- PM: silu 9948 B, none 8932 B (largest image; 16 KB bank; HW build 2026-11-26).
- Work logs: `<work>/r2/mxint8/w/W2-conv/` (build and test logs of 2026-11-25), `<work>/r2/mxint8/conv1d/`.

## 10. 2026-11-28: `valid < L` NPU state capture (`bf16` and `mxint8`)

- `host/conv1d_seq.hpp` and `host/conv1d_mxint8_seq.hpp` add optional `int valid = 0` (`0` means `valid = L`) to
  `sequence(...)` and `metadata(...)`. Static runlists built once for a fixed chunk `L` keep `valid = 0` (all 4 shim
  MM2S channels per column already feed cores 0..3, and `SHIM_BD_X`/`SHIM_BD_Y` lengths are fixed at build time),
  while dynamic runlists can pass `0 < valid < L` at call build time.
- When `0 < valid < L`, the sequence runs `n = min(L, ceil(valid / 32) * 32)` rows so `y` covers the full 32-row chunk
  for `gdn_prefill`, and writes `RTP_IDX_ROW_COUNT = n` and `RTP_IDX_VALID = valid` (`RTP_LEN = 2`).
- Each core saves the 3 input rows `[state_in; x][valid .. valid + STATE_ROWS - 1]` into its L1 `st` buffer before the
  input ring overwrites them, then streams `st` as `state_out` (`[STATE_ROWS][D]` bf16). When `valid == L`, the kernel
  streams directly from the input ring with no extra copy.
- Verified on HW (2026-11-28, `make test DESIGN=bf16` and `make test DESIGN=mxint8`, `ACTIVATION` `"silu"` and `"none"`):
  all `(L, valid)` cases `(128, 37)`, `(512, 300)`, `(64, 37)`, `(32, 3)`, `(32, 2)` pass with bit-exact `state_out`
  (in-place and out-of-place reruns) and 0 `mxint8` blocks off.

## 11. 2026-11-28: `conv1d_mxint8` core-bound optimization (`L = 21` `rcy_deq_put`, single-ZOL `cv_conv4`, `cvt_deq_put` `L = 10`)

Root cause of `609.4 us` (`59.4 GB/s`) at `L = 2048` (verified 2026-11-28, HW `make trace DESIGN=mxint8`, `TRACE_L = 256`, Col 0 `W = 768`):
- Note on GB/s: `conv1d_mxint8` transfers 17,664 B/row (9,216 B MX36 `x` + 8,448 B MX33 `y`) vs 32,768 B/row in `bf16` (0.539x bytes/row).
- Core `(0,2)..(0,5)` total 96.1k cycles (92.0 % issue rate, zero x-lock / mem-tile stall -> 100 % core-compute bound on Col 0):
  `rcy_deq_put` 39.2k (40.8 %, `L = 24` ZOL + 44-cyc prologue), `cv_conv2` x2 28.5k (29.6 %, 22.6k ZOL + 5.9k call/prologue/epilogue/219 L1 bank-conflict stalls), `pass_d` 13.7k (14.2 %, II = 2.0 V-bound), `conv_launch` 13.0k (13.5 %, 7.6k `h_cons` wait + 3.9k step glue).

Optimizations applied (verified 2026-11-28, HW run, 0 blocks off, identical `y hash` across `L = 1 .. 65536`):
1. `rcy_deq_put` and `rcy_put` (`kernel/asm/gen_rcy_asm.py`): 4-vector modulo schedule tightened from `L = 24` (6.00 cyc/vec, 44-cyc prologue) to `L = 21` (5.25 cyc/vec, 14-cyc prologue, `lc = nq - 1`), converting `d2 -> r0'` in place with `vsub.32` and keeping all 12 vector loads per unit as 1024-bit `vldb` in B-slot while `y0` (`mxi_y0`), `y1` (`1.0f`), and `y6` (`RCP_MAGIC`) stay untouched. (HW rule found: 512-bit `vlda` loads to Bank 3 `d` collide with unaligned 144 B `xs` FIFO pops across 128 B boundaries.)
2. `cvt_deq_put` (`ACTIVATION = "none"`): tightened to `L = 10` cycles / 4 vectors (2.50 cyc/vec, 7-cyc prologue, `lc = nq - 1`).
3. Single-ZOL 4-row `cv_conv4` (`kernel/asm/gen_conv_asm.py`, `II = 16`, `lc = n - 1`, zero stack frame): computes all 4 rows in one pass over `n` 32-channel blocks (`y4..y7` accumulators, `p0` stride `m0/m1`, `p7` stride `m2/m3`), placing all 4 `w` loads in A-slot (Bank 2) and all 7 `x` loads in B-slot (Bank 1) (11 loads vs 18 in 2x `cv_conv2`, zero bank conflicts). (HW rule found: `lda rX, [pY]` -> scalar ALU `sub` has 5-cycle latency on AIE4, vs 4 cycles for `lda pX`.) Stack-free `cv_conv2` (`p6, p7` saved in `r28, r29`) also trims `bf16` `conv1d` (`659.5 -> 631.3 us` at `L = 2048`, PM 6,636 B).
4. `load_identity(ident)` gated by `rows.pp[PP_IDX_ID] == 0` so the MX identity matrix is built and staged once on the first launch (`PP_LEN = 2`).

Measured on HW (2026-11-28, `D = 8192, TAPS = 4`, PM `12,168 B` silu / `8,804 B` none, 0 blocks off, state exact):

| variant / metric | L = 256 | L = 1024 | L = 2048 | L = 4096 | L = 8192 | L = 65536 |
|---|---:|---:|---:|---:|---:|---:|
| `mxint8` silu before (`1c+100r` / `>2k: 20r`) | 87.7 us (51.6 GB/s) | 315.4 us (57.3 GB/s) | 609.4 us (59.4 GB/s) | 1212.0 us (59.7 GB/s) | - | 18770.0 us (61.7 GB/s) |
| `mxint8` silu after (`1c+100r` / `>2k: 20r`, med of 5) | **80.1 us (56.5 GB/s)** | **286.2 us (63.1 GB/s)** | **554.7 us (65.2 GB/s)** | **1121.5 us (64.5 GB/s)** | **2184.0 us (66.3 GB/s)** | **17180.0 us (67.4 GB/s)** |
| `mxint8` silu after (`1c+20r`, `LAUNCHES=20`, med of 7) | 81.4 us (55.6 GB/s) | 306.3 us (59.1 GB/s) | **575.3 us (62.9 GB/s)** (was 630.5) | **1112.5 us (65.0 GB/s)** | **2162.6 us (66.9 GB/s)** | **17179.3 us (67.4 GB/s)** |
| `mxint8` `ACTIVATION=none` (`1c+20r`, med of 5) | 62.8 us (72.0 GB/s) (was 78.4) | - | **385.2 us (93.9 GB/s)** (was 539.1) | - | - | - |
| `bf16` `conv1d` silu (`1c+100r` / `>2k: 20r`, med of 5) | 93.8 us (89.4 GB/s) | 331.1 us (101.2 GB/s) | **631.3 us (106.3 GB/s)** | 1273.8 us (105.4 GB/s) | 2511.2 us (106.9 GB/s) | 19807.7 us (108.4 GB/s) |

## 12. 2026-12-09: Native `DILATION >= 1` and general `TAPS >= 2` (`bf16`, `mxint8`, `q8_1`)

Motivation: Qwen4-35B-A3B PLE (`Qwen4MoeTextPLELayer._short_conv`) uses a dilated causal depthwise conv1d
(`D = 8192`, `TAPS = 4`, `DILATION = 3`, `ACTIVATION = "silu"`, `STATE_ROWS = (TAPS - 1) * DILATION = 9`).
Added optional `DILATION` (default `1`) and relaxed `TAPS >= 2` across `bf16`, `mxint8`, and `q8_1`, with
`config_d3.toml` for the Qwen4 PLE shape (`STATE_ROWS = 9`).

Key changes:
1. **Hand-scheduled `cv_conv2_d` (`kernel/asm/gen_conv_asm.py`, `kernel/asm/cv_conv2.s`)**:
   - 2-row 4-tap dilated conv1d (`II = 8` cycles = 4.00 cyc/vec, 100 % V-slot bound, `lc = n - 2`, zero stack frame).
   - Uses `p2, p4, p6, p7` for Row A taps and `p3, p5`, plus modifier toggle pairs `(m2, m3)` on `p6` and `(m4, m5)` on `p7`
     to step between Row A and Row B for taps 2 and 3 (8 independent row pointers). Saves `p6, p7, m5, r8` in `r28, r29, r27, r26`.
   - **HW rule found (verified 2026-12-09, AIE4 HW bisect)**: pairing `lda p3, [p0, #0]` with `mov m1, r1` in the same bundle
     failed to write `p3` (leaving `p3` at its entry value from `rows2`), replacing Row B tap 0 with `b3`. Loading `p3` at
     `[p0, #28]` in an unpaired bundle before `padda` fixed it cleanly.
2. **Design & L1 ring generalization**:
   - `bf16` (`iron/conv1d_design.py`): `RING` = next power of 2 `>= max(8, TAPS, STATE_ROWS + 2 * STEP_ROWS)` (`8` for d=1, `16` for d=3).
     When `RING + Y_SLOTS > 16`, uses 1 core-tile BD with `iteration=(RING, W_MAX, 0)` (avoids the 16-BD core-tile limit).
     Shrunk `r0`/`c_` work buffers to `1 * W_MAX` (they only hold one row at a time) so Bank 0..3 stay `<= 32 KiB` each.
   - `mxint8` & `q8_1` (`iron/conv1d_mxint8_design.py`, `iron/conv1d_q8_1_design.py`): keep `RING = 8` for DMA BDs;
     `XB` = smallest multiple of `RING` `>= STATE_ROWS + STEP_ROWS` (`8` for d=1, `16` for d=3), with `XB_OFF = (4 - STATE_ROWS % 4) & 3`
     so `x[0]` lands at a multiple of 4 (`XB_OFF = 1` for `STATE_ROWS = 3`, `3` for `STATE_ROWS = 9`).
   - All three designs enforce per-bank 32 KiB L1 checks at build time.
   - All three kernels dispatch: `TAPS == 4 && DILATION == 1` -> `cv_conv2`/`cv_conv4`, `TAPS == 4 && DILATION > 1` -> `cv_conv2_d`,
     `TAPS != 4` -> `pass_conv1_gen` + `transpose_w_gen`.

Verified on AIE4 HW (2026-12-09, `make test`, 1 cold + 100/20 reruns, median of 5; all `L = 1..65536`, `mixed`, `valid < L`, `state exact`, `guard ok`):

| design | config (`TAPS, DILATION`) | PM (free) | L = 1 | L = 256 | L = 2048 | L = 65536 | accuracy |
|---|---|---|---:|---:|---:|---:|---|
| `bf16` | `4, 3` (`config_d3.toml`) | 8,160 B (7,968 B) | 14.0 us | 97.2 us (86.3 GB/s) | 678.6 us (98.9 GB/s) | **21149 us (101.5 GB/s)** | `cos 0.99999860`, `off 0` |
| `mxint8` | `4, 3` (`config_d3.toml`) | 14,976 B (1,152 B) | 15.9 us | 88.2 us (49.0 GB/s) | 589.2 us (58.7 GB/s) | **18326 us (60.4 GB/s)** | `blocks off 0`, `cos 0.999928` |
| `q8_1` | `4, 3` (`config_d3.toml`) | 12,800 B (3,328 B) | 19.7 us | 1033.6 us (4.6 GB/s) | 8145.3 us (4.6 GB/s) | - (tested to 4097) | `cos 0.9999668` |
| `bf16` | `4, 1` (`config.toml` reg.) | 6,816 B (9,312 B) | 11.8 us | 91.6 us (91.5 GB/s) | 645.5 us (104.0 GB/s) | **20253 us (106.0 GB/s)** | `cos 0.99999860`, `off 0` |
| `mxint8` | `4, 1` (`config.toml` reg.) | 12,288 B (3,840 B) | 12.7 us | 80.5 us (53.7 GB/s) | 551.1 us (62.8 GB/s) | **17215 us (64.3 GB/s)** | `blocks off 0`, GDN chain PASS |
| `bf16` | `3, 2` (general fallback) | fits 16 KB | PASS | PASS | PASS | 37139 us (57.8 GB/s) | `cos 0.99999859`, `off 0` |
| `mxint8` | `3, 2` (general fallback) | 11,392 B (4,736 B) | 13.3 us | 157.5 us (27.5 GB/s) | 1164.7 us (29.7 GB/s) | 36703 us (30.2 GB/s) | `blocks off 0` |
