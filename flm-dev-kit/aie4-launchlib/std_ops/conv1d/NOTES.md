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
