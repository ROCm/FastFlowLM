<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe: notes

> STATE 2026-11-14 (step 9 check): 2 programs, `moe` and `moe_norm`. `make test` 27 PASS, 0 timeouts. Final speed: 1 row 140.3 us (118.9 GB/s, 92 % of model), 4 rows 133.7 us a row
> ([../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). All on uC 0 (single uC). Open (numerics): about 2 % of the tokens exceed the test gate 3.4e-3 by 1 bf16 ulp of the shared-expert scale (cosine >= 0.99998).
> Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Checked 2026-11-23 (git log, code grep): all ops run on uC 0 since commit `b3be78ff9` (2026-11-18). The speeds below are from before it unless a row says "single uC".

moe computes the whole MoE block of one token row in one call, on 12 cores (3 columns x 4): the router (256 logits),
the top 8 and their softmax, the 8 routed experts, the shared expert and the weighted sum. A row reads 16.68 MB of
Q4_K weights (9 experts of 1.82 MB and the router, 0.3 MB). `moe_norm` also does the rms_add in front (decode).
State today: 140 to 141 us a row on a quiet machine, at the DDR model of 2026-11-09. No code change on 2026-11-11/12.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `moe_norm` | one row (decode), rms_add folded in | 3 expert slots a column; router on column 2; 2 W shim channels a column | main (the engine's decode call) |
| `moe` | rows >= 1 (rows > 1 run in turn in one call) | the same kernel and design, `NORM` = 0 | main for rows > 1; not called by the engine |

- Both programs pass `make test` (2026-11-12). Program memory: `moe` 11120 B (was 12128 B), `moe_norm` 11984 B (was 13056 B) of 16128 B (verified 2026-11-29, package build).
- The engine calls `moe::norm_metadata` only. Its prefill uses dqmm and moe_route, not `moe`.

## 2. Progress log

All dates are 2026 (10-29 and 10-30: old timing, best of runlists of 16 calls). Numbers: us a row as
`moe` 1 row / `moe` 4 rows a call / `moe_norm` 1 row, unless one number is given.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 10-29 | baseline (chess kernel) | one W shim channel a column | 1 row: 192 us | one shim MM2S streams about 35 GB/s |
| 10-29 | two W channels a column | dataflow: each half of a round on its own shim channel | 192 -> 174 us | 2 DDR streams a column |
| 10-29 | BD writes behind the router; statics out of DM | sequence, kernel | 174 -> about 160 us | not recorded |
| 10-29 | router in column 2 only | floorplan | 160 -> about 155 us; 4 rows: -2.5 us a row | not recorded |
| 10-30 | Peano port (not tuned) | compiler: chess -> Peano | 155 / 142 / 160 -> 165 / 149 / 172.5 | slower: a port only |
| 11-09 | METHOD: rerun timing | test: 1 cold + 100 reruns, poison, check | 165 / 149 / 172.5 -> 164.6 / 152.1 / 162.1 | not a speed-up; the method does not move moe |
| 11-09 | vector `top_k` | kernel: 8 rounds of max, lowest index, remove | 1 row: 164.6 -> 158.4; 4 rows: 152.1 -> 148.1 | the old insertion sort took 15.4k cycles |
| 11-09 | one uC a column (rows = 1) | sequence, design: tokens of shim c to its own uC | 1 row: 158.4 -> 154.3 | the 3 columns copy BD addresses in parallel |
| 11-09 | `MT_SLOTS` 2 -> 4 | design: mem tile W buffers 606 KB -> 1.2 MB | 153.8 / 147.6 / 156.6 -> 153.8 / 145.6 / 151.3 | inside the noise; kept (free capacity) |
| 11-09 | v1 = the 3 changes above | interleaved A/B against the baseline | 157.3 / 148.5 / 159.8 -> 147.7 / 140.3 / 146.6 | - |
| 11-09 | v2: asm q groups, `x_chunk` once, router BDs first | kernel, sequence | 147.7 / 140.3 / 146.6 -> 141.2 / 133.2 / 140.1 | the core was a co-bound with the DDR |
| 11-11, 11-12 | no change kept | one sequence try gave no gain; `moe_early` not built (sections 5, 6) | moe_norm: 147.7 -> 147.1 (noise, load 5 to 8) | - |
| 11-12 eve | dead code out | test: the unused `#include <numeric>`; comments and README text that were wrong (`stage_l1`, `Rt::` names, `--iters`, config keys, the path `docs/q4k_weights.md`, "prefill rows use rms_add + moe": the engine runs the experts as `dqmm` jobs) | no code change: the 6 kernel objects (`moe`, `moe_norm`, their asm leaves) are byte for byte the same; `make test` rc 0 (3 runs) | - |
| 11-18 | single uC (rule of 11-18), push order | sequence: all on uC 0. Order: router BDs first; first expert of columns 1, 0; their other experts; column 2's routed experts last | v0 -> v1 (first expert first): 142.7 / 133.5 / 143.8 -> 140.5 / 130.7 / 141.5; v1 -> v2 (+ router first, routed BDs 1, 0, 2): 143.0 / 132.9 / 144.4 -> 140.7 / 132.4 / 140.1 (other session, load 1.3-1.6) | one uC does the columns in series; the old order (column 2 first, then 1, 0) put 2 BD copies in front of the waiting columns. Bit-identical (`--cmp` against v0). Production `make test` x 3: all PASS, median 140.7 / 131.8 / 140.0 (verified 2026-11-18, HW run, logs on the test host) |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | moe, 1 row a call 141.2 -> 140.3; moe, 4 rows a call (us a row) 133.2 -> 133.7; moe_norm, 1 row (rms_add inside) 140.1 -> 140.0. Unit: us a call. | no change: 15 kernels, 6 uCs used |
| 2026-11-29 | register `top_k`, 32-bit expert offset, `DES_SYNC` bundling, `rerun=true` | kernel (`moe_kernel.hpp`): rewrite `top_k` in registers (`bf16 -> int32` monotone key + `aie::reduce_max`, 0 B stack vs 2816 B, no `__fixsfsi`, ~300 vs ~2160 cycles) and 32-bit expert offset (`__muldi3` gone); host (`moe_seq.hpp`): `rerun = true` on `metadata`/`norm_metadata`, 1 `DES_SYNC` per column for `first_bds`/`out_bds`/`routed_bds` (with `x + router` pushed before `gate + shared` on col 2) and 2 experts a bundle in `push_routed` | PM `-1008 B` (`moe`) / `-1072 B` (`moe_norm`); packets `696888 -> 653688 B` (-43.2 KB); `make test` `143.4 / 133.9 / 143.4 -> 141.1 / 131.6 / 142.9 us/row`; `--cmp` 0 of 14336 words differ (verified 2026-11-29, HW run) | faster top-k before routed experts and fewer uC DMA jobs / XRT patches |

- 11-09 in sum: 1 row -10.2 %, 4 rows -10.3 %, `moe_norm` -12.3 %. All outputs are bit-identical to the Peano port.
- Rates after v2: 118 / 125 / 119 GB/s (16.68 MB a row). The asm q groups are mvm's (II 38). The old sort ran before
  columns 0 and 1 could start, so it was on their critical path.
- v2 also removed `__floatunsisf` libcalls from `top_k` (4.3k cycles) and moved the gate acquire after the router panel.
- `moe_norm` against rms_add + moe as two calls (chess, 10-29): 158 to 162 us against 170 to 173 us.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs on the test host (not in git); every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe, 1 row a call | - | 140.3 | 139.7 | 118.9 | 92 | 141.2 | -0.6 % |
| moe, 4 rows a call (us a row) | - | 133.7 | 133.3 | 124.8 | 96 | 133.2 | +0.4 % |
| moe_norm, 1 row (rms_add inside) | - | 140.0 | 139.8 | 119.1 | 92 | 140.1 | -0.1 % |
| rms_add + moe, 2 calls, no rerun (20 calls) | - | 166.6 | 166.0 | 100.1 | - | - | - |

- us a ROW. `moe` 1 row, `moe` 4 rows a call, `moe_norm` (with rms_add) 1 row. Model `7 us + 16.68 MB / 137 GB/s` = 128.8 us. All inside 1 % of the notes. `rms_add + moe` as two calls (no rerun, 20 calls) is 166.6 us.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-09 (`make test`, 1 cold + 100 reruns, median of 5 interleaved runs, quiet machine) unless a date is given.

| shape | program | us a row | GB/s | us before 11-09 | floor us (model) | % of floor |
|---|---|---:|---:|---:|---:|---:|
| 1 row | `moe` | 141.2 | 118 | 157.3 | 128.8 | 91 |
| 4 rows a call | `moe` | 133.2 | 125 | 148.5 | - | - |
| marginal row of a 4-row call | `moe` | 130.5 | 128 | - | 121.8 | 93 |
| 1 row with rms_add | `moe_norm` | 140.1 | 119 | 159.8 | 128.8 | 92 |
| 1 row with rms_add (2026-11-11, load 5 to 8) | `moe_norm` | 147.7 | 113 | - | 128.8 | 87 |
| 4 rows a call (2026-11-11, load 5 to 8) | `moe` | 140.5 | 119 | - | - | - |

- Floor (model, design report) = 7 us launch + 16.68 MB / 137 GB/s. The marginal row has no launch.
- The same binary read 141 to 158 us in one afternoon. Only an interleaved A/B in one session counts.
- There is no quiet-machine number after 2026-11-09. The code is the same.
- Numerics: bit-identical before and after the tuning (`--cmp`). Against `cpux::expert_ffn`: rel L2 2.6e-3 to 6.4e-3,
  cosine >= 0.99998. Against the kernel's own numerics ("exact"): rel L2 1.7e-3, cosine 0.9999986.
  `[x | h']` of `moe_norm` is bit-identical to the rms_add app.

## 4. What limits the speed now

- The DDR read. Model of 11-09: 11.6 us launch + 16.68 MB / 128 GB/s = 142 us. The decode row is at it (141.2).
- The route window. Columns 0 and 1 cannot start before the top 8 is known. In that time 2 of the 6 W streams read DDR.
  The design report puts 8.7 us of the 11.3 us gap to the floor here (model). The other 3.7 us are launch cost above 7 us.
- Trace (`moe_norm`, column 2, cold launch, 2026-11-12): 171.8k cycles, issue 62.5 %, LOCK 51k to 55k cycles.
  The chunk loop takes 808 to 948 cycles a trip; 170 to 310 of them are LOCK wait. The DDR feed is the bound.
- Column 2 is done 7.5k to 12.3k cycles before column 1 takes its partial sum. Columns 0 and 1 end the launch.
- `top_k` is 2160 cycles (1.3 % of the launch). The router panel is 8 chunks x about 545 cycles a core (4.4 us).
- Core capacity (model): 686 bundles a chunk = 199 GB/s for 12 cores against 137 GB/s of DDR. The slack is 31 %.
  So the core is a co-bound when the DDR is quiet (quiet trace of 11-09: issue 74 %).
- Engine: each decode call is a warm call (+6.4 us, measured on mvm). The table above shows rerun times.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Bound test (11-18): routed BDs with fixed experts, pushed at t = 0, no BD copy | wrong output; 138.5 / 147.6 / 142.9 against v2 143.7 / 140.7 / 140.6: no clear gain | With one uC, the DDR idle time of the route window is not the limit now. Do not build `moe_early` for it. |
| Router BDs before the x BDs (11-11) | `moe_norm` 147.7 -> 147.1; 4 rows 140.5 -> 140.7: noise | The uC ops of the route window are not on the critical path. |
| 12 W streams (4 shim channels a column) | not built; 6 streams reach 136 to 141 GB/s (probe, 11-11) | The loss is the route window, not the stream count. |
| Shared expert on another column | not built: it changes the fp32 sum order of column 2 | Not bit-exact. The bit-exact move is the router to column 0. |
| One uC a column for rows > 1 | not used: a column can overwrite the BDs of a parity that is in use | Rows > 1 stay on uC 0. |
| W BDs of 151 KB (DDR probe, 3 x 2 streams) | 58.7 GB/s; 303 KB a BD: 125.7 GB/s | Keep a round (303 KB) or more in one BD. |
| Trace on a loaded machine (11-09) | LOCK 47 %: looked feed-bound; the quiet trace: issue 74 % | The bound moves with the DDR load. Trace on a quiet machine. |
| Stack 4096 B with the asm q groups | aiecc measures 4224 B and stops | `STACK_BYTES` = 6144. |
| `aie::lt(int vector, scalar)` + `select` | crashes Peano | `top_k` uses fp32 `eq` and `select` (indices are exact in fp32). |

## 6. Open items

1. `moe_early` (new program): router on column 0, shared expert on column 2 from t = 0, the top 8 go east with a packet
   merge on column 1. Bit-exact. Expected: about -2 us of 147 (model: 0.3 MB more in the window / 137 GB/s = 2.2 us).
   Needs a new design, a kernel role and a host sequence. Not built: the gain is at the 2 us line.
2. Shorter route: the asm prologue packing of the mvm prototype (545 -> 422 cycles a chunk) cuts about 1 us of the window.
   A `top_k` of a few hundred cycles cuts about 1.5 us. A us of window is about 0.67 us of the launch (model).
3. Launch cost: 10.7 us measured (141.2 - 130.5) against 7 us (model). No cheap sequence item is left.
4. Balance: column 2 streams 19 rounds, columns 0 and 1 stream 18. Item 1 moves the router round.
5. `moe_norm` for more than one row. Not needed: the prefill engine runs the experts as `dqmm` jobs after `moe_route`.
6. Engine: fewer launches. A fusion of a whole layer is not an option (user).

## 7. Known faults and limits

- No open hang is recorded for moe.
- OPEN, test gate (2026-11-14, step 7b; logs on the test host, not in git). `make test` (4 tokens) and
  `--tokens` 3 to 9 PASS. `--tokens` 12 or more FAILS at token 11: rel L2 3.58e-3 against the kernel numerics (gate 3.4e-3, normal 1.7e-3), cos 0.9999952;
  the same in the 1-row call, the rows call and the runlist (deterministic). 12 other x seeds x 40 tokens (private test copy
  a seed sweep test on the test host, not in git): 9 of 480 tokens (1.9 %) are above the gate (3.4e-3 to 5.0e-3, cos >= 0.99998).
  Cause (HW, `test_moe_alt.cpp`): in these tokens the scale of the shared expert, bf16(sigmoid(gate . x)), of the NPU is 1 bf16 ulp (0.4 to 0.8 %)
  away from the reference. With the reference scale moved by one ulp the error falls to 2.1e-3 (tokens 11, 22, 21: +1 ulp; 34: -1 ulp), and the
  other direction raises it to 6e-3 to 8e-3. One ulp of a top-8 weight does not explain it. Not the Newton steps of `sigmoid32` (SIG_STEPS 3: the same
  tokens and numbers; reverted). The cause of the 1 ulp (exp2 or the logit sum) is open. The gate 3.4e-3 is not changed.
- Limit. `moe_norm` is one row only. All runs on uC 0 (rule of 2026-11-18; one uC a column hangs at random).
- Limit. `top_k` needs `EXPERTS` % 32 == 0. Ties take the lower index. The random test router has no exact ties.
- Test gap. `rows` > 2^16 and a non-contiguous `x_stride` / `out_stride` are not tested.
- Test. `make test` also builds and runs rms_add (`TEST_OPS`). Do not build rms_add at the same time
  (mvm saw `ERT_CMD_STATE_TIMEOUT` in this case on 2026-11-11).
- Reference. `cpux::expert_ffn` rounds each dequantized weight to bf16. So it differs from the kernel by 2.6e-3 to 6.4e-3
  rel L2 (about 1e-2 on real weights). This is not a kernel error.
- Trace. A trace run is one cold launch. It moves with the machine load (176k to 263k cycles for one design family).

## 8. Engine change list

None. The engine keeps `moe::norm_metadata` on program `moe/moe_norm`.

## 9. How to build, test, trace; where the detail is

- `make -C moe/bf16 package | test | trace | dataflow`. `make test ARGS="--tokens 4 --calls 100"`.
  `--save F` / `--cmp F` compare the outputs bit for bit with an earlier run. Use them for each kernel change.
- `make trace` traces column 2 of one row of `moe`. `TRACE_PROGRAM=moe_norm` traces the other program.
- `config.toml`: `D`, `INTER`, `EXPERTS` (a multiple of 32, at most 256; commit `80abdff5e`, 2026-11-20), `TOP_K`, `EPS`. There is one kernel. No tuned variant.
- Detail: [README.md](README.md) (floorplan, Binds, formulas), `../../redesign/decode/REPORT.md` section 4 (floor, route window),
  `../../redesign/notes_archive_2026-11-12/moe_NOTES.md` (the full old log, the assumption audit, the `moe_early` steps).
- Lineage: the asm q groups, the `XChunk` hoist, W through the mem tile and one uC a column come from `../../mvm/bf16`
  (prototype `aie4-prototypes/Q4_K_bf16_MVM_single_tile`). The DDR probe is `aie4-prototypes/12_ddr_read_bw`.
