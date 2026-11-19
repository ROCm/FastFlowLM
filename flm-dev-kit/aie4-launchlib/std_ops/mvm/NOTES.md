# mvm: notes

> STATE 2026-11-14 (step 9 check): 2 programs, `mvm` and `mvm_glu`. Key `X_K` (4096; it was `K_MAX`). Activation codes 0 none, 1 GELU, 2 silu (`common/act_codes.py`). `make test` 6 PASS, 0 timeouts.
> Final speed: 256 x 2048 13.5 us (10.5 us with `fill_idle` OFF; "State today" below is the value of 2026-11-12), 8192 x 2048 83.7 us, lm_head 248320 x 2048 2161 us (136 GB/s, 100 % of model;
> [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). The norm-mode "slowdown" at 2048 rows was a test artefact (fixed: 29.2 us). Overview: [../HANDOVER.md](../HANDOVER.md).

mvm computes y = W x. W is a Q4_K matrix [M x K] in DDR and x is one bf16 row. The op uses 12 cores (3 columns x 4).
Decode calls it for the projections of a token: qkv + z (12288 x 2048, 2 segments), attention qkv (9216 x 2048),
out (2048 x 4096) and lm_head (248320 x 2048). Norm mode (`sequence_norm`) does rms_add (L = 1) in the cores first.
State today: one design, two programs. Large shapes run at the DDR read rate. 256 x 2048 takes 10.4 us (was 14.7).

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `mvm` | all shapes: M, K multiples of 256, K <= `X_K`, 1 to 5 segments, plain or norm | W: shim -> mem tile ping-pong -> core L1; q groups in hand asm | main |
| `mvm_glu` | norm mode; a 64-row panel is [32 gate \| 32 up]; y = 32 values silu(gate) x up | the same design and kernel, knob `GLU` | general variant (GLU) |

- Both programs passed all checks on 2026-11-12: 256 to 248320 rows, K 1024 / 2048 / 4096, glu, norm segments, 20 of 20 cold starts.
- `mvm_glu` at norm 2048 x 2048: 32.2 us. `mvm`: 32.3 us (rerun, 2026-11-11). Other `mvm_glu` shapes in this config: not measured.
- The Qwen3.6 engine calls only `mvm` (`mvm::metadata`, `mvm::norm_metadata`). `mvm_glu` is for a model with a GLU MLP.
- Program memory (2026-11-12 night, with the ACT field): `mvm` 6640 B, `mvm_glu` 6512 B of 16128 B (was 6160 B and 6256 B).
- Activation (2026-11-12 night): the RTP word has a 2-bit field `ACT` (`RTP_ACT_OFFSET` = 26): 0 none, 1 GELU (tanh form), 2 silu.
  The codes are the ones of `mm` (2026-11-14: they were 1 silu, 2 GELU before); one file defines them: `common/act_codes.py`.
  `mvm`: y = act(y). `mvm_glu`: h = act(gate) x up (0 gives gate x up). One value for the whole call (all segments).
  Host: `act` argument of `sequence`, `sequence_norm`, `metadata`, `norm_metadata`. A value outside 0 to 2 throws.

## 2. Progress log

All dates are 2026. Times are us a call. GB/s = Q4_K bytes (M x K x 148 / 256) / time, so the fixed cost is in the rate.
The old notes give one date range (11-06 to 11-09) for the first four rows.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-06..09 | baseline | Peano port; old timing (1 cold + 15 warm calls) | 2048 x 2048: 49.6 us | - |
| 11-06..09 | x part once a launch | kernel: `XChunk` of all chunks made once | 2048 x 2048: 49.6 -> 44.4 us | the x part was made again for each panel |
| 11-06..09 | W through the mem tile | dataflow: shim -> mem tile -> core L1 | 12288 x 4096: 314 -> 241 us (93 -> 121 GB/s) | cause not traced (was shim -> core) |
| 11-06..09 | hand asm q groups | kernel: `q4k_groups.s`, II 38 | compute 1230 -> 535 cycles a chunk; wall time: no change | no wall gain: the cores wait for W |
| 11-09 | METHOD: rerun timing | test: 1 cold + N reruns, y poisoned and checked | 2048 x 2048: 47.6 -> 32.7 us | not a speed-up: a warm call has a reset in it |
| 11-09 | one uC a column | sequence, design | 2048 x 2048: 32.7 -> 30.2 us (74 -> 80 GB/s); 256 x 2048: 16.4 -> 14.8 | 3 uCs write the BDs in parallel |
| 11-11 | y token only; idle columns skipped | sequence: no W tokens; nothing for an idle column | 256 x 2048: 14.7 -> 12.0; norm 12288: 133.0 -> 128.8 | fewer token waits |
| 11-11 | packed RTP word | kernel, design, sequence: 4 uC writes a column (was 20) | 256 x 2048: 12.2 -> 11.1; 2048 x 4096: 50.7 -> 49.8 | fewer writes before the data |
| 11-12 | FIX: x lock in the core body | design: `use_lock` | 256 x 2048: 10.8 -> 10.8; 24576 x 2048: 244.1 -> 243.7 | no speed change; the trace analysis works |
| 11-12 | y BD after the W BDs | sequence: push order of a round | 256 x 2048: 10.8 -> 10.4; 2048 x 4096: 49.3 -> 48.7 (98 -> 100 GB/s) | the cores wait for W, not for y |
| 11-12 | FIX: wrong y right after `gdn_decode` | no change in mvm. `gdn_decode` now ends its core streams with TLAST | out projection after `gdn_decode`: rel L2 1.08 -> 1.6e-6; mvm times: no change | the first y packet of each core loses its header again (section 7) |
| 11-12 night | activation in the RTP word | design: `ACT_*`, `RTP_ACT_OFFSET`; kernel: silu / GELU in `mvm` and `mvm_glu`; host: `act` argument; tests: `--act N` | `--act 0`: speed and the y hash are the same as before (2048 x 2048 27.6 us, 256 x 2048 10.5, 2048 x 4096 46.1; load not controlled); `--act 1` and `2` against the CPU: rel L2 below 2e-3 | one program serves different activations |
| 11-14 | act codes as `mm` | design: `ACT_*` from `common/act_codes.py`: 0 none, 1 GELU, 2 silu (were 1 silu, 2 GELU); host: the check of `act`; tests: the CPU reference reads `mvm::ACT_*` | 6 PASS `make test` for `--act 0, 1, 2`; `mvm_glu` 3 PASS each; same rel L2 for the same function | one code set for `mvm` and `mm` |
| 11-12 eve | dead code out | design: the names `X_WORDS`, `XH_WORDS`, `Y_WORDS` (nobody read them) and the parameter `loop_from` of `chain()` (always 0); host: the overload `sequence(seq, M, K, x, w, y)` (no caller: the tests and the engine use `metadata` and `sequence_norm`); `#include`s, comments and README text that were wrong (norm path, X_LEN, test names, `docs/q4k_weights.md`) | no kernel change: the 6 kernel objects (`mvm`, `mvm_glu` and their asm leaves) are byte for byte the same; `make test` rc 0, 6 PASS (3 runs) | - |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | plain 256x2048 10.4 -> 13.5; plain 2048x2048 29.0 -> 28.3; plain 8192x2048 88.1 -> 83.7; plain 2048x4096 48.7 -> 47.0; plain 98304x2048 885.3 -> 867.7; norm 9216 x 2048 (attention qkv) 99.1 -> 112.8; norm 8192 + 4096 x 2048 (qkv + z) 127.8 -> 123.3; norm lm_head 248320 x 2048 (20 reruns) 2289 -> 2161; mvm_glu norm 2048 x 2048, act 2 (silu) 32.2 -> 40.4; mvm_glu norm 2048 x 2048, act 0 (gate x up) 32.2 -> 41.4; mvm norm 2048 x 2048, act 0 32.3 -> 40.7. Unit: us a call. | `fill_idle` for 256 x 2048 (+3.0 us; OFF 10.5). Norm 2048 and glu 2048: +8 us, cause open |
| 2026-11-14 | step 7g: bisect of the norm 2048 "regression" | test change only (`host/test_mvm_norm.cpp`: the CPU reference runs after all runlists); no op change | norm 2048 40.7 -> 29.2; glu 2048 40.4 -> 29.1; norm 9216 112.8 -> 92.8; norm 8192 + 4096 123.3 -> 121.5 (test numbers; the op was the same) | the slow numbers were an artefact of the test (CPU reference before the timed list), see section 3 |

| 11-18 | xs once a launch | kernel: x 2^k (bf16) of all chunks made one time in `launch()` (in place in plain mode, over gamma in norm mode); `chunk()` takes xs. Removes a serial 8 x 15-bundle loop from each chunk | interleaved A/B, 3 rounds, median [range]: 2048 x 2048 30.3 [30.1-30.5] -> 29.6 [29.5-30.0]; 512 x 2048 16.2 -> 15.8; 2048 x 4096 49.3 -> 48.8; 8192 x 2048 84.7 -> 83.7; glu act 2 mix 29.4 -> 28.6; norm: noise | bit-exact (all y and out hashes equal); about 110 cycles less a chunk for the 2nd and later panels of a launch. REVERTED (user, 2026-11-19): gain too small for a DDR-bound op; the kernel stays as before |
| 11-19 | FIX: W and y as circuits | design: W of rows 1..3 and the y of 11 cores are circuit flows (were packet flows); the y BD of these cores sends data only. Host: the W BD has a packet only on row `SHIM_X`. Kernel: no change | norm 8192 + 4096: 122.5 -> 122.2 us (noise); y and out hashes equal for `mvm` and `mvm_glu` | not a speed change: it removes the arbiter deadlock (section 7) |

- Other shapes of the 11-11 and 11-12 rows, us. y token only: 2048 x 4096 50.8 -> 49.9; 8192 x 2048 91.0 -> 89.0;
  24576 x 2048 242.8 -> 243.6 (noise). Packed RTP word: 8192 x 2048 92.1 -> 90.2. y BD after W: 2048 x 2048 29.8 -> 29.0;
  8192 x 2048 89.9 -> 88.1; 24576 x 2048 244.1 -> 242.4. In an idle column the uC does nothing (-2.3 us in the probe).
- The packed RTP word also removed the RTP lock. The x lock in the core body replaced a `wait_x()` in the kernel.
- The hand asm made the compute 2.3x faster, but the wall time did not change. The trace shows why: a chunk has about
  546 busy cycles and about 700 cycles of LOCK wait for W. The op is feed-bound. The asm stays for a faster DDR.
- All sequence changes of 11-11 and 11-12 are bit-exact (the FNV hash of y is equal in all builds).
- Direct A/B of 11-11 (sequence of 11-09 -> y token only + packed RTP word): 256 x 2048 14.7 -> 10.8; 2048 x 2048 31.8 -> 30.3;
  2048 x 4096 51.5 -> 50.4; norm 9216 102.8 -> 99.1; norm 8192 + 4096 133.1 -> 130.6; lm_head 2389 -> 2251 us (noisy).
- Norm mode (2026-10-29, old timing): one `sequence_norm` call saves 10 to 15 us against rms_add + mvm as two calls
  (9216 rows: 103 to 106 us against 116 to 118 us).

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain 256x2048 | - | 13.5 | 13.3 | 22.5 | 68 | 10.4 | +29.8 % |
| plain 2048x2048 | - | 28.3 | 28.3 | 85.8 | 87 | 29.0 | -2.4 % |
| plain 8192x2048 | - | 83.7 | 83.6 | 115.9 | 93 | 88.1 | -5.0 % |
| plain 12288x2048 | - | 120.1 | 119.5 | 121.2 | 94 | - | - |
| plain 9216x2048 | - | 91.6 | 91.5 | 119.1 | 95 | - | - |
| plain 2048x4096 | - | 47.0 | 46.8 | 103.3 | 90 | 48.7 | -3.5 % |
| plain 98304x2048 | - | 867.7 | 867.1 | 134.1 | 99 | 885.3 | -2.0 % |
| norm 9216 x 2048 (attention qkv) | - | 92.8 | 91.8 | 117.6 | 93 | 99.1 | -6.4 % |
| norm 8192 + 4096 x 2048 (qkv + z) | - | 121.5 | 119.5 | 119.7 | 93 | 127.8 | -4.9 % |
| norm lm_head 248320 x 2048 (20 reruns) | - | 2161 | 2161 | 136.0 | 100 | 2289 | -5.6 % |
| mvm_glu norm 2048 x 2048, act 2 (silu) | - | 29.1 | 28.9 | 83.3 | 85 | 32.2 | -9.6 % |
| mvm_glu norm 2048 x 2048, act 0 (gate x up) | - | 29.1 | 29.0 | 83.3 | 85 | 32.2 | -9.6 % |
| mvm norm 2048 x 2048, act 0 | - | 29.2 | 29.0 | 83.0 | 85 | 32.3 | -9.6 % |

- `plain` = `test_mvm` (rerun runlist); `norm` = `test_mvm_norm` (rms_add + mvm in one call); `mvm_glu` = norm mode with `--glu 1`. Model `7 us + M K 0.578125 B / 137 GB/s`.
- `fill_idle`: 256 x 2048 13.5 us (10.5 OFF). Larger shapes: no change (2048 x 2048 28.1 ON, 27.6 OFF).
- The norm rows (9216, 8192 + 4096, the three 2048 rows) are from the test of 2026-11-14 after the fix of step 7g (logs
  `<work>/r2/mvmbisect/logs/v2_new_*`, 5 rounds interleaved with the old test, median). The first benchmark of that day had
  112.8 / 123.3 / 40.4 / 41.4 / 40.7 us for them. The cause was the TEST, not the op: `test_mvm_norm` ran the CPU reference
  (`cpux::q4k_mvm`, many threads, reads all of W) between two runlists. The next runlist then ran slower for tens of ms (2048 rows:
  42 us in the first run, 29 us after 5 runs). It also made the 96 / 113 us "two modes" of norm 9216. The test now runs the CPU
  reference after all runlists. The lm_head row (248320 rows, 20 reruns) was NOT measured again with the fixed test.
- Bisect (step 7g, 7 builds of the op sources from 11-12 10:05 to now, same launch library, same package method): all give norm 2048
  29.1 +- 0.2 us, glu 29.0 to 29.2, plain 256 x 2048 13.5, plain 2048 x 2048 28.5 to 29.4. So no op change since 11-12 moved the speed.
  The 32.3 of 2026-11-11 came from the probe P2 (`redesign/decode/probes/p2_switch`); on the same package it gives 29.0 to 29.5 today.
  `fill_idle` OFF: norm 2048 28.5 (+0.6 us with it ON), plain 256 x 2048 10.5 (+3.0 us ON).

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-12 in place (interleaved A/B, 1 cold + 100 reruns, machine load 4 to 7) unless a date is given.

| shape M x K | us | GB/s | us, sequence of 11-09 | floor us (model) | % of floor |
|---|---:|---:|---:|---:|---:|
| 256 x 2048 | 10.4 | fixed cost | 14.7 | 7.5 | 72 |
| 2048 x 2048 | 29.0 | 84 | 31.8 | 24.7 | 85 |
| 2048 x 4096 (out) | 48.7 | 100 | 51.5 | 42.4 | 87 |
| 8192 x 2048 | 88.1 | 110 | 91.0 | 77.8 | 88 |
| 24576 x 2048 | 242.4 | 120 | 242.8 | 219.4 | 91 |
| 98304 x 2048 (2026-11-09) | 885.3 | 131 | - | 856.6 | 97 |
| norm 9216 x 2048 (attention qkv; 2026-11-11) | 99.1 | 110 | 102.8 | 86.6 | 87 |
| norm 8192 + 4096 x 2048 (qkv + z) | 127.8 | 114 | 133.1 | 113.2 | 89 |
| norm 248320 x 2048 (lm_head, 20 reruns) | 2289 | 128 | 2389 | 2153 | 94 |

- Floor (model) = 7 us launch + bytes / 137 GB/s. For 256 x 2048 the design report used 4.9 us + bytes / 115 GB/s with
  0.9 us of core time. The trace of 11-12 gives 4.4 us of core time, so that floor is too low.
- The numbers move with the machine load. Quiet machine (11-12, load 1.2, before the last change): 256 x 2048 10.8;
  2048 x 2048 28.3; 2048 x 4096 46.5; 8192 x 2048 84.8; 24576 x 2048 227.7 us. lm_head moves by +-40 us.
- Numerics: y is bit-exact to the baseline in each build. The traced call has y rel L2 1.63e-3 against the CPU reference.
  In norm mode `[x | h']` is bit-identical to the rms_add app.

## 4. What limits the speed now

- Large shapes: the DDR read. Fit of 2026-11-11 (2048 to 24576 rows, loaded machine): 12.5 to 15 us + bytes / 131 to 133 GB/s.
  The read ceiling of the platform is 137 GB/s.
- Trace (8192 x 4096, 11-12): issue 44 to 45 %, LOCK 53 %. The chunk loop takes 1180 cycles a trip; 635 of them are LOCK wait.
- Core capacity (model): 535 to 545 busy cycles for a chunk of 9472 B = 17.7 B a cycle a core = 255 GB/s for 12 cores.
- 256 x 2048 (one round, one column works): 10.4 us (13.5 us since `fill_idle`, 2026-11-14; 10.5 us with it OFF) = launch 3.7 + RTP, x and W BDs about 1.5 + core 4.4
  (8 chunks x 545 cycles) + y and its token. Here the core is the bound.
- lm_head: 970 rounds, 4850 BD writes. The rate is 128 to 130 GB/s. The gap to the floor is about 111 us (model).
- Engine: each decode call is a warm call, not a rerun. A warm call costs 6.4 us more (norm 2048 x 2048: 32.3 -> 38.7 us,
  2026-11-11). A program write adds about 1.2 us. The tables above are rerun times.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| W direct shim -> core (no mem tile) | 2048 x 2048: 48 -> 45.6 us; large shapes 23 to 28 % slower | Keep W through the mem tile ping-pong. |
| Shim BD queue depth 3 or 4 | sporadic hangs at large shapes | Depth 2 (`SHIM_BD_DEPTH`). |
| One W BD for many panels | slower | A shim D0 run is at most 4095 words. A panel is 75.8 KB. |
| One W BD a channel + one y BD a column (11-11) | 8192 x 2048: 91.1 -> 89.5; norm 12288: 129.3 -> 134.5; hangs | BD writes and token waits hide behind the data. |
| One y BD a column | hangs | Keep one y BD a round. |
| A token on each W BD, W pushes before y (11-09) | 3 to 4 % slower | Only y needs a token. Measure the push order again after a token change. |
| No uC split for a one-round launch (11-12) | 10.8 -> 10.8 us | The uC split is not the cost of a small launch. |
| RTP read after the x lock intrinsic in the kernel (11-11) | each call hangs: Peano moved the read before the lock | A lock intrinsic orders only its own pointer. |
| `wait_x()` (noinline + sched barrier) in the kernel | correct, but the `make trace` analysis stops | Do not wait in the kernel after `trace_sync0`. |
| AXI hints on the W, x, y BDs (22 variants, 11-09) | all within 0.5 % | Do not add them. |
| Bundled sequence on one uC (11-18): the BD writes of all columns of a round in one block, fewer token waits | random hangs (`wait_tcts` on shim_s2mm_0 of tile 2_0 and 0_0, "eof" timeouts) in cold and rerun launches, also at 256 x 2048; norm mode threw out_of_range. Where it passed: 256 x 2048 13.9-14.1 -> 13.4-13.6; 2048 x 2048 30.4-32.1 -> 30.4-30.7 | Reverted (`mvm_seq.hpp` = HEAD). Gain at most 0.5 us; not worth a new hang. |

## 6. Open items

1. Asm prologue packing of the prototype (545 -> 422 cycles a chunk). Expected: about -1 us at one round (model).
   No gain at large shapes (feed-bound).
2. lm_head: 128 GB/s against 137. Gap about 111 us (model). No measured idea. 2 MiB pages and a W reorder are not options (user).
3. Cause of the hang above 18 panels a core (section 7). It blocks each long-BD form.
4. Fewer bytes: W packed to 144 B a block (-2.7 %). Blocked: the Q4_K format in DDR is frozen (user).
5. Shorter x (send only K values). The core x BD has a fixed length, so a short send hangs. Gain below 0.2 us (model).
6. Small M with large K (Qwen3.5-4B config, 2560 x 9216, 2026-11-02): 10 rounds for 3 columns, about 53 GB/s. No work done.
7. Engine: the warm cost (6.4 us a call). One program for all Q4_K calls is not an option (user).

## 7. Known faults and limits

- FIXED 2026-11-19 (variant C, user). Decode hang on Windows (17 dumps; `HWSCH_FAILURE` / `ERT_CMD_STATE_TIMEOUT`).
  Cause shown on Linux: x and the W of row 3 were packet flows on one arbiter of the mem tile (512b arbiter 1). A W packet
  holds the arbiter until core 3 reads W; core 3 reads W only after x is complete; the last x packet needs the arbiter.
  Proof (HW): a forced push order (W of row 3 before the last x BD) hung the first call of `mvm` and `mvm_glu`, with the
  register state of the Windows dumps (shim MM2S `08080012 10080012 00080012 08080012`, core PC 0x13c). The normal order
  ran 6.56 million calls clean on Linux. Not shown: that Windows gets this order by timing. The "Bundled sequence on one
  uC (11-18)" hang (a changed push order) fits the same fault.
  Fix: a packet flow only where one DMA channel sends two streams (x then W of row `SHIM_X`; y and `[x | h']` of core 0_0).
  Arbiters with 2 or more data flows: 15 -> 3 (x with W of row 0 only, in series from one channel).
  Test (HW, private build equal to the product: MLIR, routes and package files byte-equal): 8 cells x 120 s, 10.2 million
  calls (`mvm` and `mvm_glu`; eng, norm, mix, warm), 0 hangs, 0 wrong outputs; the forced order passes (3 cells x 20 s).
  Product: `make test` 6 PASS, `make -C gdn_decode test` PASS, the forced order passes (3 cells x 20 s), 2 cells x 30 s clean. `priority_route` does not help (it adds shared arbiters).
  NOT run: `make trace` (its Python sequence changed), Windows. Lab: `<work>/r2/win_hang/NOTES.md`.
- FIXED 2026-11-17 (option B, user). `[x | h']` leaves core 0_0 through its y DMA (MM2S 0) in Y_LEN pieces with id `PKT_XH`;
  the kernel writes the packet header word in front of y (`Y_HDR_IDX`), the BD sends header + data and sets TLAST.
  Routes: 79 connects, no data id on Switch32 (`tools/check_route32.py`, replaces the op.mk grep). HW: `make test` 6 PASS,
  same rel L2 as before; plain 2048 x 2048 29.1 us, 256 x 2048 14.3, 2048 x 4096 47.9 (11-14: 28.3 / 13.5 / 47.0; not same-session).
  The Linux host link needs `libaiebu.a` (`makefiles/host.mk`).
- Was OPEN (2026-11-17, route test with aie-opt, no HW). The new mlir-aie router puts a data flow on the 32-bit network
  (`tile_2_2 DMA:0 -> Switch32:0`, y id 8). Cause: tile 0_2 has 4 South masters (AIETargetModel.cpp:2221) and 5 southbound
  flows (y of 0_2..0_5 and XH). XH detours east. `circuit-switch-hops=false` does not fix it (id 8 still on Switch32).
  Clean routes (79 connects): XH and the y of 0_2 from one source port (both from Core:0 with ids 6 and 8, or both from DMA:0).
  All 12 y from Core:0: the router ran more than 5 min (killed). The op.mk check (l.126) misses a packet `masterset(Switch32`.

- OPEN. Hang with more than 18 panels a core in one launch with no uC pacing (a private sequence, not in production).
  K 2048 / 4096: 18 panels pass, 19 hang. K 1024 / 256: 19 pass. K 512: 32 hang. It hangs in the first cold call too.
  The y BD form and the W BD length are not the cause. Cause: open.
- OPEN. Shim BD queue depth 3 or 4: sporadic hangs at large shapes. Production uses depth 2. Probably the same family.
- OPEN. One y BD a column hangs.
- OPEN, transient. `ERT_CMD_STATE_TIMEOUT` + `UC_CRITICAL_ERROR` in a rerun mvm kernel (2026-11-11). Seen when another
  process rebuilt the rms_add package under the running test, and when another process used the NPU just before.
  The same test programs passed 3 times with a stable package.
- FIXED 2026-11-12, in `gdn_decode`. The `mvm` call right after `gdn_decode` (each linear decode layer) gave a wrong y:
  the y of each core was one 32-bit word late, and the extra first word was the header of its first y packet
  (0x00020008: column 0, row 2, id 8). Cause: the core streams of `gdn_decode` (circuit, core -> mem tile S2MM 2, 3, 6, 7)
  ended without TLAST. The drop-header logic of these ports stayed inside a frame, so the first `PKT_Y` packet kept its
  header (AIE4 spec 3.4.2.3.1 p.97, 3.6.7 p.157; HW run, old / fixed package interleaved: 3 of 3 wrong / 0 of 3 wrong).
  mvm alone was always right, a second mvm call was right, and 2 ms of idle time before the call hid the fault.
  Test: `gdn_decode/host/test_gdn_then_mvm.cpp` (`make -C gdn_decode test`).
- Hazard (rule for the program that runs BEFORE mvm). mvm took packets on mem tile S2MM 0, 1, 4, 5 (W), 2, 3, 6, 7 (y)
  and shim 0 S2MM 1 (`[x | h']`). Since 2026-11-19 only mem tile S2MM 0 (W of row 0), S2MM 2 of column 0 (y of core 0_0)
  and shim 0 S2MM 1 take packets; the other ports are circuits (the rule is not tested again for them). A program that sends a circuit stream from a core (`put_ms`) to one of these ports
  must put TLAST on its last word. Programs that do not (2026-11-12, not in the engine, not tested with mvm):
  `rms_add_s` (shim S2MM 0 / 1; removed, git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/rms_add/`). `gdn_decode` (mem tile S2MM 2, 3, 6, 7; the op that was
  `gdn_decode_qk_1` until 2026-11-12) and `attn_fused_r` (core to core) have TLAST; `gdn_decode/host/test_gdn_then_mvm.cpp` tests the first.
  A DMA MM2S stream has TLAST at the end of each BD (spec 3.5.5 p.138): no hazard from DMA streams.
- Limit. The programs, `mvm_seq.hpp` and the params headers must be from one build (the RTP layout changed on 2026-11-11
  and 2026-11-12 night: the ACT field). A mix hangs or throws "no lock".
- Limit. `act` is one value for all segments of a call. A call that needs different activations for its segments must be split.
- Test (HW, 2026-11-12 night). `make test`: 6 PASS with `act 0`. A private build with `--act 0|1|2` for `mvm` (plain, check, norm, mix) and
  `mvm_glu` (`--glu 1`): all PASS. rel L2 against the CPU: `mvm` plain 1.6e-3 (act 0, 1, 2); norm 1.3e-5 / 7.9e-5 / 3.0e-5;
  `mvm_glu` norm 2.1e-5 / 8.8e-5 / 3.1e-5 (these were with the old codes: 1 silu, 2 GELU). Not tested: act 1 or 2 with other shapes than the test defaults.
- Test (HW, 2026-11-14, new codes 0 none, 1 GELU, 2 silu; logs `<work>/r2/act/mvm_test_act{0,1,2}.log`, `mvm_glu_act{0,1,2}.log`):
  `make test ARGS="--act N"` 6 PASS for each N. `test_mvm_norm --glu 1 --act N` (`mvm_glu`) 3 PASS for each N. rel L2: `mvm` plain 1.6e-3 to 1.8e-3;
  `mvm` norm 1.29e-5 (act 0) / 2.95e-5 (GELU) / 7.88e-5 (silu); `mvm_glu` norm 2.09e-5 / 3.14e-5 / 8.79e-5. Same values as before for the same function.
- Limit. M and K are multiples of 256. K <= `X_K`. At most 5 segments a call.
- Test. `make test` also builds and runs rms_add (`TEST_OPS`). Do not build rms_add at the same time.
  `make -C gdn_decode test` builds the package of this op too (its `test_gdn_then_mvm`, since 2026-11-12).
- Trace. The Python trace sequence in `iron/mvm_design.py` is a copy of `host/mvm_seq.hpp`. Change both together.
  `host/trace_mvm.cpp` runs one launch only.

## 8. Engine change list

None in the API that the engine uses (`mvm::metadata`, `mvm::norm_metadata`, `mvm::sequence_norm` are the same). The unused
overload `mvm::sequence(seq, M, K, x, w, y)` is gone (2026-11-12 evening; `mvm::sequence(seq, K, x, segs)` stays).
1. Take the new package as one unit: programs `mvm`, `mvm_glu` and `mvm_seq.hpp`, `mvm_params.hpp`, `mvm_glu_params.hpp`.
   The RTP layout changed (ACT field), so an old `pkg/mvm` does not work with the new header.
   2026-11-14: the codes changed again (0 none, 1 GELU, 2 silu, as `mm`). The `.img` files of `mvm` and `mvm_glu` in a package differ (the kernel compares with the new values); a call with act 0 behaves as before.
2. New argument `act` (default `ACT_NONE`) in `metadata`, `norm_metadata`, `sequence`, `sequence_norm`. The engine does not pass it
   (Qwen3.6 has no activation after an `mvm` call), so its call sites stay as they are. `pkg/mvm` of the engine was rebuilt on 2026-11-12 night.

## 9. How to build, test, trace; where the detail is

- `make -C mvm package | test | trace | dataflow`. `make test ARGS="--calls N"` (default 100).
  `test_mvm` takes `--shapes`. `test_mvm_norm` takes `--segs M,M..` and `--glu 1`.
- `make trace`: one plain call of 8192 x `X_K` (`TRACE_M`, `TRACE_K`). Output in `build/trace/mvm/`.
- `config.toml`: `D` (K of norm mode), `X_K`, `EPS`. There is one general kernel. No size is hard-wired. No tuned variant.
- Detail: [README.md](README.md) (floorplan, norm mode, launch sequence), `../redesign/decode/REPORT.md` (floors, probes),
  `../redesign/notes_archive_2026-11-12/mvm_NOTES.md` (the full old log).
- Prototypes: `aie4-prototypes/Q4_K_bf16_MVM_single_tile` (asm tile loop, 422 cycles a chunk; packed prologue) and
  `aie4-prototypes/Q4_K_bf16_MVM_single_column`. A prototype number is a hypothesis until it is measured here.
  In production: the asm q groups. Not in production: the packed prologue, q on the core stream (344 cycles a chunk).
