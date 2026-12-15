<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# mvm: notes

> 2026-12-07: fourth design `mxw` (MX33 W in the packed tiles of dqmm mxw, x made MX33 on the cores, MX x MX MMAC;
> programs `mvm_mxw`, `mvm_mxw_glu`; preset `mvm_mxw`; std issue 007, request minicpm_4_7_mx `mvm_mx_decode`). README
> "Design mxw". Designs bf16, bf16w, q8w: packages byte-identical to before.

> 2026-12-04: second design `bf16w` (bf16 W in mm's packed layout; programs `mvm_bf16w`, `mvm_bf16w_glu`; preset
> `mvm_bf16w`; std issue 003, request minicpm_4_7 `mvm_bf16_decode`). README "Design bf16w" has the design, the test and
> the numbers. Design bf16 (Q4_K): images byte-identical to before, `make test` 5/5 PASS (default config).

> STATE 2026-11-14 (step 9 check): 2 programs, `mvm` and `mvm_glu`. Key `X_K` (4096; it was `K_MAX`). Activation codes 0 none, 1 GELU, 2 silu (`common/act_codes.py`). `make test` 6 PASS, 0 timeouts.
> Final speed: 256 x 2048 13.5 us (10.5 us with `fill_idle` OFF; "State today" below is the value of 2026-11-12), 8192 x 2048 83.7 us, lm_head 248320 x 2048 2161 us (136 GB/s, 100 % of model;
> [../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). The norm-mode "slowdown" at 2048 rows was a test artefact (fixed: 29.2 us). Overview: [../../HANDOVER.md](../../HANDOVER.md).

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
| 11-09 | one uC a column | sequence, design | 2048 x 2048: 32.7 -> 30.2 us (74 -> 80 GB/s); 256 x 2048: 16.4 -> 14.8 | 3 uCs write the BDs in parallel. Later replaced: single uC 0 (user 2026-11-18; a per-column sequence hangs at random) |
| 11-11 | y token only; idle columns skipped | sequence: no W tokens; nothing for an idle column | 256 x 2048: 14.7 -> 12.0; norm 12288: 133.0 -> 128.8 | fewer token waits |
| 11-11 | packed RTP word | kernel, design, sequence: 4 uC writes a column (was 20) | 256 x 2048: 12.2 -> 11.1; 2048 x 4096: 50.7 -> 49.8 | fewer writes before the data |
| 11-12 | FIX: x lock in the core body | design: `use_lock` | 256 x 2048: 10.8 -> 10.8; 24576 x 2048: 244.1 -> 243.7 | no speed change; the trace analysis works |
| 11-12 | y BD after the W BDs | sequence: push order of a round | 256 x 2048: 10.8 -> 10.4; 2048 x 4096: 49.3 -> 48.7 (98 -> 100 GB/s) | the cores wait for W, not for y |
| 11-12 | FIX: wrong y right after `gdn_decode` | no change in mvm. `gdn_decode` now ends its core streams with TLAST | out projection after `gdn_decode`: rel L2 1.08 -> 1.6e-6; mvm times: no change | the first y packet of each core loses its header again (section 7) |
| 11-12 night | activation in the RTP word | design: `ACT_*`, `RTP_ACT_OFFSET`; kernel: silu / GELU in `mvm` and `mvm_glu`; host: `act` argument; tests: `--act N` | `--act 0`: speed and the y hash are the same as before (2048 x 2048 27.6 us, 256 x 2048 10.5, 2048 x 4096 46.1; load not controlled); `--act 1` and `2` against the CPU: rel L2 below 2e-3 | one program serves different activations |
| 11-14 | act codes as `mm` | design: `ACT_*` from `common/act_codes.py`: 0 none, 1 GELU, 2 silu (were 1 silu, 2 GELU); host: the check of `act`; tests: the CPU reference reads `mvm::ACT_*` | 6 PASS `make test` for `--act 0, 1, 2`; `mvm_glu` 3 PASS each; same rel L2 for the same function | one code set for `mvm` and `mm` |
| 11-12 eve | dead code out | design: the names `X_WORDS`, `XH_WORDS`, `Y_WORDS` (nobody read them) and the parameter `loop_from` of `chain()` (always 0); host: the overload `sequence(seq, M, K, x, w, y)` (no caller: the tests and the engine use `metadata` and `sequence_norm`); `#include`s, comments and README text that were wrong (norm path, X_LEN, test names, `docs/q4k_weights.md`) | no kernel change: the 6 kernel objects (`mvm`, `mvm_glu` and their asm leaves) are byte for byte the same; `make test` rc 0, 6 PASS (3 runs) | - |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | plain 256x2048 10.4 -> 13.5; plain 2048x2048 29.0 -> 28.3; plain 8192x2048 88.1 -> 83.7; plain 2048x4096 48.7 -> 47.0; plain 98304x2048 885.3 -> 867.7; norm 9216 x 2048 (attention qkv) 99.1 -> 112.8; norm 8192 + 4096 x 2048 (qkv + z) 127.8 -> 123.3; norm lm_head 248320 x 2048 (20 reruns) 2289 -> 2161; mvm_glu norm 2048 x 2048, act 2 (silu) 32.2 -> 40.4; mvm_glu norm 2048 x 2048, act 0 (gate x up) 32.2 -> 41.4; mvm norm 2048 x 2048, act 0 32.3 -> 40.7. Unit: us a call. | `fill_idle` for 256 x 2048 (+3.0 us; OFF 10.5). Norm 2048 and glu 2048: +8 us, cause open |
| 2026-11-14 | step 7g: bisect of the norm 2048 "regression" | test change only (`host/test_mvm_norm.cpp`: the CPU reference runs after all runlists); no op change | norm 2048 40.7 -> 29.2; glu 2048 40.4 -> 29.1; norm 9216 112.8 -> 92.8; norm 8192 + 4096 123.3 -> 121.5 (test numbers; the op was the same) | the slow numbers were an artefact of the test (CPU reference before the timed list), see section 3 |

| 11-18 | xs once a launch | kernel: x 2^k (bf16) of all chunks made one time in `launch()` (in place in plain mode, over gamma in norm mode); `chunk()` takes xs. Removes a serial 8 x 15-bundle loop from each chunk | interleaved A/B, 3 rounds, median [range]: 2048 x 2048 30.3 [30.1-30.5] -> 29.6 [29.5-30.0]; 512 x 2048 16.2 -> 15.8; 2048 x 4096 49.3 -> 48.8; 8192 x 2048 84.7 -> 83.7; glu act 2 mix 29.4 -> 28.6; norm: noise | bit-exact (all y and out hashes equal); about 110 cycles less a chunk for the 2nd and later panels of a launch. REVERTED (user, 2026-11-19): gain too small for a DDR-bound op; the kernel stays as before |
| 11-19 | FIX: W and y as circuits | design: W of rows 1..3 and the y of 11 cores are circuit flows (were packet flows); the y BD of these cores sends data only. Host: the W BD has a packet only on row `SHIM_X`. Kernel: no change | norm 8192 + 4096: 122.5 -> 122.2 us (noise); y and out hashes equal for `mvm` and `mvm_glu` | not a speed change: it removes the arbiter deadlock (section 7) |
| 2026-11-29 | single-uC `DES_SYNC` bundling + `rerun=true` | host (`mvm_seq.hpp`): `rerun = true` on `metadata` and `norm_metadata`; per-column prologue (`4` RTP words + `x`/`xh` BDs) as 1 `DES_SYNC` + queue pushes; each `(round, col)` (`4` W BDs + `1` y BD) as 1 `DES_SYNC` + queue pushes with token `MaskWrite32` once per column. Kernel and DMA order unchanged | same session (1 cold + 100 reruns; 20 reruns for `lm_head`): plain `256x2048` `14.0 -> 13.6`, `2048x2048` `31.2 -> 29.9`, `2048x4096` `50.2 -> 49.1` (98.7 GB/s); norm `8192+4096` `124.5 -> 122.2` (mix `127.5 -> 120.2`), `9216` `96.5 -> 95.3`, `2048` `32.6 -> 31.2`, `mvm_glu 2048` `33.1 -> 31.2`, `lm_head 248320` `2217.3 -> 2186.3 us` (-31.0 us; mix `2212.0 -> 2171.1`); all FNV hashes identical (`--act 0, 1, 2` PASS; verified 2026-11-29, HW run) | cuts 5 per-BD `spread` jobs per `(round, col)` to 1 `DES_SYNC` job and enables `rerun` by default |
| 2026-12-04 | design `bf16w` | new design: bf16 W (16 KiB chunks of 4 MMAC steps), fp32 act / GLU, X_K above 3 D; design bf16 untouched (`MVM_W_BF16` blocks, byte-identical images) | minicpm config (D 1024, X_K 3584): qkv + z 16.8 MB 155.9 us (108 GB/s); lm_head 248320 x 1024 4208.6 us (121 GB/s); glu 7168 141.5 us; 5/5 + 15/15 PASS | DDR bound at today's ~115-120 GB/s; see README "Design bf16w" |
| 2026-12-05 | design `q8w` | new design: Q8_0 W (17408 B chunks of 8 blocks), the q staged as bf16 0x00uu = (q + 128) 2^-133 plus a per-block fp32 correction, asm leaf `q8_blocks` (II 38 a block); bf16 and bf16w packages byte-identical | minicpm_4_7_q8 config: qkv + z 8.9 MB 92.4 us (bf16w 157.2); lm_head 270.2 MB 2286.9 us (bf16w 4208.6); C kernel first: 312 cycles a block, 1024 x 2048 52.8 us -> asm 35.7 us; 3/3 PASS | DDR bound after the asm leaf; see README "Design q8w" |
| 2026-12-07 | design `mxw` | new design: MX33 W tiles (16896 B), x_mx made on the core (store layout, 72 B / 64), MX MMAC with E / O accumulators (attn_fused's QK scheme); C only; bf16, bf16w, q8w packages byte-identical | minicpm_4_7_mx config, balanced power mode: qkv + z 8.65 MB 90.1 us (q8w same day 93.9); lm_head 262.2 MB 2161 us (121 GB/s; q8w same day 2225.9); y bit-exact to the CPU MMAC model on every act-0 row; 3/3 PASS | DDR bound at the first try; see README "Design mxw" |

- Other shapes of the 11-11 / 11-12 rows and the direct A/B of 11-11: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 2. All are bit-exact (FNV hash of y equal).
- The packed RTP word also removed the RTP lock. The x lock in the core body replaced a `wait_x()` in the kernel.
- The hand asm made the compute 2.3x faster, but the wall time did not change: a chunk has about 546 busy cycles and
  about 700 cycles of LOCK wait for W (trace). The op is feed-bound. The asm stays for a faster DDR.
- Norm mode (2026-10-29, old timing): one `sequence_norm` call saves 10 to 15 us against rms_add + mvm as two calls.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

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
- The norm rows (9216, 8192 + 4096, the three 2048 rows) are from the test of 2026-11-14 after the test fix (5 rounds
  interleaved with the old test, median). The first benchmark of that day had 112.8 / 123.3 / 40.4 / 41.4 / 40.7 us. The cause
  was the TEST: `test_mvm_norm` ran the CPU reference (`cpux::q4k_mvm`, many threads, reads all of W) between two runlists; the
  next runlist ran slow for tens of ms. The test now runs the CPU reference after all runlists. lm_head was NOT measured again.
- Bisect (7 builds of the op sources from 11-12 on): all give norm 2048 29.1 +- 0.2 us. No op change since 11-12 moved the speed.
  `fill_idle` OFF: norm 2048 28.5 (+0.6 us ON), plain 256 x 2048 10.5 (+3.0 us ON).

Reference 2026-11-12 (the `11-12` column above; interleaved A/B, machine load 4 to 7). The column "sequence of 11-09" and
the quiet-machine numbers: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 3. Floor (model) = 7 us launch + bytes / 137 GB/s.
% of floor 2026-11-12: 256 x 2048 72; 2048 x 2048 85; 2048 x 4096 87; 8192 x 2048 88; 24576 x 2048 (242.4 us) 91;
98304 x 2048 97; norm 9216 87; norm 8192 + 4096 89; lm_head 94.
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
| q8w in C: 32 `insert_staging` a block of `(q ^ 0x80)` with the correction as the MMAC start value (`cneg[b]` broadcast) (12-05) | wrong y once the x of the blocks differ (a block-periodic x passed): Peano read `cneg` at a fixed index for every block after the first; also ~310 cycles a block (Peano loop of ~190 bundles) | Hand asm leaf `q8_blocks`; test with x that differs per block, not constant / periodic x. |
| q8w in C with sign-magnitude staging (`(q < 0 ? 0x8000 : 0) \| abs(q)`, no correction) (12-05) | correct (y bit-identical to the asm leaf) but ~300 cycles a block, core bound (1024 x 2048 52.8 us) | Kept only as the checked reference form in this note. |

## 6. Open items

1. Asm prologue packing of the prototype (545 -> 422 cycles a chunk). Expected: about -1 us at one round (model).
   No gain at large shapes (feed-bound).
2. lm_head: 128 GB/s against 137. Gap about 111 us (model). No measured idea. 2 MiB pages and a W reorder are not options (user).
3. Cause of the hang above 18 panels a core (section 7). It blocks each long-BD form.
4. Fewer bytes: W packed to 144 B a block (-2.7 %). Blocked: the Q4_K format in DDR is frozen (user).
5. Shorter x (send only K values). The core x BD has a fixed length, so a short send hangs. Gain below 0.2 us (model).
6. Small M with large K (Qwen3.5-4B config, 2560 x 9216, 2026-11-02): 10 rounds for 3 columns, about 53 GB/s. No work done.
7. Engine: the warm cost (6.4 us a call). One program for all Q4_K calls is not an option (user).
8. (2026-12-04) Design bf16 act accuracy: its GELU / silu (NLF `aie::tanh<bfloat16>` on bf16 g) is 1.1e-2 / 1.6e-2 rel L2
   against fp64 at |g| ~ 0.6 (bf16w test probe); its GLU multiplies bf16(u) (3e-3 at act 0). bf16w does both in fp32
   (README). Changing bf16 would change the bits of Qwen3.5's `mvm_glu` calls: not done; needs an issue from its owner.
9. (2026-12-04) Small M (1024 rows = 4 rounds: 2 / 1 / 1 on the columns): 69-74 % of model. Spread panels over 12 cores.

## 7. Known faults and limits

- FIXED 2026-11-19 (variant C, user). Decode hang on Windows (17 dumps; `HWSCH_FAILURE` / `ERT_CMD_STATE_TIMEOUT`).
  Cause shown on Linux: x and the W of row 3 were packet flows on one arbiter of the mem tile (512b arbiter 1). A W packet
  holds the arbiter until core 3 reads W; core 3 reads W only after x is complete; the last x packet needs the arbiter.
  Proof (HW): a forced push order (W of row 3 before the last x BD) hung the first call, with the register state of the
  Windows dumps. The normal order ran 6.56 million calls clean on Linux. The "Bundled sequence on one uC (11-18)" hang fits.
  Fix: a packet flow only where one DMA channel sends two streams (x then W of row `SHIM_X`; y and `[x | h']` of core 0_0).
  Arbiters with 2 or more data flows: 15 -> 3. Test (HW): 10.2 million calls, 0 hangs, 0 wrong outputs; the forced order
  passes. `priority_route` does not help. NOT run: `make trace` (its Python sequence changed), Windows.
- FIXED 2026-11-17 (option B, user). `[x | h']` leaves core 0_0 through its y DMA (MM2S 0) in Y_LEN pieces with id `PKT_XH`;
  the kernel writes the packet header word in front of y (`Y_HDR_IDX`). Routes: 79 connects, no data id on Switch32
  (`tools/check_route32.py`). HW: `make test` 6 PASS; plain 2048 x 2048 29.1 us, 256 x 2048 14.3, 2048 x 4096 47.9.
  The Linux host link needs `libaiebu.a` (`makefiles/host.mk`). The router detail (Switch32, 4 South masters of tile 0_2):
  [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 7.

- OPEN. Hang with more than 18 panels a core in one launch with no uC pacing (a private sequence, not in production).
  K 2048 / 4096: 18 panels pass, 19 hang. K 1024 / 256: 19 pass. K 512: 32 hang. It hangs in the first cold call too.
  The y BD form and the W BD length are not the cause. Cause: open.
- OPEN. Shim BD queue depth 3 or 4: sporadic hangs at large shapes. Production uses depth 2. Probably the same family.
- OPEN. One y BD a column hangs.
- OPEN, transient. `ERT_CMD_STATE_TIMEOUT` + `UC_CRITICAL_ERROR` in a rerun mvm kernel (2026-11-11), when another process
  rebuilt the rms_add package under the running test or used the NPU just before. Passed 3 times with a stable package.
- FIXED 2026-11-12, in `gdn_decode`. The `mvm` call right after `gdn_decode` gave a wrong y: each core's y was one word late;
  the extra first word was the header of its first y packet. Cause: the core streams of `gdn_decode` (circuit, to mem tile
  S2MM 2, 3, 6, 7) ended without TLAST, so the drop-header logic stayed inside a frame (spec 3.4.2.3.1 p.97, 3.6.7 p.157;
  HW: 3 of 3 wrong / 0 of 3 wrong). Test: `gdn_decode/bf16/host/test_gdn_then_mvm.cpp` (`make -C gdn_decode/bf16 test`).
- Hazard (rule for the program that runs BEFORE mvm). Since 2026-11-19 only mem tile S2MM 0 (W of row 0), S2MM 2 of column 0
  (y of core 0_0) and shim 0 S2MM 1 (`[x | h']`) take packets. A program that sends a circuit stream from a core (`put_ms`)
  to one of these ports must put TLAST on its last word. `gdn_decode` and `attn_fused_r` have TLAST. A DMA MM2S stream has
  TLAST at the end of each BD (spec 3.5.5 p.138). List of the ports before 2026-11-19: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 7.
- Limit. The programs, `mvm_seq.hpp` and the params headers must be from one build (the RTP layout changed on 2026-11-11
  and 2026-11-12 night: the ACT field). A mix hangs or throws "no lock".
- Limit. `act` is one value for all segments of a call. A call that needs different activations for its segments must be split.
- Test (HW, 2026-11-14, codes 0 none, 1 GELU, 2 silu): `make test ARGS="--act N"` 6 PASS for each N; `mvm_glu` 3 PASS each.
  rel L2: `mvm` plain 1.6e-3 to 1.8e-3; norm 1.29e-5 / 2.95e-5 (GELU) / 7.88e-5 (silu); `mvm_glu` norm 2.09e-5 / 3.14e-5 / 8.79e-5.
  Not tested: act 1 or 2 with other shapes than the test defaults.
- Limit. M and K are multiples of 256 (bf16w: K of 128). K <= `X_K`. At most 5 segments a call.
- Test (HW 2026-12-04). One TIMEOUT seen when this test ran without `flock /tmp/npu_hw.lock` while another agent's NPU
  test ran, and once in the next run; then 5 `make test` + 15 direct runs (under the lock) all PASS. Run tests directly
  only under the lock that `make test` takes.
- Test. `make test` also builds and runs rms_add (`TEST_OPS`). Do not build rms_add at the same time.
  `make -C gdn_decode/bf16 test` builds the package of this op too (its `test_gdn_then_mvm`, since 2026-11-12).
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

- `make -C mvm/bf16 package | test | trace | dataflow`. `make test ARGS="--calls N"` (default 100).
  `test_mvm` takes `--shapes`. `test_mvm_norm` takes `--segs M,M..` and `--glu 1`.
- `make trace`: one plain call of 8192 x `X_K` (`TRACE_M`, `TRACE_K`). Output in `build/trace/mvm/`.
- `config.toml`: `D` (K of norm mode), `X_K`, `EPS`. There is one general kernel. No size is hard-wired. No tuned variant.
- Detail: [README.md](README.md) (floorplan, norm mode, launch sequence), `../../redesign/decode/REPORT.md` (floors, probes),
  `../../redesign/notes_archive_2026-11-12/mvm_NOTES.md` (the full old log); the full text of these notes before 2026-11-23: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).
- Prototypes: `aie4-prototypes/Q4_K_bf16_MVM_single_tile` (asm tile loop, 422 cycles a chunk; packed prologue) and
  `aie4-prototypes/Q4_K_bf16_MVM_single_column`. A prototype number is a hypothesis until it is measured here.
  In production: the asm q groups. Not in production: the packed prologue, q on the core stream (344 cycles a chunk).

## 10. 2026-12-10: Dissolved vec_dot_proj (L = 1) into mvm (`dot_bf16`, `dot_mxint8`, `dot_q8_1`) (user; verified 2026-12-10, HW run)

- Added dedicated `L = 1` row-major BF16-`W [N][K]` designs `dot_bf16` (`mvm_dot`), `dot_mxint8` (`mvm_dot_mxint8`), and `dot_q8_1` (`mvm_dot_q8_1`) with `[io] out = "bf16_word|bf16"` and RTP `act` in `{0..3}`.
- `iron/mvm_dot_common.py` (`choose_mvm_plan`): uses 1-core Direct-Shim (`0` MemTile hops, 704-word PM = 2816 B) when `RUN_CORES == 1` (`K=2048, N=1`), and MemTile `x`-broadcast + 2-slot ping-pong `W` streaming across up to 3 columns x 4 cores (`N=4` or `N=64`) otherwise.
- HW verification (AIE4): `mvm_dot` (`K=2048, N=1`: 8.6 us perf / 12.2 us balanced), `mvm_dot_mxint8` (`8.7 / 12.1 us`), `mvm_dot_q8_1` (`8.9 / 12.7 us`), `K=8192, N=4` (`10.4 us` bf16, `11.9 us` mxint8), and `K=2048, N=64, out=bf16` (`12.6 us`, 12 cores) all PASS (`0` off kernel model). All 4 Qwen3.6 DLLs updated.
