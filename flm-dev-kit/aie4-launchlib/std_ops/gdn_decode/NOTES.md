<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# gdn_decode: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `gdn_decode` (the hand asm design; it was `gdn_decode_qk_1`). `make test` 12 PASS, 0 timeouts. Final speed: 48.0 us rerun, 53.5 us warm (95 % of model;
> [../../BENCHMARK_2026-11-14.md](../../BENCHMARK_2026-11-14.md)). Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Checked 2026-11-23 (git log, code grep): all ops run on uC 0 since commit `b3be78ff9` (2026-11-18). The speeds below are from before it unless a row says "single uC".

gdn_decode does the middle of a linear-attention layer for one decode token in one call, on 12 cores: conv1d (L = 1)
with SiLU, the a | b projection, the gated delta rule on the v heads and the gated norm. The state S is
[32][128][128] fp32 (2 MiB) at the model shape. A call reads it and writes it back: about 4.65 MB of DDR traffic.
**The engine uses this op.** It builds for 12 to 48 v heads (12, 24, 32, 36, 48 were run).
Design: the unit of work is one v head a core step (round i: core r of column c does v head 12i + 4c + r). All inputs go
once from the shim to the mem tile. The phase B loops are hand asm. S' is written behind in the mem tile.
z is inside the `qkvz` Bind at `Z_OFFSET` (bf16 after the qkv row: the engine arena puts z there).
Measurements: 46.9 us (quiet machine, 2026-11-09), 47.5 us (2026-11-12, load 2). State: at the DDR floor.
Last code change: 2026-11-12, the op took the name `gdn_decode` (it was `gdn_decode_qk_1`); the engine calls it.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `gdn_decode` | 12 to 48 v heads (QK_REP = 2) | inputs once through the mem tile; asm phase B; S' write-behind; all on uC 0 | main (in the engine) |

Program memory: 9024 B of 16128 B.

## 2. Progress log

All dates are 2026. Times are us a call at 32 v heads, rerun (1 cold + 100 reruns, median of 5 runs).

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 10-29 | fusion (first version, old op) | conv1d + delta rule + gated norm in one call | 3 calls of about 83 us + the norm -> 54.3 us (old timing) | 2 launches less |
| 11-09 | baseline | per-round BD sets: 132 shim BDs a launch; new test | rerun 57.6 (57.1 to 58.2); warm 64.8 | - |
| 11-09 | v1: new dataflow | one shim BD a part for all rounds; S' write-behind; one uC a column | 57.6 -> 48.3; warm 64.8 -> 55.4 | no uC work and token waits a round |
| 11-09 | v2: private `ab` path | `ab` of a core on its own channel and buffer; 75 shim BDs | 48.3 -> 48.3 to 49.7 (equal); quiet: 46.9 | fewer shared buffers |
| 11-09 | FIX: reader order | core BD ring: the S slabs first, then the head input | 0.3 us faster than the other order | a fast reader cannot lap a slow one |
| 11-10 | measured again | interleaved A/B against the old C-kernel op, loaded machine | 57.2 -> 48.6 (1.18x); warm 65.1 -> 54.6; equal to the old op in 2 sessions | - |
| 11-12 eve | FIX: TLAST at the end of the core stream | kernel: `put_last_word` sends the last stream word of a launch (the last word of the v raw row of the last head) with TLAST; test `host/test_gdn_then_mvm.cpp` (op `mvm` in `TEST_OPS`) | `test_gdn_then_mvm`: 7 cases out rel L2 1.63e-6, PASS (before the fix 6 of 7 FAIL, rel L2 1.08: the y of each core one 32-bit word late). PM 8832 -> 9024 B | not a speed-up: `mvm` after the op was wrong (section 7). Timing: no change |
| 11-12 | DECISION (user): this design is `gdn_decode` | the old C-kernel op went to `../deprecated/gdn_decode_old/`; this op was renamed (folder, files, namespace, program); the engine calls it with `qkvz` = the qkv Bind | engine decode, synthetic model B, 4 layers, 8 tokens: 3.79 ms a token before; 3.72, 3.84, 3.79 after (3 runs: equal in the noise). Logits against the CPU PASS in 3 of 3 runs, the same cosines as with the old op (0.999740 to 0.999846) | the two ops were equal in speed; this one has no limit of 3 quads a column |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../../BENCHMARK_2026-11-14.md`) | 32 v heads 47.5 -> 48.0. Unit: us a call (rerun; warm 53.8 -> 53.5). | no change (+1.1 %) |
| 2026-11-29 | `metadata` `rerun = true`; channel-bundle check | host (`gdn_decode_seq.hpp`): set `rerun = true` on `metadata` (`49.5 us` rerun vs `55.3 us` warm, `-5.8 us` when consecutive/reused); tested per-channel `DES_SYNC` bundling and stage-0-first push order (`+0.5` to `+1.2 us` slower in 4-round interleaved A/B because delaying col 0 `MM2S 0/1` delays the largest `S` streams — reverted, original `shim_copy` order kept) | `make test` (`test_gdn_decode` + `test_gdn_then_mvm`) PASS, `--cmp` 0 bytes differ, rerun `49.5 us`, warm `55.3 us`, PM `8960 B` (verified 2026-11-29, HW run) | op is rerun-safe; immediate per-BD push on col 0 `MM2S 0/1` beats bundling |

History of the old op (was in `../deprecated/gdn_decode_old/NOTES.md`): fp32 state on the vector MAC in C; pair outputs
(S' buffered in the mem tile, one S2MM a core pair) took it from 47.6 to 45.4-45.7 us; one uC a column; 87 -> 75 shim BDs.
Its best: 45.6 to 46.3 us (quiet), 53.0 us warm. This op got no gain from the hand asm loops (the DDR is the bound).

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs on the test host (not in git); every case, the method and the model in `../../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 v heads | 53.5 | 48.0 | 47.5 | - | 95 | 47.5 | +1.1 % |

- 32 v heads (model shape); bytes a call 4.65 MB; model `11.6 us + bytes / 137 GB/s` = 45.6 us. The warm column is the engine's call (no rerun): 53.5 us.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-09 (`make test`, quiet machine). Model = 11.6 us + bytes / 137 GB/s (the model of the old notes).

| V_HEADS (rounds a column) | bytes a call | rerun us | warm us | GB/s | model us | % of model |
|---|---:|---:|---:|---:|---:|---:|
| 12 (1, 1, 1) | 1.75 MB | 22.9 | 29.3 | 76 | 24.3 | 106 |
| 24 (2, 2, 2) | 3.49 MB | 39.5 | 45.3 | 88 | 37.1 | 94 |
| 32 (3, 3, 2), the model shape | 4.65 MB | 46.9 (46.8 to 47.6) | 53.2 | 99 | 45.6 | 97 |
| 36 (3, 3, 3) | 5.23 MB | 53.7 | 59.6 | 97 | 49.8 | 93 |
| 48 (4, 4, 4; `Z_OFFSET` 12288) | 6.98 MB | 68.8 | 76.2 | 101 | 62.5 | 91 |

- 2026-11-12 (after the rename, load 2): 32 heads rerun 47.5 us (47.4 to 48.2), warm 53.8 us.
- Before 2026-11-09 at 32 heads: 57.6 us (warm 64.8). Loaded machine (2026-11-10): 48.8 us (47.8 to 50.6).
- The design report of 2026-11-11 fits these rows with 7.5 us + bytes / 114 GB/s (mixed read and write).
- Numerics at 32 heads: y rel L2 2.41e-3 (cosine 0.9999971), S rel L2 5.0e-4 (cosine 0.9999999), conv state bit-exact.
  Chain of 101 calls: y 2.44e-3, S 1.51e-3. Other shapes: y 2.5e-3 to 3.1e-3, S 1.5e-3 to 1.9e-3 (chain).
- The old op measured the same at the model shape: 45.6 to 46.3 us rerun, 53.0 us warm.

## 4. What limits the speed now

- The DDR, mixed read and write. The calls move 122 to 132 GB/s of mixed traffic (24 to 48 heads).
- Trace (cold launch): the cores run 19.5k to 22k cycles of the 56k cycles of the launch; issue 54 to 61 %.
  The hot loops are at their slot bound (14.1 of 14 and 16.0 of 16 cycles a trip).
- The output MM2S of a pair sees back-pressure from the shim: the DDR write path paces the output, not the core.
- Engine: a warm call costs about 6.3 us more than a rerun (53.2 against 46.9 us). The engine does not use `rerun` in decode.
- Single uC (2026-11-19, load from a second agent): 49.8-51.0 us rerun, 55.4-56.8 warm (A/B baseline, 4 rounds x 5 runs).
  Cold trace (column 0, pair 0): a round (one head a core) is 4177 cycles = 3.5 us at 1.2 GHz; 12 cores then need
  ~440 GB/s, so the cores are 3-4x faster than the DDR. Column 0 ends 15 us after its first data; the other columns
  share the DDR later. Time model: reads / 137 + writes / 108 GB/s = 36.5 us + 3.7 us launch; measured transfer ~46 us.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| v3: head input first, stage 0 first in the uC order | 50.5 to 51.5 against 50.3 to 50.5 us | A shorter start gives nothing when the DDR is full. |
| Hand asm phase B (in the old design) | 0 us for the op | Do no kernel work while the DDR is the bound. |
| Old rule "T = 37 us + 0.48 us x BDs" | wrong: 132 BDs gave 57.6 us, 75 BDs give 46.9 us | BDs cost through the serial uC and the token waits, not 0.48 us each. |
| One counting lock for an area with 4 readers | a fast reader can take the token of a slow reader | Start each reader with a BD that has one writer and one reader. |
| Old test: chain started after the cold call | one step off; the S gate of 3e-3 hid it | Start the chain from the start state. Poison y before the timed run. |
| Old op: input BD order shared rows, all `ab_w`, then S | 48.7 to 50.0 against 47.5 to 48.8 us | Send S early. |
| Old op: a second (minor) uC a column | 48.3 to 50.3 against 47.6 to 49.1 us | One uC a column is enough. |
| 11-19 single uC: all 62 BD writes in one uC DMA chain (60 a bundle), then the 63 pushes (in order / inputs first) | 53.3-54.6 / 54.2 against 49.8-51.0 us rerun; warm +3..+5 us | The first push waits for all writes: the DDR starts late. Write a BD just before its push. |
| 11-19 single uC: one chain a column (21 BDs) or a (column, channel), then its pushes | 49.7-50.5 / 49.5-50.3 against 49.8-50.0 us | 0 (noise 1 us). The uC issue is not on the critical path. |
| 11-19 single uC: per BD, inputs round-robin over the columns, then outputs | 50.7-52.6 against 49.8-50.6 us | Slower: the output BDs of column 0 are queued late. Keep the column order. |
| Old op: guess "y is late in DDR when the launch ends" (fault of 11-12) | wrong: y was in DDR; an x from another buffer failed too | Look at the wrong output bits first. |

## 6. Open items

1. No proven gap to the floor. A design change can win about 1 us at most (46.9 against the model 45.6 us).
   Ideas not tried: S direct from the shim to cores 0 and 3; S slab by slab through the mem tile; two head input buffers;
   one S read stream a column (256 KB of a round is contiguous) split in the mem tile, to test if fewer concurrent
   DDR streams raise the mixed read/write rate (18 now).
2. Engine: the warm cost (+6.5 us a call, 30 calls a token) is outside the op.
3. Balance of the columns (12 / 12 / 8 heads at 32). No evidence of a gain.
4. A CPU check of other head counts (the CPU reference has only the 35B constants; other shapes map head h to h % 32).

## 7. Known faults and limits

- FIXED 2026-11-12. The program that ran right after the op got its first packet from each core with the header in the
  data. In the engine this is `mvm` (the out projection): its y was one 32-bit word late per core, so `attn_out` had
  cosine about 0 and the decode logits were wrong.
  - Cause: the core streams (circuit, core -> mem tile S2MM 2, 3, 6, 7) never had TLAST. The spec allows a change of
    switch ports to packet mode only after a last word with TLAST (AIE4 spec 3.4.2.3.1, p.97); `mvm` uses the same ports
    for its `PKT_Y` packets. Proof (HW): the wrong out is the right out one word late, the extra word is the packet header
    (0x00020008 = column 0, row 2, id 8).
  - Fix: `put_last_word` in `kernel/gdn_decode.cc`. Test: `host/test_gdn_then_mvm.cpp` (fails with the old kernel).
  - Rule: a core stream (`put_ms`) must end each launch with TLAST. `attn_fused_r` has it too.
- Limit. `QK_REP` must be 2. V_HEADS 12 to 48 (at most 4 rounds a column). Other values stop at an assert.
- Limit. The CPU reference has only the 35B constants. Other shapes map head h to the data of head h % 32.
- Limit. `Z_OFFSET` (bf16) must be at least the qkv row (2 QK_HEADS DK + V_HEADS DV). The caller puts z there.
- Limit. A kernel takes at most 6 buffer arguments. The Binds must share BOs.
- Hazard, closed by argument. The areas `A_QK` and `A_V` have 4 readers. The S-first order prevents a lap. 300+ calls did not hang.
- Hazard checked. Each shim S2MM channel gets 4 BDs in order (S', y, q|k state, v state); the last has the token and the
  sequence waits for it. So all outputs are in DDR when the launch ends.
- Trace. `make trace` can lose events ("trace overrun"). Read `summary.txt` only when it has no "walk stopped" note.
- Test. `make test` builds and runs `mvm` too (`TEST_OPS := conv1d mvm`, for `test_gdn_then_mvm`). Do not build `mvm` at the same time.
- What the old op had and this op has not: nothing the engine needs. The old op took z as its own Bind (API only); it
  was limited to 3 quads a column (this op: no such limit up to 48 heads); its kernel is C (PM 7968 B; this op 9024 B).
- Runs of 2026-11-12 (after the rename): `make test` rc 0, 12 PASS; 20 cold starts of each of `test_gdn_decode` and
  `test_gdn_then_mvm`: 0 bad exit codes, 0 FAIL; `make trace` rc 0 (traced run PASS); `make dataflow` rc 0 (65 flows, 0 flags); engine `make copy`, `make all`, `make synth` rc 0, `synth --cpu 1 --tokens 8` PASS in 3 of 3 runs, prefill 512 / 2048 / 2 x 2048 and the vision tower as before. The folder is not tracked in git.

## 8. Engine change list

Done 2026-11-12 (the engine calls this op):
1. `engine/qwen3_6_moe_decode.hpp`: `gdn_decode::metadata(qkv, conv_w, conv, input_norm, ab_w, S, ssm_norm, y)`: `qkv`
   is the qkvz Bind, z has no own argument. A check that the arena puts z `Z_OFFSET` bf16 after qkv (the arena
   places the parts in reserve order, 4 KiB aligned: ATT_QKV 9216 bf16 padded = 10240).
2. `config/gdn_decode.toml`: the new key `Z_OFFSET = 10240`.
3. `pack_ab_w` and `ABW_WORDS` are the same as before (the `ab_w` buffer did not change).

## 9. How to build, test, trace; where the detail is

- `make -C gdn_decode/bf16 package | test | trace | dataflow`. `make test ARGS="--calls N --save F --cmp F"`.
- `make test` runs `test_gdn_decode` (the op against the CPU, times) and `test_gdn_then_mvm` (the op, then at once `mvm` on
  its y, in one runlist and in two; 35B shape only; `--tries N`, `--wait-us U`).
- `config.toml`: `D`, `V_HEADS`, `QK_HEADS`, `DK`, `DV`, `TAPS`, `Z_OFFSET`, `L2_EPS`, `RN_EPS`. One kernel with asm loops
  (`kernel/asm/gen_gdn_asm.py`).
- `gdn_prefill` uses the header of this op (`pack_ab_w` records, `HEADER_OPS`).
- Detail: [README.md](README.md), the header of `iron/gdn_decode_design.py` (channel map, lock scheme),
  `../../redesign/decode/REPORT.md` section 5, `../../redesign/notes_archive_2026-11-12/gdn_decode_NOTES.md`,
  git history, `../deprecated/gdn_decode_old/` (the old op, its notes and `COMPUTE_FLOW.html`: the math).
- Prototype: `aie4-prototypes/Gate_Delta_Net_decode_single_tile`. Its hand asm phase B loop is in this op (0 us op gain).
