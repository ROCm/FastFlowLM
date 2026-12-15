<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# attn_fused: notes

> STATE 2026-11-19 (verified 2026-11-23, code grep + git): 1 program, `attn_fused_s` (Makefile `PROGRAMS`). Runtime
> sequence on uC 0 only (single-uC rule, user 2026-11-18, commit `b3be78ff9`). Kernel steps K1 + K2 of the 11-18 speed
> pass are in the code (commit `e53c0f109`). Speed with them (warm): pos 0 23.8-24.0, 64 24.8, 128 25.9, 4000 81.1 us.
> Open: with KV_HEADS 4 the error grows with pos (1e-2 at pos 65000; the engine uses KV 2: 5.4e-3).
> Overview: [../../HANDOVER.md](../../HANDOVER.md). Full text before 2026-11-23: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).

attn_fused does the attention of one decode token in one call. It makes q and k (rmsnorm x norm, rope), writes k and v
to row pos of the K / V cache, and computes `out[16][256] = sigmoid(gate) x softmax(q K[0..pos]^T / 16) V[0..pos]`.
The input is one qkv row of 9216 bf16 (16 q heads, 2 kv heads, head dim 256). The op uses 12 cores.
Decode calls it one time in each attention layer (10 calls a token). From pos 1000 on, the program is at the K / V read rate.
All numbers: us a call, HW, median of 5 or 7 runlists of 100 calls. A WARM call resets and loads the cores in each call
(the engine's decode calls are warm). GB/s = K + V bytes read (2048 B a position) / time of the call.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `attn_fused_s` | each pos up to kv_rows - 64; the engine's decode | no norm cores: each attention core gets [param \| rope row] + [qkv \| (norms)] and makes the (normed,) roped q and k of its kv head; the host writes the rope row | main; KV_HEADS 2 and 4 on HW; flags `HAS_QK_NORM`, `HAS_GATE` |

- Removed (git history): `attn_fused` (2 norm cores + 10 attention cores, rope table as a buffer) and `attn_fused_r`
  (rings only, rerun variant), user decision 2026-11-12 night.
- Entry points in `host/attn_fused_seq.hpp`: `attn_fused_s::decode` / `attn_fused_s::metadata` (binds pos, qkv, norm, k, v, out).
  With `HAS_QK_NORM = false` the device does not read `norm` (bind any buffer).
- Flags (config.toml bool, `constexpr bool` in `attn_fused_s_params.hpp`): `HAS_QK_NORM` true: RMS norm with `q_norm | k_norm`
  on q and k, then the rope; false: the rope only, one shim BD less. `HAS_GATE` true: qkv row = q | gate | k | v,
  `gate_out_x` writes sigmoid(gate) x attention; false: qkv row = q | k | v, `scale_out_x` writes y / l.
- Program memory (largest core image, of 16128 B, 2026-11-12): norm + gate 14080 B; norm, no gate 13088; no norm, gate 13280; neither 12288.
- The kernel includes `kernel/attn_core.hpp` (the op's own copy) and `kernel/attn_core_x.hpp` (merge, sigmoid, gated output).

## 2. Progress log

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-09 | baseline | one uC; the K / V streams start after the norm stage | pos 0 / 1000 / 30000: 37.5 / 51.9 / 491.1 us (new test) | - |
| 11-09 | METHOD: new test | 100 warm calls, median of 5; out and cache rows poisoned; timed output checked | old test printed 20 to 30 % too slow | - |
| 11-09 | sequence order, faster tails (merge 8 chains, sigmoid 4) | sequence + kernel | pos 1000: 50.8 -> 47.9; pos 4000: 99.5 -> 93.5 | fp32 chains in flight together |
| 11-09 | early K / V streams | q, k, v of a norm core as one multicast stream; K / V start before the norm ends | 35.7 / 47.9 / 93.5 -> 35.2 / 46.5 / 93.5 | small: the one uC was the limit |
| 11-09 | one uC a column | tokens of shim c to its own controller; `div_units` | 35.2 / 46.5 / 93.5 -> 24.6 / 37.1 / 85.5 | 3 uCs write their BDs in parallel |
| 11-09 | small steps; column 2 streams earlier | sequence + kernel | pos 0 24.5 -> 23.0; pos 1000 34.8 | fewer uC jobs |
| 11-09 | sum of the day (A/B, 3 rounds) | - | pos 0 36.9 -> 23.0; 1000 52.3 -> 35.2; 30000 481.3 -> 464.4 (128 -> 132 GB/s) | the cost was the sequence and the dataflow |
| 11-12 | new program `attn_fused_s` | no norm cores; 3 header BDs a column; host writes the rope row | pos 0 22.9 -> 21.1; 63 22.3 -> 20.0; 1000 and 30000 within noise | q ready after one header hop |
| 11-12 | `attn_fused_r` (rerun, rings only) | partial on the core stream; pad block | rerun pos 0 17.0, 63 15.3 us; warm 0.5-1.5 us slower than `_s` from pos 64 | removed: decode calls are warm |
| 11-12 eve | dead code out of `attn_core.hpp`; FIX: TLAST at the end of the partial stream of `attn_fused_r` | kernel | no code change in `_s` | rule: a core stream ends each launch with TLAST |
| 11-12 night | USER DECISION: one program; flags `HAS_QK_NORM`, `HAS_GATE` | `make test_flags` runs 4 combinations | norm + gate bits equal to before; other 3 PASS (out rel L2 < 4.1e-3) | Llama has no norm, no gate |
| 11-14 | final benchmark after `fill_idle` | no code change | pos 0 21.8; 1000 36.0; 4000 80.7; 30000 469.8 | - |
| 11-18 | FIX: single uC (user rule, `b3be78ff9`) | sequence on uC 0 | pos 0 21.8 -> 24.0; 1000 39.6; 30000 488.5 (baseline of the 11-18 pass) | a per-column sequence hangs at random |
| 11-18 | K1: `zero_stale_v` unrolled (no per-row branch) | kernel | 64: 25.7 -> 25.0; 4000: 82.1 -> 81.3; same bits | no branch a row |
| 11-18 | K2: skip the partial-y hop when the upstream unit has no block | kernel (`unit + 1 < blocks`) | 64: 25.7 -> 24.8; 128: 26.5 -> 25.9; 4000: 82.1 -> 81.1 | fewer hops; bits change only where a unit has no block (rel L2 3.61e-3 -> 3.63e-3 at 128) |

- KV_HEADS 4 (`config_4kv.toml`, 11-12 night, `attn_fused_s`): warm 24.9 us at pos 0, 63.1 at 1000, 143.7 at 4223.
- The feed-only probe of 11-09: the math was only 4.7 / 3.3 / 13 us of the baseline at pos 0 / 1000 / 30000.

## 3. Speed today

Final benchmark 2026-11-14 (before single uC; after `fill_idle`; 1 cold + 100 calls, median of 5 runs, median of 3 rounds;
method in `../../BENCHMARK_2026-11-14.md`). Warm test only. Model: `7 us + 2048 B x pos / 137 GB/s`.

| case | warm us (11-14) | min | GB/s | % of model | warm us (11-18, K2, single uC) |
|---|---:|---:|---:|---:|---:|
| pos 0 | 21.8 | 21.7 | - | 41 | 23.8-24.0 |
| pos 100 | 23.4 | 23.4 | 8.8 | 38 | - |
| pos 1000 | 36.0 | 34.7 | 56.9 | 61 | 36.2-39.6 (base, noise 35.2-38.0) |
| pos 4000 | 80.7 | 80.2 | 101.5 | 83 | 81.1 |
| pos 30000 | 469.8 | 464.1 | 130.8 | 97 | 488.5 (base, before K1/K2) |

- pos 1000 is noisy across sessions (34.2 to 39.9 us for the same program). Compare only programs that ran in one process.
- Numerics (out against the fp64 CPU reference, rel L2 / cosine, 2026-11-12): pos 0 2.90e-3 / 0.9999958; pos 30000 4.39e-3 /
  0.9999903. The k row is within 1.5e-3 of the CPU. The v row is exact. The row after pos is not touched.
- Per-position tables of the 3 old programs (2026-11-12): [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) sections 2-3.

## 4. What limits the speed now

- pos 0 (2026-11-18 probes): the launch (reset, PM load, core start) and the DMA. NOT the uC sequence (P1-P4: 10 extra uC
  DMA jobs, about 1.8 us of uC time, at 4 points: no change) and NOT core compute (F1: no norm_rope, sigmoid, gate_out: 0.2 us;
  Q1: no sigmoid on unit 0: no change). 21.8 us at pos 0 needs one uC a column or a faster launch library (out of the op).
- PM load is about 5 ns/KB (whole bank about 0.7 us; probe Z1 +2 KB dead code): a smaller PM image cannot pay.
- From pos 1000 on: the DDR read and the tail. The cores wait for data. pos 30000 is at 97 % of the model.
- Trace pos 256 (K2): unit 0 waits 8035 cycles on the partial y lock; the merge itself is 326 cycles. qk / fv do not wait.
- Trace pos 2500 (11-12 night): the 5 cores of head 0 are busy 45-57 k cycles of a 58.6 k-cycle call, 40-52 % issue,
  LOCK stalls 22-35 k cycles; the block loop is 7-8 trips of about 5.3-5.7 k cycles.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| `rerun` with `attn_fused` | hangs: param, q and gate are heads of DMA chains that run one time | a rerun design needs rings only and equal block counts |
| K streams pushed before V streams (11-09) | 0 (noise) | - |
| Unroll `attn_qk` x2 / x8, `attn_fv` x2 (11-09, compile only) | PM +320 / +3520 / +2304 B | the cores wait for data; loops are not the bound |
| `zero_stale_v_x` + `attn_fv_x`: two stores a trip (11-12) | pos 0 21.2 -> 22.5 us; Peano made a jump loop of 8 cycles a trip | keep the hardware loop; trace before a rewrite |
| `decode_short`: column 0 only, one uC, pos < 128 (11-12) | bit-exact, no gain in warm calls | a warm call resets all three columns |
| The rerun design `attn_fused_r` as the only program (11-12) | warm 0.5 to 1.5 us slower from pos 64 | a stream hop of the partial (650 cycles) is slower than a DMA hop (200) |
| A BD with one lock | aiecc error | a BD has both locks or none |
| S1, S2 (11-18): sequence order; one uC DMA chain for all BDs and pushes | no gain at any pos | the uC is not on the critical path |
| K3 (11-18): partial y sent in pieces (y, then m / l) | slower everywhere (+0.2 to +1.6 us); PM 14688 B | rejected |
| Q1 / plan G1 (11-18): move the sigmoid of the gate to unit 1 | probe shows no gain | the sigmoid is off the critical path |

## 6. Open items

1. pos 0 lost 2.2 us with the single-uC rule (21.8 -> 24.0). Only a faster launch library can win it back (out of the op).
2. Merge chain as a tree (3 hops, not 4): about 0.8 us at all positions (model). Needs a ring of 2 BDs in the core.
3. V stored transposed in the cache: about 0.5 us at the last block (model). Changes the cache layout. The design report says no.
4. DDR balance at long context: column 2 carries 20 % of the bytes on 4 of 12 streams. Not tested (models: 1.5 to 4 %).
5. KV_HEADS 4: pos 1000 is 63 us against 53 us of the old program (11-09, another session, not compared in one process).
6. Other `HEAD_DIM` (Llama 128) and `KV_HEADS` (8): the designs stop. Needs a new floorplan and a check of `ROPE_DIM` in `norm_rope`.
7. The numerics at long pos with KV_HEADS 4 (section 7).
8. Measure pos 30000 again with K1 + K2 (11-18 base 488.5 us against 469.8 on 11-14).

## 7. Known faults and limits

- OPEN, numerics at long pos (2026-11-14, step 7b). The out rel L2 grows with the number of key blocks that ONE core handles
  (2 cores a kv head at KV_HEADS 4, 5 at KV_HEADS 2). KV_HEADS 2, norm + gate: 4.1e-3 at pos 4000, 5.4e-3 at 65472 (limit 1e-2:
  PASS, all 4 flag combinations). KV_HEADS 4: 9.8e-3 to 1.01e-2 at 65000: `norm_gate`, `nonorm_gate` FAIL the gate 1e-2.
  The excess over the 4.2e-3 floor is about linear in the blocks a core handles (1.5e-3 at 100, 3.5e-3 at 205, 8.8e-3 at 511).
  Not the CPU reference (fp32 sums) and not the exp2(0) of the rescale. Cause not found.
- OPEN, transient (2026-11-12). `ERT_CMD_STATE_TIMEOUT` + `UC_CRITICAL_ERROR` (`wait_tcts tile_0_0, shim_s2mm_1`) 3 times,
  all in interleaved tests of `attn_fused` and `attn_fused_s`. Not reproduced alone (12 x 8000 calls) or in 12 interleaved runs.
- Limit. pos up to kv_rows - 64. kv_rows is a multiple of 64 and at least 128. Nothing checks pos on the device.
- Limit. HEAD_DIM 256. KV_HEADS 2 (5 units a head) or 4 (2 units a head). For other sizes the design stops.
- A column with no block gets K / V BDs of length 0. This works on HW (pos 0 to 255, many runs). A zero length is not specified.
- The LEN lock is balanced in each call. A call killed in the middle leaves it unbalanced until the next reset.
- Trace. The trace build has its own static sequence. A change of the trace build can hang where the host sequence does not.
- AIE4 fp32 mul/mac is not IEEE-exact: a merge with an empty partial (y x 1 + 0) is not an identity (seen in K2).

## 8. Engine change list

The engine calls `attn_fused_s::metadata(kv_rows, pos, qkv, norm, k, v, out)` (`qwen3_6_moe_decode.hpp`).
1. Take the package as one unit (`attn_fused_s`, `attn_fused_seq.hpp`, `attn_fused_s_params.hpp`).
2. `config/attn_fused.toml` has `HAS_QK_NORM = true`, `HAS_GATE = true` (the op stops on a missing key). The engine has a
   `static_assert` that both are true.
3. The pos buffer: `POS_WORDS` (48) int32 = `PARAM_WORDS` (16) words of param (pos at word 0), then the rope row of the
   token: `ROPE_DIM` (64) bf16 = row `pos + rope_offset` of the rope table. `set_position` copies that row for each token.
4. One app serves each pos up to kv_rows - 64. No choice by pos is necessary.

## 9. How to build, test, trace; where the detail is

- `make -C attn_fused/bf16 package | test | test_flags | trace | dataflow`. `make test ARGS="--pos 0,1000 --calls 100 --reps 5"`.
  `--max-l` sets the cache size. The test checks each pos against the CPU (`cpux`) and that one call gives the same bits as a
  runlist; it prints a hash of out | cache rows. `make test_flags` runs `flag_configs/*.toml` (`FLAG_CONFIGS="a b"` selects).
- `make trace`: `build/trace/attn_fused_s/` (`studio.html`, `summary.txt`, `funcs.txt`); pos 2500, 5 cores of kv head 0.
- KV_HEADS 4: `make test CONFIG=<abs>/config_4kv.toml OP_BLD=<abs build dir> ARGS="--calls 20 --reps 2"`.
- `config.toml`: `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `ROPE_DIM`, `EPS`, `HAS_QK_NORM`, `HAS_GATE`. Tuned: 256 / 16 / 2, norm + gate.
- Detail: [README.md](README.md), `../../redesign/decode/REPORT.md` sections 6-7, `../../redesign/notes_archive_2026-11-12/attn_fused_NOTES.md`.
- There is no prototype.

---

# attn_fused_mxint8: notes

> STATE 2026-11-25 (W2b-dec, HW): 1 program, `attn_fused_mx`. Decode attention of `../bf16` with an MXINT8
> K / V cache (264 B a row a head, bf16: 512 B). Host call and buffers as the twin, except the cache row size (section 8).
> `make test` PASS at pos 0 .. 32767; `make test_flags` 4/4; `make trace` works (pos 2500). Speed vs the twin: section 3.
> The bf16 op notes (history of the dataflow, floorplan, merge chain): `../bf16/NOTES.md`.

attn_fused_mx does the attention of one decode token in one call. It makes q and k (rmsnorm x norm, rope), writes the
MX k and v rows to row pos of the K / V cache, and computes `out[16][256] = sigmoid(gate) x softmax(q K[0..pos]^T / 16) V[0..pos]`.
Input: one qkv row of 9216 bf16 (16 q heads, 2 kv heads, head dim 256). 12 cores (10 attention cores at KV_HEADS 2).
All numbers: us a call, HW, warm calls (the engine's decode calls are warm), unless a line says something else.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `attn_fused_mx` | each pos up to kv_rows - 64; the engine's MX decode | dataflow of `attn_fused_s`; K / V blocks of MX rows; q quantized once a call; QK = MX MMAC, FV = MX MMAC with `eye` (dequant + transpose) then bf16 MMAC | HW PASS; asm leaves `fv_tile`, `qk_half` (GROUP 8) |

- Entry points in `host/attn_fused_mxint8_seq.hpp`: `attn_fused_mx::decode` / `attn_fused_mx::metadata` (pos, qkv, norm, k, v, out).
- Flags `HAS_QK_NORM`, `HAS_GATE`: as the twin (`flag_configs/*.toml`, `make test_flags`).
- Cache row = 8 MX blocks [E][32 int8] = 264 B (`MX_ROW_BYTES`), DDR address (head x kv_rows + row) x 264.
- L1 block (64 keys) is SPLIT by the core S2MM BD (`kv_sizes (BLK, 2, 33)`, `kv_strides (33, BLK x 33, 1)` int32):
  half h (d 128h .. 128h + 127, 4 blocks, 132 B) of row r is at h x `HALF_BYTES` + r x 132 (`HALF_BYTES` = 8448).
  So the 32 rows of a B tile are contiguous: one fifo reset + fills + 32 pops (`load_tile_mx`).
- New k / v row: quantized on the core (`to_v64mxint8` -> 36 B units -> `repack_rows` to 33 B); `copy_row_mx` writes its 2 halves.
- `zero_stale_v`: E = 0 in V rows past the last key (old data can be NaN; 0 x NaN = NaN).
- QK: q quantized once a call (store layout `qmx`). B = K tile (32 keys x 128 d); 2 MX MMACs a group
  (accE: d 0..63 of the half, accO: d 64..127); score key j = accE[2j] + accO[2j+1] (fp32). Base-2 softmax.
- FV: V in MX cannot be a B operand that reduces over keys (blocks run along d). An MX MMAC with identity rows
  (`eye`) dequantizes and transposes V (32 rows a tile); then bf16 MMAC with p.
- Not bit-exact vs a CPU model (VEXP2, MMAC order). Test reference: dequantized cache rows, q quantized as the device does, fp32 attention.
- Leaves (GROUP 8, HEAD_DIM 256, BLK 64, `if constexpr (GROUP == 8)`): `kernel/asm/gen_fv_asm.py` -> `fv_tile`
  (169 cycles a pass, 1276 B); `kernel/asm/gen_qk_asm.py` -> `qk_half` (107 cycles a pass + 37). Other configs: the C code.
- PM (largest core image, of 16128 B; verified 2026-11-25, make test_flags + config_4kv, all PASS):
  norm + gate 15512, norm only 14488, gate only 14712, none 13688; GROUP 4 (`config_4kv.toml`, 8 cores) 14592 B.
  config_4kv at pos 0 / 1000 / 4223: out rel L2 3.0e-3 / 4.5e-3 / 4.8e-3, k bad 0, v bad 0.

## 2. Progress log

| date | change | before -> after (us, pos 127 / 1000 / 8191 / 32767) | why |
|---|---|---|---|
| 11-23 | v4: Peano C, MX cache | 27.2 / 38.1 / 114.6 / 402.5 | half the K / V bytes |
| 11-23 | FV asm leaf `fv_tile` | 26.6 / 37.1 / 102.5 / 355.8 | FV was ~1400 cycles a block |
| 11-23 | QK asm leaf `qk_half` (fills before each pop) | 26.3 / 35.7 / 93.1 / 316.6 | QK was ~1000 cycles a block |
| 11-23 | q stored [half][g][2 units]: 8 useful pops a pass, not 16 | 26.1 / 35.9 / 92.5 / 290.9 | 118 -> 107 cycles a pass |
| 11-25 | `repack_rows`: `__restrict` + full unroll of the 33-B copy (trace: 3881 cycles, 8.6 % of a core) | pos 0 25.8 -> 25.4; 1000 34.8 -> 33.9; 2559 47.9 -> 46.8; 4223 61.4 -> 60.8; same bits; PM +480 B | Peano made a byte loop with a div / mod |
| 11-25 | `make trace` ported (`host/trace_attn_fused_mxint8.cpp`, `trace.toml`) | pos 2500 PASS, rel 4.77e-3, cos 0.9999887 | section 4 |
| 11-25 | test `--chain P`: runlist qk_norm_rope_mx (P rows at pos 0) -> attn_fused_mx (pos P) | P 1 (pos 1) and P 300 (pos 300) PASS: k blocks bad 0, v rows bad 0, out equal | KV cache agreement on HW |
| 11-25 | test `--rerun 0|1` (default 0) | rerun 1: UC_CRITICAL_ERROR (section 7) | - |

## 3. Speed today

Same session, A/B in one queue, `--max-l 32832`, warm median (2026-11-25, HW; --chain 0):

| pos | bf16 twin `attn_fused` | mx before repack (11-25) | mx now | twin / mx now |
|---:|---:|---:|---:|---:|
| 127 | 24.2 | 24.8 | 24.7 | 0.98 |
| 1023 | 35.2 | 34.9 | 33.9 | 1.04 |
| 8191 | 141.9 | 92.5 | 90.7 | 1.56 |
| 32767 | 502.5 | 287.1 | 290.9 | 1.73 |

- DDR floor at 32767: about 275 us (K + V: 2 x 264 B a key a head). At 32767 the op is at the floor (DDR bound).
- Numerics (out vs the fp32 reference over the dequantized cache, q quantized as the device): rel L2 4.1-5.3e-3 at pos 127..32767, cos >= 0.99998.
  vs a bf16 reference: see the test print. k: `k_block_ok` (per element <= 1 LSB, E equal or +-1; user-approved). v rows: exact.

## 4. What limits the speed now

- Trace pos 2500 (2026-11-25, `make trace`, 5 cores of kv head 0): about 45 k cycles a core, issue 67-74 %.
  LOCK stalls 11-14 k cycles a core; most in `merge_partial_x` (10.4-11.5 k: waits for the partial of the next unit),
  the header pos read about 1.9 k. Busy: `fv_tile` 12576 (27 %), `repack_rows` 3881 (8.6 %, before the 11-25 fix),
  `attn_fv` 3136, `attn_qk` 2920, `qk_half` 2832, `norm_rope` ~2.1 k, `sigmoid_gate_x` 1687, `quant_store` ~864.
- Bound: mixed at pos <= 8191: about 30 k cycles of compute a core plus the serial merge chain and the start skew of
  the units. At 32767: DDR (287 us vs a floor of about 275 us).
- pos 0 .. 127: launch bound, as the twin (about 25 us).
- No new asm: the hot loops are already asm (`fv_asm.s`, `qk_asm.s`). The rest is spread over C functions of < 10 %;
  a leaf for one of them gains < 3 % of a call.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| one reset + 32 `vldb.pop` (v2) | cos 0.6 | `vldb.pop` does NOT fill the fifo; pop n needs ceil((n + 1) x 132 / 128) fills |
| `off` of `fifo_ld_pop_1d_byte` to skip bytes | cos 0.61 | it moves the pointer only, not the fifo bytes |
| ebs8 q FIFO with too few fills (asm) | rel L2 0.2 | a fill before each pop |
| rewind a FIFO pointer with `padda` -2176 | wrong data | rewind from a saved register; `padda` imm: multiple of 64 in [-512, 511] |
| `--rerun 1` (11-25) | UC_CRITICAL_ERROR | as the twin: the header BDs run one time a call; decode calls are warm |

- Asm ABI facts (11-23): MX MMAC config word 0x309 = zero acc, 0x308 = accumulate. Caller-saved r0-r7, r16-r31,
  p0-p5; callee-saved r8-r15, p6, p7, lr.

## 6. Open items

1. pos 1000 .. 8191: the merge chain wait (about 11 k cycles a core at 2500). A merge tree (twin open item 2) helps both ops.
2. The QK post step (E/O filter + add, 8 groups) is C; it can move into `qk_half`. PM left: 616 B.
3. GROUP 4 (`config_4kv.toml`) has no asm leaf (C path, same speed as v4).
4. Other HEAD_DIM / KV_HEADS: the design stops (as the twin).

## 7. Known faults and limits

- `rerun` 1: UC_CRITICAL_ERROR (11-25, HW). Not supported; the test default is `--rerun 0`.
- pos up to kv_rows - 64; kv_rows % 64 == 0, >= 128. Nothing checks pos on the device.
- Limits of the twin (section 7 of `../bf16/NOTES.md`) hold: zero-length K / V BDs, LEN lock, trace sequence.

## 8. Engine change list

The engine calls `attn_fused_mx::metadata(kv_rows, pos, qkv, norm, k, v, out)`: the same arguments as
`attn_fused_s::metadata`. Interface diff vs the twin (generated params headers, 2026-11-25):

| item | twin `attn_fused_s` | `attn_fused_mx` |
|---|---|---|
| app name | `attn_fused/attn_fused_s` | `attn_fused_mxint8/attn_fused_mx` |
| pos (param + rope row, 48 words), qkv, norm, out | - | same |
| k, v cache | [KV_HEADS][kv_rows][256 bf16] = 512 B a row | [KV_HEADS][kv_rows][264 B] = 8 x [E][32 int8] |
| `HAS_QK_NORM`, `HAS_GATE`, `rerun` | flags; rerun no | same |

Decode edge table (L = 1; at L < 8 the engine decodes token by token):

| edge | writer | reader | format |
|---|---|---|---|
| qkv | mvm (norm + proj) | `attn_fused_mx` | bf16 row (q, gate, k, v) |
| q_norm, k_norm, rope row | host / params | `attn_fused_mx` | bf16; the rope row behind the param (pos buffer) |
| K / V cache | `qk_norm_rope_mx` (prefill), `attn_fused_mx` (decode, row pos) | `attn_fused_mx`, `attn_prefill_mxint8` | 264 B a row a head, `[head][kv_rows]`, the same kv_rows |
| attention out | `attn_fused_mx` | mvm (out proj) | bf16 [16][256] |
| GDN conv state | `conv1d_mxint8` (prefill) | gdn_decode | bf16 |
| GDN S state | `gdn_prefill_mxint8` (prefill) | gdn_decode | fp32 |
| GDN y | gdn_decode | mvm | bf16 |

KV cache agreement: the k row that qk_norm_rope_mx writes for pos p equals (k_block_ok) the k row of the CPU model,
the v row is exact, and attn_fused_mx after it gives the same out bits as attn_fused_mx on the same cache
(`make test ARGS="--chain P"`, P 1 (pos 1) and P 300 (pos 300) PASS: k blocks bad 0, v rows bad 0, out equal).
1. Take the package as one unit (`attn_fused_mx`, `attn_fused_mxint8_seq.hpp`, `attn_fused_mx_params.hpp`).
2. Allocate the K / V cache at `MX_ROW_BYTES` (264) a row a head, not 512.
3. The pos buffer: as the twin (`POS_WORDS` 48 = 16 param words, pos at word 0, then the rope row of the token).

## 9. How to build, test, trace; where the detail is

- `make -C attn_fused/mxint8 package | test | test_flags | trace`. `make test ARGS="--pos 0,1000 --calls 20 --max-l 32832"`.
  `--chain P` (default 1; 0 = off) adds the qk_norm_rope_mx -> attn_fused_mx runlist (`TEST_OPS`); it skips itself
  when the two configs differ. `--rerun 1` faults (section 7).
- `make trace`: `build/trace/attn_fused_mx/` (`summary.txt`, `funcs.txt`, `studio.html`); pos 2500, 5 cores of kv head 0.
- KV_HEADS 4: `make test CONFIG=<abs>/config_4kv.toml OP_BLD=<abs build dir>`.
- Floorplan, sequence, Bind layouts: `README.md`. Lessons of the stage-0 MX bench: `<work>/r2/mxint8/stage0/`.

## 2026-11-28: chain test was stale (fixed)
- After 11-27 qk_norm_rope_mxint8 takes MX36 qkv. The chain case still sent bf16 rows: k/v rows 0..P-1 were bad, later cases read them and gave NaN (22 FAIL).
- Fix: the chain packs qkv with `mxint8_ref::round_mx36`, the check uses the rounded values. 24 PASS (verified 2026-11-28, HW run). Lesson: run `tools/run_all_tests.sh` after an interface change of a producer op.

## 2026-11-30: sequence, kernel, and asm optimization

- Host sequence (`attn_fused_mxint8_seq.hpp`, `attn_fused_seq.hpp`): uses `std_ops::BdBatch` to start headers on all active columns first, push `SHIM_BD_KV` as soon as `LEN_LOCK` arrives, and overlap `SHIM_BD_ROW` / `SHIM_BD_OUT` / `RTP_LOCK` setup with KV streaming. Cuts uC 0 jobs from ~67 to 16 and ELF size by ~23 % (`256 KB` for 5 kernels) (verified 2026-11-30, HW run).
- `rerun` stays `false`: both designs use once-per-reset header BDs (`loop_from=2`), and in engine decode every layer switches PDI (`mvm -> attn_fused -> mvm`).
- `attn_fused_mx` kernel and asm (`gen_qk_asm.py`, `gen_fv_asm.py`, `attn_core_mx.hpp`, `attn_fused_mx.cc`):
  - `qk_half` fuses the E/O `vshuffle` (`#0x18`, `#0x19`) + `vadd.f` + `vst` directly to `sc`, removing the 4 KB `eo` stack bounce buffer.
  - `fv_tile` takes `const float *c` (`nullptr` on block 0) and stores or `vmac.f`-accumulates directly into `y`, removing the 2 KB `t` stack bounce buffer; `STACK_BYTES` is 4096.
  - `make_eye_mx` uses 64-byte vector stores; `copy_row_mx` splits the two 132 B halves; `quant_qmx` and `quant_kv_rows` use one FIFO state each; `repack_rows` uses 32-bit word shifts (`repack_half132`, bit-exact); `norm_rope` interleaves 4 heads in the sum-of-squares loop (also in `attn_fused_s.cc`).
- Results (100 % bit-exact output hashes; `make test` and `make test_flags` PASS on `mxint8` and `bf16`, verified 2026-11-30, HW run):
  - `mxint8`: PM `15,532 -> 14,888 B` (`1,240 B` free); warm median (`--chain 0`, 5 x 100 calls): pos 0 `25.1 -> 23.4 us`, pos 64 `26.8 -> 25.2 us`, pos 512 `31.2 -> 29.7 us`, pos 1024 `34.7 -> 32.9 us`, pos 4096 `62.9 -> 59.7 us` (default `--chain 1`: pos 63 `26.9 -> 23.4 us`, pos 319 `28.3 -> 24.4 us`).
  - `bf16`: PM `14,176 B` (`1,952 B` free); warm median: pos 0 `23.8 -> 21.7 us`, pos 64 `24.7 -> 24.0 us`, pos 2048 `54.9 -> 52.6 us`, pos 4096 `87.5 -> 84.0 us`, pos 8192 `152.4 -> 144.9 us`.

## 2026-12-07: mxint8 core stack by GROUP (issue 008, MiniCPM-V 4.7 Q 8 / KV 2)

- `attn_fused_mx` at GROUP 4 (Q_HEADS 8 / KV_HEADS 2, and `config_4kv.toml`) did not build: aiecc measured a 4480 B
  stack, above `STACK_BYTES` 4096. GROUP 4 takes the C path of `attn_qk` / `attn_fv`, which keeps GROUP MMAC
  accumulators live; 4096 B was set for the GROUP 8 asm leaves only.
- Fix: the design sets the stack from GROUP: 4096 B at GROUP 8 (asm leaves), 5120 B otherwise. The MLIR of the
  default config and the 4 flag configs is byte-identical to before; only GROUP 4 configs change.
- HW 2026-12-07 (`--calls 20 --reps 3`, warm median):
  - Q 8 / KV 2 (10 cores, PM 15072 B): 3/3 PASS at pos 0, 1, 100, 2047, 4095: 34.1, 32.1, 34.4, 57.5, 82.8 us.
  - default (Qwen3.6, Q 16 / KV 2): 3/3 ALL PASS (21 cases with the chain), out hashes equal over runs.
  - `config_4kv.toml` (8 cores, PM 15008 B): 1/1 PASS at pos 0, 1, 1000, 4223: 37.3, 37.0, 65.0, 164.9 us.
