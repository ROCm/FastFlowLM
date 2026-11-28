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
