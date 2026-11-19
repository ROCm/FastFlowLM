# attn_fused: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `attn_fused_s` (Makefile `PROGRAMS`). `make test` 21 PASS, 0 timeouts (`<work>/r2/fault/optests_summary.txt`). Final speed, warm call:
> pos 0 21.8, pos 1000 36.0, pos 30000 469.8 us (130.8 GB/s, 97 % of model; [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). Per-column uCs (`cert::uc(2 * c)`).
> Open: with KV_HEADS 4 the error grows with pos (1e-2 at pos 65000; the engine uses KV 2: 5.4e-3). Overview: [../HANDOVER.md](../HANDOVER.md).

attn_fused does the attention of one decode token in one call. It makes q and k (rmsnorm x norm, rope), writes k and v
to row pos of the K / V cache, and computes `out[16][256] = sigmoid(gate) x softmax(q K[0..pos]^T / 16) V[0..pos]`.
The input is one qkv row of 9216 bf16 (16 q heads, 2 kv heads, head dim 256). The op uses 12 cores.
Decode calls it one time in each attention layer (10 calls a token).
State today (2026-11-12 night): ONE program, `attn_fused_s`, which the engine calls. `attn_fused` and `attn_fused_r` went to
`../deprecated/attn_fused/` (user decision). Two config flags, `HAS_QK_NORM` and `HAS_GATE`, change the kernel and the data
flow (section 1); all 4 combinations pass on HW. From pos 1000 on, the program is at the K / V read rate.
The sections below keep the numbers and tries of the three old programs as history; they say which program they are about.

All numbers: us a call, measured on HW, median of 5 or 7 runlists of 100 calls. A WARM call resets and loads the cores in
each call. The decode calls of the engine are warm calls. A RERUN call (only `attn_fused_r`) is 1 first call + 99 reruns.
GB/s = K + V bytes read (2048 B a position) divided by the time of the call, so the fixed cost is in the rate.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `attn_fused_s` | each pos up to kv_rows - 64; the engine's decode | no norm cores: each attention core gets [param \| rope row] + [qkv \| (norms)] and makes the (normed,) roped q and k of its kv head; the host writes the rope row | the program of the op; KV_HEADS 2 and 4 on HW; flags `HAS_QK_NORM`, `HAS_GATE` |
| `attn_fused` (old) | | 2 norm cores + 10 attention cores, rope table as a buffer | was in `../deprecated/attn_fused/` (removed) with `attn_fused_r` (rerun variant), the old host header, tests and trace build |

- Entry points in `host/attn_fused_seq.hpp`: `attn_fused_s::decode` / `attn_fused_s::metadata` (binds pos, qkv, norm, k, v, out).
  With `HAS_QK_NORM = false` the device does not read `norm` (bind any buffer).
- The engine calls `attn_fused_s::metadata` (`qwen3_6_moe_decode.hpp`).
- Flags (config.toml, `TOML` bool, `constexpr bool` in `attn_fused_s_params.hpp`):
  `HAS_QK_NORM` true: RMS norm with `q_norm | k_norm` (in the header) on q and k, then the rope. false: the rope only, no
  weights in the header, one shim BD less (`SHIM_BD_HDR + 1`), `norm_rope<false>` has no norm loops.
  `HAS_GATE` true: qkv row = q | gate | k | v, `sigmoid_gate_x` on the gate of the head, `gate_out_x` writes
  sigmoid(gate) x attention over the gate. false: qkv row = q | k | v, no sigmoid, `scale_out_x` writes y / l over the q of the
  kv head (q is not used after the blocks). The DMA is the same: the last core sends its output from `HDR_IDX_OUT`.
- Program memory of `attn_fused_s` (largest core image, of 16128 B): norm + gate 14080 B; norm, no gate 13088; no norm, gate 13280;
  neither 12288.
- The kernel includes `kernel/attn_core.hpp` (the op's own copy since 2026-11-12, equal to the file of
  the op `attn` (later `../deprecated/attn/`, now removed); there is no include path to another op).

## 2. Progress log

All dates are 2026. Positions are pos (the cache row of the token). All rows but the last are warm calls.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-09 | baseline | the design before this work (one uC; the K / V streams start after the norm stage); old timing: 1 cold + 15 warm calls, best of 10 | pos 0 / 1000 / 30000: 37.7 / 52.5 / 514.8 us | - |
| 11-09 | METHOD: new test | test: runlists of 100 warm calls, median of 5; out and the cache rows are poisoned; the timed output is checked | 37.7 / 52.5 / 514.8 -> 37.5 / 51.9 / 491.1 | not a speed-up: the old test could print numbers 20 to 30 % too slow and did not check the timed output |
| 11-09 | sequence order | sequence: rope and cache-row BDs first; k + v of the norm input as one BD; bulk BDs after | -0.7 to -1.7 us | fewer uC ops before the first data |
| 11-09 | faster tails | kernel: merge with 8 chains in flight (1000 -> 300 cycles), sigmoid with 4 (3.5k -> 1.7k), gate_out (1.5k -> 0.7k) | pos 1000: 50.8 -> 47.9; pos 4000: 99.5 -> 93.5 | several fp32 chains are in flight at the same time |
| 11-09 | early K / V streams | dataflow + kernel: q, k, v of a norm core go as one multicast stream to the shim and the mem tiles; the K / V streams start before the norm stage ends; the kernel patches row pos in L1 | pos 0 / 1000 / 4000: 35.7 / 47.9 / 93.5 -> 35.2 / 46.5 / 93.5 | q has no DDR round trip; small gain, because the one uC was the limit |
| 11-09 | one uC a column | sequence + design + kernel: the tokens of shim c go to its own controller; core (c, 0) computes the K / V length of its column; `div_units` (no software division); both rope BDs pushed first | 35.2 / 46.5 / 93.5 -> 24.6 / 37.1 / 85.5 | the 3 uCs write their BDs in parallel |
| 11-09 | column 2 streams earlier | sequence: the streams of column 2 go before its cache-row BDs; then the uC of column 1 starts them | pos 300: 28.6 -> 27.2, then 27.3 -> 25.8; pos 1000: 36.0 -> 35.3, then -0.2 | the uC of column 2 is busy with the norm stage |
| 11-09 | small steps | sequence + kernel: word copies as bundles of 8 registers; the gate comes before q; the first group of blocks goes straight into the partial (no merge) | pos 0: 24.5 -> 23.0; pos 1000: 34.8 | fewer uC jobs; the sigmoid of the gate hides behind a wait |
| 11-09 | sum of the day | interleaved A/B, 3 rounds | pos 0 36.9 -> 23.0; 300 42.9 -> 25.4; 1000 52.3 -> 35.2; 4000 96.9 -> 82.2 (85 -> 100 GB/s); 30000 481.3 -> 464.4 (128 -> 132 GB/s) | the cost was the sequence and the dataflow, not the math |
| 11-12 | new program `attn_fused_s` | design + kernel + sequence: no norm cores; 3 header BDs a column; each core makes its q and k; the host writes the rope row; core (c, 1) makes the BD words of the cache rows before its blocks | `attn_fused` -> `attn_fused_s`: pos 0 22.9-23.1 -> 21.1-21.7; 63 22.3 -> 20.0-20.2; 1000 35.7-37.8 -> 35.4-37.0; 30000 464.7-476.5 -> 463.8-468.9 | q is ready after one header hop and 1.5k cycles; the old path had 18 uC ops, a BD-word round trip, the norm on 2 cores and a mem tile hop |
| 11-12 | new program `attn_fused_r` | design + kernel: `attn_fused_s` with rings only; the header goes as packets to the cores; the partial goes from core to core on the core stream; a pad block keeps the ring phase | `attn_fused` warm -> `attn_fused_r` rerun: pos 0 23.1-23.3 -> 17.0-17.5; 63 22.3-22.4 -> 15.3-15.4; 1000 34.5-37.8 -> 30.7-34.5; 30000 464.4-470.2 -> 460.5-464.1 | a rerun call does not reset and load the cores (about 5 us) |
| 11-12 | `attn_core.hpp` is the op's own copy (no include path to `attn`) | `kernel/attn_core.hpp` copied from `attn/kernel/attn_core.hpp` (equal, `cmp`); `Makefile`: `KERNEL_ARGS`, `KERNEL_EXTRA_HDRS` and the extra dependency removed; comments of the designs | no change: the 4 kernel objects (`attn_fused`, `_s`, `_r`, `_norm`) are byte for byte the same as before; PM 12448 / 14080 / 14656 B; `make test` rc 0, 60 PASS | the op `attn` (used only by tests) moved to `../deprecated/attn/` |
| 11-12 eve | dead code out of `attn_core.hpp` | kernel: `merge_partial`, `join_y_fast` and the template parameter `FastJoin`, `gate_sigmoid`, `gate_times_y`, `sigmoid_gate`, `gate_out`, `scale_div_gate`, and the 4 `*_fast` tails (about 175 lines; no kernel called them; the kernels use `attn_core_x.hpp`; the code was in `../deprecated/attn/`). Tests: the unused `#include <map>` of `test_attn_fused_s.cpp`, `_r.cpp`. Comments of the designs, the Makefile, the headers | no code change: `attn_fused_norm.o` byte for byte the same; `attn_fused.o`, `attn_fused_s.o`: the same code in each section (same sizes; `objdump` differs only in the mangled name of `attn_fv`, which lost a template parameter) | the removed code was dead |
| 11-12 eve | FIX: TLAST at the end of the partial stream of `attn_fused_r` | kernel: the last beat of the partial that a core puts on the core stream has TLAST (`SEND` beats, then one beat with `tlast`), as `gdn_decode`'s `put_last_word` | PM 14656 -> 14752 B; tests: see section 7 and 9 | the rule "a core stream ends each launch with TLAST" (`../gdn_decode/NOTES.md` section 7); `mvm` has the hazard when a program sends a circuit stream to its ports |
| 11-12 night | USER DECISION: one program; flags `HAS_QK_NORM`, `HAS_GATE` | `attn_fused`, `attn_fused_r` (design, kernels, host tests, trace build, old host header) moved to `../deprecated/attn_fused/`; `attn_fused_seq.hpp` has `attn_fused_s` only; the kernel and the design got the two flags (`norm_rope<NORM>`, `scale_out_x`, `HDR_IDX_OUT`); `make test_flags` builds and runs the 4 combinations (`flag_configs/*.toml`); the test has no old-program A/B any more (it checks the CPU reference and that one call = a runlist of calls) | norm + gate: the 20 positions have the SAME out and cache bits as before the change (FNV hashes of the old run, `<work>/r2/afs_baseline_2026-11-12.txt`); the other 3 combinations: 20 positions PASS each (out rel L2 < 4.1e-3; k rel < 1.5e-3; v exact); warm us 22 (pos 0), 37 (1000), 84 - 92 (4223), the same in all 4 within the noise of 2 x 20 calls | the engine calls only `attn_fused_s`; other models (Llama: no norm, no gate) need the flags |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | pos 0 21.1 -> 21.8; pos 1000 39.9 -> 36.0; pos 4000 86.5 -> 80.7; pos 30000 468.9 -> 469.8. Unit: us a call. | pos 0 +3.3 % (21.8 alone 21.7 / 21.1 / 21.8: inside the noise); pos 1000 / 4000 faster: the session of 11-12 was slow |

- A/B of the final pass (`make test`, 2026-11-12 19:30, load 2, warm, median of 5 x 100 calls in one process, `attn_fused` -> `attn_fused_s`):
  pos 0 22.9 -> 21.1; 1 22.9 -> 21.0; 31 22.4 -> 20.6; 63 22.2 -> 19.8; 64 24.5 -> 24.0; 100 (rope +400) 23.4 -> 22.4; 127 22.7 -> 22.2;
  128 24.6 -> 24.6; 255 25.7 -> 26.9; 256 29.5 -> 28.8; 319 27.2 -> 27.4; 320 29.2 -> 29.1; 383 26.6 -> 26.9; 500 (rope -300)
  28.8 -> 29.2; 1000 34.8 -> 34.5; 2559 59.7 -> 59.7; 2560 60.9 -> 60.0; 3000 65.9 -> 65.2; 4223 82.8 -> 82.2. So `attn_fused_s` is
  faster at pos 0 to 127 (0.5 to 2.4 us) and within +-1.2 us from pos 128 (slower at 255 by 1.2 us, at 319, 383, 500 by 0.2 to 0.4 us).
  Not faster or equal at every position. `attn_fused_r` (warm / rerun, same run): pos 0 23.6 / 18.1; 63 20.1 / 14.7; 128 28.0 / 22.1;
  1000 36.2 / 31.1; 4159 85.6 / 82.0 (after the TLAST fix; the same run has `attn_fused` 24.0 / 22.6 / 24.7 / 35.0 / 84.4).
- `attn_fused_s`, other positions (warm, 3 processes, `attn_fused` -> `attn_fused_s`): pos 100 23.2-24.0 -> 21.7-23.6;
  128 24.2-25.1 -> 23.0-24.9; 256 26.8-30.7 -> 24.6-29.7; 4000 80.9-86.2 -> 80.6-86.5.
- `attn_fused_s`, BD words before the blocks (a step inside the row): pos 64 23.5 -> 22.5; 100 22.8 -> 21.7; 127 21.9 -> 21.0.
- `attn_fused_r`, its warm call (3 processes): pos 0 22.3-22.8; 63 20.6-20.7; 100 24.1-24.3; 128 25.4-29.6; 256 26.4-30.1;
  1000 35.6-39.0; 4000 81.8-84.9; 30000 464.8-470.7.
  Its rerun call: pos 100 18.8-18.9; 128 20.3-24.1; 256 20.9-25.1; 4000 76.4-78.6.
- `attn_fused_r`, stream loops: the first build moved 1 beat a trip. Its warm call was 1 to 2.7 us slower than `attn_fused_s`
  from pos 64 on (pos 128: 25.7; pos 256: 28.2). With 5 beats a trip (kept): pos 128 25.3; pos 256 26.1.
- KV_HEADS 4 (`config_4kv.toml`, `attn_fused`, 11-09): pos 0 / 1000 / 4000: 26.5 / 53.2 / 140-148 us (the chess build before:
  38 / 67 / 159). PM 11392 B.
- The feed-only probe of 11-09 (kernel without the math, old sequence): 32.8 / 48.6 / 477.9 us at pos 0 / 1000 / 30000.
  So the math was only 4.7 / 3.3 / 13 us of the baseline.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| pos 0 | 21.8 | - | 21.7 | - | 41 | 21.1 | +3.3 % |
| pos 100 | 23.4 | - | 23.4 | 8.8 | 38 | - | - |
| pos 1000 | 36.0 | - | 34.7 | 56.9 | 61 | 39.9 | -9.8 % |
| pos 4000 | 80.7 | - | 80.2 | 101.5 | 83 | 86.5 | -6.7 % |
| pos 30000 | 469.8 | - | 464.1 | 130.8 | 97 | 468.9 | +0.2 % |

- Warm test only (`attn_fused_s`; the test has no rerun mode): reset and state load in each call. Model: `7 us + 2048 B x pos / 137 GB/s`. pos 1000 / 4000 are 10 % / 7 % faster than the notes of 2026-11-12: run alone (3 runs) pos 1000 is 34.4 / 34.4 / 34.2 and pos 4000 81.4 / 80.8 / 80.0 us. The notes of 11-12 had 39.9 and said 'cause not known'; 34.4 is the value of 2026-11-09.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Rows pos 0 to 4223: the op test of 2026-11-12 in place on a quiet machine (3 test processes; the range of `attn_fused` is over
the 3 processes). Rows 4000 and 30000: the landing runs of 2026-11-12 (3 processes, the programs in turn in one process).

| pos | `attn_fused` warm | `attn_fused_s` warm | `attn_fused_r` warm | `attn_fused_r` rerun | floor us (model) | best warm, % of floor |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.9-23.0 | 21.1 | 22.2 | 17.0 | 9 | 43 |
| 63 | 22.3 | 20.2 | 20.4 | 15.2 | - | - |
| 64 | 24.6-25.4 | 24.3 | 25.6 | 20.3 | - | - |
| 127 | 22.7-23.2 | 22.6 | 23.4 | 18.1 | - | - |
| 128 | 24.6-25.2 | 24.9 | 27.8 | 22.3 | - | - |
| 255 | 25.6-26.3 | 27.3 | 28.1 | 23.3 | - | - |
| 256 | 30.0-33.1 | 31.7 | 30.1 | 25.1 | - | - |
| 383 | 28.8-30.0 | 29.7 | 31.2 | 26.5 | - | - |
| 1000 | 38.7-39.6 | 39.9 | 39.7 | 35.2 | 22 | 57 |
| 2560 | 60.8-61.3 | 60.3 | 61.6 | 56.4 | - | - |
| 4223 (`attn_fused_r`: 4159) | 83.5 | 83.5 | 83.7 | 78.4 | - | - |
| 4000 (landing runs) | 80.9-86.2 | 80.6-86.5 | 81.8-84.9 | 76.4-78.6 | 66.8 | 77-83 |
| 30000 (landing runs) | 464.7-476.5 | 463.8-468.9 | 464.8-470.7 | 460.5-464.1 | 455.5 | 97-98 |

- Floor (model, `../redesign/decode/REPORT.md` 6.1) = launch 7 us + K / V bytes / 137 GB/s. For pos 0 it is 5 us launch + 4 us
  of compute. It is a floor for a rerun call. A warm call has 6.4 us more in it.
- pos 30000 reads 61.4 MB: 129 to 133 GB/s with the launch in the rate.
- The quiet session gives pos 1000 = 38.7-39.9 us. The runs of 11-09 gave 35.2 and the landing runs of 11-12 gave
  34.5-37.8 for the same program. The cause is not known. Compare only programs that ran in one process.
- `attn_fused_s` minus `attn_fused` in one process (quiet session, us): pos 0 -1.8; 63 -2.1; 64 -0.5; 127 -0.4; 128 +0.1;
  255 +1.0; 256 -1.4; 383 -0.1; 1000 +0.3; 2560 -0.5; 4223 0.0. The landing runs gave -0.1 to -2.2 us up to pos 256.
- `attn_fused_r` warm minus `attn_fused_s` warm (quiet session, two processes, us): pos 0 +1.1; 63 +0.2; 64 +1.3; 127 +0.8;
  128 +2.9; 255 +0.8; 256 -1.6; 383 +1.5; 1000 -0.2; 2560 +1.3.
- With rope offsets (quiet session, `attn_fused` / `attn_fused_s` / `attn_fused_r` warm / rerun): pos 500, offset -300:
  27.3-27.9 / 28.1 / 31.3 / 25.7; pos 100, offset +400: 23.5-23.7 / 22.4 / 23.4 / 17.9.
- Numerics (out against the fp64 CPU reference, rel L2 / cosine, 2026-11-12): pos 0 2.90e-3 / 0.9999958; pos 1000
  3.78e-3 / 0.9999929; pos 4000 4.09e-3 / 0.9999917; pos 30000 4.39e-3 / 0.9999903. The baseline had the same error within
  1.02x. The k row is within 1.5e-3 of the CPU. The v row is exact. The row after pos is not touched.
- The three programs give the same bits: 0 words differ in out and in the cache rows at all 20 test positions.

## 4. What limits the speed now

- From pos 1000 on: the start of the K / V streams (13 uC ops before the pushes, the same in `attn_fused` and
  `attn_fused_s`), the DDR read and the tail. The cores wait for data. pos 30000 is at 97 to 98 % of the floor.
- Time model of 11-09: call = empty launch (about 13 us) + sequence start (about 3 us) + bytes / about 136 GB/s + tail
  (about 5 to 8 us: last block about 2.5k cycles, merge chain of 4 hops, gate_out, the write of out).
- A uC op before the K / V pushes costs about 0.18 us (probe: +1.85 us for 10 dummy BD writes). After the pushes it costs 0.
- pos 0, `attn_fused_s`, 21.1-21.7 us warm = 6.4 us warm kernel + about 15 us: 3 uCs 6.5; header 1.1; norm 1.5; sigmoid of
  the gate on unit 0 1.7; 1 block 2.5; `zero_stale_v` up to 1.8 (63 stale rows); merge + gate 1.0; out 0.8 (model from
  the measured differences between positions).
- The engine: each decode call follows a call of another program, so it is a warm call. The rerun gain of `attn_fused_r`
  (about 5 us) cannot show in the decode runlist of today.
- `attn_fused_r` warm against `attn_fused_s` warm: the partial on the core stream costs a hop of about 650 cycles
  (130 beats). The DMA hop of `attn_fused_s` is about 200 cycles.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| `rerun` with `attn_fused` | hangs: param, q and gate are heads of DMA chains that run one time | A rerun design needs rings only and equal block counts for the units of a mem tile ring. |
| K streams pushed before V streams (11-09) | 0 (noise) | - |
| Unroll of the `attn_qk` loop x2 / x8 and the `attn_fv` loop x2 (11-09, compile only) | PM +320 / +3520 / +2304 B; not run on HW | The cores wait for data. Kernel loops are not the bound. |
| Rope row from the host in `attn_fused`, no other change (11-12, analysis) | less than 1 us (model): the 8 norm-input BDs stay | The gain needs the design without norm cores. |
| `zero_stale_v_x` + `attn_fv_x`: two stores a trip (11-12) | slower: pos 0 21.2 -> 22.5 us (pos 63, no stale rows: 19.6). Peano made a jump loop of 8 cycles a trip | Keep the hardware loop. Find the cost with a trace before the next rewrite. |
| `decode_short`: column 0 only, one uC, pos < 128 (11-12) | bit-exact, no gain in warm calls (general / short): pos 0 22.5 / 22.5; 31 21.3 / 21.4; 63 19.6 / 19.6; 64 24.1 / 24.3; 127 21.0 / 21.0. Removed | A warm call resets and loads all three columns. One uC less can pay only with `rerun`. |
| The rerun design as the only new program (11-12) | its warm call is 0.5 to 1.5 us slower than `attn_fused_s` from pos 64 on (landing runs) | A stream hop of the partial is slower than a DMA hop. Keep `attn_fused_s` for warm calls. |
| Minor uCs for column 2 | not tried | Windows uses the major uCs only. |
| A BD with one lock | aiecc error | A BD has both locks or none. |

## 6. Open items

1. (Closed 2026-11-12: `attn_fused_r` went to `../deprecated/attn_fused/` (now removed). The rerun idea: rings only + core stream + pad
   block; see its design file in git history.)
2. `zero_stale_v` costs up to 1.8 us at pos % 64 = 0 (pos 0 against pos 63). Make a trace first.
3. Merge chain as a tree (3 hops, not 4): about 0.8 us at all positions (model). It needs a ring of 2 BDs in the core
   that gets two partials.
4. V stored transposed in the cache: about 0.5 us at the last block (model). It changes the cache layout for the engine
   and for the prefill. The design report says it is not worth this.
5. DDR balance at long context: column 2 carries 20 % of the bytes on 4 of 12 streams. Not tested. The models say 2 to
   4 % at pos >= 10000 (old notes) or less than 1.5 % (design report).
6. (Done 2026-11-12 night: `make trace` for `attn_fused_s`. First look: the 5 cores of head 0 are busy 45 - 57 k cycles of a
   58.6 k-cycle call (the K / V read), 40 - 52 % issue, LOCK stalls 22 - 35 k cycles; the block loop is 7 - 8 trips of ~5.3 - 5.7 k cycles.)
7. (Done 2026-11-12 night: KV_HEADS 4 for `attn_fused_s` runs on HW, all 4 flag combinations, 20 positions each, PASS; see section 9.
   Open: pos 1000 is 63 us here against 53 us of the old program on 11-09: another session, not compared in one process.)
8. Other `HEAD_DIM` (Llama 128) and `KV_HEADS` (8): the designs stop. Needs a new floorplan, the kernel tiles and BD
   sizes from `HEAD_DIM`, and a check of `ROPE_DIM` (Llama: full rope, 128) in `norm_rope` (it assumes ROPE_DIM = 2 x 32).

## 7. Known faults and limits

- OPEN, transient. `ERT_CMD_STATE_TIMEOUT` + `UC_CRITICAL_ERROR` (`wait_tcts tile_0_0, shim_s2mm_1`), 3 times on 2026-11-12.
  All 3 were in the interleaved test (runlists of `attn_fused` and `attn_fused_s` in turn in one process). 2 of the 3 were
  in the old program. Other jobs used the NPU between these processes. The NPU answered normally after each fault.
  Not reproduced: `attn_fused_s` alone (12 runs x 8000 warm calls), `attn_fused` alone (12 x 14000), 12 interleaved runs.
- Limit. `attn_fused`, `attn_fused_s`: pos up to kv_rows - 64. `attn_fused_r`: pos below kv_rows - 64 (it reads the block
  after the block of pos as the pad block). kv_rows is a multiple of 64 and at least 128. Nothing checks pos on the device.
  `pos + rope_offset` must be a row of the rope table (`attn_fused`). Nothing checks it on the device.
- Limit. Sizes: HEAD_DIM 256. KV_HEADS 2 (5 units a head) or 4 (2 units a head); both run on HW with `attn_fused_s`. For other sizes the designs stop.
- OPEN, numerics at long pos (2026-11-14, step 7b; logs `<work>/r2/t7b/logs/af_w2_*.log`, `af_kv4_w2_*.log`). The out rel L2 grows with
  the number of key blocks that ONE core handles (2 cores a kv head at KV_HEADS 4, 5 at KV_HEADS 2). KV_HEADS 2, norm + gate: 4.1e-3 at pos 4000,
  4.35e-3 at 30000, 5.4e-3 at 65472 (limit 1e-2: PASS, all 4 flag combinations). KV_HEADS 4: 3.6e-3 at 8000, 5.8e-3 at 32000, 9.8e-3 to 1.01e-2
  at 65000: `norm_gate` and `nonorm_gate` FAIL the gate 1e-2 (1.01e-2, 1.00e-2), `norm_nogate` and `nonorm_nogate` pass by 2 %. The excess over the
  4.2e-3 floor is about linear in the blocks a core handles (1.5e-3 at 100 blocks, 3.5e-3 at 205, 8.8e-3 at 511). The CPU reference is not the cause
  (fp32 sums, `cpux::attention`). Not the exp2(0) of the rescale: the kernel with c = 1 for an equal max gave the same numbers (private build,
  reverted). Cause not found. The engine (KV_HEADS 2, pos below 65472) is inside the gate. The tested range of the old notes was KV_HEADS 4 to pos 4223.
- Limit. `attn_fused` cannot `rerun`. Windows is not tested (the sequences use the uCs 0, 2, 4 only).
- A column with no block gets K / V BDs of length 0 (`attn_fused`: pos < 128 for column 1, < 256 for column 2).
  This works on HW (pos 0 to 255, 100 calls each, many runs). A zero length is not specified.
- The LEN lock is balanced in each call. A call that is killed in the middle leaves it unbalanced until the next reset.
- Runs of 2026-11-12 evening (final pass, after the dead code left `attn_core.hpp` and `attn_fused_r` got TLAST): `make test` 3 times,
  60 PASS each; 20 process starts of `test_attn_fused_r` (pos 100, one cold call): 0 bad exit codes, 0 FAIL, no fault. The
  TLAST of `attn_fused_r` is on a core-to-core stream: no test of its effect on a program that runs after it (there is no
  such call in decode; the rule is in `../gdn_decode/NOTES.md` section 7).
- Trace. The trace build of `attn_fused_s` has its own static sequence (one uC), so the first 10k cycles show that
  sequence, not the host sequence. A change of the trace build can hang where the host sequence does not.
- Dataflow. `attn_fused`: 61 flows, 18 flags on mem tile locks ("no BD releases / acquires it"). The MLIR has these lock
  uses and HW passes, so the flags are a limit of the tool. `attn_fused_s`: 68 flows, 0 flags. `attn_fused_r`: 71 flows,
  0 flags.

## 8. Engine change list

The engine already calls `attn_fused_s::metadata(kv_rows, pos, qkv, norm, k, v, out)` (program `attn_fused/attn_fused_s`).
1. Take the package as one unit (`attn_fused_s`, `attn_fused_seq.hpp`, `attn_fused_s_params.hpp`). The packages of
   `attn_fused` and `attn_fused_r` are not built any more: `make copy` of the engine does not ship them.
2. `config/attn_fused.toml` of the engine got the two keys `HAS_QK_NORM = true`, `HAS_GATE = true` (the op stops on a missing
   key). `qwen3_6_moe_decode.hpp` has a `static_assert` that both are true (the engine's qkv row and `qk_norm` table are Qwen's).
3. The pos buffer: `POS_WORDS` (48) int32 = `PARAM_WORDS` (16) words of param (pos at word 0; the device
   does not read word 1), then the rope row of the token: `ROPE_DIM` (64) bf16 = row `pos + rope_offset` of the rope table.
   `set_position` copies that row (128 B) into the pos buffer for each token.
4. One app serves each pos up to kv_rows - 64. No choice by pos is necessary.

## 9. How to build, test, trace; where the detail is

- `make -C attn_fused package | test | test_flags | dataflow`. `make test ARGS="--pos 0,1000 --calls 100 --reps 5"`.
  `--max-l` sets the cache size. `test_attn_fused` checks each pos against the CPU (`cpux`; no norm: the rope row on q, k as
  they are; no gate: a gate of +40, sigmoid = 1) and that one call gives the same bits as a runlist of calls; it prints a hash
  of out | cache rows. `make test_flags` runs the 4 combinations of `flag_configs/*.toml` (builds in `build/flags/<name>/`;
  `FLAG_CONFIGS="a b"` selects some). Reference hashes of norm + gate before the flags change:
  `<work>/r2/afs_baseline_2026-11-12.txt` (same inputs: seed 9).
- `make trace` (TRACE_PROGRAM = `attn_fused_s`; since 2026-11-12 night): `build/trace/attn_fused_s/studio.html`, `summary.txt`,
  `funcs.txt`; the call at pos 2500, 5 cores of kv head 0 + the mem tile of column 0; `host/trace_attn_fused.cpp` also checks the
  result (PASS for norm + gate and for no norm + no gate). The sequence of the trace build is static (not the host's). `make dataflow` works too.
- `config.toml`: `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `ROPE_DIM`, `EPS`, `HAS_QK_NORM`, `HAS_GATE`. Tuned and tested: 256 / 16 / 2,
  norm + gate (Qwen3.6-35B). The 4 flag combinations are tested at those sizes.
- KV_HEADS 4 (`config_4kv.toml`, Qwen3.5-4B sizes; 2026-11-12 night, `make test CONFIG=<abs>/config_4kv.toml OP_BLD=<abs build dir>
  ARGS="--calls 20 --reps 2"`, the other 3 flag combinations with `KV_HEADS = 4` in a copy of `flag_configs/*.toml`): all 4 combinations
  PASS at the 20 test positions (out rel L2 < 4.1e-3, k rel < 1.5e-3, v exact, one call = a runlist of calls). Norm + gate: warm
  24.9 us at pos 0, 63.1 at 1000, 143.7 at 4223 (2 x 20 calls; the old `attn_fused` on 11-09: 26.5 / 53.2 / 140-148). PM (largest
  core image): norm + gate 13088 B; norm, no gate 12160; no norm, gate 12288; neither 11360. 8 attention cores (2 units a head, 4
  heads). `make trace` with 4 kv heads works too (trace shim column 1, PASS; 112.5 k cycles at pos 2500).
  Not supported: other head counts, other head dims.
- Detail: [README.md](README.md) (floorplans, the three programs, binds, position independence),
  `../redesign/decode/REPORT.md` section 6 (floor, gap, candidates) and section 7 (the warm - rerun probe),
  `../redesign/notes_archive_2026-11-12/attn_fused_NOTES.md` (the full old log: audit, lineage, review).
- There is no prototype. The block math is `kernel/attn_core.hpp` (a copy of the file of the op `attn`, 2026-11-12; the op
  went to `../deprecated/attn/`, now removed); the tails (merge, sigmoid, gated output) are in `kernel/attn_core_x.hpp`.

## 10. Speed pass 2026-11-18 (single-uC sequence)

Lab: `<work>/r2/dec_attn/` (scripts `ab.sh`, `summ.py`, `hbuild.sh`; variants in `v/`, sources in `src/`).
Method: warm calls, `--calls 100 --reps 5`, variants in turn under `flock /tmp/iron_npu.lock`, median [min-max] over rounds.

Baseline (sources at the start of the pass, single uC, us): pos 0 24.0 [23.9-24.0]; 63 23.9; 64 25.8; 127 24.6;
128 27.1 [25.1-27.1]; 256 31.1 [28.7-31.1]; 1000 39.6 [35.9-39.6]; 4000 82.2; 30000 488.5 [485.1-488.5]. All PASS.
The single-uC sequence costs about 2.2 us at pos 0 (21.8 with one uC a column, 2026-11-14).

| step | change | result (us, base -> variant, same runs) | verdict |
|---|---|---|---|
| S1 | sequence order: headers of all columns, then all K / V BDs, then the RTP, then the LEN waits | pos 0 24.0 -> 24.0; 64 25.8 -> 25.9; 128 26.8 -> 27.0; 1000 39.3 -> 39.4; 4000 82.1 -> 82.2 | no gain |
| S2 | S1 + one uC DMA chain (DES_SYNC) for all header BDs + their pushes in one bundle; one for all K / V + row BDs; LEN copy + pushes in one bundle; BDW copy + row pushes in one bundle | pos 0 23.9 -> 23.9; 64 25.8 -> 25.8; 128 25.1 -> 25.0; 1000 36.2 -> 35.9; 4000 84.0 -> 84.2; same bits | no gain |
| P1-P4 | probe: S2 + 10 extra uC DMA jobs (about 1.8 us of uC time) at the start, after the BDs, before the BDW wait, before the final waits | pos 0: 24.0 / 23.9 / 24.0 / 23.9 (S2 24.1); 128 and 1000: equal within noise | the uC is NOT on the critical path at any point |

So the uC work of the op sequence is hidden. The time goes in the launch part (reset, load, core start) and the cores.

Kernel steps (3 rounds, median us, base / variant):

| step | change | result | verdict |
|---|---|---|---|
| K1 | `zero_stale_v` unrolled (no per-row branch) | 0: 23.8/23.9; 64: 25.7/25.0; 128: 26.5/26.1; 4000: 82.1/81.3; same bits | keep |
| K2 | K1 + skip the partial-y chain hop when the upstream unit has no block (`recv = unit+1 < blocks`), send only when n > 0 | 0: 23.8/23.9; 64: 25.7/24.8; 127: 24.5/24.3; 128: 26.5/25.9; 4000: 82.1/81.1 | keep |
| K3 | K2 + partial y sent in pieces (y, then m / l) so the merge starts early; more BDs and locks | k2 / k3: 0: 23.8/24.0; 64: 24.7/25.3; 128: 25.5/26.1; 256: 29.4/30.1; 1000: 39.3/40.6; 4000: 81.2/82.8; PM 14688 B | rejected: slower everywhere |
| Q1 | probe: unit 0 skips `sigmoid_gate_x` (1687 cycles; wrong output) | 0: 23.9/23.9; 63: 23.9/23.8; 64: 25.3/25.2; 127: 24.7/24.7 | the sigmoid is off the critical path; moving it to unit 1 (plan G1) cannot pay, not built further |

| Z1 | probe: +2 KB dead code a core (bank 34720 -> 39840 words, +20 KB; PM 15936 B) | k2 / z1, 5 rounds: 0: 23.9/24.0; 63: 23.9/24.0; 1000: 36.7/37.6 (noise 35.2-38.0) | PM load is about 5 ns/KB (whole bank about 0.7 us): a smaller PM image cannot pay |
| F1 | probe: no `norm_rope`, no sigmoid, no `gate_out_x` on any core (wrong output) | k2 / f1, 3 rounds: 0: 24.0/23.8; 63: 23.9/23.8; 64: 24.8/24.1 | core work outside the block math holds only about 0.2 us at pos 0 |

K2 bits: same at pos 0, 63, 256, 1000, 4000. They change where a unit has no block (64, 127, 128, 255; rel L2 at 128
3.61e-3 -> 3.63e-3, at 127 3.71e-3 -> 3.70e-3, cos >= 0.9999925 everywhere): the old path merged an empty partial
(y*1 + 0), and AIE4 fp32 mul/mac is not IEEE-exact, so that merge was not an identity. The new result skips it.

Summary of the pass (2026-11-18): K1 + K2 kept. Pos 0 stays at 23.8-24.0 us; 64: 25.8 -> 24.8; 128: 27.1 -> 25.9;
4000: 82.2 -> 81.1. Pos 0 is bound by the launch (reset, PM load, core start) and the DMA, not by the uC sequence
(P1-P4) and not by core compute (F1, Q1). 21.8 us at pos 0 needs one uC a column or a faster launchlib (out of the op).
Final checks on K2: `make test` PASS 3x (21/21), 20 cold runs PASS with no hang, `make trace` and `make dataflow` OK.
Trace pos 256 (K2): unit 0 waits 8035 cycles on the partial y lock; the merge itself is 326 cycles. qk / fv do not wait.

