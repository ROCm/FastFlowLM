<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# attn_prefill: notes

> STATE 2026-11-20 (verified 2026-11-23, git + code grep): 1 program, `attn_prefill_row`. Since 11-18 (`b3be78ff9`) the
> sequence runs on uC 0 only (single-uC rule, user); the columns go in phases. In the same commit: the gate finalize is the
> asm leaf `attn_fin_asm` (11-17) and PV loads / stores y inside the MMAC leaf `attn_pv` (ATTN2 try 4). 11-20 (`d047dcea6`):
> no delegating `metadata` constructors (clang / MSVC with `HAS_GATE`). NOT measured after the single-uC change.
> Last speed: 2048 @ 0 2306.8, 2048 @ 2048 5177.6 us (try 4); `make test` 11-17: 1 @ 0 39.6, 256 @ 1000 434.4, 1024 @ 0 812.4 us.
> Core bound (18 to 33 % of model). A launch above about 1 s can time out. Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Full text before 2026-11-23: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md). The old program and `../deprecated/` were removed
> (`01b1d046a`); see them with `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/<path>`.

attn_prefill computes the gated causal attention of a prefill chunk:
`out[L][16][256] = sigmoid(gate) x softmax(q K^T / 16, causal) V`. Token t is cache row pos + t. Head dim 256, 16 q heads,
2 kv heads. K and V come from the cache `[2][kv_rows][256]` bf16 (`qk_norm_rope` writes the rows of the chunk first).
12 cores. The prefill calls it one time in each attention layer. `HAS_GATE = false` removes the gate (14 to 33 % faster).
No key or constant limits L or pos + L (`ROW_MAX_KEYS` is gone). Limits are the launch time and the uC wait (section 7).
All numbers: us a call, HW. A shape is `L @ pos`; keys = pos + L. 1 cold call + reruns, out and scratch poisoned, out checked.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `attn_prefill_row` | bf16 design (`DESIGN=bf16`), each L and pos + L <= kv_rows (tested to 32768 keys), 1 to 4 kv heads | 64 q rows a core; stream-fed MMAC asm leaves with a 64 x 64 tile in the accumulators; softmax from the accumulators with a row rescale; a transposer phase writes V^T to a DDR scratch; key count in a header block, the uC copies BD lengths from it; BD rings, `rerun` | main |
| `attn_prefill_mx` | mxint8 design (`DESIGN=mxint8`), `L > 32`, MX36 q / gate / out and MX33 K / V caches | Phase 1 dequantizes + transposes MX33 V once across all 12 cores to bf16 V^T in DDR scratch (K stays MX33 in DDR, half the old scratch); Phase 2 streams MX33 K (`K_CLASSES = 12`, 4-block mem-tile ring, L1 half-block ping-pong) into `qk_mx_half` and streams bf16 V^T into `pv_bf16_pass`, with `attn_exp`, `attn_l`, `attn_tr_split`, `deq_mx_gate_asm`, `attn_fin_asm`, `quant_out_asm`, dual-AXI shims, `BdBatch`, and head pipelining; 15712 B PM (416 B free) | main |
| `attn_prefill_mx_s` | mxint8 design (`DESIGN=mxint8`), `L <= 32` (`use_short(L)`) | 1-phase direct MX33 K and V streaming (no Phase-1 V^T launch); `qk_mx_half`, `deq_vt_half` + `fv_pv64_m` in L1, `deq_mx_gate_asm`, `attn_fin_asm`, `quant_out_asm`, dual-AXI shims, `BdBatch`; 15648 B PM (480 B free) | main |

- Removed 2026-11-12: `attn_prefill` (old; 16 q rows a core, C kernel). It was faster only at L 97 to 104 near pos 0
  (9 to 20 %) and at 4 kv heads with L <= 64; user rule: an old design does not stay for a small gain. It had an open hang.
- Entry points (`host/attn_prefill_seq.hpp`, namespace `attn_prefill_row`): `metadata(L, kv_rows, gate_stride, hdr, q, gate,
  k, v, scratch, out)` (one app a L, each pos), the form `metadata(L, blocks, kv_rows, ..)` (small scratch), `key_blocks(pos, L)`,
  `pack_header(hdr, pos, L, blocks)`, `scratch_elems(blocks)`. With `HAS_GATE = false` there is no `gate_stride` and no `gate`.
- The engine (`qwen3_6_moe_prefill.hpp`) calls only `attn_prefill_row::` (one app a chunk length, `pack_header` before each call).
- Program memory: 15936 B of 16128 B (192 B free, after try 4) + 1088 B const data. Stack: aiecc 1152 B; design 3072 B.

## 2. Progress log

Rows of 11-10 are the old program. A block = 64 keys. Full table with all intermediate rows: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 2.

| date | change | before -> after | why it helped |
|---|---|---|---|
| 11-10 | old program, 5 steps (16 rows a core, softmax from fp32 scores, PV onto y, QK split, branchless staging) | 256 @ 1000 2267 -> 953; 1024 @ 0 4317 -> 1922; 64 @ 0 128 -> 78 | 1.5 to 2.5 x |
| 11-11 | new program `attn_prefill_row` (64 rows a core, asm leaves, transposer, header, `rerun`) | 256 @ 1000 1092 -> 589; 1024 @ 0 1936 -> 1493; 8 @ 0 52 -> 127 | a (64 x 64) block 8.8 k -> 2.6 k cycles |
| 11-11 | `finalize` rewrite; transposer with no C copy; block count for each round | 256 @ 1000 589 -> 483; 1024 @ 0 1493 -> 986; 64 @ 0 130 -> 94 | loads first / stores last; no 640-cycle copy; a round reads only visible blocks |
| 11-11 | FIX trace sequence: one wait for each shim S2MM BD | kv head 1 NaN -> PASS | aiecc sends a token for EACH shim S2MM BD |
| 11-12 | run-time key count, long context (BD lengths from the header) | one app a (L, blocks) -> one a L; 256 @ 30000 21905 -> 7525; 1024 @ 4000 13213 -> 4066 | a column reads K / V once a round |
| 11-12 | FIX header layout (`hdr_at()`: words 0..15 of key rows 0 and 1) | NaN -> PASS | the header goes through the K gather |
| 11-12 | softmax range (`rescale`: l > 2^24 -> y, l x 2^-23.08, at most 6 a pass) | 63 log2 units above block 0: NaN -> right; `--adv` 173 log2 units PASS | - |
| 11-12 | head split for L <= 64 (column c runs kv head c) | 8 @ 0 89.1 -> 47.3; 64 @ 0 94.4 -> 69.8; 64 @ 30000 3618 -> 2543 | 2 kv heads at the same time |
| 11-12 | transposer lazy wait; 1 to 4 kv heads | 256 @ 30000 7585 -> 7525; KV_HEADS 4 builds and passes | - |
| 11-12 | cost of range check + PM fit (not a gain) | 256 @ 1000 469.1 -> 494.4 (3 to 5 %) | price of the 16 KB limit |
| 11-12 | `ROW_MAX_KEYS` removed (user rule); old program removed; chain test `qk_norm_rope -> attn_prefill_row` | L 64 chain PASS, rel L2 2.49e-3 | - |
| 11-12 | `HAS_GATE` flag (user: Llama-like models have no gate) | no gate: 8 @ 0 47.3 -> 36.5; 1024 @ 0 1016.8 -> 765.1; 2048 @ 0 2778.7 -> 2290.0 | no gate DMA, no sigmoid |
| 11-14 | final benchmark after `fill_idle` (no code change) | 1 @ 0 47.9; 256 @ 1000 488.5; 1024 @ 0 1013; 64 @ 30000 2559 | within 2 % |
| 11-17 | gate finalize as asm leaf `attn_fin_asm` (II 9 = v-slot bound) | 2048 @ 0 2779.5 -> 2380.4 (-14.4 %); 2048 @ 2048 5746.5 -> 5362.2 | C was 72.5 cycles a trip |
| 11-18 | ATTN2 try 4: y load / store inside the MMAC leaf `attn_pv` (`attn_ld`, `attn_s` removed) | 2048 @ 0 2377.4 -> 2306.8 (-3.0 %); 2048 @ 6144 11324 -> 10902 | loads fill idle a slots; no call / prologue |
| 11-18 | single uC (user rule, `b3be78ff9`): sequence on uC 0, columns in phases | not measured | per-column sequences hang at random |
| 11-20 | `metadata`: no delegating constructors (`d047dcea6`) | no program change; clang / g++ PASS with both `HAS_GATE` | clang resolved the `requires(!G)` target early |
| 04-19 | `DESIGN=mxint8` two-image architecture (`attn_prefill_mx_s` for `L <= 32`, `attn_prefill_mx` for `L > 32`) + `BdBatch` in `bf16` and `mxint8` | old MX -> new MX: 1 @ 0 68.0 -> 42.7, 64 @ 0 99.9 -> 56.1, 64 @ 1984 300.5 -> 218.3, 512 @ 0 546.8 -> 362.3, 1024 @ 0 -> 811.6, 2048 @ 0 2905.7 -> 2294.2, 2048 @ 648 3957.1 -> 3343.5, 4096 @ 0 8646.5 -> 7318.5, 8192 @ 0 -> 26632.2, 16384 @ 0 -> 99443.5 us | native MX33 `qk_mx_half` (`272` cyc/half), once-per-call V^T in DDR (`scratch` cut 2x), dual-AXI shims, `K_CLASSES = 12`, zero-start `pv_bf16_pass`, asm `deq_mx_gate_asm` + `quant_out_asm`, `BdBatch` + head pipelining |

## 3. Speed today

Final benchmark 2026-11-14 (1 cold + 100 reruns, median of 5 runs, median of 3 rounds; `../../BENCHMARK_2026-11-14.md`).
Before `attn_fin_asm` and try 4: the later 11-17 / 11-18 numbers are in section 2.

| case | rerun us | min | % of model |
|---|---:|---:|---:|
| 1 @ 0 | 47.9 | 47.7 | - |
| 8 @ 1000 | 90.5 | 90.3 | - |
| 256 @ 0 | 216.7 | 214.9 | 32 |
| 256 @ 1000 | 488.5 | 483.9 | 18 |
| 1024 @ 0 | 1013 | 1010 | 25 |
| 64 @ 30000 | 2559 | 2538 | 21 |

- `make test` 11-17 (with `attn_fin_asm`, `--calls 25`): 1 @ 0 39.6, 64 @ 0 52.2, 256 @ 0 163.7, 256 @ 1000 434.4, 1024 @ 0 812.4.
- Long context (11-12, before 11-17), us a call (ns per token x key pair):

| pos + L | L 8 | L 64 | L 256 | L 1024 |
|---:|---:|---:|---:|---:|
| 4096 | 244.8 (7.48) | 401.7 (1.55) | 1193.7 (1.18) | 3355.0 (0.91) |
| 8192 | 470.3 (7.18) | 743.1 (1.42) | 2193.8 (1.06) | 6442.5 (0.82) |
| 16384 | 884.8 (6.75) | 1426.3 (1.36) | 4185.2 (1.01) | 12654.8 (0.78) |
| 32768 | 1705.7 (6.51) | 2782.1 (1.33) | 8152.7 (0.98) | 25376.4 (0.77) |

- `32768 @ 0`: 443,598 us, PASS. `49152 @ 0` (about 1 s): `ERT_CMD_STATE_TIMEOUT` (section 7). The engine sends chunks <= 2048.
- Engine chunk shapes (11-12): 16 @ 8 47.0; 32 @ 24 46.4; 128 @ 56 169.3; 512 @ 312 636.2; 32 @ 824 89.4; 512 @ 1000 916.0.
- Other configs (11-12, `--calls 25`): KV_HEADS 4: 8 @ 0 160.6, 256 @ 1000 720.6. Q_HEADS 8 / KV_HEADS 2: 256 @ 1000 376.6,
  1024 @ 0 627.7. All PASS.
- Numerics (`bf16`): rel L2 1.1e-3 to 2.65e-3, cosine >= 0.9999965 for 1 to 30464 keys. bf16 out alone: 1.65e-3. The excess is the
  bf16 P (vector operand of the PV MMAC); it does not grow with the keys.
- Clean 10-shape comparison (verified 2026-04-19, HW `--calls 20 --reps 5`, `BdBatch` in both `bf16` and `mxint8`):
  - `bf16` (`attn_prefill_row`): 1 @ 0 42.4, 64 @ 0 55.0, 64 @ 1984 218.6, 256 @ 1000 427.9, 512 @ 0 380.4, 512 @ 648 674.7,
    1024 @ 0 820.3, 2048 @ 0 2304.1, 2048 @ 648 3413.4, 4096 @ 0 7581.6 us (make test: 8192 @ 0 28083.8, 16384 @ 0 105122.1 us).
  - `mxint8` (`attn_prefill_mx_s` + `attn_prefill_mx`): 1 @ 0 42.7, 64 @ 0 56.1, 64 @ 1984 218.3, 256 @ 1000 431.9 (min 403.4),
    512 @ 0 362.3, 512 @ 648 702.7, 1024 @ 0 811.6, 2048 @ 0 2294.2, 2048 @ 648 3343.5, 4096 @ 0 7318.5 us
    (make test: 8192 @ 0 26632.2, 16384 @ 0 99443.5, 16384 @ 16384 281804.3, 8192 @ 24576 164003.4 us).
  - All 25 default shapes, `--blocks-api 1 --adv 300`, `config_nogate.toml` (25 shapes), and the `qk_norm_rope_mxint8 -> attn_prefill_mx`
    chain PASS (rel L2 8.99e-3 to 9.95e-3, MX36 out floor ~9.2e-3, cosine >= 0.99995, nonfinite 0).
  - `scratch_elems(blocks)` holds V^T only (`(KV_HEADS * blocks * SBLOCK_WORDS + DUMP_WORDS) * 2` bf16, half of old K + V^T scratch).

## 4. What limits the speed now

- Core bound. Trace 256 @ 1000 (11-12): issue 82 %, stream stall 16 % (mostly in the transposer), lock 1.2 %.
- A key block: 2734 cycles a core (11-12): 1376 QK + exp + l, 2 x 679 PV. MMAC floor 1024. Leaves 989 + 2 x 609; the rest is
  C glue (calls, branches with 5 empty delay slots, range check 45 cycles a pass). Try 4 removed the `attn_ld` / `attn_s` calls.
- Gate finalize: `attn_fin_asm`, 9 cycles a row of 32 lanes. The no-gate `finalize_plain` is still C.
- Transposer: about 1.2 k cycles a V block and column (rerun); 30 % of a call with one round at a long pos.
- Rounds: a column with 4 n + 1 token groups pays a whole round for one group (100 @ 0).
- Program memory: 192 B free. Each C branch target is 32 B aligned. The merge leaf does not fit.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Old: volatile loads of identity rows; branch in the MMAC loop | +2.7 cycles a load; +35 cycles an image | pointer + volatile 0; clamped index |
| Old: QK + softmax as one function; inline asm inside a function | PM overflow; backend crash | asm only as leaf functions |
| Old: fp32 sums over 468 blocks with no partial sums | rel L2 6.6e-2 | runs and merges (the row kernel does not need them) |
| `attn_merge` leaf (1560 B) | PM over by 1504 B | load y, accumulate, store y |
| Gate sigmoid by the native tanh | loses small sigmoid values | exp2 + Newton reciprocal |
| Zero loop built for size with a run-time stride | 1 @ 0 106.9 -> 152.8 | store-only loop for a half block with no data |
| A division by 3 in the kernel | pulls `__divsi3` into PM | send the count in the header |
| Softmax epilogue with short gaps | the last row was wrong | `vadd.f` -> `vexp2.bf16`: 6 or 7 cycles; `vexp2.bf16` -> `vst`: 1 or 2 |
| `finalize` in C with walking pointers, postpipeliner limit 16 | 67 to 70 cycles a trip, not pipelined | only an asm leaf reaches the slot bound |
| One rescale a pass | a pad core can have l = inf | at most 6 rescales a pass |
| `attn_fin_asm` with vexp2.fp32 on the raw input | wrong values | add 0x445fc010 (as Peano); clamp 64 -> 0x446fc010 |
| `attn_fin_asm`: `lda m0` 4 cycles before the `vst` that post-modifies by m0 | each row one row off | lda >= 6 cycles before (`FIN_M0_MARGIN` 2) |
| Try 4: x loads as `vldb` next to `vmovb ss[p1]` stream reads | CTRL_HANG of the core (HW bisect) | never `vldb` with a stream read: no load slot is free during the MMAC steps |
| Try 4: merge tail y = acc + y_old after the MMACs | PM over by about 322 B | load y into the accumulators before the MMACs |
| Cold call timed with `--calls 1` | 111 to 165 us for 8 @ 0 to 64 @ 0 | time with reruns; same `--calls` |
| K / V^T resident in the mem tile | not built: core bound | measure the stream stall first |

## 6. Open items

1. Measure after the single-uC change (11-18): `make test` and the 11-14 cases.
2. Calls of more than about 0.7 s (L about 37,000 at pos 0): the uC waits for the out of a whole kv head. Tokens for pieces of
   the out (as `vision_attn_row`) would move the limit to the launch time. Not built (the engine sends <= 2048).
3. No-gate `finalize_plain` as asm (one reciprocal a row, then products); it must replace the C form in place (PM).
4. Plan by rounds, not by token groups (model): 100 @ 0 about 112 us; 4 kv heads 8 @ 0 about 90 us. 3 header words are free.
5. Range check every 4 passes: about 1 % at long L (model). PM: `attn_mm2` (1292 B), `zero_after` (704 B), `transpose` (992 B).
6. A V^T cache written by `qk_norm_rope` removes the transposer: 4 to 30 % (model). Engine and API change.
7. K / V shared by the 3 columns for L <= 64 at a long pos. Not built.
8. Sizes: HEAD_DIM other than 256 never built; KV_HEADS 1 and 3, 16 q heads a kv head not run.

## 7. Known faults and limits

- LIMITS of L and pos + L (no key limits them):
  1. One launch: about 1.1 to 1.6 s (L 32768 @ 0, 444 ms, ran; L 49152 @ 0, about 1 s, failed).
  2. A uC wait: about 0.36 to 0.4 s for one token. This sequence waits for the out of a whole kv head: calls above about 0.7 s fail.
  3. BD fields (repeat count of a K class, 32-bit offsets, 22-bit strides): far behind 1 and 2.
  4. Memory: q, out L x 8 KiB; K / V cache and scratch 2 x kv_rows x 512 B each.
- OPEN (2026-11-19): NO GATE, LONG CALLS. `config_nogate.toml`: 3 of 5 `make test` runs timed out in 16384 @ 0 or
  16384 @ 16384 (below the limits); 2 of 9 in an A/B; gated package 0 of 9. Not understood. No engine uses no-gate.
- Softmax range: the reference is the largest score of the first key block. A score can jump about 95 log2 units in one
  pass of 128 keys; total growth 530 or 346 log2 units (8 or 4 q heads a kv head). Tested to 173 (`--adv`).
- Sizes: HEAD_DIM 256 only; KV_HEADS 1 to 4 with 4, 8 or 16 q heads a kv head. Ran: 16 / 2, 8 / 2, 16 / 4.
- Buffers: q, gate, out rows rounded up to 8 tokens. kv_rows >= 64 x `key_blocks(pos, L)`. pos is not checked on the device.
  The scratch holds V^T of each kv head for the app capacity (31 MB for 30464 rows).
- A pad core reads q and gate from the dump area of the scratch: values can be NaN or inf; the kernel must not loop on them.
- aiebu prints `Apply_offset_57 has arg index 7 > 6` (7 buffers); the output is right.
- Trace: the aiecc sequence sends a token for each shim S2MM BD. The trace call reads all blocks in each round.

## 8. Engine change list

Done (2026-11-12): the engine calls only `attn_prefill_row::`; `config/attn_prefill.toml` has `HEAD_DIM`, `Q_HEADS`,
`KV_HEADS`, `HAS_GATE` (no `ROW_MAX_KEYS`: the design stops on an unknown key).
1. One app a chunk length L: `metadata(L, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out)`, `rerun = true`.
2. Before each call: `pack_header(hdr, pos, L, key_blocks(pos, L))` and a sync of the header (`HDR_WORDS` int32).
3. Scratch: `scratch_elems(kv_rows / BLK)` bf16. The op writes V^T there; one buffer serves all layers.
4. K / V caches: `kv_rows >= 64 x key_blocks(pos, L)`.

## 9. How to build, test, trace; where the detail is

- `make -C attn_prefill/bf16 package | test | trace | dataflow`. `make test`: 23 cases + the chain `qk_norm_rope -> attn_prefill_row`.
- Test options: `--prefill L@pos[a],..` (`a`: adversarial), `--calls`, `--reps`, `--adv N`, `--adv-top S`, `--rows`,
  `--stress N`, `--blocks-api 1`, `--chain L` (0: no chain).
- `make trace`: 256 @ 1000, column 0, into `build/trace/attn_prefill_row/`.
- `config.toml`: `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `HAS_GATE`. No gate: `make test CONFIG=$PWD/attn_prefill/config_nogate.toml
  OP_BLD=<folder>`; trace with `TRACE_TOML=<abs>/trace_nogate.toml`. Tuned 256 / 16 / 2.
- Leaves: `kernel/asm_row/gen_attn_asm.py` -> `attn_asm.s`; `gen_fin_asm.py` -> `fin_asm.s`.
- PM check before a long build: compile `kernel/attn_prefill_row.cc` alone and add the `.text` sections.
- Detail: [README.md](README.md), `bench_row/`, `../../redesign/attention/REPORT.md` sections 2 and 6,
  `../../redesign/notes_archive_2026-11-12/attn_prefill_NOTES.md`. `vision_attn_row` uses a copy of the leaf file.

---

# attn_prefill_mxint8 — NOTES

Copy of `attn_prefill` (see `../bf16/NOTES.md`) with an MXINT8 K/V cache, MX36 q in and MX36 out
(W2-attn, decision 12 phase 1, 2026-11-25; section W2-attn below). The rounds keep the bf16 math (stream-fed MMAC
leaves, classes, rounds) on bf16 K and V^T that the dequant pass makes.

## Inputs
- K and V: MXINT8 rows. A row = 8 blocks of 33 B (`[E][32 int8]`), value = int8 * 2^(E-133), 264 B a row a head.
  Row address = (head * rows + row) * 264 B. Rows past pos + L are not read for the result (the test fills them with E=255 and random m).
- q and out: MX36 rows `[L8][Q_HEADS * HEAD_DIM / 32][36 B]` (decision 21). gate (HAS_GATE): MX36 rows of
  `gate_stride` (the MX36 qkv of the dqmm; since 2026-11-27, plan step 9 "4c"; before: bf16). header: its own buffer (`hdr`, HDR_WORDS int32, `pack_header`).

## Design (what changed vs attn_prefill)
- The transposer pass is replaced by one dequant pass at the start of a launch, split over all 12 cores (v2, 2026-11-23).
  Column c takes the key blocks c, c + COLS, .. (`cnt` = header word `HDR_IDX_DQ + c`, in units). For each kv head h the
  column reads a K segment and a V segment of `cnt` MX units (shim BDs on `SHIM_K`, lengths from `HDR_IDX_DQE`).
- A unit = BLK = 64 MX rows. The mem tile K path (`kb[2]`, fixed length BLOCK_WORDS = 8192 words) needs 8192 words a
  unit, so each MX unit is read with a 2x overlap (4224 words of data + the next unit). Core `row` keeps unit `row` of
  each group of ROWS units (`read_mx`: its unit to L1, the other units to 576 B of junk in y0).
- Dequant on the core (`dequant`, `deq_k`, `deq_vt`, `stage`): `v128mxint8` pops + identity MMAC
  (`mac_conf(extract_v64mxint8(a,e), v64accfloat{}, 1)`, identity [64][66 B], E 127). K: 64 pops, into bf16
  [32][256] x 2 chunks. V: identity pops, filter_even / filter_odd into V^T d tiles. Keys past `kv_end` are zeroed.
  `deq_k` and `deq_vt` do 2 pops an iteration (one load latency for both; about 2x faster loops, v2).
- Out: O_DONE / O_CONS handshake (O_DONE released once at the start, so no dummy chunk). The scratch gets
  [unit][2 chunks]; the rounds read it as attn_prefill reads K and V^T. A core with no unit in the last group
  (odd KV_HEADS) sends 2 pad chunks (not tested on HW: the test model has an even KV_HEADS).
- Sequence (single uC): the dequant pass of all columns, wait, then the rounds of attn_prefill.

## PM
- Images 14624 B (gate) of 16128 B: 1504 B free. (verified 2026-11-26, build, `llvm-size` of all 12 core.elf)
  Nogate 14496 B (1632 B free; verified 2026-11-26, build only). Before step 4a: 16064 B (gate), 15936 B (nogate).
- Step 4a (2026-11-26): the zero-overhead loop of `attn_pv` (II 64) now uses compact bundles. Only the last
  bundle of the body (at `_lend`) uses the full 32-B form. `gen_attn_asm.py` adds one nop slot (`loop_pad`) to a
  body bundle so that `_lend` stays 32-B aligned. `attn_pv` 5010 -> 3570 B (-1440 B). The schedule is the same:
  same cycles, same output. HW `make test`: the hashes of all 25 cases are identical to the old asm; the times are
  the same (512@0 561.4 -> 561.3, 2048@0 3018.4 -> 3017.4, 4096@0 8875.9 -> 8876.8 us).
  `attn_exp` (2354 B) stays straight line: its rows use different accumulators, so a loop needs a new schedule.
- PM lessons (W2-attn): unsigned `/` and `%` by a power of 2 (signed adds fix-up code); a ternary select in place
  of an if/else store; `zero_after` merged to one AND branch for K and V^T (-128 B). Each saved 32..96 B.

## Test (old: bf16 q / out, 2026-11-23; the current numbers are in section W2-attn)
- CPU reference = bf16 attn_prefill reference on the dequantized K/V (`common/mxint8_ref.hpp`). Each dequantized
  value is exact in bf16. Tolerances as attn_prefill: rel L2 < 5e-3, cos >= 0.99999, all finite.
- 25 cases PASS: rel L2 1.12e-3 .. 2.77e-3, cos >= 0.9999962, nonfinite 0.

## Times (us/call, warm median, 1 cold + N reruns)
Old MX = first copy (transposer replaced by a per-column dequant, 2026-11-18). bf16 = `attn_prefill` (2026-11-18).
| L@pos | old MX | MX v2 | bf16 | v2 - bf16 |
|---|---|---|---|---|
| 1@0 | 63.7 | 58.3 | 42.2 | +16.1 |
| 1@63 | 60.2 | 53.3 | 39.5 | +13.8 |
| 8@1 | 66.1 | 58.5 | 42.0 | +16.5 |
| 64@0 | 77.2 | 70.9 | 54.4 | +16.5 |
| 64@64 | 77.1 | 71.6 | 55.6 | +16.0 |
| 100@63 | 160.2 | 125.1 | 119.9 | +5.2 |
| 256@0 | 197.4 | 174.9 | 170.6 | +4.3 |
| 512@0 | 401.2 | 352.4 | 359.5 | -7.1 |
| 1@1984 | 247.4 | 176.3 | 135.4 | +40.9 |
| 64@1984 | 319.2 | 262.3 | 225.9 | +36.4 |
| 100@1000 | 413.8 | 292.8 | 300.5 | -7.7 |
| 256@1000 | 529.3 | 405.6 | 450.9 | -45.3 |
| 1024@0 | 882.8 | 803.2 | 813.9 | -10.7 |
| 1024@1000 | 1719.9 | 1528.2 | 1570.0 | -41.8 |
| 2048@0 | 2476.1 | 2300.3 | 2304.4 | -4.1 |
| 64@2048 | 344.8 | 287.5 | 236.7 | +50.8 |
| 256@4000 | 1494.0 | 1056.3 | 1153.6 | -97.3 |
| 64@4000 | 765.2 | 626.6 | 570.5 | +56.1 |
| 4096@0 | 7925.6 | 7522.0 | 7606.1 | -84.1 |
| 8192@0 | 28626.4 | 27988.1 | 28107.3 | -119.2 |
| 16384@0 | 106520.0 | 104516.5 | 105285.1 | -768.6 |
| 16384@16384 | 279879.8 | 275640.8 | 277034.1 | -1393.3 |
| 8192@24576 | 161302.5 | 157420.7 | 158409.5 | -988.8 |

## Bound
- MX v2 is at or below bf16 from L >= 256 (and at L = 100@1000). It is slower at short L: +14..17 us at 4 key
  blocks, +36..56 us at 32..64 key blocks with L <= 64.
- The dequant pass is data-movement bound. A build with the dequant compute removed (wrong output, HW 2026-11-23):
  1@0 50.9, 1@1984 166.0, 64@1984 238.4 us (v1 with compute: 59.9, 178.7, 247.6). The movement alone at 1@1984 is
  above bf16 (135.5). Compute adds about 7..12 us, not hidden at short L (one group, nothing to overlap).
- DDR per group: 32 KB bf16 written a core + 32 KB MX read a unit (2x overlap) = about 768 KB over 3 columns,
  about 7.1 us at 108 GB/s. The bf16 transposer moves about half of this.

## Open items
- Remove the 2x MX overlap read: the uC rewrites the mem tile K S2MM / MM2S BDs (length 4224, linear) for the
  dequant pass and restores them after. Estimate: -15..20 us at 1@1984. Risky (BD restore, locks).
- Dequant straight into the round images (no scratch write + reread) would remove most of the DDR traffic.
- PM: 1504 B free (step 4a). More: compact bundles in the other straight-line leaves (`attn_exp`, `attn_mm`).
- Odd KV_HEADS (pad chunks) and HAS_GATE = 0 are not tested on HW. No chain test with an MX cache writer.
- MX x MX QK / PV: not built. Feasibility, measured steps, design and the remaining steps: section MX QK / PV.

## MX QK / PV (Agent C, 2026-11-24): feasibility and measured steps

Result: the MX QK / PV path is NOT built. The blocker is core L1 (128 KiB), not PM and not the MMAC rate.
The op code is the v2 code above (test PASS 25/25, 2026-11-23).

### Measured steps (HW, one core, bench <work>/r2/mxint8/opt/Cw/bench, bit-exact vs common/mxint8_ref)
| step | what | cycles | check |
|---|---|---:|---|
| S1 | MX tile 64 x 64 x 256 (dqmm `mx_leaf`, x33 A, W36 staged B, acc fp32 in L1 loaded and stored) | 563 | exact |
| S1 | the same, 2 chunks (512 K) | 762 (+199 a chunk) | exact |
| S2 | P bf16 [64][64] -> MX 36-B A form [row][72] (C, `fifo_st_push_conv_v64mxint8_ebs32`, 4 rows unrolled) | 269 | exact (pack36 of quantize) |
- Method: wall time of REPS 1 vs REPS 201 / 1001 in one launch (median of 4), 1.2 GHz. Scripts `run_leaf3.py`, `run_pconv.py`.
- An A operand in the 36-B form pops as `v128mxint8_ebs8_unaligned` (144 B = 2 rows) (dqmm bench `leaf2.cc`, C form).
  So P and V^T need no 36 -> 33 B repack: the conv store output feeds the MMAC.

### Cycle model of one key block (64 q rows x 64 keys), long L
| part | bf16 now (trace 11-12) | MX (from S1, S2) |
|---|---:|---:|
| QK | about 600 (`attn_mm`, 8 steps, stream-fed) | about 290 (one chunk, acc not stored) |
| bias step + exp2 + l (`attn_exp` 263, `attn_l` 125) | 388 | 388 |
| C glue (calls, mask, range check) | about 390 + 140 | about 530 |
| P -> MX | 0 | 269 (C) / about 100 (asm, estimate) |
| PV (4 d tiles) | 1358 | 4 x 563 / 4 = 563 with PASS 4 (one chunk = 256 keys); about 920 with PASS 2 |
| sum | 2734 | about 1870 - 2040 (PASS 4): 1.34 - 1.46x |

### Why it does not fit now (L1 of a core, sizes from routed.mlir, KiB)
- Now: q bf16 32, y 4 x 16 = 64, P 16, img 4, xb 4, ol + hdr 0.6, stack 3: 123.6 of 128 KiB.
- MX QK needs K staged from L1: `mxi_za` loads only from memory (ISA rule-1335, `vldb mxi_za`); no stream path.
  K block in W36 form [step 4][key 64][72] = 18 KiB.
- MX PV needs V^T and P in L1. The PV gain needs many keys a y load + store (S1: about 360 cycles of fixed cost a
  64 x 64 tile). PASS 4 (one 256-key chunk): V^T 18 KiB a d tile, P MX 18 KiB.
- PASS 4, q MX 36-B (18 KiB), no bf16 P, one K buffer, two V^T tile buffers: 18 + 64 + 18 + 36 + 18 + 8.6 + 3 =
  about 166 KiB. Over by 38 KiB. PASS 1 fits nearly (about 133 KiB) but then PV pays the y round trip a block: no gain.
- ROWS_Q 32 fits (about 111 KiB), but each core then reads K / V for 32 q rows: the DDR bytes a q row are those of
  bf16 today. At 16384@0 the op reads about 8.4 GB in 104 ms (80 GB/s); 1.4x needs about 112 GB/s of the 137 GB/s
  read ceiling (aie4-facts.md). Possible, no margin.
- PV only (QK bf16, PASS 2, one V^T buffer of 9 KiB): about 134 KiB, and V^T needs a core S2MM (both are in use:
  q, gate) or a core copy from the stream (144 cycles a tile, not hidden). Gain about 150 cycles a block (5 %).

### PM (not the blocker)
- `.text` now (llvm-nm of kernel/attn_prefill_mx.o): attn_pv + attn_mm 5010, attn_prefill_mx_core 2656, attn_exp 2122,
  dequant 1184, rescale 768, zero_after 704, deq_vt 608, row_bias 480, attn_l 420, deq_k 416, read_mx 352,
  attn_fin_asm 276, attn_hdr 206, mask_image 192, stage 160. Image 16064 B (64 B free).
- MX path: remove attn_pv / attn_mm (5010), add one MX leaf for QK and PV (dqmm `mx_leaf` 4360 B; an attention leaf
  with no acc load for QK is smaller). deq_k / deq_vt become the conv stores of the prep pass. About PM neutral.

### Ways forward (each needs a lead / user decision; remaining steps in order)
A. MX QK only, ROWS_Q 64 (about 1.1x at long L; fits L1 at about 127.6 KiB with one K buffer):
   1. Contract: q from `qk_norm_rope_mxint8` in the 36-B MX form [step][row][72] of a core block. A q core makes it
      with a conv store to L1 + core MM2S (no stream puts, so not the put bound of the 11-24 MX q test).
   2. Prep pass (replaces the dequant pass for K): K -> W36 [block][step][key][72] in the DDR scratch (identity MMAC,
      then conv store). Lossless for a HW-quantized cache (max |m| >= 64 keeps E). V^T stays bf16 (as now).
   3. K blocks by core S2MM into one 18 KiB L1 buffer (K(b+1) lands during exp(b)). q and K share one S2MM channel
      (the mem tile sends q, then the K blocks of the round, on one route).
   4. MX QK leaf (no acc load / store), then the bias step (bf16 MMAC config) and `attn_exp` as now. QK about
      600 -> 290 cycles a block (S1 model): -310 of 2734.
   5. Test: bit-exact S (mx_matmul) by a debug dump of one block; op level as now; quality vs bf16 reported.
B. MX QK + PV, ROWS_Q 32 (model 1.34-1.46x on the key block, DDR near its ceiling at long L): a new program
   (all of design.py, sequence, tables, leaves for 32 rows). P -> MX in the exp leaf (agent I), V^T requant along
   keys in the prep pass (MX error, accepted), MX PV leaf with one 256-key chunk a y round trip.
- PM is about neutral for A and B (MX leaf in, `attn_mm` / `attn_pv` out). 64 B free now: build A or B as a swap.

## Softmax for agent I (2026-11-24, from kernel/asm_row/gen_attn_asm.py and the 11-12 trace)
- Per key block: `attn_exp` (asm, 263 cycles, 2122 B PM, straight line, no loop): 32 `vldb za` of the bias image,
  64 MMACs (bias step: row bias + causal mask), then 128 half rows: `vmul.f` (c acc) -> `vexp2.bf16` (+7) -> `vst` (+2),
  one half row a cycle (v slot bound: 128). The exp part starts after the last MMAC + ACC_GAP 7.
- `attn_l` (asm, 125 cycles, 420 B): l += P x ones (2 MMACs on the P images).
- C around it, per block (about 390 cycles in the QK + exp + l part): `mask_image` (192 B, a block with a partial
  mask), `zero_after` (704 B, the last block), call / branch overhead. Per pass: `rescale` (768 B, about 45 cycles
  when no row is over L_LIMIT). Per round: `row_bias` (480 B).
- Gains in sight: overlap the exp of row r with the bias MMACs of rows > r (about -80 cycles), fold `zero_after` /
  `mask_image` into the bias image (they are lane masks), and do the range check in the exp leaf. PM free: 64 B, so
  a new leaf must replace C code of the same size.

## Softmax asm, agent I (2026-11-24, HW runs, logs in <work>/r2/mxint8/opt/I)

Changes (math untouched; all 25 test outputs bit-identical to the base, FNV hash per case):
- `attn_exp` and `attn_l` merged into one asm leaf `attn_exp(P, xb, img, P1, c, ones_l)`. The l row sums use
  MMACs on the P images inside the exp schedule (`L_MMAC_ROW = 36`), and a short tail does vlda/vadd.f/vst of l.
  The C call of `attn_l` and the zero glue before it are gone. Accumulator ring of 2 (`mmac_step` ring param).
- `attn_prefill_mx.cc`: after `deq_k`, K rows at or above the valid key count are zeroed. Keys >= kv_end then give
  a finite score; the mask sets their P to 0 (no NaN from stale L1 in the l MMACs).
- `EXP_LAG = 40`: the exp read of a row starts 40 cycles after its bias MMAC (row r at T+6+r). Measured rule:
  30 and 37 give wrong rows, 35 gives NaN, 40 is bit-exact. Reason not known (MMAC throughput or bank effect).
- vexp2 outputs must not use the MMAC x ring (x4..x7 for XE): an alias gave wrong data.
- `ST_LD = 4` (was 8): vst -> vldb of the same L1 line. 8, 4 and 2 give the same hashes; 4 is kept for margin.
- Test only: `host/test_attn_prefill_mx.cpp` prints `hash %016llx` (FNV-1a of the output) per case.

Cycles per key block (softmax part): before attn_exp + C glue + attn_l (about 390 cyc incl. calls);
after one call of 280 bundles. Calibration: +30 nop bundles in attn_exp = +1115 us at 16384@0 (37 us/cyc/block);
removing attn_exp costs 14640 us less -> the call costs about 395 cyc/block in the runtime. So about 110 cyc/block
are stalls or call overhead not in the bundle count (no trace host for this op; open).
Net gain measured: about -70 cyc/block (2580 us at 16384@0).

Times (us/call, default test calls; bf16 = attn_prefill):
| case | before | after | bf16 | after vs bf16 |
|---|---|---|---|---|
| 1024@0 | 781.0 | 770.2 | 813.9 | 1.057x |
| 4096@0 | 7486.7 | 7324.1 | 7606 | 1.039x |
| 16384@0 | 104367.0 | 101719.1 | 105285 | 1.035x |
| 16384@16384 | 275441.7 | 268030.9 | - | - |
PM: largest image 16064 -> 16032 B (96 B free in the bank).

Tried, not kept: l check inline before rescale (same hashes, no gain, +32 B PM).
Probe: no rescale = -1.9 % at 16384@0 (rescale events are real cost; a fast path must stay bit-exact).
Open: the 1.1x target is not reached. Softmax is about 14 % of the time at 16384@0; the 110 unexplained
cyc/block and the QK/PV part are the bigger levers.

## W2-attn (2026-11-25): decision 12 phase 1 (MX q in, MX o out)
Decision 12 (user, 2026-11-25): MX Q K^T with K as stored, fp32 S / softmax / m / l / O, bf16 P, V dequantized to
bf16 in L1 overlapped with the matmuls, bf16 P V, MX o out. Done here: MX36 q in (the core makes bf16 q), MX36 o out,
padded scratch. NOT done: MX QK and the V dequant in L1 (blocker below).
- Dequant layout SHARE = PIECES / 2 cores a unit: core `row` makes unit row / SHARE, pieces 2 (row % SHARE) and + 1.
  Reason: MT_MM2S_O sends 2 out chunks of each core in turn, so a unit must come from SHARE cores in that order.
- Scratch: a block is SBLOCK_WORDS (PIECES pieces, OUT_CHUNK_WORDS apart, as the cores send them); a dump area of
  DUMP_BLOCKS takes the pad items (`scratch_elems`).
- K BD of the rounds: sizes {rounds, blocks, 1, PIECES, PIECE_WORDS}, strides {0, SBLOCK, 0, OUT_CHUNK, 1} (the
  pieces are OUT_CHUNK_WORDS apart, not contiguous).
- Test (verified 2026-11-25, HW run, `make test`): gate 25 cases + chain PASS, cos 0.99995, relL2 about 9-10e-3
  (MX tolerance cos >= 0.999, relL2 <= 3e-2). Nogate (`config_nogate.toml`, build_nogate): 25 cases PASS.
- Trace build: `make trace` (trace.toml, buffer 7) and `make trace CONFIG=<abs>/config_nogate.toml
  TRACE_TOML=<abs>/trace_nogate.toml OP_BLD=<abs>` (buffer 6). Host `host/trace_attn_prefill_mxint8.cpp`.
  Trace L 256 pos 1000 (verified 2026-11-25, HW run): gate launch 820.6 us, cos 0.99995, relL2 9.9e-3;
  nogate launch 790.3 us, cos 0.99996, relL2 8.5e-3. Core 0,2 issue 92 %.

Times (us/call, warm median; gate / nogate):
| L@pos | gate | nogate |
|---|---|---|
| 1@0 | 78.6 | 77.3 |
| 64@0 | 122.9 | 126.5 |
| 256@0 | 274.0 | 278.8 |
| 1024@0 | 1168.8 | 1117.6 |
| 1024@1000 | 1897 | 1866.9 |
| 2048@0 | 3031 | 2974.4 |
| 4096@0 | 8860 | 8756.2 |
| 8192@0 | 30116 | 30012.8 |
| 16384@0 | 107955 | 107490.5 |
| 16384@16384 | 274388 | 273437.6 |
| chain (gate) | 262.4 | - |

Blocker (reported, not solved): L1 of a core at ROWS_Q 64: q MX 18 + y 64 + P 16 + img/xb 8 + stack 3 = 110 KiB;
+ one MX K block (16.5 KiB, `vldb mxi_za` loads only from L1) = about 126 of 128 KiB. No room for the MX V block and
the bf16 V^T tile of the V dequant in L1.
ROWS_Q 32 frees L1 but needs a rewrite of all asm leaves (attn_asm, fin_asm, exp). This needs a lead / user decision.

## 4c (2026-11-27): MX36 gate input

- The gate rows come from the MX36 qkv (`dqmm_mxint8` x36 output); the kernel decodes them to bf16 (identity MX
  MMAC). Rule: a bf16 MMAC overwrites the MX staging matrix, so the kernel restages the identity before each MX
  decode that follows bf16 MMACs. The identity is made with vector zero stores.
- Test (verified 2026-11-27, HW run): 26 cases PASS. PM 14944 B. Chain with `qk_norm_rope_mxint8` (MX36 qkv in)
  at L64: cos 0.9999498, 252 us.
- Engine A/B (ED synth, attention layer): L512 2.084 vs 2.076 ms, L2048 8.22 vs 8.25 ms. Neutral; KEEP.

## 2026-04-19: Native MX33 QK + V-only scratch (`attn_prefill_mx` + `attn_prefill_mx_s`)

- `DESIGN=mxint8` packages two programs selected by `use_short(L) = (L <= 32)` (verified 2026-04-19, HW run):
  - `attn_prefill_mx_s` (`L <= 32`, 15648 B PM, 480 B free): 1-phase direct MX33 K and V streaming; avoids Phase-1 launch overhead at short L.
  - `attn_prefill_mx` (`L > 32`, 15712 B PM, 416 B free): Phase 1 dequantizes and transposes MX33 V once across all 12 cores (`deq_vt_half`) into bf16 V^T in DDR `scratch` while K stays MX33 in DDR (`scratch` cut by 2x). Phase 2 streams MX33 K (`K_CLASSES = 12`, 4-block mem-tile ring, L1 half-block ping-pong via `CT_S2MM_KV`) into `qk_mx_half` and streams bf16 V^T into `pv_bf16_pass`.
- Dual-AXI shim split on both programs: `SHIM_K = 0, SHIM_Q = 1` on AXI 0 (BDs 0..15) and `SHIM_V = 2, SHIM_G = 3, SHIM_OUT = 1` on AXI 1 (BDs 16..31).
- Sequence (`host/attn_prefill_mxint8_seq.hpp`, `host/attn_prefill_seq.hpp`): uses `std_ops::BdBatch` (`DES_SYNC` chains on uC 0). In `prefill_v`, Phase 1 launches V_IN / VT_OUT first and pre-pushes Q / gate (+ pre-writes OUT BDs) behind Phase-1 compute; for `L <= 768` (`max_classes <= 4`), heads 0 and 1 run back-to-back with no intermediate `npu_dma_wait` (within the 16-deep AIE4 DMA task queue, KB §3.4.5.5 pp. 117-118); for `768 < L <= 1152` (`max_classes <= 6`), head 1's Q and K BDs are pre-pushed before head 0's wait.
- Verified AIE4 (`npu3`) asm rules (`kernel/asm_mx/gen_attn_asm.py`, `gen_attn_asm_s.py`):
  - `pv_bf16_pass` takes `zero_init` in `r0`: on `b0 == 0` it skips the early `vlda cm` loads and zero-starts step 0 (`mova r9, #0` at `t = 70` / `134` keeps the ZOL-equivalent `jnz` body identical), removing the C `zero_vec32(y[t])` loop.
  - `deq_mx_gate_asm` (316 B): MX36 (`ebs8` 144 B pop) decode via staged identity `eye` requires per-pop FIFO reset (`movx r24, #0`, `vldb.fill`, `vlda.pop.ebs8.2d`) and explicitly zeroed `dma0` (`mmac.f ..., #777`).
  - `quant_out_asm` (204 B): `vlda.conv.fp32.bf16` lands at `+7` (clobbers `[+5, +7)`); `vst.push.288.conv.mxint8.fp32` (`crf2bconvebs = 2`) reads its source register up to `+6` cycles after issue and needs 6 nops before `vst.flush`.
  - Scalar `add r, r, #-1` -> `jnz r, #label` needs >= 4 cycles (`R - 10` before `jnz` at `R - 6`). A loop label at offset 0 of a symbol triggers false recursion in `aiecc` stack-size analysis; place one `nop` before the loop label.

## 2026-12-01: Full native MX33 (`q`, `gate`, `k`, `v`, `out`), MS0 stream out, and `bf16` AXI/L1 tuning

- `DESIGN=mxint8` (`attn_prefill_mx` + `attn_prefill_mx_s`): migrated `q`, `gate`, and `out` from MX36 to native 33 B MX33 (`[E][32 int8]`, `QM_ROW_WORDS = 66`, `OUT_CHUNK_WORDS = 2112`, `SBLOCK_WORDS = 8448`; `gate_stride % 128 == 0`).
  - Replaced `CT_MM2S_OUT` + `LOCK_O_CONS`/`LOCK_O_DONE` with direct Core `MS0` streaming (`put_out_mx33_asm` using `vmov.conv.mxint8.fp32 ms` at `II = 2.0` cyc/32-lane block, 166 B; `put_vt_chunk_asm` for Phase-1 `V^T`).
  - Replaced `qk_mx_half` x2 with single-call overlapped 2-trip `qk_mx64` (stages `q1..q3` on `vldb.pop` during `u=0,1` MMACs) after `repack_q_mx33`; `deq_mx_gate_asm` decodes 64 contiguous 132 B `ebs32` pops in place inside `P` (`P_WORDS = 4160`).
  - PM: `attn_prefill_mx` 16032 B (96 B free; nogate 15712 B, 416 B free), `attn_prefill_mx_s` 15936 B (192 B free; nogate 15456 B, 672 B free) (verified 2026-12-01, HW build).
  - Verified HW rules: (1) all `j`/`jz`/`jnz` local branch targets must be `.p2align 5` (32-B aligned; enforced in `gen_attn_asm*.py`); (2) `movx r, #imm` -> `add r, r, #-1` needs >= 2 cycles; (3) `attn_fin_asm` pre-decrements `y[t]` by `-1024 B` and over-reads `+256 B` in its ZOL epilogue, so `y[3]` must end <= `0x1FC00` (placed at `0x07C00..0x17C00` in `mx`, `0x08000..0x18000` in `bf16`).
  - HW test (25 standalone cases `1@0 .. 16384@16384` + `8192@24576`, verified 2026-12-01): 25/25 PASS (`cos >= 0.9999505`, `rel L2 <= 1.00e-2`). Warm medians: `1@0` 63.6 us, `1@63` 57.4 us, `64@0` 106.6 us, `256@0` 309.2 us, `512@0` 632.9 us, `1024@0` 1347.6 us, `2048@0` 3471.0 us, `4096@0` 9610.8 us, `8192@0` 31.45 ms, `16384@16384` 295.0 ms.
- `DESIGN=bf16` (`attn_prefill_row`): split `SHIM_K = 0, SHIM_Q = 1` (AXI 0) vs `SHIM_V = 2, SHIM_G = 3, SHIM_OUT = 1` (AXI 1), raised `K_CLASSES` `6 -> 7`, placed `P` (Bank 0), `y[0..3]` (Banks 1-2), `q` (Bank 3) without Core L1 bank conflicts, and batched Phase-2 BD setup behind Phase-1 `V -> V^T`. PM 15840 B (288 B free). 23 cases + chain PASS (`1@0` 40.3 us, `1@63` 37.9 us, `1024@0` 793.2 us, `4096@0` 7644.0 us, `8192@24576` 157.8 ms) (verified 2026-12-01, HW run).
