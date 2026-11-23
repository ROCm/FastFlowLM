# attn_prefill: notes

> STATE 2026-11-20 (verified 2026-11-23, git + code grep): 1 program, `attn_prefill_row`. Since 11-18 (`b3be78ff9`) the
> sequence runs on uC 0 only (single-uC rule, user); the columns go in phases. In the same commit: the gate finalize is the
> asm leaf `attn_fin_asm` (11-17) and PV loads / stores y inside the MMAC leaf `attn_pv` (ATTN2 try 4). 11-20 (`d047dcea6`):
> no delegating `metadata` constructors (clang / MSVC with `HAS_GATE`). NOT measured after the single-uC change.
> Last speed: 2048 @ 0 2306.8, 2048 @ 2048 5177.6 us (try 4); `make test` 11-17: 1 @ 0 39.6, 256 @ 1000 434.4, 1024 @ 0 812.4 us.
> Core bound (18 to 33 % of model). A launch above about 1 s can time out. Overview: [../HANDOVER.md](../HANDOVER.md).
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
| `attn_prefill_row` | each L, each pos + L <= kv_rows (tested to 32768 keys), 1 to 4 kv heads | 64 q rows a core; stream-fed MMAC asm leaves with a 64 x 64 tile in the accumulators; softmax from the accumulators with a row rescale; a transposer phase writes V^T to a DDR scratch; key count in a header block, the uC copies BD lengths from it; BD rings, `rerun` | main |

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

## 3. Speed today

Final benchmark 2026-11-14 (1 cold + 100 reruns, median of 5 runs, median of 3 rounds; `../BENCHMARK_2026-11-14.md`).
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
- Numerics: rel L2 1.1e-3 to 2.65e-3, cosine >= 0.9999965 for 1 to 30464 keys. bf16 out alone: 1.65e-3. The excess is the
  bf16 P (vector operand of the PV MMAC); it does not grow with the keys.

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

- `make -C attn_prefill package | test | trace | dataflow`. `make test`: 23 cases + the chain `qk_norm_rope -> attn_prefill_row`.
- Test options: `--prefill L@pos[a],..` (`a`: adversarial), `--calls`, `--reps`, `--adv N`, `--adv-top S`, `--rows`,
  `--stress N`, `--blocks-api 1`, `--chain L` (0: no chain).
- `make trace`: 256 @ 1000, column 0, into `build/trace/attn_prefill_row/`.
- `config.toml`: `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `HAS_GATE`. No gate: `make test CONFIG=$PWD/attn_prefill/config_nogate.toml
  OP_BLD=<folder>`; trace with `TRACE_TOML=<abs>/trace_nogate.toml`. Tuned 256 / 16 / 2.
- Leaves: `kernel/asm_row/gen_attn_asm.py` -> `attn_asm.s`; `gen_fin_asm.py` -> `fin_asm.s`.
- PM check before a long build: compile `kernel/attn_prefill_row.cc` alone and add the `.text` sections.
- Detail: [README.md](README.md), `bench_row/`, `../redesign/attention/REPORT.md` sections 2 and 6,
  `../redesign/notes_archive_2026-11-12/attn_prefill_NOTES.md`. `vision_attn_row` uses a copy of the leaf file.
