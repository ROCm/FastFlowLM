# gdn_prefill: notes

> STATE 2026-11-18 (from git, verified 2026-11-23): 1 program, `gdn_prefill`. Runtime sequence on uC 0 only (single-uC rule,
> user 2026-11-18, commit `b3be78ff9`; the per-column uC split of 2026-11-14 is gone). The kernel loop and MMAC changes of
> 2026-11-17 are in the code (committed with `b3be78ff9`). `GROUP` = V_HEADS / QK_HEADS is 1 or 2 (`a60715ed1`, 11-17).
> A run-time valid row count V (word `ABW_VALID` of ab_w) since 11-18 (`3c9ed0bd4`). Last speed measured (11-17, A/B):
> L 1 65, L 32 91, L 256 554, L 2048 4145, L 8192 16527 us. NOT measured after the single-uC change. Overview: [../../HANDOVER.md](../../HANDOVER.md).
> Full text before 2026-11-23: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).

gdn_prefill runs the gated delta rule over L tokens (prefill) for the v heads of a linear-attention layer, on 12 cores.
For each token and head: u = b v - b d S^T k; S = d S + k u^T; o = S^T q. The state S is [V_HEADS][128][128] fp32 (2 MiB at 32).
A unit is 64 state columns of one v head (32 KB). At 32 v heads there are 64 units; the columns take 6 / 5 / 5 rounds of 4 units.
ONE program serves every L >= 1 (chunks of 32 tokens, the matrix products on the MMAC). L has no limit of its own: a call of
more than 4064 tokens runs in passes. Tested up to L 16384. The token-serial program was removed on 2026-11-12 (user, U4).

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `gdn_prefill/gdn_prefill` | every L >= 1; Qwen3.6 (GROUP 2) and Qwen3.5 2B / 4B (GROUP 1 / 2) | chunks of 32 tokens; X, P, Gram and the state update on the MMAC; substitution on the fp32 vector MAC; passes of 4064 tokens | main |

Entry point: `gdn_prefill::metadata(L, ab_row, qkv, ab, ab_w, S, o)` in `host/gdn_prefill_seq.hpp`. No `MIN_L`.
- Valid rows (11-18): word `ABW_VALID` (D + 2) of head 0's ab_w record holds V (0: all L). Rows V .. L - 1 give o rows of
  zeros; o rows < V and S are the bits of a call of V tokens. Test cases `LvV` (for example `2048v1949`).
- Program memory: 15680 B of 16128 B on 2026-11-17 (448 B free). The core image files grew 15852 -> 16140 B with the
  valid-row change (11-18, git stat). `make package` checks the PM.

## 2. Progress log

Numbers are for L 2048 unless a row says something else: us a call, us a token, cycles a unit-token (= us a token x 200).
Rows before 11-12 name `gdn_prefill` = token-serial, `gdn_prefill_chunk` = the chunked form (now `gdn_prefill`).

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 10-29 | old chess build | token-serial kernel | 4.8 us a token (README) | - |
| 11-10 | baseline | Peano build of the same C code | 16088 us; 7.86 us a token; 1589 cycles (trace) | - |
| 11-10 | asm state row loop (`gdn_half_step`, `gdn_half_dot`, fused `gdn_step` at II 6) | kernel | 16088 -> 11116 us (5.43 us a token) | at the vector MAC slot bound |
| 11-10 | `scale_slot`, ab loop over 16 tokens, inline `token_step_scaled` | kernel | 11116 -> 10689 us; L 1 53.8 -> 48.3 | less C work a token |
| 11-11 | chunked kernel, hybrid | new program `gdn_prefill_chunk`: X, P, Gram on the MMAC; fp32 asm update | 10691 -> 9636 us; 1044 -> 941 cycles | 1.11x only |
| 11-11 | state update on the MMAC | kernel: U' in 3 bf16 pieces | 9636 -> 7005 us; 3.42 us a token | the fp32 update is gone |
| 11-12 | gates and staging | kernel: vector `gates`; next matrix staged under the MMACs | 7002 -> 6686 us; 3.27 us a token | -4.5 % |
| 11-12 | no limit on L (user rule) | `sequence()` cuts a call into passes of `PASS_ROWS` = 4064 tokens; S goes through DDR between passes | L 4095 .. 16384 PASS; 3.26 us a token at L 16384 (5 passes) | a pass is a launch |
| 11-12 | U4: token-serial program removed (user) | chunk program is THE program | L 1 48.8 -> 89.4 us (user accepts up to 41 us loss there); L 16 113.2 -> 105.6 | an old design does not stay for a small gain |
| 11-14 | per-column uC split | `seq.uc(per_column)`; tokens of shim c to column c | L 1 89.7 -> 83.3; L 64 239.6 -> 234.1; L 2048 no change | GUESS: 3 uCs issue the BDs at the same time. Replaced 11-18 |
| 11-14 | final benchmark after `fill_idle` | no code change | L 1 82.9 -> 84.6; L 2048 6690 -> 6689 | no change |
| 11-17 | Peano pipelines the per-token / per-row C loops | `substitute`, `make_pieces`, `u_pieces`, `coef_rows`, `init_yo`, `inv_norms`, `ingest`: walking pointers, trips padded to `max(n, SUB_MIN)` + `min_iteration_count(SUB_MIN)`; bundles a token 32-36 -> 17-20 | L 2048 6686 -> 5021 (-24.9 %, A/B 3 rounds); L 1 84.6 -> 78.5; L 256 867 -> 655 | the loops were not pipelined |
| 11-17 | MMAC transposes and state pieces | one noinline `transpose`, staged under the MMACs; even/odd v layout (1 store a MMAC); `scale_half` restrict | L 2048 5021 -> 4145 (-17.4 %); L 8192 20035 -> 16527; L 256 654 -> 554; L 32 105 -> 91; L 1 79 -> 65 (2 A/B rounds). Bit-exact at L 1, 32, 256 | the transposes were store-bound and the one-hot vecs spilled |
| 11-17 | GROUP 1 or 2 (`a60715ed1`) | a round is 2 v heads and 2 / GROUP q, k heads; at GROUP 1 the 2 out slots move to L1 bank 1; GROUP 2 build byte-identical | Qwen3.5 prefill of 483 tokens: 2B 2250 -> 2479, 4B 990 -> 1120 tok/s (was `gdn_prefill_group`) | one op for both head ratios |
| 11-18 | FIX: single uC (user rule, `b3be78ff9`) | sequence on uC 0, no `seq.uc()` | not measured | a per-column sequence hangs at random |
| 11-18 | valid rows V (`3c9ed0bd4`) | run-time word `ABW_VALID`; engine pads the last chunk | not measured | the engine can pad the last chunk (commit title) |

- Why the chunk form is faster: the MMAC does 2048 MACs a cycle, the fp32 vector MAC 32. The old form needs 768 vector cycles
  a unit-token (3 x 128 x 64 MACs); it ran at 1083.
- The chunk program is not bit-exact to the token-serial program (other operation order). The user accepts this (2026-11-11).

## 3. Speed today

Latest (11-17, A/B, 1 cold + 100 reruns, 20 above L 2048; before the single-uC change): L 1 65, L 32 91, L 256 554,
L 2048 4145 us (2.02 us a token), L 8192 16527 us. Final benchmark 2026-11-14 (before the 11-17 kernel; method in
`../../BENCHMARK_2026-11-14.md`; model `max(44, 5 + 0.427 L)` us):

| case | rerun us | min | % of model |
|---|---:|---:|---:|
| L 1 | 84.6 | 83.3 | 52 |
| L 8 | 91.5 | 91.3 | 48 |
| L 64 | 235.2 | 234.6 | 19 |
| L 256 | 867.0 | 862.9 | 13 |
| L 1024 | 3358 | 3358 | 13 |
| L 2048 | 6689 | 6687 | 13 |
| L 4096 | 13383 | 13361 | 13 |

- A chunk start costs about 70 us (2026-11-12). A token in a chunk costs about 1.2 us. So L 33 pays one more chunk than L 32.
- The pass loop is not visible: L 4096 = 2 x L 2048 - 7 us. The 4 MB of state traffic a pass is inside the noise.
- Numerics against the fp64 recurrence (o rounded to bf16), cosine 1.0000000 in every case, gate rel L2 <= 1e-3:
  o 2.9e-5 .. 1.3e-4, S 1e-7 .. 2.6e-5 for L 1 .. 16384; slow gates o 1.6e-4 .. 1.9e-4. The error does NOT grow with L.
  The state is checked after the last pass. Full table: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 3.

## 4. What limits the speed now

- The core, in C loops. Not the MMAC slot (model: 39 MMAC cycles a unit-token) and not the DDR (0.25 us a token, model).
- Trace of the 11-17 MMAC change (24 chunk-units a core): 12.9k cycles a chunk-unit. In cycles a chunk-unit:
  `substitute` 3141 (9.1 a 2 j, V slot bound 8), `mmac_rows` 1524 (83 a matrix, bound 64), `transpose` 1457 (83 a block,
  bound 64: all loads in slot B), `make_pieces` 1088 (7.8 a row, bound 6), `upd_rows` 1055 (64 vlda + 64 vst around the
  MMACs), `ingest` 784, `init_yo` 675 (20.7 a token, bound 10), `coef_rows` 573 (17.3 a row, bound 5: e chain), `u_pieces` 511.
  (verified 2026-11-17, `make trace`, funcs.txt and summary.txt)
- Peano pipelining rules (11-17): a ZOL with `min_iteration_count(SUB_MIN)` and the trip count padded to `max(n, SUB_MIN)`
  (padded tokens stay in the T block; their rows are null or overwritten); walking pointers; one restrict pointer a stream
  (x and p derived from one restrict `xp` block the pipeliner); all loads before the stores.
- Program memory: 448 B free on 2026-11-17; the valid-row change of 11-18 added code (PM not recorded). A change must not grow the code much.
- Balance: the 6-round column sets the time (6 units a core; 5.33 is balanced: 12.5 %).
- Small L (L < 16): the first chunk costs about 70 us on top of the launch (2026-11-12 numbers).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Asm substitution leaves, fixed trip count (11-12) | 7002 -> 6970 us (-0.5 %); PM 16028 B | keep the trip count (`lc`) |
| `aie::exp2<float>` for the gates (11-10) | FAIL: o rel L2 5.2e-1 at L 2048 | accurate to bf20 only; keep `exp2_c` where 1 / decay is used |
| Fused `gdn_step`, store at t + 10 (11-10) | o right, state wrong (S rel 0.85) | `vldb` data shows 4 cycles after issue |
| Row store 1 cycle before a load of the same bank | 4 cycles a row, not 3 | a store 2 or more cycles before the next load of that bank |
| C row loop: walking pointers, postpipeliner limit 16 | 10 cycles a row | 4 acc + 2 x + 2 rows need all 8 vector registers: hand asm |
| One loop over block x 2 matrices (block = i >> 1) | wrong results (o cosine 0.61); cause not isolated | a static nest with one matrix a trip |
| `#pragma unroll` of 64 `mac_conf` over `acc[64]` | accumulators on the stack: 9 cycles a MMAC | two groups of 32 stay in registers |
| A body with two matrices a trip (`template <2>`) | 15.5 KB of text | one plain function, called 3 times |
| The state scale by G_C in `upd_rows` | text 15276 -> 16268 B: over the PM limit | check the PM size before a HW run |
| asmgen: restore of p6 / p7 before the last stores | hang | set `k.end_extra` when the last stores use p6 or p7 |

## 6. Open items

1. Measure all L after the single-uC change and the valid-row change (11-18). The 11-14 uC split gained 5.5-6.4 us at L <= 64.
2. `substitute` as an asm leaf with the trip count in `lc` (model: about -11 %). Blocked by PM.
3. Transpose loads in slot A (83 -> 64 a block); `upd_rows` prologue / epilogue (128 cycles a call, 4 calls a chunk).
   Next larger step: the o part of `substitute` on the MMAC with U pieces (precision changes: ask).
4. Balance 6 / 5 / 5 with 32-column units: -6 to -8 % (model).
5. The stream-fed dataflow and the S^T state layout of the design report (target 212 to 257 cycles a unit-token). Not built.
   Gap: L 2048 4145 us against a floor model of 879 us.
6. A general variant for other `DK`, `DV`, `CHUNK`. It does not exist.
7. A cheaper first chunk (about 70 us at L < 16). Not tried.

## 7. Known faults and limits

- No open hang of this op. One `ERT_CMD_STATE_TIMEOUT` in the first full test of 11-17 and one in a 4B run of `a60715ed1`
  (L 37 timed runlist); the next runs were clean. Not explained.
- L has no limit of its own. A pass has at most `PASS_ROWS` = 4064 tokens (12-bit wrap 4095 of the q|k, v, a|b BDs).
  Lp = 16 ceil(Lpass / 16). Base offsets are 32 bit: `build_shim_bd` throws for a qkv offset above 4 GiB (row0 262144).
  Pass boundaries are multiples of CHUNK: the chunk carry is exact. BD table: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 7.
- Limit. `DK` 128, `DV` 128, `CHUNK` 32, V_HEADS even, GROUP = V_HEADS / QK_HEADS 1 or 2 (design asserts; code grep 2026-11-23).
- Limit. `ab_row` even and >= 64. Rows L to Lp - 1 of qkv and ab are read and of o written (the pad rows of the LAST pass only).
- Model only: a decay below 0.004 a token for a whole chunk underflows in fp32 (0 where the true value is below 1e-38). Not tested.
- Test gap: the data sets `corr`, `bigv`, `fast` of the numerics model are not in the host test.
- Trace: the trace sink uses shim S2MM 1. A design that uses both S2MM channels in all columns cannot trace.

## 8. Engine change list

1. Call `gdn_prefill::metadata(L, ab_row, qkv, ab, ab_w, S, o)` for EVERY L (no `MIN_L`, no `gdn_prefill_chunk`).
2. Padding: rows L .. Lp - 1 (Lp = L rounded up to 16) of qkv and ab are READ and of o WRITTEN.
3. A padded last chunk: write V into word `ABW_VALID` of head 0's ab_w record (11-18; the Qwen3.6 engine does it, `3c9ed0bd4`).
4. Qwen3.5 (2B: 16 / 16, 4B: 32 / 16) uses this op; `gdn_prefill_group` is deleted (`a60715ed1`).
5. Config: the optional key `CHUNK = 32` in the engine's `config/gdn_prefill.toml` (default 32).

## 9. How to build, test, trace; where the detail is

- `make -C gdn_prefill/bf16 package | test | trace | dataflow`.
  `make test ARGS="--L 1,2,5,8,15,16,31,32,33,100,256,2048,2048s,4095,..,16384,2048v1949 --calls 100"`: suffix `s` = slow
  gates, `vV` = V valid rows. `GP_DIAG=1` prints the o error by token and head. The test prints an FNV hash of o and S.
- `config.toml`: `D`, `V_HEADS`, `QK_HEADS`, `DK`, `DV`, `L2_EPS`, `CHUNK`.
- Detail: [README.md](README.md) (chunk algebra, floorplan, Binds), `../../redesign/gdn_prefill/REPORT.md` (floors, numerics,
  cost model), `chunk_model.py` (numpy model), `../../redesign/notes_archive_2026-11-12/gdn_prefill_NOTES.md`.
- Lineage: the hand asm fp32 state loop (only in the removed program) came from
  `aie4-prototypes/Gate_Delta_Net_decode_single_tile/asm/gen_gdn_asm.py` (7.86 -> 5.43 us a token).
  The one-hot MMAC transpose comes from the probe `../../redesign/gdn_prefill/probes/mmac_acc` (bit-exact on HW, 2026-11-11).
