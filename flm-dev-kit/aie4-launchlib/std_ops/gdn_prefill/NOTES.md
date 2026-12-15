<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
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
| 11-28 | BdBatch + asm leaves + gates/upd_rows | per-column `BdBatch` (col 0 first); `gdn_coef_asm` (6 cyc/row), `gdn_sub_asm` (8 cyc/2j); vectorized `gates` mask + unrolled prefix/suffix, `g_last` fused into `upd_rows`, walking `o_block`/`copy_slot`, `static` linkage | L 4096 8293.3 -> 7420.5 us (-10.5 %); L 2048 4155.5 -> 3719.1 us; L 1 75.7 -> 63.8 us; PM 15872 -> 15032 B (1096 B free) |verified 2026-11-28, HW run|
| 11-29 | `gdn_yo2_asm` + `mmac_rows` prologue + Bank-0 `scr` + `inv_norms` | conflict-free `gdn_yo2_asm` (`P=15, LO=2`, `S0_PIECES=2`), overlapped `gdn_mmac_rows_asm` prologue, `scr/rtp/pp` in Bank 0, 2-accum `inv_norms`, `.p2align 5` asm tails | L 1 60.3 -> 58.8 us; L 2048 3548.8 -> 3453.4 us (-2.7 %); L 8192 14173.3 -> 13751.3 us (-3.0 %); L 32768 56507.5 -> 54917.1 us (-2.8 %); PM 15700 B (428 B free, GROUP 1 & 2) |verified 2026-11-29, HW run|
| 12-02 | Shim AXI 1 `SHIM_S2MM_OUT = 1` + MemTile bank placement + GROUP 1 `scr` bank | `SHIM_S2MM_OUT = 1` (`SHIM_BD_OUT = 19`) separates `S`+`QK` DDR reads (AXI 0) from `o`+`S` DDR writes (AXI 1); explicit MemTile `address` step `131264` B across 22 buffers; `scr` in Bank 1 at `GROUP = 1` | L 1 59.2 us; L 2048 3457.8 us (1.688 us/tok); L 8192 13771.1 us; L 16384 27490.4 us (1.678 us/tok); PM 15700 B (428 B free, GROUP 1 & 2) |verified 2026-12-02, HW run|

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
| 2-pass `upd_col` + `upd_col_add` on bf16 (`U_PIECES=2`, 11-28) | L 4096 7438 -> 7882 us (+378 us) | `upd_col_add` reads and writes the same L1 bank in one cycle and doubles 32 KB state traffic; keep `acc[32]` across `U_PIECES=2` |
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

---

# gdn_prefill_mxint8: notes

The gated delta rule prefill (Qwen3.6 linear attention) with MX33 q, k, v inputs. Output o MX33, state S fp32.
The bf16 twin is `gdn_prefill` (above). Decode stays bf16 (`../gdn_decode`). Facts carry (verified YYYY-MM-DD, how).

## 1. Programs

| Program | Design | Sequence | Kernel |
|---|---|---|---|
| `gdn_prefill_mxint8` | `iron/gdn_prefill_mxint8_design.py` | `host/gdn_prefill_mxint8_seq.hpp` | `kernel/gdn_prefill_mxint8.cc`, `kernel/asm/*.s` |

- qkv `[Lp][QKV_ROW_WORDS]`: the `conv1d_mxint8` output in native 33-B MX33 (`[E8M0][32 int8]`, `QKV_ROW_WORDS` 2112 = 8448 B
  at GROUP 2). The q|k and v BDs move `QH_BYTES` / `VH_BYTES` 132 B per head; a core FIFO pop is 4 MX33 blocks (`132 B` via
  `vlda.pop mxi_y0/y1`). The odd v half starts at `+66 B` (`(vcol % DV) / 32 * 33`) in L1 and uses `gdn_deq_asm` (`mxi_x0/x1`
  or `mxi_x2`). The L1 identity matrix `IDM` uses 33-B `mxi_za` staging (`IDM_WORDS` 1056) (verified 2026-12-02, HW run).
- o `[ceil32(L)][V_HEADS DV / 32][33]` MX33 (`OH_WORDS` 33, `O_ROW_WORDS` 1056 = 4224 B). Rows `L..ceil32(L)-1` are zeros.
- ab, ab_w, S in / out (fp32), L (run time, any L >= 1, passes of PASS_ROWS 4064), RTPs, buffer order: as the twin.
- Interface diff vs the twin: qkv in MX33 33-B blocks (twin bf16); o in MX33 33-B blocks, ceil32 rows (twin bf16 rows). Rest equal.
- Bit-exact contract: o bytes and S bits equal the CPU model `host/gdn_prefill_mxint8_ref.hpp` + `round_mx33`
  (verified 2026-12-02, HW run, 17 cases + GROUP 1 + `test_conv1d_gdn_chain`).
- Kernel: `deq_block` + asm `gdn_deq_asm` (identity MX MMAC, 4 blocks -> 2 x 64 bf16), `ingest` + `gdn_ingest_norm_asm`,
  chunk math (`S0_PIECES = 1`, `U_PIECES = 1`) with `gdn_pieces_asm`, `gdn_mmac_rows_asm`, `gdn_yo_asm`, `gdn_coef_asm`,
  `gdn_sub_asm`, `gdn_transpose_asm`, `gdn_upd1_asm`, and `MS0` output leaves `gdn_o_even_asm`, `gdn_o_odd_asm`,
  `gdn_o_zero_asm`, `gdn_put32_asm`, `gdn_put1_asm`.
- Output: because 64 MX33 elements = 66 B is not 4-byte aligned, paired cores `(0,1)` and `(2,3)` exchange 16 rows (1024 fp32
  words) symmetrically via Core DMA `MM2S 0 -> Core SS0` and emit full 128-d MX33 heads (`528` words = 16 rows x 132 B) onto
  `Core MS0` via `movx crf2bconvebs, #2` + `vmov.conv.mxint8.fp32 ms` (`II = 2` cyc/block) -> `MT ob[r][i]` -> `MT_MM2S_OUT` ->
  `SHIM_S2MM_OUT = 1` (AXI 1). State `S` streams on the same `Core MS0` in `S_SLOTS = 16` overlapping 64-B-aligned 528-word
  slices (`S_OUT_D3 = 2`, `S_OUT_D2 = 8`, `S_OUT_S2 = 512`, `S_OUT_S3 = 4080`) (verified 2026-12-02, HW run).
- `rerun = true` in the metadata ctor (decision 19, 2026-11-25): every launch is the same sequence; the test
  chains reruns bit-exact. The bf16 twin also sets `rerun = true` (`host/gdn_prefill_seq.hpp`).

## 2. Progress log

| Date | Change | Result |
|---|---|---|
| 2026-11-24 | D3 (agent B): 1 bf16 piece S0 / U', Newton invsqrt; asm `gdn_sub_asm`, `gdn_deq_asm` (agent H) | sub 3076 -> 2387 cyc a chunk-unit |
| 2026-11-25 | single-piece upd_rows; o MX36; o_chunk 4 rows a trip (W1) | L 2048 3833.8 us |
| 2026-11-25 | W1b: gates lanes t >= n masked by select (scalar loop gone) | small L -12 us (with pieces asm) |
| 2026-11-25 | W1b: asm `gdn_pieces_asm` (II 4, shuffle bound) | |
| 2026-11-25 | W1b: `gdn_sub_asm` lc write out of the jnz delay slot (trace walker can pass it) | same cycles |
| 2026-11-25 | W1b: o_chunk in 2 copy loops; rerun = true | L 2048 3546.5 us (test5.log) |
| 2026-11-25 | W1b: `exp2_c` without `minsize` (Horner loop now scheduled) | L 2048 3465.4 us (test6.log) |
| 2026-11-28 | Per-column `BdBatch` sequence (`host/gdn_prefill_mxint8_seq.hpp`) | col 0 (6 rounds) starts while uC 0 issues cols 1-2; L 1 73.6 -> 63.4 us |
| 2026-11-28 | Hand asm `gdn_coef_asm` (6 cyc/row, 221 cyc at n=32) + `gdn_yo_asm` (9 cyc/tok, 314 cyc at n=32) | coef 17 -> 6 cyc/row; init_yo 36 -> 9 cyc/tok; 0 bytes/bits off |
| 2026-11-28 | Walking `upd_col` (II=3 cyc/row, 1 staging load/chunk, 352 B), `bf.tq` bank-0 reuse, `2x9` `copy_slot`, unrolled `gates` | L 2048 3469.6 -> 3027.6 us (-12.7 %); L 4096 6924.6 -> 6039.3 us (-12.8 %); PM 14768 -> 14360 B (1768 B free) |
| 2026-11-28 | Wave-2: `IN_SLOTS = 2` (`STACK_BYTES = 1536`, stack max 384 B), asm `gdn_transpose_asm`, `gdn_o_asm` (`II = 8`), `gdn_mmac_rows_asm` (`c >= 34` `cma` overlap, 32-B aligned `jnz` target, `>= 6` cyc `vmov zb,za -> mmac.f`, `>= 7` cyc `mmac.f -> vmov zb,za`), `gdn_ingest_norm_asm` (`II = 13` 2-stage ZOL), inlined/unrolled `exp2_c`/`recip_1_2`/`inv_norms` | `mxint8` (MX33) L 2048 3027.6 -> 2803.1 us, L 4096 6039.3 -> 5595.3 us, L 32768 48050.4 -> 44515.1 us; `bf16` L 2048 3719.1 -> 3548.8 us; `o bytes off 0`, `S bits off 0`; PM `mxint8` 15172 B, `bf16` 15364 B (verified 2026-11-28, HW run) |
| 2026-11-29 | Migrate `qkv` input MX33 -> MX36 (`36 B / 32`, `QH_BYTES = VH_BYTES = 144`, `IDM` kept 33 B); single `gdn_deq_asm` (`.2d` 144-B pop + `+72 B` v-half offset); asm `gdn_upd1_asm` (128-row state update on `dma0..7`, internal `gm` staging, zero bank conflict), Bank-2 `unat`, inline `o_chunk` | `o bytes off 0` (of 150,994,944 at L 32768), `S bits off 0` (of 524,288) for GROUP 2 and GROUP 1; L 1 62.4 us, L 2048 2862.9 us (+9.1 % MX36 I/O bytes vs MX33 2803.1 us; 0.827x vs optimized `bf16` 3458.2 us); PM 15840 B (288 B free, GROUP 1 & 2) (verified 2026-11-29, HW run) |
| 2026-12-02 | Restore `qkv` input to 33-B MX33 (`QH_BYTES = VH_BYTES = 132`, `vlda.pop mxi_y0/y1`) and migrate `o` output from MX36 to native 33-B MX33 (`OH_WORDS = 33`, `O_ROW_WORDS = 1056`, `OUT_WORDS = 528`); symmetric Core DMA `MM2S 0 -> Core SS0` 16-row peer exchange + `Core MS0` `vmov.conv.mxint8.fp32 ms` (`gdn_o_even_asm`, `gdn_o_odd_asm`, `gdn_o_zero_asm`, `gdn_put32_asm`, `gdn_put1_asm`); `SHIM_S2MM_OUT = 1` (AXI 1) + MemTile bank step `131264`; kept `gdn_upd1_asm` | `o bytes off 0` (of 138,412,032 at L 32768), `S bits off 0` (of 524,288) across GROUP 2, GROUP 1, and `test_conv1d_gdn_chain`; L 1 63.9 us, L 32 74.3 us, L 2048 3013.5 us (1.471 us/tok, 0.873x vs `bf16` 3453.8 us), L 32768 47892.1 us (1.462 us/tok, 0.871x vs `bf16`); PM 15968 B (160 B free, GROUP 2) / 16000 B (128 B free, GROUP 1) (verified 2026-12-02, HW run) |

## 3. Speed today

HW, `make test`, median of 3, 1 cold + 100 reruns (20 reruns above L 2048), flock. Old mx = commit 16cc40849
(<work>/r2/mxint8/w/W1-gdn/test4.log, 20 reruns). New mx and twin = test6.log (verified 2026-11-25, HW run).

| L | old mx us | new mx us | twin (bf16) us | new / twin |
|---|---|---|---|---|
| 1 | 86.4 | 72.6 | 74.7 | 0.972 |
| 5 | 87.2 | 73.5 | 75.6 | 0.972 |
| 31 | 107.4 | 94.5 | 98.6 | 0.959 |
| 32 | 107.2 | 95.4 | 99.5 | 0.959 |
| 33 | 146.3 | 126.5 | 139.5 | 0.907 |
| 64 | 167.9 | 149.3 | 168.8 | 0.884 |
| 100 | 268.0 | 234.3 | 273.3 | 0.857 |
| 256 | 549.7 | 479.5 | 555.3 | 0.863 |
| 1024 | 1942.9 | 1762.7 | 2097.6 | 0.840 |
| 2048 | 3833.8 | 3465.4 | 4152.4 | 0.835 |
| 2048v1949 | 3696.6 | 3339.5 | 3995.4 | 0.836 |
| 4096 | 7654.1 | 6947.8 | 8315.3 | 0.836 |
| 4097 | 7692.5 | 6978.4 | 8354.5 | 0.835 |
| 8192 | 15272.7 | 13828.5 | 16566.4 | 0.835 |
| 32768 | 60852.3 | 55104.7 | 66055.2 | 0.834 |

Quality (fp32 CPU reference; gates o cos >= 0.999, rel L2 <= 3e-2, S cos >= 0.9999, rel L2 <= 1e-2):
all 17 cases o cos 0.999963-0.999965, o rel L2 8.36e-3 to 8.66e-3, S cos 0.999997-0.9999986, S rel L2
1.69e-3 to 2.41e-3 (L 1: 0.9999626 / 8.656e-3 / 0.9999986 / 1.692e-3; L 32768: 0.9999637 / 8.519e-3 /
0.9999971 / 2.397e-3; 33x3, 1024x2 chains the same). No drift over L or chunks. Vs the twin on bf16 rows:
o rel 1.5e-2 to 1.75e-2 (verified 2026-11-25, HW run test5.log; test6 is bit-exact to the same model).

Small-L gap (old mx +10 us at L <= 32): gone, new mx is 2 us under the twin at L 1. S_SLOTS is still 15, so
the 15 slots were not the cause. The fix came with the gates mask and the pieces asm (removed per-chunk scalar
work). Which of the two gave how much is not measured apart.

Speed 2026-11-28 (HW run, `test_gdn_prefill_mxint8.exe`, median of 5, 1 cold + 20 reruns, flock; bit-exact `o bytes off 0`, `S bits off 0` across all 18 cases up to L 32768):

| L | mx before us | mx after us | bf16 before us | bf16 after us | mx after / bf16 after |
|---:|---:|---:|---:|---:|---:|
| 1 | 73.6 | 63.4 | 75.7 | 63.8 | 0.994 |
| 32 | 97.3 | 76.2 | 101.6 | 85.8 | 0.888 |
| 64 | 151.4 | 122.7 | 169.6 | 144.7 | 0.848 |
| 100 | 261.3 | 197.0 | 274.5 | 241.5 | 0.816 |
| 256 | 497.1 | 428.7 | 575.1 | 509.1 | 0.842 |
| 512 | 900.5 | 804.4 | 1066.4 | 978.8 | 0.822 |
| 1024 | 1780.4 | 1551.3 | 2112.9 | 1897.5 | 0.818 |
| 2048 | 3469.6 | 3027.6 | 4155.5 | 3719.1 | 0.814 |
| 4096 | 6924.6 | 6039.3 | 8293.3 | 7420.5 | 0.814 |
| 8192 | 13828.5 | 12053.4 | 16566.4 | 14804.5 | 0.814 |
| 32768 | 55104.7 | 48050.4 | 66055.2 | 59626.2 | 0.806 |

PM: `mxint8` (MX33 in/out) largest image 15968 B of 16128 (160 B free, GROUP 2) and 16000 B (128 B free, GROUP 1); `bf16` largest image 15700 B of 16128 (428 B free, GROUP 1 & 2) (verified 2026-12-02, `make package`).

Speed 2026-12-02 (HW run, `make all_tests`, median of 3, 1 cold + 100 reruns for L <= 2048 and 1 cold + 20 reruns for L >= 4096, flock; `o bytes off 0`, `S bits off 0`, `bf16` `cos = 1.0000000`):

| L | mx (MX33 in/out) us | bf16 us | mx / bf16 | mx us/tok | bf16 us/tok |
|---:|---:|---:|---:|---:|---:|
| 1 | 63.9 | 59.2 | 1.079 | 63.919 | 59.212 |
| 32 | 74.3 | 79.0 | 0.941 | 2.322 | 2.468 |
| 64 | 120.9 | 134.0 | 0.903 | 1.890 | 2.094 |
| 256 | 404.7 | 457.9 | 0.884 | 1.581 | 1.789 |
| 1024 | 1525.2 | 1744.4 | 0.874 | 1.489 | 1.704 |
| 2048 | 3013.5 | 3453.8 | 0.873 | 1.471 | 1.686 |
| 4096 | 6012.9 | 6891.9 | 0.872 | 1.468 | 1.683 |
| 8192 | 11986.3 | 13749.3 | 0.872 | 1.463 | 1.678 |
| 32768 | 47892.1 | 54956.3 | 0.871 | 1.462 | 1.677 |

## 4. What limits the speed now

Trace L 2048 (2026-11-25, <work>/r2/mxint8/w/W1b-gdn/, cores 0,2 and 0,4): issue about 100 %, stalls
< 0.4 a trip. The core compute is the bound, not DDR or locks. Per hot loop (cycles a trip, measured / slot bound):

| Loop | Function | Meas / bound | Binding | Share of time lost |
|---|---|---|---|---|
| sub inner | `gdn_sub_asm` | 8 / 8 | V slot | 0 (outer 9.1 a trip) |
| pieces k | `gdn_pieces_asm` | 4 / 4 | shuffle | 0 |
| deq token | `gdn_deq_asm` | 6 / 6 | | 0 |
| cc:255 | `mmac_rows` | 76 / 64 | MM; stores not overlapped | about 1.5 % |
| cc:295 | transpose | 76 / 64 | B | about 1 % |
| cc:220 | `ingest` | 21 / 14 | S | about 2.1 % |
| cc:354 | `coef_rows` | 17 / 5 | latency: e = e*d + onehot | about 3.7 % |
| cc:53 | | 15 / 6 | | about 2.8 % |
| cc:72 | `exp2_c` (before the fix) | 18.3 / 5.3 | minsize, no schedule | fixed: -2.3 % |

## 5. Tries that did not work

- `gdn_yo_asm` (agent H, 11-25): failed on HW at L >= 5 when `vmul.f` writeback and next `vldb` on `y4` were 1 cycle apart. Fixed 2026-11-28 (`P=9`, 3-cycle gap): bit-exact on HW across L 1 .. 32768.
- `cascade_flow` for core-to-core MX33 `o` exchange: `aie4-launchlib` rejects `cascade_flow` (`register 0x6a1060 has no class`);
  use symmetric Core DMA `MM2S 0 -> Core SS0` instead (`1024` words = 1024 cycles/chunk) (verified 2026-12-02, `make package` + HW run).
- `minsize` on `deq_block` (32-pop `fifo_ld_pop_1d_byte_staging` loop): Peano rotates the loop and places `vmov mxi_zb, mxi_za`
  into the `jnz` delay slot, firing `vmov` on iteration 0 and hanging with an NPI fault (verified 2026-12-02, objdump + HW run).
  Keep `deq_block` without `minsize`.
- Peano `llvm-mc` text assembler bug on `vmov cmal{12..31}, y` and `vmov cmah{12..31}, y`: emits `c0` instead of `c2`, aliasing
  accumulators 12..31 onto 0..10 (verified 2026-11-29, `llvm-mc --show-encoding` + HW run). Hand asm must use `cmal0..11` /
  `cmah0..11` (`dma0..11`) for `vmov` from `y` (`vst cmal0..31` and `mmac.f dma0..31` encode cleanly).
- `minsize` on a function with a hot loop kills the modulo schedule (ZOL lost). Use it only on cold code.
- coef_rows as one fused mac or a log-cumsum: changes the numerics of the bit-exact model. Not done.
- o_chunk 1 row a trip: 15 bundles a row (vlda -> vconv -> vst.push latency). 4 rows: 5 bundles a row (kept).

## 6. Open items

- Mixed runlist with other ops: not tested. Covered: repeated calls (33x3, 1024x2) with rerun = true.
- Decision 18 audit items (report, not changed): `cfg/` keeps copies of 3 tomls (drift risk; the twin has none);
  Makefile extras TEST_OPS, TEST_INCLUDES, MX_DIR, `CONFIG ?= cfg/...`, `OP_BLD ?= build/self`, PKG_CACHE.

## 7. Known faults and limits

- Limits of the twin: DK 128, DV 128, CHUNK 32, GROUP 1 or 2; DK, DV multiples of 128 (a FIFO pop); VC 64.
- Test gap: MX blocks with denormal results or exponent gaps above 144 are not in the test.
- Trace: TRACE_L comes from the env and is not a make dependency. Before a new TRACE_L: `chmod u+w` and remove
  `build/self/gen/*.hpp` and the trace exe, else the stale L hangs the trace run.
- Trace walker: cores 0,3 and 0,5 have no walk (start PC in a delay slot of cond 14002); a tool limit.
- `NPU_Visualization/visualization/common/funcs.py:114` needed `r.iss / max(r.cyc, 1)` (zero-cycle loop).

## 8. Engine change list

- Engine input qkv: MX33 33-B blocks (`conv1d_mxint8` MX33 output, 8448 B/row at GROUP 2). Output o: MX33 33-B blocks (`O_ROW_WORDS = 1056` = 4224 B/row), size `ceil32(L)` rows.
- `rerun = true`: the engine copies `op->rerun` (skel_prefill.hpp:212).

## 9. How to build, test, trace; where the detail is

- `make -C gdn_prefill/mxint8 package`; `flock /tmp/npu_hw.lock make -C gdn_prefill/mxint8 test` (`--L 1,33,1024x2`).
  Default L: 1,5,31,32,33,64,100,256,1024,2048,2048v1949,4096,4097,8192,32768,33x3,1024x2 (`AxN` = N chained calls).
- The test builds the twin too. Per L: fp32-reference gates, bit-exact vs the model, E / poison / rows > n
  checks, quality vs the twin, time mx vs twin. Build output goes to `build/self`.
- Trace: `TRACE_L=2048 make trace trace_size=33554432` (see §7), then `run.py summary`, `run.py funcs --core 0,2`.
- Asm leaves: `kernel/asm/gen_*_asm.py` -> `*_asm.s` (checker, bit-exact vs a C model); the build links all `*.s`.
- Logs: <work>/r2/mxint8/w/W1b-gdn/ (test5.log, test6.log, trace), W1-gdn/, opt/B/, opt/H/.
