# gdn_prefill: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (step 9 check): 1 program, `gdn_prefill`, with a per-column uC split since 2026-11-14 (step 6; gain 5.5 to 6.4 us at L <= 64). `make test` 20 PASS, 0 timeouts. Final speed: L 1 84.6, L 2048 6689,
> L 4096 13383 us (3.27 us a token; 13 % of model; [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). Overview: [../HANDOVER.md](../HANDOVER.md).

gdn_prefill runs the gated delta rule over L tokens (prefill) for the 32 v heads of a linear-attention layer, on 12 cores.
For each token and head: u = b v - b d S^T k; S = d S + k u^T; o = S^T q. The state S is [32][128][128] fp32 (2 MiB).
A unit is 64 state columns of one v head (32 KB). There are 64 units. The columns take 6 / 5 / 5 rounds of 4 units.
State today: ONE program serves every L >= 1 (chunks of 32 tokens, the matrix products on the MMAC; 3.26 us a token from L 2048).
L has no limit of its own (2026-11-12): a call of more than 4064 tokens runs in passes. Tested up to L 16384.
The token-serial program that served L < 16 moved to `../deprecated/gdn_prefill/` on 2026-11-12 (user decision U4).
The chunk program was called `gdn_prefill_chunk` until then; the old name appears in the history rows below.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `gdn_prefill/gdn_prefill` | every L >= 1 (L 1: 83 us; L 16: 99 us; L 2048: 6690 us) | chunks of 32 tokens; X, P, Gram and the state update on the MMAC; substitution on the fp32 vector MAC; passes of 4064 tokens | main |

Entry point: `gdn_prefill::metadata(L, ab_row, qkv, ab, ab_w, S, o)` in `host/gdn_prefill_seq.hpp`. There is no second program and
no `MIN_L`.
- Program memory: 15776 B of 16128 B (352 B free). `make package` checks it.
- Passed `make test` (20 cases) on 2026-11-14 with the per-column uC split (section 2); the weird-L list, bit equality with
  the one-uC sequence and 40 cold starts are in section 3. Before: 2026-11-12 (the move, the trace, the dataflow check, 20 cold starts).

## 2. Progress log

All dates are 2026. Numbers are for L 2048 unless a row says something else: us a call, us a token, and cycles a
unit-token (= us a token x 200: 1.2 GHz, 6 units a core in the slow column). "(trace)" = from a trace at L 128.
Rows before 11-12 name the programs as they were: `gdn_prefill` = token-serial, `gdn_prefill_chunk` = the chunked form (now `gdn_prefill`).

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 10-29 | old chess build | token-serial kernel | 4.8 us a token (README) | - |
| 11-10 | baseline | Peano build of the same C code | 16088 us; 7.86 us a token; 1589 cycles (trace) | - |
| 11-10 | asm `gdn_half_step` | kernel: state row loop in asm, 3 MACs a row | 16088 -> 11637 us (7.86 -> 5.68 us a token) | the C loop took 10 cycles a row (bound 6) |
| 11-10 | `gdn_half_dot` | kernel: asm for the first S^T k of a block | 11637 -> 11433 us; L 37: 349 -> 253 us | 1 cycle a row |
| 11-10 | fused `gdn_step` | kernel: both halves in one pass, 6 MACs a row at II 6 | 11433 -> 11116 us (5.43 us a token) | at the vector MAC slot bound |
| 11-10 | `scale_slot` 4 vectors a trip | kernel | L 1: 53.8 -> 48.3 us; L 16: 126 -> 116 us | was 12 cycles a vector |
| 11-10 | ab loop over 16 tokens; `token_step_scaled` inline | kernel | 11085 -> 10897 -> 10689 us | less C work a token |
| 11-10 | one shim S2MM a column (was 2) | dataflow | no speed change recorded; 4 BDs less a column | frees S2MM 1 for the trace |
| 11-10 | sum of the tuning | - | 16088 -> 10692 us; 7.86 -> 5.22 us a token; 1589 -> 1083 cycles (trace) | 1.50x |
| 11-11 | chunked kernel, hybrid | new program `gdn_prefill_chunk`: X, P, Gram on the MMAC; fp32 asm update | 10691 -> 9636 us; 5.22 -> 4.71 us a token; 1044 -> 941 cycles | 1.11x only |
| 11-11 | state update on the MMAC | kernel: U' in 3 bf16 pieces | 9636 -> 7005 us; 4.71 -> 3.42 us a token; 941 -> 684 cycles | the fp32 update is gone |
| 11-12 | gates and staging | kernel: vector `gates`; next matrix staged under the MMACs | 7002 -> 6686 us; 3.42 -> 3.27 us a token; 684 -> 653 cycles | -4.5 % |
| 11-12 | `MIN_L` = 16 | design number from a measured crossover | L 12: old 94.0, chunk 100.8 us; L 16: 113.2, 105.7 us | the engine could pick by L |
| 11-12 | no limit on L (user rule) | host sequence: `sequence()` cuts a call into passes of `PASS_ROWS` = 4064 tokens (a multiple of CHUNK 32 and T 16: only the last pass has a partial chunk) and calls `pass()` for each. A pass is a launch: the state S goes to DDR at its end and comes back at the start of the next (4 MB of traffic a pass). `MAX_L` (2048) is gone; `BD_WRAP_MAX` and `PASS_ROWS` are design numbers (the 12-bit wrap of the q\|k, v and ab BDs), not a limit on L. Kernel, dataflow, program unchanged. | L 4095 .. 16384 PASS: 13397 / 13377 / 13457 / 26713 / 53389 us; 3.26 us a token at L 16384 (5 passes) against 3.27 at L 2048 (1 pass): no visible cost of a pass. o and the final S are right after every pass (section 3). | a pass is a launch; the state carries over through DDR |
| 11-12 | U4: the token-serial program is removed (user decision) | the program, its kernel (`gdn_prefill.cc`), the asm state pass (`kernel/asm/`), the design wrapper, `MIN_L` and the old test list moved to `../deprecated/gdn_prefill/`. The chunk program is now THE program `gdn_prefill/gdn_prefill`: design `iron/gdn_prefill_design.py` (one program, no `chunk` switch), kernel `kernel/gdn_prefill.cc` (the chunk kernel: namespace `gdn_prefill`, `gdn_prefill_core` / `gdn_prefill_init`), params header `gdn_prefill_params.hpp`. Same kernel source as before (renamed symbols); PM 15776 B. | L 1 48.8 -> 89.4 us (the user accepts a loss of at most 41 us there: the engine's smallest chunk is 8 tokens); L 2 90.3; L 5 92.8; L 8 95.7; L 15 104.5; L 16 113.2 -> 105.6; L 2048 10692 -> 6692 us (the old program was already unused from L 16) | rule of the user: an old design does not stay for a small gain at some L |
| 11-14 | per-column uC split (master plan step 6) | host `sequence()`: `seq.uc(per_column)` ... `seq.uc(uc_0)`; the BDs, the 4 RTP writes + lock sets and the wait of column c run on uC 2c. Design: the task-complete tokens of shim c go to the `Controller32` of column c (they all went to column 0). The trace build keeps all tokens on column 0. No barrier. Kernel, dataflow, PM (15776 B) unchanged. | L 1 89.7 -> 83.3 us; L 16 105.4 -> 99.4; L 64 239.6 -> 234.1; L 512 1700.1 -> 1693.6; L 2048 6690.9 -> 6688.6 (medians of 3 interleaved rounds, section 3) | GUESS (not measured): the 53 BDs and 12 RTP writes of a pass were issued by one uC in turn; 3 uCs issue them at the same time. The gain is 5.5 to 6.4 us at L 1 to 64, 4.6 to 6.5 us up to L 512, within noise above |
| 11-17 | Peano pipelines the per-token / per-row C loops (LAYER agent, not committed) | kernel only: `substitute` (SUB_MIN padding, diagonal in lane CHUNK), `make_pieces`, `u_pieces`, `coef_rows`, `init_yo` (new signature, one restrict pointer a stream, all loads before the stores), `inv_norms`, `ingest` main loop: walking pointers, trips padded to `max(n, SUB_MIN)` + `min_iteration_count(SUB_MIN)`. Bundles a token or row: coef_rows 32 -> 17, init_yo 32 -> 20, inv_norms 31 -> 13, ingest 36 -> 18. PM 15776 -> 16032 B (96 B free). | L 2048 6686 -> 5021 us (-24.9 %, A/B 3 rounds, `<work>/r2/layer/logs/gdn_ab6.log`); L 1 84.6 -> 78.5; L 16 99 -> 86; L 32 130 -> 105; L 256 867 -> 655; L 4097 13443 -> 10100. o and S rel L2 equal to the old kernel at every L; 14 L PASS, cos 1.0 in 4 full runs | the loops were not pipelined (not a ZOL, indexed addresses, or two pointers from one restrict pointer) |
| 11-17 | MMAC transposes and state pieces (kernel only, not committed) | `transpose`: one noinline function for all one-hot transposes; it stages the next block under the 32 MMACs of this one; an unknown `zero` reloads the one-hot vecs (else a serial spill chain); one 128 B `vst.conv` a MMAC. Even/odd v layout of the natural pieces (`make_pieces`, `u_pieces`): a MMAC output is 2 adjacent rows, so 1 store, not 2. `make_pieces`: `interleave_unzip` of lo \| hi rows, 2 k blocks a transpose. K^T: 2 k blocks a matrix, `upd_rows` reads `kt + b/2 MAT + b%2 LANES`. `scale_half`: restrict src / dst (now pipelined, 4 bundles for 4 vectors). `gates` 2624 -> 1856 B. Kernel text 15532 -> 15180 B; package PM 15680 B (448 B free). | L 2048 5021 -> 4145 us (-17.4 %); L 8192 20035 -> 16527; L 256 654 -> 554; L 32 105 -> 91; L 1 79 -> 65 (2 A/B rounds, 1 cold + 100 reruns, 20 above 2048). 20 L PASS, cos 1.0. Cold hashes of o and S equal to the 11-17 base at L 1, 32, 256 (bit-exact). Trace: 409k -> 318k core cycles, 17.0k -> 12.9k a chunk-unit | the transposes were store-bound (2 stores a MMAC) and the one-hot vecs were spilled |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | L 1 82.9 -> 84.6; L 8 90.6 -> 91.5; L 64 234.1 -> 235.2; L 256 870.5 -> 867.0; L 1024 3362 -> 3358; L 2048 6690 -> 6689; L 4096 13382 -> 13383. Unit: us a call. | no change: the op uses 3 uCs (step 6) and the ELF has no uC the op does not use |

- The hybrid of 11-11 also has the one-hot transposes on the MMAC. Its trace (L 128, 983 cycles a unit-token): the fp32
  update `gdn_upd2` is 27.7 % (8733 cycles a chunk-unit) and `substitute` is 20.0 %. So the next step moved the update.
- The 11-11 MMAC update also stops the token loops at n (a tail chunk is cheaper). The 11-12 `gates` use 5 vector steps
  for the prefix products (was 2 scalar loops of 22 and 11 cycles a token).
- Other L in the same steps (us): L 256: 2056 -> 1361 (11-10) -> 1234 -> 907 (11-11) -> 864 (11-12). L 1 (chunk): 171 -> 96 -> 90.
- Why the chunk form is faster: the MMAC does 2048 MACs a cycle. The fp32 vector MAC does 32.
  The old form needs 768 vector cycles a unit-token (3 x 128 x 64 MACs). It ran at 1083.
- The chunk program is not bit-exact to the old program (other operation order). The user accepts this (2026-11-11).

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| L 1 | - | 84.6 | 83.3 | - | 52 | 82.9 | +2.1 % |
| L 8 | - | 91.5 | 91.3 | - | 48 | 90.6 | +1.0 % |
| L 64 | - | 235.2 | 234.6 | - | 19 | 234.1 | +0.5 % |
| L 256 | - | 867.0 | 862.9 | - | 13 | 870.5 | -0.4 % |
| L 1024 | - | 3358 | 3358 | - | 13 | 3362 | -0.1 % |
| L 2048 | - | 6689 | 6687 | - | 13 | 6690 | -0.0 % |
| L 4096 | - | 13383 | 13361 | - | 13 | 13382 | +0.0 % |

- The model is `max(44, 5 + 0.427 L)` us (the floors of the 2026-11-12 table: 44 at L 1, 114 at L 256, 879 at L 2048). All cases are inside 2.1 % of the notes. The per-column uC split of 2026-11-14 (step 6) is in these numbers.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


Measured 2026-11-14 in place by `make test` with the per-column uC split (1 cold + 100 reruns; L > 2048: 20 reruns), load 1.5
(log `<work>/r2/gdnp/new_make_test.log`). One run a row: noise about 1 us for L < 128, a few us above.

| L | us | us a token | old program us (before U4) | floor us (model) | % of floor |
|---:|---:|---:|---:|---:|---:|
| 1 | 82.9 | - | 48.8 | 44 | 53 |
| 2 | 86.4 | - | - | - | - |
| 5 | 87.8 | - | - | - | - |
| 8 | 90.6 | 11.3 | - | - | - |
| 15 | 99.6 | 6.6 | - | - | - |
| 16 | 99.3 | 6.2 | 113.2 | - | - |
| 17 | 104.8 | 6.2 | 124.8 (2026-11-10) | - | - |
| 31 | 133.8 | 4.3 | - | - | - |
| 32 | 130.5 | 4.1 | 199.4 (11-11) | - | - |
| 33 | 189.3 | 5.7 | 208.5 | - | - |
| 37 | 193.1 | 5.2 | 227.3 (2026-11-10) | - | - |
| 100 | 405.2 | 4.1 | 559.1 (11-11) | - | - |
| 256 | 870.5 | 3.4 | 1360.8 | 114 | 13 |
| 2048 | 6690.0 | 3.27 | 10688.3 | 879 | 13 |
| 2048, slow gates | 6689.8 | 3.27 | 10662.3 (11-11) | 879 | 13 |
| 4095 (2 passes) | 13390 | 3.27 | - | - | - |
| 4096 (2 passes) | 13369 | 3.26 | - | - | - |
| 4097 (2 passes) | 13443 | 3.28 | - | - | - |
| 8192 (3 passes) | 26708 | 3.26 | - | - | - |
| 16384 (5 passes) | 53381 | 3.26 | - | - | - |

A/B of the uC split, 2026-11-14: new and old package in turn, 3 rounds, each 1 cold + 100 reruns (20 above L 2048), mean us
a call of a run; median and min of the 3 rounds (logs `<work>/r2/gdnp/ab_new_*.log`, `ab_old_*.log`, table `ab_table.txt`).
Two old rounds against the 3 baseline rounds of the same day differ by at most 4 us at L >= 64 and 0.4 us below (`noise_old_vs_base.txt`).

| L | old median | new median | gain us | gain % | old min | new min | gain us (min) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 89.7 | 83.3 | 6.4 | 7.13 | 89.4 | 83.3 | 6.1 |
| 8 | 95.9 | 89.6 | 6.3 | 6.57 | 95.7 | 89.4 | 6.3 |
| 16 | 105.4 | 99.4 | 6.0 | 5.69 | 105.3 | 99.1 | 6.2 |
| 32 | 135.4 | 129.9 | 5.5 | 4.06 | 135.3 | 128.9 | 6.4 |
| 64 | 239.6 | 234.1 | 5.5 | 2.30 | 239.5 | 233.5 | 6.0 |
| 128 | 452.4 | 447.8 | 4.6 | 1.02 | 451.9 | 444.1 | 7.8 |
| 256 | 868.4 | 862.3 | 6.1 | 0.70 | 864.2 | 862.0 | 2.2 |
| 512 | 1700.1 | 1693.6 | 6.5 | 0.38 | 1695.3 | 1693.4 | 1.9 |
| 1024 | 3363.8 | 3362.5 | 1.3 | 0.04 | 3363.8 | 3362.2 | 1.6 |
| 2048 | 6690.9 | 6688.6 | 2.3 | 0.03 | 6686.7 | 6688.3 | -1.6 |
| 4096 | 13399.2 | 13381.6 | 17.6 | 0.13 | 13376.6 | 13379.3 | -2.7 |

Gate (user): gain above 3 us at L <= 64 and a loss below 1 % at every other L. Met: gain 5.5 to 6.4 us (median) at L 1 to 64;
no median loss at any L; the worst min is -2.7 us (0.02 %) at L 4096.
Correctness of the split: `make test` 20 PASS; 27 L (1, 2, 7, 8, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257,
1000, 1023, 1024, 2047, 2048, 4095, 4096, 4097, 8192, 16384) PASS against the fp64 reference, and the FNV hash of o and S
(after the cold call and after the 101-call runlist) equals the one-uC package for every L (`h_new.txt`, `h_old.txt`);
40 cold starts (20 new processes at L 1 and 20 at L 100, a cold call first): 0 bad, the hash of each cold call equals the one-uC
result (`cold_summary.txt`). The dqmm cold-start corruption (uCs 1 .. 5 writing tile registers before uC 0 ends its cold-start
work) did not show: no barrier is in the sequence. The uCs 0, 2, 4 write the shim BDs and the RTP words and locks of their column.
Not tested: a call chain with other ops (a runlist), the engine, a start after another op ran on the same partition.

(A call of L tokens has ceil(L / 4064) passes: 4064 + 32 for L 4096, 4 x 4064 + 128 for L 16384.)
- Floor (model, design report): launch 5 us + max(DDR time, 96 MMAC-form cycles a unit-token), balanced columns, no prep work.
- The design report expected 212 to 257 cycles a unit-token (L 2048: 2220 to 2690 us). The program is at 653.
- A chunk start costs about 70 us. A token in a chunk costs about 1.2 us. So L 33 pays one more chunk than L 32.
- L < 16 (the old program's range): the chunk program is launch + one chunk start: 83 us at L 1 and 1.2 us a token above.
- The pass loop is not visible: L 4096 (13377 us) = 2 x L 2048 (6692 us) - 7 us. The traffic of the state through DDR (4 MB a
  pass, model 0.5 % of a pass) is inside the noise.
Numerics against the fp64 recurrence (o rounded to bf16), cosine 1.0000000 in every case, gate rel L2 <= 1e-3 for o and S:

| L | o rel L2 | S rel L2 |
|---:|---:|---:|
| 1 / 2 / 5 / 8 / 15 | 2.9e-5 / 9.7e-5 / 7.3e-5 / 3.9e-5 / 5.6e-5 | 1.0e-7 / 1.2e-7 / 1.3e-7 / 1.4e-7 / 2.5e-6 |
| 16 / 31 / 100 / 256 | 1.0e-4 / 1.3e-4 / 6.8e-5 / 5.9e-5 | 7.5e-6 / 7.1e-6 / 5.8e-7 / 2.0e-7 |
| 2048 / 4095 / 4096 / 4097 | 8.4e-5 / 8.3e-5 / 8.1e-5 / 7.9e-5 | 1.6e-6 / 5.6e-7 / 3.5e-6 / 2.3e-7 |
| 8192 / 16384 | 8.0e-5 / 7.7e-5 | 2.2e-5 / 2.6e-7 |
| slow gates 2048s / 4097s / 8192s / 16384s | 1.6e-4 / 1.9e-4 / 1.7e-4 / 1.7e-4 | 2.5e-5 / 2.0e-5 / 9.4e-6 / 1.3e-5 |

The error does NOT grow with L: o 8e-5 at L 256 and at L 16384; with slow gates (decay near 1) 1.6e-4 at L 2048 and 1.7e-4 at
L 16384. The state is checked after the last pass, so it carries every pass boundary (L 4097, 8192 and 16384 cross 1, 2 and 4).
S varies from 2e-7 to 2e-5 from case to case: the data are random and S is a sum of 128 x 128 values per head, not a trend.
Three calls on one state (cold + 2 reruns) PASS for L <= 256.

## 4. What limits the speed now

- The core, in C loops. Not the MMAC slot (model: 39 MMAC cycles a unit-token) and not the DDR (0.25 us a token, model).
- Trace of the 11-11 kernel (L 128): 23.3k cycles a chunk-unit, issue 93.8 %. The largest parts, in cycles a chunk-unit:
  `substitute` 4932 (8 cycles a j, bound 4), `make_pieces` 2344 (8.5 a row, bound 4), 15 transposes 2246,
  `mmac_rows` 1698, `upd_rows` 1476, `ingest` 1400, `gates` 1334 (before the 11-12 change), `inv_norms` 1311.
- Since 11-17 Peano pipelines the per-token loops (17 to 20 bundles a token, was 32 to 36). Rules: a ZOL with
  `min_iteration_count(SUB_MIN)` and the trip count padded to `max(n, SUB_MIN)` (padded tokens stay in the T block; their
  rows are null or overwritten); walking pointers; one restrict pointer a stream (x and p derived from one restrict `xp`
  block the pipeliner); all loads before the stores. Largest loops now: `upd_rows` 80, `mmac_rows` 76 bundles a row.
- Trace of the 11-17 MMAC change (24 chunk-units a core): 12.9k cycles a chunk-unit. In cycles a chunk-unit:
  `substitute` 3141 (9.1 a 2 j, V slot bound 8), `mmac_rows` 1524 (83 a matrix, bound 64), `transpose` 1457 (83 a block,
  bound 64: all loads in slot B), `make_pieces` 1088 (7.8 a row, bound 6), `upd_rows` 1055 (64 vlda + 64 vst around the
  MMACs), `ingest` 784, `init_yo` 675 (20.7 a token, bound 10), `coef_rows` 573 (17.3 a row, bound 5: e chain), `u_pieces` 511.
  (verified 2026-11-17, `make trace`, funcs.txt and summary.txt in the build dir)
- Program memory: package PM 15680 B, 448 B free (2026-11-17). A change must not grow the code much.
- One `ERT_CMD_STATE_TIMEOUT` in the first full test of 11-17 (after L 256 PASS, at the cold call of the next L). 4 next
  full runs were clean. Not explained; another agent used the NPU at the time (not proven).
- Balance: the 6-round column sets the time (6 units a core; 5.33 is balanced: 12.5 %).
- Small L (L < 16): the first chunk costs about 70 us on top of the launch: 83 us at L 1 (89 us before the uC split) against 49 us
  of the removed token-serial program (launch + DDR, model 53 us).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| Asm substitution leaves, fixed trip count (11-12) | 7002 -> 6970 us (-0.5 %); PM 16028 B | 768 trips x 4 cycles against 496 x 8 in C: keep the trip count (`lc`). |
| `aie::exp2<float>` for the gates (11-10) | FAIL: o rel L2 5.2e-1 at L 2048 | It is accurate to bf20 only. Keep `exp2_c` where 1 / decay is used. |
| Fused `gdn_step`, store at t + 10 (11-10) | o right, state wrong (S rel 0.85) | `vldb` data shows 4 cycles after issue: read a register by issue + 3 of its next load. |
| Row store 1 cycle before a load of the same bank | 4 cycles a row, not 3 | Put a store 2 or more cycles before the next load of that bank. |
| C row loop: walking pointers, postpipeliner limit 16 | no change: 10 cycles a row | 4 accumulators + 2 x + 2 rows need all 8 vector registers. Use hand asm. |
| One loop over block x 2 matrices (block = i >> 1) | wrong results (o cosine 0.61); cause not isolated | A static nest with one matrix a trip. |
| `#pragma unroll` of 64 `mac_conf` over `acc[64]` | accumulators on the stack: 9 cycles a MMAC | Two groups of 32 stay in registers: 1 MMAC a cycle. |
| A body with two matrices a trip (`template <2>`) | 15.5 KB of text | One plain function, called 3 times. |
| The state scale by G_C in `upd_rows` | text 15276 -> 16268 B: over the PM limit | Check the PM size before a hardware run. |
| asmgen: restore of p6 / p7 before the last stores | hang | Set `k.end_extra` when the last stores use p6 or p7. |

## 6. Open items

1. `substitute` as an asm leaf with the trip count in `lc`: 4932 -> about 2300 cycles a chunk-unit (11 %, model).
   Blocked by PM: first shrink `gates` (2.6 KB) and `prefill` (2.0 KB).
2. Done 11-17 in part (make_pieces 7.8 a row, transposes staged under the MMACs). Left: transpose loads in slot A
   (83 -> 64 a block), `upd_rows` prologue / epilogue (128 cycles a call, 4 calls a chunk).
   Next larger step: the o part of `substitute` (half its V ops) on the MMAC with U pieces (precision changes: ask).
3. The per-token loops in asm (32 to 35 -> 10 to 11 cycles a token, model).
4. `scale_half`: done 11-17 (restrict src / dst, 4 bundles for 4 vectors; 280 cycles a chunk-unit).
5. Balance 6 / 5 / 5 with 32-column units: -6 to -8 % (model).
6. The stream-fed dataflow and the S^T state layout of the design report (target 212 to 257 cycles). Not built.
   Gap (11-17): L 2048 5021 us against a floor model of 879 us (`<work>/r2/mx/LAYER_REPORT.md` §3.3).
7. A general variant for other `DK`, `DV`, `CHUNK`. It does not exist.
8. The first chunk of a call (about 70 us start cost): at L < 16 it is the whole cost. A cheaper first chunk (fewer null
   tokens in the loops that do not stop at n) would give back part of the 41 us lost at L 1. Not tried.

## 7. Known faults and limits

- No open hang. The one hang of the development (asm epilogue) is fixed.
- Sequence on 3 uCs (2026-11-14): `rerun` is allowed (column 0 has ops on uC 0). make trace keeps all tokens on column 0 (the aiecc
  sequence waits on uC 0 only). If a cold start ever gives wrong data, put a `seq.barrier` over uCs 0, 2, 4 first (as dqmm does).
- L has no limit of its own (2026-11-12). The BD fields that depend on L (field limits: `launchlib/include/launch/rt/shimbd.hpp`;
  a size above its field makes `build_shim_bd` throw, a step above its field is cut silently). Lp = 16 ceil(Lpass / 16) rows of
  a pass; a pass has at most `PASS_ROWS` = 4064 tokens:

  | BD | field | value | limit | action |
  |---|---|---|---|---|
  | q\|k of the rounds (`SHIM_BD_QK`) | D2 size = Lp rows | up to 4064 | 12 bit: 4095 | passes of 4064 tokens |
  | v of the rounds (`SHIM_BD_V`) | D1 size = Lp rows | up to 4064 | 4095 | passes |
  | a\|b of the rounds (`SHIM_BD_AB`) | D1 size = Lp rows | up to 4064 | 4095 | passes |
  | o blocks (`SHIM_BD_OUT + 2 j`) | D3 size = Lp / T blocks | up to 254 | none (D3 has no size field) | none |
  | the steps of these BDs | qkv row 4096 words, ab_row / 2 words, o row 2048 words, o block step T x 2048 words | - | 22 bit | none; they do not depend on L (`ab_row` up to 8 M) |
  | base offsets of pass p | row0 x 16 KB (qkv), row0 x ab_row x 2 B (ab), row0 x 8 KB (o) | row0 = p x 4064 | 32 bit: 4 GiB | `build_shim_bd` throws: qkv offset above 4 GiB from row0 262144 (the Bind offsets of the arena count too). A caller can split a longer call. |
  | S BDs (state in, state out) | fixed sizes | - | - | none |
  | RTP word L of a core | int32 = the tokens of the pass | up to 4064 | - | none |

  The state S goes through DDR from pass to pass (the BD of S is in the sequence of every pass). Pass boundaries are multiples
  of CHUNK, so no pass but the last has a partial chunk: the chunk carry is exact.
- Limit. `DK` 128, `DV` 128, `V_HEADS` 32 = 2 x `QK_HEADS`, `CHUNK` 32. The design stops for other sizes.
- Limit. `ab_row` must be even and >= 64. Rows L to Lp - 1 (Lp = 16 ceil(L / 16)) of qkv and ab are read and of o written
  (the pad rows of the LAST pass only).
- Chunk program, model only: a decay below 0.004 a token for a whole chunk underflows in fp32. The result is 0 where
  the true value is below 1e-38. The test has no data set for this.
- Test gap. The host test has the default data and "slow gates". The data sets `corr`, `bigv`, `fast` of the
  numerics model are not in it.
- Trace. The trace sink uses shim S2MM 1. A design that uses both S2MM channels in all columns cannot trace.
- The engine has not run with the chunk program on a real model (build check and the synthetic model only; the model is not
  on this machine).

## 8. Engine change list

1. Take the package: it has ONE program `gdn_prefill/gdn_prefill`, `gdn_prefill_seq.hpp` and `gdn_prefill_params.hpp`.
   `gdn_prefill_chunk_params.hpp` and the namespace `gdn_prefill_chunk` are gone.
2. Call `gdn_prefill::metadata(L, ab_row, qkv, ab, ab_w, S, o)` for EVERY L. In `engine/qwen3_6_moe_prefill.hpp` (about line 340)
   delete `if (length >= gdn_prefill_chunk::MIN_L) ... gdn_prefill_chunk::metadata ... else gdn_prefill::metadata` and keep the
   `gdn_prefill::metadata` call. Arguments, Binds and layouts are those of the old `gdn_prefill_chunk::metadata`. No new pack.
3. Padding: rows L .. Lp - 1 (Lp = L rounded up to 16) of qkv and ab are READ and of o WRITTEN. The group rule of the engine
   (`gdn_prefill` to 16) already covers it. No pad rows are added by the passes.
4. L has no limit: the engine needs no split of a long chunk for this op.
5. Config: the optional key `CHUNK = 32` in the engine's `config/gdn_prefill.toml` (default 32 when absent).
6. Numerics: o and S differ from the old token-serial program in the last bits (not used from L 16 on, so only L < 16 changes).

## 9. How to build, test, trace; where the detail is

- `make -C gdn_prefill package | test | trace | dataflow`.
  `make test ARGS="--L 1,2,5,8,15,16,31,32,33,100,256,2048,2048s,4095,..,16384 --calls 100"`: the suffix `s` = slow gates.
  The default list has L 1 .. 16384 (30 s).
- `GP_DIAG=1` prints the o error by token and head. The test prints an FNV hash of o and S after the cold call and after the
  runlist (`hash L ...`): two builds give the same bits when the hashes are equal.
- `config.toml`: `D`, `V_HEADS`, `QK_HEADS`, `DK`, `DV`, `L2_EPS`, `CHUNK`. Tuned sizes: the values of this model.
  General sizes: none. Not supported: each other `DK`, `DV`, `CHUNK`, head count.
- Detail: [README.md](README.md) (chunk algebra, floorplan, Binds), `../redesign/gdn_prefill/REPORT.md` (floors, numerics
  table, cost model), `chunk_model.py` (numpy model), `../redesign/notes_archive_2026-11-12/gdn_prefill_NOTES.md`.
- The removed token-serial program and how to build it again: git history, `../deprecated/gdn_prefill/README.md`.
- Lineage: the hand asm fp32 state loop (only in the removed program) came from
  `aie4-prototypes/Gate_Delta_Net_decode_single_tile/asm/gen_gdn_asm.py`. Measured there: `gdn_step`, 7.86 -> 5.43 us a token.
  The one-hot MMAC transpose and the MMAC accumulate accuracy come from the probe `../redesign/gdn_prefill/probes/mmac_acc`
  (bit-exact on hardware, 2026-11-11).
