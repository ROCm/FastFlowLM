<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# dqmm: notes

> STATE 2026-11-18 (verified 2026-11-23, git + code grep): 4 programs (`dqmm`, `dqmm_ab`, `dqmm_s`, `dqmm_k`; Makefile
> `PROGRAMS`; 6 A/B copies `dqmm_o*` only with `make STAGE_D_AB=1`). Config keys `AB_K K_PAD X_K X_ROWS STREAM_ROWS`.
> 11-17: the dequant word loop is the asm leaf `dq_words` (8 -> 6.5 cycles a word; jobs -10 to -13 %).
> 11-17 (`8af1e1f7c`): `dqmm_s` `per_column` off on Windows. 11-18 (`b3be78ff9`, single-uC rule, user): every sequence runs
> on uC 0 only; the per-column split and the uC barriers of `stream_sequence` are gone. NOT measured after 11-18.
> Last full speed (11-14): qkv L 1024 1097, L 2048 2180 us (31.5 TFLOP/s, 54 % of model); MoE round L 1024 9.41 ms.
> Open: warm MoE-call hang (section 7; the engine uses cold calls), `plan()` misses (router L 257 to 384 +22 %,
> `down` L 513 to 640 +15 %), `linear_metadata` without rerun (+24 to 30 us at L <= 64).
> Overview: [../../HANDOVER.md](../../HANDOVER.md). Full text before 2026-11-23 (all tables, the fault study, the 11-12 records):
> [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md). Old programs: git history before `01b1d046a` (`../deprecated/dqmm/` was removed).

`dqmm` computes `y[L x N] = x[L x K] W^T` on 12 cores (3 columns x 4). W is Q4_K in DDR (chunks of 64 rows x 256 k,
9472 B; the format is frozen, user 2026-11-11). x and y are bf16. The core dequantizes W to bf16 right before the MMAC.
The prefill calls it for the projections of a layer (qkv, z, router, out, shared expert, alpha | beta) and for the MoE
expert jobs (gate | up with GLU, then down). The engine names no program: it calls `linear_metadata` or `jobs_metadata`.
Numbers: us a call, 1 cold call + 100 reruns in one runlist, y poisoned and checked, HW. TFLOP/s = 2 L N K / time.
A MoE round = all 256 expert jobs of one layer (top 8, random logits).

## 1. Programs

| program | kernel | design | mode | used for |
|---|---|---|---|---|
| `dqmm` | `dqmm.cc` -> `dqmm_panel_dyn.hpp` | `iron/dqmm_design.py` | use-once, L1-fed, run-time image. Built for K = `X_K` and an x block of `X_ROWS` rows. The call sets K (multiple of `K_PAD`), M tiles 1 / 2 / 4, GLU, panels | plain projections at L <= 128 (K 2048, 512), L <= 64 (K 4096, GLU); all MoE jobs |
| `dqmm_ab` | `dqmm_ab.cc` -> `dqmm_panel.hpp` (`BF16W`) | `iron/dqmm_design.py` | use-once, bf16 W, one panel of 64; K `AB_K` 2048, 2 M tiles | alpha \| beta |
| `dqmm_s` | `dqmm_s.cc` -> `dqmm_stream.hpp` + `asm/mm_steps.s` | `iron/dqmm_s_design.py` | stream, reuse, run-time image. The 4 cores of a column dequantize a W panel once into the mem tile; it replays it to the MMAC leaf. x of a group (256 or 512 rows) stays in the mem tiles. The call sets K, group, GLU, N, L | projections at the L where `plan()` takes it (most L >= 65 or 129) |
| `dqmm_k` | `dqmm_k.cc` -> `dqmm_panel_k.hpp` | `iron/dqmm_k_design.py` | streamed K, run-time image. x and W in parts of <= 4 chunks through the mem tile; fp32 sums stay in L1 over all K | K > `X_K`; plain calls of L <= 128 where `cost_k_us` wins |

- `plan()` (`host/dqmm_seq.hpp`) is pure on K, L, N, GLU. `cost_image_us`, `cost_stream_us`, `cost_k_us` are linear models
  (fit to 66 + 222 HW points: mean error 3.8 % / 1.9 %). `test_dqmm_plan` (CPU only) holds the choices. Model constants are in no code.
- GLU: a panel of W is 32 gate rows over 32 up rows; the kernel writes h = bf16(bf16(silu(gate)) x up); y is `[L_pad][N / 2]`.
- All images give the same y bits as the static programs they replaced. `dqmm_k` is bit-equal to `dqmm` (same MMAC order).
- MoE jobs: a job is 64 rows (2 M tiles) or 32 rows (1 M tile) of x against one expert; 1 to 64 jobs a call; W of job j is
  the buffer `w.arg + j`. The stream design has no job mode.
- Two images (L1-fed and stream-fed) are the limit: one image needs a run-time switch of the core DMA and mem tile BD chains
  (task mode; user U3: no single-program refactor now). `X_K` rule: multiple of `K_PAD` and 512, >= 4 chunks, <= 7680 (5-bit
  RTP field); the build STOPS with a message when the mem tile cannot hold it (at 128 rows `X_K` <= 5632) or for old keys.
- Entry points: `linear_metadata(K, L, N, glu, x, w, y)`, `jobs_metadata(K, glu, job_rows, n_jobs, N, x, w, y)`,
  `linear_rows(K, L, N, glu)`, `panel_metadata(L, x, w, y)` (`dqmm_ab`), `k_metadata(K, L, N, x, w, y, glu)`,
  `plan(K, L, N, glu, resident)`. `rerun` is set for `dqmm_s` and `dqmm_k`; the entry runs the image `dqmm` without rerun.
- Program memory (limit 16128 B; 11-17, `make package`): `dqmm` 15756, `dqmm_s` 10452, `dqmm_k` 11916, `dqmm_ab` 4032 B.
  Stack: no function needs more than 0x280 B; `STACK_BYTES` 4096.

## 2. Progress log

Shapes: qkv 8192 x 2048, qkv_attn 9216 x 2048, z 4096 x 2048, out 2048 x 4096, router 512 x 2048, shared gate | up
1024 x 2048 (GLU), down 2048 x 512, alpha | beta 64 x 2048. All rows with numbers: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 2.

| date | change | before -> after | why it helped |
|---|---|---|---|
| 11-10 | METHOD: 1 cold + 100 reruns, y poisoned | - | the old test could pass with a y not written |
| 11-10 | baseline: Peano port of FLM `dequant_mm`, 2 M tiles | qkv L 1024 3896 us (8.9 TFLOP/s); MoE L 1024 12.64 ms | - |
| 11-10 | MMAC staging overlap | qkv L 1024 3896 -> 3219; kb step 75.3 -> 36.2 cycles | staging ran after the MMACs |
| 11-10 | 4 M tiles (+ 2 M tile twins for L_pad 64) | qkv L 1024 3219 -> 2487 | one dequant serves 128 rows |
| 11-10 | flat dequant loop; `dqmm_ab` W multicast; GLU epilogue `aie::min(-g c, g c)` | qkv 2487 -> 2403; ab L 1024 168 -> 81; GLU L 1024 497 -> 374 | fewer fills; 3 of 4 W reads gone; `aie::abs` fp32 is scalar |
| 11-10 | FIX: `SLOTS` 4 -> 2 items in flight | qkv L 1024 2404 -> 2359 | guard against the hang (section 7) |
| 11-11 | `dqmm_s` (panel dequant once into the mem tile, stream-fed asm MMAC leaf, x of a group resident) | qkv L 1024 2368 -> 1140 (30.1 TFLOP/s) | dequant once for 512 rows; 64 MMACs in 69.8 cycles |
| 11-11 | x of a group read once for all columns | qkv L 1024 1140 -> 1082 (31.8 TFLOP/s) | 2 of 3 x reads gone |
| 11-11 | general `dqmm_s` programs (L 256, K 4096, K 512) | out L 1024 1212 -> 806; down 207 -> 123 | the same design for other K |
| 11-12 | two-pass dequant (MoE jobs first, then all programs) | MoE L 1024 9.34 -> 8.35 ms; 10.0 -> 8 cycles a word | one-pass loop was M slot bound |
| 11-12 | GLU in the stream design; engine switch | GLU L 1024 373.8 -> 253.0; 2048 tokens 55.9 -> 55.3 ms | dequant once for 256 / 512 rows |
| 11-12 / 13 | stages B, C, D: static programs -> run-time images `dqmm` and `dqmm_s` (K, M tiles, GLU, group, N, L set by the call) | 15 -> 3 programs; a fixed 3 to 10 us (image), 5 to 10 us (stream) a call (user accepted) | user rule: one op a kernel family |
| 11-13 | FIX cold start of `dqmm_s`: first op of all uCs a barrier | 12 of 20 cold starts wrong x -> 50 of 50 clean | minor uCs wrote before uC 0 was done (superseded by single uC 11-18) |
| 11-14 | `dqmm_k` (streamed K) | at L <= 128 faster at all 52 A/B points (median 0.78 x) | 1 round an item, rerun |
| 11-14 | final benchmark after `fill_idle` (no code change) | qkv L 1024 1047.6 -> 1097; MoE L 1024 8.41 -> 9.41 ms | stage D cost (images) |
| 11-17 | asm dequant leaf `dq_words` (`gen_dq_asm.py`, II 13 for 2 words) | 8 -> 6.5 cycles a word; jobs GLU L 64 x 32 1252.6 -> 1093.4; down L 64 x 32 640.5 -> 561.0; out L 2048 1578.7 -> 1475.3; qkv L 2048 2194.9 -> 2118.7 | M and V slot 13 / 13: slot bound |
| 11-17 | `per_column` off on Windows (`8af1e1f7c`, cert `kMajorUcsOnly`) | Linux 139 PASS both ways | 24-run chain exceeded the 4 KiB Windows command |
| 11-18 | single uC (`b3be78ff9`, user rule): all on uC 0, tokens to column 0 | not measured | per-column sequences hang at random |

## 3. Speed today

Final benchmark 2026-11-14 (1 cold + 100 reruns, median of 5 runs, median of 3 rounds; `../../BENCHMARK_2026-11-14.md`).
Before `dq_words` (11-17: -3 to -13 %) and before single uC. Engine entry (`linear_metadata`; `i` image without rerun,
`s` stream image with rerun), us a call:

| shape (N x K) | L 1 | L 64 | L 129 | L 257 | L 513 | L 1024 | L 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qkv (8192 x 2048) | 252.7 i | 252.9 i | 364.0 s | 557.7 s | 1058 s | 1097 s | 2180 s |
| qkv_attn (9216 x 2048) | 255.6 i | 255.7 i | 397.6 s | 611.8 s | 1177 s | 1207 s | 2404 s |
| z (4096 x 2048) | 150.5 i | 150.4 i | 202.8 s | 300.4 s | 574.6 s | 586.7 s | 1153 s |
| router (512 x 2048) | 76.0 i | 76.1 i | 49.0 s | 100.4 i | 132.4 s | 139.1 s | 267.9 s |
| out (2048 x 4096) | 178.6 i | 178.8 i | 204.4 s | 403.8 s | 599.0 s | 796.5 s | 1580 s |
| down (2048 x 512) | 61.0 i | 61.1 i | 55.6 s | 69.5 s | 177.3 i | 127.3 s | 242.0 s |
| shared gate\|up (GLU) | 80.6 i | 80.8 i | 81.7 s | 127.0 s | 232.3 s | 256.4 s | 505.2 s |

- With rerun the image is 25 to 30 us faster at L <= 64 (qkv 227.3, router 50.7, down 31.6, GLU 55.9).
- TFLOP/s at L 2048 (% of model `7 us + max(2 L N K / 59 TFLOP/s, DDR time)`): qkv 31.5 (54), qkv_attn 32.2 (55),
  z 29.8 (51), router 16.0 (34), out 21.7 (37), down 17.7 (43), GLU 17.0 (30).
- alpha | beta (`dqmm_ab`): L 1 .. 64 21.4, L 1024 83.7, L 2048 148.9 us.
- MoE round: L 256 8.09 ms (44 % of 3.58), L 1024 9.41 ms (44 % of 4.1).
- `dqmm_k` (11-14): K 8192 L 64 N 4096 428.3; K 16384 L 1024 N 2048 4367.3 us. At L >= 300 the resident images win 1.1 to 2.0 x.
- Numerics: cosine 1.0000000; rel L2 0 to 5.7e-5 (projections), 1.5e-4 / 1.9e-4 (MoE round). Limits: cos >= 0.99999, rel L2 <= 1e-3 (user).

## 4. What limits the speed now

- `dqmm_s` is core bound at 31 TFLOP/s (MMAC peak 59). Trace 11-11 (K 2048, panel 64 x 512 rows): 14.5 k cycles a core =
  dequant 3.8 k (26 %) + MMAC steps 2 x 4.9 k (68 %; 69.8 cycles a step = 64 + 5.8 stream stall) + 0.8 k waits.
- Model of `dqmm_s`: 7 us + per group (x load about 17 us + 12.1 us x panels of the fullest column). Whole groups only.
- `dqmm_s` GLU: the C epilogue is 36.75 cycles a row (17 % of the core cycles; slot bound about 15.5).
- MoE jobs: two bounds of the same size: the dequant word loop and the y write pattern (64 to 128 B runs at 1 to 4 KB stride).
  After `dq_words` (6.5 cycles a word, M and V slots full) a gain needs both. GLU L 64 x 32: no compute 1196 us, real 1093.
- `dqmm_ab`: DDR bound, 79 us against a floor of 41 us at L 1024 (model).
- Small L: the image entry runs without rerun (+25 us); the stream design runs whole groups (qkv L 1 365.7 us).
- Clock 1.2 GHz.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| One image for both paths (study, 11-12) | PM fits; core DMA, mem tile routes and BD chains differ (130 BDs a column) | needs task mode; keep two images |
| 4 M tiles for L_pad = 64 | qkv L 64 240 -> 360 | the 64 rows run twice; use 2 M tiles |
| M tiles stay in the accumulators | qkv L 64 230.1 -> 238.5; MoE L 256 +8 % | Peano saves all 64 accumulators around a call |
| Fused dequant + MMAC leaf (slot count) | a step >= 128 cycles (limit 90) | needs a new Q4_K order: format frozen (user) |
| x of a group read once a column | qkv L 512 574 against 543 | read x once for all columns |
| One-pass dequant with `1.0 x c'`; low pass with `vsel.8` | 11 and 5 bundles (worse) | register pressure; conditional pointer step |
| `aie::select` on 128 B, `load_unaligned_v` | scalar code | not in the dequant |
| Stream leaf for a MoE job | saves 2 k of 22 k cycles a panel | a job has one L block; lever is the dequant |
| Other C forms of the GLU epilogue | 4 rows a trip 36.75 is the best C form | Peano does not pipeline them; less needs asm |
| `SLOTS` 4 | not faster; 1 hang in 3 runs | keep 2 |
| y item order (11-17, DDR row order of y) | bit-exact; jobs GLU 1245 -> 1236, down +3 %; max `X_K` 5632 -> 5120 | reverted; apply only with a faster dequant |
| W on shim MM2S 2 (11-17) | hang (`wait_tcts` shim S2MM 0) | dropped |
| x mem tile send linear (probe) | 1196 -> 1156 us no compute | x read is not the bound |

## 6. Open items

1. Measure after single uC (11-18): `make test` and the 11-14 cases. The 11-13 estimate for all writes on uC 0 was +35 us a
   stream call (460 ops of 75 ns); check it.
2. `plan()` fit: router L 257 to 384 (+22 %), `down` L 513 to 640 (+15 %), router L 1 to 64 (+5 to 7 %). A new fit is the user's decision.
3. `linear_metadata` with rerun for the image (+24 to 30 us at L <= 64).
4. `dqmm_s`: dequant once a call, not once a group; stream stall 5.8 cycles a step (`mm_stream` leaf has 2.8).
5. MoE round: 64 jobs a call (-3 %, measured); dequant below 6.5 cycles a word needs fewer M + V ops; y write pattern.
6. GLU epilogue in hand asm (12 V ops a row; model -15 us at L 512). Small-L GLU: 3 cores dequantize while 1 does MMAC (model 48 us).
7. `dqmm_ab`: W resident for more L blocks, or fused with the qkv launch (same x).
8. N 8192 x K 512 on the stream image: 9 us a panel at L 1024 (862 us). Cause not known.
9. `dqmm_k`: GLU at L <= 128 not measured; x read again for each round of 4 panels; mem tile BD step encodings not checked against the KB.

## 7. Known faults and limits

- FINDING 1 (11-14, about 2000 NPU processes): a WARM runlist of MoE job calls can end in `ERT_CMD_STATE_TIMEOUT`
  (`HWSCH_FAILURE`). One call, one column, decided by the data of one job; only warm kernels; host load changes the rate; the
  old static programs hang too. A warm kernel that also reloads the core PM: 0 of 16. Not a fault of the call sequence; cause
  not proven (guesses: timing margin of this engineering-sample machine; PM state; firmware with the host wait mode).
  MITIGATION: run job calls as the engine does (`npu_dynamic_list`, cold kernels): `test_dqmm --moe L --jobs J --dyn 1`.
  Keep polling-wait or cold calls for a warm list of job calls. Detail: archive section 7.
- OPEN: intermittent hang (y token of one column does not come) seen 3 times in OLD programs (11-10, 11-12). Not seen in
  `dqmm_s*`. The 11-12 case had the signature of the uC-with-no-work platform fault, fixed in the launch library 11-14.
- Limits `dqmm` image: M tiles 1, 2, 4 (at most `X_ROWS` / 32); GLU only with 1 or 2 M tiles; K a multiple of `K_PAD`, at
  most `X_K`; N a multiple of 256.
- Limits `dqmm_s`: K a multiple of `K_PAD`, at most `X_K`; N a multiple of 64; x and y need `linear_rows` rows (groups of 256 / 512).
  The group must fit the 3 MiB mem tile (K 4096: 256 rows; K 2048: 512 rows).
- Limits `dqmm_k`: K a multiple of 256 (about 453 k at most: 22-bit W step); N a multiple of 64, at least 256. L free.
- `test_dqmm_limits` checks that each bad call stops with a message. `jobs()` with 0 jobs says "n_jobs 0: at least one job".
- Test: `make test ARGS=...` gives the options to all tests and their shapes differ: run one test by hand for options.
- `kernel/asm/mm_steps.s` and `dq_words.s` link into each kernel object.
- Trace: 4 traced cores overrun the 4 MiB buffer: trace 2 cores. Give `KERNEL_SRCS` (4x faster).

## 8. Engine change list

Done (2026-11-13): the engine calls `dqmm::linear_metadata` for each projection, `jobs_metadata` for MoE jobs and
`panel_metadata` for alpha | beta. It calls no `dequant` and no `mm`. Config keys: `AB_K`, `K_PAD`, `X_K`, `X_ROWS`, `STREAM_ROWS`.
1. x and y need `linear_rows(K, L, N, glu)` rows; rows past L are read and written.
2. Copy the package as one unit (`make copy`): 4 programs, `dqmm_seq.hpp` and the params headers. `dqmm_k` needs a new copy.
3. `kJobsPerCall` can start at 64 (`{64, 32, 16, 8, 4, 2, 1}`): -3 % a round.

## 9. How to build, test, trace; where the detail is

- `make -C dqmm/bf16 package | test | trace | dataflow` (`make -j12 AIECC_PAR=1 AIECC_J=3` runs aiecc in parallel).
- Tests (`host/`): `test_dqmm` (projections, MoE rounds; `--shapes --L --calls --moe --jobs --dyn`), `test_dqmm_img`,
  `test_dqmm_s` (`--first 1`: cold call only), `test_dqmm_plan` (CPU), `test_dqmm_k` (`--ab 0|1|2`), `test_dqmm_sweep`
  (`--mode lin|img|jobs --K --N --L --glu --rows --tiles --first`), `test_dqmm_limits`.
- `make trace TRACE_PROGRAM=<program> KERNEL_SRCS=<abs path>/dqmm/kernel/<program>.cc` (`trace_dqmm.cpp` has `dqmm`, `dqmm_ab`).
- `config.toml`: `AB_K` 2048, `K_PAD` 512, `X_K` 4096, `X_ROWS` 128, `STREAM_ROWS` 256.
- Asm: `kernel/asm/gen_dq_asm.py` -> `dq_words.s`; `gen_mm_asm.py` -> `mm_steps.s` (copy of the `mm_stream` leaf).
- Detail: [README.md](README.md), `../../redesign/matmul_quant/REPORT.md`, `../../redesign/notes_archive_2026-11-12/dqmm_NOTES.md`,
  the docstring of `iron/dqmm_k_design.py`.

---

# dqmm_mxint8 — notes

MXINT8 version of the prefill op dqmm (BRIEF <work>/r2/mxint8/BRIEF.md, proposal rev 8 `../../../MXINT8_ENGINE_PROPOSAL.md`).
y[L x N] = x W^T. x and y are MX36 (36 B for 32 values: 4 x [E][8 int8], proposal §2). W is Q4_K in DDR (frozen format).
Optional GLU (silu, act code 2) on interleaved gate/up panels: h = bf16(bf16(silu(g)) u), then MX36.
Tolerance (user, 2026-11-25: mx ops need not be bit-exact): `mxint8_ref::check`, cos >= 0.999, rel L2 <= 3e-2.
The sections after "Design" up to "Wave 1" are history: they measured x MX33 and y bf16 (bit-exact then).

## Design
- Two programs; `dqmm_mxint8::plan()` picks one per call (as `dqmm::plan()`), see "Wave 1".
- dqmm_mx: 12 cores, single uC sequence. An item is one L block (64 or 128 rows) against R rounds; a round gives a
  64-wide panel to each core of a column. The fp32 sums stay in L1 over all K chunks (`mx_leaf`).
  A K above X_K, or `--prog k`: x goes through the mem tile in K parts (one program, no own image).
- dqmm_mxs: the stream image (dqmm_s structure). A core converts its share of a panel to W36 once; the mem tile
  broadcasts W36 to the 4 cores of a column; each core has its own 256-row L block of x. Sums in registers (`mx_leafs`).
- Each K chunk (256 k): Q4_K -> W36 convert (`mx_cvt` asm + `chunk_scales` C), then the MX MMAC.
- Device convert model (the CPU reference uses the same): a = bf16(S·s), c = bf16(M·m), c' = fp32(c − 128a),
  w = fp32((128+q)·a + c'), then the HW quantize to MXINT8 per 32 k.
- Sizes in `config.toml`: K_PAD 512, X_K 4096, X_ROWS 128, STREAM_ROWS 512 (mxs x store).

## Files
- `iron/dqmm_mx_design.py`, `iron/dqmm_mxs_design.py` designs + params headers. `host/dqmm_mxint8_seq.hpp` sequences
  (`dqmm_mx`, `dqmm_mxs`) and `dqmm_mxint8` (plan, linear_rows, linear_metadata). `host/test_dqmm_mxint8.cpp` test.
- `kernel/dqmm_mx.cc`, `kernel/dqmm_mxs.cc` core loops; `kernel/dqmm_mx_cvt.hpp` convert of a chunk.
- `kernel/asm/gen_leaf36_asm.py` -> `mx_leaf.s` (`acc`) and `mx_leafs.s` (`regs`): MX36 MMAC leaves, 288 cyc per
  64x64x256 tile (generator). Regenerated 2026-11-25: identical to the checked-in files.
- `kernel/asm/gen_cvt_asm.py` -> `mx_cvt.s`: Q4_K -> MXINT8 convert, II 15, 1252 cyc per chunk (C version: 3070-3500).
  It sets crunpacksize 0 and crf2bconvebs 2. Pointers a2 + 7 and c2 + 6 match its address schedule.
- `kernel/asm/gen_glu_asm.py` -> `glu_asm.s`: GLU tail `mx_glu` (`dqmm_mx`, II 14) and `mx_glus` (`dqmm_mxs`, II 13),
  4 rows a ZOL trip. Table `GLU_TBL` and the externs are in `dqmm_mx_cvt.hpp`.

## Results, x MX33 / y bf16 (HW 2026-11-25, `--calls 20`, min of 3 alternating runs, µs). bf16 = dqmm_img.
"before" = 2026-11-24 build (R fixed at 2). "after" = run-time R (see Balance). Same session, A/B alternated.
| Case (K, L, N) | MX before | MX after | bf16 |
|---|---|---|---|
| K2048 L128 N2048 | 113.8 | 95.8 | 129.0 |
| K2048 L100 N2048 | 114.9 | 95.3 | 128.8 |
| K2048 L64 N2048 | 88.3 | 73.4 | 88.9 |
| K2048 L33 N2048 | 87.4 | 73.6 | 88.7 |
| K2048 L1 N512 | 49.9 | 39.8 | - |
| K512 L128 N2048 | 47.1 | 44.3 | 55.2 |
| K512 L64 N2048 | 40.0 | 37.8 | 39.3 |
| K4096 L100 N2048 | 201.7 | 161.2 | 229.7 |
| K4096 L64 N2048 | 151.3 | 122.8 | 152.0 |
| K1536 L192 N2048 | 126.2 | 126.2 | - |
| K2048 L256 N2048 | 158.2 | 157.1 | - |
| glu K2048 L64 N1024 | 57.4 | 57.7 | 58.9 |
| glu K2048 L1 N1024 | 57.6 | 57.8 | 59.3 |
| glu K2048 L200 N2304 | 229.2 | 180.1 | - |
| mixed runlist, mx set (42 calls, per call) | 111.0 | 96.6 | - |
| mixed runlist, img set (51 calls, the 17 cases of dqmm_img) | - | 79.8 | 98.6 |
- `--set img` runs the 17 cases of `dqmm/bf16/host/test_dqmm_img.cpp`. On that set each case is MX <= bf16
  (K2048 L192 158.3 vs 178.9, K1536 L100 80.1 vs 105.0, glu N2304 L64 82.0 vs 97.6, K512 L64 37.8 vs 39.3).
- The old "mixed is 10 % slower" (110.8 vs 100.7) compared two different case sets. The mx set holds heavier cases.
- Final `make test` (DQ_SKIP removed): 14 cases, 0 FAIL, mixed 97.0 µs/call PASS; times within 1 µs of "after".
- All plain cases bit-exact (0 differ). GLU vs MX ref: rel L2 <= 6e-5, cos 1.0000000. Mixed runlist hashes PASS.
- Quality vs the bf16 op: plain rel L2 about 1.07e-2, cos 0.99994; GLU rel 1.6e-2, cos 0.99987.
- PM: largest image 11560 B (4568 B free). The change is host-only (runtime sequence).

## Balance: rounds per x fill (R) at run time (2026-11-25)
- An item is (L block, R rounds); the mem tile sends one x fill R times. With R = 2 at N 2048 there are 4 items on
  3 columns, so the busiest column did 4 rounds instead of 3 (25 % waste). N 512 used 1 column.
- `sequence()` picks R = 1 when it gives the busiest column fewer rounds, else R = X_REPLAYS (2). The x fill lock
  release (BD word 2), x_free (2R) and the x send BD chain (every BD or every 2nd BD) are set per call.
- R = 1 gives a column an odd panel count. The mem tile y S2MM 2-slot chain then ends at slot 1, while the y MM2S
  restarts at BD 0 each call: the next call mixes rows. Fix: at the call end, only for a column with an odd panel
  count, reset the 4 y S2MM channels, set `dqmx_mt_yfree_c_r` to 2 (the reset drops the slot it holds) and start at BD 0.
- A reset at the call start for all columns hung (ERT timeout on the rerun: y_free not reset) and, once fixed,
  cost 2-4 µs in R = 2 calls. The call-end form costs nothing in R = 2 calls.

## Bound (HW split 2026-11-25, DQ_SKIP build, cycles per 256-k chunk per core, K4096 minus K2048)
- L64: about 2400 cyc. chunk_scales (C) about 280, mx_cvt about 1130, leaf + x feed about 670 per M tile
  (bench leaf 288), about 320 rest (locks, waits).
- Feed floor (all compute skipped): 1316 cyc at L64, 1474 at L128: W from DDR + x feed. So the op is core-bound,
  by about 1.8x over the feed floor.
- The 2nd M tile adds about 830-860 cyc, mostly leaf time (skip-all adds only about 160 for the x feed).
- Fixed cost per call: about 22 µs (launch, fill, drain, sequence).

## Open items
1. mx_cvt (1130 cyc) is the largest part. Fewer ops per chunk or a convert shared by more M tiles.
2. Leaf in place costs about 670 cyc per M tile vs 288 in the bench: find the stall (acc load/store, x lock).
3. chunk_scales to asm (about 280 cyc).
4. The fixed cost of about 22 µs per call dominates small K (K512).

## mxs (stream program) - agent A, 2026-11-24

**Design.** 12 cores (3 columns x 4). The 64-row panels are interleaved over the columns. A core converts its `fill`
Q4_K chunks of a panel to W36 (mxint8, 36 B per 32 values) once per panel (`mx_cvt` asm + `chunk_scales` C) and sends
them to the mem tile. The mem tile broadcasts W36 for each K chunk to the 4 cores of the column, with the x of each
core's own L block (256 rows). The fp32 acc stays in registers (`mx_leafs`). y goes out at the last chunk. A group has
`lb x 256` rows of x in the mem tile (`lb = group_lb(k, L)`, 1..LB_MAX 4). GLU runs `glu_rows`. Bit-exact vs the CPU ref.

**Option A (lead plan: P = 4 adjacent panels per column, 512 B y drain runs): rejected.** Implemented, bit-exact,
A/B back to back, 9 rounds, median us (base / A):
K1024 L512 N8192 444.6 / 458.6; K2048 L256 349.9 / 380.5; L512 552.6 / 549.3; L1024 922.8 / 952.7; L2048 1727.6 / 1753.9;
K2048 L512 N2048 187.2 / 210.7; L64 N2048 126.1 / 137.0; L1 N512 73.7 / 85.3; glu L200 N2304 155.3 / 167.9.
A adds about 11 us fixed cost (about 130 more slow ops a call: per-(r,s) y_free set_lock_value, drain maskwrites,
core y length maskwrites) and gives no drain gain at large L. Reverted. Code kept in `<work>/r2/mxint8/opt/A/{design.py,seq.hpp}.optA`.

**Bound (verified 2026-11-24, HW skip probes, K2048 N8192, us).**

| Probe | L1024 | L2048 |
|---|---|---|
| none skipped | 970-983 | 1691 |
| leaf skipped | 981-990 | 1759 |
| cvt skipped | 1107 | 1892 |
| both skipped | 966-990 | 1770 |

Compute is not the bound. The bound is the feed (DMA / lock) path: about 650-690 cyc per (chunk x L block) step, vs
288 cyc stream ideal (x 16896 B + W36 18432 B a step on 2 S2MM at 64 B/cyc). The convert amortizes to about 78 cyc/step
(K2048, lb 4). Open: the cause of the slow feed. Suspects: lock / BD switch latency with 2-slot ping-pong, and the W
broadcast that couples 4 cores (the slowest core sets the pace). Next step: a `make trace` of one core's S2MM ports.

**Times vs bf16 dqmm (K2048 N8192, us, min of 2 runs, --calls 20, 2026-11-24).**

| L | bf16 dqmm | mxs | mxs / bf16 |
|---|---|---|---|
| 256 | 379.8 | 349.3 | 0.92 |
| 512 | 586.8 | 533.6 | 0.91 |
| 1024 | 1095.0 | 907.1 | 0.83 |
| 2048 | 2061.4 | 1732.5 | 0.84 |

Raw: `<work>/r2/mxint8/opt/A/final_vs_bf16.txt`. Both PASS (mxs bit-exact vs its CPU ref, bf16 cos 1.0).
Other shapes (mxs, us): K1024 L512 N8192 438.5-444.6; K2048 L512 N2048 184.5-187.2; K2048 L64 N2048 126.1;
K2048 L1 N512 73.7; glu K2048 L200 N2304 155-157. Old `mx` program: L64 201.3, L256 496.2, L1024 1808.5, L2048 3555.3.
Fixed cost: about 22 us a call (open).

**PM (verified 2026-11-24, build log).** dqmm_mxs largest image 10612 B (5516 B free). dqmm_mx 11560 B (4568 B free).

**Hot loops (for agent G, MoE mxint8).**
- `mx_cvt` (Q4_K -> W36) asm, II 15: about 1130-1252 cyc per chunk in place.
- `chunk_scales` C: about 280 cyc per chunk.
- `mx_leafs` leaf: 288 cyc in a bench, about 670 in place (feed-bound, not compute-bound).

**Tests.** `build/test_dqmm_mxint8.exe --package build/pkg --prog mxs --calls 20 [--cases K:L:N:glu,...]`.
`DQMM_ROUNDS=n` prints a sorted `times:` line. Matrix 14 cases 0 FAIL. Mixed runlist 42 calls 128.1 us/call PASS.

## mxs feed work - agent G, 2026-11-24

**Trace.** `make trace` built, but the run failed in XRT ("Failed to detach BO 2 ... err=-22"); no trace data (open,
trace infra). The trace hooks are removed again. Analysis from the BD programs instead (verified by A/B below):
- The old x path cost about 384 DMA cycles a step: the mem tile MM2S sent x as [row 64][kp 2][33 words] and the core S2MM
  re-ordered it to [kp 2][row 64][33] (128 runs of 132 B, not 64 B aligned) + W36 288 = 672, close to the 650-690 measured.
- The sequence loaded the whole x of a group (both sources, all LB blocks) and waited for its tokens before it started W.

**Change kept: x pre-layout in the mem tile.** `MT_S2MM_X[s]` stores each 64-row block as [chunk][kp 2][row 64][33]
(one 4D BD, iteration over the blocks of a source); the QX MM2S x send and the core S2MM are linear; the Q4_K send is 4D
(F, 2, 2, 1056) so each run is 64 B aligned. Host `mem_writes` programs the same BD (8 x writes a source, was 5).
Bit-exact: `make test` 14 cases 0 FAIL, mixed runlist PASS.

**Tried and rejected: x gate lock (v1).** A mem tile lock `x_ready[s]` released by the S2MM_X BD once a block; each
core x send starts with a 16-word gate BD that acquires 2 slot + r % 2 + 1; the host waits for SHIM_X after it issues W/Y.
Bit-exact, but A/B mixed: -3 % at L512, -1 % at L2048, 0 at L256/L1024, +4.7 % at L1 N512, +1.6 % at K1024. Reverted.
Code: `<work>/r2/mxint8/opt/G/v1/` (patch_design.py, patch_host.py).

**A/B (back to back, 5 rounds, median us; base = agent A, new = kept, v1 = gate).** Raw: `.../opt/G/ab2.txt`, `ab1.txt`.

| K:L:N:glu | base | new | v1 | bf16 dqmm | new / bf16 |
|---|---|---|---|---|---|
| 2048:256:8192 | 345-369 | 340.7 | 339.7 | 379.8 | 0.90 |
| 2048:512:8192 | 550.6 | 542.4 | 525.0 | 586.8 | 0.92 |
| 2048:1024:8192 | 909-952 | 893-905 | 903.1 | 1095.0 | 0.82 |
| 2048:2048:8192 | 1731.6 | 1719.3 | 1702.7 | 2061.4 | 0.83 |
| 1024:512:8192 | 437.5 | 449.9 | 457.2 | | |
| 2048:512:2048 | 183.3 | 180.3 | 180.5 | | |
| 2048:64:2048 | 125.4 | 124.6 | 124.7 | | |
| 2048:1:512 | 73.4 | 72.8 | 76.2 | | |
| glu 2048:200:2304 | 155.0 | 154.7 | 154.1 | | |

K1024 L512 is noisy run to run (393-450 in both builds). The gain of the pre-layout is 1-2 % (up to 6 % at L1024 in ab1):
the x re-order was not the main limit. The feed bound (about 650 cyc a step vs 288 ideal) and the about 22 us fixed
cost a call stay open. Next: a working trace (fix the BO detach in the plain-XRT trace runner), then look at the W36
broadcast lock pace (the slowest of 4 cores sets the step) and at the per-group shim waits.

**PM (build log 2026-11-24).** dqmm_mxs largest image 10612 B (5516 B free), unchanged.

## Wave 1: MX36 x / y, plan() - agent dqmm, 2026-11-25

**Change.** x is MX36 (36 B / 32 k, the layout of the leaf: one 64-row step is 72 B a row, 4 B aligned). y is MX36
(plain: fp32 acc -> MX36 with `fifo_st_push_conv`; GLU: h in bf16, then MX36). The leaf generator is
`gen_leaf36_asm.py` (`acc` -> `mx_leaf.s`, `regs` -> `mx_leafs.s`), 288 cyc a chunk. The y epilogue loops are
unrolled by rows (`GLU_ROWS`). Test on tolerance (user 2026-11-25). PM: dqmm_mx 11212 B, dqmm_mxs 10712 B (build log).
Interface as the twin `dqmm`: namespace `dqmm_mxint8` in `host/dqmm_mxint8_seq.hpp`. `--prog auto` is the test default.

**plan() cost model (fit on HW grids, weighted least squares on 1/t, <work>/r2/mxint8/w/fit.py).**
- mx: 26.28 + P (1.309 + kc (1.394 + mt 0.733 + glu 0.456)) us; P = panels of the busiest column (same logic as
  the sequence), kc = 256-k chunks, mt = M tiles. Error: rms 6 %, max 14 %.
- mxs: 15.98 + groups (15.98 + busiest (1.759 F + lb (2.239 + kc 0.420 + glu 1.376))) us, x 1.2 when
  (glu ? N/2 : N) % 8192 == 0. Error: rms 6 %, max 18 %.
- K > X_K: only mx with K parts. `resident = true` refuses it. mxs needs K % K_PAD == 0, N % 64 == 0, `check()`.

**Results (HW 2026-11-25, `--calls 20`, us).** mx / mxs = one program forced; base = mxs at x33 / y bf16.
| K:L:N:glu | mx | mxs | base mxs | auto (pick) |
|---|---|---|---|---|
| 512:64:2048 | 40.6 | 82.4 | 80.9 | 40.0 mx |
| 512:256:2048 | 66.5 | 88.8 | 82.7 | 66.2 mx |
| 512:512:2048 | 115-142 | 122-143 | 111.0 | 114-140 mx |
| 1024:256:2048 | 99.5 | 93.5 | 91.6 | 94.0 mxs |
| 2048:128:2048 | 100.0 | 128.7 | 126.5 | 99.3 mx |
| 2048:256:2048 | 162-190 | 129-152 | 126.6 | 130-153 mxs |
| 2048:512:2048 | 292.8 | 211.3 | 181.6 | 209.9 mxs |
| 4096:128:2048 | 189.2 | 203.7 | 201.8 | 188.7 mx |
| 4096:512:2048 | 514.1 | 307.3 | 323.0 | 328.2 mxs |
| 2048:128:4096:1 | 209.1 | 255.6 | 242.6 | 208.0 mx |
| 2048:512:4096:1 | 603.2 | 420.4 | 379.5 | 420.0 mxs |
| 2048:128:8192 | 320.3 | 414.2 | 338.8 | 299.3 mx |
| 2048:1024:8192 | 1878.2 | 1288.4 | 907.4 | 1261.1 mxs |
| 6144:128:2048 / 8192:64:2048 | | | | 239.2 / 225.6 mx (K parts) |
- Full auto run: 40 cases 0 FAIL, mixed runlist 120 calls PASS. Raw: `<work>/r2/mxint8/w/{g_mx,g_mxs2,g_base,g_auto,ab_auto}.txt`.
- The pick is within the run-to-run noise of the faster program in all grid cases. Noise: the same program and case
  gives two levels about 15-20 % apart between runs (K512 L512 mx 115.5 / 142.0, K2048 L256 mxs 129.3 / 151.7). Open.
- Quality vs fp32 ref: cos >= 0.99993, rel L2 <= 1.2e-2 (GLU included).

**Limit: y write at N % 8192 == 0 (mxs).** y rows are MX36; a 64-wide panel piece is 72 B, not 64 B aligned. When the
y row stride (N/32 x 36 B) is a multiple of 1 KiB the pieces of all rows hit the same DDR lane: +15-40 % vs N - 64
(K2048 L1024 N8192 1248 vs N8128 882; L512 N16384 1122 vs N16320 966). Wave 1b (below): a rotated panel order per column cuts it to +14..22 %.
At other N, mxs is +3-6 % vs base (more y bytes per row piece, unaligned).

**Open.** (1) Closed in Wave 1b: rerun for all programs. (2) The 15-20 % bimodal noise. (3) The N % 8192 y-lane limit: a padded y
row stride (N + 64) in the engine would remove it. (4) The open items of the sections above stay.

## Wave 1b - agent W1b-dqmm, 2026-11-25
Raw logs: `<work>/r2/mxint8/w/W1b-dqmm/`. Times in µs, `--calls 20`.

**y DDR lane (user decision 20).** Lane = (addr >> 8) & 3. At y row stride % 1 KiB == 0 (plain N % 8192, GLU N/2 % 8192) all
row pieces of a panel hit one lane. Proof (test-only padded stride, removed): K2048 L1024 N8192 1259.5 -> 904.2 with
stride + 256 B (N8128: 879). No stride padding (user). Fix in the op: `dqmm_mxs::sequence` rotates the panel order
per column, so the 3 columns write different lanes. K2048 L1024 N8192 1312 -> 1021..1096 (N8128 878..902), L2048 N8192
1939..1972 (N8128 1709), L512 N16384 1062..1179 (N16320 965..988). Rest gap +14..22 %: needs several panels in flight per
column (open). `kSYAlias` refit to 1.18 (verified 2026-11-25, HW).

**Rerun for all programs (decision 19).** `dqmm_mx` rewrites its BDs and ends with the y chains at BD 0; the core rings
stay in step. HW 2026-11-25, `--rerun 1`: sets mx, img, k, mxk and 7 odd-panel cases (L 1, 17, 33, 100, 200, 300; glu;
`--calls 50`) 0 FAIL, mixed PASS. Gain at small L: -15..25 µs a call (img mixed runlist 102.5 -> 82.6 µs/call;
K512 L64 N2048 65.2 -> 39.4; glu L1 N1024 80 -> 58). `linear_metadata` sets `rerun = true` on all paths.
`iron/dqmm_mxs_design.py`: BD_GROUPS 3 (5 ids a group).

**Bound (decision 22), skip probes on mxs (DQ_SKIP build, removed), µs:**
| Case | none | skip cvt | skip leaf | skip rows | skip all |
|---|---|---|---|---|---|
| K2048 L1024 N8128 | 877 | 806 | 780 | 835 | 757 |
| K2048 L2048 N8128 | 1708 | 1502 | 1417 | 1602 | 1357 |
| K2048 L1024 N8192 | 1017 | 1005 | 1014 | 1037 | 1060 |
| K2048 L1024 N2048 | 306 | 276 | 252 | 312 | 248 |
| K4096 L1024 N2048 | 557 | 472 | 435 | 548 | 322 |
| glu K2048 L1024 N1024 | 282 | 247 | 238 | 200 | 163 |
- N8192: y write bound (compute does not matter). N8128: feed bound (skip all = 79..86 %). K4096: compute shows (58 %).
- The 288-cycle leaf is at its slot bound (hand asm). The largest exposed non-leaf cost is `glu_rows` (GLU -26..29 %).
- `glu_rows`: 177 bundles per 4 rows, not modulo scheduled. One Newton step for 1/(1+e) instead of two: 115 bundles,
  GLU -10..12 % (L2048 N1024 468 -> 416, L512 N4096 412 -> 374, L1024 N16320 2386 -> 2109), rel L2 1.10e-2 -> 1.20e-2
  (sigmoid rel err 0.35 %, below MX int8). Kept in `dqmm_mx.cc` and `dqmm_mxs.cc`. `abs(g)` instead of min(): 386
  bundles (scalarized), rejected. Hand asm of `glu_rows` is the next lever (open).

**Noise (`DQMM_ROUNDS=10`, mxs).** Two levels inside one process: L1024 N2048 298..304 / 323..326 (+7 %), L2048 N8192
1829..1864 / 1897..1949. The same BOs in all rounds, so not the buffer place. Cause not found (DDR or clock state?). Open.

**vs old bf16-y mxs.** Non-alias N8128 877 vs old 882..905: no slowdown. The old 3-6 % was the alias case.

**Final (HW 2026-11-25):** sets mx 14, img 17, k 6 (`--prog k`), mxk 14, L sweep 9: 0 FAIL, mixed PASS.
PM: dqmm_mx 11052 B, dqmm_mxs 10584 B.

## Wave 2: MoE jobs path - agent W2-dqmm, 2026-11-25
Raw logs and patch scripts: `<work>/r2/mxint8/w/W2-dqmm/`.

**API (as the twin `dqmm`).** `jobs_metadata(k, glu, job_rows, n_jobs, N, x, w, y)` (or with a `Shape` from
`job_shape(k, glu, job_rows)`), `jobs(seq, s, n_jobs, N, x, w, y)`. A job is 64 or 32 rows of x against its own
weight (job j reads `w.arg + lb`). `Shape::job_rows` 0 = linear. Program `dqmm_mx` only; `rerun = true`.
- A 32-row job sends its 32 x rows once (wave 4, see below). `dyn_writes` sets the length of the 8
  mem tile y MM2S BDs in every call (32 or M rows), so a 32-row job writes only its 32 rows.

**Test.** `test_dqmm_mxint8 --set none --moe 64,256,1024,2048,4096 [--jobs 32] [--iters 5] [--dyn 0|1]`, as the
twin: top-8 of 256 experts from random logits, gate|up (GLU, N 1024, K 2048) then down (N 2048, K 512), 64-row
jobs then 32-row jobs. Every 37th pool row: h and y vs the fp32 MX path (`convert_w` + `mx_matmul`), y vs
`cpux::expert_ffn` (bf16 op). Time: 1 cold run + `--iters` reruns, y poisoned, hash equal to the first run.
`--shapes` (qkv, qkv_attn, z, router, out, shared_gu, down) runs the model linear shapes at `--L`.

**Results (HW 2026-11-25, runlist, ms a round, best of 5).** All PASS, 0 runs differ. h vs fp32 cos 0.99994,
rel L2 1.2e-2; y vs fp32 rel L2 1.0e-2; y vs bf16 op rel L2 1.5-1.7e-2, cos 0.99987.
| L | mx | twin bf16 | mx vs twin |
|---|---|---|---|
| 64 | 8.21 | 6.53 | +26 % |
| 256 | 9.18 | 7.10 | +29 % |
| 1024 | 9.30 | 8.23 | +13 % |
| 2048 | 13.51 | 12.60 | +7 % |
| 4096 | 22.85 | 21.85 | +4.6 % |
- Core-bound: L64 reads about 413 MB of W a round (50 GB/s mx, 63 GB/s twin; DDR ceiling 137).
- The twin (exe of 11-18) hung once (timeout, core dump) with all 5 L in one process; one process a L passed.

**Trace (`make trace`, 6 GLU jobs, K 2048, N 1024, cores 0,2 / 0,3).** Knobs: TRACE_K, TRACE_N, TRACE_GLU,
TRACE_JOBS (env); host `host/trace_dqmm_mxint8.cpp` (plain XRT, checks rows vs fp32). Issue 96 %, stalls LOCK 273,
MEMORY 7292 of 188009 cyc. Cycles per 256-k chunk (64 chunks):
| Part | cyc | Note |
|---|---|---|
| convert (chunk_scales + mx_cvt) | 1442 | mx_cvt loop 63 trips x 16.4 (bound 14, MEMORY 1.44 a trip) |
| leaf call | 716 | MMAC body 288 (slot bound 256), acc load 128 vlda + store 128 vst + rest |
| glu_tile (gate\|up only) | 244 | 122 per 4 rows, slot bound 66 (M) |
- `make_pick` (init only, 32 x 1141 cyc) shows in the trace because the trace starts at core load.
- VLDB cannot load cm registers (KB isa rule-1067, dst mWb): the acc load stays at 1 a cycle on slot A.
- Trace build: Python refuses a stride of 0 (the GLU y uses a pitch of 2 y rows); no launch_routes in trace mode.

**Wave 2 results (verified 2026-11-25, HW run + make trace; all hashes equal the base log, 14 cases 0 FAIL).**
- Step 1: the MoE leaf keeps its sums in registers when M tiles = 1 (`mx_leaf` acc mode with load/store flags),
  and `mx_scales.s` (asm, 230 cyc, dmb28..31) replaces the C `chunk_scales`. Convert 1442 -> 1375 cyc a chunk
  (`mx_cvt` 1119 + `mx_scales` 256), leaf 716 -> 470, glu_tile 248.
- Step 2: `mx_cvt` II 14 has no schedule. `schedule()` finds slots, but `allocate()` fails: the vmac/vmul scalar
  pairs must be in r0..r7 (pool r2/r4/r6) and their lifetimes do not fit (8 seeds x 100k tries, nS 2..4). Gain was <= 3 %.
- Bank pins in `iron/dqmm_mx_design.py`: W and y bank 0, x_i and qw_i bank 1+i, scale 1, pick 2, acc 3. Before,
  W and qw0 shared bank 0. MEMORY stalls 6063 -> 4102 for `mx_cvt`; core 185950 -> 182428 cyc (-1.9 %).
- `GLU_ROWS` 8 is worse: glu_tile 15850 -> 22947 cyc. It stays 4.
| L | mx before | mx now (best / median) | twin bf16 | now vs twin |
|---|---|---|---|---|
| 64 | 8.21 | 7.52 / 7.56 | 6.53 | +15 % |
| 256 | 9.18 | 8.38 / 8.86 | 7.10 | +18 % |
| 1024 | 9.30 | 8.91 / 8.96 | 8.23 | +8 % |
| 2048 | 13.51 | 12.37 / 12.68 | 12.60 | -2 % |
| 4096 | 22.85 | 20.41 / 20.83 | 21.85 | -7 % |

**Open (wave 2).** a) DONE in wave 4 (32-row leaf, below).
b) glu_tile hand asm (-112 cyc a chunk on gate|up). c) Faster convert (open items 1, 3).

**Wave 4: 32-row leaf (verified 2026-11-26, HW run; all hashes equal the base log; 14 + 6 (set k, prog mxk) cases
0 FAIL; --moe with --jobs 32 and --dyn 1: hashes equal).**
- A 32-row job sends 32 x rows once. The mem tile x send BDs get D1 wrap 32 (word 9, bits 30:19, maskwrite in
  `dyn_writes`; `sequence()` writes M back after its last wait, so other calls stay as before). A core x slot (64-row
  BD, [row 64][step 4] -> [step 4][row 64]) then holds 2 chunks: step s = [chunk A rows 32][chunk B rows 32].
- RTP M tiles 0 = one 32-row tile. The kernel takes the x slot at the even chunk and frees it after the odd chunk
  (K_PAD 512: the chunk count is even). glu_tile / plain_tile take the row count.
- `mx_leaf32.s` (`gen_leaf36_asm.py out.s acc 32`): 16 x pops a step, then `padda [p1], m0` (m0 = 2304, saved in r22)
  jumps over the other chunk (the FIFO is empty after 16 pops + 2 fills). No load path. Body 164 cyc a chunk
  (41 cyc a step, bound by the za staging window), prologue 53; mx_leaf: 288 + 115. Size 2316 B; dqmm_mx PM 13360 B.
- `padda` immediate range is [-512, 511]; `mova m1, #2304` truncates silently: use `movxm`.
ms per round, best of the run (--moe; L4096 median 20.71 vs 20.83 before):
| L | before | 32-row leaf | same, --jobs 32 | twin bf16 |
|---|---|---|---|---|
| 64 | 7.49 | 6.41 | 6.39 | 6.53 |
| 256 | 8.37 | 7.15 | 7.16 | 7.10 |
| 1024 | 8.47 | 7.91 | 7.98 | 8.23 |
| 2048 | 12.28 | 11.91 | 11.84 | 12.60 |
| 4096 | 20.36 | 20.68 | 20.09 | 21.85 |
- glu_tile hand asm: not done. Upper bound (glu_tile removed, wrong bits): 6.14 / 6.88 / 7.41 / 11.00 / 18.66 ms
  at L 64 / 256 / 1024 / 2048 / 4096 (-4 % to -10 %). The M slot bound (66 of 122 cyc per 4 rows) caps the gain at about 2-4.5 % (46 % of that); the chain is about
  60 cyc deep and there are 8 y registers, so a 66-cycle schedule needs cm parking moves on the same slot.
  C variants are slower: GLU_ROWS 2: 84 cyc per 2 rows, 1: 79 per row; a 2-pass split (sig pass, then mul + push)
  is not pipelined by Peano (61 cyc per row). Peano latencies from the unpipelined pass (for a later asm): vlda acc
  -> vconv.bf16.fp32 6, -> vconv.fp32.bf16 3, -> vmul 1, vmul -> vmin_ge 6, -> vadd 1, -> vexp2 6, -> vadd 1,
  -> vmsc 4, -> vmsc 4, -> vmul 4, -> vmul 4, -> vsel 6, -> vmul 1, -> vconv.bf16 5, -> vst 3; vmul bf16 -> vconv 5,
  -> vmov x 4, -> vconv.fp32.bf16 acc 1, -> vconv.mxint8 3, -> vst.push 3.
- Convert is now about 80 % of a 32-row chunk (mx_scales 256 + mx_cvt 1119 of about 1700). The pinned banks are
  nearly full (bank 1: x0 + qw0 + scale = 30976 B; acc 32 KB in bank 3), so moving the scale buffer off the qw0 bank
  (to cut the mx_cvt MEMORY stalls, about 90 cyc a chunk) was not tried.

## bf16 y option - 2026-11-26
Request: the MX engine needs MX36 x / bf16 y at the attention qkv (N 9216), the router (N 256) and `project()`.
**Design.** One run-time RTP bit (YBF), one op, one `plan()`, rows unchanged.
- dqmm_mx: bit 15. `panel()` rounds the fp32 sums to bf16 (`bf16_half`, noinline) in 32-row halves.
  A half uses 1024 of the 1152 words of the y slot. The mem tile has 8 more MM2S BDs (ids 8..15,
  `MT_Y_BF16_BD0` = 8; acquire/release 2, len 2048, sizes [2,1024], strides [1152,1]). The sequence
  starts these BD ids when y is bf16.
- dqmm_mxs: bit 14. The kernel skips `mx_rows()`. The y slot grows to `Y_STAGE_WORDS` (2048 words).
- `host/dqmm_mxint8_seq.hpp`: `y_bf16` (default false) on `dqmm_mx`, `dqmm_mxs` and `dqmm_mxint8::linear_metadata`.
  GLU + bf16 y throws. Why not a second op: the K loop, convert and leaf are the same; only the epilogue differs.
- PM .text: dqmm_mx 13904 B (total 14618), dqmm_mxs 10192 B (total 10884), limit 16128.
**HW results (verified 2026-11-26, HW run).**
- MX36 y is bit-exact against the build before the change (DQMM_HASH, 0 differ): --set mx 14/14, img 17/17,
  k 6/6, mx --prog mxs 14/14, img --prog mx 17/17, --moe 128,1024 identical.
- `--set ybf` (24 cases, auto, --calls 100): 0 FAIL, mixed runlist PASS. The bf16 y equals RNE(fp32 ref) in
  100 % of values. cos 0.9999986, rel L2 1.63e-3..1.75e-3 (mx bar and bf16 bar PASS).
  `--prog mxs --set ybf` 24 cases 0 FAIL; `--prog k --ybf 1` 4 cases 0 FAIL.
- The bf16 dqmm op (bf16 x) on the same shapes: rel L2 about 1.0e-2 vs the same fp32 ref (MX36 x error).
- Time, K 2048, warm median, us (1 cold + 100 reruns). bf16 op = `../bf16` (bf16 x; its router shape is N 512):
| N | L | bf16 y | MX36 y | bf16 op |
|---|---|---|---|---|
| 9216 | 1 / 8 / 128 | 188.6 / 189.0 / 278.1 | 194.7 / 194.4 / 287.3 | 206.3 / 205.8 / 331.2 |
| 9216 | 512 / 2048 / 4097 | 561.4 / 1790.7 / 4358.3 | 582.0 / 1879.0 / 4576.2 | 1197.3 / 4610.9 / 9460.4 |
| 4096 | 1 / 8 / 128 | 108.3 / 108.4 / 155.7 | 112.4 / 111.5 / 162.4 | - |
| 4096 | 512 / 2048 / 4097 | 293.3 / 894.3 / 2129.0 | 309.3 / 942.4 / 2231.2 | - |
| 512 | 1 / 8 / 128 | 37.8 / 37.9 / 48.8 | 38.7 / 38.7 / 49.9 | 49.5 / 49.5 / 69.6 |
| 512 | 512 / 2048 / 4097 | 100.8 / 242.3 / 499.3 | 102.3 / 253.2 / 517.4 | 130.6 / 318.5 / 558.0 |
| 256 | 1 / 8 / 128 | 66.3 / 66.3 / 66.5 | 68.3 / 67.2 / 67.4 | - |
| 256 | 512 / 2048 / 4097 | 90.1 / 206.4 / 410.4 | 91.0 / 210.1 / 420.0 | - |
- Open: GLU with a bf16 y; MoE jobs with a bf16 y; the engine does not use the option yet. N 256 at small L
  (66 us, mxs) is slower than N 512 on dqmm_mx (38 us): `plan()` sends N 256 to mxs (not tuned here).

## Engine qkv (step 4b) - 2026-11-26
- The step 4b baseline was wrong. At L >= 129 the bf16 engine runs the `dqmm_s` image for qkv, not `dqmm_img`:
  1225 us at L 1024, 2317 us at L 2048 (op test). (verified 2026-11-26, HW run)
- mx qkv (mxs image, bf16 y): 1.13-1.17 ms (L 1024), 1.88 ms (L 2048). In the engine, one extra mx qkv call
  costs 1.02 / 1.89 ms (L 1024 / 2048). (verified 2026-11-26, HW run)
- So the gain of 4b is about 0.1-0.2 ms (L 1024) and 0.4 ms (L 2048) a qkv call, not 2.4x. (verified 2026-11-26, HW run)

## MoE expert path optimization - 2026-11-26
- Jobs are core-bound. Floor (launch + compute): gate|up about 8.6 us a job, down about 4.3 us a job.
  The DDR time is less than the compute time. (verified 2026-11-26, trace + model)
- Cause 1: `plain_tile` (down jobs) took about 14 cycles a row (objdump). Fix: 4 rows a trip
  (4 loads, then 4 `fifo_st_push_conv_v64mxint8_ebs32`). Now about 6 cycles a row. (verified 2026-11-26, objdump)
- Cause 2: `make_pick` was `optnone` and took 43.6k cycles at each core start. The engine reloads the PDI,
  so each runlist paid it. Fix: noinline, a vector zero store of each 32-lane row, then one scalar
  `PICK_SCALE` store a row. Same change in `dqmm_mxs.cc`. (verified 2026-11-26, trace)
- `glu_tile` (gate|up jobs): 127 bundles for 4 rows (about 32 cycles a row), 8 stack spills, 42 vmov.
  The vector-op bound is about 20 cycles a row. `GLU_ROWS` 2 gave 42 cycles a row, `GLU_ROWS` 8 gave 44 (spills).
  `GLU_ROWS` stays 4. Now hand asm: see "glu_tile hand asm" below. (verified 2026-11-26, objdump)
- Trace-only: `dqmm_mx_design.py` drops the bf16 y BDs when `trace_size` is set (no change in production).
  The gate|up trace still fails (N 1024: assert "call takes R 1"; N 2048 GLU: ert state 8 timeout). Open.
- Time, us a job, 32-job calls, `--moe 1024,2048 --dyn 1`, L 1024 (L 2048 is noisy):
| job | bf16 | mx before | mx after |
|---|---|---|---|
| down 32 rows | 11.0 | 12.16 | 10.84-10.88 |
| down 64 rows | 13.9 | 14.52 | 12.99-13.39 |
| gate,up 32 rows | 20.2 | 20.08 | 19.28-20.86 |
| gate,up 64 rows | 25.9 | 23.04 | 23.06-23.33 |
  (verified 2026-11-26, HW run)
- Output hashes identical (moe_1024 `8e34854402b245f1 ed77d2db089e918f`, moe_2048 `40c8473f26ce6015 e04347c2f83abbc6`).
  `make test` 20 cases 0 FAIL; `run_all_tests.sh` dqmm_mxint8 27 PASS, dqmm 304 PASS. (verified 2026-11-26, HW run)
- PM: `dqmm_mx` 14000 B (2128 B free), `dqmm_mxs` 10192 -> 10096 B. (verified 2026-11-26, build)
- Engine `qwen3_6_moe_mxint8_npu`, same synth, only the pkg changes, 3 rounds x 3 passes, medians:
  chunk 1024 total 71.02 -> 68.06 ms (-4.2 %), MoE jobs 34.75 -> 32.15 ms (-7.5 %);
  chunk 2048 total 116.94 -> 113.82 ms (-2.7 %), MoE jobs 53.54 -> 50.72 ms (-5.3 %); decode 4.11 -> 4.13 ms a token.
  (verified 2026-11-26, HW run)

## glu_tile hand asm - 2026-11-26
- `glu_tile` is now the asm leaf `mx_glu` / `mx_glus` (`kernel/asm/glu_asm.s`, from `gen_glu_asm.py`).
  Cycles a row: C 32 (static, objdump) -> asm 14 (`dqmm_mx`) / 13 (`dqmm_mxs`). (verified 2026-11-26, generator)
- Three HW rules for a `vst.push.288.conv.mxint8.fp32`. If one is broken, the output is not bit-exact:
  1. The push reads its source register up to 6 cycles late. Do not write that register in the 6 cycles after the push
     (`GLU_STR` 6). Symptom: garbage from row 4 on (`mxs` at II 14 with `vmul.f` into the source 1 cycle later).
  2. No S-slot `vconv.bf16.fp32` 1..6 cycles after a push (`GLU_PW` 6). Symptom: +-1 mantissa LSB on 2-8 % of the
     elements, row 0 exact, the same bits for each bad schedule. A conv 5 cycles after the push failed.
  3. No M-slot `vconv.fp32.bf16` in the same bundle as a push (`GLU_CH0` 1). Same symptom as rule 2.
  (verified 2026-11-26, HW run: 13 schedules, 3 glu cases compared bit by bit with the C output)
- Rules 2 and 3 set the II: 2 pushes + 4 S convs in the S slot, 7 cycles after a push closed to S convs.
  II 12 found no schedule (20000 tries x 3 seeds).
- Bisect tool: a serial schedule (II 66, nothing overlaps) was exact. Then add overlap one rule at a time.
- PM (.text): `dqmm_mx` 14000 -> 15632 B (496 B free), `dqmm_mxs` 10096 -> 12048 B. (verified 2026-11-26, llvm-size)
- Hashes of all 20 `make test` cases and of the MoE jobs are identical to the C version. `make test` 20 cases 0 FAIL;
  `run_all_tests.sh` dqmm_mxint8 27 PASS. (verified 2026-11-26, HW run)
- Time, us a job, `--moe 1024,2048 --dyn 1`, median of 3 alternating runs (skip = GLU removed, wrong bits):
| job | C | asm | skip |
|---|---|---|---|
| gate,up 32 rows L 1024 | 19.68 | 19.12 (-2.8 %) | 18.96 |
| gate,up 64 rows L 1024 | 22.53 | 21.45 (-4.8 %) | 21.14 |
| gate,up 32 rows L 2048 | 20.06 | 18.97 (-5.4 %) | 19.12 |
| gate,up 64 rows L 2048 | 22.95 | 21.42 (-6.7 %) | 21.14 |
  The asm is within 0.3 us of the skip bound. (verified 2026-11-26, HW run)
- Engine `qwen3_6_moe_mxint8_npu`, same synth, only the pkg changes, 3 rounds x 3 passes, medians:
  chunk 1024 total 67.99 -> 65.94 ms, MoE jobs 31.95 -> 31.48 ms (-1.5 %);
  chunk 2048 total 111.94 -> 110.87 ms, MoE jobs 50.53 -> 49.85 ms (-1.3 %); decode 4.11 -> 4.11 ms a token.
  `--cpu 1`: all 34 cos / rel lines identical to the C version. (verified 2026-11-26, HW run)

## dqmm_ab_mx and mxint8 optimization - 2026-11-28
- **New program `dqmm_ab_mx`** (`iron/dqmm_ab_mx_design.py`, `kernel/dqmm_ab_mx.cc`, `configs/mxint8.toml` `AB_K = 2048` with
  default 2048 in all mx Python designs, `op.toml` `[designs.mxint8]`): computes bf16 `y[L, 64]` from MX36 `x[L_pad, AB_K]`
  and shared bf16 `w` `[AB_K/256][8][64][32]`. Exports `AB_K`, `kRoundCols = 64`, `padded_rows(L)`, `shared_panel` and
  `panel_metadata` (`rerun = true`) in `namespace dqmm_mxint8`. Each column loads `w` once per pass (`MT_S2MM_W` BD 0) and
  broadcasts it `bc` times (`MT_MM2S_W` BD 0 + BD 1 repeat), while splitting 64-row `x` blocks across 4 cores (16 rows each).
  Each core dequantizes MX36 `x` (`16 x 128`) with identity MX (`mx_make_identity`, `127`) and accumulates fp32 (`mac_conf`)
  into RNE bf16. Exact 100 % bf16 unit match vs fp32 ref on `xm` (`cos 0.9999986, rel L2 1.65e-3`). Warm time: L 1..64 28.0,
  L 128 34.2, L 256 52.1, L 512 63.2, L 1024 91.1, L 2048 141.2 us. (verified 2026-11-28, HW run)
- **`dqmm_mxs` and shared asm** (`iron/dqmm_mxs_design.py`, `kernel/dqmm_mx_cvt.hpp`, `gen_leaf36_asm.py`, `gen_glu_asm.py`):
  1. Pinned core L1 buffers across all 4 banks (`pick/w0` bank 0, `w1/scale` bank 1, `qx0` bank 2, `qx1/y` bank 3; `o0/o1`
     phase-1 only).
  2. Replaced the 6-rep multi-chunk leaf schedule (410 cyc/chunk + 38 OOB 144-B pops) with a single-chunk loop (`mx_leaf` /
     `mx_leafs` 330 cyc, `mx_leaf32` 205 cyc, exact 18432 B read). Trimmed unused cross-program `.s` files in `op.toml` and
     removed `optnone` on `zero_int32`.
  3. Cut GLU output from 2 conv pushes/row (`[h36][h36]`, 72 B, written twice to DDR with stride 0) to 1 conv push/row (`[h36]`,
     36 B, 1x DMA/DDR write) in `glu_asm.s`, `dqmm_mx_design.py` and `dqmm_mxint8_seq.hpp`. HW rule 4: `mx_glu` (`acc` mode)
     requires `II >= 14` for bit-exact output (at `II = 13`, exact units drop from 20.7 % to 3.1 %); `mx_glus` stays `II = 13`.
  (verified 2026-11-28, HW run)
- **`dqmm_mx`** (`iron/dqmm_mx_design.py`, `host/dqmm_mxint8_seq.hpp`):
  1. Increased `X_REPLAYS` from 2 to 8 (16 BDs on `MT_MM2S_X`, locks `2*R = 16 <= 63`, MemTile 2.13 MiB <= 3 MiB) and added
     `pick_replays` (`R` in `1..min(rounds, 8)`). Relaxed `check_n` and `plan()` so `dqmm_mx` serves `N >= 256` (`R = 1`:
     router `N = 256, L = 8` drops from 66.3 us on `mxs` to 31.0 us on `mx`).
  2. Replaced the 32 `npu_maskwrite32` RMW ops per column on 32-row jobs with direct BD word 9 (`+36`) writes inside `dyn_writes`.
  (verified 2026-11-28, HW run)
- **Wave-2 convert + epilogue asm** (`kernel/asm/gen_cvt_asm.py`, `gen_glu_asm.py`, `glu_asm.s`, `glus_asm.s`, `dqmm_mx.cc`,
  `dqmm_mxs.cc`, `op.toml`):
  1. `mx_cvt` (`gen_cvt_asm.py`) dropped from `II = 15` (`lc = 63`) to the hardware slot floor **`II = 14`** (`m: 14, a: 14, v: 14`,
     `lc = 62`, 3 stages) by keeping `1.0f` in `cmbl31` (spilled/restored at `[sp, #-128]` with 256-B frame), freeing `y6`, and
     splitting `g == 0` `c2` into four 32-bit `lda` ops.
  2. Split `glu_asm.s` (`mx_glu` + `mx_plain` at `II = 8`, 2.0 cyc/row vs 5.75 cyc/row C++ `plain_tile`) for `dqmm_mx` and
     `glus_asm.s` (`mx_glus` + `mx_rows_asm` at `II = 9`, 2.25 cyc/row vs 4.5 cyc/row C++ `mx_rows`) for `dqmm_mxs`.
  3. Q4_K DMA audit: `SHIM_W -> MT_S2MM_Q` in `dqmm_mxs` already transfers `CHUNK_BYTES = 9472 B` (zero extra DDR traffic); only
     `MT_MM2S_QX -> CT_S2MM_QX` pads to `18432 B` so `CT_S2MM_QX` stays a uniform 2-BD ring across `q` and `x` blocks.
  4. Bit-identical output hashes across all 32 shapes and all 4 MoE rounds (`moe_64..moe_2048`, `--jobs 32 --dyn 1` best / med ms:
     `moe_64` 6.80/6.82, `moe_256` 7.55/7.57, `moe_1024` 8.04/8.17, `moe_2048` 12.11/12.16 vs 13.25/13.62 = -8.6 % / -10.7 %).
  (verified 2026-11-28, HW run)
- **PM bank sizes** (limit 16128 B): `dqmm_mx` 15152 B (976 B free), `dqmm_mxs` 11536 B (4592 B free), `dqmm_ab_mx` 4384 B
  (11744 B free). (verified 2026-11-28, `make package`)
- **Warm timings before -> after** (`--calls 50..100`, 1 cold + reruns, us; MoE `--jobs 32 --dyn 1`, ms/round best / med):
  - `qkv` (K 2048 N 8192): L 64 191.8 -> 188.2, L 128 306.9 -> 286.0 (-6.8 %), L 256 346.2 -> 330.4, L 512 556.3 -> 489.1 (-12.1 %).
  - `qkv_attn` (K 2048 N 9216): L 128 276.8 -> 269.2, L 256 379.3 -> 360.3 (-5.0 %), L 512 576.9 -> 535.5 (-7.2 %),
    L 1024 974.1 -> 892.0 (-8.4 %), L 2048 1875.0 -> 1703.4 (-9.2 %).
  - `z` (K 2048 N 4096): L 128 157.2 -> 151.4, L 256 211.3 -> 196.3 (-7.1 %), L 512 313.7 -> 284.5 (-9.3 %),
    L 1024 514.1 -> 467.9 (-9.0 %), L 2048 943.2 -> 865.6 (-8.2 %).
  - `out` (K 4096 N 2048): L 100 164.6 -> 155.5 (-5.5 %), L 256 203.6 -> 194.8, L 512 307.2 -> 286.0 (-6.9 %),
    L 1024 560.5 -> 525.8 (-6.2 %), L 2048 1073.9 -> 993.5 (-7.5 %).
  - `shared_gu` (GLU K 2048 N 1024): L 8 60.9 -> 49.7 (-18.4 %), L 64 50.6 -> 49.7, L 128 70.1 -> 67.4,
    L 512 141.9 -> 135.1, L 1024 228.4 -> 215.8 (-5.5 %), L 2048 395.1 -> 362.0 (-8.4 %); `glu` L 200 N 2304 150.1 -> 138.3 (-7.9 %).
  - MoE round: L 64 6.65/6.69 -> 6.74/6.77, L 256 7.57/7.64 -> 7.71/7.72, L 1024 9.57/9.99 -> 8.44/8.53 (-14.5 %),
    L 2048 14.45/14.47 -> 12.64/12.68 (-12.3 %).
  - `make test DESIGN=mxint8` (32 cases + mixed runlist) and `make test DESIGN=bf16` (all 7 test suites): 0 FAIL.
  (verified 2026-11-28, HW run)

### 10.2 Norm-fused BF16 panel (`dqmm_ab_n`) and `bf16` single-uC batching / `kCost` refit (2026-11-29)

- **`dqmm_ab_n`** (`iron/dqmm_ab_n_design.py`, `kernel/dqmm_ab_n.cc`, `host/dqmm_mxint8_seq.hpp`, `configs/mxint8.toml`, `op.toml`):
  - Computes `y = rmsnorm(h, nw, EPS) @ ab_mm^T` in BF16 (`EPS = 1e-6`, `N_AB = 64`, `AB_K = 2048`, 3 cols x 4 cores, `L_BLOCK = 64`,
    `M = 16` rows/core, `K_STEP = 128`, 3 distinct BOs / 4 binds <= 5 BOs, PM 4864 B with 11264 B free).
  - MemTile loads `nw` (`[AB_K]` bf16) once per pass on BDs `0..3` before `x_l2` ping-pong BDs `4..11`; core keeps 16 `v64accfloat`
    accumulators in registers (0 L1 spills) across 4 pinned L1 banks.
  - Accuracy: 0 ULP (`0 / 246720` diffs) vs unfused NPU `rms_add -> dqmm_ab`; `cos = 1.0000000`, `max_ulp <= 1` vs CPU reference across
    `L = 1, 8, 16, 32, 37, 64, 128, 512, 1024, 2048`.
  - Warm latency (`--calls 50`): `L = 1..64` 29.2-29.4 us, `L = 128` 36.3 us, `L = 256` 54.1 us, `L = 512` 61.1 us, `L = 1024` 84.6 us,
    `L = 2048` 122.7 us, `L = 4097` 207.3 us (faster than `dqmm_ab_mx` 141.7 us and unfused `dqmm_ab` 149.1 us at `L = 2048`).
  - Applied `std_ops::BdBatch` across `dqmm_mx`, `dqmm_ab_mx`, and `dqmm_ab_n`; `dqmm_ab_mx` stays intact (`make -C dqmm test PKG=dqmm_mxint8`: 42/42 PASS).
  (verified 2026-11-29, HW run)
- **`dqmm` (`bf16`) sequence batching, `rerun`, and `plan()` refit** (`host/dqmm_seq.hpp`, `host/test_dqmm_plan.cpp`):
  - Applied `std_ops::BdBatch` (`#include "seq_common.hpp"`) to `send_items`, `stream_sequence`, and `k_sequence`, and merged multi-column
    `npu_write32_chain` resets, BD+RTP writes, and starts. Enabled `rerun = true` on `linear_metadata`, `metadata`, and `panel_metadata`
    (`jobs_metadata` stays `rerun = false`).
  - Refitted `kCost` on 84 single-uC silicon sweep points (`0.00 %` regret): `shared_gu` `L = 1..64` 76.5 -> 57.3 us (-25.1 %),
    `L = 128` 109.8 -> 95.9 us (-12.7 %); `router` `L = 257` 94.3 -> 84.3 us (-10.6 %), `L = 384` 93.9 -> 88.6 us (-5.6 %),
    `L = 513` 158.1 -> 136.3 us (-13.8 %), `L = 640` 154.8 -> 130.7 us (-15.6 %); `down` `L = 513` 175.5 -> 158.0 us (-10.0 %),
    `L = 640` 174.4 -> 161.5 us (-7.4 %); `qkv` `L = 64` 201.4 -> 189.0 us (-6.2 %), `L = 2048` 2048.0 us (32.8 TFLOP/s).
  - `make -C dqmm test` (all 7 suites, including `test_dqmm_plan` 71/71): 0 FAIL. (verified 2026-11-29, HW run)

### 10.3 `dqmm_mxint8` (`dqmm_mxs`) stream W36, explicit Core/MemTile `address=`, 3-MT pooled X, and G-panel Y coalescing (2026-11-30)

- **Core L1 and stream dataflow** (`iron/dqmm_mxs_design.py`, `kernel/dqmm_mxs.cc`, `kernel/asm/gen_leaf36_asm.py`, `mx_leafs.s`):
  - Routed `MT_MM2S_W` directly to core stream `SS0` (`vldb.fill` / `vldb.pop.ebs8 ss[p0, lf0, r24, srfifoa_wd]`), removing `w0/w1` (`36 KiB`) from Core L1 and eliminating `CT_S2MM_W` lock contention.
  - Placed Core L1 buffers by explicit byte `address=` across all 4 `16 KiB` banks (`o0/y0` Bank 0 `0x0000`, `o1/y1/pick/scale` Bank 1 `0x4000`, `qx0` Bank 2 `0x8000`, `qx1` Bank 3 `0xC000`).
  - Made `mx_leafs` a multi-chunk register-accumulated leaf (`11,312 B` PM, `4,816 B` free, `337` cycles/chunk with inline `acq`/`rel` and overlapped tail `jnz`). HW rules verified on silicon: (1) end hand-asm functions with `.p2align 5` so downstream ZOL loops (`ls`/`le` in `glus_asm.s` / `mx_cvt.s`) never shift off 32-byte alignment; (2) never co-issue `vlda` with stream `ss[...]` (`ab_ok`); (3) keep `movx r8, #776` >= 3 cycles after `mmac.f ... r8` reads `r8`.
- **MemTile explicit `address=`, 3-MT pooled `X`, 2-slot `Q4_K`/`Y`, and `G`-panel DDR write coalescing** (`iron/dqmm_mxs_design.py`, `host/dqmm_mxint8_seq.hpp`):
  - Pooled `X` across all 3 MemTiles via Inter-MEM cascade (`X_SRC = 3`, `LB_MAX = 8`: up to `2,048` rows/group at `K <= 2048` and `1,024` rows/group at `K = 4096`), cutting `Q4_K -> MXINT8` weight dequantization and `W` DDR reads by `2x` on large `L`, and staggered per-column step start `s0` cyclically to cut Inter-MEM wire contention.
  - Placed MemTile buffers (`dqmxs_mt_x/w/q/y`) at explicit byte `address=` separated by `W_SKEW = 48` words (`+3` 512-bit banks), moved `SHIM_W = 2` (`AXI Intf 1`) vs `SHIM_X = 0` (`AXI Intf 0`), double-buffered `Q4_K` (`q_free = 2`), added `x_stride` / `y_stride` and `std_ops::BdBatch` to `dqmm_mxs::sequence`, and refitted `cost_mxs_us`.
  - Coalesced `G` panels (`G` in `{4, 2, 1}`, up to `288 B`/row bursts, including `K = 512` `dup > 1` via `{m, uG * kc, dup, cw}`) into 2 ping-pong super-panel buffers in MemTile, removing the `N % 8192 == 0` single-lane `72 B` DDR write stall without output stride padding (`K2048 L1024 N8192`: `1,027 -> 905.9 us`, matching the `904.2 us` padded-stride roof; `K512 L4096 N8192`: `4,213 -> 2,506 us`, `+68 %`).
- **512-to-8192 `(M, K, N)` runlist sweep (`1` cold + `19` reruns = `20` calls/runlist, `10` for >= 500 GOPS, `5` timed runlist runs, 12 cores)**:
  - Square `M = K = N`: `512` `47.9 us` (`5.60 TOPS`, `25.0 GB/s` DDR read, `dqmm_mx`), `1024` `173.7 us` (`12.36 TOPS`, `10.3 GB/s`, `dqmm_mxs`), `2048` `480.2 us` (`35.78 TOPS`, `14.9 GB/s`, `dqmm_mxs`), `4096` `3,178.0 us` (`43.25 TOPS`, `18.2 GB/s`, `dqmm_mxs`), `8192` `49,660.0 us` (`22.14 TOPS`, `98.6 GB/s` DDR read, `dqmm_mx` `k_parts`).
  - Peak shapes (`avg` / `min` us): `K = 2048, M = 8192, N = 8192` **`5,619.1 / 5,601.4 us`** (**`48.92 / 49.07 TOPS`**, `10.3 GB/s` physical DDR read, `5.1 GB/s` tensor read; vs `dqmm` bf16 `7,989.7 us` / `34.40 TFLOP/s`); `K = 2048, M = 8192, N = 4096` `2,884.2 us` (**`47.65 TOPS`**); `K = 4096, M = 8192, N = 8192` `12,221.2 us` (**`44.98 TOPS`**, `15.8 GB/s` DDR read); `K = 2048, M = 8192, N = 8192` (`GLU`) `6,083.2 us` (**`45.2 TOPS`**).
- **Verification**: `make -C dqmm DESIGN=mxint8 test` (`42/42 PASS`, mixed PASS), `--set img` (`17/17`), `--set k --prog k` (`6/6`), `--set ybf` (`24/24`), `--moe 8,64,256` (`0 FAIL`), and `make -C dqmm test` (`bf16` suite): 0 FAIL. (verified 2026-11-30, HW run)

### 10.4 Remove `dqmm_ab`/`dqmm_ab_mx`, `dqmm_mxs` `X_K = 8192` dynamic 3 MiB arena, `dqmm_mx` AXI Intf 1 split, and 512..16384 sweep (2026-12-01)

- **Removed `dqmm_ab` (`bf16`) and `dqmm_ab_mx` (`mxint8`); kept `dqmm_ab_n`** (`op.toml`, `config.toml`, `configs/mxint8.toml`, `host/dqmm_seq.hpp`, `host/dqmm_mxint8_seq.hpp`):
  - Deleted `iron/dqmm_ab_design.py`, `iron/dqmm_ab_mx_design.py`, `kernel/dqmm_ab.cc`, `kernel/dqmm_ab_mx.cc`, and `host/test_dqmm_ab.cpp`. All BF16 engines now call `mm` (`N = 64`); `qwen3_6_moe_mxint8_npu` keeps norm-fused `dqmm_ab_n`.
- **`dqmm_mxs` dynamic 3 MiB arena, `X_K = 8192`, and `pool_x` selector** (`configs/mxint8.toml`, `iron/dqmm_mxs_design.py`, `host/dqmm_mxint8_seq.hpp`, `kernel/asm/gen_leaf36_asm.py`):
  - Replaced static MemTile sub-buffers with a single `MT_ARENA_WORDS = 784,384` (`3 MiB - 8 KiB`) buffer per MemTile; `layout(k, lb, G, half_out)` partitions `[X | W | Q | Y]` dynamically per call (`W_SKEW = 48`, `Y_PANEL_SKEW = 48`, `X_BLK_SKEW = 96`), extending `X_K` from `4,096` to **`8,192`** (`STREAM_ROWS = 512`, `F_MAX = 8`, `LB_MAX = 6` within the 16-BD compute-tile pool).
  - Routed `SHIM_X = 0` (`local Shim c -> MT c`) + `SHIM_W = 1` (`AXI Intf 0`) and `SHIM_Y = 1` (`BDs 16..31`, AXI Intf 1); `choose_mode` selects `pool_x` (`local MT` vs `3-MT pooled`), `lb`, and `G` (`with 55 us uC setup offset so L <= 128 stays on dqmm_mx`).
  - **HW rule (`mxi_za` & `mxi_zb` across `acq`)**: on AIE4, NEITHER `mxi_za` nor `mxi_zb` survives a blocking `acq` lock stall (both are transient matrix staging latches; preloading next chunk's `k = 0` `W36` into `mxi_za` or `mxi_zb` across `acq r17, r22` corrupts rows whenever `CT_S2MM_QX` stalls `acq`). Kept the 1-chunk `337`-cycle `.Lbody` (`PM 11,344 B`, `4,784 B` free).
- **`dqmm_mx` AXI Intf 1 split & `R`-replay `k_parts` batching** (`iron/dqmm_mx_design.py`, `host/dqmm_mxint8_seq.hpp`):
  - Moved `dqmm_mx` `SHIM_W` from `1` (`AXI Intf 0`) to `2` (`AXI Intf 1`, `BDs 16..31`, connected to `MT_S2MM_W = 7` since Shim `North 2` connects only to `MT_S2MM {4, 6, 7}`): `K2048 L128 N2048` `108.5 -> 91.7 us` (**`-15.5 %`**), `K4096 L100 N2048` `185.0 -> 153.3 us` (**`-17.1 %`**), 32-case `mixed` `120.7 -> 89.6 us/call` (**`-25.8 %`**).
  - Enabled `R = pick_replays(...)` batching on `parts > 1` (`SHIM_X` `{R, parts, rows, xp_row}` with stride `0` on `d3`), cutting DDR `X` re-reads by up to `8x` at `K > X_K`.
- **512..16384 `(M, K, N)` hardware-limits sweep (`22/22 PASS`, `66`-call `mixed` `0 differ`)**:
  - `K = 8192` (`dqmm_mxs` vs prior `dqmm_mx` `k_parts`): `L = 8192, N = 8192` `49,660 -> 26,782.5 us` (**`1.85x` faster, `41.05 TOPS`** vs `22.14 TOPS`); `L = 4096, N = 8192` `24,911 -> 13,501.8 us` (**`1.85x` faster, `40.72 TOPS`**); `L = 2048, N = 4096` `6,295 -> 3,745.2 us` (**`1.68x` faster, `36.69 TOPS`**); `L = 512, N = 4096` `1,077.3 us` (`31.90 TOPS`).
  - Other sweep highlights: `K = 2048, L = 8192, N = 8192` `6,039.5 us` (**`45.51 TOPS`**); `K = 2048, L = 16384, N = 4096` `6,089.8 us` (**`45.14 TOPS`**); `K = 4096, L = 4096, N = 8192` `6,273.6 us` (**`43.82 TOPS`**); `K = 2048, L = 2048, N = 16384` `3,477.2 us` (`39.53 TOPS`); `K = 16384, L = 4096, N = 8192` (`dqmm_mx` `R`-replay) `49,767.8 us` (`22.09 TOPS`).
- **Verification**: `make -C dqmm test PKG=dqmm_mxint8` (`32/32` + `img 17/17` + `k 7/7` + `ybf 24/24` + `moe L=1,8,128`), `make -C dqmm test` (`bf16`), and `qwen3_6_moe_mxint8_npu` `make all`: 0 FAIL. (verified 2026-12-01, HW run)

### 10.5 `dqmm_mxs` dual-stream `SS0 + SS1` ZOL (`II = 80`), 3-Shim broadcast `X`, packet `Q4_K`, and `k_subs` sub-paneling up to `K = 16384` (2026-12-02)

- **Dual-stream `SS0` (`W36`) + `SS1` (`X36`) ZOL leaf & packet-switched `Q4_K`** (`iron/dqmm_mxs_design.py`, `kernel/dqmm_mxs.cc`, `kernel/asm/gen_leaf36_asm.py`, `mx_leafs.s`, `host/dqmm_mxint8_seq.hpp`):
  - Routed `MT_MM2S_X = (0, 2, 5, 7)` (1 channel per Inter-MEM read port, Spec §6.3.4.1.3 Table 6-8) directly to core stream `SS1` (`vlda.fill` / `vlda.pop.ebs8 ss[p1, lf1, r25, srfifob_wd]`) while `MT_MM2S_W` streams `W36` on `SS0` (`p0, lf0`), freeing `36 KiB` in Core L1 for `ACC_SLOTS = 3` (`48 KiB` fp32 `64 x 64` sub-panel accumulators) + dedicated `9,472 B` `q0/q1` (`CT_S2MM_Q` fed via `MT_MM2S_Q` packet IDs `8..11`, removing the `18,432 B` `Q4_K` L1 padding).
  - **Two critical AIE4 HW findings verified on silicon**:
    1. **Even/odd stream interleaving (`II = 80`, `320` cyc/chunk = `94.37 TOPS` ceiling)**: each `#0x400` (`1024`-bit) stream FIFO read takes `2` beats on a `512`-bit/cycle stream port; bunching `36` `SS0` reads in `[0..36]` and `36` `SS1` reads in `[37..74]` stalls the entire VLIW pipeline to `507` cyc/chunk (`+58 %`). Placing all `36` `SS0` ops on even cycles (`0, 2, ..., 70`) and all `36` `SS1` ops on odd cycles (`77, 79, ..., 149`) spaces every 1024-bit read `>= 2` cycles apart on both ports (`PM 14,288 B`, `1,840 B` free).
    2. **Static CDO `Start_Queue` gate BD (`x_gate`)**: `dma_chains` emits `Start_Queue = 0` in `main_aie_cdo_init.bin`; a lockless `MT_MM2S_X` BD 0 immediately pumps premature zero words into the Stream Switch before runtime channel reset (`{ctrl, 2}, {ctrl, 0}` resets the DMA engine, NOT words already buffered in the Stream Switch!). Placing BD `0` on `x_gate` (`init = 0`) and running runtime `X` on BDs `1..8` (`Start_Queue = ((n_panels - 1) << 16) | 1`) keeps `SS1` 100 % clean across cold and warm calls.
- **3-Shim broadcast `X` (`1.0x` DDR `X` read in both `local_x` and `pool_x`) & `k_subs` sub-paneling up to `K = 16,384`**:
  - `SHIM_X` (`ch 0` on all 3 shims) broadcasts `1/3` of `X` each to `MT_S2MM_X = (0, 1, 6)` across all 3 MemTiles (`BD 0` stores owned blocks; `BD 1` sinks non-owned blocks in `pool_x` into `18` scratch words before Phase 1).
  - For `K > 4,096` (`K <= 16,384`), `sub_split(k)` splits each panel into `k_subs in {2, 4}` sub-panels of `kc_sub = 16` (`4,096 K`), pairing `[o0 | o1]` into 2-chunk Core MM2S BDs (`0..7`) and accumulating across sub-panels in Core L1 `acc[0..2]`.
- **Warm silicon results (`--calls 20`, `cos >= 0.99996` vs fp32, `0 FAIL`)**:
  - Peak sustained throughput: `K = 2048, L = 4096, N = 12288`: **`3,698.7 us` (`55.74 TOPS`)**; `bf16-y` `K = 4096, L = 2048, N = 12288`: **`3,751.3 us` (`54.96 TOPS`, `100 %` unit match)**; `K = 4096, L = 2048, N = 12288`: **`3,857.0 us` (`53.45 TOPS`)**.
  - Apples-to-apples vs §10.4: `K = 2048, L = 8192, N = 8192`: `6,039.5 -> 5,142.1 us` (**`53.46 TOPS`, `+17.5 %`**); `K = 8192, L = 1536, N = 8192`: **`3,995.2 us` (`51.61 TOPS`)**; `K = 8192, L = 8192, N = 8192`: `26,782.5 -> 25,674.0 us` (**`42.82 TOPS`**); `K = 16384, L = 4096, N = 8192`: `49,767.8 -> 35,270.3 us` (**`31.17 TOPS`, `1.41x` faster** than `dqmm_mx` `k_parts`).
- **Verification**: `make -C dqmm PKG=dqmm_mxint8 test` (`34/34` + `102`-call mixed `0 differ`), `make -C dqmm test` (all 7 `bf16` test binaries, `--dyn 1` default on `test_dqmm`), and both DLL engines (`make copy && make all`): 0 FAIL. (verified 2026-12-02, HW run)

### 10.6 `dqmm_q8_1` K2 (`INT8 mmac.i`, `INT8_GRP in {64, 128, 256}`) and 35B evaluation (2026-12-04)

- **Hand-scheduled convert asm** (`kernel/asm/gen_q8_cvt_asm.py` -> `q8_cvt.s`, `kernel/dqmm_q8_cvt.hpp`):
  - `q8_quant_w` (`0x5a0 B`): 3 ZOL loops (`ops_sb1 II=3` 4-way, `ops_inv II=20`, `ops_sb2 II=4` 4-way). HW-verified rules: `vmaxr.f -> max` >= `+4` cyc (`+2` reads stale reg -> NaN), `vmul.f -> vconv.i8` >= `+6` cyc, S-slot `vconv.bf16` spacing >= `6` cyc, `st` reads at E5 (`+4`).
  - `q8_quant_sub32` (`0x3a0 B`, `II=39`).
  - Tested and rejected hand-asm `q8_rescale_x`: slower than Peano C `rescale_q8_to_xpack` (`562 vs 550 us` on `dqmm_q8`).
- **Host cost calibration** (`host/dqmm_q8_1_seq.hpp`): calibrated `fill_us = 1.0 + 3.1 * INT8_NG` in `dqmm_q8s::choose_mode()` (unlocks `lb=4, groups=2` on `ybf` L=1024/2048) and `q8_chunk` / `q8_tile` in `dqmm_q8_1::cost_q8_us()` (routes `L >= 256` to `dqmm_q8s`).
- **`INT8_GRP` sweep (`test_dqmm_q8_1 --calls 20`, 0 failures on all three; 4-layer `synth` on identical `/tmp/qwen36_4l.q4nx`)**:
  - `G = 64` (`II=6/20/7`, PM free `696 / 388 B`): `ybf` L2048 N8192 `11,545 us (5.95 T)`, `Q8_1` `17,629 us (3.90 T)`, `moe_jobs_64` `4,075 us`, `vs_bf16 cos 0.99992`, 4-layer `L1024/L2048 = 773.6 / 1,229 ms`, `h cos 0.9884`, `router top-8 0.8508`.
  - `G = 128` (`II=6/20/7`, PM free `568 / 228 B`): `ybf` `7,466 us (9.20 T)`, `Q8_1` `12,633 us (5.44 T)`, `moe_jobs_64` `3,202 us`, `vs_bf16 cos 0.99985`, 4-layer `L1024/L2048 = 616.6 / 974.9 ms`, `h cos 0.9878`, `router top-8 0.8506`.
  - `G = 256` (`II=3/20/4`, PM free `536 / 164 B`): **`ybf` `4,873 us (14.10 T)`**, **`Q8_1` N9216 `9,041 us (8.55 T)`**, `moe_jobs_64/32 = 2,177 / 1,813 us`, `vs_bf16 cos 0.99975`, **4-layer `L1024/L2048 = 423.5 / 685.7 ms`** (`NPU runlists 174.1 ms` vs K1 `252.2 ms` = `-31 %`; `MoE jobs 504.1 ms` vs K1 `268.7 ms`), `h cos 0.9873` (> MX33 `0.9869`), `router top-8 0.8440` (> MX33 `0.8386`).
- **Full 35B `G = 256` eval (`eval_mxint8/results/compare_20261204_q8_1_k2.md`)**: prefill `1k/2k/4k = 188.7 / 282.4 / 283.8 tok/s` (decode `55.64 / 54.23 / 52.66`); all-row KL **`0.00747`** (`-20.2 %` vs MX33 `0.00936`, better than K1 `0.00751`), prefill KL **`0.02486`** (`-5.2 %` vs MX33, `-51.3 %` vs K1 `0.05108`, max `1.263`), router misses **`2.518`** (`-5.3 %` vs MX33 across all 40 layers); free-run MMMU/DocVQA/BFCL-v3 = **`84.2 / 98.4 / 85.0 %`**. Next speed lever: hybrid K2 `dqmm_q8s` + K1 `dqmm_q8` (MoE jobs). (verified 2026-12-04, HW run)

### 10.6 Pure `MX33` (`33 B / 32`, zero `MX36` / zero `dqmm_ab_n`) migration (2026-12-02)

- **Format & removal of `MX36` / `dqmm_ab_n`** (`op.toml`, `configs/mxint8.toml`, `iron/dqmm_mx*_design.py`, `kernel/`, `host/`):
  - Migrated `dqmm_mx` (`gen_leaf_mx33_asm.py` -> `mx_leaf.s`/`mx_leaf32.s` using `vlda.pop [p1, lf1, r25]` with `-8448`/`-4224` B rewind, `330`/`205` cyc/chunk) and `dqmm_mxs` (`mx_leafs.s` L1 `X33` + `SS0` `W` stream, `473` cyc/chunk) to native `MX33` (`33 B / 32 values`, `132 B = 33 words` per `128` values).
  - Both programs emit `MX33` outputs directly via Core `MS0` (`mx_pair_bf16_fp32_ms`, `mx_pair_bf16_ms`, `mx_quad_bf16_ms` in `gen_glu_asm.py` with `movx crf2bconvebs, #2`) or `bf16` via `put_n64_ms` (`ybf=1`), with `sub_panels = ybf ? 1 : (glu ? 4 : 2)` (word-aligned `128`-col `MX33` units, `64`-col `bf16` units).
  - Deleted `dqmm_ab_n` (`alpha|beta` moves to Choice A: `rms_add` `h` -> `std_ops/mm`). Zero `mx36`/`abn` references in code/configs.
  - `dqmm_mxs` sequence enforces `MT_S2MM_WY0 + r` even-BD (`W` locks) / odd-BD (`Y` locks) pairing (`u_slots = 1` when `5 <= w_cnt <= 8`, `G = 1`), `max_lb_for_k(k, glu, ybf)` L1 tile capacity (`8` for `ybf`, `4` for plain `MX33`, `2` for GLU at `k_subs = 1`), and `kp = k > X_K || (k % K_PAD != 0)`.
- **PM bank sizes**: `dqmm_mx` `15,856 B` (`272 B` free), `dqmm_mxs` `13,584 B` (`2,544 B` free).
- **HW results (`test_dqmm_mxint8`, 2026-12-02, `0 FAIL` across all sets)**:
  - `--set mx` (`24/24` + `72`-call mixed `0 differ`), `--set img` (`17/17`), `--set k` (`7/7`), `--set ybf` (`24/24`).
  - `--shapes qkv,qkv_attn,z,router,out,shared_gu,down --L 64,512,1024,2048` (`28/28` + `84`-call mixed `0 differ`): `qkv L2048` `1,895.2 us` (`36.2 TFLOP/s`), `qkv_attn L2048` `2,031.4 us` (`38.0 TFLOP/s`; `ybf` `1,814.0 us` = `42.5 TFLOP/s`), `z L2048` `1,019.3 us` (`33.7 TFLOP/s`; `ybf` `956.5 us` = `35.9 TFLOP/s`), `shared_gu L2048` `587.9 us`.
  - `--moe 8,64,256`: runlist `1.93 / 7.76 / 8.59 ms` (`0 differ`); `--dyn 1` (cold kernels) `1.98 / 7.90 / 8.83 ms` (`0 differ`, `cos >= 0.99993` vs fp32 ref). (verified 2026-12-02, HW run)

### 10.7 Prefill MoE & `dqmm` / `dqmm_mxint8` overhaul (2026-12-06)

- **MX33 `dqmm_mx` & `dqmm_mxs`** (`iron/dqmm_mx_design.py`, `iron/dqmm_mxs_design.py`, `kernel/dqmm_mx.cc`, `kernel/dqmm_mxs.cc`, `host/dqmm_mxint8_seq.hpp`):
  - `dqmm_mx`: 4-bank 32 KiB Core L1 layout (`X0/QW0` Bank 0, `W/STAGE[lo]` Bank 1, `STAGE[hi]/X1/SCALE/PICK` Bank 2, `ACC` Bank 3), single `QW` slot, Dual-AXI `W` (`SHIM_W0=1` Intf 0 + `SHIM_W1=2` Intf 1), coalesced 4-core MemTile `y_l2[2]` (`MT_MM2S_Y=9, SHIM_Y=1`) with unified `dyn_writes` X/Y reset, MemTile `+192 B` bank skew, and 128-row GLU (`STAGE_WORDS=6144`, 4th half staged in `W`). PM `15,856 B` (`272 B` free).
  - `dqmm_mxs`: 4-bank 32 KiB Core L1 layout and on-the-fly `MS0` output streaming on `sp == sub_panels - 1` (`last_sp`), raising `max_lb_for_k` (GLU `2->4`, plain `4->6`, `ybf` `k_subs>1` `2->3`). PM `12,816 B` (`3,312 B` free).
  - Op tests (`make -C dqmm PKG=dqmm_mxint8 test` + `--moe 512,1024,2048 --jobs 64 --dyn 1`): 24/24 PASS (`0 FAIL`), MoE `6.48 / 7.08 / 9.40 ms` (was `8.37 / 8.92 / 13.72 ms`).
- **BF16 `dqmm`, `dqmm_s`, `dqmm_k`** (`op.toml`, `kernel/dqmm_dequant.hpp`, `iron/dqmm_s_design.py`, `iron/dqmm_design.py`, `host/dqmm_seq.hpp`):
  - Linked `dq_scales.s` into all three BF16 programs and removed unused `glus_asm.s` from `dqmm_s`.
  - `dqmm_s`: 4-bank 32 KiB Core L1 (`STACK_BYTES=3072`, PM `10,132 B`; `test_dqmm_s` 139/139 PASS, `qkv L1024 = 1,044 us / 32.8 TFLOP/s`, `qkv_attn L1024 = 1,174 us / 32.9 TFLOP/s`).
  - `dqmm`: kept non-coalesced `y_l2` and auto-placed 4096-B stack (coalesced `y_l2` triggered `Event 169` and ran slower on BF16), enabled 128-row GLU/plain MoE jobs and dynamic `R` up to `4` (PM `15,372 B`). All 7 BF16 test suites PASS (`0 FAIL`, `cos=1.0000000`); `moe L512/1024/2048 = 6.73 / 7.88 / 12.51 ms`.
- **Engine 128-row MoE jobs** (`qwen3_6_moe_common/engine/qwen3_6_moe_prefill.hpp`):
  - Added 3rd job setup (`128` rows alongside `32` and `64`; `kJob128Min = 65` for MX33, `97` for BF16 from measured job cost curves; `kCallBlockSlots = 9`). Kept immediate `[gather_0, first gate|up]` `start_part()` (adding all round-0 jobs before `start_part()` stalled the NPU behind `shared`).
- **Engine `synth` & real 35B `bench.py` (`Power Mode : performance`, `--prefix-slots 0`, median of 3 runs, verified 2026-12-06, HW run)**:
  - 4-layer `synth` MX33 (`L512/1024/2048`): **`44.90 / 58.43 / 93.29 ms`** (vs `56.6 / 67.5 / 110.5 ms` baseline, `-13.4%..-20.7%`); `--cpu 1` matches README Step 4 (`1024` `h 0.9869 / moe_out 0.9435 / logits 0.9933`, `2048` `h 0.9866 / moe_out 0.9434`). BF16 `--cpu 1` matches README to 5 decimals (`8/128/512/1024`).
  - Real 35B MX33 (`eval_mxint8/results/bench_mx_optA.md`): prefill **`1479.8 / 2035.2 / 2121.5 tok/s`** at `1k/2k/4k` (**`+17.2% / +14.9% / +15.6%`** over `1263.1 / 1771.8 / 1834.7`); decode `55.54 / 55.40 / 54.12 tok/s`.
  - Real 35B BF16 (`eval_mxint8/results/bench_bf16_optA.md`): prefill **`1304.3 / 1703.3 / 1798.1 tok/s`** at `1k/2k/4k` (`-0.6% / +1.8% / +1.2%` vs `1311.8 / 1673.7 / 1776.7`); decode `55.50 / 54.95 / 53.97 tok/s`.

### 10.8 `dqmm_q8_1` K1 (`Q8_1 -> BF16` `mmac.f`) baseline, 35B evaluation, and INT8 `mmac.i` direction (2026-12-04)

- **K1 baseline (`dqmm_q8`, `dqmm_q8s`)**: `Q8_1` input (`288 B / 256 values`, 32B aligned: `int8 qs[256] | bf16 d[8] | bf16 s[8]`), `Q4_K` weights, `Q8_1 | bf16` output. Hand-scheduled leaves (`gen_leaf_q8_asm.py` -> `q8_leaf.s`, `q8_leaf32.s`, `q8_leafs.s`) unpack each Q8_1 row inline `int8 -> fp32 -> bf16` into `mmac.f`.
- **Measured 35B speed & fidelity (`eval_mxint8/results/compare_20261204_q8_1.md`, verified 2026-12-04, HW)**:
  - Fidelity vs BF16 beats MX33: all-row KL **0.00751** vs 0.00936 (**-19.8 %**), decode KL **0.00727** vs 0.00926 (**-21.5 %**, lower on 18/19 MMMU questions), top-1 **98.3 %** vs 98.1 %, router mean misses **2.503** vs 2.659 (**-5.9 %**, lower on all 40 layers).
  - Prefill speed is `4.9x` slower than MX33 (`286.8 / 371.8 / 373.4 tok/s` at 1k/2k/4k vs MX33 `1263.1 / 1771.8 / 1834.7 tok/s`; 4-layer `synth` L2048 `530.0 ms` vs `108.0 ms`: NPU runlists `252.2` vs `38.4 ms`, MoE jobs `268.7` vs `60.5 ms`).
  - Root cause: `q8_leaf.s` / `q8_leafs.s` takes `583 cyc` per `kb` step (`~4,920 cyc/chunk` vs `330`/`473 cyc/chunk` on MX33 `mx_leaf`/`mx_leafs` and `~560 cyc/chunk` on BF16 `mm_steps`), because single-buffered `YF`/`YS`/`XBF` regs serialize inline `int8 -> fp32 -> bf16` dequant on every `W` panel, plus `lb <= 2` staging in `dqmm_q8s`.
- **Approved next direction (user, 2026-12-04)**: redesign `dqmm_q8_1` using INT8 `mmac.i` (small KL loss vs K1 accepted) with flexible dataflow to reach MX33/BF16-class prefill speed.

## 2026-12-09: Standalone output activations (GELU/SiLU/sigmoid) and 1-chunk K=256 (verified 2026-12-09, HW run)

- Added `kernel/dqmm_act.hpp` (single compact `vexp2.fp32` + 2-NR function) across all 5 bf16/mxint8 programs (`dqmm` 9440 B, `dqmm_s` 10784 B, `dqmm_k` 9120 B, `dqmm_mx` 16064 B, `dqmm_mxs` 13600 B).
- Lowered `dqmm_k` `K_MIN` to `K_CHUNK = 256` and routed odd `K_CHUNK` calls in `dqmm::plan()` to `dqmm_k`.
- HW results: zero regressions (`test_dqmm_img`, `test_dqmm_k`, `test_dqmm_s` 139/139, `test_dqmm_mxint8` 24/24); `test_dqmm_act` 15/15 PASS (`K=8192 N=256 silu` 126.2 us L=64 / 164.2 us L=256; `K=256 N=8192 sigmoid` 153.1 us L=64 / 337.2 us L=128); `test_dqmm_mxint8_act` 16/16 PASS (`K=8192 N=256 silu` 168.5 us; `K=256 N=8192 sigmoid y=bf16` 187.6 us L=64 / 611.6 us L=256).
