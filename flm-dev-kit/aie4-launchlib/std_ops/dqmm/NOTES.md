# dqmm: notes

> STATE 2026-11-18 (verified 2026-11-23, git + code grep): 4 programs (`dqmm`, `dqmm_ab`, `dqmm_s`, `dqmm_k`; Makefile
> `PROGRAMS`; 6 A/B copies `dqmm_o*` only with `make STAGE_D_AB=1`). Config keys `AB_K K_PAD X_K X_ROWS STREAM_ROWS`.
> 11-17: the dequant word loop is the asm leaf `dq_words` (8 -> 6.5 cycles a word; jobs -10 to -13 %).
> 11-17 (`8af1e1f7c`): `dqmm_s` `per_column` off on Windows. 11-18 (`b3be78ff9`, single-uC rule, user): every sequence runs
> on uC 0 only; the per-column split and the uC barriers of `stream_sequence` are gone. NOT measured after 11-18.
> Last full speed (11-14): qkv L 1024 1097, L 2048 2180 us (31.5 TFLOP/s, 54 % of model); MoE round L 1024 9.41 ms.
> Open: warm MoE-call hang (section 7; the engine uses cold calls), `plan()` misses (router L 257 to 384 +22 %,
> `down` L 513 to 640 +15 %), `linear_metadata` without rerun (+24 to 30 us at L <= 64).
> Overview: [../HANDOVER.md](../HANDOVER.md). Full text before 2026-11-23 (all tables, the fault study, the 11-12 records):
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

Final benchmark 2026-11-14 (1 cold + 100 reruns, median of 5 runs, median of 3 rounds; `../BENCHMARK_2026-11-14.md`).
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

- `make -C dqmm package | test | trace | dataflow` (`make -j12 AIECC_PAR=1 AIECC_J=3` runs aiecc in parallel).
- Tests (`host/`): `test_dqmm` (projections, MoE rounds; `--shapes --L --calls --moe --jobs --dyn`), `test_dqmm_img`,
  `test_dqmm_s` (`--first 1`: cold call only), `test_dqmm_plan` (CPU), `test_dqmm_k` (`--ab 0|1|2`), `test_dqmm_sweep`
  (`--mode lin|img|jobs --K --N --L --glu --rows --tiles --first`), `test_dqmm_limits`.
- `make trace TRACE_PROGRAM=<program> KERNEL_SRCS=<abs path>/dqmm/kernel/<program>.cc` (`trace_dqmm.cpp` has `dqmm`, `dqmm_ab`).
- `config.toml`: `AB_K` 2048, `K_PAD` 512, `X_K` 4096, `X_ROWS` 128, `STREAM_ROWS` 256.
- Asm: `kernel/asm/gen_dq_asm.py` -> `dq_words.s`; `gen_mm_asm.py` -> `mm_steps.s` (copy of the `mm_stream` leaf).
- Detail: [README.md](README.md), `../redesign/matmul_quant/REPORT.md`, `../redesign/notes_archive_2026-11-12/dqmm_NOTES.md`,
  the docstring of `iron/dqmm_k_design.py`.
