# dqmm: notes

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 (late): 4 programs. New: `dqmm_k` (streamed K, any K a multiple of 256, section 1.9). `plan()` takes it for K > `X_K` and for a plain call (no GLU) of L <= 128 (measured faster at all 52 A/B points there).
> STATE 2026-11-14 (step 9 check): 3 programs (`dqmm`, `dqmm_s`, `dqmm_ab`; Makefile `PROGRAMS`; 6 A/B copies `dqmm_o*` only with `make STAGE_D_AB=1`). Keys `AB_K K_PAD X_K X_ROWS STREAM_ROWS`.
> `make test` 273 PASS, 0 timeouts (`<work>/r2/fault/optests_summary.txt`; the 3 "FAIL" are the text "0 FAIL"). Final speed: qkv L 1024 1097, L 2048 2180 us (31.5 TFLOP/s, 54 % of model); MoE round L 1024 9.41 ms.
> Open: warm MoE-call hang (section 7; not a regression; the engine uses cold calls), `plan()` misses (router L 257 to 384 +22 %, `down` L 513 to 640 +15 %), `linear_metadata` without rerun (+24 to 30 us at L <= 64).
> Overview: [../HANDOVER.md](../HANDOVER.md). The older names `dqmm_s_*`, `D`, `V_DIM`, `MOE_I` in the sections below are history.

`dqmm` computes `y[L x N] = x[L x K] W^T` on 12 cores (3 columns x 4). W is Q4_K in DDR (chunks of 64 rows x 256 k, 9472 B).
x and y are bf16. The weights are dequantized to bf16 on the core, right before the MMAC. The Q4_K format is frozen (user, 2026-11-11).
The prefill calls the op for the projections of a layer (qkv, z, router, out, the shared expert, alpha | beta) and for the MoE
expert jobs (each expert: gate | up with GLU, then down). The engine names no program: it calls `linear_metadata` or `jobs_metadata`
and the op picks the program (section 1.1).

State 2026-11-13 (stage D): 3 programs. Two run-time images (`dqmm` use-once, L1-fed; `dqmm_s` stream) and one bf16 program (`dqmm_ab`).
Each image takes K, the rows of the x block, GLU, L and N from the CALL (section 1.8). The config has the keys `AB_K`, `K_PAD`, `X_K`, `X_ROWS`,
`STREAM_ROWS` and no model constant of the other projections (`D`, `V_DIM`, `MOE_I` are gone). `plan()` is pure on K, L, N, GLU.
Sections 2 to 5 and 8 are history and keep the names of programs that went to `../deprecated/dqmm/` (section 1.4; now removed).
Numbers: us a call, 1 cold call + 100 reruns in one runlist, y poisoned before the timed run and checked after it, measured on HW.
TFLOP/s = 2 L N K / time. A MoE round = all 256 expert jobs of one layer (256 experts, top 8, random logits).

## 1. Programs

### 1.1 One call, start to end

1. **The engine** calls `dqmm::linear_metadata(K, L, N, glu, x, w, y)` for a projection, or `dqmm::jobs_metadata(K, glu, job_rows, n_jobs, N, x, w, y)`
   for MoE jobs. `dqmm::plan()` picks the program from K, L, N and `glu`. `linear_rows(K, L, N, glu)` gives the rows that x and y need.
2. **Many rows: stream mode.** If `plan()` takes the stream image (`cost_stream_us` below `cost_image_us`; HW: qkv, z, down from L 129;
   out, router and the GLU projection from L 65; `test_dqmm_plan` holds the choice), the call runs the image `dqmm_s`. The 4 cores of a column dequantize
   a panel of W one time into the mem tile. The mem tile replays it to the MMAC leaf (hand asm). x of a group of 256 or 512 rows stays in
   the mem tiles (the host takes the group with the least modelled time). The dequant is done one time for the whole group, so the cost per
   row falls as L grows. K is any multiple of 512 up to `X_K`; GLU is a word of the call.
3. **Few rows: use-once mode.** Below that, the call runs the image `dqmm` (L1-fed). Each weight panel is dequantized and used one time,
   so there is no reuse to gain at L <= 64 and the stream design would only add latency. The call sets the mode of the image (section 1.2):
   2 M tiles up to L 64, 4 M tiles (128-row blocks) from L 65 for K 2048 and K 512. K 4096 and GLU have no 4 M tile mode: they run 64-row blocks.
4. **MoE jobs.** A job is 64 rows (image, 2 M tiles) or 32 rows (image, 1 M tile) of x against the weights of one expert. gate | up runs
   with GLU, down runs without. A call takes 1 to 64 jobs; each job's weights are the buffer `w.arg + j` (the engine points it at the expert).
   The stream design has no job mode.
5. **K above `X_K`.** `plan()` takes the streamed-K image `dqmm_k` (section 1.9). It has no K limit (K a multiple of 256). Below `X_K` it also takes a plain call of L <= `kKSmallRows` (128) when `cost_k_us` is not above the resident model (A/B in 1.9). Other calls stay on the resident images.
6. **alpha | beta** is `dqmm::panel_metadata(L, x, w, y)` on `dqmm_ab` (bf16 W, one panel of 64 features, W read one time a column and sent by the mem tile).

### 1.2 The programs and their modes

| program | kernel (`kernel/`) | design | mode | what a call sets / what is built in | used for |
|---|---|---|---|---|---|
| `dqmm` | `dqmm.cc` -> `dqmm_panel_dyn.hpp` (`panel_dyn<1\|2\|4>`, `dequant_mm_panel_dyn`) | `iron/dqmm_design.py` (`dyn=1`) | **use-once, L1-fed, run-time image** | Built for K = `X_K` (4096) with an x store of `X_ROWS` (128) rows; the L1 and the y chain are for 4 M tiles. The call sets K (a multiple of `K_PAD` 512, at most `X_K`), M tiles 1 / 2 / 4 (at most `X_ROWS` / 32), GLU, and the panels of each core. | plain projections at L <= 128 (K 2048, 512) and L <= 64 (K 4096, GLU); the shared gate \| up at L <= 64; all MoE jobs |
| `dqmm_ab` | `dqmm_ab.cc` -> `dqmm_panel.hpp` (static, `BF16W`) | `iron/dqmm_design.py` | use-once, bf16 W, one panel | built in: K 2048, 2 M tiles | alpha \| beta of a linear layer |
| `dqmm_s` | `dqmm_s.cc` -> `dqmm_stream.hpp` (`dq_panel_dyn`) + `asm/mm_steps.s` | `iron/dqmm_s_design.py` | **stream, reuse, run-time image** | Built for K = `X_K` (4096) with an x store of `STREAM_ROWS` (256) rows at that K. The call sets K, the group (256 or 512 rows), GLU, N, L: BD and lock writes, one RTP word a core, `go` lock | qkv, qkv_attn, z, out, down, router, the shared gate \| up (plain and GLU) at the L where `plan()` takes it |
| `dqmm_k` | `dqmm_k.cc` -> `dqmm_panel_k.hpp` (`panel_k<2\|4>`, `dequant_mm_panel_k`) | `iron/dqmm_k_design.py` | **streamed K, run-time image** | Nothing of K is built in. The call sets K chunks, M tiles 2 / 4, GLU, panels, L, N. x and W go through the mem tile in parts of at most 4 chunks; the fp32 sums stay in L1 over K | any call with K > `X_K` (section 1.9) |

GLU: a panel of W is 32 gate rows over 32 up rows. The kernel writes h = bf16(bf16(silu(gate)) x up), 32 values a panel; y is `[L_pad][N / 2]`.
The image and the stream programs read the same W bytes and give the same y bits.

### 1.3 The modes of the image `dqmm`

The image is one binary (PM 15872 B of 16128 B). The sequence of each call writes the words that make its mode. Nothing else changes.

| what the call sets | how (`host/dqmm_seq.hpp`, `send_items`, `dyn_k_writes`) |
|---|---|
| K chunks, M tiles (1 / 2 / 4), GLU, panels of the launch | one RTP word a core + the `go` lock (the core waits for `go` before it reads the word). One uC a column. |
| K | mem tile words: x S2MM BD length (2 BDs); x MM2S BDs length, D1 step (a row, K / 2 words), D2 step (an M tile); 2 lock values; channel resets and restarts at BD 0 |
| M tiles | x send BD D2 wrap and next-BD fields; the y MM2S chain (16 BDs built for 4 M tiles; the `kNext` table gives the next-BD word of 8 BDs for 1, 2 or 4 tiles) |
| GLU | the shim y BD: `{R*ROWS, lb_rows, 2, half_out}` with a stride-0 dimension (the core sends the whole 64-wide row, h in the second half, both halves go to the same words) |
| L, N | the shim BDs of each item (x block, W panels, y block), as in every program |

Rules: M tiles 1, 2 or 4, at most `X_ROWS / 32` (`kImgTiles`; `img_shape` throws otherwise; `img_tiles(n)` clamps); GLU only with 1 or 2 M tiles; K a multiple of `K_PAD`, at most `X_K` (`kRtMax`).
The 64-row MoE jobs need `X_ROWS` >= 64 (`job_shape` throws). Shapes in the header:
`kK2048` (4 M tiles), `kGlu` (2 M tiles, GLU), `kGluJ1` (1 M tile, GLU), `kGluJ2` (= `kGlu`), `kK512J1` (1 M tile), `rt_shape(K)` (2 M tiles), `img_shape(K, M tiles, glu)`.
`for_rows(shape, L)` takes 4 M tiles for L_pad > 64 only for K 2048 and K 512.
Config keys of the image (step 3, 2026-11-13; `iron/dqmm_design.py`: `read_config`, `check_image`):

| key | meaning | rule | default |
|---|---|---|---|
| `X_K` | K of the x store: the largest K of a call | a multiple of `K_PAD` and of 512; at least 4 chunks of 256 k (one for each core of a column); at most 7680 (the RTP word has 5 bits for the K chunks: 31, even: 30) | 4096 (the most that `dqmm_s` holds at `STREAM_ROWS` 256) |
| `X_ROWS` | rows of x in one mem tile block (the largest L block of a call) | 32, 64 or 128: the fp32 sums of 4 M tiles take 32 KB of L1, so no image has more | 128 (= 4 M tiles: what the image had) |

The mem tile holds 2 x buffers of `X_ROWS` x `X_K` bf16, 2 W and 2 y buffers a core (108544 B) in 3 MiB: at 128 rows `X_K` <= 5632; at 64 or 32 rows the RTP limit 7680 binds first.
**The build STOPS with a message** (no silent lower K) when the image cannot hold `X_K`, for `X_ROWS` above 128 or not 32 / 64 / 128, for `X_K` above 7680 or below the model's K, and for an old config without
`X_K` and `X_ROWS` (`<work>/r2/dq3/bad_config.log`). The L1 (4 M tile sums, 1 y slot) and the y chain (16 BDs) do not depend on `X_ROWS`: the same kernel and host tables for each value.
With the defaults the 8 MLIR files and the params headers are the same as before (only `X_K`, `X_ROWS` are added to each header).
Checked on HW (2026-11-13, `<work>/r2/dq3/`): defaults 4096 / 128 (`make test`: `test_dqmm` 50, `test_dqmm_img` 17 cases + mixed, `test_dqmm_s` 102 PASS, `test_dqmm_plan` 61 cases);
7680 / 64 (a case K 7680; 2 M tiles at most: 171 PASS lines); 5632 / 128 (a case K 5632: 171 PASS lines; the K 5632 case runs 2 M tiles, the 4 M tile mode runs at K 4096). X_ROWS 32 was not run. `test_dqmm_img` skips a case with K above `X_K` and adds one case K = `X_K` (L 64) when no case has it; `c.mt` follows `img_tiles`.

Cost: a fixed 3 to 10 us a call against the static programs the image replaced (RTP words, `go`, the BD writes). The user accepted it
(2026-11-13: validate correctness first). Checks: `test_dqmm_img` (17 cases, K 512 to 4096, L 1 to 192, 1 / 2 / 4 M tiles, GLU; a mixed runlist where K, M tiles,
GLU, L and N change at each call; y equal to the single runs; CPU rel L2 < 6e-5) and the MoE rounds of `test_dqmm`.

Speed of the image (us a call, 2026-11-13): K 2048 N 2048: L 64 89, L 100 130, L 192 188. K 512 N 2048: L 64 33, L 100 49. K 4096 N 2048: L 64 163, L 100 245 (64-row blocks).
GLU K 2048 N 1024: L 1 to 64 57 to 58. The stream programs (section 3, 2026-11-12): qkv L 1024 1048 us; L 3000 3159; out L 1024 783; down L 1024 118; shared gate | up L 1024 249.
A MoE round runs in 8.0 to 9.4 ms (L 256 and 1024).

### 1.4 Programs that are gone (were in `../deprecated/dqmm/`; its README in git history has files, numbers and how to build one again)

| date | programs | replaced by |
|---|---|---|
| 2026-11-12 | `dqmm_k4096`, `dqmm_glu_m4`, `dqmm_glu_m1`, `dqmm_k512_m1`, `dqmm_glu_j2`, `dqmm_k512_j2` | `dqmm_s_k4096`, `dqmm_s_glu*`, the job programs |
| 2026-11-12 night (stage B) | `dqmm_m2` (K 2048), `dqmm_k4096_m2` (K 4096), `dqmm_k512` (K 512): 2 M tiles | the image with K set by the call (`dqmm_m2_dyn`) |
| 2026-11-13 (stage C) | the static `dqmm` (K 2048, 4 M tiles; `kernel/dqmm_k2048.cc`), `dqmm_k512_m4`, `dqmm_glu`, `dqmm_glu_j1`, `dqmm_k512_j1`, `dqmm_m2_dyn` | the image `dqmm` with M tiles and GLU set by the call |
| 2026-11-13 (stage D) | `dqmm_s` (K 2048, 512 rows), `dqmm_s_l256`, `dqmm_s_k4096`, `dqmm_s_k512`, `dqmm_s_glu`, `dqmm_s_glu_l256` | the image `dqmm_s` with K, the group, GLU set by the call |

One image for the L1-fed and the stream-fed programs together is not possible without a run-time switch of the core DMA and of the mem tile BD chains
(section 5). Two images are the limit (user, 2026-11-13).

### 1.8 Stage D: one stream image `dqmm_s` (2026-11-13; in the main tree and in the engine since 2026-11-13; the old files: `../deprecated/dqmm/before_stage_d/` and `stage_d_ab/`)

The six `dqmm_s*` programs are ONE image. K (a multiple of `K_PAD` 512, at most `X_K`), the group (256 or 512 rows), GLU, N and L are words of the CALL,
as for the image `dqmm`. The kernel and the dataflow are the old ones. Files: `iron/dqmm_s_design.py`, `kernel/dqmm_stream.hpp` (`dq_panel_dyn`),
`kernel/dqmm_s.cc`, `host/dqmm_seq.hpp` (`stream_*`, `plan()`). PM 10580 B (limit 16128).

What the call sets:

| word | how |
|---|---|
| K chunks of a core (fill), L blocks of a group (`lb`), GLU, MMAC steps of a panel, panels of the launch | RTP word 0 (`fill \| lb << 4 \| glu << 6 \| steps << 7`) and word 1 (panels), then the `go` lock; one `dq_panel_dyn` call a panel |
| the core ring `[W_0 .. W_(F_MAX-1), Y_0, Y_1]` | a call resets the MM2S channel of the core DMA, writes the next-BD fields of Y_0 and Y_1 (mask write) and starts at BD `F_MAX - fill`. The kernel holds one `w_prod` unit when `fill` is odd and one `y_prod` unit when `lb` is 1 (a W slot of fill i is `(F_MAX - fill + i) & 1`) |
| the mem tile (ONE arena `[x store \| W panel \| Q4_K of 4 cores \| y slots]`, 3 MiB at most) | channel resets, lock values, BD words (base, length, acquire value, steps, the next-BD cut, the release value of W) and the start queue |
| x | one linear BD a source shim (half of the group); the group fits the x store: 256 rows at `X_K` 4096, 512 rows up to K 2048 |
| K 512 | core r takes chunk r // 2 (the send order is the core order) |
| the shim BDs | as in every program |

Config keys: `X_K` (the largest K), `STREAM_ROWS` (rows of the x store at K = `X_K`; 256), `X_ROWS` (the image `dqmm`), `K_PAD`, `AB_K` (K of `dqmm_ab`; it was `D`).
The build STOPS with a message when the arena (3 MiB) cannot hold `X_K` at `STREAM_ROWS` (the most: `X_K` 4096 at 256 rows, 2048 at 512 rows).
The old keys `D`, `V_DIM`, `MOE_I` stop the build with a message. No trace build of `dqmm_s` (`trace_dqmm.cpp` has `dqmm`, `dqmm_ab`).

**The sequence of a stream call** (`stream_sequence`): the writes go on the uCs 1 .. 5, the data on uC 0.
The first op of all 6 uCs is a barrier (rb4). Phase A (minor uCs): the x channels of the mem tiles. Barrier rb5, then uC 0 sends the x of group 0.
Phase B (uCs 1 .. 5, jobs, the biggest first): the other mem tile channels and the cores, while the x data is on its way (about 8 us a group of 256 rows).
Barrier rb6 before the Q4_K. All the writes on uC 0 would take about 35 us more (ESTIMATE: 460 ops of 75 ns).
**Cold-start fault (found 2026-11-13 in `test_dqmm_s --first 1`, k1536 L 1000):** without the first barrier 12 of 20 cold starts gave wrong x rows
(1 to 3 columns, the x of group 1 was stale); reruns never. A delay of 6 reads on each uC gave 20 of 20 and 3 reads gave 14 of 20, so a uC 1 .. 5 must not write before
uC 0 is done with the work of the cold start (a GUESS about what it is). With the barrier: 20 of 20 and 30 of 30 clean starts
(`logs/coldloop_dly*_summary.txt`, `coldloop_fin_*`). Plain writes instead of mask writes, a read after each write, and a delay before the Q4_K did not change it.

**`plan()`** is pure on K, L, N, GLU. `cost_image_us` and `cost_stream_us` are linear in the work (the weights `kCost`, fitted to 66 + 222 HW points: mean error
3.8 % / 1.9 %, at most 16 % / 11 %). The image takes 4 M tiles only for K <= `kFourTileKMax` (2048). The stream group (256 or 512 rows) is the one with the least modelled time (`stream_cost_g_us`; a tie: the larger): a group costs a fixed time
(`s_group_us`, the x load), so K 512 at L 513 takes 2 groups of 512, not 3 of 256 (measured: 119 against 142 us). Model constants are in no code.

**Checks (HW, 2026-11-13, logs in `<work>/r2/dyn_stream/logs/`, all 0 FAIL):** `test_dqmm_s`: default shapes (16 shapes, L 1 .. 3000) 138 PASS; the odd L list
(1, 2, 7, 8, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 1000, 1023, 1024, 2048, 3000, 4095) 400 PASS; K 512 / 1024 / 1536 / 2048 / 4096 x GLU on and off x
N 64, 192, 256, 320, 448, 512, 576, 1024, 1088, 2048, 4096, 4160, 8192, 9216 x the odd L list: 10 x 350 PASS, and a mixed runlist (K, group, GLU, L, N change at each call) each.
y has the same bits as the old static program in every case that has one (K 2048 plain and GLU, K 4096, K 512: 42 of 42 in the A/B, 102 + 300 + 4 x 350 in the sweeps).
Cold starts (`--first 1`, a new process each): 20 starts x 28 cases, 8 shapes x 15 to 30 starts: 0 wrong. `make test`: `test_dqmm` 50 PASS + 2 MoE rounds (8.1 and 9.4 ms, as before),
`test_dqmm_img` 17 cases + mixed, `test_dqmm_plan` 63 cases (5 choices changed against the rule before stage D: router L 1, 8, 32 take the image; shared down K 512 L 256, 511 take the
stream image), `test_dqmm_s` 139 PASS.

**Speed against the six old static stream programs** (us a call, 1 cold + 100 reruns, median of 3, `logs/ab_final.log`, `ab_final_compact.txt`; new / old: median 1.04, 42 cases, y bit-equal in all):

| shape (N x K) | new / old over L 65 .. 2048 | new - old (us) |
|---|---|---|
| qkv 8192 x 2048 | 1.00 .. 1.05 | 4 .. 64 |
| qkv_attn 9216 x 2048 | 1.01 .. 1.04 | 6 .. 57 |
| z 4096 x 2048 | 1.03 .. 1.04 | 7 .. 31 |
| out 2048 x 4096 | 1.01 .. 1.04 | 6 .. 14 |
| router 512 x 2048 | 1.04 .. 1.16 | 7 .. 10 |
| down 2048 x 512 | 0.93 .. 1.17 | -4 .. 10 |
| shared gate \| up 1024 x 2048 (GLU) | 1.03 .. 1.12 | 7 .. 14 |

The cost is a fixed 5 to 10 us a call (three barriers and the writes), not a per-row cost. Old more than 10 % faster (6 of 42, all small calls): router L 65 (47.1 / 40.5 us), 129 (47.5 / 40.9),
257 (67.4 / 60.3); down L 257 (68.9 / 58.8); shared gate | up L 65 (81.6 / 73.8), 129 (82.0 / 73.6). The user rule (2026-11-13): keep a tuned program only if it is more than 10 % faster on the
shapes it serves. These cases are 7 to 10 us and the programs are not faster on the rest of their shapes, so none is kept: THE USER DECIDES.

### 1.9 `dqmm_k`: streamed K (2026-11-14)

Design (the docstring of `iron/dqmm_k_design.py` is the full note):
- An item = one L block (B = 32 x M tiles rows, M tiles 2 or 4) x one round of 4 panels (one panel a core). The 3 columns take the items in turn.
- x goes in parts of KP <= 4 chunks through a ring of `X_BUFS` part buffers in the mem tile; the mem tile broadcasts each part to the 4 cores. W goes to each core in the same parts.
- The fp32 sums stay in L1 over all of K: y is bit-equal to the image `dqmm` (same MMAC order). No K limit: K a multiple of 256 (the W stride limits K to about 453 k).
- x is read again for each round of 4 panels: DDR traffic of x +46 % (B 128) or +30 % (B 64) against the image. The op stays core-bound.
- RTP: word 0 = mt | glu << 3 | panels << 4; word 1 = K chunks. `rerun` is set. PM 12032 B. N a multiple of 64, at least 256.

Results (HW 2026-11-14, `test_dqmm_k`, 1 cold + 20 reruns, y poisoned; CPU check on sampled rows): 25 cases, 0 FAIL, cos 1.0000000, rel L2 <= 1.96e-4.
Bit-equal to `dqmm` at all 7 cases with K <= 4096 and N % 512 == 0. Mixed runlist of 48 calls (K, L, N, GLU change at each call): PASS.

| K | L 1 | L 64 | L 300 | L 1024 | L 4096 |
|---|---|---|---|---|---|
| 8192 | 225.8 (N 2048 glu) | 428.3 (N 4096) | 227.7 (N 320) | 1220.9 (N 1024 glu) | - |
| 12288 | 217.5 (N 1024) | 331.6 (N 2048 glu) | 2401.7 (N 4096) | - | 1745.3 (N 256 glu) |
| 16384 | 823.7 (N 4096) | 154.6 (N 576) | 1655.9 (N 2048 glu) | 4367.3 (N 2048) | 8464.2 (N 1024) |

A/B (us, `dqmm_k` / resident `plan()` program; `--ab 1` and `--ab 2`):

| K x N | L 1 | L 8 | L 32 | L 64 | L 100 | L 128 | L 300 | L 1024 | L 4096 |
|---|---|---|---|---|---|---|---|---|---|
| 2048 x 512 | 34.2 / 76.5 | 34.7 / 76.6 | 34.4 / 76.8 | 34.7 / 76.8 | 45.9 / 48.4 s | 45.7 / 48.4 s | | | |
| 2048 x 1024 | 51.8 / 78.5 | 51.9 / 78.8 | 51.7 / 78.7 | 51.8 / 78.5 | 72.8 / 97.9 | 72.8 / 97.9 | 130.3 / 110.8 s | 333.1 / 236.9 s | 1169.3 / 814.4 s |
| 2048 x 2048 | 70.5 / 135.2 | 72.2 / 113.8 | 72.2 / 115.4 | 71.9 / 133.1 | 102.3 / 131.4 s | 102.1 / 114.8 s | | | |
| 2048 x 4096 | 121.2 / 153.8 | 121.8 / 152.8 | 144.4 / 173.9 | 144.7 / 153.5 | 182.9 / 234.8 | 183.0 / 211.1 | 458.0 / 320.7 s | 1157.0 / 585.8 s | 4526.6 / 2311.4 s |
| 2048 x 8192 | 233.1 / 276.7 | 233.3 / 257.6 | 232.4 / 277.0 | 210.8 / 254.2 | 314.3 / 372.4 | 314.9 / 388.4 | | | |
| 512 x 2048 | 30.7 / 63.3 | 30.7 / 62.3 | 30.6 / 61.9 | 30.5 / 62.2 | 43.0 / 78.0 | 43.0 / 78.1 | | | |
| 4096 x 1024 | 86.6 / 112.9 | | | 86.1 / 113.3 | | | 259.5 / 277.0 s | 614.3 / 520.8 s | 2194.5 / 1956.6 s |
| 4096 x 2048 | 122.0 / 203.2 | 143.8 / 184.0 | 145.2 / 182.5 | 144.8 / 180.9 | 176.3 / 206.7 s | 176.4 / 207.5 s | | | |
| 4096 x 4096 | 246.9 / 255.7 | | | 247.9 / 276.6 | | | 863.0 / 735.4 s | 2227.7 / 1451.2 s | 8632.7 / 5761.6 s |

(s: the resident program is `dqmm_s`, else `dqmm`.) At L <= 128 `dqmm_k` is faster at all 52 points: 0.45 .. 0.97 x, median 0.78 x.
Much of the gain at L <= 64 is the fixed cost of the image without `rerun` (open item of `linear_metadata`), the rest is 1 round an item
(the image takes 2 rounds an item: more columns busy at small N). At L >= 300 the resident images win (1.1 .. 2.0 x): x is read again
for each round and there is no dequant reuse.

`plan()` rule (`kKSmallRows` = 128): K > `X_K` -> `dqmm_k`. K <= `X_K`, no GLU, L <= 128, N >= 256 and `cost_k_us` <= the least resident model
-> `dqmm_k`. Else `dqmm` or `dqmm_s` as before. GLU calls at small L are not measured against `dqmm_k`: they stay on the resident images.
The rule moves qkv, qkv_attn, z (L <= 128), router (L <= 128), out (L <= 128) and down (L <= 128) to `dqmm_k` (`test_dqmm_plan`).
`cost_k_us` = the image formula with 1 round an item; it is close to the HW (50.2 / 51.9, 123 / 146.5, 2472 / 2194 us).

### 1.5 Entry points (`host/dqmm_seq.hpp`)

- `dqmm::linear_metadata(K, L, N, glu, x, w, y)` and `dqmm::jobs_metadata(K, glu, job_rows, n_jobs, N, x, w, y)`: the engine's two entries. `test_dqmm_plan` (CPU only, 61 cases) holds the choice of program.
- `dqmm::panel_metadata(L, x, w, y)`: `dqmm_ab`.
- `dqmm_k`: `Plan::k_img`; `dqmm::k_metadata(K, L, N, x, w, y, glu)` (`rerun` set); `k_check`, `k_rows(L)`, `k_tiles(L)`, `cost_k_us`. Test: `test_dqmm_k` (NPU, `--calls`, `--ab 0|1|2`, `--only`). `plan(K, L, N, glu, resident)`: `resident` = only `dqmm` / `dqmm_s` (for an A/B).
- Inside: `dqmm::metadata(shape, L, N, x, w, y)` (image or `dqmm_ab` shape), `dqmm::stream_metadata(K, L, N, x, w, y, glu)` (`dqmm_s`), `jobs_metadata(shape, ...)`.
- `rerun` is set for the stream programs only (they end each call at the start of their chains; the image does not: measured, engine switch 2026-11-12).
- Build: `make -j12 AIECC_PAR=1 AIECC_J=3` (shared `makefiles/op.mk`; the aiecc runs go at the same time: 8 programs in about 45 s).
  The engine's package is built from `FLM_DLL/.../qwen3_6_moe_npu/config/dqmm.toml` (keys `AB_K`, `K_PAD`, `X_K`, `X_ROWS`, `STREAM_ROWS`).

### 1.6 Program memory (limit 16128 B)

Since 11-17 (asm `dq_words`): `dqmm` 15756 B, `dqmm_s` 10452 B, `dqmm_k` 11916 B (verified 2026-11-17, `make package`). Before:
Image `dqmm` 15872 B (256 B free; it needed a 3-bit M-tile field, one shared plain epilogue through L1, and `optnone` on the one-time fill loop).
`dqmm_ab` 4032 B. `dqmm_k` 12032 B (2026-11-14). `dqmm_s` 10580 B (stage D; before: `dqmm_s` 8820 B, `dqmm_s_glu_l256` 9748 B, the epilogue `glu_rows` is 928 B).
Stack: no function of the `dqmm_s*` cores needs more than 0x280 B; `STACK_BYTES` 4096.

### 1.7 Engine today (verified on HW with the synthetic 4-layer model, `SWITCH_NOTES.md` of the engine)

`project()` calls `linear_metadata`; the MoE round calls `jobs_metadata`; the engine always calls `dqmm_ab`; it calls no `dequant` and no `mm` program.
With the chunks 8, 16, 32, 128, 512, 2048 the programs that run are `dqmm`, `dqmm_s`, `dqmm_ab` (stage D, in the engine since 2026-11-13). After stage C the engine gives the same h, moe_out and logits as before, bit for bit (34 of 34 records).

## 2. Progress log

All dates are 2026. Shapes: qkv 8192 x 2048, z 4096 x 2048, out 2048 x 4096, shared gate | up 1024 x 2048 (GLU),
down 2048 x 512, alpha | beta 64 x 2048. A cycle count is for one core.

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| 11-10 | METHOD: new test | test: 1 cold + 100 reruns, y poisoned before the timed run, cosine and rel L2 limits, edge L | the baseline row below uses it | the old test could pass with a y that was not written |
| 11-10 | baseline | Peano port of the FLM `dequant_mm` kernel, 2 M tiles | qkv L 1024 3896 us; L 2048 7730 us (8.9 TFLOP/s); MoE round L 1024 12.64 ms | - |
| 11-10 | MMAC staging overlap | kernel: the staging of step kb + 1 is in the same block as the 32 MMACs of step kb | qkv L 1024 3896 -> 3219 us; kb step 75.3 -> 36.2 cycles (slot bound 32) | staging and MMACs ran one after the other |
| 11-10 | 4 M tiles + 2 M tile twins | design, kernel, sequence: L blocks of 128 rows, one y slot, y chain of 16 BDs; `_m2` twins for L_pad = 64 | qkv L 1024 3219 -> 2487 us (13.8 TFLOP/s); L 64 290 -> 243 us | one dequant of a chunk serves 128 rows (was 64) |
| 11-10 | flat dequant loop | kernel: one loop of 128 words a chunk (was 8 groups x 16) | qkv L 1024 2487 -> 2403 us; L 256 700 -> 655 us | the loop pipeline fills and drains one time a chunk |
| 11-10 | `dqmm_ab`: W multicast | dataflow: W one time from DDR a column, the mem tile sends it to 4 cores (was 4 DDR copies) | L 1024 168 -> 81 us; L 256 52.6 -> 30 us | 3 of 4 W reads from DDR removed |
| 11-10 | 4 M tile twins for the shared expert | design: `dqmm_glu_m4`, `dqmm_k512_m4` | gate \| up L 1024 675 -> 497 us; down 253 -> 188 us | as the 4 M tile row above |
| 11-10 | GLU epilogue | kernel: `aie::min(-g c, g c)` in place of `aie::abs`; 4 rows a trip | gate \| up L 1024 497 -> 374 us; 136 -> 41 cycles a row; bit-exact | `aie::abs` of an fp32 vector is a scalar lane loop (about 100 cycles a row) |
| 11-10 | FIX: 2 items in flight a column | sequence: `SLOTS` 4 -> 2 | qkv L 1024 2404 -> 2359 us; L 256 655 -> 634 us | a guard against the hang (section 7); not slower |
| 11-11 | `dqmm_s` (new design) | design, kernel, sequence: panel dequant one time into the mem tile, stream-fed MMAC leaf in hand asm, x of a group resident | qkv L 1024 2368 -> 1140 us (30.1 TFLOP/s); L 512 1236 -> 574 us | the dequant runs one time for 512 rows (was one time for 128); 64 MMACs in 69.8 cycles |
| 11-11 | x of a group read one time | dataflow: shims 0 and 1 read half of x each; each stream goes to the 3 mem tiles (was one read a column) | qkv L 1024 1140 -> 1082 us (31.8 TFLOP/s); L 512 574 -> 543 us; x load of a group 47 -> about 17 us | 2 of 3 x reads from DDR removed |
| 11-11 | general `dqmm_s` programs | design: `dqmm_s_l256`, `dqmm_s_k4096`, `dqmm_s_k512` from one source (`fill_plan`) | qkv L 256 644 -> 358 us; out L 1024 1212 -> 806 us; down L 1024 207 -> 123 us | the same design for the other K and for a group of 256 rows |
| 11-12 | two-pass dequant for the MoE jobs | kernel: low nibble rows, then high nibble rows; offset as `1.0 x c'` (V slot). New programs `_j1`, `_j2` | MoE round, 32 jobs a call: L 256 8.26 -> 7.30 ms; L 1024 9.34 -> 8.35 ms; 10.0 -> 8.4 cycles a word | the one-pass loop was M slot bound (6 `vshuffle` + 4 `vbcst.32`) |
| 11-12 | 64 jobs a call | test (an engine setting; the engine has 32) | old programs: L 256 8.27 -> 8.02 ms; L 1024 9.45 -> 9.07 ms. Two-pass: 7.30 -> 7.02; 8.35 -> 8.05 ms | a call costs 20 to 30 us |
| 11-12 | GLU in the stream design | design (knob `glu`), kernel (`dqmm_stream_glu.hpp`), sequence (`glu` flag): new programs `dqmm_s_glu`, `dqmm_s_glu_l256` | shared gate \| up, `dqmm_glu_m4` -> new (median of 3 tests): L 256 136.2 -> 76.4; L 512 196.5 -> 121.6; L 1024 373.8 -> 253.0; L 2048 671.9 -> 505.2 us (17 TFLOP/s). L <= 64: 51.8 (`dqmm_glu`) -> 75.9 (slower). y bit-identical | the dequant runs one time for 256 or 512 rows; the MMAC leaf is stream-fed. The epilogue did not change (C, about 41 cycles a row) |
| 11-12 | engine: GLU on `dqmm_s_glu*` | engine (`project()` with the GLU flag, `kStreamGlu` 65); `dequant` + `mm_glu_cols` and `dqmm_glu_m4` not called any more | synthetic 4-layer model, NPU runlists of a chunk: 512 tokens 17.49 -> 16.40 ms and 16.97 -> 16.47 ms (2 runs); 2048 tokens 55.92 -> 55.33 and 58.28 -> 55.78 ms; h, moe_out, logits of each chunk: the same bits | one call in place of two (L a multiple of 512); the faster program |
| 11-12 | old programs moved to deprecated/ | `dqmm_k4096`, `dqmm_glu_m1`, `dqmm_k512_m1`, `dqmm_glu_m4` (design wrappers, kernel files) -> `../deprecated/dqmm/`; out of `PROGRAMS`, `dqmm_seq.hpp`, the tests | 21 -> 17 programs; no speed change of the programs that stay (`make test` x2: 159 PASS + the stream test) | - |
| 11-12 eve | two-pass dequant in ALL programs | kernel: `dqmm_dequant.hpp` has only the two-pass loop (the one-pass loop and `DQMM_DEQUANT_2PASS` are out) | A/B, same session, new / old us: qkv L <= 64 207.0 / 229.3 (`dqmm_m2`); L 1024 2249 / 2353 (`dqmm`); out L 1024 1428 / 1596; `dqmm_glu` L 64 48.4 / 51.8; `dqmm_k512` L 64 22.6 / 24.5; `dqmm_s` qkv L 1024 1047.6 / 1101.3; L 3000 3158.9 / 3294.8; `dqmm_s_glu` L 1024 248.7 / 254.6. rel L2 against the CPU equal at every case; MoE round equal; PM +96 B a program | 8 cycles a word against 10; the dequant is 26 to 46 % of the core time |
| 11-12 eve | `_j2` programs merged | `dqmm_glu_j2`, `dqmm_k512_j2` -> `../deprecated/dqmm/`; `kGluJ2 = kGlu`, `kK512J2 = kK512`; `Shape::two_pass` out | 17 -> 15 programs; `make test` rc 0, 159 PASS; MoE round L 256 7.28 ms, L 1024 8.39 ms (as before) | with the two-pass loop in all programs they were the same programs |
| 11-12 eve | STUDY, one image for both paths | no code | answer: not without a run-time switch of the BD chains (section 5) | - |
| 11-17 | dequant word loop in hand asm | kernel: `dq_words` leaf (`kernel/asm/dq_words.s`, made by `gen_dq_asm.py`, II 13 for 2 words, both nibble halves in one pass; S rows put the off accumulator in slot m with `vbcst.32`). The two-pass C loop is out | 8 -> 6.5 cycles a word. A/B base / new, warm median of 3 interleaved rounds, us: jobs GLU K 2048 N 1024 L 64 x 32 1252.6 / 1093.4, x 64 1706.4 / 1523.5, L 8 x 32 190.2 / 166.1, L 1 x 32 46.1 / 42.5; down K 512 N 2048 L 64 x 32 640.5 / 561.0, x 64 838.0 / 747.2, L 1 x 32 30.1 / 28.8. lin L 2048: qkv 2194.9 / 2118.7, z 1168.3 / 1129.4, out 1578.7 / 1475.3, router 274.3 / 271.3, shared GLU 512.8 / 512.8, shared down 258.2 / 251.1, attn qkv 2426.5 / 2351.1. y bit-identical (11 of 11 hashes; `make test` all PASS). PM -116 B (verified 2026-11-17, HW run, `<work>/r2/mx/dqasm/logs/ab_ii13.log`) | M slot 13 / 13 and V slot 13 / 13 a trip: slot bound for this op mix |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | qkv L 64 207.0 -> 252.9 (image rerun 227.3); qkv L 1024 1047.6 -> 1097; router L 64 41.8 -> 76.1; down L 64 22.6 -> 61.1; down L 1024 118.3 -> 127.3; GLU L 64 48.4 -> 80.8; alpha \| beta L 64 18.6 -> 21.4; MoE round L 256 7.29 -> 8.09 ms, L 1024 8.41 -> 9.41 ms. Unit: us a call. | stage D (run-time images, accepted): use-once image 8 to 41 % slower than the static programs; the entry runs the image without rerun (+25 us); `fill_idle` +2.9 us for `dqmm_ab` |

- Sum of 11-10 (old programs, baseline -> end of the day): qkv L 64 288 -> 229; L 256 1006 -> 636; L 1024 3896 -> 2350;
  L 2048 7728 -> 4650 us (8.9 -> 14.8 TFLOP/s). z L 1024 1956 -> 1206. out L 1024 2021 -> 1208. Router L 1024 288 -> 185.
  Down L 1024 254 -> 198. alpha | beta L 2048 301 -> 145. MoE round L 256 10.6 -> 8.3 ms; L 1024 12.6 -> 9.4 ms.
- Other shapes of the 11-10 rows, us. Staging overlap: z 1958 -> 1625; out 2022 -> 1688. 4 M tiles: z 1625 -> 1262;
  out 1688 -> 1260; qkv L 256 838 -> 700. Flat loop: z 1262 -> 1228. GLU epilogue: L 256 177 -> 136; L 64 63 -> 52.
  MoE round after the staging overlap and the flat loop: L 256 10.67 -> 9.14 ms; L 1024 12.64 -> 10.63 ms.
- `dqmm_s` rows, old -> new on 11-11, us: qkv_attn L 512 1361 -> 610, L 1024 2651 -> 1219. z L 256 / 512 / 1024
  358 / 638 / 1218 -> 194 / 294 / 584. Router 70 / 126 / 188 -> 42 / 61 / 134. Out 362 / 678 / 1212 -> 205 / 405 / 806.
  Down 64 / 107 / 207 -> 61 / 61 / 123.
- An older table (2026-10-29, for example qkv L 1024 3049 us) is in no log of this machine. It did not reproduce.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). These tables replace the numbers of 2026-11-12 (the tables below; the change against them is in the first remark). `% of model` = model time / measured time.

Engine entry (`dqmm::linear_metadata`: `plan()` picks the image `i` or the stream image `s`; the image runs WITHOUT rerun, the stream image with rerun), us a call:

| shape (N x K) | L 1 | L 8 | L 64 | L 129 | L 257 | L 513 | L 1024 | L 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qkv (8192 x 2048) | 252.7 i | 253.0 i | 252.9 i | 364.0 s | 557.7 s | 1058 s | 1097 s | 2180 s |
| qkv_attn (9216 x 2048) | 255.6 i | 255.5 i | 255.7 i | 397.6 s | 611.8 s | 1177 s | 1207 s | 2404 s |
| z (4096 x 2048) | 150.5 i | 153.8 i | 150.4 i | 202.8 s | 300.4 s | 574.6 s | 586.7 s | 1153 s |
| router (512 x 2048) | 76.0 i | 76.2 i | 76.1 i | 49.0 s | 100.4 i | 132.4 s | 139.1 s | 267.9 s |
| out (2048 x 4096) | 178.6 i | 179.0 i | 178.8 i | 204.4 s | 403.8 s | 599.0 s | 796.5 s | 1580 s |
| down (2048 x 512) | 61.0 i | 61.1 i | 61.1 i | 55.6 s | 69.5 s | 177.3 i | 127.3 s | 242.0 s |
| shared gate\|up (GLU) (1024 x 2048) | 80.6 i | 80.9 i | 80.8 i | 81.7 s | 127.0 s | 232.3 s | 256.4 s | 505.2 s |

Forced paths, both with rerun (`test_dqmm_sweep --mode img`, `test_dqmm_s`): image / stream, us a call:

| shape | L 1 | L 8 | L 64 | L 129 | L 257 | L 513 |
|---|---:|---:|---:|---:|---:|---:|
| qkv | 227.3 / 358.6 | 227.5 / 363.2 | 227.3 / 364.7 | 630.1 / 361.7 | 898.8 / 555.3 | 1481 / 1061 |
| qkv_attn | 231.6 / 403.1 | 231.2 / 400.0 | 231.5 / 400.0 | 688.9 / 401.2 | 1005 / 612.0 | 1641 / 1184 |
| z | 125.4 / 195.4 | 126.4 / 198.1 | 127.2 / 199.2 | 358.1 / 196.5 | 466.9 / 295.3 | 782.0 / 570.4 |
| router | 50.7 / 47.9 | 50.8 / 50.5 | 50.8 / 49.8 | 76.6 / 46.9 | 82.1 / 67.6 | 133.1 / 132.9 |
| out | 162.3 / 207.3 | 162.4 / 209.2 | 161.9 / 207.7 | 305.7 / 207.2 | 514.7 / 408.6 | 856.9 / 604.3 |
| down | 31.6 / 55.7 | 31.7 / 55.8 | 31.9 / 55.4 | 70.5 / 55.0 | 92.7 / 68.9 | 149.2 / 127.5 |
| shared gate\|up (GLU) | 55.9 / 82.4 | 56.0 / 82.3 | 56.2 / 82.3 | 98.1 / 82.6 | 171.5 / 127.1 | 251.5 / 234.0 |

TFLOP/s and % of model (model `7 us + max(2 L N K / 59 TFLOP/s, DDR time)`), engine entry:

| shape | L 1024 TFLOP/s | % of model | L 2048 TFLOP/s | % of model |
|---|---:|---:|---:|---:|
| qkv | 31.3 | 54 | 31.5 | 54 |
| qkv_attn | 32.0 | 55 | 32.2 | 55 |
| z | 29.3 | 51 | 29.8 | 51 |
| router | 15.4 | 37 | 16.0 | 34 |
| out | 21.6 | 37 | 21.7 | 37 |
| down | 16.9 | 45 | 17.7 | 43 |
| shared gate\|up (GLU) | 16.8 | 31 | 17.0 | 30 |

alpha | beta (`dqmm_ab`, N 64, K 2048), us a call: L 1 21.4, L 8 21.4, L 64 21.4, L 129 25.6, L 257 32.8, L 513 50.3, L 1024 83.7, L 2048 148.9.

MoE round (256 jobs, `test_dqmm --moe`): L 256 8.09 ms (44 % of 3.58 ms), L 1024 9.41 ms (44 % of 4.1 ms).

- Against the notes of 2026-11-12 (the static programs of that day): L <= 64 is 19 to 170 % slower in the entry (use-once image: +8 to +41 % with rerun, and the entry runs the image without rerun: +24 to +30 us). L >= 129 (stream image): +2 to +8 % at L 1024 (7 to 10 us; stage D, accepted by the user). The MoE round is 8.09 / 9.41 ms (7.29 / 8.41 ms before stage D): +11 %.
- `plan()` takes the image at L <= 64 for the router, where the stream image is 4 to 7 % faster (rerun); and `down` at L 513 (image 148.6 against stream 126.4 with rerun). Step 7c has the table.
- `fill_idle`: `dqmm_ab` 21.4 us at L 1 .. 64 (18.5 OFF). The other `dqmm` programs: no effect (the ELF uses 6 uCs).

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


After the two-pass dequant in all programs (measured HW, 2026-11-12 18:57 to 19:11: 1 cold call + 100 reruns, y poisoned and
checked, median of 2 runs of the new package against 2 of the package before, in turn). us a call; the first value is the
program the engine calls at that L. rel L2 against the CPU is the same as before in each case.

| case | L 64 | L 100 | L 128 | L 256 | L 1024 | L 3000 |
|---|---:|---:|---:|---:|---:|---:|
| qkv: `dqmm_m2` / `dqmm` / `dqmm_s_l256` / `dqmm_s` | 207.0 | 337.4 | 335.5 | 348.4 (stream) | 1047.6 | 3158.9 |
| qkv_attn | 209.3 | 350.6 | 353.4 | 389.5 (stream) | 1182.1 | 3527.9 |
| z | 112.7 | 184.4 | 183.8 | 189.8 (stream) | 565.5 | 1672.4 |
| router (the engine: stream from L 1) | 42.7 (`dqmm_m2`), 41.8 (stream) | 62.3 / 41.4 | 62.3 / 40.5 | 40.2 | 131.7 | 385.1 |
| out: `dqmm_k4096_m2` / `dqmm_s_k4096` | 150.2 / 198.6 | 215.0 / 198.2 | 215.4 / 197.9 | 405.4 / 197.9 | 1428.3 / 782.8 | 2339.3 (stream) |
| down: `dqmm_k512` or `_m4` / `dqmm_s_k512` | 22.6 / 59.2 | 36.0 / 59.0 | 36.4 / 58.9 | 59.2 / 59.0 | 192.6 / 118.3 | 343.5 (stream) |
| shared gate \| up: `dqmm_glu` / `dqmm_s_glu*` | 48.4 / 73.3 | 87.2 / 75.3 | 86.8 / 73.3 | 124.8 / 73.3 | 418.2 / 248.7 | 739.6 (stream) |
| alpha \| beta `dqmm_ab` | 18.6 | 19.9 | - | 29.1 | 80.6 | - |

At 64 < L <= 128 the 4 M tile `dqmm` beats the stream program for qkv by 4 to 7 % (L 65 334.6 against 349.1; L 96 330.6
against 354.2), for qkv_attn by 9 to 10 %, for z by 2 to 3 %. `dqmm_k512_m4` beats `dqmm_s_k512` by 38 % there. The rest of this
section is the record of 2026-11-12 before the two-pass loop (every `dqmm` number above 4 % too high, every `dqmm_s*` number
about 4 % too high).

Measured 2026-11-12 in place (final test, quiet machine), before 4 old programs moved to `../deprecated/dqmm/`. Each
cell is old / new in us. `-` = not measured on that date (old programs at L 512 on 11-11: section 2).
The old program of the out row at L > 64 (`dqmm_k4096`) and of the GLU row at L > 64 (`dqmm_glu_m4`) are moved: their
cells are the record of the A/B. What the test runs there now is below the tables.

| shape | old program | new program | L 64 | L 100 | L 256 | L 512 | L 1024 | L 3000 | new TFLOP/s, L 1024 | floor us, L 1024 (model) | % of floor |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qkv | `dqmm`, `dqmm_m2` | `dqmm_s`, `_l256` | 228.9 / 374.3 | 347.7 / 365.4 | 636.7 / 367.0 | - / 556.5 | 2360.8 / 1110.3 | - / 3321.9 | 30.9 | 589 | 53 |
| qkv_attn 9216 x 2048 | `dqmm`, `dqmm_m2` | `dqmm_s`, `_l256` | 231.7 / 405.2 | 362.2 / 409.4 | 700.6 / 407.8 | - / 608.5 | 2620.4 / 1218.3 | - / 3652.6 | 31.7 | - | - |
| z | `dqmm`, `dqmm_m2` | `dqmm_s`, `_l256` | 122.7 / 193.6 | 188.0 / 194.5 | 347.4 / 195.2 | - / 294.8 | 1206.5 / 589.4 | - / 1748.5 | 29.1 | 298 | 51 |
| router 512 x 2048 | `dqmm`, `dqmm_m2` | `dqmm_s`, `_l256` | 46.4 / 42.6 | 64.8 / 42.4 | 67.6 / 42.0 | - / 61.9 | 184.8 / 134.8 | - / 396.5 | 15.9 | 56 | 42 |
| out | `dqmm_k4096`, `_m2` | `dqmm_s_k4096` | 164.6 / 205.7 | 243.0 / 205.3 | 362.4 / 204.9 | - / 412.3 | 1211.0 / 814.9 | - / 2415.6 | 21.1 | 298 | 37 |
| down | `dqmm_k512`, `_m4` | `dqmm_s_k512` | 24.5 / 61.4 | 37.4 / 61.2 | 59.3 / 60.7 | - / 60.3 | 197.2 / 121.6 | - / 352.9 | 17.7 | 61 | 50 |
| shared gate \| up (GLU; median of 3 tests) | `dqmm_glu`, `_m4` | `dqmm_s_glu`, `_l256` | 51.8 / 75.9 | 74.3 / 76.0 | 136.2 / 76.4 | 196.5 / 121.6 | 373.8 / 253.0 | 965.9 / 752.2 | 17.0 | 80 | 32 |
| alpha \| beta | `dqmm_ab` | none | 18.5 | 19.8 | 28.8 | - | 79.2 | - | 3.4 (old) | 41 | 52 |

| MoE round | old job programs | two-pass job programs | floor (model) | % of floor |
|---|---:|---:|---:|---:|
| L 256, 32 jobs a call (final test) | 8.33 ms | 7.29 ms | 3.58 ms | 49 |
| L 256, 64 jobs a call (best of 7) | 7.99 ms | 7.02 ms | 3.58 ms | 51 |
| L 1024, 32 jobs a call (final test) | 9.38 ms | 8.41 ms | 4.1 ms | 49 |
| L 1024, 64 jobs a call (best of 7) | 9.03 ms | 8.05 ms | 4.1 ms | 51 |

- GLU, shared gate | up 1024 x 2048 (2026-11-12, median of 3 in-place `make test`, new and old in turn in each case,
  1 cold + 100 reruns), new / old us: L 1 76.8 / 52.1; L 33 76.3 / 51.9; L 64 75.9 / 51.8; L 100 76.0 / 74.3;
  L 256 76.4 / 136.2; L 512 121.6 / 196.5; L 513 231.2 / 253.7; L 1024 253.0 / 373.8; L 2048 505.2 / 671.9;
  L 3000 752.2 / 965.9. y has the same bits as the old program at each L in each run. Against the CPU: rel L2 3.7e-6 to
  1.8e-4, cosine 1.0000000. Other N (first test): N 64 24.8 (L <= 256), 38.7, 74.9, 172.2 (L 512, 1024, 2048); N 1088
  75.4 to 78.6, 120.5, 252.8, 499.8. Run to run: within 3 %.
  Where the stream GLU wins: L > 128 (25 to 44 %). 64 < L <= 128: equal (2 % slower). L <= 64: `dqmm_glu` wins (the new
  program is 47 % slower).
  Against `dequant` + `mm_glu_cols` (L a multiple of 512; `mm` test of the same hour: 170.8 / 269.9 / 548.1 us at L 512 /
  1024 / 2048 for `mm_glu_cols` alone, the `dequant` call not counted): 121.6 / 253.0 / 505.2 us. The stream GLU wins.
- After the move (2026-11-12 13:37, `make test`): `test_dqmm` runs the out shape on `dqmm_k4096_m2` at each L (L 1 /
  64 / 100 / 256 / 1024: 165.1 / 165.1 / 238.1 / 451.5 / 1594.7 us) and the shared gate | up on `dqmm_glu` at each L
  (52.0 / 52.1 / 94.4 / 135.7 / 457.3 us): correct, and slower than the moved 4 M tile programs above 64 rows. From
  L 65 the `dqmm_s*` programs are the ones to call (out 207 / 207 / 812 at L 100 / 256 / 1024). The MoE round runs on
  the `_j1` / `_j2` programs only: L 256 7.28 ms, L 1024 8.36 ms (32 jobs a call), against the CPU rel L2 1.5e-4, 1.9e-4.
- A `dqmm_s*` call runs whole groups: qkv L 1 365.7 us, L 256 367.0 us; L 513 (`dqmm_s_l256`, 3 groups) 1097.5 us.
- `dqmm_s*` with other N (plain, K 2048), us at L 256 / 512 / 1024: N 64 23.0 / 35.1 / 69.2; N 1024 65.8 / 98.0 / 205.7;
  N 1088 64.7 / 102.9 / 205.4. N 8192 x K 512 at L 1024: 862 us (2026-11-11; slow, section 6).
- Floors: design report (7 us + the larger of the DDR time and the MMAC time at 59 TFLOP/s). qkv L 64: 94 us (41 %
  with 228.9 us). qkv L 256: 153 us (42 % with 367.0 us).
- Run to run: the old programs repeat within about 3 % (11-10 to 11-12). `dqmm_s` qkv L 1024: 1104.4 us in the first run of 11-12.
- Numerics against the CPU reference: cosine 1.0000000; rel L2 0 to 5.7e-5 for the projections in the final test (2.6e-4
  for the GLU at L 2048 on 11-10), 1.5e-4 and 1.9e-4 for a MoE round. Test limits: cosine >= 0.99999, rel L2 <= 1e-3 (user).
  The two-pass job programs give the same bits as the old job programs. `dequant` + `mm` gives the same bits as old `dqmm`.

## 4. What limits the speed now

- `dqmm_s` is core bound at 31 TFLOP/s (MMAC peak 59). Trace of 2026-11-11 (K 2048, a panel of 64 features x 512 rows):
  14.5 k cycles a core = dequant 3.8 k (26 %; 2 chunks x (302 read + 1600 dequant)) + MMAC steps 2 x 4.9 k (68 %;
  69.8 cycles a step = 64 + 5.8 stream stall) + 0.8 k other waits. The MMAC is busy 56 % of the time.
- `dqmm_s_glu` (trace of 2026-11-12, L 512, N 768 = 4 panels a column): 21.8 k cycles a panel and core = the `dqmm_s`
  work + 2 x 2352 cycles of the epilogue (17 % of the core cycles). The epilogue loop is 147.0 cycles for 4 rows (36.75 a
  row, no stall). Its slot bound is 62 cycles for 4 rows: 62 M slot operations (the register moves to and from the
  accumulator registers count here) and 48 V slot operations. The MMAC step is 70.2 cycles (64 + 6.2 stream stall).
- Time model of `dqmm_s` (fit): 7 us + for each group (x load about 17 us + 12.1 us x the panels of the fullest column).
  The dequant runs again for each group (L 1024 = 2 x L 512). A call runs whole groups, so the old programs win at small L.
- Old programs: kernel bound. Trace of 11-10 (4 M tiles): about 3500 cycles a chunk of 128 rows; dequant 1616 (46 %);
  fp32 sums to L1 and back 115 cycles a tile (13 %). Small L: launch 12 to 15 us + one item a column.
- MoE jobs: dequant bound. A job of 32 rows takes 30.5 us on 12 cores (old programs). The cores are 93 % busy and the
  dequant is 65 % of the work. With two passes the dequant is about 230 k of 395 k core cycles a job. The word loop is
  8.4 cycles a word (4.0 issued + 0.25 memory stall a half word; V slot bound); since 11-17 the asm `dq_words`, 6.5
  (II 13 for 2 words; M and V slot bound). The DDR floor of a round is 4.1 ms (model).
- MoE jobs of `dqmm` (dyn image, 2026-11-17): TWO bounds of about the same size. Warm us, `test_dqmm_sweep --mode jobs`,
  GLU K 2048 N 1024 L 64 x 32 rows: real 1245; no dequant word loop 1204; no compute at all 1196. The no-compute time is
  the y path: y is written to DDR in 64 to 128 B runs at a 1 to 4 KB stride (GLU writes each run 2 times). With y in DDR
  row order ("y item order", section 5): no compute 770, no dequant word loop 775, real 1236. So the dequant word loop
  (about 460 us of 1236) and the y write pattern each bound the job alone. A gain needs both. Down K 512 N 2048: the y
  path costs only 3 to 13 % (no compute 545 -> 494 at L 64 x 32). (verified 2026-11-17, HW run, `<work>/r2/mx/dq/*_jobs.log`)
  Correction (11-17, later): the asm word loop (6.5 cycles a word, was 8.4) alone gives GLU L 64 x 32 1253 -> 1093
  (-12.7 %). So the y path does not fully hide the dequant (verified 2026-11-17, HW run, section 2).
- `dqmm_ab`: DDR bound (x 4 MB + W 4 MB + y 1 MB at L 1024): 79 us against a floor of 41 us (model).
- Clock: 1.2 GHz (design report, HW). The old notes used "about 1 GHz". The cycle counts are from traces.

## 5. Tries that did not work

One image for both paths (user decision U2, 2026-11-12: try it first). Studied, not built (the numbers are measured on the
built packages, section 1 and "How to build"):

| quantity | reuse path (`dqmm_s_glu`) | use-once path (`dqmm_glu`) | one image |
|---|---|---|---|
| PM image | 9736 B (before the two-pass loop) | 8948 B | about 14.6 to 15.1 KB if the dequant, `fill_pick` and the core body are shared (code only in one path: `mm_steps` 4212 B, `glu_rows` 928, `dq_panel_glu` 192, `dq_fill` 128, `read_chunk` 160): fits 16128 B |
| core DMA | no S2MM; 2 stream input ports (W, Q4_K + x); MM2S 0 chain [W, W, y, y] | S2MM 0 (x) and 1 (W) with lock chains; MM2S 0 chain [y, y] | one static CDO: one BD chain on core MM2S 0, one set of S2MM chains |
| mem tile channels | S2MM 0, 6 (x), 1 (Q4_K), 2..5 (W part, y); MM2S 0 (W to the 4 cores' stream port 0), 1 2 3 5 (Q4_K + x to port 1), 4 (y) | S2MM 0 (x), 1 (W), 2..5 (y); MM2S 0 (x to the 4 cores' DMA), 1 2 3 5 (W), 4 (y) | the same MM2S channels need other destinations (core stream port against core DMA) and other BD chains and lock inits |
| mem tile BDs a column (as generated) | 68 | 62 | 130 |
| L1 of a core (128 KB) | 94.5 KB (W 2 x 32, Q4_K 9.5, y 2 x 4, GLU tile 8, scale 3, pick 2) | 108 KB (2 M tiles; 124 KB with 4) | 203 KB without a shared buffer |

So PM is not the problem. The array is: a circuit route has one destination per channel, and a BD chain is in the CDO.
The path would be chosen by the sequence writing mem tile and core BD words and pushing tasks ("task mode", `../redesign/single_pdi/REPORT.md`
Q4): the user said no single-program refactor now (U3). The programs stay separate by L range and by K.

| try | result | rule to keep |
|---|---|---|
| One image for both paths (above) | not possible without task mode | Keep the programs; the engine picks by L. |
| 4 M tiles for L_pad = 64 (11-10) | qkv L 64 240 -> 360 us: the 64 rows run two times | Keep the 2 M tile twins for L_pad = 64. |
| M tiles stay in the accumulators, M_TILES <= 2 (11-11) | qkv L 64 230.1 -> 238.5 us; MoE round L 256 8.35 -> 9.06 ms, L 1024 9.41 -> 9.96 ms. Reverted | With the dequant inline, Peano makes the word loop 14 bundles (10 as a function). With the dequant as a call, Peano saves all 64 accumulators. |
| Fused dequant + MMAC leaf (11-11, slot count only) | today's chunk order: a step is 128 cycles or more (limit about 90): 128 scalar loads and 112 M slot ops. Not built. A new Q4_K order (design report, model: qkv L 1024 692 us): not allowed, the format is frozen (user) | Today's Q4_K order needs a pre-pass dequant (`dqmm_s`). |
| `dqmm_s` first form: x of a group read one time a column | qkv L 512 574 us against 543 us | Read x one time for all columns. |
| One-pass dequant with `1.0 x c'` (11-12, compile only) | 11 bundles a word (10 before) | Register pressure: the ones vector and the bias reload in each trip. |
| Low pass with `vsel.8`, both a of a word in one 32-bit load (11-12, compile only) | 5 bundles a half word (two-pass: 4) | The store pointer with a conditional step keeps the loop long. |
| `aie::select` on 128 bytes, `load_unaligned_v` (11-11, compile only) | scalar code | Do not use them in the dequant. |
| One uC a column for `dqmm_s` (11-11, not built) | 9 BDs and 5 tokens a group on uC 0; x comes from shims 0 and 1 for all columns | A uC split does not pay for 9 BDs. |
| Stream leaf of `dqmm_s` for a MoE job (11-12, from trace numbers) | saves 2 k of 22 k cycles a panel; the stream read of the Q4_K costs 1.2 to 2.4 k. Not built | A job has one L block. The lever is the dequant loop. |
| `unroll_count(4)` alone on the GLU epilogue (11-10) | 65 cycles a row (41 with the stage-by-stage form) | Write the 4 rows stage by stage. |
| Other C forms of the GLU epilogue (11-12, compile only, bundles of the loop a row; `<work>/r2/glu_epi`) | 4 rows a trip 36.75 (the form in use); 1 row 68; 2 rows 49; 8 rows 40.75; g and u read again from L1 for the last stage 40.75 (4 rows), 44.5 (2 rows); three loops of one row with fp32 scratch (e, sigmoid, h) 21 + 38 + 21; the same three loops with 4 rows a trip 13.25 + 27.75 + 8 = 49 | Peano does not pipeline these loops over their trips: a loop of one row costs the latency of its chain. The stage-by-stage form with 4 rows is the best C form. Less needs hand asm. |
| 4 items in flight a column (`SLOTS` 4) | not faster; 1 hang in 3 test runs (not proven as the cause) | Keep 2. |
| y item order (dyn image, 11-17): the mem tile puts y of an item in DDR row order (3 item buffers of `X_ROWS` x 256 words, 6 S2MM BDs a core, 3 MM2S BDs, D1 wrap 1 for GLU), the shim writes 512 B / 1 KB row runs, GLU writes once | bit-exact (12 of 12 job cases PASS, cos 1.0). Jobs: GLU L 64 x 32 1245 -> 1236, x 64 1697 -> 1696; down L 64 x 32 615 -> 631; L 1 +2.5 to +3 us (6 more control writes a call). No-compute time 1196 -> 770. Max `X_K` at 128 rows 5632 -> 5120. Reverted; patch `<work>/r2/mx/dq/yi_y_item_order.patch` (verified 2026-11-17, HW run) | Apply it again only with a dequant word loop below about 5 cycles a word. With the 6.5 cycle asm loop (11-17), new / new + patch, us: GLU L 64 x 32 1098.5 / 1083.8, x 64 1538.4 / 1557.5; down L 64 x 32 566.0 / 565.0, x 64 755.1 / 739.2; L 1 jobs +2 to +3 us. No gain: not applied (verified 2026-11-17, HW run, `<work>/r2/mx/dqasm/logs/ab_new_vs_yi.log`). |
| W on shim MM2S 2 (W off the x shim channel, 11-17) | hang: `wait_tcts` shim S2MM 0, ERT timeout | Dropped. |
| x mem tile send linear (probe, 11-17, no compute) | 1196 -> 1156 us | The x read is not the bound. |

## 6. Open items

1. (done 2026-11-12) Engine switch (section 8). Open: the real model (40 layers) on a machine that has it.
2. `dqmm_s`: dequant one time a call, not one time a group of 512 rows. The MMAC waits during the dequant (26 % of a panel).
3. `dqmm_s`: stream stall 5.8 cycles a step (the `mm_stream` leaf has 2.8). The Q4_K read loop is 4 cycles a read (slot bound 2).
4. MoE round: (a) 64 jobs a call in the engine, -3 % (measured). (b) Dequant below 8 cycles a word: needs fewer scalar
   loads and a store pointer with no conditional step, or hand asm. Done 11-17: asm `dq_words`, 6.5 cycles a word,
   jobs -10 to -13 % (section 2). Below 6.5 needs fewer M + V ops a word (both slots are full). The y item order
   patch gave no gain on top of it (section 5). (c) GLU epilogue: 164 cycles for 4 rows, slot bound 60;
   5 % of a job (model). (d) fp32 spill of the M tiles: 900 cycles a panel at 32 rows; 5 % (model).
5. (done 2026-11-12 evening) Two-pass dequant for all programs: old programs -4 to -10 %, `dqmm_s*` -2 to -5 % (measured, section 2).
5b. `dqmm` (4 M tiles, K 2048) wins only 2 to 10 % at 64 < L <= 128 (qkv 335 against 349 us, qkv_attn 353 against 389, z 184 against
   188 at L 128, measured 2026-11-12). The user rule "no old design for a small gain" would remove it: the engine would call
   `dqmm_s_l256` from L 65 (kStreamQkv 65 in `qwen3_6_moe_prefill.hpp`; about 5 us a call at the 128-token chunk). Not done: the engine calls it.
6. GLU epilogue of `dqmm_s_glu*` in hand asm. The C epilogue (`glu_rows`, the code of `glu_tile`) is 36.75 cycles a
   row (trace). Its cost by difference to the plain program at the same N in the same test (N 1024: 65.0 / 98.5 / 205.4
   us at L 256 / 512 / 1024, 11-12): 11.4 / 22.2 / 46.2 us, 15 to 18 % of the call. A row has 12 V slot operations: the
   bound is about 12 cycles a row if the values wait in L1 and not in the accumulator registers (model: -15 us at
   L 512). Not built: the chain of a row is about 68 cycles long (16 operations), so 5 rows are in flight with 8 vector
   registers; the gain for the DLL is small (one call a layer). The same epilogue is in the MoE job programs (item 4c).
7a. Small L of the GLU (and of each `dqmm_s` shape): at L <= 64 the stream design does 256 rows for 6 panels a column,
   one after the other (76 us); `dqmm_glu` does 12 panels at a time (52 us). The cause is the structure (PROGRAMS.md
   section 7, class C3). A form that can win (model, not built): a program for L <= 64 where 3 cores of a column
   dequantize the panel while the 4th core does the MMAC and the epilogue of the panel before (2 panel W buffers in the
   mem tile): about 7.1 k cycles a panel in place of 10.9 k, 48 us for the shared gate | up.
7. `dqmm_ab`: W resident for more L blocks, or a fusion into the qkv launch (same x). Floor 41 us against 79 us (model).
8. N 8192 x K 512 on `dqmm_s_k512`: 9 us a panel at L 1024 (862 us). The cause is not known.
9. The cause of the hang (section 7).
10. `dqmm_k` (2026-11-14): (a) GLU at L <= 128 against `dqmm_k` not measured (plan keeps the resident images). (b) x is read again for
   each round of 4 panels (no broadcast of x across the 3 columns). (c) Kernel instances `panel_k<2>` and `<4>` only. (d) The mem tile BD
   step encodings mirror `dyn_k_writes`; not checked against the KB. (e) The engine package must be copied again (`make copy`) to get `dqmm_k`.

## 7. Known faults and limits

- `dqmm_k` (2026-11-14): K a multiple of 256 (about 453 k at most: the 22-bit W step), N a multiple of 64 and at least 256 (else `k_check` stops
  with a message). L has no limit (rows padded to 64 or 128, `k_rows`). The CPU-vs-NPU bf16 differences of the test are rounding (the image `dqmm` gives the same y bit for bit).

- Step 7c (2026-11-14, `<work>/r2/t7c/summary.md`, about 460 NPU processes; logs not in git). `make test` rc 0 (50 + 17 + mixed + 139 + 63, 0 FAIL). New host tests: `test_dqmm_limits` (60 rows with `--package`, 42 host only: K above `X_K`, K not a multiple of 512,
  L 0, N not a multiple of 64 (stream) or 256 (image), M tiles, job rows, n_jobs <= 0, strides: each stops with a message), `test_dqmm_sweep` (modes `lin` = `linear_metadata`, `img` = the image forced, `jobs` = `jobs_metadata`; CPU check on sampled rows,
  guard rows, cold y = rerun y bit for bit, `--first 1` = cold start only). Result: the plan path at 35 L values (1 .. 4097, the odd ones) for qkv, qkv_attn, z, router, out, down, shared gate | up: 245 PASS; the image forced, K 512 .. 4096 x N 512 .. 9216 x GLU x 26 L: 1820 PASS;
  plan at K 512 .. 4096 x N 64 .. 9216 x GLU x 9 L: 900 PASS; jobs: 5 K / N sets x 13 job counts (1 .. 64) x 32 and 64 rows: 130 PASS; 65, 96 and 128 jobs a call PASS (64 is only the engine's largest call size); alpha | beta at 35 L: 35 PASS.
  Cold starts: image 20, `dqmm_s` (K 1536 L 1000 and qkv L 257) 20, plan 20: all clean (the barrier fix holds). Mixed runlists, 3 rounds: `test_dqmm_img` 3 x (17 + mixed), `test_dqmm_s` 3 x (30 + mixed of 14): PASS.
  Fix: `jobs()` with 0 jobs now says "n_jobs 0: at least one job" (it threw `vector::_M_range_check`).
- Step 7f (2026-11-14, `<work>/r2/fault2/LOG.md`, about 2000 NPU processes, logs `p1_` .. `p44_`, `vf_`, `vf2_`) = FINDING 1, `test_dqmm --moe <35 L> --jobs J`
  ends with `ERT_CMD_STATE_TIMEOUT` (`HWSCH_FAILURE`, 0 uC reported). State: the cause in hardware terms is NOT proven. It is NOT a fault of the call
  sequence of the image and NOT a regression of stage C / D. What is VERIFIED (numbers: processes that fail of processes run, same driver, 300 loops
  of the round or list; the reproducers are in `fault2/drv/test_pair.cpp` and the test below):
  1. A hang inside ONE call, in ONE column. Poison probes (64 B of y at rows 0 and 31 of the 4 column blocks of every call, set before each
     run; `--poison 4`): the calls before the hanging call are complete; the hanging call has written 3 of its 4 column blocks; the missing one
     is item 1 (column 1) or item 2 (column 2) (5 faults read). The first and the last call of the list are not special (`--poison 2/3`). The
     host gets the timeout after 1.0 s (the driver's timeout), the y of the calls after it is untouched: it is not a lost completion interrupt.
  2. The DATA of one job decides. `h_ctl.bin` = the h of a gate|up run (75 % zero rows). The hanging call is always the call that reads the
     rows 4224 .. 4607 (jobs 132 .. 143, "window 11"); with the windows shifted by 5 calls the hanging call moves from 11 to 6 (10 of 40). Alone:
     job 133 (15 non-zero rows, then 17 zero rows) 3 of 8; expert 133 with the rows of job 20: 0 of 8; expert 20 with the rows of job 133: 1 of 8.
     Change the data of that job a little and the fault is gone (8 procs each, ctl 2 of 8): rows interleaved with zero rows 0, zero rows
     filled, rows reversed, Gaussian values, 5 rows: 0 of 8 each. x data 4 variants of the whole pool (scale, clip): same rate; dense or
     Gaussian (zero rows kept): 0 of 15. A list that does not read that window never fails: this is why "short lists", "J = 4, 5, 8" and
     "needs the gate|up -> down switch" looked true (they were not: a dn-only list with the same h fails 5 of 20).
  3. Only WARM kernels. One list of 40 dn1 calls of job 133: 7 of 16 (blocking wait). Every call a cold kernel (`--maxruns 1`, own submit, blocking
     wait): 0 of 16. The engine's `npu_dynamic_list` (every call a cold kernel): 0 of 16 (and 0 of 15 on the dn12 x 21 list, 0 of 30 on the round).
     Cold + warm pairs (`--maxruns 2`): 2 of 16.
  4. The state of the HOST changes the rate. Polling `runlist::state()` instead of the blocking `wait()`: 0 of 16 (blocking 7 of 16) and 0 of 15
     (3 of 15). 4 busy CPU threads: 0 of 15 (1 busy thread: 6 of 15; idle machine 5 of 15 and 6 of 15). A busy-wait of 100 / 300 / 1000 us after the
     run (host awake): 0 of 15 each; a sleeping gap of 2 ms: 7 of 15; host work of about 1 ms before each submit (memset and sync of 3 MB): 0 of 25;
     a busy-wait before the submit, blocking wait: 500 us 1 of 15, 100 us 3 of 15 (0 us 4 of 15); a CPU thread that streams a 1 GiB array: 6 of 16 (4 of 16 without).
     The loaded host runs the list 9 % faster (3.30 against 3.6 ms).
  5. The old static programs hang too: the 32-row job program `dqmm_k512_j1` (package of 2026-11-13 00:16, the 2026-11-12 test) on the same
     40-call list of job 133: 11 of 16 (the image: 4 of 16). The earlier "old programs 0 of 20" came from a list that runs job 133 300 times
     a process. The rate of the same data depends on what the other columns do at the same time (job 133 alone 2e-5 per run on the image,
     inside a 12-job call about 1e-3).
  6. REFUTED (one change per variant, 12 to 40 procs): the per-column uC split (all on uC 0, tokens to column 0: 4 of 20; image 4 of 10); the
     order RTP word -> `go` lock (words first, locks last: 7 of 20); idle uCs (every kernel uses 6 uCs); runlist chains (`max_runs` 8 and 16: the
     same rate; lists of 16, 21, 30 calls: the same); time in the run (call of 100, 154, 290 us: the same call); a gu -> dn transition (dn only
     fails); the unbalanced 4-job tail; OpenMP passive wait (3 of 12 as the baseline); a lost interrupt.
  7. The program memory reload removes it. Launch library recipe of the WARM kernel changed in a private copy (`fault2/ll_w*/launch/kernel/pipeline.hpp`),
     job 133 list, 16 procs each: baseline 7 of 16; the warm kernel resets the whole array like cold (w1): 7 of 16; the warm kernel also loads the
     PM of the cores (w2): 0 of 16; both (w3): 0 of 16 (+5 us a call). R (`--moe 256 --jobs 12 --iters 300`) with w2: 0 of 20 (the baseline of the same script 2 of 10). Extra time
     without PM traffic (8 more reset parts a warm call, +16 us a call): 7 of 16 (baseline 4 of 16; w2 0 of 16 again): the PM load matters, the time does not.
  GUESSES (ranked): 1. a timing / power margin of this machine (an engineering-sample CPU, `AMD Eng Sample`): the data of one job, the
  activity of the other columns and the power state of the host together set the rate; no software state of the sequence is involved.
  2. The PM of the cores (item 7): the state of the program memory that a cold kernel rewrites in every call and a warm kernel keeps (a corrupted instruction word, or a
  PM / ECC state); time alone does not help. 3. The firmware (HWSCH) with the host's wait mode.
  Not testable without admin: `xrt::aie::device::read_aie_reg` (needs admin mode) after a stall would show the column's DMA / lock state.
  Smallest reproducer (3 s a process, 5 to 8 of 15 fail on this machine, blocking wait): `fault2/bin/pair.exe --package build/pkg --hfile h_ctl.bin
  --offsets 1 --spec dn12x21 --loops 300`; for one job: `--spec dn1x40 --fixjob 133 --loops 400`. The job data file and the drivers are in
  `<work>/r2/fault2/` (not in git).
  MITIGATION (verified): run job calls as the engine does, through `npu_dynamic_list`: `test_dqmm --moe L --jobs J --dyn 1` (new option, default 0 =
  the old runlist). VERIFIED with `--dyn 1`: the round R 0 of 30 (main test exe; warm control 2 of 10) and 0 of 30 (private copy; warm control 4 of 10); the 35 L list at J = 1, 2, 3, 7
  0 of 20 each (warm control, 3 runs each: 0, 1, 1, 2 fail); `make -C dqmm test` rc 0, 273 PASS lines, 0 FAIL (image 17, plan 63, dqmm_s 139).
  The engine's MoE path is the dynamic list; no fault in its tests (4 layers x many rounds). A warm runlist of job calls (the test default, a
  `rerun` or warm list of other ops) can still hang at random on data like this; keep polling-wait or cold calls for such a path.
- Step 7c FINDING 2 (plan(), not a regression): the cost model of the image underrates a call of 3 or more 128-row blocks. With both paths run with rerun 1 (90 cases, 15 L x 6 shapes): router L 257 .. 384 takes the image (82 us, model 72) and the stream image runs 67 us (+22 %);
  down L 513 .. 640 takes the image (147 us) and the stream image 127 us (+15 %). Router L 1 .. 64: image 50.1, stream 47 us (+5 to 7 %). The other 78 cases are within 5 %. Not changed (a new fit is your decision; `test_dqmm_plan` holds the choices).
- Step 7c NOTE (timing): the engine's entry `linear_metadata` runs the image without rerun (a full launch): qkv L 1 .. 64 252.4 us against 227.3 us with rerun, router 75.9 against 50.1, down 61.0 against 30.9, GLU 80.5 against 55.4.
  The numbers of section 3 are rerun numbers; the 11-12 static programs were 7 to 37 % faster at L 64 than the image with rerun (qkv 207.0 / 227.3, qkv_attn 209.3 / 232.0, z 112.7 / 124.1, router 42.7 / 50.1, out 150.2 / 161.3, down 22.6 / 30.9, GLU 48.4 / 55.4),
  the same as after stage C (section 1.3: K 512 N 2048 33, K 4096 N 2048 163, GLU 57 to 58 us). The stream numbers are those of `ab_final` (0.97 to 1.01). MoE round 8.09 ms (L 256), 9.4 ms (L 1024); alpha | beta 18.5 us.
- OPEN. Intermittent hang: the y token of one column (shim S2MM 0) does not come (`ERT_CMD_STATE_TIMEOUT`, uC
  `wait_tcts`). Seen 3 times, each time in an OLD program: 2026-11-10 on the baseline (chain test, a program switch from
  `dqmm_glu` to `dqmm_k512`); 2026-11-10 with `SLOTS` 4 (`dqmm_m2`, the 40th call of a rerun runlist); 2026-11-12
  (`dqmm_m2`, a rerun call in the first runlist, just after tests of other ops used the NPU). The same binary passed
  after each hang. Not seen: in 30000 reruns of qkv L 64 on each of 2 builds, in 30 test runs of the `SLOTS` 2 build of 11-10,
  in 3 test runs and 20 cold starts after the hang of 11-12. A test run is about 7000 launches. The cause is not found.
  Suspects: mem tile double buffers with lock chains that keep their phase over launches; shim BD reuse after a token wait.
  The hang of 11-12 has the signature of the platform fault (a rerun kernel times out): its cause (a uC with no work in a call of a runlist) is fixed in the launch library, 2026-11-14, see `../rms_add/NOTES.md` section 7.
- No hang in `dqmm_s*`: 3 test runs (129 PASS each), 20 cold starts, the final test of 11-12 (131 PASS, 0 FAIL).
  `dqmm_s_glu*` (2026-11-12, 12:20 to 13:04): the first cold call of each program alone, 4 `make test` (161 PASS, 0 FAIL
  each; the last one on the final files), 20 process starts with a cold call of each program (40 PASS), the trace run
  (PASS). No fault.
  The 4 M tile hang of the FLM design did not reproduce here (30 test runs).
- Final pass (2026-11-12 evening, two-pass dequant in all programs, 15 programs): `make test` 3 times (19:32, 19:33, 19:34: 159 PASS,
  0 FAIL each; the first run of a new kernel was the A/B of 18:57, one `make package` before); 20 process starts (each a cold call)
  of: `test_dqmm` qkv / out / shared gate | up / down / ab at L 64 (the 2 M tile programs and `dqmm_ab`), qkv / down at L 128 (the 4 M tile
  programs), qkv + a MoE round at L 256 (the job programs), and `test_dqmm_s --first 1` (the 6 stream programs, 102 cases a start):
  0 bad exit codes, 0 FAIL, no `ERT_CMD_STATE_TIMEOUT`. y has the same error against the CPU as before in each case. Stack: no function
  of any program needs more than 0x280 B (`llvm-readobj --stack-sizes`). `make trace TRACE_PROGRAM=dqmm_glu` and `=dqmm_s` rc 0 (the
  traced run PASS), `make dataflow` for both rc 0 (2026-11-12 19:41 and 19:44; no `KERNEL_SRCS`, so every kernel was built again).
- Limits, old programs: N a multiple of 256, at least 512 (`dqmm_ab`: one panel of 64). L_pad = L rounded up to 64; rows
  past L are read and written. K a multiple of 512 (only this model's K ran on HW). 1 to 64 jobs a call (32 and 64 ran on HW).
- Limits, `dqmm_s*`: K = 256, 512, or a multiple of 256 from 1024. N a multiple of 64. x and y need
  `stream_padded_rows(K, L)` rows (a multiple of 256 or 512). The group (x + panel W) must fit the mem tile of 3 MiB:
  K 2048 holds 512 rows, K 4096 holds 256 rows. GLU: only K = `D` (2048) has programs; another K needs a line in
  `PROGRAMS` of `iron/dqmm_s_design.py` (`glu=1`) and the two small files of a program. `stream_program` throws
  "no program for K .. with GLU" for a K with no GLU program. Not supported: K 768, bf16 W, MoE jobs.
- Test. `make test ARGS=...` gives the options to both tests, and their shapes differ. Run one test by hand for options.
  `make test` built the whole package again one time (2026-11-12); the cause was not looked for.
  `kernel/asm/mm_steps.s` links into each kernel object, so a change of it relinks the old programs too.
- Trace. 4 traced cores overrun the 4 MiB buffer: trace 2 cores. Give `KERNEL_SRCS` (4x faster). `trace_dqmm.cpp` has a `kProgs` line for each program of `PROGRAMS`.

## 8. Engine change list

State 2026-11-12: DONE (items 1 to 6; since the night of 2026-11-12 the thresholds are in the op: `dqmm::linear_metadata`). The list
stays as the interface of the op. The engine must not name `kK4096`, `kGluM4`, `kGluM1`, `kK512M1` (moved).

1. Projections with L > 128 (qkv, qkv_attn, z, router, out, shared down): create the app with
   `dqmm::stream_metadata(K, L, N, x, w, y)`. `rerun` is allowed. `w` is the same Q4_K buffer as for `dqmm::metadata`.
2. x and y need `dqmm::stream_padded_rows(K, L)` rows. Rows past L are read and their y rows are written.
   N: a multiple of 64 is enough (the router can be N 256; its 256 zero rows are not needed).
3. Where `stream_metadata` is used, the pair `dequant` + `mm` and the "wb" buffer are not needed for that projection.
4. L <= 128, alpha | beta: no change (`dqmm::metadata`, `dqmm::panel_metadata`). Section 3
   shows that the router (each L) and out (L > 64) are faster on `dqmm_s*` at smaller L too.
4b. Shared gate | up (GLU), new on 2026-11-12. For L > 64 call
   `dqmm::stream_metadata(D, L, 2 * MOE_I, x, w, y, true)` (the last argument is the GLU flag; `rerun` is allowed).
   `w` is the Q4_K buffer that `dqmm::metadata(dqmm::kGlu, ...)` takes. y is `[L_pad][MOE_I]` bf16 with the same
   layout and the same bits. x and y need `dqmm::stream_padded_rows(D, L, true)` rows. For L <= 64 keep
   `dqmm::metadata(dqmm::kGlu, ...)` (`dqmm_glu`: 52 us against 76 us). In the engine's `project()` this is the
   stream call with `shape.glu` as the flag and a threshold of 65 rows.
   Then the engine needs no `dequant` + `mm::metadata(mm::kGlu, ...)` pair, no "wb" buffer for the shared expert, and
   no `dqmm_glu_m4`. Programs that the DLL then does not call: `dqmm_glu_m4`, `mm_glu_cols`, and `dequant` (if no
   other call uses it). Done on 2026-11-12: the engine includes neither `mm_seq.hpp` nor `dequant_seq.hpp`.
5. MoE jobs (no engine change on 2026-11-12 evening: `kGluJ2` and `kK512J2` are the names of `kGlu` and `kK512` now; the engine's
   package copy loses the folders `dqmm_glu_j2`, `dqmm_k512_j2`, delete them there): take the shapes `dqmm::kGluJ2` / `kGluJ1` (gate | up, 64 / 32 rows) and `dqmm::kK512J2` / `kK512J1` (down) in
   `dqmm::jobs_metadata`. Arguments, binds, pool layout and Q4_K bytes are the same. y is bit-identical.
6. `kJobsPerCall` can start at 64 (`{64, 32, 16, 8, 4, 2, 1}`): -3 % a round.
7. Copy the package as one unit: 15 programs, `dqmm_seq.hpp` and the params headers it includes. The engine's `pkg/dqmm/` of an earlier copy
   still has `dqmm_glu_j2` and `dqmm_k512_j2` (moved 2026-11-12 evening): delete them (no API change: `kGluJ2`, `kK512J2` name
   `dqmm_glu`, `dqmm_k512`). Both programs are the same code as before plus the two-pass loop: no engine test is needed beyond `make synth`.

## 9. How to build, test, trace; where the detail is

- `make -C dqmm package | test | trace | dataflow`. `make test` runs `test_dqmm` (the L1-fed programs, chain, MoE rounds
  with the job programs against the CPU) and `test_dqmm_s` (`dqmm_s*`). Options of the tests: `--shapes`, `--L`,
  `--calls`, `--moe`, `--jobs`. A full `make test` takes about 1 minute.
  `test_dqmm_s` has the GLU shapes `gu_glu` (1024 x 2048), `glu64`, `glu1088`. For `gu_glu` it runs `dqmm_glu` (64-row
  blocks at each L) on the same data, in turn with the new one, and compares y bit for bit (`--old 0`: not).
  `--first 1`: only one cold call of each case (the first run of a new program).
- More tests (step 7c): `test_dqmm_sweep.exe --package build/pkg --mode lin|img|jobs --K .. --N .. --L .. --glu 0|1|2 [--calls 100] [--rows 32,64] [--tiles 2|4] [--first 1]`;
  `test_dqmm_limits.exe [--package build/pkg]` (host throws; with the package also the sequence refusals).
- Old programs: git history, `../deprecated/dqmm/README.md` (files, reasons, how to build one again).
- `make trace TRACE_PROGRAM=<program> KERNEL_SRCS=<abs path>/dqmm/kernel/<program>.cc` (default program `dqmm`). The trace
  shape of a program is `trace_l`, `trace_n` in `PROGRAMS` of the design file. Output in `build/trace/<program>/`.
- `config.toml`: `D` (K of the plain, GLU and `dqmm_ab` programs, 2048), `V_DIM` (K of out, 4096), `MOE_I` (K of down, 512), `K_PAD` (512), `X_K` (K of the image's x store, 4096), `X_ROWS` (rows of its x block, 128).
  Tuned: `dqmm_s`, `dqmm_s_glu` (K 2048, groups of 512 rows). General: the other `dqmm_s*` programs and each K of section 7.
- Logs of the final pass of 2026-11-12 evening: `<work>/r2/dfinal/` (`sum.txt`, `logs/`, `cmp_a.txt` / `cmp_s.txt`: the A/B
  tables of the two-pass loop; `l128cmp.txt`: L 65 / 96 / 128; `base/`: the package and the tests before the change).
- Logs of the GLU pass of 2026-11-12: `<work>/r2/glu_logs/` (`inplace_dqmm_test1.log`, `v1_dqmm_test2.log`,
  `v2_dqmm_test3.log`, `v1_dqmm_cold20.log`, `run1.log` to `run3.log`; the work log `dqmm_worklog.md`). Trace of
  `dqmm_s_glu`: `build/trace/dqmm_s_glu/`. C forms of the epilogue: `<work>/r2/glu_epi/`.
- Detail: [README.md](README.md) (floorplans, dataflow of both families, MoE job mapping, full tables of 11-10 and 11-11),
  `../redesign/matmul_quant/REPORT.md` (floors, gap tables, the fused-leaf design that was not built),
  `../redesign/notes_archive_2026-11-12/dqmm_NOTES.md` (the full old log: trace tables, assumption audit, hang analysis).
- Lineage: staging overlap rule from `aie4-prototypes/Q4_K_bf16_MVM_single_tile`; `mm_steps.s` is a copy of the `mm_stream` leaf.
