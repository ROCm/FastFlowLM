<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# dqmm — prefill's dequant matmul (Q4_K x bf16) on 12 cores, and the batched MoE's expert jobs

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-14 late: a 4th program `dqmm_k` (streamed-K run-time image, `iron/dqmm_k_design.py`, `kernel/dqmm_k.cc`): x and W go through the mem tile in K parts,
> so K has no limit (a multiple of 256; N a multiple of 64, at least 256; GLU, L, N by the call). `plan()` takes it for K > `X_K`, and for a plain call (no GLU) of L <= 128 (measured 0.45 .. 0.97 x of the resident images there). See `NOTES.md` section 1.9.
>
> STATE 2026-11-14 (READ THIS FIRST). `dqmm` has 3 programs (Makefile `PROGRAMS`): `dqmm` (run-time use-once image, L1-fed: K, M tiles 1/2/4 and GLU by the call; small L and the MoE jobs),
> `dqmm_s` (run-time stream image: K, group of 256 or 512 rows, GLU, N and L by the call; large L) and `dqmm_ab` (bf16 alpha | beta). `dqmm::plan()` picks the image and the group; the engine calls
> `dqmm::linear_metadata` and `dqmm::jobs_metadata`. Config keys: `AB_K`, `K_PAD` 512, `X_K` 4096, `X_ROWS` 128, `STREAM_ROWS` 256. K is a multiple of `K_PAD` up to `X_K`; N is a multiple of 64; any L.
> A build stops when an image cannot hold `X_K`. `make -C dqmm/bf16 test`: 273 PASS (2026-11-14). Speed: `../../BENCHMARK_2026-11-14.md`. Faults and open items: `NOTES.md` section 7 and `../../HANDOVER.md` section 6.
> The sections below (the table "Apps", "Stream-fed family `dqmm_s`", the program tables and the measurements) describe the 14 static programs that the two images replaced (2026-11-13). They are HISTORY:
> the dataflow pictures and the measurements stay valid for the images, the program names do not (`dqmm_s_l256`, `dqmm_s_k4096`, `dqmm_s_k512`, `dqmm_s_glu*`, `dqmm_m2`, `dqmm_k512*`, `dqmm_glu*`; keys `D`, `V_DIM`, `MOE_I`).
>
> STATE 2026-11-13 (stage D, in the main tree and in the engine since 2026-11-13): the six stream programs `dqmm_s`, `dqmm_s_l256`, `dqmm_s_k4096`, `dqmm_s_k512`,
> `dqmm_s_glu`, `dqmm_s_glu_l256` are ONE run-time image, `dqmm_s`: K (a multiple of 512, at most `X_K`), the group (256 or 512 rows), GLU, N and L come from
> the call. The programs are `dqmm`, `dqmm_ab`, `dqmm_s`. The config keys are `AB_K`, `K_PAD`, `X_K`, `X_ROWS`, `STREAM_ROWS`; `D`, `V_DIM`, `MOE_I` are gone
> (`plan()` takes K, L, N, GLU only). See `NOTES.md` section 1.8. The tables below name the six static stream programs: they are the record of the
> measurements (history).
>
> STATE 2026-11-13: the L1-fed programs named below (`dqmm`, `dqmm_m2`, `dqmm_k4096_m2`, `dqmm_k512`, `dqmm_k512_m4`, `dqmm_glu`,
> `dqmm_glu_j1`, `dqmm_k512_j1`) are ONE run-time image, the program `dqmm`. See `NOTES.md` (section 1, "STAGE C") and
> `../deprecated/dqmm/README.md`. The tables below are the measurements of the static programs (history).
>
> The image is built from two keys of `config.toml` (step 3, 2026-11-13): `X_K` (K of the x store: the largest K of a call, a multiple of
> `K_PAD` 512; default 4096) and `X_ROWS` (rows of x in one mem tile block: 32, 64 or 128; default 128). An image that cannot hold
> `X_K` STOPS THE BUILD with a message (the mem tile has 3 MiB; at 128 rows the most is `X_K` 5632; the RTP word takes 31 K chunks:
> `X_K` <= 7680). There is no lower K by itself. An old config without the two keys stops with a message too.

`y[L x N] = x[L x K] W^T`, W in Q4_K chunks (64 rows x 256 k, 9472 B), the
weights dequantized to bf16 on the core right before the MMAC. The kernel is
`kernel/dqmm_panel.hpp` + `kernel/dqmm_dequant.hpp` (the development tree `dequant_mm`'s
kernel with a software-pipelined MMAC loop and a flat dequant loop, see `NOTES.md`),
the array and the sequence its 12-core design ported to launchlib: no LOAD_PDI,
the shim BDs from the C++ sequence only.

Two program families read the SAME Q4_K bytes:

- `dqmm*` (below): dequant and MMAC in one core, L1-fed. Use it for **L <= 128** (GLU: **L <= 64**), for
  alpha | beta and for the MoE jobs.
- `dqmm_s*` (section "Stream-fed family"): each panel is dequantized ONE time, then stream-fed MMAC cores.
  Use it for **L > 128** (2.2x faster at qkv L 512 / 1024). GLU (the shared expert's gate | up): `dqmm_s_glu*`,
  use it for **L > 64** (2026-11-12).

Programs today (2026-11-12 evening): 15. Moved to `../deprecated/dqmm/` on 2026-11-12 (not built; its README has the files and
the reasons): `dqmm_k4096` (use `dqmm_s_k4096` from L 65), `dqmm_glu_m4` (use `dqmm_s_glu*` from L 65),
`dqmm_glu_m1`, `dqmm_k512_m1` (use `dqmm_glu_j1`, `dqmm_k512_j1`), `dqmm_glu_j2`, `dqmm_k512_j2` (the same programs as
`dqmm_glu`, `dqmm_k512` since every program has the two-pass dequant). Tables of 2026-11-10 and 2026-11-11 below still
name them: they are the record of the measurements. The engine (DLL) calls only programs that are here.
One image for both paths (the L1-fed `dqmm*` and the stream-fed `dqmm_s*`) is not possible without a run-time switch of
the BD chains of the core and the mem tile: `NOTES.md`, "Final pass".

## Apps (one per kernel binary)

| app | knobs | M tiles | used for |
|---|---|---:|---|
| `dqmm` | K 2048 | 4 | qkv (N 8192 / 9216), z (4096), router (512 rows: 256 + 256 zero), L_pad > 64 |
| `dqmm_m2` | K 2048 | 2 | the same, L_pad = 64 |
| `dqmm_k4096_m2` | K 4096 | 2 | out_proj / o_proj (N 2048), L_pad = 64 (it runs each L in 64-row blocks; from L 65 `dqmm_s_k4096` is faster) |
| `dqmm_k512_m4` | K 512 | 4 | the shared expert's down (N 2048), L_pad > 64 |
| `dqmm_glu` | K 2048, GLU | 2 | the shared expert's gate\|up (N 1024 -> h 512) at L_pad = 64 (it runs each L in 64-row blocks; from L 65 `dqmm_s_glu*` is faster) |
| `dqmm_k512` | K 512 | 2 | the shared expert's down at L_pad = 64 |
| `dqmm_ab` | K 2048, bf16 W | 2 | a linear layer's alpha \| beta (one 64-wide panel) |
| `dqmm_glu`, `dqmm_k512` (again) | as above | 2 | the MoE jobs of 64 rows too (`dqmm::kGluJ2`, `kK512J2` are their names) |
| `dqmm_glu_j1`, `dqmm_k512_j1` | 1 M tile | 1 | the MoE jobs of 32 rows |

`dqmm::metadata` picks the app of a call: `dqmm::for_rows(shape, L)` takes the 4 M tile
app of the shape when L_pad > 64 and the 2 M tile one when L_pad = 64 (a 4 M tile app
works on 128-row blocks: 64 rows alone would run twice). K 2048 and K 512 have both; K 4096 and GLU have only the
2 M tile app. `dqmm::jobs_metadata` (the
MoE jobs) always takes the app of its shape. `dqmm::app_name(shape)` names an app.

A variant has its knobs in `PROGRAMS` of `iron/dqmm_design.py`, a
`kernel/dqmm_<v>.cc` that includes `dqmm_panel.hpp`, and an `iron/dqmm_<v>_design.py`
that calls `dqmm_design.py`. Program memory 7.5-9.0 KB a core (the PM bank is 16 KB; the largest is `dqmm_glu_j1`/`dqmm_glu`, about 8.9 KB).

## Stream-fed family `dqmm_s` (2026-11-11)

`iron/dqmm_s_design.py` (design, numbers, `PROGRAMS`), `kernel/dqmm_stream.hpp` + `kernel/asm/mm_steps.s` (made by
`kernel/asm/gen_mm_asm.py`, the op's own copy of the mm_stream leaf), `dqmm::stream_metadata` in `host/dqmm_seq.hpp`,
`host/test_dqmm_s.cpp`.

| program | K | group (rows of x resident) | for | variant |
|---|---:|---:|---|---|
| `dqmm_s` | 2048 (`D`) | 512 | qkv, z, router, any N multiple of 64; L > 256 | TUNED |
| `dqmm_s_l256` | 2048 (`D`) | 256 | the same, 128 < L <= 256 (and a tail that pads less) | general |
| `dqmm_s_k4096` | 4096 (`V_DIM`) | 256 | out_proj; L > 128 | general |
| `dqmm_s_k512` | 512 (`MOE_I`) | 512 | the shared expert's down; L > 128 | general |
| `dqmm_s_glu` | 2048 (`D`), GLU | 512 | the shared expert's gate \| up (N 1024 -> h 512), any N multiple of 64; L > 256 | TUNED |
| `dqmm_s_glu_l256` | 2048 (`D`), GLU | 256 | the same, 64 < L <= 256 (and a tail that pads less) | general |

Sizes. K comes from `config.toml`; the same code builds each program. Supported: K = 256, 512, or a multiple of 256
that is >= 1024, when the mem tile (3 MiB) holds the group (x of the group + the panel W: K 2048 holds 512 rows, K 4096
256 rows). N: a multiple of 64 (no round of 256). Not supported (the design stops with a message): K 768, K not a
multiple of 256, a group that does not fit. Not in this family: bf16 W, the MoE jobs (use `dqmm*`).
`dqmm::stream_program(K, L, glu)` picks the program with the fewest padded rows.

GLU (2026-11-12; knob `glu` in `PROGRAMS`, kernel `kernel/dqmm_stream_glu.hpp`). A panel of W is 32 gate rows over 32
up rows (the Q4_K bytes that `dqmm_glu` reads). The leaf writes its bf16 tile [row][gate | up] into an L1 buffer; a C
epilogue (the code of `glu_tile` in `dqmm_panel.hpp`) writes h = bf16(bf16(silu(gate)) up) into the y slot. y is
`[L_pad][N / 2]`, the layout and the bits of `dqmm_glu`. One entry point for plain and GLU:
`dqmm::stream_metadata(K, L, N, x, w, y, glu)`. Only K = `D` has GLU programs; another K needs a `glu=1` line in
`PROGRAMS` and the two small files of a program (`stream_program` throws for a K with no GLU program).
Shared gate | up 1024 x 2048, new / old us (HW, 2026-11-12, median of 3 tests, same bits at each L): L 64 75.9 / 51.8;
L 100 76.0 / 74.3; L 256 76.4 / 136.2; L 512 121.6 / 196.5; L 1024 253.0 / 373.8; L 2048 505.2 / 671.9. PM 9716 B.

Dataflow (per column; `iron/dqmm_s_design.py` has the picture):

```
shim 0 / 1 MM2S 0 -> x of a group, half each, ONE DDR read -> mem S2MM 0 / 6 of the 3 columns -> [x block x8], resident
shim c MM2S 1 -> Q4_K of the panels of column c (contiguous in DDR) -> mem S2MM 1 -> [q_r] -> MM2S 1,2,3,5 -> core r port 1
core r: dequant its part of the panel (dqmm_dequant.hpp, the same W bits) -> MM2S 0 -> mem S2MM 2+r -> [panel W, 64 n x K bf16]
mem MM2S 0 -> the panel W to the 4 cores together (port 0), LB_CORE times; mem MM2S r -> x block of core r (port 1)
core r: asm leaf mm_steps: 64 MMACs in 64 cycles a step, the 64 x 64 tile in the accumulators -> y 8 KB -> MM2S 0
mem S2MM 2+r -> [y] -> MM2S 4 (rows in order) -> shim c S2MM 0
```

No kernel lock and no L1 buffer in the K loop. Each BD chain is back at its start after a panel (`rerun` works; a
launch can end after any panel). Per group the sequence is 2 x BDs + per column 1 Q4_K BD and 1 y BD, 5 tokens,
all on uC 0 (a uC split does not pay for 9 BDs).

```cpp
// x [L_pad][K] bf16, L_pad = dqmm::stream_padded_rows(K, L); w [N/64][K/256][9472 B] (as dqmm); y [L_pad][N] bf16
npu.create_app(std::make_unique<dqmm::stream_metadata>(K, L, N, Bind x, Bind w, Bind y));   // meta->rerun = true
```

Measured (HW, 2026-11-11; `test_dqmm_s.exe`, 1 cold call + 100 reruns, y poisoned before the timed run; the old
programs in the same session; rel L2 <= 5.5e-5, cosine 1.0000000, no non-finite y):

| shape N x K | L | old us (program) | `dqmm_s*` us (program) | speedup | TFLOP/s |
|---|---:|---:|---:|---:|---:|
| qkv 8192 x 2048 | 64 | 230 (`dqmm_m2`) | 361 (`_l256`) | 0.64x (use old) | |
| | 256 | 644 (`dqmm`) | 358 (`_l256`) | 1.80x | 24.0 |
| | 512 | 1236 | 543 (`dqmm_s`) | 2.28x | 31.6 |
| | 1024 | 2368 | 1082 | 2.19x | 31.8 |
| qkv_attn 9216 x 2048 | 512 / 1024 | 1361 / 2651 | 610 / 1219 | 2.2x | 31.7 |
| z 4096 x 2048 | 256 / 512 / 1024 | 358 / 638 / 1218 | 194 / 294 / 584 | 1.8 - 2.2x | 29.4 |
| router 512 x 2048 | 256 / 512 / 1024 | 70 / 126 / 188 | 42 / 61 / 134 | 1.4 - 2.1x | 16.1 |
| out 2048 x 4096 | 256 / 512 / 1024 | 362 / 678 / 1212 (`dqmm_k4096`) | 205 / 405 / 806 (`_k4096`) | 1.5 - 1.8x | 21.3 |
| down 2048 x 512 | 256 / 512 / 1024 | 64 / 107 / 207 (`dqmm_k512*`) | 61 / 61 / 123 (`_k512`) | 1.0 - 1.75x | 17.5 |

A call with L below the group runs the whole group (the time does not depend on L inside a group). Time model:
7 us + per group (x load about 17 us + 12.1 us x the panels of the fullest column at K 2048 and 512 rows).
A panel (trace): 3.8 k cycles of dequant (4 cores, 2 chunks each) + 2 x 4.9 k cycles of MMAC steps: the MMAC is busy
56 % of the time. `NOTES.md` has the trace numbers and the open items.

## Floorplan of `dqmm*` (per column, the same for every app)

```
shim MM2S 0 -> x, one L block (64 or 128 rows) -> mem S2MM 0 -> [x_l2 x2] -> MM2S 0, replayed per round -> all 4 cores' S2MM 0
shim MM2S 1 -> W [round][K chunk][core] -> mem S2MM 1 -> [w_r x2] -> MM2S 1,2,3,5 -> core r S2MM 1
                (bf16 W, dqmm_ab: W [K chunk] once -> [w_0 x2] -> MM2S 1 -> all 4 cores)
shim S2MM 0 <- y <- mem MM2S 4 (core by core) <- [y_r x2] <- mem S2MM 2+r <- core r MM2S 0
```

A core's call is one panel (64 output features) against one L block (M_TILES tiles of
32 rows): per K chunk, dequantize once, then for each M tile 8 MMAC steps (the staging of
step kb + 1 overlaps the 32 MMACs of step kb) with fp32 partial sums in L1. A round is one
panel per core of a column; an item is one L block against R = 2 rounds (the mem tile
replays x once per round); items go to the columns in turn, 2 in flight per column (shim
BDs 3s, 3s+1, 3s+2), the wait for a slot's reuse on its y token. (Mem MM2S 4 reaches only
the mem tile's north port 0, so W leaves on 1, 2, 3, 5 and y on 4.)

4 M tiles: L1 (4 banks of 32 KB) holds x 2 x 16 KB, Q4_K 2 x 9.25 KB, W 32 KB, fp32 acc
4 x 8 KB, y 4 KB (one slot), scales and picker 5 KB, stack 4 KB. The y chain of the mem
tile is 16 BDs (4 tiles x 4 cores). A 128-row block of which only 64 rows are left
(L_pad = 64 mod 128) reads them twice and writes the same y rows twice (the same bytes to
the same place; `host/dqmm_seq.hpp`, `Item::dup`).

## Sequences (`host/dqmm_seq.hpp`)

```cpp
// projections: x [L_pad][K] bf16, w [N/64][K/256][9472 B], y [L_pad][N] (glu: [L_pad][N/2] h)
dqmm::sequence(rt, dqmm::kK2048 /*kK4096, kK512, kGlu*/, L, N, Bind x, Bind w, Bind y);
// alpha | beta (dqmm_ab): w [8 kc][8 g][64 n][32 k] bf16 (MMAC order, 256 KiB);
// y [L_pad][256] bf16 holds the 64-wide panel once per core, columns 0..63 are a | b
dqmm::shared_panel(rt, L, Bind x, Bind w, Bind y);
// MoE jobs: job j = rows [l j, l j + l) of x and y (l = 64, m1 32) against weights in
// kernel argument w.arg + j from byte w.byte_offset (gate|up: 0, down: EXPERT_DOWN_AT)
dqmm::jobs(rt, dqmm::kGlu /*kK512, kGluM1, kK512M1*/, n_jobs, N, Bind x, Bind w, Bind y);
```

L_pad is L rounded up to 64: rows past L are read (any finite bytes) and
their y rows written. N is a multiple of 256 and at least 512 (R rounds a fill).

## Batched MoE: how a round maps to npu_utils calls

(unchanged) The host groups the (token, slot) pairs by expert (from moe_route's out rows),
cuts each expert's pairs into 64-row jobs (what is left a 32-row job on the
j1 apps when it fits) and gathers their x into a pool `[jobs l][2048]`. A call
is up to J jobs (J = 32 tested, 64 works: 67 arguments): buffer 0 of the
call = its part of the x pool (a sub-BO), 1 its part of the h (or y) pool,
2 + j job j's expert (a sub-BO of `experts_lb` at `e EXPERT_BYTES`,
4 KiB aligned). The round's runlist is every gate|up call (`dqmm_glu` / `dqmm_glu_j1`, x -> h),
then every down call (`dqmm_k512` / `dqmm_k512_j1`, h -> y); the host sums `w_k y` per token.
Every call of J jobs shares one kernel (a dynamic app per J); the engine
fills the `npu_dynamic_list` per layer with each call's buffers. Not done: the grouping and gather on the
device (BD steering of expert addresses, see `internal notes` / launchlib
`actions`), so the host still sits between moe_route and the jobs.

### The two-pass dequant (job programs 2026-11-12, all programs 2026-11-12 evening)

`dqmm_glu_j1` and `dqmm_k512_j1` are twins of the (moved) `dqmm_glu_m1`, `dqmm_k512_m1`; the jobs of 64 rows run on
`dqmm_glu` and `dqmm_k512` (the programs `dqmm_glu_j2`, `dqmm_k512_j2` were their twins and went to
`../deprecated/dqmm/` that evening). The same design, sequence and interface (`dqmm::jobs_metadata` with the shapes
`dqmm::kGluJ1`, `kGluJ2` (= `kGlu`), `kK512J1`, `kK512J2` (= `kK512`)), the same Q4_K bytes, and bit-identical y. The dequant word
loop (`kernel/dqmm_dequant.hpp`, the only loop of all programs now): two passes over the chunk (the rows of the low
nibbles, then the rows of the high nibbles) at 4 cycles a half word, and the offset as `1.0 x c'` in the V slot: 8 cycles a
word (the one-pass loop: 10, M slot bound). A job is dequant bound (65 % of the core cycles), so a round was 11 % faster;
the projections got 2.5 to 10 % (`NOTES.md`, "Final pass").

Measured (HW, 2026-11-12, `test_dqmm.exe --shapes , --moe 256,1024 --jobs J`, old and new interleaved in one process,
best of 7; 256 experts, top 8, random logits), ms a round:

| L | jobs a call | old programs | two-pass programs |
|---:|---:|---:|---:|
| 256 (256 jobs of 32 rows) | 32 | 8.26 | 7.30 |
| 256 | 64 | 7.99 | 7.02 |
| 1024 (118 jobs of 64 rows, 138 of 32) | 32 | 9.34 | 8.35 |
| 1024 | 64 | 9.03 | 8.05 |

A call costs 20-30 us: 64 jobs a call is 3 % faster than 32 (both program sets take it). Sizes: as the old job
programs (K from `config.toml`: `D` for gate|up, `MOE_I` for down; a multiple of 512). Tuned: this model's sizes.
General: the same code for another K (not run on hardware). Why not the stream leaf of `dqmm_s`: a job has one L block,
the leaf saves 2k of 22k cycles a panel and the stream read of the Q4_K costs as much (`NOTES.md`, resume log).

## Measured (2026-11-10)

`test_dqmm.exe --L 64,256,1024,2048 --calls 100`: one runlist of 1 cold call and 100 reruns a case, run once untimed, y
poisoned, run once timed (us/call), y checked on the first 24 and the last 8 rows against `cpux` (cosine >= 0.99999 and rel L2
<= 1e-3: the numbers below are 1e-8 .. 2.6e-4, cosine 1.0000000). Baseline = the HEAD package, run in the same session
(interleaved, 2 rounds, median and range). Big shapes: qkv at L = 2048 runs 4650 us = 14.8 TFLOP/s (baseline 8.9); the
big shapes are bound by the kernel (3.5 k cycles a chunk of 4 tiles and a dequant), not by the DDR (x + W + y take about half of
the time). Small L is the launch cost (about 12-15 us) plus one item a column.

| shape | app (final) | L | baseline us | final us | speedup | final rel L2 / cos |
|---|---|---:|---:|---:|---:|---|
| qkv 8192x2048 | dqmm | 64 | 288.1 (285.5-290.7) | 229.1 (228.9-229.3) | 1.26x | 2.85e-05 / 1.0000000 PASS |
| qkv 8192x2048 | dqmm | 256 | 1006.0 (1005.9-1006.2) | 635.8 (635.1-636.5) | 1.58x | 1.84e-05 / 1.0000000 PASS |
| qkv 8192x2048 | dqmm | 1024 | 3896.4 (3895.9-3897.0) | 2350.4 (2350.1-2350.7) | 1.66x | 4.01e-05 / 1.0000000 PASS |
| qkv 8192x2048 | dqmm | 2048 | 7728.1 (7726.8-7729.5) | 4649.8 (4645.4-4654.2) | 1.66x | 4.65e-05 / 1.0000000 PASS |
| qkv_attn 9216x2048 | dqmm | 64 | 286.5 (286.2-286.9) | 231.4 (231.2-231.7) | 1.24x | 2.33e-05 / 1.0000000 PASS |
| qkv_attn 9216x2048 | dqmm | 256 | 1101.4 (1100.9-1101.9) | 694.6 (691.1-698.1) | 1.59x | 2.70e-05 / 1.0000000 PASS |
| qkv_attn 9216x2048 | dqmm | 1024 | 4347.1 (4344.6-4349.6) | 2629.1 (2628.1-2630.2) | 1.65x | 2.78e-05 / 1.0000000 PASS |
| qkv_attn 9216x2048 | dqmm | 2048 | 8674.9 (8673.6-8676.2) | 5200.5 (5200.5-5200.5) | 1.67x | 3.24e-05 / 1.0000000 PASS |
| z 4096x2048 | dqmm | 64 | 150.8 (150.6-151.1) | 122.8 (122.6-122.9) | 1.23x | 3.38e-05 / 1.0000000 PASS |
| z 4096x2048 | dqmm | 256 | 513.1 (511.2-515.1) | 350.0 (348.3-351.7) | 1.47x | 4.08e-05 / 1.0000000 PASS |
| z 4096x2048 | dqmm | 1024 | 1955.7 (1953.5-1957.8) | 1206.1 (1205.6-1206.6) | 1.62x | 5.74e-05 / 1.0000000 PASS |
| z 4096x2048 | dqmm | 2048 | 3892.6 (3891.6-3893.5) | 2331.4 (2330.4-2332.5) | 1.67x | 1.00e-05 / 1.0000000 PASS |
| router 512x2048 | dqmm | 64 | 55.7 (55.7-55.7) | 46.2 (46.2-46.3) | 1.20x | 5.45e-06 / 1.0000000 PASS |
| router 512x2048 | dqmm | 256 | 105.0 (104.6-105.4) | 70.0 (70.0-70.1) | 1.50x | 1.90e-07 / 1.0000000 PASS |
| router 512x2048 | dqmm | 1024 | 288.4 (285.8-290.9) | 184.8 (184.5-185.0) | 1.56x | 1.71e-05 / 1.0000000 PASS |
| router 512x2048 | dqmm | 2048 | 514.0 (511.8-516.2) | 338.9 (338.8-338.9) | 1.52x | 9.61e-06 / 1.0000000 PASS |
| out 2048x4096 | dqmm_k4096 | 64 | 205.8 (202.9-208.6) | 164.1 (163.9-164.3) | 1.25x | 1.26e-05 / 1.0000000 PASS |
| out 2048x4096 | dqmm_k4096 | 256 | 570.2 (569.6-570.8) | 359.8 (357.2-362.3) | 1.58x | 3.94e-05 / 1.0000000 PASS |
| out 2048x4096 | dqmm_k4096 | 1024 | 2020.7 (2018.3-2023.0) | 1207.5 (1201.7-1213.3) | 1.67x | 2.46e-05 / 1.0000000 PASS |
| out 2048x4096 | dqmm_k4096 | 2048 | 3926.1 (3925.1-3927.0) | 2351.4 (2349.4-2353.3) | 1.67x | 3.07e-05 / 1.0000000 PASS |
| shared_gu 1024x2048 | dqmm_glu | 64 | 71.5 (71.5-71.6) | 51.8 (51.8-51.8) | 1.38x | 2.84e-05 / 1.0000000 PASS |
| shared_gu 1024x2048 | dqmm_glu | 256 | 196.8 (194.6-199.1) | 135.8 (135.8-135.8) | 1.45x | 3.12e-05 / 1.0000000 PASS |
| shared_gu 1024x2048 | dqmm_glu | 1024 | 676.6 (675.0-678.2) | 375.4 (373.2-377.7) | 1.80x | 2.98e-05 / 1.0000000 PASS |
| shared_gu 1024x2048 | dqmm_glu | 2048 | 1339.1 (1338.9-1339.3) | 670.2 (667.6-672.7) | 2.00x | 2.59e-04 / 1.0000000 PASS |
| down 2048x512 | dqmm_k512 | 64 | 29.2 (29.2-29.3) | 24.5 (24.5-24.5) | 1.19x | 2.01e-05 / 1.0000000 PASS |
| down 2048x512 | dqmm_k512 | 256 | 74.7 (74.7-74.7) | 60.5 (60.3-60.7) | 1.23x | 9.75e-09 / 1.0000000 PASS |
| down 2048x512 | dqmm_k512 | 1024 | 253.9 (253.6-254.2) | 198.4 (197.5-199.3) | 1.28x | 3.97e-05 / 1.0000000 PASS |
| down 2048x512 | dqmm_k512 | 2048 | 490.7 (488.4-493.0) | 367.6 (367.5-367.6) | 1.34x | 2.32e-05 / 1.0000000 PASS |
| ab 64x2048 | dqmm_ab | 64 | 24.7 (24.6-24.8) | 18.6 (18.5-18.6) | 1.33x | 4.59e-09 / 1.0000000 PASS |
| ab 64x2048 | dqmm_ab | 256 | 51.8 (51.0-52.6) | 29.0 (28.8-29.1) | 1.79x | 0.00e+00 / 1.0000000 PASS |
| ab 64x2048 | dqmm_ab | 1024 | 164.3 (162.0-166.6) | 79.8 (79.7-79.9) | 2.06x | 0.00e+00 / 1.0000000 PASS |
| ab 64x2048 | dqmm_ab | 2048 | 301.4 (299.3-303.4) | 144.5 (144.0-145.0) | 2.09x | 0.00e+00 / 1.0000000 PASS |

| MoE round (random logits, 256 experts) | baseline ms | final ms | speedup |
|---|---:|---:|---:|
| L=256 | 10.6 (10.6-10.7) | 8.3 (8.3-8.3) | 1.28x |
| L=1024 | 12.6 (12.6-12.7) | 9.4 (9.4-9.4) | 1.35x |

## Test, trace, dataflow

```
make -C dqmm/bf16 test                                           # test_dqmm (dqmm*) and test_dqmm_s (dqmm_s*): cosine >= 0.99999, rel L2 <= 1e-3
build/test_dqmm.exe --package build/pkg --L 64,256 --calls 20 --shapes qkv,z --moe ''        # one test with options
build/test_dqmm_s.exe --package build/pkg --shapes qkv,out,down --L 256,512,1024 --repeat 5   # (under flock /tmp/iron_npu.lock)
build/test_dqmm_s.exe --package build/pkg --shapes gu_glu --L 64,512,1024                     # GLU: A/B and bit compare with dqmm_glu
make -C dqmm/bf16 trace TRACE_PROGRAM=dqmm                       # build/trace/dqmm/{studio.html,summary.txt,funcs.txt}
make -C dqmm/bf16 dataflow TRACE_PROGRAM=dqmm                    # build/trace/dqmm/dataflow.html
make -C dqmm/bf16 trace TRACE_PROGRAM=dqmm_s KERNEL_SRCS=$PWD/dqmm/kernel/dqmm_s.cc   # a dqmm_s program: one group, 4 panels a column
```

`make test ARGS=...` gives the options to both tests (they do not have the same shapes: run one test by hand for options).

`make trace` compiles every kernel of the op by default: for one program, pass
`KERNEL_SRCS=$PWD/dqmm/kernel/<program>.cc` too (about 4x faster). `TRACE_PROGRAM` is any
program of the op (default `dqmm`). The trace shape of a program (`trace_l`, `trace_n` in
`PROGRAMS`) is one plain call that gives column 0 one to a few items; the units are cores 0
and 1 of column 0 and its mem tile (all 4 cores overran the 4 MiB buffer).

## Not done / next

- `dqmm_k`: x is read from DDR again for each round of 4 panels (no x broadcast over the columns); N < 256 is refused;
  no job mode. See `NOTES.md` section 1.9.

- `dqmm_s`: the dequant is done again for each group of 512 rows (the mem tile holds 512 rows of x at K 2048); the
  MMAC waits during the dequant (26 % of a panel). No MoE job program in this family. The GLU epilogue is C code
  (about 41 cycles a row, 15 to 18 % of a GLU call). See `NOTES.md`.
- Keeping the M tiles in the accumulators (no L1 spill) for the 2 M tile programs was measured SLOWER (2026-11-11,
  `NOTES.md`): not done.

- The dequant (`dequant_chunk`) is about 46 % of the core time at 4 M tiles (1620 of ~3500
  cycles a chunk): its word loop is bound by the M slot (6 vshuffle + 4 vbcst, II 10); a hand
  schedule can reach II 8 (A slot: 8 scalar lda), see `NOTES.md` §5.
- The fp32 partial sums are spilled to L1 per chunk and tile (64 vlda + 64 vst, about 13 %).
- `dqmm_ab` runs the one panel on all 4 cores of a column (x is broadcast): its time is the
  DDR time of x, W and the 4-copy y (81 us at L = 1024).

---

# dqmm_mxint8

y[L x N] = x W^T on the 12 cores of npu3. x and y are MX36 (32 values a block: 4 x [exponent][8 int8], 36 B).
W is Q4_K in DDR (frozen format). Optional GLU: h = bf16(bf16(silu(g)) u) on interleaved gate/up panels, then MX36.
This is the MXINT8 version of `../bf16`. The interface matches it: `dqmm_mxint8::plan()`, `linear_rows(k, L, N, glu)`,
`linear_metadata(K, L, N, glu, x, w, y[, resident[, y_bf16]])`, MoE `jobs_metadata(k, glu, job_rows, n_jobs, N, x, w, y)`,
and `panel_metadata(L, x, w, y)` (`shared_panel`, `padded_rows`, `AB_K`, `kRoundCols = 64`) in `host/dqmm_mxint8_seq.hpp`.
Notes and results: `NOTES.md`.
The MX36 output path uses `mxint8_ref::check` (cos >= 0.999, rel L2 <= 3e-2). `dqmm_ab_mx` and `y_bf16` match RNE(fp32) on `xm`.

## bf16 y (run-time option)
- `y_bf16 = true` writes y as bf16 (row-major, `linear_rows(K, L, N, false)` x N x 2 B). x stays MX36, W stays Q4_K.
- Call: `dqmm_mxint8::linear_metadata(K, L, N, false, x, w, y, false, true)`. Rows from L up are padding.
- The fp32 sums are rounded to bf16 (RNE). No MX quantize step. Error vs the fp32 reference: rel L2 about 1.7e-3.
- GLU with a bf16 y is refused (exception). MoE `jobs_metadata` has no bf16 y.
- Both `dqmm_mx` (N >= 256) and `dqmm_mxs` (N % 64 == 0) support it. `plan()` selects the faster program.
- The test: `--set ybf` (K 2048, N 9216/4096/512/256, L 1..4097), or `--ybf 1` with `--cases`.

## Programs
| Program | Design | Kernel | Use |
|---|---|---|---|
| `dqmm_mx` | `iron/dqmm_mx_design.py` | `kernel/dqmm_mx.cc` + `asm/mx_leaf.s`, `asm/mx_leaf32.s`, `asm/mx_cvt.s`, `asm/glu_asm.s` | small L (N >= 256, R = 1..8); MoE jobs; K above X_K |
| `dqmm_mxs` | `iron/dqmm_mxs_design.py` | `kernel/dqmm_mxs.cc` + `asm/mx_leafs.s`, `asm/mx_cvt.s`, `asm/glu_asm.s` | large L (stream) |
| `dqmm_ab_mx` | `iron/dqmm_ab_mx_design.py` | `kernel/dqmm_ab_mx.cc` | shared bf16 panel `[AB_K/256][8][64][32]` from MX36 x -> bf16 y `[L, 64]` |

- `plan()` picks the program with the lower cost model. `resident = true` refuses K > X_K.
- L, K, N and GLU are run-time values. `configs/mxint8.toml`: `AB_K` (optional, default 2048), `K_PAD`, `X_K`, `X_ROWS`, `STREAM_ROWS`.
- The runtime sequence runs on uC 0 (single uC). All programs set `rerun = true`.

## Hand asm
The `.s` files are checked in. The Makefile does not generate them. To regenerate (from `kernel/asm/`, PEANO_BIN set):
```
python3 gen_leaf36_asm.py mx_leaf.s acc
python3 gen_leaf36_asm.py mx_leafs.s regs
python3 gen_leaf36_asm.py mx_leaf32.s acc 32
python3 gen_glu_asm.py
CV_II=15 python3 gen_cvt_asm.py --seed 1 --tries 20000 -o mx_cvt.s
```
The leaf commands give the checked-in files (checked 2026-11-25). The convert command was checked 2026-11-23.

## Run
```
make -C dqmm/mxint8 package
make -C dqmm/mxint8 test   # test_dqmm_mxint8.exe --package DIR [--set mx|img|k] [--prog auto|mx|mxs|k|mxk] [--set ybf] [--ybf 0|1] [--rerun meta|0|1] [--calls 20] [--cases K:L:N:glu,...]
#   MoE rounds: --set none --moe 64,256,1024 [--jobs 32] [--iters 5]; model shapes: --shapes qkv,down --L 256
make -C dqmm/mxint8 trace  # 6 GLU jobs (TRACE_K, TRACE_N, TRACE_GLU, TRACE_JOBS), summary in build/trace/dqmm_mx
```

---

# dqmm_q8w (design q8w, 2026-12-05)

y[L x N] = x W^T with W in **packed Q8_0** (llama.cpp blocks of 32: fp16 d, 32 int8 q, w = d q), bf16 x and y. The same
bytes as `mvm` design `q8w` (one device copy for decode and prefill). Std issue `workflow/std_ops/issues/005-kernel-to-dqmm.md`.
Preset `dqmm_q8w` (`configs/q8w.toml`), namespace `dqmm_q8w::`, header `host/dqmm_q8w_seq.hpp`, test `host/test_dqmm_q8w.cpp`.

| program | what | from |
|---|---|---|
| `dqmm_q8w/dqmm_q8w` | the use-once image `dqmm` (L1-fed; K, M tiles, GLU by the call) | `iron/dqmm_q8w_design.py` = `dqmm_design.py` `PROGRAMS["dqmm_q8w"]`; `kernel/dqmm_q8w.cc` |
| `dqmm_q8w/dqmm_q8w_s` | the stream image `dqmm_s` (x group resident, each panel dequantized once) | `iron/dqmm_q8w_s_design.py` = `dqmm_s_design.py` with `q8w=1`; `kernel/dqmm_q8w_s.cc` |

Only the W chunk differs from design bf16: 17408 B (64 rows x 256 k: d fp16 `[8 blocks][64 rows]`, then q int8
`[8][64][32]`) in place of the 9472 B Q4_K chunk, and the chunk dequant (`kernel/dqmm_q8_dequant.hpp`, picked by
`DQMM_DEQUANT_HDR`; `dqmm_panel.hpp` and `dqmm_stream.hpp` include `dqmm_dequant.hpp` when it is not defined, so the bf16
and mxint8 programs are the same bytes: kernel objects, params headers and MLIR compared with HEAD, 2026-12-05).

- Dequant: d of the 512 (block, row) pairs to fp32 once a chunk (L1 scratch, `SCALE_WORDS` 512), then 2 rows a trip:
  `w = bf16(int32(q) x d)` (`mul_elem_32(v32int32, float)`, an exact product, one RNE rounding): II 3 for 64 weights,
  about 900 cycles a chunk. The first version (fp16 bias trick, scalar loads by index, II 11) cost 2.3x more:
  `dqmm_q8w` qkv L 64 195 -> 122 us, `dqmm_q8w_s` qkv L 256 335 -> 259 us. A middle version (two fp16 VMACs a row) was II 6.
- fp16 subnormal d: correct (the test has a row with all d subnormal; rel L2 of that column 1.4e-5 .. 2.5e-3 against bf16(d q)).
- Use-once image L1: ONE q slot (17408 B; q_prod init 1, the kernel gets the slot as both slots). Two slots do not fit
  next to the 4 M tile sums (128 KB). The next chunk comes while the M tiles of this one run.
- Shim W BD of the use-once image: a chunk is 4352 words, more than a 12-bit D0: halves of 2176 words, and one BD a round
  (2 + R = 4 shim BDs an item, `SLOTS` 2: BD ids 0..7).
- Stream image: K >= 1024 (with K 512 a chunk would be sent twice in one shim BD: D0 again). K 512 runs on the use-once image.
- No `dqmm_k` (streamed K): K <= X_K. No MoE jobs.
- GLU: as design bf16 (g, u are the bf16 sums, h = bf16(bf16(silu(g)) u)). Against fp64 W the GLU error is 4.1e-3 ..
  4.6e-3 (the bf16 g, u flip by one ulp where the bf16 W moves them); against bf16(d q) W 6e-4 .. 8e-4.
- `plan()` uses kCost of design bf16 as it is (not refitted): its picks agree with the q8w times at the shapes below
  except GLU at L 65 .. 128 (picks the stream image, 391 us; the image would be about 360).

Measured 2026-12-05 (MiniCPM-V-4.7 Q8_0 config X_K 3584 / STREAM_ROWS 256, 3 runs x median of 3, `--calls 20`, us/call,
`s` = stream image; L 4096 one run). 3/3 PASS (42 + 36 + 36 cases):

| shape K x N | L 1 | L 64 | L 65 | L 256 | L 1024 | L 2048 | L 4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qkv 1024 x 6144 | 127.3 | 124.6 | 203.0 | 262.2 s | 849.8 s | 1562.4 s | 2962.0 s |
| z 1024 x 2048 | 75.9 | 75.9 | 112.7 | 132.0 s | 294.3 s | 527.2 s | 981.5 s |
| attn qkv 1024 x 5120 | 121.9 | 121.4 | 191.1 | 222.8 s | 614.1 s | 1080.8 s | 2079.8 s |
| out 2048 x 1024 | 74.7 | 74.3 | 106.8 | 138.6 s | 390.3 s | 718.3 s | 1376.7 s |
| GLU 1024 x 7168 | 181.1 | 186.7 | 390.7 s | 390.4 s | 1181.9 s | 2293.9 s | 4516.1 s |
| down 3584 x 1024 | 108.7 | 108.9 | 184.7 | 199.5 s | 618.9 s | 1174.4 s | 2290.9 s |

At X_K 4096 (`configs/q8w.toml`) K 2048 gets 512-row groups: out L 1024 332.2, L 2048 593.8 (X_K 3584 holds 256 rows
of K 2048 at STREAM_ROWS 256). Against `mm` bf16 W (the base run): L 64 all faster (qkv 124.6 / 177.9, GLU 186.7 / 399);
the linear-layer sum (qkv + z + out + GLU + down) at L 1024 is 3335 / 3183 us (+4.8 %; 3277 with X_K 4096), at L 2048
6276 / 5798 (+8.2 %; 6152). The large-L limit is the `dqmm_s` dataflow (design bf16 on Q4_K, `dqmm_s`, measured by the kernel stage:
q8w is -4 .. +7 % of it at these shapes, out at X_K 4096): a panel costs about 11 us at K 1024 and LB 2, of which the MMAC leaf is 3.4 us.

Run: `make -C std_ops/dqmm test PKG=dqmm_q8w [CONFIG=... OP_BLD=...] ARGS="--shapes qkv,z,attn_qkv,out,glu,down --L 1,64,256 --calls 20 --repeat 3"`;
`--K .. --N .. --glu 0|1|2` for any shape; `--path image|stream|all` forces a program.

# dqmm_mxw (design mxw, 2026-12-07)

y[L x N] = x W^T with MX33 x, **packed MX33 W** and MX33 (or bf16) y: design mxint8 without the Q4_K convert. The same W
bytes as `mvm` design `mxw` (one device copy for decode and prefill). Std issue `workflow/std_ops/issues/006-kernel-to-dqmm.md`.
Preset `dqmm_mxw` (`configs/mxw.toml`: K_PAD 512, X_K 4096, X_ROWS 128, STREAM_ROWS 512), namespace `dqmm_mxw::`, header
`host/dqmm_mxw_seq.hpp`, test `host/test_dqmm_mxw.cpp`.

| program | what | from |
|---|---|---|
| `dqmm_mxw/dqmm_mxwr` | the use-once / replay image (`dqmm_mx` with MX33 W); K above X_K: x in K parts | `iron/dqmm_mxwr_design.py` (from `dqmm_mx_design.py`); `kernel/dqmm_mxw.cc` |
| `dqmm_mxw/dqmm_mxws` | the stream image (`dqmm_mxs` with MX33 W; 1024 <= K <= 16384) | `iron/dqmm_mxws_design.py` (from `dqmm_mxs_design.py`); `kernel/dqmm_mxws.cc` |

- W layout (fixed; converters write it): `[N / 64 panels][K / 256 chunks][kp 2][n 64][132 B]`, a 132 B unit = the 4
  MX33 blocks of values k = 128 kp .. 128 kp + 127 of panel row n; N K 33 / 32 B, no padding. GLU panel = 32 gate rows
  over 32 up rows. `weight_bytes`, `pack_rows`, `pack_glu_rows` in the header (byte-equal to the kernel stage's
  `mx33_pack.py`, checked with `test_dqmm_mxw.exe --pack-out DIR`).
- The leaves (`mx_leaf`, `mx_leafs`) are the mxint8 ones: they pop W from the ebs8 staging `[step 4][n 64][2][36 B]`.
  A tile arrives as two pieces `[n 64][132 B]` (8448 B, 2112 words: a 16896 B tile is more than a 12-bit shim D0 of
  4095 words). The hand asm leaf `mx_expand` (`kernel/asm/gen_expand_asm.py`) turns a piece into the staging of its 128 k
  (9216 B) in about 200 cycles: each unit is popped once a pass as ebs32 (`vlda.pop mxi_y`, 132 B -> 128 values) and its
  64-k half is pushed as 576 bits (`vst.push.576 mxi_x`, 72 B ebs8). Two passes (h 0, 1) so that one store FIFO writes in
  order. Removing the expand (a probe build) changed qkv L 64 / 1024 / 2048 by under 6 %: it is not the bound.
- Use-once image: L1 as `dqmm_mx` (W staging at 4096, q slots of one piece each, ping-pong). Stream image: the core q
  slots hold one piece each; the mem tile packet carries the whole tile (4224 words) and the core S2MM chain splits it.
- y: as design mxint8. **MX33 y passes through bf16 first** where the kernel stages a 64-col panel (`dqmm_mxwr`: the first
  panel of each 128-col unit; `dqmm_mxws`: both panels): y = quantize(bf16(sum)) there, quantize(sum) elsewhere. The test
  models exactly this and is bit-exact. bf16 y: RNE of the fp32 sum. GLU: h = bf16(bf16(silu(g)) u) with the HW silu,
  then MX33 (checked by tolerance, as design mxint8).
- Limits: K % 512 == 0; N % 512 (MX33 y), % 1024 (GLU), % 256 (bf16 y). K > X_K: use-once image with x in K parts
  (tested K 5120, 16384). K 512: use-once image only. No MoE jobs.
- PM: `dqmm_mxwr` 10784 B (5344 free), `dqmm_mxws` 11712 B (4416 free).
- `plan()`: `cost_mx_us` and `S::choose_mode` of design mxint8, with two measured factors (`kMxsScale` 2.1: the stream
  image takes about 2.1x the Q4_K-fit model; `kMxGluScale` 0.75 on the use-once GLU cost). Its picks match the faster
  image at every shape below except out 2048 x 1024 at L 1024 (picks `dqmm_mxwr` 317 us; `dqmm_mxws` 305).

Measured 2026-12-07 (config above, 3 runs x median of 3, `--calls 20`, us/call, `s` = stream image). 3/3 PASS (42 cases,
mixed runlist 0 of 42 differ); model check against fp64 x W_bf16: cos >= 0.99976, rel L2 <= 2.2e-2.

| shape K x N | L 1 | L 32 | L 64 | L 129 | L 257 | L 1024 | L 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| qkv 1024 x 6144 | 131.7 | 129.7 | 133.3 | 269.7 | 360.7 | 621.7 s | 1093.4 s |
| z 1024 x 2048 | 64.0 | 64.1 | 64.4 | 121.4 | 161.5 | 335.7 s | 527.0 s |
| 1024 x 5120 | 112.0 | 113.4 | 113.8 | 222.0 | 304.9 | 565.1 s | 980.7 s |
| out 2048 x 1024 | 60.4 | 60.5 | 60.4 | 133.2 | 147.9 | 317.3 | 492.0 s |
| GLU 1024 x 7168 | 148.0 | 146.7 | 146.7 | 286.1 | 444.7 | 891.5 s | 1662.5 s |
| down 3584 x 1024, bf16 y | 82.5 | 82.2 | 82.3 | 166.7 | 214.2 | 456.9 s | 769.6 s |

Against design q8w (its 2026-12-05 numbers, L 64 / 1024 / 2048): out, GLU, down and qkv L 1024 / 2048 are faster (GLU
L 2048 1662.5 vs 2293.9). qkv L 64 133.3 vs 124.6 (q8w measured 137.9 in the same session today) and z L 1024 335.7 vs
294.3 (q8w 296.3 today) are slower. Bound: the stream image is core bound, not W bound: W moves at 6-18 GB/s (qkv L 2048
13 MB in 1093 us; 23.6 TFLOP/s, 40 % of the MMAC peak). For z L 1024 the plan has 8 work units (16 units of 128 cols,
G 2) for 12 cores, so 4 cores idle. Next to try: a stream unit split for small N (G 1 or 64-col units at N 2048), and the
cost of the epilogue (the bf16 staging) per unit. Design mxint8's stream image is slower than mxw today (z L 1024 353.3,
qkv L 2048 1201.2 us).

Run: `make -C std_ops/dqmm test PKG=dqmm_mxw [CONFIG=... OP_BLD=...] ARGS="--shapes 1024x6144,1024x7168g,3584x1024b --L 64,1024 --calls 20 --iters 3"`;
`--cases K:L:N:glu:ybf` for any case; `--prog r|s` forces an image.

## Hardware facts found here (design mxw)

- `vlda.pop mxi_yN` pops 132 B as ebs32 (128 values) and fills `mxi_x{2N}`, `mxi_x{2N+1}` (64 values + 8 ebs8 exponents
  each); only `mxi_y0` and `mxi_y1` exist as pop targets. `vst.push.576 mxi_xN` writes 72 B in the ebs8 form that
  `vldb.pop.ebs8 mxi_za` reads back. There is no ebs32 pop into `mxi_za`: a plain 132 B staging pop is 2 columns x 64 k,
  so packed W cannot go into the matrix register as it is.
- Load FIFO (as `gen_leaf_mx33_asm.py`): a 128 B `vlda.fill` covers 32 pops of 132 B; a pop lands at +6; rewinding the
  source by `padda [p1], m5` between passes works. Store FIFO `[p2, sf, r26]` needs `vst.flush` at the end.
