# mm — run-time M, K, N, bias, activation and W buffers, and the GLU image

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

> STATE 2026-11-16: 4 resident images `mm_t8 mm_h6 mm mm_glu` (Makefile `PROGRAMS`; merge of 2026-11-16).
> The image `mm` holds the splits s, m, b (chosen at run time); it replaced `mm_s8 mm_m6 mm_b4 mm_b6`
> (`../deprecated/mm_images_2026-11-16/`). There is no `kcap`: `plan()` takes a split only if it holds K.
> Streamed-K images `mm_k`, `mm_glu_k` (any K; `iron/mm_k_design.py`, `host/test_mm_k.cpp`) are in `PROGRAMS`.
> `plan()` takes them with no force when `mm::k_streamed(k, bias)` (padded K above every resident image) (user, 2026-11-16).
> The namespace `mm_k` is now in `host/mm_seq.hpp`; `weight_bytes`, `pack`, `emit`, `metadata` follow the same K rule.
> `test_mm_k` 12/12 PASS, `test_mm_limits` 51/51 PASS (verified 2026-11-16, HW run). PM 13956 B / 10180 B.
> K 6144 (bias, GELU): `mm_k` L 1 164.7, L 64 223.3, L 300 703.0 us; `mm_glu_k` 162.0, 198.4, 682.1 us.
> Speed vs resident at the same K: L 1 1.0-1.5x, L >= 300 1.7-4.7x slower (W re-read for each 64-row block).
> The weight pack of `mm_k` differs from the resident pack. Engine dumps bit-identical (verified 2026-11-16, `<work>/r2/p16/`, tag `mk`).
> The lines below are the old state of 2026-11-14.
>
> STATE 2026-11-14 (step 9 check): 7 images (`mm_t8 mm_h6 mm_s8 mm_m6 mm_b4 mm_b6 mm_glu`; Makefile `PROGRAMS`). `make test` 280 PASS, 0 timeouts (`<work>/r2/fault/optests_summary.txt`). Final speed: qkv 8192 x 2048 L 1 261.6,
> L 2048 2209 us (31 TFLOP/s, 53 % of model; [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). The mixed-runlist hang of section 6 is FIXED (2026-11-14, `fill_idle`). Open: `plan()` misses (17 of 168 cases more than 5 %,
> `down` L 257 +93 %), `out` L 1024 866 us (806 earlier), `make trace` is not built for the images, `kcap` of `mm_s8` / `mm_m6` / `mm_b6` waits for the owner. Overview: [../HANDOVER.md](../HANDOVER.md).

In the main tree since 2026-11-13 (it replaced the 26 static programs: `../deprecated/mm_static/`). It was built in the private tree
`<work>/r2/dyn_mm` (steps 1 to 3). The log of those steps (the A/B of 117 cases, the hang bisection, every HW result): `<work>/r2/dyn_mm/LOG.md`
(not in git). Section 9 is the integration.

## 1. What the op does

`y[L x N] = act(x[L x K] W^T + b)`, bf16. L, K, N, the bias, the activation and the number of W buffers are numbers of the call.
One image serves each K up to its largest K (`X_K` of the config; an image that is designed for less has `kcap`), with or without a bias, with act none or GELU.
The GLU op `y[L x N/2] = act(gate) up` is its own image `mm_glu` (step 3, section 8): same run-time numbers, y half as wide.
The host (`host/mm_seq.hpp`, namespace `mm`) makes the whole sequence of a call at run time.
The array (`iron/mm_design.py`) is static. It does not know K.

| Call | Meaning |
|---|---|
| `mm::metadata(k, L, N, act, x, wb, y, x_stride, y_stride, bias, force, force_group, force_wbufs)` | The op of an app. The argument order up to `bias` is the one of `mm_xr::metadata`, so the engine change is a rename. `force`, `force_group`, `force_wbufs` are for tests (-1 / 0 / 0: plan() chooses). |
| `mm::plan(k, L, N, act, bias, force, force_group, force_wbufs)` | Pure. It picks the image, the y group and the number of W buffers (`Plan::w_bufs`). |
| `mm::w_bufs_for(image, layout, force)` | 3 when the mem tile holds 3 W buffers for K (`k_limit_3` of the image), else 2. |
| `mm::weight_bytes(k, N, bias)`, `pack_weights`, `pack_rows`, `pack_from_dequant` | The weight buffer: the head block, then the panels. Same for every image and every number of W buffers. |
| `Act::none`, `Act::gelu`, `Act::silu` | RTP codes 0, 1, 2 (the codes of the memory file `run-time-shape.md`). `silu` is only for GLU: `plan()` refuses it without `glu`. |
| `mm::glu_metadata(k, L, N, x, wb, y, act = silu, x_stride, y_stride, bias)` | The GLU op. N = the gate and up rows together (a multiple of 64). y is `[L][N/2]`. It is `mm::metadata(..., force = -1, 0, 0, glu = true)`. `plan(..., glu)` and `app_name(..., glu)` have the flag as their last argument. |
| `mm::pack_glu_rows(k, dst, gate, up, bias_gate, bias_up, n_half)` | The weight buffer of the GLU op from `gate[n_half][K]` and `up[n_half][K]`. Size `weight_bytes(k, 2 n_half, bias)`. The other pack functions copy any panel as it is (a source in the panel layout needs no GLU flag). |

## 2. Granules and what is run-time (`config.toml`)

- `K_PAD` (128): the host pads K with zeros. The zeros come from the head columns of the x block. x is not copied.
- `N_PAD` (64): the host rounds N up. W has zero rows past N. y has the rounded width. The smallest N is 256 (one y group of 4 panels).
- `M_PAD` (64): the tile of the cores. The host does not round L: a call of one short segment loads and writes only its L rows.
- `X_K` (4608): K of the x store, the largest K of a call (a multiple of `K_PAD`). The mem tile holds the x block and the W buffers of this K.
  An image that cannot hold `X_K` stops the BUILD with a message (the design does not take a lower K by itself). `plan()` stops with a message when no image holds K.
  Three images are DESIGNED for less: the knob `kcap` in `PROGRAMS` (`mm_design.py`): `mm_s8` 2048, `mm_m6` 2048 (a block of 512 rows does not hold more), `mm_b6` 4480.
  These were the K that the images took before 2026-11-13 (the params headers are the same). The host takes the largest K of an image as `(STEPS_MAX - HEAD_CAP) x K_INNER` (`Image::k_cap`): no `K_LIMIT` constant.
- `X_ROWS` (512): the rows of x in the largest block of any image (a multiple of 64). It is the old `HEAD_ROWS`: the weight buffer starts with a head block of that many rows.
  The other images have 256, 128 or 64 rows (halves and quarters of it). An image with a larger block stops the build.
- An old config with `K_MAX` stops with "K_MAX is now X_K".

Run-time numbers of a call (all HW-tested, `LOG.md`):

| number | how |
|---|---|
| M (L), N, K, bias, activation | shim BDs, mem tile BD words, RTP words (steps 1, 2) |
| y group (4, 6 or 8 panels, at most the group of the image) | y BD lengths and wraps, RTP word (step 2b) |
| W buffers (2 or 3) | the mem tile is `[arena \| y buffers]`, the arena is `[x block \| W buffers]`. The sequence writes the base words of the x replay, W fill and W replay BDs and cuts the rings with Next_BD (step 2c) |

Not run-time: the cores of a column (1, 2, 4), the passes (1, 2) and the half-panel W (`parts`). Each is an image.

## 3. How a call runs

1. The uC resets the mem tile channels (2 mask writes each) and sets the start values of the `free` locks (W and y).
   A fill BD that waits for data holds its free lock. The reset does not return it.
2. The uC writes the BD words that depend on K and on the W buffers (`mem_tile_writes`): the x block (BD 0 head columns, BD 1 x rows),
   the base words and lengths of the W buffers, the Next_BD of the rings, the x replay base and D1 step, the y lengths. It pushes one task on each channel.
3. The uC writes the RTP words of the cores (groups, tiles of a group, activation, MMAC steps) and gives the lock `go`.
4. The shim BDs (x, W, y) are the same as in the static programs. They hold L and N.

Layout of the arena for a call (words): the x block first, `SEG_ROWS` rows `STEPS x 16` words apart; then W buffer 0, 1, (2) of `steps_a x 1024` words.
The y buffers follow the arena and do not move. A call with 2 W buffers uses the first 2 BDs of each ring (A: BD 0 -> BD 0; B: BD 0 -> BD 0;
replay: turn 0, 1 -> turn 0). The BDs of buffer 2 keep their static locks and are not used.
Cost of the writes: about 0.07 us an op on a column. Ops a column (K 1792, no bias): t8 60 / 79 (2 / 3 W buffers), h6 71 / 94, s8 114 / 145,
m6 137 / 187, b4 and b6 103 / 191 (step 2b: 57, 64, 111, 92, 78, 78).

## 4. Images (6 plain, 1 GLU)

Chosen by the A/B of step 2 with the rule of the user: a tuned variant stays only if it is more than 10 % faster than the run-time image.
`plan()` takes the image with the least `cost_us` (fixed time + a fitted time for each panel of the busiest column in each segment).
The cost numbers are the ones of step 2b. They were NOT fitted again in step 2c (GUESS: the 3rd W buffer makes K 2048..4096 a few % faster).

| image | what | largest K (`k_cap`, 2 W bufs) | K_LIMIT_3 (3 W bufs) | y bufs | rows of the block | PM image |
|---|---|---:|---:|---:|---:|---|
| mm_t8 | T: 1 core a column, 64 rows, y group <= 8 | 4608 | 4608 | 2 | 64 | 13956 B (2172 B free of 16128) |
| mm_h6 | H: 2 cores, 128 rows, group <= 6 | 4608 | 4608 | 1 | 128 | 13956 B |
| mm_s8 | S: 4 cores, 256 rows, group <= 8 (K <= 2048) | 2048 | 2048 | 2 | 256 | 13956 B |
| mm_m6 | M: 4 cores, 2 passes, 512 rows, group <= 6 | 2048 | 1920 | 1 | 512 | 13956 B |
| mm_b4 | B: 4 cores, 256 rows, half-panel W, group <= 4 | 4608 | 4224 | 1 | 256 | 13956 B |
| mm_b6 | B: 4 cores, 256 rows, half-panel W, group <= 6 | 4480 | 4096 | 1 | 256 | 13956 B |
| mm_glu | GLU: 4 cores, 256 rows, half-panel W, group <= 6, y half as wide (step 3) | 4608 | 4224 | 1 | 256 | 10180 B (5948 B free) |

Every plain image has the same PM image (the GLU image has its own kernel: `mm_glu.o`). Every image routes all 4 core rows of a column (the launch library writes the PM of the next
app of a chain through the routes of the app that runs).
Step 2c removed `mm_c4` (b4 with 3 W buffers, K <= 4096): b4 now has 3 W buffers up to K 4224. The 4th W buffer of t8 and s8 is gone too
(an image has 3 rings at most). Dropped images (designs in `experiments/`): s4 s6 h4 n4 n8 p4 c4.
Long-K config (before 2026-11-13 `K_MAX = 12032`, `build_k12k`): t8 held K up to 11904 (3 W buffers up to 9472). K 12030 (padded 12032) does not fit
by about 10 KB (the y buffer of group 8). Since 2026-11-13 a config with `X_K = 12032` stops the build: t8 holds 11904, h6 5888, b4 and glu 4608
(`<work>/r2/xk/bad_config.log`, VERIFIED). A long-K config needs another image set (a design change).

## 5. Why not fewer images (the GLU image: section 8)

The array fixes four things:
1. The cores of a column (1, 2, 4): the W broadcast goes to every core of the column. An idle core would stop the stream. So T, H and S/M/B are separate.
2. The passes (1, 2) and the rows of the block (64, 128, 256, 512): the x block is sized for them.
3. Half-panel W (`parts` 2): needed for K above 2048..4096 with 256 rows. B holds K 4608.
4. The largest y group (4, 6, 8) sets the pitch of the y buffer rows and so the K limit: b4 holds K 4608, b6 only 4480.
   `mm_b6` is for N of 18 panels (the vision tower); it cannot hold K 4608 (v_m_fc1).
The step 2b A/B (117 cases) kept these 6 and gave 7 images; 2c merged c4 into b4. A merge of s8 into m6 needs a run-time number of passes (not possible).

## 6. Open items

- The hang of a heterogeneous mixed runlist (18 or more different apps of ONE image, 34 or more calls, K / bias / head / N changing;
  `ERT_CMD_STATE_TIMEOUT`, uC 0 in `LEADER_POST_WORK_BARRIER`, "a column does not finish"): SAME CAUSE as the `rms_add` fault, FIXED
  2026-11-14 (STEP 7e; `../rms_add/NOTES.md` section 7, log `<work>/r2/fault/LOG.md`). The kernels of the list use
  different uC sets (masks 0x01, 0x05, 0x15, 0x3f: 8, 18, 179, 281 kernels in the default test); a uC with no work in a call
  and work in a later call is the hazard. Reproducer: the odd-shape list of step 2c (`test_mm --mode check --all-images 1 --wbufs
  both --static 0 --extras 0 --L 1,7,100,513 --cases <the 10 odd cases of dyn_mm/final_c.sh>`, main package, 125 s): baseline 4 of
  4 runs hang, always in `k761_rerun_mm_mm_t8` = the 13th call of `mixed_mm_t8` (uC 4 had no work in calls 11 and 12; logs
  `mm1_h0_*`, `mm1_ks_*`); with the fix (a NOP job on every uC that any kernel uses) 0 of 3 with a private exe (`mm1_fill_*`) and 0 of 3 with the main-tree exe (`v2_mm_*`; 817 PASS each). The list
  order of the older tests (rotating the 10 cases: 5 hangs, 5 pass) fits a timing race. After the fix a long mixed list is
  allowed. `make test` of `mm` on the fixed library: 280 PASS, 0 FAIL (`<work>/r2/fault/optests_summary.txt`).
  Cost of the fix: a kernel that used fewer uCs now uses all of them (+1 to +3 us a call, see rms_add NOTES section 7).
- A chain (one runlist) of 4 or more different programs hangs (also with the old programs; `LOG.md` 00:00): NOT tested with the fix
  (the old static programs were in `../deprecated/mm_static`); the uC sets of such programs differ, so it is the same family: GUESS.
- A random `ERT_CMD_STATE_TIMEOUT` in a rerun runlist (old open fault, counts in `LOG.md`).
- K above the mem tile (K-split with fp32 partials): step 5.
- `make trace` is not built for these images: the design has an empty runtime sequence (the host makes each call), so plain XRT has no call to run.
  `make dataflow` works (routes and locks of the array). A trace needs a static sequence of one call in the design (a copy of `emit`) and a trace host.
  The traces of the old static programs: git history, `../deprecated/mm_static` (`trace.toml`, `host/trace_mm.cpp`).
- The cost model of `plan()` is not fitted again for 3 W buffers. Step 7c (2026-11-14, `<work>/r2/t7c/summary.md`, `logs/bench3_mm_all.log`) measured every image within 2.5 x of the least cost for
  168 cases (21 shapes x L 1, 8, 64, 129, 257, 513, 1024, 2048): `plan()` took a variant more than 5 % slower than the fastest in 17 cases (y equal in all variants). Largest: `down` (K 512, N 2048) L 257 takes `mm_s8:g6`
  (115.5 us) and `mm_m6:g4` runs 59.9 us (+93 %); `v_proj` L 257 +45 %, `v_patch` L 257 +37 %, `down` L 513 / 1024 / 2048 +26 / +23 / +27 %, `qkv` L 513 +20 %, `out` L 129 to 2048 +6 to +9 % (`mm_b4:g4` or
  `mm_b6:g4` instead of `mm_b6:g6`: 797 against 870 us at L 1024). The misses are at L just above a segment (257 = 256 + 1 for `mm_s8`) and for K 512. Not changed: a new fit (`COSTS` in `mm_design.py`) changes the images the engine package takes.

## 7. Engine change list (done 2026-11-13: section 9)

- The engine calls `mm_xr::metadata(k, rows, columns, act, x, matrix, y, x_row, y_row, true)`, `weight_bytes`, `pack_weights`. The same names exist in
  namespace `mm` with the same meaning: the change is a rename (and `mm_xr::Act` to `mm::Act`: none 0, gelu 1; the old GLU code 1 is gone).
- Not kept: `has_program`, `prefer_old`, `kPrograms`, the constants of the old params headers (`mm_xr_hid::K_REAL` ...): K is an argument now.
  `Act::glu` (the gu_glu shape) is the GLU op now: `mm::glu_metadata(k, L, N, x, wb, y)` (N = gate + up rows; act silu), or `mm::metadata(..., glu = true)`;
  y is `[L][N/2]`. The weight buffer of `mm_xr_glu*` (K 2048, no bias) is the same bytes (section 8).
- The weight buffer layout is the same as the old one when there are no head columns (no bias, K a multiple of 128). With a bias, or a K that is
  not a multiple of K_PAD, it changes: the head block has HEAD_ROWS = 512 rows (the largest block of the images; the old programs: 1024) and K is
  padded to K_PAD. `weight_bytes(k, N, bias)` and the pack functions give the new layout.
  A weight buffer packed for the old programs does not work with the new images in that case.
- The engine must not put a 4-core program after a 1-core program in a chain with the old programs (they route only their own core rows).
  The new images route all 4 rows.
- Keep one runlist for each image. Do not chain 4 or more different programs. Avoid very long runlists with many different shapes (section 6).
- Files to read: `mm/host/mm_seq.hpp` (the API and the sequence), `mm/iron/mm_design.py` (the numbers and the arena), `mm/host/test_mm.cpp` (the check),
  `mm/kernel/mm.cc` + `mm/kernel/asm/*` (the core), `mm/config.toml`, `mm/Makefile`, `dump_check.py`, `LOG.md`.

## 8. The GLU image `mm_glu` (step 3)

`y[L][N/2] = bf16(bf16(act(gate)) up)`. A panel of W is 32 gate rows over 32 up rows (the layout of the static `mm_xr_glu*`: a weight buffer packed for them
works as it is, K a multiple of 128, no bias). The host rounds N (gate + up rows) up to 64; y has `N/2` columns; the smallest N is 256 (one y group of 4 panels).
Why its own image: the y BDs of the mem tile and of the shim differ (a panel gives 32 y columns, not 64), as for `mvm_glu`.

| What | Value |
|---|---|
| Design | `iron/mm_design.py`, knob `glu` (`mm_glu`: 4 cores, 1 pass, group <= 6, `parts` auto = half-panel W). The design is the plain one with `N_OUT` = 32, `GU_WORDS` (the L1 tile [gate \| up]) and the lock `LOCK_GU` |
| Kernel | `kernel/mm_glu.cc`: a tile = one call of the asm leaf `mm_xr_tiles.s` (tiles = 1) into the L1 buffer `gu`, then a C epilogue (4 rows a trip). silu = the code of `mm_xr_glu.cc` (same bits as the static programs), GELU = the polynomial of `mm.cc` on the bf16 gate, none = `bf16(gate up)`. The activation is a RTP field: one `if` a y group; 3 instances of the epilogue |
| Run-time | K, N, L, y group (4 or 6), W buffers (2 or 3), bias, activation. All of it through `mm_seq.hpp` (the same `emit`, `mem_tile_writes`, `plan`; the flag `glu` sets `n_out`/`y_tile_words` of the image) |
| Limits | K <= 4608 (3 W buffers up to 4224), `Y_BUFS` 1 (no double y buffer: the mem tile holds the half-panel W and the 256-row block), PM image 10180 B of 16128 B |
| Short L | The 4 cores stay. A call of L < 256 loads and writes L rows (the trim of step 2b); `mm_glu` took 60 / 66 us at L 1 (2 / 3 W buffers, N 1024, K 2048) against 76 us for the 1-core static GLU (HW: `logs/s3_glu_static.log`, one round, not a benchmark) |
| Act codes | mm and `mvm`: none 0, gelu 1, silu 2 (since 2026-11-14: `common/act_codes.py`, the designs write them into the params headers; `mm::Act` is made from `mm_t8_params.hpp`). Static `mm_xr`: none 0, GLU 1, gelu 2 (old; do not reuse its codes). `dqmm` and `conv1d` do not use these codes |
| Not done | The cost model of `plan()` for `mm_glu` is the one of `mm_b6` (GUESS: it only picks the y group). No `make trace` for it. The test mixed list of this image has 12 cases at most (`--mixed-max`) |

## 9. Integration into the main tree (2026-11-13)

Logs: `<work>/r2/integrate/` (not in git). Snapshots of the trees before the change: `<work>/snapshots/std_ops_2026-11-13_pre_mm_integrate.tgz`,
`qwen3_6_moe_npu_engine_2026-11-13_pre_mm_integrate.tgz`.

| What | Result |
|---|---|
| Old op | The 26 static programs (`mm`, `mm_cols`, 24 `mm_xr*`) went to `../deprecated/mm_static/` (now git history; README: files, reasons, how to build them again). The old build folder is in `<work>/r2/integrate/old_mm_build/` |
| This op | Copied from the private tree (`iron/`, `kernel/`, `host/`, `config.toml`, this file). New here: `Makefile` (no private paths; `TEST_OPS := vision_attn`; the test of the vision tower), `host/test_vision.cpp` (from the old op: the engine's tower, unchanged), `README.md`. Dropped images: `../deprecated/mm_static/experiments_runtime/` |
| Package | `make package` builds the 7 images in about 2 minutes (`logs_4a_build2.log`). The built `build/pkg/mm/` is byte for byte equal to the private one (`diff -rq`: 0 differ, with `include/`). PM 13956 B (plain images), 10180 B (`mm_glu`) |
| `make test` | rc 0: 205 of 205 cases PASS (129 plain + 76 GLU), 21 of 21 mixed runlists PASS (7 images x 3), `pack_glu_rows == pack_rows` for 10 weight sets, `test_vision` (tower 256x256) PASS (`4a_mm.log`) |
| `make dataflow` | works (`build/trace/mm_s8/dataflow.html`, `4a_dataflow.log`). `make trace` stops with a message (section 6) |
| Engine | `engine/qwen3_6_moe_vision.hpp` calls `mm::metadata`, `mm::weight_bytes`, `mm::pack_weights` (K 1152, 1536, 4304, 4608). `config/mm.toml` has the 4 granules. The engine's `pkg/mm` has the 7 images. Synthetic-model checks: `FLM_DLL/detail/aie_next/qwen3_6_moe_npu/SWITCH_NOTES.md`, section "mm run-time integration" |
| Step 7c test (2026-11-14) | see section 10 |
| Not in the main tree | `dump_check.py` (compares the sequence's mem tile words with `init.cdo`), `bis.sh`, the A/B scripts: private tree `<work>/r2/dyn_mm/`. The A/B against the static programs: `host/test_mm.cpp` with `-DMM_AB` (needs `../deprecated/mm_static/host/mm_xr_seq.hpp` from git history and a package root with the static programs) |

## 10. Step 7c: full test of the final main tree (2026-11-14; logs `<work>/r2/t7c/`, summary `summary.md`; not in git)

All runs on the NPU, one at a time. No wrong result, no timeout, no change of the op code (test files only).

| What | Result |
|---|---|
| `make test` | rc 0; 233 PASS lines, 206 " PASS " lines, 0 FAIL (as 2026-11-13) |
| Host limits (`host/test_mm_limits.cpp`, new; `--package` adds the stride rows) | 46 of 46: K above `X_K` (4610, 4736, 100000), odd K, K 0, L 0, N 0 and below 256 (the message is "no image for K .."; its end names the smallest y group), `silu` without GLU, 4 W buffers, 3 W buffers above `k_limit_3`, strides (odd, below K, 2^23), `pack_glu_rows` n_half 48 |
| L list 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 1000, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4097 | all 21 shapes of `test_mm` (13 + 8 GLU), every image that holds K, 2 and 3 W buffers: 10766 variant runs PASS; the extras (bias, GELU, nobias, strides, 12 sets) at the same L: 9287 PASS (`--mixed 0 --all-images 1 --wbufs both --calls 5 --iters 1`) |
| Odd K and N (`--cases K:N:bias:act[:glu]`) | K 96, 130, 160, 1000, 1152, 2050, 3000, 4000, 4352, 4608 x N 256, 300, 320, 448, 576, 1000, 2112, 4100, 4160, 9216 x bias x act (and the GLU N, act none / GELU / silu) x L 1, 33, 129, 513, 1025, 2 and 3 W buffers: 7554 PASS. N that is not a multiple of 64 is rounded up (300 -> 320) |
| Cold starts | 20 new processes, 4 pairs of shapes (cold call first): 20 clean |
| Mixed runlists | `make test`'s 7 x 3 PASS, 3 more processes (3 rounds each): 618 PASS |
| Benchmark | `--mode ab --prune 1.0`, 1 cold + 100 reruns, 3 rounds x 5 runs, 168 cases (section 6: plan() accuracy). 152 cases against 2026-11-13: none confirmed slower. The 4 marks (5 to 6 %) were run alone 3 times: equal |

New options of `test_mm.exe`: `--mixed 0` (no mixed runlists), `--def 0` (extras only), `--extras-L LIST` (L list of every extras variant). Note: a big ELF (168 cases) runs a call up to 6 % slower than the same call in a small ELF (`g_k512` L 1: 46.8 and 44.0 us).


## 11. Speed today (final benchmark 2026-11-14)

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). `% of model` = model time / measured time.

Warm median us a call (rerun runlist; the image the plan takes; `test_mm --mode ab --prune 1.0`, 3 rounds of 5 runs; the ELF of the full list with 372 kernels):

| shape (N x K) | L 1 | L 8 | L 64 | L 129 | L 257 | L 513 | L 1024 | L 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| down (2048 x 512) | 31.6 | 32.0 | 35.3 | 47.2 | 114.8 | 152.0 | 178.6 | 335.9 |
| g_k1152 (1024 x 1152) | 54.4 | 54.4 | 57.8 | 61.5 | 127.9 | 174.0 | 224.0 | 429.4 |
| g_k4096 (1024 x 4096) | 99.6 | 100.8 | 112.0 | 124.4 | 276.9 | 411.6 | 546.0 | 1071 |
| g_k512 (1024 x 512) | 46.8 | 46.9 | 47.3 | 49.7 | 104.1 | 129.7 | 150.5 | 297.0 |
| g_n256 (256 x 2048) | 49.7 | 49.8 | 53.2 | 57.1 | 112.7 | 155.5 | 223.6 | 430.5 |
| g_n4096 (4096 x 2048) | 179.6 | 179.9 | 186.2 | 193.9 | 439.2 | 622.0 | 808.5 | 1577 |
| g_n512 (512 x 2048) | 51.5 | 51.6 | 55.9 | 60.2 | 118.9 | 170.3 | 227.8 | 442.6 |
| gu_glu (1024 x 2048) | 69.5 | 69.7 | 77.1 | 83.9 | 168.9 | 242.6 | 318.5 | 617.6 |
| gu_glu2 (2048 x 2048) | 107.8 | 108.3 | 114.3 | 120.4 | 266.1 | 387.5 | 486.1 | 943.3 |
| out (2048 x 4096) | 148.8 | 150.1 | 165.4 | 195.2 | 466.1 | 675.7 | 866.4 | 1701 |
| qkv (8192 x 2048) | 261.6 | 266.8 | 291.8 | 324.9 | 477.7 | 1323 | 1109 | 2209 |
| qkv_attn (9216 x 2048) | 290.5 | 297.5 | 329.1 | 339.7 | 525.1 | 1220 | 1168 | 2314 |
| router (512 x 2048) | 36.8 | 36.9 | 41.1 | 51.4 | 75.9 | 155.3 | 192.4 | 369.1 |
| v_fc1 (4304 x 1152) | 123.6 | 123.5 | 127.5 | 142.5 | 260.2 | 498.7 | 530.5 | 1044 |
| v_fc2 (1152 x 4304) | 98.0 | 99.0 | 112.1 | 140.7 | 309.9 | 464.6 | 623.4 | 1228 |
| v_m_fc1 (4608 x 4608) | 334.2 | 339.6 | 365.1 | 411.5 | 985.8 | 1424 | 1840 | 3644 |
| v_m_fc2 (2048 x 4608) | 165.1 | 166.9 | 183.5 | 229.8 | 519.8 | 767.8 | 1020 | 1995 |
| v_patch (1152 x 1536) | 44.6 | 44.8 | 49.2 | 64.4 | 129.3 | 186.1 | 214.3 | 409.1 |
| v_proj (1152 x 1152) | 37.8 | 37.9 | 41.3 | 51.8 | 106.1 | 150.8 | 171.9 | 322.1 |
| v_qkv (3456 x 1152) | 77.3 | 78.3 | 85.5 | 99.3 | 139.2 | 376.6 | 337.8 | 653.8 |
| z (4096 x 2048) | 146.7 | 148.8 | 162.1 | 172.5 | 278.5 | 610.5 | 627.5 | 1222 |

TFLOP/s (2 L N K / time) and % of model (`7 us + max(MMAC at 59 TFLOP/s, DDR time)`):

| shape | L 257 TFLOP/s | L 1024 TFLOP/s | L 2048 TFLOP/s | % of model at L 2048 | image at L 2048 |
|---|---:|---:|---:|---:|---|
| down | 4.7 | 12.0 | 12.8 | 34 | mm_s8:g6 |
| g_k1152 | 4.7 | 10.8 | 11.3 | 23 | mm_glu:g6 |
| g_k4096 | 7.8 | 15.7 | 16.0 | 28 | mm_glu:g6 |
| g_k512 | 2.6 | 7.1 | 7.2 | 23 | mm_glu:g6 |
| g_n256 | 2.4 | 4.8 | 5.0 | 20 | mm_glu:g4 |
| g_n4096 | 9.8 | 21.2 | 21.8 | 37 | mm_glu:g6 |
| g_n512 | 4.5 | 9.4 | 9.7 | 23 | mm_glu:g4 |
| gu_glu | 6.4 | 13.5 | 13.9 | 25 | mm_glu:g6 |
| gu_glu2 | 8.1 | 17.7 | 18.2 | 32 | mm_glu:g6 |
| out | 9.3 | 19.8 | 20.2 | 35 | mm_b6:g6 |
| qkv | 18.1 | 31.0 | 31.1 | 53 | mm_m6:g4 |
| qkv_attn | 18.5 | 33.1 | 33.4 | 57 | mm_m6:g6 |
| router | 7.1 | 11.2 | 11.6 | 28 | mm_m6:g4 |
| v_fc1 | 9.8 | 19.1 | 19.5 | 34 | mm_m6:g4 |
| v_fc2 | 8.2 | 16.3 | 16.5 | 29 | mm_b6:g6 |
| v_m_fc1 | 11.1 | 23.6 | 23.9 | 41 | mm_b4:g4 |
| v_m_fc2 | 9.3 | 19.0 | 19.4 | 33 | mm_b4:g4 |
| v_patch | 7.0 | 16.9 | 17.7 | 32 | mm_m6:g6 |
| v_proj | 6.4 | 15.8 | 16.9 | 32 | mm_m6:g6 |
| v_qkv | 14.7 | 24.1 | 24.9 | 43 | mm_m6:g6 |
| z | 15.5 | 27.4 | 28.1 | 48 | mm_m6:g6 |

- There is no table of speed of the static programs in this file; the numbers before the merge are in `../PROGRESS.md` and in git history (`../deprecated/mm_static`). The reference of the change in `../BENCHMARK_2026-11-14.md` is step 4a (2026-11-13 / 14, before `fill_idle`): 152 of 168 cases have one; 13 differ by more than 5 % (groups A, C and D of its section 3).
- `fill_idle`: a small call of an image with one column (g_n256: N 256) is 3.0 us slower (OFF 46.7 against 49.7 us at L 1). In the ELF of one shape the other kernels are fewer and the cost is smaller (0.6 to 1.0 us).
- `out` (K 4096, N 2048) at L 1024: 866 us on `mm_b6:g6` (806 in the private tree on 2026-11-13; 858 in step 7c). Cause open (not `fill_idle`: OFF 865 to 877).
- `plan()` misses the fastest variant by more than 5 % in 17 of 168 cases (step 7c): see section 6.
