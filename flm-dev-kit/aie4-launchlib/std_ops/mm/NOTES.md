<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# mm: notes

> STATE 2026-11-16: 4 resident images `mm_t8 mm_h6 mm mm_glu` and 2 streamed-K images `mm_k mm_glu_k` (Makefile `PROGRAMS`;
> verified 2026-11-23, code grep). The image `mm` holds the splits s, m, b (chosen at run time); it replaced `mm_s8 mm_m6 mm_b4 mm_b6`.
> There is no `kcap`: `plan()` takes a split only if it holds K. `plan()` takes a streamed-K image with no force when
> `mm::k_streamed(k, bias)` (padded K above every resident image). Streamed-K images take any K (user, 2026-11-16).
> `test_mm_k` 12/12 PASS, `test_mm_limits` 51/51 PASS (verified 2026-11-16, HW run). The runtime sequence runs on uC 0 only
> (single-uC rule, user 2026-11-18; commit `b3be78ff9`). Overview: [../../HANDOVER.md](../../HANDOVER.md).
> The speed tables below are of 2026-11-14 (7 images, before the merge of 11-16). Full older text: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).

`y[L x N] = act(x[L x K] W^T + b)`, bf16. L, K, N, the bias, the activation and the number of W buffers are numbers of the call.
The GLU op `y[L x N/2] = act(gate) up` has its own images (`mm_glu`, `mm_glu_k`): same run-time numbers, y half as wide.
The host (`host/mm_seq.hpp`, namespaces `mm` and `mm_k`) makes the whole sequence of a call at run time.
The array (`iron/mm_design.py`, `iron/mm_k_design.py`) is static. It does not know K.
The engine calls it in the vision tower (K 1152, 1536, 4304, 4608).

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `mm_t8` | small N / small L (plan) | 1 core a column, 64-row block, y group <= 8 | main |
| `mm_h6` | plan | 2 cores a column, 128-row block, y group <= 6 | main |
| `mm` | plan; splits s (256 rows, 4 cores), m (2 passes, 512 rows), b (256 rows, half-panel W) | 4 cores a column; split chosen at run time | main (2026-11-16 merge of `mm_s8 mm_m6 mm_b4 mm_b6`) |
| `mm_glu` | GLU op, K <= `X_K` | 4 cores, 256 rows, half-panel W, y group <= 6, `Y_BUFS` 1 | main |
| `mm_k`, `mm_glu_k` | K above every resident image (any K) | streamed K; W read again for each 64-row block | main (2026-11-16) |

API (`host/mm_seq.hpp`): `mm::metadata(k, L, N, act, x, wb, y, x_stride, y_stride, bias, force, force_group, force_wbufs)`
(argument order of the old `mm_xr::metadata`; `force*` are for tests), `mm::glu_metadata(k, L, N, x, wb, y, act = silu, ...)`
(N = gate + up rows, a multiple of 64; y is `[L][N/2]`), pure `mm::plan(...)`, `mm::weight_bytes(k, N, bias)`, `pack_weights`,
`pack_rows`, `pack_from_dequant`, `pack_glu_rows`. The namespace `mm_k` follows the same K rule; its weight pack differs from
the resident pack. Act codes 0 none, 1 GELU, 2 silu (`common/act_codes.py`); `silu` only with GLU (`plan()` refuses it otherwise).

Granules (`config.toml`): `K_PAD` 128 (host pads K with zeros from the head columns of the x block; x is not copied),
`N_PAD` 64 (smallest N 256 = one y group of 4 panels), `M_PAD` 64 (the host does not round L), `X_K` 4608 (largest K of a
resident call), `X_ROWS` 512 (rows of x in the largest block; the head block of the weight buffer). An image that cannot hold
`X_K` stops the BUILD. An old config with `K_MAX` stops with "K_MAX is now X_K".
Not run-time: the cores of a column (1, 2, 4) and GLU. Each is an image (the W broadcast goes to every core of a column).
How a call runs (uC): reset the mem tile channels and set the `free` locks; write the BD words that depend on K and on the
W buffers (`mem_tile_writes`); write the RTP words and give `go`; push the shim BDs (x, W, y; they hold L and N).
Cost of the writes: about 0.07 us an op on a column. Detail: [README.md](README.md), [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) sections 2-5.

## 2. Progress log

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| before 11-13 | baseline | 26 static programs (`mm`, `mm_cols`, 24 `mm_xr*`), one per shape | GLU N 1024 K 2048 L 1: 76 us (1-core static GLU) | - |
| 11-13 | run-time M, K, N, bias, act, W buffers (steps 1-2b) | host makes the sequence; static array; 7 images kept from an A/B of 117 cases (rule: a tuned image stays only if > 10 % faster) | 26 programs -> 7 images; `make test` 205 / 205 PASS | one image serves many shapes |
| 11-13 | 3 W buffers (step 2c) | arena `[x block \| W buffers]`, ring cut with Next_BD; `mm_c4` merged into `mm_b4` | b4 holds 3 W buffers up to K 4224 | fewer images |
| 11-13 | GLU image `mm_glu` (step 3) | `kernel/mm_glu.cc`: asm tile leaf + C epilogue (silu bits of `mm_xr_glu`, GELU of `mm.cc`) | GLU L 1: 76 -> 60 / 66 us (2 / 3 W buffers; one round, not a benchmark) | 4 cores; L rows only |
| 11-13 | keys `X_K`, `X_ROWS` | `K_MAX` renamed; a build stops when an image cannot hold `X_K` | - | no silent lower K |
| 11-14 | act codes as `mvm` | `common/act_codes.py`: 0 none, 1 GELU, 2 silu (static `mm_xr` had 0 none, 1 GLU, 2 GELU) | - | one code set |
| 11-14 | FIX: mixed-runlist hang | launch library `fill_idle` (section 7) | 4 of 4 hang -> 0 of 6; `make test` 280 PASS | no uC idle in a call |
| 11-16 | merge s8, m6, b4, b6 into `mm` | splits chosen at run time; no `kcap` | 7 -> 4 resident images | fewer images, one `plan()` |
| 11-16 | streamed-K images `mm_k`, `mm_glu_k` (user) | `iron/mm_k_design.py`, `host/test_mm_k.cpp`; any K | K 6144 (bias, GELU): `mm_k` L 1 164.7, L 64 223.3, L 300 703.0 us; `mm_glu_k` 162.0 / 198.4 / 682.1 us | K above the mem tile works |
| 11-18 | FIX: single uC (user rule) | runtime sequence on uC 0 only, no `seq.uc()` (commit `b3be78ff9`) | not measured here | a per-column sequence hangs at random |

## 3. Speed today

Final benchmark 2026-11-14 (7 images, before the merge of 11-16; after `fill_idle`; 1 cold + 100 reruns, median of 5 runs,
median of 3 rounds; method and model in `../../BENCHMARK_2026-11-14.md`). Rerun us a call, the image the plan takes (old names:
`mm_s8`, `mm_m6`, `mm_b4`, `mm_b6` are now splits s, m, b of `mm`). Model: `7 us + max(MMAC at 59 TFLOP/s, DDR time)`.
NOT measured again after the merge of 11-16 or the single-uC change of 11-18.

| shape (N x K) | L 1 | L 8 | L 64 | L 129 | L 257 | L 513 | L 1024 | L 2048 | TFLOP/s L 2048 | % model | image L 2048 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| down (2048 x 512) | 31.6 | 32.0 | 35.3 | 47.2 | 114.8 | 152.0 | 178.6 | 335.9 | 12.8 | 34 | s8:g6 |
| g_k1152 (1024 x 1152) | 54.4 | 54.4 | 57.8 | 61.5 | 127.9 | 174.0 | 224.0 | 429.4 | 11.3 | 23 | glu:g6 |
| g_k4096 (1024 x 4096) | 99.6 | 100.8 | 112.0 | 124.4 | 276.9 | 411.6 | 546.0 | 1071 | 16.0 | 28 | glu:g6 |
| g_k512 (1024 x 512) | 46.8 | 46.9 | 47.3 | 49.7 | 104.1 | 129.7 | 150.5 | 297.0 | 7.2 | 23 | glu:g6 |
| g_n256 (256 x 2048) | 49.7 | 49.8 | 53.2 | 57.1 | 112.7 | 155.5 | 223.6 | 430.5 | 5.0 | 20 | glu:g4 |
| g_n4096 (4096 x 2048) | 179.6 | 179.9 | 186.2 | 193.9 | 439.2 | 622.0 | 808.5 | 1577 | 21.8 | 37 | glu:g6 |
| g_n512 (512 x 2048) | 51.5 | 51.6 | 55.9 | 60.2 | 118.9 | 170.3 | 227.8 | 442.6 | 9.7 | 23 | glu:g4 |
| gu_glu (1024 x 2048) | 69.5 | 69.7 | 77.1 | 83.9 | 168.9 | 242.6 | 318.5 | 617.6 | 13.9 | 25 | glu:g6 |
| gu_glu2 (2048 x 2048) | 107.8 | 108.3 | 114.3 | 120.4 | 266.1 | 387.5 | 486.1 | 943.3 | 18.2 | 32 | glu:g6 |
| out (2048 x 4096) | 148.8 | 150.1 | 165.4 | 195.2 | 466.1 | 675.7 | 866.4 | 1701 | 20.2 | 35 | b6:g6 |
| qkv (8192 x 2048) | 261.6 | 266.8 | 291.8 | 324.9 | 477.7 | 1323 | 1109 | 2209 | 31.1 | 53 | m6:g4 |
| qkv_attn (9216 x 2048) | 290.5 | 297.5 | 329.1 | 339.7 | 525.1 | 1220 | 1168 | 2314 | 33.4 | 57 | m6:g6 |
| router (512 x 2048) | 36.8 | 36.9 | 41.1 | 51.4 | 75.9 | 155.3 | 192.4 | 369.1 | 11.6 | 28 | m6:g4 |
| v_fc1 (4304 x 1152) | 123.6 | 123.5 | 127.5 | 142.5 | 260.2 | 498.7 | 530.5 | 1044 | 19.5 | 34 | m6:g4 |
| v_fc2 (1152 x 4304) | 98.0 | 99.0 | 112.1 | 140.7 | 309.9 | 464.6 | 623.4 | 1228 | 16.5 | 29 | b6:g6 |
| v_m_fc1 (4608 x 4608) | 334.2 | 339.6 | 365.1 | 411.5 | 985.8 | 1424 | 1840 | 3644 | 23.9 | 41 | b4:g4 |
| v_m_fc2 (2048 x 4608) | 165.1 | 166.9 | 183.5 | 229.8 | 519.8 | 767.8 | 1020 | 1995 | 19.4 | 33 | b4:g4 |
| v_patch (1152 x 1536) | 44.6 | 44.8 | 49.2 | 64.4 | 129.3 | 186.1 | 214.3 | 409.1 | 17.7 | 32 | m6:g6 |
| v_proj (1152 x 1152) | 37.8 | 37.9 | 41.3 | 51.8 | 106.1 | 150.8 | 171.9 | 322.1 | 16.9 | 32 | m6:g6 |
| v_qkv (3456 x 1152) | 77.3 | 78.3 | 85.5 | 99.3 | 139.2 | 376.6 | 337.8 | 653.8 | 24.9 | 43 | m6:g6 |
| z (4096 x 2048) | 146.7 | 148.8 | 162.1 | 172.5 | 278.5 | 610.5 | 627.5 | 1222 | 28.1 | 48 | m6:g6 |

- TFLOP/s at L 257 and L 1024: [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md) section 11. Numbers before 2026-11-13: `../../PROGRESS.md`.
- `fill_idle`: a small call of an image with one column (g_n256 L 1) is 3.0 us slower (46.7 OFF against 49.7 us).
- A big ELF (168 cases) runs a call up to 6 % slower than the same call in a small ELF (`g_k512` L 1: 46.8 and 44.0 us).
- Streamed K (2026-11-16, K 6144): L 1 1.0-1.5x, L >= 300 1.7-4.7x slower than a resident image at the same K.

## 4. What limits the speed now

- At L 2048 the images reach 20 to 57 % of the model. No trace of these images exists (section 7), so the bound is not measured.
- `plan()` picks a variant more than 5 % slower than the fastest in 17 of 168 cases (2026-11-14, section 6).
- Small L: L 1 takes 31.6 us (down) to 334 us (v_m_fc1); L 64 is only 1 to 15 % slower than L 1.
- Streamed K: W is read again for each 64-row block.

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| more images: s4 s6 h4 n4 n8 p4 c4 (step 2b A/B, 117 cases) | not > 10 % faster than the kept images | a tuned image stays only if > 10 % faster (user) |
| 4th W buffer of t8 and s8 | removed in step 2c | an image has 3 rings at most |
| long-K config (`X_K = 12032`) for resident images | the build stops: t8 holds 11904, h6 5888, b4 and glu 4608 (about 10 KB short: the y buffer of group 8) | use the streamed-K images |
| a new fit of the `plan()` costs (`COSTS` in `mm_design.py`) after step 7c | not changed | a new fit changes the images that the engine package takes; decide with the engine |

## 6. Open items

1. `plan()` accuracy (step 7c, 168 cases: 21 shapes x L 1 .. 2048): 17 cases more than 5 % slower than the fastest variant
   (y equal in all). Largest: `down` L 257 takes `mm_s8:g6` (115.5 us), `mm_m6:g4` runs 59.9 us (+93 %); `v_proj` L 257 +45 %,
   `v_patch` L 257 +37 %, `down` L 513 / 1024 / 2048 +26 / +23 / +27 %, `qkv` L 513 +20 %, `out` L 129 .. 2048 +6 to +9 %.
   The misses are at L just above a segment (257) and at K 512. The cost model is not fitted again for 3 W buffers or after the merge.
2. `out` (K 4096, N 2048) at L 1024: 866 us on `mm_b6:g6` (806 in the private tree on 2026-11-13). Cause open (not `fill_idle`).
3. Measure all shapes again after the merge of 11-16 and the single-uC change of 11-18.
4. `make trace` for these images: needs a static sequence of one call in the design (a copy of `emit`) and a trace host.
5. The cost model of `mm_glu` is the one of `mm_b6` (GUESS: it only picks the y group).

## 7. Known faults and limits

- FIXED 2026-11-14: hang of a heterogeneous mixed runlist (18 or more apps of one image, 34 or more calls; `ERT_CMD_STATE_TIMEOUT`,
  uC 0 in `LEADER_POST_WORK_BARRIER`). Same cause as the `rms_add` fault (`../../rms_add/bf16/NOTES.md` section 7): a uC with no
  work in a call and work in a later call. Reproducer: baseline 4 of 4 runs hang; with `fill_idle` 0 of 6 (817 PASS each).
  Cost: +1 to +3 us a call for a kernel that used fewer uCs. Since 2026-11-18 all sequences run on uC 0 (check: may make this moot).
- A chain (one runlist) of 4 or more different programs hung with the old static programs. NOT tested with the fix (GUESS: same family).
- A random `ERT_CMD_STATE_TIMEOUT` in a rerun runlist (old open fault, from 2026-11-13). No timeout in the full test of 2026-11-14 (step 7c).
- `make trace` is not built: the design has an empty runtime sequence (the host makes each call). `make dataflow` works.
- Resident images: K <= `X_K` (4608); `plan()` stops with "no image for K .." when no image holds K (without a streamed image).
- `mm_glu`: K <= 4608 (3 W buffers up to 4224), `Y_BUFS` 1, PM 10180 B. Plain images PM 13956 B of 16128 B (2026-11-16).
- The weight buffer: head block of `X_ROWS` rows, then the panels. With a bias, or K not a multiple of `K_PAD`, the layout
  differs from the old static programs (head 512 rows, was 1024). The `mm_k` pack differs from the resident pack.
- N that is not a multiple of 64 is rounded up (300 -> 320). y has the rounded width.

## 8. Engine change list

Done 2026-11-13 (`engine/qwen3_6_moe_vision.hpp` calls `mm::metadata`, `mm::weight_bytes`, `mm::pack_weights`; `config/mm.toml`
has the granules). Rules for the engine:
- The old `mm_xr::metadata` call is a rename (`mm_xr::Act` -> `mm::Act`; the old GLU code 1 is gone; use `mm::glu_metadata`).
- Not kept: `has_program`, `prefer_old`, `kPrograms`, `mm_xr_hid::K_REAL`: K is an argument now.
- Repack the weight buffer with `weight_bytes` / `pack_*` when there is a bias or K is not a multiple of 128.
- 2026-11-16: refresh `pkg/mm` (6 images). A K above `X_K` goes to `mm_k` with its own pack (engine dumps bit-identical, verified 2026-11-16).
- Avoid chains of 4 or more different programs until it is tested (section 7).

## 9. How to build, test, trace; where the detail is

```
make -C mm/bf16 package | test | dataflow     # test: test_mm (+ test_vision, TEST_OPS := vision_attn); no make trace
```

- `test_mm`: `--mode check|ab`, `--all-images 1`, `--wbufs both`, `--cases K:N:bias:act[:glu]`, `--L LIST`, `--mixed 0`,
  `--def 0`, `--extras-L LIST`, `--mixed-max N`, `--prune`. `test_mm_limits` (host limits; `--package` adds the stride rows). `test_mm_k`.
- Test of 2026-11-14 (7 images): `make test` 233 PASS lines; host limits 46 / 46; 35 L values x 21 shapes x every image:
  10766 + 9287 runs PASS; odd K and N: 7554 PASS; 20 cold starts clean; mixed runlists 618 PASS.
- Files: `host/mm_seq.hpp` (API, sequence, `plan()`), `iron/mm_design.py` (numbers, arena, `COSTS`), `iron/mm_k_design.py`,
  `host/test_mm.cpp`, `kernel/mm.cc`, `kernel/mm_glu.cc`, `kernel/asm/*`, `config.toml`, [README.md](README.md).
- Full text of these notes before 2026-11-23 (API table, arena layout, images of 11-14, integration, step 7c): [NOTES_ARCHIVE.md](NOTES_ARCHIVE.md).
- The old static programs: git history (`01b1d046a^`, `qwen3_6_moe_launch/deprecated/mm_static/`).

## 10. Single-uC `BdBatch`, `rerun`, and `COSTS` refit (2026-11-29)

- `host/mm_seq.hpp`: applied `std_ops::BdBatch` (`#include "seq_common.hpp"`) to `mm::emit` and `mm_k::emit`, merged multi-column
  `npu_write32_chain` resets, BD + core RTP writes, and starts, and set `rerun = true` in `mm::metadata` and `mm_k::metadata`.
- `iron/mm_design.py`: refitted 4-parameter `COSTS` (`fixed_us, panel_ns, k_ns, row_ns`) on 294 single-uC `test_mm --mode ab` silicon
  measurements (`mean regret` 1.89 % -> 0.57 %, 0 cases above 10 %, was 12 cases up to +61.7 %).
- Warm timings (`--calls 50`, before -> after us): `down` `L = 257` 149.6 -> 98.6 (-34.1 %, `mm.s:g6 -> mm.m:g4`), `L = 512` 130.6 -> 118.9 (-9.0 %),
  `L = 1024` 213.9 -> 184.1 (-13.9 %), `L = 2048` 381.1 -> 311.3 (-18.3 %); `v_proj` `L = 257` 161.7 -> 110.4 (-31.7 %, `mm.s:g6 -> mm.m:g6`);
  `v_patch` `L = 257` 156.1 -> 129.3 (-17.2 %); `qkv` `L = 513` 1394.9 -> 1100.1 (-21.1 %, `mm.s:g4 -> mm.m:g4`); `qkv_attn` `L = 513`
  1267.9 -> 1145.9 (-9.6 %); `out` `L = 2048` 1711.9 -> 1634.0 (-4.6 %).
- `make -C mm test` (`test_mm` + mixed runlists, `test_mm_k` 12/12, `test_mm_limits` 51/51, `test_vision` 4/4): 0 FAIL.
  (verified 2026-11-29, HW run)

## 11. Roofline dataflow upgrades: 3-MemTile pooled X, dynamic `y_buf_1`, `mm_glu` splits, and `mm_k` W-broadcast (2026-11-30)

- **`mm` and `mm_glu` resident images** (`iron/mm_design.py`, `host/mm_seq.hpp`, `kernel/mm_glu.cc`):
  - Dynamic `y_buf_1` inside MemTile `arena` enables double-buffered MemTile `Y` whenever `X + W` leaves room, overlapping DDR `Y` drain with core compute.
  - Added 3-column MemTile `X` pooling (`X_SRC = 3` Inter-MEM cascade) for large `L`, cutting `X` DDR traffic by `3x` and raising `X` residency to `768..1536` rows per pass.
  - Extended `mm_glu` with runtime `s/m/b` splits matching `mm`.
  - Warm throughput (`--calls 20`, 12 cores, bit-exact `cos = 1.0000000`):
    - `mm` (`K = 2048, N = 8192`): `L = 4096` `37.2 TFLOP/s`, `L = 8192` **`37.5 TFLOP/s`** (`63.6 %` of `58.98 TFLOP/s` BF16 peak).
    - `mm` (`K = 4096, N = 8192`): `L = 4096` `32.7 TFLOP/s`, `L = 8192` **`33.1 TFLOP/s`** (`+22 %` over baseline `27.1 TFLOP/s`).
    - `mm_glu` (`K = 2048, N = 8192`): `L = 4096` **`27.5 TFLOP/s`** (`+10 %` over baseline `25.0 TFLOP/s`).
- **`mm_k` and `mm_glu_k` streamed-K images** (`iron/mm_k_design.py`, `host/mm_seq.hpp`, `kernel/mm_k.cc`, `host/test_mm_k.cpp`):
  - Replaced `64`-row core-local `W` loading (`W` re-read per `64` rows) with a `256`-row `W`-broadcast (`MT_MM2S_W -> 4` cores) + 3-MemTile pooled `X` (`768` rows per pass across 3 columns = **`12x` reduction in `W` DDR reads**).
  - Warm throughput on `K = 8192, L = 8192, N = 8192` (`1099.5` GFLOP):
    - `mm_k`: `169,700 -> 35,987 us` (**`30.55 TFLOP/s`** avg, `30.59 TFLOP/s` min, **`123.1 GB/s` physical DDR read**, **`4.72x` speedup** over `6.48 TFLOP/s`).
    - `mm_glu_k`: `169,100 -> 35,876 us` (**`30.65 TFLOP/s`**, **`4.73x` speedup**).
  - 512-to-8192 square `M = K = N` runlist sweep (`20` calls/runlist, `10` at 8K³, `5` runs): `512` `84.4 us` (`3.18 TFLOP/s`, `12.4 GB/s` read), `1024` `213.8 us` (`10.05 TFLOP/s`, `19.6 GB/s`), `2048` `743.2 us` (`23.12 TFLOP/s`, `45.2 GB/s`), `4096` `4,661.4 us` (`29.48 TFLOP/s`, `50.4 GB/s`), `8192` `35,987.0 us` (`30.55 TFLOP/s`, `123.1 GB/s`); peak `K = 2048, M = 8192, N = 8192` `7,281.7 us` (**`37.75 TFLOP/s`** avg, `38.00` min, `55.3 GB/s` DDR read).
- Verification: `make -C mm test` (`test_mm`, `test_mm_k`, `test_mm_limits`, `test_vision`): 0 FAIL. (verified 2026-11-30, HW run)

## 12. Skinny-N M-parallelism (`dqmm_ab` replacement), AXI Intf 1 split, bank-skew pad, and 512..16384 sweep (2026-12-01)

- **Skinny-N (`N in {64, 128, 192}`) + 3-column M-parallelism** (`iron/mm_design.py`, `iron/mm_k_design.py`, `host/mm_seq.hpp`, `kernel/mm.cc`, `kernel/mm_glu.cc`):
  - Relaxed `N >= 256` to `N > 0` (`padded to 64`) across resident `mm` (`mm_t8`, `mm_h6`, `mm`) and streamed-K `mm_k`, replacing `dqmm_ab` in all BF16 DLL engines (`qwen3_6_moe_npu`, `qwen3_6_pruned_npu3`, `qwen3_5vl_npu` 2B & 4B, `skel`) with standard `[64, K]` row-major `mm::pack_rows`.
  - When `panels == 1` (`N <= 64`) and `segs >= 2`, `Plan::m_par` distributes `M`-segments round-robin across all 3 columns (`SHIM_MM2S_X0` per col -> local `MT_S2MM_X0` via `mem_tile_local_x_writes`), reading `W` once per active column on the first segment (`seg < COLS`) and keeping `W` resident in MemTile across subsequent segments on that column.
  - Fixed persistent `.bss` `yp` parity across calls when `y_bufs == 2` and `(segs * groups)` on a column is odd by adding a dummy `y` flip when `(total_panels & 1) && y_bufs == 2` in `mm.cc` and `mm_glu.cc`.
- **AXI-MM Interface 1 output split & MemTile Skewed-Storage bank-skew pad** (`iron/mm_design.py`, `host/mm_seq.hpp`):
  - Moved `SHIM_S2MM_OUT` from `0` to `1` (`BDs 16..31`, AXI-MM Intf 1), separating DDR `Y` writes from `SHIM_MM2S_X0` (`ch 0`) and `SHIM_MM2S_W` (`ch 1`) on AXI-MM Intf 0 (`K = 512, L = 2048, N = 2048`: `578 -> 380.4 us`, **`+52 %`**; `K = 1024, L = 2048, N = 2048`: `615 -> 480.2 us`, **`+28 %`**).
  - Padded `x_row_stride` in `layout()` when `x_row_words % 384 == 0` (`+16` words = `+1` 512-bit bank) and staggered `w_base` / `y_base` / `y1_base` by `+48` words (`+3` banks) to break AIE4 MemTile Skewed-Storage period aliasing (spec §6.2.2.1).
  - Refitted `cost_us` (`seg_us` + `pan_us`) against silicon measurements across resident splits and `mm_k`.
- **512..16384 `(M, K, N)` hardware-limits sweep (`1` cold + reruns, `5` timed runs, `0 FAIL`)**:
  - Peak resident throughput: `L = 16384, K = 2048, N = 16384`: `27,324.0 us` (**`40.24 TFLOP/s`**, `68.2 %` of 59 TFLOP/s 12-core BF16 MAC roof); `L = 8192, K = 2048, N = 16384`: `13,821.5 us` (**`39.78 TFLOP/s`**); `L = 16384, K = 2048, N = 4096`: `8,479.2 us` (`32.42 TFLOP/s`).
  - `L = 2048, N = 4096` across `K = 512..16384`: `K = 512` `657.1 us` (`13.07 TFLOP/s`), `K = 1024` `791.8 us` (`21.69 TFLOP/s`), `K = 2048` `1,140.6 us` (`30.12 TFLOP/s`), `K = 4096` `2,519.5 us` (`27.27 TFLOP/s`), `K = 8192` (`mm_k`) `4,999.7 us` (`27.49 TFLOP/s`), `K = 16384` (`mm_k`) `43,808.1 us`; `L = 2048, K = 8192, N = 8192` (`mm_k`): `9,185.8 us` (**`29.92 TFLOP/s`**).
  - Skinny `N = 64` (`L = 2048` across `K = 512..16384`): `K = 512` `108.2 us`, `K = 1024` `146.5 us`, `K = 2048` `211.6 us` (`L = 8192`: `630.4 us`, `L = 16384`: `1,048.5 us`), `K = 4096` `313.2 us`, `K = 8192` (`mm_k`) `964.9 us`, `K = 16384` (`mm_k`) `3,027.3 us`.
- Verification: `make -C mm test` (`test_mm`, `test_mm_k`, `test_mm_limits` `47/47`, `test_vision`) and all 4 DLL engines (`make all`): 0 FAIL. (verified 2026-12-01, HW run)

## 13. M-partitioned `mm_w` / `mm_glu_w` (`W`-broadcast + 100% local MemTile `X`) and `mm_k` `P = 3` resident `X` up to `K = 16384` (2026-12-02..03)

- **New resident images `mm_w`, `mm_glu_w`** (`iron/mm_design.py`, `host/mm_seq.hpp`, `op.toml`):
  - Eliminates Inter-MEM `X` read contention (`+/-2` column hop is `47 B/cycle` + `15`-cycle boundary stall, Spec Tables 9-10 & 9-11) on large `L >= 1536`: each column loads its own disjoint `seg_rows` slice of `X` into local MemTile (`MT_MM2S_X = (0, 2, 5, 7)`, 100 % local `64 B/cycle`), while `SHIM_MM2S_WA = 1` on all 3 shims broadcasts `1/3` of `W` each across all 3 columns (`1.0x` DDR `W` read at ~`124 GB/s`). Note: `SHIM_MM2S_WB = 2` in `mm_design.py` is unused because `w_ch = SHIM_MM2S_WA` on all 3 columns (`mm_design.py` line 461).
  - Added 6-piece half-panel `W` ping-pong (`w_mode = 6`), TLAST-suppressed wave `Y` super-BDs (`wave_y`, `Suppress_TLAST = bit 31`), and `1536 -> 768` adaptive tail wave sizing.
  - **Event 169 hardware/switch fault & `MM_WBCAST=0` default (user decision, 2026-12-03, verified HW)**: Under both `powersave` and `Power Mode : performance` (`xrt-smi configure`), sustained mixed `mm` + `mm_w` switching triggers intermittent `Event 169` Memory Stream parity errors (`Tile (1, 2)` / `Tile (1, 1)`, `UC_CRITICAL_ERROR` `0x16`; reproduced on run 7/20 of `down` `L = 129`). Per user decision (Option 1), `mm::plan()` defaults `allow_wbcast = false` (`mm_w` / `mm_glu_w` gated behind `MM_WBCAST=1`); `test_mm` sets `MM_WBCAST=1` only when `--program mm_w|mm_glu_w` is requested explicitly.
  - Warm throughput with `MM_WBCAST=1` (`--calls 20`, bit-exact `cos = 0.9999986` vs fp32, `0` diffs vs `mm`):
    - `K = 4096, L = 6144, N = 8192`: **`8,880.6 us` (`46.43 TFLOP/s`**, `77.4 %` of `60.0 TFLOP/s` 1.2 GHz 12-core BF16 MAC ceiling; `mm_w.t:g8`: `8,942.1 us` = `46.11 TFLOP/s`).
    - `K = 4096, L = 4096, N = 8192`: `8,560.9 -> 6,728.7 us` (**`40.85 TFLOP/s`**, **`1.27x` faster** than `mm.b:g4`).
    - `K = 2048, L = 16384, N = 16384`: `27,324.0 -> 24,476.7 us` (**`44.92 TFLOP/s`**); `K = 2048, L = 6144, N = 8192`: **`4,601.2 us` (`44.81 TFLOP/s`)**.
- **`mm_k` / `mm_glu_k` `P = 3` resident distributed `X` up to `K = 16,384` (active by default)** (`iron/mm_k_design.py`, `host/mm_seq.hpp`, `kernel/mm_k.cc`):
  - Raised `P_MAX` `2 -> 3` (`S_MAX = 180`, `C <= 5760`) so `K` up to **`17,280`** (including `K = 16,384`) keeps all `3` `K`-parts of `X` (`768` rows) resident across the 3 MemTiles (`MT c` holds Part `(p + c) % 3` of sub-seg `c`, so every column reads local/East/West collision-free across `p = 0..2`) instead of falling back to `P > P_MAX` per-panel `X` DDR re-streaming.
  - Warm throughput at `K = 16,384`: `L = 2048, N = 4096`: `43,808.1 -> 9,255.5 us` (**`29.70 TFLOP/s`, `4.73x` speedup**); `L = 1536, N = 4096`: `6,896.5 us` (`29.87 TFLOP/s`; up to **`8.98x` speedup** at `N = 8192`).
- Verification: `make -C mm test` (`test_mm` + mixed suites + `test_mm_k` `12/12` + `test_mm_limits` `53/53` + `test_vision`), 28/28 `run_all_tests.sh`, and all 4 DLL engines (`make copy && make all`): 0 FAIL, 0 Event 169 errors. (verified 2026-12-03, HW run)

## 14. Double x block in the mem tile: `x_bufs` 2 (2026-12-08)

Why: a call of several row waves loaded each wave's x only after the wave before had drained. The cores waited for x every
wave. Test (an env flag that loaded x 2 times a wave, since removed): each extra x load cost about +233 us (s:g2) to +275 us
(m:g2) at K 1152, L 9216. So the x load, not W or compute, was the fixed cost of a wave.

What: a host-only mode (no change to the images, `iron/`, or `kernel/`; packages stay byte-identical: checked 2026-12-08,
minicpm q8 rebuild equals the old minicpm, qwen3.6 and qwen3.5 `pkg/mm` outside `include/`).
- `plan(..., want_xbufs = 2)` / `metadata(..., x_bufs = 2)`: takes only variants that hold two x blocks (2 W buffers, pool 1 or 2,
  no `w_bcast`); if none fits, the plan of one x block (`Plan::x_bufs` says which). Default 1: same plan and writes as before
  (checked: `plan()` and `mem_tile_writes()` equal for 7056 default cases; sequence dump of a call identical).
- Arena `[y | x block 0 | x block 1 | W]`. x S2MM BDs 0, 1 (block 0) and 2, 3 (block 1) chain into each other, so x loads
  alternate blocks. BDs of block 1 are not in the design: the host writes all their words.
- x replay channels: two chains of T turns (BDs 0.. for block 0, T.. for block 1), no ring and no task at setup. The host
  pushes one task a wave (`x_tasks`, repeat = groups x group x parts / 2).
- Host order a wave: W A of the wave, then wait all y groups of the wave before except one in flight, push next wave's x and
  its replay task. No drain between waves, so the shim slots (y, W A, W B BDs) run on across waves (`wv * col_gc + i`).
  Bug found on the way: reusing slot `i` each wave broke pool 2 (last group of col 1 not written).
- Not used with M-parallel waves or one wave (`dbl` false: same as before).

Results (`test_mm --xbufs both`, bit-exact vs 1 block, 276/276 PASS): K 1152 is 8 to 25 % faster from L 3456 up
(1152x1152 L 9216: 1347 -> 1131 us s:g6; 1152x3456 L 8064: 2879 -> 2415 us m:g6; 1152x4304 gelu L 8064: 5396 -> 4846 us m:g4).
At L <= 2304 it is about equal or slower. K 4304 (fc2) does not hold two x blocks except in `mm_h6`, which is slower: stays 1.
MiniCPM-V vision uses it for K 1152 from 3456 rows (`kDoubleXRows`): vision q8 median of 3, p13 710 -> 649 ms, p38 1936 -> 1856 ms,
logits bit-identical. Only the layers before the merge gain (after it rows are L / 4).

## 2026-12-09: Standalone Act::silu and Act::sigmoid with hand-scheduled mm_xr_silu.s (verified 2026-12-09, HW run)

- Added `Act::sigmoid = 3` and enabled standalone `Act::silu` and `Act::sigmoid` across all plain `mm` images (`mm_t8`, `mm_h6`, `mm`, `mm_w`, `mm_k`).
- Added `kernel/asm/gen_mm_xr_silu_asm.py` -> `mm_xr_silu.s` (500 B, `II=68` / 3 vecs, 32B-aligned ZOL `le`; PM 14528 B, 1600 B free).
- HW results: zero regressions (`test_mm_k` 12/12, `test_mm` PASS); `test_mm_act` 13/13 PASS (`K=8192 N=256 silu` 120.2 us L=64 / 275.1 us L=512; `K=256 N=8192 sigmoid` 193.9 us L=64 / 228.2 us L=256 / 406.5 us L=512, 2.7-2.8x faster than Peano C).

## 2026-12-10: Dissolved vec_dot_proj (L > 1) into mm (`dot_bf16`, `dot_mxint8`, `dot_q8_1`) (user; verified 2026-12-10, HW run)

- Moved small-(K, N) L1-resident-W projection designs (`L >= 1`, row-major BF16 `W [N][K]`, RTP `act` in `{0..3}`) into `std_ops/mm` as config-selected designs `dot_bf16` (`mm_dot`), `dot_mxint8` (`mm_dot_mxint8`, `vd_dot_mx33.s` `II=9`), and `dot_q8_1` (`mm_dot_q8_1`).
- Added `[io] out = "bf16_word|bf16"` (`bf16_word` = `bf16 << 16` in `i32` for `moe_combine` `sw` or `rms_add` `scale`; `bf16` = packed `bf16` for small projections). `stack_size = 4096`.
- HW verification (AIE4): `mm_dot`, `mm_dot_mxint8`, `mm_dot_q8_1` (`K=2048, N=1`), `config_dot_k8192_n4.toml` (`K=8192, N=4`), and `io_configs/dot_out_bf16.toml` (`K=2048, N=4, out=bf16`) all PASS (`0` off kernel model, `0` mixed-runlist fails). All 4 Qwen3.6 DLLs updated.
