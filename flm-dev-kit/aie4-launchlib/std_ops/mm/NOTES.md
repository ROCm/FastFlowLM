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
