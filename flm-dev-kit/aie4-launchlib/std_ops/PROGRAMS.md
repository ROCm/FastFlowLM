<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Programs of the ops (state of 2026-11-14; the counts are read from the `PROGRAMS` lines of the 15 Makefiles)

This file lists the programs that are in each op now, what was moved to `deprecated/`, the judgement items (all decided), and
the fusion candidates. The detail of one op is in `<op>/NOTES.md` (sections 1, 3 and 8).
Note: commit 01b1d046a (2026-11-16) removed the folder `deprecated/` and the op `dequant`. Now: 14 ops, 24 programs.
A path `deprecated/...` in this file is in git history before that commit, under `FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/`.
The speed of every program: [BENCHMARK_2026-11-14.md](BENCHMARK_2026-11-14.md). The list before the cleanup (91 programs, with the speed of each) is kept as `redesign/notes_archive_2026-11-12/PROGRAMS_before_cleanup.md`.

All times are us a call on the NPU (1 cold call + 100 reruns, warm median). `make test` of every op passes on the final
code. The Qwen3.6 engine (`qwen3_6_moe_npu`, not in the dev kit) calls these programs.

## 1. Count

| | 2026-11-12 morning | 2026-11-14 |
|---|---:|---:|
| ops | 20 | 15 |
| programs in the op folders | 91 | 25 (`grep '^PROGRAMS :=' */Makefile`, 2026-11-14: attn_fused 1, attn_prefill 1, conv1d 1, dequant 1, dqmm 3, gdn_decode 1, gdn_prefill 1, mm 7, moe 2, moe_route 1, mvm 2, qk_norm_rope 1, rms_add 1, rms_gated 1, vision_attn 1; `dqmm` has 6 more A/B copies `dqmm_o*`, built only with `make STAGE_D_AB=1`) |
| ops with one program | 8 | 11 |
| programs in `deprecated/` | 0 | 79 in 15 folders (5 are whole ops); counted on 2026-11-13, not counted again: the 48 of 2026-11-12 + the 26 static `mm` programs of `deprecated/mm_static` + the 5 `dqmm_s_*` of stage D (the 6 `dqmm_o*` copies of `deprecated/dqmm/stage_d_ab` are not counted) |

Since 01b1d046a (2026-11-16): 14 ops, 24 programs (`dequant` removed; `dqmm` 4, `mm` 6); the 79 programs of `deprecated/` are in git history only.

(Five GLU programs were added on the way: `dqmm_s_glu*` and `mm_xr_glu*`. The engine loads all 14 ops (`dequant`, the 15th op of 2026-11-14, was not
in its package; it is removed). The op `vision_mm` was merged into `mm` on 2026-11-12 evening: 16 + 16 programs became 26. On 2026-11-13 the 26 static
programs became 7 run-time images (K, N, L, bias and activation are numbers of the call). On 2026-11-13 (stage D) the six `dqmm_s*` stream programs
became one image, `dqmm_s` (K, group, GLU, N and L are numbers of the call).)

## 2. Programs now

| op | programs | how the engine picks | notes |
|---|---|---|---|
| attn_prefill | `attn_prefill_row` | one program, every L and position | PM 15904 B (224 B free of 16128 B) |
| conv1d | `conv1d` | one program | no cap on L (tested to 65536) |
| qk_norm_rope | `qk_norm_rope` | one program | no cap on L |
| gdn_prefill | `gdn_prefill` | one program | passes of 4064 tokens; tested to 16384 |
| rms_add | `rms_add` | one program | no cap on L |
| rms_gated | `rms_gated` | one program | no cap on L |
| mm_dot / mvm_dot | `mm` (`dot_bf16`, `dot_mxint8`, `dot_q8_1`) and `mvm` (`dot_bf16`, `dot_mxint8`, `dot_q8_1`); dissolved `vec_dot_proj` 2026-12-10 | `L > 1 -> mm_dot*`, `L = 1 -> mvm_dot*`; act an RTP code; `out = bf16_word\|bf16` | y[t] = act(dot(x[t], w)); shared-expert gate (`K=2048, N=1`) and small row-major BF16 projections |
| moe_route | `moe_route` | one program | passes for long L |
| vision_attn | `vision_attn_row` | one program | rows up to about 1 M; a unit outside the softmax range is NaN |
| gdn_decode | `gdn_decode` | one program | decode, L = 1; 12 to 48 v heads; z inside the qkv Bind (it was `gdn_decode_qk_1`) |
| mvm | `mvm`, `mvm_glu` | `mvm`; `mvm_glu` is for a GLU MLP; the activation (none, silu, GELU) is an RTP field | decode |
| moe | `moe_norm`, `moe` | `moe_norm` (one row); `moe` for rows > 1 | decode |
| attn_fused | `attn_fused_s` (flags `HAS_QK_NORM`, `HAS_GATE`) | `attn_fused_s`; `attn_fused`, `attn_fused_r` were removed (git history: `deprecated/attn_fused/`) | decode |
| mm | 6 run-time images since 2026-11-16: `mm_t8` (1 core a column), `mm_h6` (2 cores), `mm` (4 cores; splits s, m, b chosen at run time; replaced `mm_s8 mm_m6 mm_b4 mm_b6`), `mm_glu` (y = act(gate) up), streamed-K `mm_k`, `mm_glu_k` (any K; `plan()` picks them when K is above every resident image) | `mm::plan(k, L, N, act, bias, ..., glu)` picks the image and the y group (the least modelled time); K, N, L, bias, act, W buffers (2 or 3) are numbers of the call; act: 0 none, 1 GELU, 2 silu (GLU only) | the engine calls it for the vision tower; the LLM uses `dqmm`. PM 13956 B (10180 B `mm_glu`). The old 26 programs were removed (git history: `deprecated/mm_static`) |
| dqmm | 4 programs since 2026-11-14: stage D (2026-11-13) plus `dqmm_k` (streamed K, any K a multiple of 256; `plan()` picks it for K > `X_K` and for a plain call with L <= 128 when its modelled cost is lower). `dqmm` = one run-time image for every use-once call (K, M tiles, GLU by the call; L <= 128 and the MoE jobs; config keys `X_K` 4096, `X_ROWS` 128), `dqmm_s` = one run-time stream image (K, group of 256 or 512 rows, GLU, N, L by the call; config key `STREAM_ROWS` 256), `dqmm_ab` (bf16 alpha \| beta; `AB_K`). The build stops if a mem tile cannot hold `X_K`. | `dqmm::linear_metadata(K, L, N, glu, ...)` and `jobs_metadata(K, glu, rows, ...)`: `plan()` picks the image and the group by a cost model | y bit-equal to the six old stream programs in every case that has one; median time new / old 1.04 (6 of 42 cases more than 10 % slower, 7 to 10 us); PM 15872 B (`dqmm`), 10580 B (`dqmm_s`), 4032 B (`dqmm_ab`); the use-once image is 8 to 41 % slower than the static programs it replaced (BENCHMARK section 3); see `dqmm/bf16/NOTES.md` section 1.8 |

The programs of one family (`mm` images, `dqmm_s*`) share one design file and differ in a few numbers
(rows a core, passes, group size). One selecting function (`plan()`) makes them one op for the caller.

## 3. What moved to `deprecated/` (removed in 01b1d046a; git history keeps it)

| op folder | what | why |
|---|---|---|
| `deprecated/mm_stream` | the whole prototype op (8 programs) | `mm_xr` replaces it; kept as the reference for "W resident" |
| `deprecated/mm_static` (2026-11-13) | the 26 static programs of `mm`: `mm`, `mm_cols`, 24 `mm_xr*` (design, kernels, host, tests, notes; `experiments_runtime/`: 7 dropped run-time images) | the 7 run-time images of `mm` replace them (your decision): one image serves every K, N, L, bias and activation. A tuned image stayed only when it was more than 10 % faster (117 A/B cases). Rebuild: its README |
| `deprecated/gdn_decode_qk_2` | the whole op | hangs; slower than `gdn_decode` |
| `deprecated/gdn_decode_old` | the old op `gdn_decode` (C kernel, z as its own Bind) | same speed as the design that is `gdn_decode` now (45.6 to 46.3 against 46.9 us); that design has no limit of 3 quads a column (your decision) |
| `deprecated/attn` | the op `attn` (tests only) | `attn_fused` does the work |
| `deprecated/vision_mm` | 5 old programs | `vision_mm_xr*` was faster at every measured shape |
| `deprecated/vision_mm_xr` | the op `vision_mm` (16 programs) | merged into `mm` (your decision 2026-11-12): same design, bias and GELU are now in `mm`; 56 vision cases: none slower than 3 % |
| `deprecated/mm` | `mm_k4096`, `mm_k512`, `mm_glu_cols`, `mm_glu`, `mm_k512_cols` | `mm_xr_k4096`, `mm_xr_k512`, `mm_xr_glu*` replace them |
| `deprecated/dqmm` | 2026-11-12: `dqmm_k4096`, `dqmm_glu_m1`, `dqmm_k512_m1`, `dqmm_glu_m4`, `dqmm_glu_j2`, `dqmm_k512_j2`. 2026-11-13: the static L1-fed programs `dqmm`, `dqmm_glu`, `dqmm_k512_m4`, `dqmm_glu_j1`, `dqmm_k512_j1`, `dqmm_m2_dyn`, `dqmm_m2`, `dqmm_k4096_m2`, `dqmm_k512` (the image `dqmm` replaced them; `before_stage_b/`, `before_stage_c/`). 2026-11-13 stage D: the six static stream programs `dqmm_s`, `dqmm_s_l256`, `dqmm_s_k4096`, `dqmm_s_k512`, `dqmm_s_glu`, `dqmm_s_glu_l256` (the image `dqmm_s` replaced them; `before_stage_d/`; `stage_d_ab/` has them as `dqmm_o*` for an A/B) | the run-time images (or the same program under another name) replace them |
| `deprecated/attn_prefill` | the old program | `attn_prefill_row` serves every L and position |
| `deprecated/vision_attn` | the old program | `vision_attn_row` is faster from S 257 and has the softmax range handling |
| `deprecated/gdn_prefill`, `rms_add`, `moe_route` | the small-L programs and the old chunk form | one program for every L (your decision U4) |

Each folder had a README with the file list and the date (git history).

## 4. Judgement items (all decided; none is open)

| # | program | decision |
|---|---|---|
| 1 | `dqmm`, `dqmm_k512_m4` (L 65 to 128) | decided 2026-11-13: the image `dqmm` (4 M tiles) replaces them; since stage D the one use-once image serves every use-once call |
| 2 | `dqmm_m2`, `dqmm_k4096_m2`, `dqmm_glu`, `dqmm_k512` (L <= 64) | decided 2026-11-13: the image `dqmm` (2 M tiles) replaces them; keep the use-once path (the MoE jobs need it) |
| 3 | `attn_fused` | decided 2026-11-12: `attn_fused_s` stays, `attn_fused` went to `deprecated/attn_fused/` (now removed) |
| 4 | `attn_fused_r` | decided 2026-11-12: went to `deprecated/attn_fused/` (now removed) |
| 5 | `gdn_decode_qk_1` and the old `gdn_decode` | decided 2026-11-12: the old op went to `deprecated/gdn_decode_old` (now removed); `gdn_decode_qk_1` is `gdn_decode` |
| 6 | `mm`, `mm_cols` (the router at L >= 512) | decided 2026-11-13: went to `deprecated/mm_static` (now removed); the run-time images serve the router |
| 7 | `dequant` | 2026-11-14: kept for bf16-weight models (the engine did not call it; no other op or test used it since the run-time `mm`, VERIFIED 2026-11-14). 2026-11-16: removed in 01b1d046a (no engine calls it) |
| 8 | small-size variants of `mm_xr` (`_h`, `_k512_m`), vision `_hid` | decided 2026-11-13: gone; the 7 images replace them (10 % rule, 117 A/B cases) |
| 9 | `mm` router at small L | decided 2026-11-13: gone with the static programs |
| 10 | K limit of `mm` | decided 2026-11-13: config key `X_K` (4608 default); an image that cannot hold it stops the build. Changed 2026-11-16 (user): no `kcap` (merged image `mm`); a K above the resident images goes to `mm_k` / `mm_glu_k` |
| 11 | mixed-runlist hang of `mm` (18 or more apps) | FIXED 2026-11-14: `cert::fill_idle` in the launch library (step 7e; `rms_add/bf16/NOTES.md` section 7) |

Open for speed (not for judgement): the cost of `fill_idle` at small L (3 us, op tests only), `plan()` misses and `linear_metadata` without rerun: [PROGRESS.md](PROGRESS.md) section 4.

## 5. Fusion candidates (new ops; none built; gains are model numbers at L 2048 a layer)

A fused op is a new op folder with its own config, its own kernel copies and its own notes. The single ops stay.
The whole prefill time is in the MoE round and in `gdn_prefill`. All four fusions together save about 1 to 2 % of a layer
at L 1024 (my estimate), and about 5 % at L 8. The value is a cleaner library, not speed.

| new op (name is a proposal) | does | useful for | gain (model) |
|---|---|---|---|
| `norm_linear` | norm of a row, then one or more projections of it | each pre-norm transformer (decode has it in `mvm` norm mode) | 78 to 155 us + 1 to 2 launches |
| `mlp_glu` | gate \| up projection, silu(gate) x up, down projection | each transformer MLP; the shared expert and the MoE jobs | about 40 us + 1 launch (rough) |
| `qkv_norm_rope` | attention projection, q / k norm, rope, K / V cache write | models with q / k norm and rope | 388 us |
| `router_topk` | router projection, top-k, softmax | MoE models (decode has it in `moe_norm`) | 20 us + 1 launch |

Not proposed: decode fusions of projection + attention (2 x 0.13 ms a token; the program memory of one core is too small).
First check for each: the program memory of the fused kernel (16128 B a core).

## 5b. Merge candidates (redundancy study 2026-11-12; read from the code, no run)

One op with a knob, not a fusion. Speed gate: at most 3 % slower; the program memory stays under 16128 B.

| # | merge | knob | what is shared | risk | verdict |
|---|---|---|---|---|---|
| 1 | `dequant` into `mm` (a weight-prep program) | none | the dequant kernel is a copy of the `dqmm` one (97 %); no other op or test uses `dequant` now (2026-11-14) | low | closed: `dequant` was removed in 01b1d046a (git history keeps it) |
| 2 | `rms_add` + `rms_gated` | build knobs `HAS_ADD`, `HAS_GATE`, `HEAD` | about 40 %: row loop, w broadcast, sum of squares, ping-pong, the 3 x 4 skeleton; both at the DDR rate | medium | possible; two engine calls change; small gain |
| 3 | `attn_prefill` + `vision_attn` | causal, gate, head dim, K / V source | about 30 %: 2 asm leaves and the design skeleton; PM of `attn_prefill_row` is 15904 B (224 B free) | high | not now: the data contracts differ (cache + V transposer against host-packed K, V^T) |
| 4 | `mm` + `dqmm_s` (W as bf16 or Q4_K) | `W_FORMAT` | the `mm_xr` MMAC leaf | high | no: one image for both is not possible (`dqmm/bf16/NOTES.md`) |

Stay separate: `mvm` and `dqmm` (0 % shared dequant: `mvm` reduces first; `dqmm` at L 1 is 3.4 to 4.1 x slower); `moe` and `mvm`
(fused decode block at the DDR floor); `moe` and `moe_route` (vector loop against a bitonic network); `attn_fused` and
`attn_prefill` (online softmax on 8 rows; `attn_prefill_row` at L 8 is about 2 x slower); `qk_norm_rope` (rope table, cache
write, BD patching); `conv1d` and `gdn_*` (only the silu math is common); `gdn_prefill` (PM 15.8 KB).
Copied code inside ops (`add_norm`, Newton reciprocal, `norm_rope`) follows your rule of one dedicated kernel copy per op.

## 6. Decisions you made

- Removal of the old programs: yes (A, B). First moved to `deprecated/`; commit 01b1d046a removed that folder (git history keeps it).
- L is a run-time value; no cap on the total L; padding to a tile is fine. Decode declares L = 1.
- Variants are fine when the config file selects them or when they fit together in 16 KB.
- The Q4_K format is frozen. K comes from the config file (U1). No single program with run-time L now (U3).
- The DLL decides what it calls (U5); this session optimized the ops.
- `mm` + `vision_mm` (2026-11-12 evening): one op `mm`, name kept. Bias and the activation come with the vision design; the
  activation is a run-time word (at that date 0 none, 1 GLU, 2 GELU; since 2026-11-14 0 none, 1 GELU, 2 silu, and GLU is a separate bit). The vision approach: any real even K, any L and N (N a multiple
  of 64), row strides. Variants up to 3 % slower are fine; tell you when the program memory does not fit (it fits: 13988 B).
- `mm` run-time (2026-11-13): one op, 7 images; K, N, L, bias, activation and the number of W buffers are numbers of the call; a tuned image stays only when more than 10 % faster.
  The 26 static programs went to `deprecated/mm_static` (now removed). The mixed-runlist hang was open on 2026-11-13; it is fixed (item 11 of section 4).
- `gdn_decode` (2026-11-12): the C-kernel op went to `deprecated/gdn_decode_old`; the hand asm design (`gdn_decode_qk_1`) is `gdn_decode` and the engine calls it. The two were equal in speed; the kept one has no limit of 3 quads a column.
- `dqmm` stage D (2026-11-13): one stream image `dqmm_s`; K, the group (256 or 512 rows), GLU, N and L are numbers of the call; the keys `D`, `V_DIM`, `MOE_I` are gone (`AB_K`, `X_K`, `X_ROWS`, `STREAM_ROWS` instead). The old six went to `deprecated/dqmm/before_stage_d` and `stage_d_ab` (now removed). Cold start needs a barrier over all uCs (`dqmm/bf16/NOTES.md` section 1.8).
- `fill_idle` stays ON (step 8, 2026-11-14; decided by the agent from the A/B, not by you): the engine ELFs use all 6 uCs, so it costs 0 there; the op tests pay 3 us at small L ([BENCHMARK_2026-11-14.md](BENCHMARK_2026-11-14.md) section 4). The switch is the 4th argument of `npu_app_manager`. Tell me if you want it off for some ELF.
