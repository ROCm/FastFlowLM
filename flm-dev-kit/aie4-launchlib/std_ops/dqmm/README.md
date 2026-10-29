# dqmm — prefill's dequant matmul (Q4_K x bf16) on 12 cores, and the batched MoE's expert jobs

`y[L x N] = x[L x K] W^T`, W in Q4_K chunks (64 rows x 256 k, 9472 B), the
weights dequantized to bf16 on the core right before the MMAC. The kernel is
the development tree `dequant_mm`'s (`kernels/dqmm.cc`, unchanged but for the
design header), the array and the sequence its 12-core design ported to
launchlib: no LOAD_PDI, the shim BDs from the C++ sequence only.

## Apps (one per kernel binary)

| app | knobs | used for |
|---|---|---|
| `dqmm` | K 2048 | qkv (N 8192 / 9216), z (4096), router (512 rows: 256 + 256 zero) |
| `dqmm_k4096` | K 4096 | out_proj / o_proj (N 2048) |
| `dqmm_k512` | K 512 | shared expert's and experts' down (N 2048) |
| `dqmm_glu` | K 2048, GLU | shared expert's and experts' gate\|up (N 1024 -> h 512) |
| `dqmm_ab` | K 2048, bf16 W | a linear layer's alpha \| beta (one 64-wide panel) |
| `dqmm_glu_m1`, `dqmm_k512_m1` | as above, 32-row L blocks | the MoE's small jobs |

A variant is `apps/dqmm_<v>/`: a design header with its knobs that includes
`apps/dqmm/kernels/dqmm_design.h`, a `.cc` that includes `dqmm.cc`, and an
IRON file that calls `apps/dqmm/iron/dqmm_aie.py`'s `make_body`.
`dqmm::app_name(shape)` names the app of a shape. Program memory ~5 KiB a core.

## Floorplan (per column, the same for every app)

```
shim MM2S 0 -> x, one 64-row L block -> mem S2MM 0 -> [x_l2 x2] -> MM2S 0, replayed per round -> all 4 cores' S2MM 0
shim MM2S 1 -> W [round][K chunk][core] -> mem S2MM 1 -> [w_r x2] -> MM2S 1,2,3,5 -> core r S2MM 1
shim S2MM 0 <- y <- mem MM2S 4 (core by core) <- [y_r x2] <- mem S2MM 2+r <- core r MM2S 0
```

A core's call is one panel (64 output features) against one L block (two
32-row M tiles; m1: one): per K chunk, dequantize once, multiply into both M
tiles, fp32 partial sums in L1. A round is one panel per core of a column; an
item is one L block against R = 2 rounds (the mem tile replays x once per
round); items go to the columns in turn, 4 in flight per column (shim BDs 3s,
3s+1, 3s+2), the wait for a slot's reuse on its y token. (Mem MM2S 4 reaches
only the mem tile's north port 0, so W leaves on 1, 2, 3, 5 and y on 4.)

## Sequences (`include/dqmm_seq.hpp`)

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

## Batched MoE: how a round maps to npu_apps calls

The host groups the (token, slot) pairs by expert (from moe_route's out rows),
cuts each expert's pairs into 64-row jobs (what is left a 32-row job on the
m1 apps when it fits) and gathers their x into a pool `[jobs l][2048]`. A call
is up to J jobs (J = 32 tested, 64 works: 67 arguments): kernel argument
`kFirstArg` = the call's part of the x pool (a sub-BO), `+1` its part of the h
(or y) pool, `+2 + j` job j's expert (a sub-BO of `experts_lb` at `e EXPERT_BYTES`,
4 KiB aligned). The round's runlist is every gate|up call (`dqmm_glu`, x -> h),
then every down call (`dqmm_k512`, h -> y); the host sums `w_k y` per token.
Every call of J jobs shares one kernel, so the engine can build a round's
runlist once per job count and re-point its arguments per layer
(`npu_runlist::run(i).set_arg`). Not done: the grouping and gather on the
device (BD steering of expert addresses, see `internal notes` / launchlib
`actions`), so the host still sits between moe_route and the jobs.

## Measured (2026-10-29, `make run_dqmm`, random weights and x)

Checked against `cpux::q4_matmul` (GLU: its gate and up, then
`bf16(bf16(silu(g)) u)`; ab: `cpux::matmul_kn`) on 32 rows each (the first 24
and the last 8): rel L2 <= 6e-5 (GLU <= 2.6e-4, ab bit-exact).
us/call from a runlist of 8 calls (best of 5); old = the old engine's
`PROFILE=1` stage per layer (`prefill_profile.md`, a forced LOAD_PDI included).

| shape | app | L=256 | L=1024 | L=2048 | old L=256 | old L=1024 |
|---|---|---:|---:|---:|---:|---:|
| qkv 8192 x 2048 | dqmm | 799 | 3049 | 6030 | 1140 | 3457 |
| qkv 9216 x 2048 (attn) | dqmm | 870 | 3396 | 6765 | 1380 | 4090 |
| z 4096 x 2048 | dqmm | 414 | 1536 | 3049 | 657 | 1800 |
| router 512 x 2048 | dqmm | 96 | 238 | 413 | | |
| out 2048 x 4096 | dqmm_k4096 | 456 | 1585 | 3069 | 683 | 1960 |
| shared gate\|up 1024 x 2048 | dqmm_glu | 151 | 483 | 938 | | |
| down 2048 x 512 | dqmm_k512 | 79 | 220 | 402 | | |
| alpha\|beta 64 x 2048 | dqmm_ab | 67 | 208 | 348 | | |

The big shapes run at ~11.3 TFLOP/s (dequant-bound, as before). L=64: qkv
240 us, router 61, out 177, shared gate|up 75, down 44, ab 35.

MoE round (random logits, top 8 of 256; all of it on the NPU but the
grouping, gather and sum), checked against `cpux::expert_ffn` on every 37th
pair (rel L2 <= 3.1e-4):

| L | jobs (64-row / 32-row) | calls (J = 32) | ms / round | 64-row jobs only | old engine |
|---:|---|---:|---:|---:|---:|
| 256 | 256 (0 / 256) | 16 | 8.48 | 10.31 | |
| 1024 | 256 (118 / 138) | 18 | 9.54 | 10.71 | 10.6 (job dispatches a layer) |
| 2048 | 375 (256 / 119) | 24 | 14.66 | 15.12 | |

(the router, moe_route and the shared expert are separate calls, above.)

Each job dequantizes its expert's whole 1.8 MB, so a round is bounded by
dequantizing every active expert once per job (all 256 are active from L ~ 128):
~7 ms a layer at this kernel's ~9.4 weights/cycle/core.

## Not done / next

- ab runs the one panel on all 4 cores of a column (x is broadcast): 1/4 of
  the array does useful work. An x-per-core floorplan would make it ~3x faster
  (~0.2 ms a layer at L=1024 now).
- The kernels keep no static table (the dequant's lane picker is the design
  buffer `dq_pick_*`): a launch rewrites only 52 B of DM a core.
- A sequence is built per (shape, L): 120 kernels of these tests make a 10 MB
  ELF in 4.3 s. The engine may want L buckets (rows past L are padding).
- 4 M tiles (128-row L blocks) halve the dequant per row; FLM measured
  1.2-1.3x but hung intermittently there (HANDOFF.md); not tried here.
