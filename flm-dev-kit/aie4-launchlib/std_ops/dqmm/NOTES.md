# dqmm_mxint8 — notes

MXINT8 version of the prefill op dqmm (BRIEF <work>/r2/mxint8/BRIEF.md, proposal §6 option A).
y[L x N] = x W^T. x is MXINT8 (33 B for 32 values: 1 shared exponent + 32 int8). W is Q4_K in DDR (frozen format).
Output bf16. Optional GLU (silu, act code 2) on interleaved gate/up panels.

## Design
- 12 cores, single uC sequence. One call is one panel y[L block x 64]. A round gives 4 panels to each column.
- L is a run-time value. L is padded to the L block (64 or 128 rows, `m_tiles` 1 or 2). No duplicate items.
- Each K chunk (256 k): the core converts the Q4_K chunk ONCE to MXINT8 W (36 B layout, 18432 B), then the asm leaf
  `mx_leaf` runs the MX MMAC for each 64-row M tile. The fp32 sums stay in L1 over all chunks.
- K order: one fp32 sum over the whole K in 64-k steps, rounded to fp32 (FTZ) at each step. This is the order of
  `mx_matmul` in `common/mxint8_ref.hpp`, so the acc in L1 across chunks is lossless and the result is bit-exact.
- Device convert model (the CPU reference uses the same): a = bf16(S·s), c = bf16(M·m), c' = fp32(c − 128a),
  w = fp32((128+q)·a + c'), then the HW quantize to MXINT8 per 32 k.
- Sizes in `config.toml`: K_PAD 512, X_K 4096, X_ROWS 128. A K above X_K is refused.

## Files
- `iron/dqmm_mx_design.py` design + params header. `host/dqmm_mxint8_seq.hpp` runtime sequence. `host/test_dqmm_mxint8.cpp` test.
- `kernel/dqmm_mx.cc` core loop, `chunk_scales` (C), GLU epilogue.
- `kernel/asm/gen_leaf33_asm.py` -> `mx_leaf.s`: MX MMAC leaf, 288 cyc per 64x64x256 tile (HW, bench).
- `kernel/asm/gen_cvt_asm.py` -> `mx_cvt.s`: Q4_K -> MXINT8 convert, II 15, 1252 cyc per chunk (C version: 3070-3500).
  It sets crunpacksize 0 and crf2bconvebs 2. Pointers a2 + 7 and c2 + 6 match its address schedule.
- Largest PM image 11560 B (4568 B free of 16128).

## Results (HW 2026-11-25, `--calls 20`, min of 3 alternating runs, µs). bf16 = dqmm_img.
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
- `--set img` runs the 17 cases of `dqmm/host/test_dqmm_img.cpp`. On that set each case is MX <= bf16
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
