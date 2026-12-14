<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# gemm_bf16

`../../bfp16_gemm` (R2T2's `audio_gemm.xclbin`) with bf16 activations:
`Y[M, N] = act(X[M, K] W[N, K]^T + b)`, X and Y bf16 row-major, W packed to bfp16 once at load as for bfp16_gemm (same
layout, same packer). The host no longer packs X: the cores convert it. Two more features:

* **exact_a** (RTP [3]): each core also multiplies the rest of X (`x - bfp16(x)`, itself in bfp16) into the same fp32
  accumulators, so X keeps its bf16 precision. There are no extra rows, no extra traffic and no combining on the host.
* **idle columns** (RTP [4]): array columns past N in the last 1024-wide block only drain their x strips. The host sends
  them no weights and takes no y from them, so y can be dense (`ldy = N`) and the padding of N to 1024 costs neither
  weight reads nor y writes.

| file | |
|---|---|
| `iron/gemm_bf16_aie.py`, `iron/gemm_tile.py` | the dataflow: bfp16_gemm's with 4 KB bf16 x strips, re-tiled by the core's S2MM descriptor |
| `kernel/gemm.h` | the conversions (`convert_strip`, `convert_strip_exact`) and bfp16_gemm's MAC loop |
| `host/seq_gen.hpp` | the run-time sequence (`gemm_bf16::call_t`, `gen_gemm`); an engine includes it |
| `host/engine_path.hpp` | the current path, as the engine runs it: host pack, unpack, exact_a as more rows |
| `host/host.cpp` | the test (`run.exe`) |

## Dataflow changes

* **x**: shim r sends core row r, per round and 128-k chunk, its 64 rows as bf16 (256 B per row; row pitch `ldx`).
  Each core's S2MM descriptor writes a 16-row strip as `[16 k tiles][16 rows][8 k]`, so 64 consecutive bf16 values are
  one row-major 8 x 8 tile. The core converts the strip once (`to_v64bfp16ebs8`, 32 conversions, ~40 cycles) into
  `xc`, frees the strip for the next DMA, and its 8 MAC passes read `xc`.
* **exact_a**: per tile, the rest `x - bfp16(x)` is one `msc` against the identity (exact in fp32), then rounded to
  bfp16 over the strip's own buffer (~450 cycles per strip). A second MAC pass reads it. The strip stays held until the
  MACs are done.
* **core memory**: acc 2048 (32 KB), x 34816 / 38912 (4 KB each), w 43008 / 52352, xc 61696 (2304 B), RTP 64000. The
  stack frame is 1664 B of the 2048 reserved.
* Weights, y and the memtile weight path (panel / hybrid / stream) are bfp16_gemm's.

## Constraints

* `K % 128 == 0` (`K % 512` when the weights stream, as in bfp16_gemm); `N % 128 == 0`; `ldx`, `ldy` even and
  `<= 8192`.
* A call reads 256 R rows of x from `x_elems` and writes 256 R rows of y. Rows past M can hold anything: a row of y
  depends only on its own row of x. At most 31 rounds per call, `KC R <= 256` when streaming.

## Rounding

The cores' bf16 → bfp16 conversion (conv_even) differs from `pack_bfp16.hpp`'s `encode_block` in one case. When the
largest value of a block of 8 rounds up to a mantissa of 128 (mantissa bits 0x7F at the block's exponent), the core
moves to the next exponent and rounds all 8 values at that coarser step. `encode_block` instead saturates that value at
127 and keeps the exponent. `engine_path.hpp`'s `encode_block_hw` reproduces the cores. Checked:

* with W = I (`--diag 1`), the y returned for 730 k random x values matches `encode_block_hw` exactly;
* on x packed with `encode_block_hw`, `audio_gemm.xclbin` and gemm_bf16 agree bit for bit in every case below.

Against the engine's own packing, 2-16 % of the y values differ (30 % for `down` at n = 1), each by about one bf16
step. Both are equally far from bf16 X times the packed W (rel L2 4.5e-3 for both).

## Test

```
make bitstream                               # -> build/xclbins/gemm_bf16.xclbin (see ../README.md)
make host CXX="g++ -include climits" XRT_ROOT=/usr
./run.exe [--shapes gu,down] [--M 1,438,512] [--big 1] [--exact 1] [--iters 10]
```

The Cohere encoder's 8 products at n = 1, 438, 512, and at 4380 rows (17500 for `sub_pw`: 3 calls; `sub_out` streams
its weights: 3 calls of 8 rounds). X has mixed magnitudes (2^-8 .. 2^3) and a few rows with ±800 channels. Ryzen AI 7
PRO 350, load average ~14 from other jobs, medians of 10. NPU ms per product: engine path (audio_gemm.xclbin, x packed
on the host) → gemm_bf16. Host ms: the engine's pack → fp32-to-bf16 conversion.

| product | K → N | NPU n=438 | NPU n=4380 | host n=438 | exact_a rel L2, gemm_bf16 / engine | exact_a NPU n=438 | exact_a NPU n=4380 |
|---|---|---|---|---|---|---|---|
| sub_pw | 256 → 256 | 0.22 → 0.21 | 1.67 → 1.74 (17500) | 0.02 → 0.01 | 2.1e-4 / 2.7e-3 | 0.26 → 0.26 | 3.18 → 2.28 |
| sub_out | 4096 → 768 | 0.45 → 0.47 | 3.39 → 3.50 | 0.22 → 0.10 | 3.5e-4 / 2.6e-3 | 0.73 → 0.79 | 6.31 → 6.01 |
| gu | 768 → 4608 | 0.60 → 0.58 | 3.15 → 4.16 | 0.05 → 0.03 | 2.6e-4 / 2.7e-3 | 0.91 → 0.86 | 6.38 → 5.76 |
| down | 2304 → 768 | 0.41 → 0.43 | 1.79 → 1.91 | 0.15 → 0.05 | 2.6e-4 / 2.8e-3 | 0.89 → 0.66 | 3.62 → 3.33 |
| qkv | 768 → 2304 | 0.39 → 0.42 | 2.03 → 2.71 | 0.04 → 0.02 | 2.9e-4 / 2.7e-3 | 0.61 → 0.55 | 4.10 → 3.74 |
| o | 768 → 768 | 0.36 → 0.26 | 0.83 → 0.89 | 0.06 → 0.02 | 2.7e-4 / 2.7e-3 | 0.34 → 0.35 | 1.82 → 1.41 |
| pw1 | 768 → 1536 | 0.42 → 0.35 | 1.44 → 1.46 | 0.06 → 0.02 | 2.6e-4 / 2.7e-3 | 1.00 → 0.44 | 2.80 → 2.44 |
| pw2 | 768 → 768 | 0.26 → 0.26 | 0.80 → 0.85 | 0.04 → 0.02 | 3.2e-4 / 2.7e-3 | 0.33 → 0.31 | 1.57 → 1.32 |

* **plain**: with up to 2 rounds, the NPU time is the same. bf16 x is 1.8x the bytes of bfp16 x, and the idle columns
  win that back. With many rounds, x dominates where it is re-read per 1024-wide block (gu x5, qkv x3: +30 %).
* **exact_a**: 10x more accurate than the engine's exact_a (74 % → 97 % of y bit-exact against bf16 X times W). From
  n = 438 on it is as fast or faster (n = 4380: 5-28 % faster). Its extra cost is core time (2x MACs, the rest's
  conversion, the strip held through both passes), not traffic: +20-70 % over plain gemm_bf16. At n = 1 it is slower
  than the engine's (0.3-0.5 vs 0.2-0.35 ms), because a whole 256-row round's MACs double.
* **host**: the pack becomes a conversion (0.02-0.1 ms per product); the x sync doubles (0.01-0.07 ms). The bf16 → fp32
  unpack is the engine's to drop (y is already bf16); with dense y it is a plain conversion.
* act (GELU on the cores) is bfp16_gemm's epilogue, unchanged, and not exercised: the engine applies its erf GELU on the
  host.

## In the engine

`cohere_asr_gemm_npu` built with `bf16_x` runs the encoder's products on gemm_bf16 (the tests: `COHERE_GEMM_BF16=1` with
`COHERE_GEMM_XCLBIN` pointing at gemm_bf16.xclbin): `npu/cohere_asr_gemm_bf16_seq.hpp` is a copy of `host/seq_gen.hpp`,
and `run_bf16` converts A's rows to bf16 in the X BO, makes one call per up to 31 rounds and widens the dense y to fp32.
exact_a goes to the cores; exact_w keeps the engine's extra N columns. Without `bf16_x`, nothing changes.

Measured during development, before the encoder moved into one hardware context (load average 17-37 from other jobs, so
the spread is wide). The engine path is audio_gemm.xclbin with host packing:

| | engine | gemm_bf16 | gemm_bf16, exact_a |
|---|---|---|---|
| encoder_test fl35 (one 35 s chunk), encode ms | 284-339 (median 320) | 249-292 (median 253) | 275 |
| host ms of the products per 35 s chunk (cvt, pack, zero, syncs, unpack) | 94 | 52 | |
| FLEURS fr, 528 s, 17 chunks: encoder s | 3.95-5.27 (median 4.4, 6 runs) | 3.14-4.56 (median 3.4, 5 runs) | 2.95-5.06 (median 3.2, 4 runs) |
| FLEURS total s (the decoder, 9-13 s, varies with the load) | 14.7-16.8 | 13.0-16.1 | 12.3-18.4 |
| FLEURS WER (1367 words) | 4.9 % (46 sub, 16 del, 5 ins) | 5.0 % (47, 16, 5) | 5.0 % (48, 16, 5) |
| fl35 blocks 19..23 from golden 19, rel | 0.00773 | 0.00774 | 0.00458 |

* The encoder is about 20 % faster, roughly 50 ms per 35 s chunk. At the unloaded figures (12.7 s total, encoder 3.2 s),
  that makes the encoder about 2.5 s and the total about 12.0 s.
* exact_a costs no more than plain gemm_bf16 within this noise, and is faster than the engine's plain path. With
  gemm_bf16 it can be on by default. The engine's exact_a runs at 4.2-4.8 s, WER 5.1 %.
* WER: plain gemm_bf16 changes one word ("résistez" → "résister"). The 1-2 word differences are rounding noise.
* exact_w as well (`COHERE_ASR_EXACT_W=1`) brings the fl35 encoder output to cos 0.9994 against the golden (plain:
  0.990), at 458 ms per chunk.
* What remains on the host is the widening of y to fp32 (33-55 ms per chunk, gu half of it): the engine's interface
  takes fp32. Reading bf16 in the row operations would remove it.
