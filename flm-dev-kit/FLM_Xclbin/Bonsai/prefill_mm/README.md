<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Bonsai prefill_mm

Prefill matmul for Bonsai-8B: `y[rows][Dout] = x[rows][Din] W^T`, W in the model's 1-bit layout
(32 x 256 blocks of 1152 B, band pairs interleaved per column block), read in place.
Copied from `dequant_mm_bfp16_rtm2_glu_512x512x512` (32 cores, runtime row count, fused SwiGLU).

- The cores expand the sign bits to exact +-1 bfp16 tiles (`kernel/q1_core.h`) and multiply them with
  host-packed bfp16 x (`host/pack_x.hpp`, round to nearest even, the core's own conversion rule).
- Each 128-column group's sum is scaled by its fp16 `d` in fp32 (three bf16 limbs of the sum times
  `d = hi + lo`, `kernel/dequant_mm_bfp16.h`). `-DQ1_SCALE_MACS=3` drops the `lo` terms: only for
  models whose scales are all bf16 numbers (Bonsai-8B's are).
- Default build (`Q1_W7=1`): the split build with one tile per block; each `d` is rounded to 7 significant
  bits (to nearest, ties to even), so it is not exact. Prefill only. Same host interface. Its own core layout:
  an x buffer holds both 128 k chunks of a 16-row group, so the accumulators stay in registers over 256 k.
- `make bitstream Q1_W7=0` (in a clean tree): no scale pass; each `+-d` is split into two exact bfp16 tiles
  (7-bit and 1-bit mantissas, `kernel/q1_split.h`). Also bf16 scales only. Same host interface. `make
  bitstream Q1_SPLIT=0` (in a clean tree) builds the scale-pass version described above.

## Build

```
source <FLM_Xclbin>/setup.sh        # Peano, see the Bonsai brief for the environment
make bitstream                      # build/xclbins/dequant_mm.xclbin; runs check_rtp.py and check_memtile_bds.py
tools/build.sh                      # tools/q1_test (accuracy against fp64 references, timing)
```

## Host interface (`host/seq_gen.hpp`)

`gen_dequant_mm_rtm(seq, rows, Din, Dout, weight_offset, out_offset, act, row_base, glu_piece)`;
buffers: arg 0 = y (bf16), 1 = x (packed bfp16), 2 = weights.

- `Din % 512 == 0`, `Dout % 512 == 0`; act 0 plain, 1 silu, 2 gelu, 3 SwiGLU (`y = silu(gate) * up`,
  `Dout / 2` wide; up / gate rows interleaved in pieces of `glu_piece` rows, gathered by the shim DMA).
- `rtm_pick_geometry(rows)` gives m (rows per core row) and `covered` rows; x is packed with
  `pack_x::pack(dst, x, covered, Din, ld, m)` and x / y must span `covered` rows.
