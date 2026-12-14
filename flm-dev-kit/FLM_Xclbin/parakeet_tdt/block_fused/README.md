<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# block_fused

The Parakeet-TDT encoder blocks (FastConformer, d 1024, FFN 4096, 8 heads) on the array, two runs per block, with
the block's activations kept in the memtiles inside a run. The engine (`FLM_DLL/detail/parakeet_tdt_npu/npu/`) runs
it for chunks of up to 384 frames (30 s); the rel_pos attention core, the subsampling and the joint projection stay on
the host.

| run | passes |
|---|---|
| A | LN ff1, ff1 up + SiLU, ff1 down, residual 0.5 + LN att, qkv (read back as bf16) |
| host | rel_pos attention in fp32 on q, k, v |
| B | o, residual + LN conv, pw1, GLU + depthwise conv + BN + SiLU, pw2, residual + LN ff2, ff2 up + SiLU, ff2 down, residual 0.5 + LN out (read back as bf16) |

| file | |
|---|---|
| `iron/block_fused_aie.py` | the design: routes and pinned core buffers only; every memtile descriptor, lock and start queue is the host's |
| `kernel/gemm.h`, `kernel/gemm.cc` | the product loop (bfp16 x and w, fp32 accumulators, bf16 / bfp16 / SiLU epilogues) and the mode switch |
| `kernel/glue.h`, `kernel/silu.h` | the glue passes: mode 16 (residual + LayerNorm), mode 17 (GLU + conv + BN + SiLU) |
| `host/seq_gen.hpp`, `host/glue_seq.hpp` | the run-time sequence (memtile layouts, descriptor and lock writes); the engine has a copy in `npu/parakeet_tdt_npu_seq.hpp` |
| `host/pack_w.hpp` | weight packing to the core's bfp16 layout |
| `host/block_test.cpp`, `host/glue_test.hpp` | the test (`run.exe`): products, glue passes, whole blocks and a 24-block chain against fp32 goldens, timing |
| `check_memtile_bds.py` | post-build check: the design wrote no memtile descriptor and pushed no memtile start queue |

## Data flow

* Core (2 + r, c) owns row group r (S strips of 16 rows, S <= 6, so T <= 384) and 64 columns of every 512-column block.
* Weights: shim c, two channels (even / odd 128-k chunks) -> memtile c ring -> the 4 cores of column c.
* x: memtile 2r -> the 8 cores of core row r. y: core -> memtile 2r + c / 4, in place of the next product's x.
* Glue inputs (slabs `[r 4][16 rows][64]` bf16 in DDR) come over the weight stream; their outputs leave over y.
* Core memory: w 4096 / 16384 (9216 B each), x 32768 / 59648 (2304 B), acc 35072 (24 KB, y written in place),
  scratch 61952, glue scratch 13312 / 25600, RTP 64000 (two slots of 8 words; call n reads slot n % 2).

## Run arguments

0 out (read-back + fence words), 1 in (bfp16 x for run B), 2 weights of one layer, 3 glue slabs, 4 LN / conv
parameters of one layer. One instruction sequence per run kind serves all 24 layers (2 and 4 are sub-buffers).
Run B depends on T (the conv zeroes rows >= T), run A only on S.

## Build and test

Peano only:

    make bitstream MODEL_TYPE=g1    # build/g1/xclbins/block_fused.xclbin
    make host                       # run.exe
    ./run.exe --model <package> [--inputs <dir> --goldens <dir>] [--layers 0,11,23] [--iters 10]
    ./run.exe glue --mode ln | conv | lnprod | block | blocksyn | chain | time ...
