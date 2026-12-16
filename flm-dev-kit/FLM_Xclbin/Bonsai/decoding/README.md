<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Bonsai-8B decode layer

Copy of `FLM_Xclbin/Hy_MT2_1.8B/decoding` with a 1-bit (GGUF Q1_0) weight type for the
projection cores (`kernels/q1_core.h`, block `q10_block_t` in `kernels/model_spec.h`).
Models: `BONSAI_8B` (Q1_0) and `BONSAI_8B_Q4K` (same shape, Q4_K weights, baseline).
Shape: 32 Q / 8 KV heads, `ATTN_IMPL_2x4x1` (two KV heads per attention CU), vocab 151,669
(lm_head 155,648 rows). K/V: `KV=bfp16` reads finished 16-key chunks as host-packed bfp16 and
the newest chunk as bf16; `KV=bf16` reads every chunk as bf16 (reference build, same outputs).
The attention, glu, rope and rms_residual cores round every conversion to nearest even
(`conv_even`); the LUT index steps keep floor. The host K/V packer
(`FLM_DLL/detail/bonsai_npu/bonsai_bfp16.hpp`) rounds the same way, byte for byte.

## Build

```bash
export MLIR_AIE_DIR=/path/to/mlir-aie
export PEANO_INSTALL_DIR=$MLIR_AIE_DIR/ironenv/lib/python3.12/site-packages/llvm-aie
source ../../setup.sh
make bitstream MODEL_TYPE=BONSAI_8B            # build/BONSAI_8B/xclbins/layer.xclbin
make bitstream MODEL_TYPE=BONSAI_8B STUB=proj  # projection math stubbed out
make bitstream MODEL_TYPE=BONSAI_8B PROBE=rawx # lm_head mode skips the final norm (accuracy check)
make bitstream MODEL_TYPE=BONSAI_8B PROBE=x3   # weight math run 3 times (timing only)
make bitstream MODEL_TYPE=BONSAI_8B Q1_XW=4    # 4 blocks per weight buffer (default 1)
make bitstream MODEL_TYPE=BONSAI_8B KV=bf16     # build/BONSAI_8B_kvbf16: plain bf16 K/V
make bitstream MODEL_TYPE=BONSAI_8B ATTN_ROUND=floor # attention cores keep the floor default (comparison only)
make bitstream MODEL_TYPE=BONSAI_8B ELEM_FLOOR="glu rope rms" # these cores keep floor (comparison only)
make host                                      # bench_decode.exe
```

## Run

```bash
./bench_decode.exe --xclbin build/BONSAI_8B/xclbins/layer.xclbin --quant q1
./bench_decode.exe --xclbin build/BONSAI_8B_probe_rawx/xclbins/layer.xclbin --quant q1 --check-q1 2
./bench_decode.exe --xclbin build/BONSAI_8B_Q4K/xclbins/layer.xclbin --quant q4k
./bench_decode.exe --xclbin build/BONSAI_8B/xclbins/layer.xclbin --check-layer --ctx 0,17,2048 --dump out.bin
./bench_decode.exe --xclbin build/BONSAI_8B/xclbins/layer.xclbin --ctx 8192,32768 --share-kv
```

`--xw` must match the `Q1_XW` the xclbin was built with, `--kv` its `KV`. `--check-layer` runs one
layer with random 1-bit weights and a random K/V cache against a CPU reference
(`host/layer_check.hpp`); `--dump` (also with `--check-q1`) writes the NPU outputs for a byte compare
of two builds. `--check-q1 N --zero-from 151669` gives the lm_head pad rows scale 0 (their logits must be 0).
`--check-layer --lm-first` puts an lm_head run before every layer run (lock state after a token).
