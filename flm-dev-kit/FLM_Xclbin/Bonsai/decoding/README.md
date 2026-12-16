<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Bonsai-8B decode layer (1-bit probe)

Copy of `FLM_Xclbin/Hy_MT2_1.8B/decoding` with a 1-bit (GGUF Q1_0) weight type for the
projection cores (`kernels/q1_core.h`, block `q10_block_t` in `kernels/model_spec.h`).
Models: `BONSAI_8B` (Q1_0) and `BONSAI_8B_Q4K` (same shape, Q4_K weights, baseline).
The shape uses 4 KV heads with `ATTN_IMPL_1x8x1` (the copied attention only builds 1x8x1).

## Build

```bash
export MLIR_AIE_DIR=/path/to/mlir-aie
export PEANO_INSTALL_DIR=$MLIR_AIE_DIR/ironenv/lib/python3.12/site-packages/llvm-aie
source ../../setup.sh
make bitstream MODEL_TYPE=BONSAI_8B            # build/BONSAI_8B/xclbins/layer.xclbin
make bitstream MODEL_TYPE=BONSAI_8B STUB=proj  # projection math stubbed out
make bitstream MODEL_TYPE=BONSAI_8B PROBE=rawx # lm_head mode skips the final norm (accuracy check)
make bitstream MODEL_TYPE=BONSAI_8B PROBE=x3   # weight math run 3 times (timing only)
make bitstream MODEL_TYPE=BONSAI_8B Q1_XW=1    # blocks per weight buffer (default 4)
make host                                      # bench_decode.exe
```

## Run

```bash
./bench_decode.exe --xclbin build/BONSAI_8B/xclbins/layer.xclbin --quant q1 --xw 4
./bench_decode.exe --xclbin build/BONSAI_8B_probe_rawx/xclbins/layer.xclbin --quant q1 --xw 4 --check-q1 2
./bench_decode.exe --xclbin build/BONSAI_8B_Q4K/xclbins/layer.xclbin --quant q4k
```

`--xw` must match the `Q1_XW` the xclbin was built with.
