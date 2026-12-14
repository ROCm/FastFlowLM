<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->

# LFM3-1.7B eight-row verification

`make bitstream` builds `build/LFM3_1_7B/xclbins/verify.xclbin` with Peano.
The build checks the exported addresses against `rtp_expected/verify_LFM3_1_7B.txt`.
`make host` builds the LFM3 engine harness using the dev-kit engine dependencies.

For local runs, put `verify.xclbin`, `lm_head_8.xclbin` and the base LFM3 xclbins
under `<xclbin-root>/xclbins/LFM3-1.7B-NPU2/`. Add `dspark.xclbin` to use the
NPU drafter. The harness takes a base model package in `--pkg`, a DSpark package
in `--draft`, and whitespace-delimited token IDs in `--ids-file` and `--teacher`.

- Run with `--npu --xclbin-root DIR --teacher IDS --logits-trace FILE` for the
  one-row oracle. Repeat with `FLM_DSPARK_VERIFY=8` for the eight-row overlay.
  The trace is float32 in `[token][vocab]` order. Set `LFM3_DECODE_DUMP_DIR` to an
  empty directory to capture each layer's BF16 residuals in `[token][hidden]` order.
- Set `FLM_DSPARK_PROFILE=1` to report chain timing without the output head.
  Leave the layer dumps off for timing runs.
- With the overlay enabled, use `--teacher IDS --hammer8 20000` to replay a
  convolution, full attention and sliding-window attention layer from the same
  prefilled context. The harness compares each residual with its first result.
- Use `--greedy 24 --ckpt-test` and `--greedy 24 --state-test` with the overlay
  enabled to exercise partial acceptance and state restoration.

The overlay runs 32 native-BF16 Q4_0 projection cores across all 8 NPU columns
(4 cores per column) and reads the base layer projection BOs directly in place
(`vblocks=2` layout). The engine pairs the 8-row NPU projections with exact
AVX-512 host norms, 7-tap convolution, LUT SwiGLU, and FP32-softmax gated
attention; candidate convolution rows and KV rows become visible to future decode
only when the engine commits the accepted prefix.
