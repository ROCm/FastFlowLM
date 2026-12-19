<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen3_5/verify_switches_9b

The DFlash2 verify switches of `../verify_switches` for Qwen3.5-9B: `make bitstream` runs
`VERIFY_MODEL=9b ../verify_switches/build.sh build/xclbins` and writes `build/xclbins/qwen3_5_verify.switches` and
`build/xclbins/verify.xclbin`. The apps are the 4B set's units built for the 9B: the 8-row Gated DeltaNet and gated
attention layers with MODEL_TYPE `QWEN3_5_9B` (the 4B's head shapes, hidden size 4096, FFN 12288), the 8-row lm_head
with `QWEN3_5_9B_Q4K` (x split over the two cores of each column pair, `LMH_XSPLIT`), and the drafter overlay with
attention head dim 128.

`kernel_assignment.json` places both files in the `Qwen3.5-9B-NPU2` folder, which `qwen3.5-dflash2:9b` uses. As for
the 4B, the build fails if the attention RTP buffers are not at the addresses the engine writes.
