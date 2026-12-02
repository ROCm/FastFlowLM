<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen3_5/vision_switches_acc16

The Qwen3.5-4B vision encoder switches of `../vision_switches` built against the matmul of
`dequant_mm_bfp16_acc16_512x1024` (MODEL_TYPE `VISION`) instead of `MM/host7_mt_variant_bias`:
`make bitstream` runs `../vision_switches/build.sh build/xclbins acc16` and writes
`build/xclbins/qwen3_5_vision_acc16.switches` (and `qwen3_5_vision_acc16_switches_base.xclbin`, which nothing ships).

`kernel_assignment.json` places it in the `Qwen3.5-4B-NPU2` folder next to `vision_mm_acc16.xclbin`. When the vision
encoder runs its linears on `vision_mm_acc16.xclbin` (`qwen3_5vl_image.cpp`, off with `QWEN35_VIS_NO_BF16ACC=1`) it
loads these switches instead of `qwen3_5_vision.switches`; the attention app is the same as there. Everything else
(when the switches are used, sharing the NPU) is as in `../vision_switches/README.md`.
