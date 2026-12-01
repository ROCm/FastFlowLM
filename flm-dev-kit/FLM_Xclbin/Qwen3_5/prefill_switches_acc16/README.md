<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen3_5/prefill_switches_acc16

The Qwen3.5 prefill switches of `../prefill_switches` built against the matmul of
`dequant_mm_bfp16_acc16_512x1024` (MODEL_TYPE `TEXT`) instead of `dequant_mm_bfp16_rtm2_glu_512x512x512`:
`make bitstream` runs `../prefill_switches/build.sh build/xclbins acc16` and writes
`build/xclbins/qwen3_5_acc16.switches` (and `qwen3_5_acc16_switches_base.xclbin`, which nothing ships).

`kernel_assignment.json` places it in the `Qwen3.5-4B-NPU2` folder next to `mm_acc16.xclbin`. When the engine runs
its prompt matmuls on `mm_acc16.xclbin` (`qwen3_5vl_prefill.hpp`, off with `QWEN35_NO_BF16ACC=1`) it loads these
switches instead of `qwen3_5.switches`; conv1d, the delta net and attention are the same apps as there. Everything
else (when the switches are used, `QWEN35_NO_SWITCH`, `QWEN35_GDN_RECURRENT`, sharing the NPU) is as in
`../prefill_switches/README.md`.
