<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen3_5/prefill_switches_acc16s

The Qwen3.5 prefill switches of `../prefill_switches` built against the `SHARE` build of
`dequant_mm_bfp16_acc16_512x1024` (the 4 cores of a column split n and share their dequantized Q4_K blocks):
`make bitstream` runs `../prefill_switches/build.sh build/xclbins share` and writes
`build/xclbins/qwen3_5_acc16s.switches` and `qwen3_5_acc16s_switches_base.xclbin`.

The engine (`qwen3_5vl_prefill.hpp`) takes `mm_acc16s.xclbin` (the unit's `MODEL_TYPE=SHARE` build) with these
switches when the model's xclbin folder has both, ahead of `mm_acc16.xclbin` + `qwen3_5_acc16.switches`;
`QWEN35_NO_MM_SHARE=1` keeps the latter. Everything else is as in `../prefill_switches_acc16/README.md`.
