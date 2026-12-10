<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->

# Whisper-medium LM head

Copy of `../whisper_lm_head_npu_bin` (Whisper-V3-Turbo) with the hidden size K set to 1024 for
`whisper:medium` (`MODEL_TYPE=WHISPER_MEDIUM`, the Makefile default). Turbo keeps its own unit, so a
change here never rebuilds turbo's kernel. Build: `make bitstream` -> `build/WHISPER_MEDIUM/xclbins/qmm.xclbin`,
loaded by the engine as `whisper_head.xclbin`.
