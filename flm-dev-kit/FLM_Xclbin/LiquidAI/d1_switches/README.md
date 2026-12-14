<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# d1_switches

Control-packet switches for the d1 prompt pass (`d1-omni:2b`). Every full-attention and sliding-window layer moves
from the acc16 matmul to the attention and back. Without the switches, each move is a hardware-context switch of
about 2.7 ms. With them, the attention runs as a guest in the matmul's context and each move costs about 0.1 ms.

`make bitstream` builds `build/xclbins/d1.switches` and `d1_switches_base.xclbin`. `build.sh` builds:
- `mm`: `dequant_mm_bfp16_acc16_512x1024` with `MODEL_TYPE=TEXT_W16`;
- `attn`: `LiquidAI/d1_set_attention`.

The engine (`FLM_DLL/detail/lfm3_npu/d1_launch.hpp`) loads `d1.switches` from the model's xclbin folder:
- `mm.xclbin` must be the same matmul build;
- `D1_NO_SWITCH=1` turns the switches off;
- `D1_SWITCH_DIR` overrides the folder.

The engine runs the switches under the system-wide NPU array lock that the d3 and Qwen3.5 engines also use.
