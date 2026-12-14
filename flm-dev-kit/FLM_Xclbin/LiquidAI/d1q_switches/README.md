<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# d1q_switches

Control-packet switches for the d1 prompt pass on the LFM2 backbone (`d1:3b`). Every layer moves between the Q4_K
matmul and, for the tensors the package keeps in 8 bits, the bfp16-tile matmul; every attention layer moves to the
tree-mask attention and back. Without the switches each move is a hardware-context switch; with them, mm16 and the
attention run as guests in the Q4_K matmul's context.

`make bitstream` builds `build/xclbins/`: `d1q.switches` and the three apps as xclbins, `mmq.xclbin`, `mm16.xclbin` and
`attn.xclbin` (the package folder takes all four from this unit, so the partition always matches). `build.sh` builds:
- `mmq`: `dequant_mm_bfp16_acc16_512x1024` with `MODEL_TYPE=TEXT`;
- `mm16`: the same unit with `MODEL_TYPE=TEXT_W16`;
- `attn`: `LiquidAI/d1_set_attention`.

The engine (`FLM_DLL/detail/lfm3_npu/d1_lfm2.cpp`) loads `d1q.switches` from the model's xclbin folder:
- `mmq.xclbin` must have the same partition as the build the switches were made against;
- `D1_NO_SWITCH=1` turns the switches off;
- `D1_SWITCH_DIR` overrides the folder.

The engine runs the switches under the system-wide NPU array lock that the d3 and Qwen3.5 engines also use.
