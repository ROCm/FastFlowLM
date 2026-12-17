<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen4/vision_switches

The vision tower kernels of qwen4:35b-a3b and the control-packet switches between them (`FLM_DLL/detail/qwen4_moe_npu`,
`qwen4_moe_image.cpp` and `qwen4_moe_vision_launch.hpp`).

The tower's projections and MLP run on the bfp16 GEMM (`bfp16_gemm` with `GLU=1 GELUX=1`), its attention on
`Qwen4/vision_attention`. As two xclbins they need two hardware contexts and a context switch of a few ms each time a
block moves between them. With aie2p-launchlib the two kernels are apps of one package, and the array switches between
them with control packets inside the GEMM's hardware context.

`make bitstream` runs `build.sh build/xclbins`, which builds:
- `vision_gemm.xclbin`: `bfp16_gemm` with `GLU=1 GELUX=1`. Its RTPs must all sit at 60160, the address
  `qwen4_moe_vision_gemm_seq.hpp` writes; the build checks this and writes them to `rtp_addresses.txt`.
- `vision_attn2.xclbin`: `Qwen4/vision_attention`.
- `q4m_vis.switches`: `cold_mm`, `mm_then_attn` and `attn_then_mm` of those two builds, packed by
  `LiquidAI/d1o_switches/switch_files.cpp`.

Kernel builds are not byte-reproducible, so the engine's `vision_gemm.xclbin` and `vision_attn2.xclbin` must be the ones
built here, next to the switches. `kernel_assignment.json` takes all three from this unit into `Qwen4-35B-A3B-NPU2`.

The engine uses them when they are there:
- without `vision_attn2.xclbin`, or with `Q4M_VIS_VA2=0`, the attention runs on `vision_attn.xclbin`;
- without `vision_gemm.xclbin`, or with `Q4M_VIS_VG=0`, the GEMMs run on `vision_mm.xclbin`;
- `Q4M_VIS_NO_SWITCH=1` turns the switches off (the attention then gets its own hardware context);
- `Q4M_VIS_SWITCH_DIR=<dir>` loads the switches from another folder (rig);
- a missing or damaged package, or preemption, also leaves them off.

The engine runs the switches under the system-wide NPU array lock that the d1, d3, Qwen3.5 and Inkling2 engines also
use.

Not covered: HRX (the engine falls back to one context per kernel).
