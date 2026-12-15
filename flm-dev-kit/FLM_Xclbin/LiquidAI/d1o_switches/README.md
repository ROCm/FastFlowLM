<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# d1o_switches

The kernels of `d1-omni:600m` and the control-packet switches between them. The engine
(`FLM_DLL/detail/d1o_npu/`) runs every product on the bfp16 GEMM and every attention layer on the whole-array
attention. Without the switches, each move between the two is a hardware-context switch of about 2.3 ms (16 per 2K
pass). With them, the attention runs as a guest in the GEMM's context and each move costs about 0.1 ms.

`make bitstream` runs `build.sh build/xclbins`, which builds:
- `gemm.xclbin`: `bfp16_gemm` with `GLU=1` (its RTPs must all sit at 60160, the address `d1o_gemm_seq.hpp` writes; the build
  checks it and writes them to `rtp_addresses.txt`);
- `attn.xclbin`: `VisionAttention/hostAttention_whoel_array` (head dim 64, 16 heads) with `ATTN_EXP2_MCORR` and
  `ATTN_ROUND_EVEN` defined and the online softmax of `d1o_softmax.h` (log2 units, a pipelined P loop), all in this
  build's copy of the unit only (`attn_prep.py`);
- `d1o.switches`: the `mm -> attn` and `attn -> mm` switches of those two builds, packed.

Kernel builds are not byte-reproducible, so the engine's `gemm.xclbin` and `attn.xclbin` must be the ones built
here, next to the switches; `kernel_assignment.json` takes all three from this unit.

The engine (`d1o_launch.hpp`) loads `d1o.switches` from the model's xclbin folder:
- `D1O_NO_SWITCH=1` turns the switches off (the attention then gets its own hardware context);
- `D1O_SWITCH_DIR` overrides the folder;
- a missing or damaged package, preemption, or an HRX build also leave them off.

The engine runs the switches under the system-wide NPU array lock that the d1, d3, Qwen3.5 and Inkling2 engines also
use.
