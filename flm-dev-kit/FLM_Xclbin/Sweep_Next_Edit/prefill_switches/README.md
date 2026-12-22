<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Sweep_Next_Edit/prefill_switches

The prefill kernels of sweep-next-edit:1.5b and the control-packet switches between them
(`FLM_DLL/detail/sweep_next_edit_npu`, `sweep_next_edit_prefill.hpp` and `sweep_next_edit_launch.hpp`).

The prefill's projections and MLP run on the bfp16 GEMM (`MiniCPM_V_BF16/bfp16_mm`), its attention on
`generic_prefill_attention/attention_DH_128_GQA_1_3`. As two xclbins they need two hardware contexts and a context
switch of about 2.4 ms each time a layer moves between them (two per layer). With aie2p-launchlib the two kernels
are apps of one package, and the array switches between them with control packets inside the GEMM's hardware
context.

`make bitstream` runs `build.sh build/xclbins`, which builds:
- `mm_bfp16.xclbin`: `MiniCPM_V_BF16/bfp16_mm`. Its RTPs must all sit at 58112, the address
  `sweep_next_edit_mm_bfp16.hpp` writes; the build checks this and writes them to `rtp_addresses.txt`.
- `attn.xclbin`: `generic_prefill_attention/attention_DH_128_GQA_1_3`. Its L_begin / L_end / window_size RTPs must sit
  at 15360 / 25088 / 36992 (59392 / 12416 / 45184 for the 0.5B's d64 attention), the addresses
  `sweep_next_edit_prefill.hpp` (`sne_mha`) writes; the build stops if they moved.
- `sne_prefill.switches`: `cold_mm`, `mm_then_attn` and `attn_then_mm` of those two builds, packed by
  `LiquidAI/d1o_switches/switch_files.cpp`.

`../prefill_switches_0_5b` runs the same `build.sh` with `Sweep_Next_Edit/prefill_attention_d64` for sweep-next-edit:0.5b.

Kernel builds are not byte-reproducible, so the engine's `mm_bfp16.xclbin` and `attn.xclbin` must be the ones built
here, next to the switches. `kernel_assignment.json` takes all three from this unit into `Sweep-Next-Edit-1.5B-NPU2`.

The engine uses the switches when they are there:
- `SNE_PREFILL_NO_SWITCH=1` turns them off (the attention then gets its own hardware context);
- `SNE_PREFILL_SWITCH_DIR=<dir>` loads the switches from another folder (rig);
- a missing or damaged package, or preemption, also leaves them off.

The engine runs the switches under the system-wide NPU array lock that the d1, d3, Qwen3.5, Inkling2 and qwen4
vision engines also use.

Not covered: HRX (the engine falls back to one context per kernel).
