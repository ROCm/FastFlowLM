<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# MuseGlimmer/vision_switches

The control-packet switches of the Muse-Glimmer-1.5 vision tower (`FLM_DLL/detail/muse_glimmer_npu`,
`muse_glimmer_vision_npu.cpp` and `muse_glimmer_vision_launch.hpp`).

The tower's linears run on `vision_mm_acc16.xclbin` (`dequant_mm_bfp16_acc16_512x1024`, `MODEL_TYPE` `VISION`), its
attention on `vision_attn.xclbin` (`VisionAttention/hostAttention_whoel_array`, `MODEL_TYPE`
`MUSE_GLIMMER-VISION-ATTENTION`, head dim 96). As two xclbins they need two hardware contexts, and each of the 50
layers switches twice (mm → attention → mm), about 2.7 ms per switch: about 270 ms per image. With aie2p-launchlib the
two kernels are apps of one package and the array switches between them with control packets inside the vision mm
hardware context (about 0.1 ms per switch).

`make bitstream` builds the two kernels as their own units do for those `MODEL_TYPE`s (kernel objects, IRON design
with the unit's `IRON_ARGS`, `aiecc.py` with their flags plus `--aie-generate-txn`; the matmul's RTP addresses checked
with the unit's `check_rtp.py`), packs them with `aie2p-launchlib/launchlib/tools/make_package.py`, and runs
`../../Qwen3_5/prefill_switches/switch_files.cpp` over the package: `build/xclbins/muse_vision.switches` holds
`cold_mm`, `mm_then_attn` and `attn_then_mm` (the `Q35SW1` format). `muse_vision_switches_base.xclbin` is the mm
build's xclbin, there because every unit's output needs an xclbin; nothing ships it.

`kernel_assignment.json` places `muse_vision.switches` in the `Muse-Glimmer-1.5-30B-NPU2` folder. The engine uses it
when it is there and preemption is off: per layer one submission runs mm (cold) → attention → mm under the system-wide
array lock, and `vision_attn.xclbin` is not loaded. `MUSE_VISION_NO_SWITCH=1` turns it off,
`MUSE_VISION_SWITCH_DIR=<dir>` loads loose switch files instead (rig). Without the file nothing changes.

The switches are built against the two kernels' sources: a change to either unit's Muse build (the acc16 matmul's
`VISION` build or the head-dim-96 attention) needs this unit rebuilt with it.

Not covered: HRX (the engine falls back to one context per kernel).
