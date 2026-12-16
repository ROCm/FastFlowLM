<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Gemma4_26B_A4B/decode_switches

The control-packet switches of the Gemma-4-26B-A4B decode (`FLM_DLL/detail/gemma4_moe_npu`, `gemma4_moe_npu.cpp`
and `gemma4_moe_launch.hpp`).

Each decode token runs the 30 layers on `layer.xclbin` (`../moe_decoding`) and then the q8_0 lm_head on
`lm_head.xclbin` (`../lm_head_npu_bin`). As two xclbins they need two hardware contexts and every token switches
twice, about 2.4-2.8 ms per switch. With aie2p-launchlib the two kernels are apps of one package and lm_head runs as
a guest of the layer hardware context. Each token ends in one window: `layer_then_lm` → lm_head → `lm_then_layer`,
built once and executed again every token (lm_head's arguments never change). At 2K context this takes the token
from about 68.3 to 63.6 ms; with the four-stream KV cache path and the elementwise sliding S·V kernel of
`../moe_decoding` it is about 59.7 ms.

`make bitstream` builds the two kernels as their own units do (kernel objects, IRON design with the unit's
`IRON_ARGS`, `aiecc.py` with their flags plus `--aie-generate-txn`), packs them with
`aie2p-launchlib/launchlib/tools/make_package.py`, and runs `../../Qwen3_5/prefill_switches/switch_files.cpp` over
the package: `build/xclbins/gemma4_moe_decode.switches` holds `cold_layer`, `layer_then_lm` and `lm_then_layer` (the
`Q35SW1` format). `gemma4_moe_decode_switches_base.xclbin` is the layer build's xclbin, there because every unit's
output needs an xclbin; nothing ships it. The layer is routed again here (a routing that fails
`../moe_decoding/check_routes.py` is retried), and since `lm_then_layer` restores this build, the build checks that
its RTP buffers sit where the `moe_decoding` stanza of `../../rtp_addresses.lock.txt` puts them.

`kernel_assignment.json` places `gemma4_moe_decode.switches` in the `Gemma4-26B-A4B-IT-NPU2` folder. The engine uses
it when it is there and preemption is off: `lm_head.xclbin` is then not loaded as its own context.
`GEMMA4_MOE_DECODE_NO_SWITCH=1` turns it off, `GEMMA4_MOE_DECODE_SWITCH_DIR=<dir>` loads loose switch files instead
(rig). Without the file nothing changes.

The switch file carries copies of both kernels, and nothing checks it against the shipped `layer.xclbin` /
`lm_head.xclbin`. CI's changed-mode plan has no dependency map, so a change to `moe_decoding` or `lm_head_npu_bin`
alone does not rebuild this unit: such a change must also touch this unit (a file here or its `build_units.json`
entry), or the package ships switches that restore the old layer.

The decode window holds the system-wide array lock (`gemma4_moe_array_lock`) whenever the switches are in use.

Not covered: HRX (the engine keeps lm_head in its own context).
