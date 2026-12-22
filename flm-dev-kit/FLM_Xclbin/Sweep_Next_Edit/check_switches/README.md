<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Sweep_Next_Edit/check_switches

The decode layer (`../decoding`) and the 9-row check layer (`../check_decoding`, `DESIGN=check_layer`, `CL_KV_SPLIT=1`)
as two apps of one aie2p-launchlib package, and the control-packet switches between them. The check pass of
speculative decoding runs as a guest of the decode hardware context and writes its K/V rows straight into the engine's
cache BOs.

`make bitstream MODEL_TYPE=SWEEP_NEXT_EDIT_1_5B` (or `_0_5B`) writes `build/<MODEL_TYPE>/xclbins/`:
- `layer.xclbin`: the decode layer the model ships. The engine must use this build: the switch back restores it, and
  builds are not byte-reproducible.
- `sne_check.switches`: `cold_layer`, `layer_then_check`, `check_then_layer` (the `D1OSW1` format of
  `sweep_next_edit_launch.hpp`), made by `LiquidAI/d1o_switches/switch_files.cpp`.
- `rtp_addresses.txt`, `check_rtp_addresses.txt`: the build stops if the decode or check RTPs moved from the
  addresses in `sweep_next_edit_model_def.hpp`.

A check window is one runlist: `cold_layer`, `layer_then_check`, the check pass (one run per layer, then the LM head
run), `check_then_layer`, under the system-wide array lock (`sne_array_lock`).

- The check rows must equal decode steps byte for byte (rows, logits and K/V). A change to `../decoding` or
  `../check_decoding` must keep that, and must also touch this unit so CI rebuilds it (CI has no dependency map).
- HRX has no switches: the engine uses plain decoding there.
