<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->
<!-- Portions of this file consist of AI-generated content. -->

# Qwen4 Prefill Control-Packet Switches

Builds `q4m_prefill.switches` for `qwen4_moe_npu` prefill via `aie2p-launchlib`, combining:
- `ovl`: `Qwen4/prefill_overlay` pre-configured in its `op_sx` dense-matmul state
- `convb`: `Qwen3_5/conv1d_prefill` (`CONV_T=16`, 8192 ch, Q/K L2 norm + SiLU)
- `gdn`: `Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill` (`GDN_CHUNK_MODE=1`, `GDN_QK_TILES=1`)
- `attnc`: `Qwen3_5/gated_attention_prefill_chunked` (bfp16 causal attention)

Run `make bitstream` with the `FLM_Xclbin` toolchain sourced (`setup.sh`).
