<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Sweep_Next_Edit/prefill_switches_0_5b

The prefill kernels of sweep-next-edit:0.5b: the same build as `../prefill_switches` (see its README), with
`../prefill_attention_d64` as the attention. The 0.5B package is padded by the converter to 16 Q heads / 4 KV heads
of DH 64 (GQA 4).

`../prefill_attention_d64` is a copy of `generic_prefill_attention/attention_DH_64_GQA_1_4` (same design, buffers and
RTPs) with an exact Q.K: the generic kernel's 8x8x8 bf16 mmul is emulated with bfp16 (8 values share one exponent),
which loses the small q / k lanes next to this model's large ones (layer 0: |q| 81, |k| 110). The copy computes
S^T = K Q^T on the native bf16 8x8x4 mmul (Q transposed once per query chunk, in place) and keeps the scores in fp32
until a max is subtracted: each 32-key step stores bf16(s - its row max) and the fp32 max; the softmax adds
(step max - block max) in fp32. P.V is unchanged. The Q.K runs 4 queries x 32 keys at a time (four 8x4 fp32
accumulators): with eight live accumulators Peano spills them to the stack, which made the prefill ~1.4x slower.
The 8x8x4 shape stays native under the unit's `-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`: that define only swaps the
4x8x8 and 8x8x8 bf16 shapes for bfp16 (`aie_api/detail/aie2p/mmul_bf16_bf16.hpp`).

`make bitstream` runs `../prefill_switches/build.sh build/xclbins Sweep_Next_Edit/prefill_attention_d64` and makes the same files:
`mm_bfp16.xclbin`, `attn.xclbin`, `sne_prefill.switches` and `rtp_addresses.txt` (GEMM RTPs, all at 58112).
A unit of its own because the switches pair two exact builds, and each model folder takes its three files from one
CI artifact (`xclbins-Sweep_Next_Edit_prefill_switches_0_5b`).

The attention's RTPs (`L_begin` / `L_end` / `window_size` of every core) are not in `rtp_addresses.txt`; the
engine's DH 64 attention sequence must use the ones of this build.
