<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# qwen3_speech_prefill_attention

A copy of `generic_prefill_attention/attention_DH_128_GQA_1_2` (head size 128, 2 query heads per KV head), built for the
Qwen3 speech models only: `attn.xclbin` of `Qwen3-ASR-1.7B-NPU2` and of `Qwen3-TTS-12Hz-1.7B-NPU2` (the TTS talker's prompt
attention where the switches do not load, as on HRX), and the `attn` app of `qwen3_speech_switches`. The shared folder
stays as it is for every other model. See `generic_prefill_attention/README.md` for the kernel itself.

## Why this copy exists

The shared kernel never sets the core's rounding mode, so every fp32 → bf16 store (scores, `s − max`, `1 / l`, the
output) rounds down (floor). That is a bias, not noise.

- Here the kernel sets round to nearest even when a call starts (`KERNEL_SET_ROUNDING`, `kernel/common.h`).
- The two exp2 steps (`apply_softmax`, `calculate_c` in `kernel/attn_kernel.h`) keep floor, the mode the kernel was
  checked with, and set the kernel's mode again when they end. A bias there is the same for every score of a row, so
  the softmax normalisation removes most of it.
- `KERNEL_RNE_MASK` (Makefile; default 1) is for A/B checks only: 0 = floor everywhere, as the shared kernel.
- `makefiles/host.mk` finds `host_common` one level up (this folder is one level higher than the original).
- A fix in the shared folder should be copied here by hand.
