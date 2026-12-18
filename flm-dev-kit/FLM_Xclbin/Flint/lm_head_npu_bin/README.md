<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# NPU_FlashAttention

## Flint 1.1 (40B-A2.5B)

`MODEL_TYPE=FLINT_40B_A2_5B` (the default): vocab 150144, padded to 150528 rows on the host
(the logits past 150144 are ignored), RMS eps 1e-6, untied Q8_0 lm_head.
`./run.exe` reads `$FLM_MODEL_PATH/models/Flint-v1.1-NPU2` (else
`~/.config/flm/models/...`): `config.json` and `model.q4nx`.

## MiniCPM5-15B-A2.5B

`MODEL_TYPE=MINICPM5_15B_A2_5B`: vocab 130560, padded to 131072 rows on the host
(the logits past 130560 are ignored), RMS eps 1e-6, untied Q8_0 lm_head.
`./run.exe` reads `$FLM_MODEL_PATH/models/MiniCPM5-15B-A2.5B-NPU2` (else
`~/.config/flm/models/...`): `config.json` and `model.q4nx`.

Result (2026-12-03, Peano llvm-aie `22.0.0.2026090201`): logits vs the CPU Q8_0 reference
mean cos 0.999989, min 0.999985, top-1 8/8.

## Peano (Hy-Memory LM head, the unit this one was copied from)

Peano is the default (`ENABLE_CHESSCC ?= 0` in `makefiles/`), as in `../../Qwen3_5/lm_head_npu_bin`;
`ENABLE_CHESSCC=1` builds with chess. The Peano parts are the parent's: the mean for the
RMS scale is computed with `AIE_FADD / AIE_FMUL` (compiler-rt softfloat) so it rounds like
chess, the scale itself is `flm_rsqrt` (one hardware `invsqrt` on both compilers), and the ping/pong flags live in `.data` (Peano's loader does not zero `.bss`).
Build with `make bitstream`: plain `make` builds only `run.exe` (its `all` target names
variables that do not exist, as in the parent).

Result (2026-11-04, CI Peano llvm-aie `22.0.0.2026090201`): logits vs the CPU Q8_0 reference
mean cos 0.999988 (same as chess), 5.15-5.17 ms per call host + NPU (chess 5.19-5.68).
