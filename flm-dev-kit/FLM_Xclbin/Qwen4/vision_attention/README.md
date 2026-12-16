<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen4/vision_attention (qwen4:35b-a3b vision tower attention)

Bidirectional attention of the qwen4:35b-a3b vision tower (`FLM_DLL/detail/qwen4_moe_npu`, `qwen4_moe_image.cpp`):
16 heads of 72, every query row against keys `[0, L_valid)`, no mask beyond the padding. One head at a time runs on
all 32 cores: each core holds 64 query rows (8 row groups of 8) and the 4 x 8 array takes 2048 rows per round; K and V^T
stream in blocks of 64 keys through the memtiles.

* q, K and V^T arrive as bfp16 tiles the engine makes on the host (q pre-scaled by log2(e)/sqrt(72)); layouts in `host/host.cpp`
  and `host/seq_gen.hpp`.
* Softmax in base 2 with a lazy running max: the max only moves where a row's block max passes it by more than 7.9375,
  and the move is taken from the stored bf16 values, so l and y are rescaled exactly.
* Output: bf16 `[Lq_pad][16 * 72]`, the layout the output projection takes.

The engine does not load this unit's xclbin. `Qwen4/vision_switches` builds the same design as the `attn` app of a
launchlib package next to the vision GEMM and ships it as `vision_attn2.xclbin`. This unit builds it standalone for the
kernel tests and CI.

## Build and test

```
make bitstream                                         # build/final/xclbins/attn.xclbin
make host
./run.exe -e -L 3680 -x build/final/xclbins/attn.xclbin   # 720p: 3680 patches
```

`run.exe` checks against a CPU reference (cosine similarity) and prints the time per call. Options: `-L` tokens
(default 3680), `-i` timed calls, `-c` query rows checked, `-s` q multiplier, `-e` the log2(e) q pre-scale this kernel needs (it scores in base 2), `-x` the xclbin.

The RTP addresses in `host/seq_gen.hpp` (and `qwen4_moe_vision_attn2.hpp` in the engine) come from
`build/final/bitstream/from_iron/*.prj/input_with_addresses.mlir`; re-read them after a change to the design.

## Numbers

`-L 3680` (720p): about 3.85 ms per call (all 16 heads) on an idle NPU. Each of the 27 vision blocks runs one call.
