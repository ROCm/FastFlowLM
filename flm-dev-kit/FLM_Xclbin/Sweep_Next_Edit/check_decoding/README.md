<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Sweep Next-Edit check layer

The kernels and IRON design of the 9-row check pass of speculative decoding (`DESIGN=check_layer`, the LM head in
`iron/lm_head_aie.py`). It is built only through `../check_switches`, which packs it with the decode layer; it ships
no xclbin of its own (no model types in `build_units.json`). `make bitstream` alone builds the shipped check layer of the 1.5B (`DESIGN=check_layer`,
`CL_KV_SPLIT=1`) as a compile check; CI does that when only this unit changes. `host/` is a stand-alone test program.

Each of the 9 rows must give the same bytes as one decode step of `../decoding` (logits and K/V rows): the
projections, RMSNorm, RoPE, attention and LM head follow the decode kernels' math and order exactly. Speed changes
that skip or reorder work (for example skipping `y = c * y` when `c == 1.0`) changed results and are not used.
`CL_KV_SPLIT=1` is the shipped attention layout.
