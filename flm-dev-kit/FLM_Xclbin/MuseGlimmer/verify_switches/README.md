<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# MuseGlimmer/verify_switches

The control-packet switches of the `muse-glimmer1.5-dflash2:30b` speculative cycle (`FLM_DLL/detail/muse_glimmer_npu`,
`verify/` and `muse_glimmer_speculate_impl.hpp`).

One cycle drafts 7 tokens and verifies them with the anchor as 8 rows through the 52 layers and the lm_head. The three
kernels are apps of one aie2p-launchlib package, so the whole cycle runs in one hardware context:

| App | Unit | Build |
|---|---|---|
| `vl` | `MuseGlimmer/verify_layer` | `MODEL_TYPE=MUSE_GLIMMER_30B L_TOKENS=8 ATTN_G=1 ATTN_PACK=1 FLM_Q4K_XT=1`, kernels `-DQ4K_V2 -DQ4K_XT` |
| `lm8` | `MuseGlimmer/lm_head8` | `MODEL_TYPE=MUSE_GLIMMER_30B_Q4K` |
| `draft` | `Qwen3_5/dflash2_layer` | `ATTN_HD=128`, `aiecc.py --alloc-scheme=basic-sequential` |

`make bitstream` builds each app from a copy of its unit as the unit builds itself (kernel objects, the IRON design
with the unit's `IRON_ARGS`, `aiecc.py` with its flags plus `--aie-generate-txn`). Then it checks two things about
`vl`. Its packet arbiters must match `verify_layer/makefiles/packet_arbiters_MUSE_GLIMMER_30B.txt`, the pairing
validated on the NPU. Its attention RTP words must sit where the engine writes them: `RTP_L_attn_qk_core_*` at 36864
and `RTP_L_attn_kv_core_*` at 34816 (`muse_verify::vl_rtp`). It packs the apps with
`aie2p-launchlib/launchlib/tools/make_package.py` and runs `../../Qwen3_5/prefill_switches/switch_files.cpp` over the
package.

Outputs in `build/xclbins/`:

- `muse_verify.switches` (the `Q35SW1` format) holds the switches `cold_draft`, `draft_then_vl`, `vl_then_lm8` and
  `lm8_then_draft`.
- `verify.xclbin` is the `vl` build's xclbin, the context the switches were built against.

`kernel_assignment.json` places both files in the `Muse-Glimmer-1.5-30B-NPU2` folder (the base model's, which the
dflash2 tag uses). Per cycle the engine submits two runlists on the verify context. `[cold_draft]` comes first because
another context may have run since the last cycle; the drafter runs after it. Then
`[draft_then_vl, vl x 52, vl_then_lm8, lm8, lm8_then_draft]`. The `vl` and `lm8` weights are the decode engine's own
BOs (`layer.xclbin`'s per-layer projections and K/V caches, `lm_head.xclbin`'s Q4_K head), bound across contexts, so
nothing is copied.

The switches are built against the three units' sources. A change to any of them (or to their Muse `MODEL_TYPE`s, or
to the drafter's head dim) needs this unit rebuilt with it.

Not covered: HRX (the engine runs plain decode there).
