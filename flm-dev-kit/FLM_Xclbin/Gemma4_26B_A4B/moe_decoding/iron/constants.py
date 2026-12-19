# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from enum import IntEnum, auto

# The values must match kernels/aie_array_layout.h.

# proj engine outputs (MT1 -> consumer)
class proj_pkt_id(IntEnum):
    to_rope = 1         # global layers: q and the shared k/v projection
    to_swa_rope = 2     # sliding layers: q, k, v
    to_rms = 4          # o_proj and dense down
    to_glu = 15         # dense and routed up/gate

    x_to_column_0 = 29
    x_to_column_1 = 25
    x_to_column_2 = 22
    x_to_column_3 = 31


class rms_pkt_id(IntEnum):
    to_proj = 0
    to_st = 5
    to_glu = 7
    from_glu = 11

# IT3 MM2S -> rms (x, norm weights) and both RoPE cores (cos/sin tables).
# 12 and 13 are taken by the attention columns (IT -> attention memtile K/V).
class it1_pkt_id(IntEnum):
    to_rms  = 20
    to_rope = 21

# packet ids into the proj engine's x input (MT1)
class to_proj_x_in_pkt_id(IntEnum):
    from_rms = 0
    from_glu = 9        # GLU: dense h, routed up/gate x, routed experts' h
    from_attn = 18      # global attention output (linear_aux), for o_proj
    from_swa_attn = 19  # sliding attention output (linear_aux), for o_proj

# the MoE engine's name for the same ids
proj_x_pkt_id = to_proj_x_in_pkt_id


class ModelArch(IntEnum):
    GEMMA4_26B_A4B = auto()

class QuantType(IntEnum):
    Q4_1 = auto()
    Q8_0 = auto()
    Q4_K = auto()

ModelArchNames: dict[ModelArch, str] = {
    ModelArch.GEMMA4_26B_A4B: "GEMMA4_26B_A4B"
}

# RTP addresses the engine writes while layer.xclbin runs:
# FLM_DLL/detail/gemma4_moe_npu/gemma4_moe_npu_sequence.hpp:19-26.
# The old build left them there by luck of the allocator. Upstream mlir-aie's
# allocator places them elsewhere, so the IRON pins them.
RTP_ADDRESS = {
    "l_qk": 57344,
    "l_kv": 14976,
    "swa_l_qk": 9216,
    "swa_l_kv": 40960,
    "proj_swa": 25856,
    "rms_swa": 38912,
    "router_scale": 54784,
    "router_layer": 55296,
}
