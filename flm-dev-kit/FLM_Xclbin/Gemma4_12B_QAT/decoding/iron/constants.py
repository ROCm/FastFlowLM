# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

from enum import IntEnum, auto

class proj_pkt_id(IntEnum):
    to_rope = 1
    to_swa_rope = 2
    to_rms = 4
    to_glu = 8


class to_proj_x_in_pkt_id(IntEnum):
    from_rms = 0
    from_attn = 11
    from_swa_attn = 13
    from_glu = 22

class rms_pkt_id(IntEnum):
    to_proj = 0
    to_st = 5

class it1_pkt_id(IntEnum):
    to_rms  = 9
    to_rope = 1


class ModelArch(IntEnum):
    GEMMA4_E2B = auto()
    GEMMA4_E4B = auto()
    GEMMA4_12B = auto()

ModelArchNames: dict[ModelArch, str] = {
    ModelArch.GEMMA4_E2B: "GEMMA4_E2B",
    ModelArch.GEMMA4_E4B: "GEMMA4_E4B",
    ModelArch.GEMMA4_12B: "GEMMA4_12B",
}

# RTP addresses the engine writes while layer.xclbin runs:
# FLM_DLL/detail/gemma4_12b_npu/gemma4_12b_npu_sequence.hpp:120-131 (rtp_addresses).
# The old build left them there by luck of the allocator. Upstream mlir-aie's
# allocator places them elsewhere, so the IRON pins them.
RTP_ADDRESS = {
    "l_qk": 57344,
    "l_kv": 14976,
    "swa_l_qk": 9216,
    "swa_l_kv": 40960,
    "proj_swa": 33280,
    "rms_swa": 11776,
}
