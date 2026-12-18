# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from enum import IntEnum, auto

class proj_pkt_id(IntEnum):
    to_rope = 1
    to_aux = 8
    to_glu = 15

    x_to_column_0 = 29
    x_to_column_1 = 25
    x_to_column_2 = 22
    x_to_column_3 = 31



class rms_pkt_id(IntEnum):
    to_proj = 0
    to_st = 1
    to_glu = 7
    from_glu = 11

class it1_pkt_id(IntEnum):
    to_rms  = 0
    to_rope = 1

# packet ids into the proj engine's x input (MT1), besides rms_pkt_id.to_proj
class proj_x_pkt_id(IntEnum):
    from_attn = 2       # attention output, for o_proj
    from_glu = 9        # GLU: shared expert h, routed up/gate x, routed experts' h

class router_w_pkt_id(IntEnum):
    to_router_w = 10

# RoPE -> attention CU i sends Q with packet id ROPE_Q_PKT_IDS[i]. The router
# merges flows that leave a switch the same way into one masked rule over their
# common bits, and a rule earlier in the list wins. With 16..19, 17..19 went east
# as one rule (mask 0x1C, value 16) that also matched 16, which had to go south:
# CU 0 never got its Q (every routing). Each id here is 16 plus its own bit, so a
# rule merged from any of them never matches another. With ids 0..3 a merged rule
# also caught rms -> proj (id 0) and the normal build could not route at all.
ROPE_Q_PKT_IDS = (17, 18, 20, 24)


class ModelArch(IntEnum):
    FLINT_40B_A2_5B = auto()

class QuantType(IntEnum):
    Q4_1 = auto()
    Q8_0 = auto()
    Q4_K = auto()

ModelArchNames: dict[ModelArch, str] = {
    ModelArch.FLINT_40B_A2_5B: "FLINT_40B_A2_5B"
}
