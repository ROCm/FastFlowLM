# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

from enum import IntEnum, auto

class proj_pkt_id(IntEnum):
    to_rope = 1
    to_aux = 8
    to_glu = 15
    to_gate = 3         # attention output gate logits -> gate tile (not 12: mlir-aie merges {1, 12} into a mask that also takes 8)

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
    # gated attention output, for o_proj. A high id on purpose: aiecc hands out
    # switch arbiters in packet id order, so in the crowded switch below the gate
    # (col 2, row 2) this flow comes last and its overflow arbiter is the one of
    # rms -> proj x (both x_in, safe). With id 2 it took the arbiter of the flows
    # into rms (MT2, GLU), and RoPE Q took rms x's: check_routes failed 8 of 8.
    from_attn = 24
    from_glu = 9        # GLU: shared expert h, routed up/gate x, routed experts' h

class router_w_pkt_id(IntEnum):
    to_router_w = 10

# RoPE -> attention CU i sends Q with packet id ROPE_Q_PKT_ID_BASE + i. 16..19 are
# used by nothing else and form an aligned group of 4, so if the router merges
# them into one masked rule (mask 0x1C, value 16) that rule matches only Q. With
# ids 0..3 the merged rule also caught rms -> proj (id 0) and the normal build
# could not route at all.
ROPE_Q_PKT_ID_BASE = 16


class ModelArch(IntEnum):
    MINICPM5_15B_A2_5B = auto()

class QuantType(IntEnum):
    Q4_1 = auto()
    Q8_0 = auto()
    Q4_K = auto()

ModelArchNames: dict[ModelArch, str] = {
    ModelArch.MINICPM5_15B_A2_5B: "MINICPM5_15B_A2_5B"
}
