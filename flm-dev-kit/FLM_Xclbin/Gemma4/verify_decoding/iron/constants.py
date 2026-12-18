# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os
from enum import IntEnum, auto

# Rows per dispatch, set by the Makefile (-DL_TOKENS for the kernels reads the same number).
L_TOKENS = int(os.environ.get("L_TOKENS", "1"))
# The projection core exists in two forms: the shipping single-token core (L_TOKENS == 1) and the 8-token mmul core.
# Any 1 < L_TOKENS <= 8 runs the 8-token core with unused rows.
KERNEL_L = 1 if L_TOKENS == 1 else 8

class proj_pkt_id(IntEnum):
    to_rope = 1
    to_swa_rope = 2
    to_rms = 4
    to_glu = 8


class to_proj_x_in_pkt_id(IntEnum):
    from_rms = 0
    # one packet per token at L_TOKENS > 1, stamped with the ids of the o landing buffers of the x replay tile (proj_x_in_pkt_id)
    from_attn = 0 if L_TOKENS == 1 else 17
    from_swa_attn = 0 if L_TOKENS == 1 else 18
    from_glu = 22

class proj_x_in_pkt_id(IntEnum):
    """Ids a producer stamps inbound to the x replay tile (projonly design: the shim). One landing channel per id."""
    to_main = 16     # qkv, up|gate (time-multiplexed on one buffer)
    to_o_global = 17
    to_o_swa = 18
    to_down = 19

class proj_x_pkt_id(IntEnum):
    """The one id the replay channels merge under on their way to the x FIFO (see proj_x_replay_mt)."""
    from_replay = 20

class rms_pkt_id(IntEnum):
    to_proj = 0
    to_st = 5

class it1_pkt_id(IntEnum):
    to_rms  = 0
    to_rope = 1


class ModelArch(IntEnum):
    GEMMA4_E2B = auto()
    GEMMA4_E4B = auto()

ModelArchNames: dict[ModelArch, str] = {
    ModelArch.GEMMA4_E2B: "GEMMA4_E2B",
    ModelArch.GEMMA4_E4B: "GEMMA4_E4B",
}

# Addresses the host writes while the kernel runs ("RTP"s).
#
# FLM_DLL hard-codes these. The engine picks one of two books by
# intermediate_size, so this table uses the same key:
#   FLM_DLL/detail/gemma4e_flash/gemma4e_flash_sequence.cpp:26-31
#       if (INTERMEDIATE_SIZE == 6144)  -> e2b_rtp_addresses
#       else if (INTERMEDIATE_SIZE == 10240) -> e4b_rtp_addresses
# The numbers are copied from gemma4e_flash_sequence.hpp:65-95, and the four
# other gemma4e engines (npu, dflash, dflash_flash) hold the same two books.
#
# The old build kept these buffers in place with
# --alloc-scheme=basic-sequential, which upstream mlir-aie removed. Buffers
# that still land on the right address are left to the allocator; only the
# ones that moved are pinned, because a pin costs core data memory.
RTP_ADDRESS_BOOK: dict[int, dict[str, int]] = {
    6144: {   # e2b
        "l_qk": 57344,
        "l_kv": 14976,
        "swa_l_qk": 9216,
        "swa_l_kv": 40960,
        "proj_swa": 33280,
        "proj_skip": 49664,
        "rms_swa": 52224,
        "rms_skip": 25600,
        "rope_skip_kv": 33792,
        "swa_rope_skip_kv": 33280,
        "glu_skip": 34816,
    },
    10240: {  # e4b
        "l_qk": 57344,
        "l_kv": 14976,
        "swa_l_qk": 53248,
        "swa_l_kv": 57664,
        "proj_swa": 33280,
        "proj_skip": 49664,
        "rms_swa": 55328,
        "rms_skip": 55392,
        "rope_skip_kv": 34816,
        "swa_rope_skip_kv": 33792,
        "glu_skip": 30720,
    },
}

# Upstream aiecc measures each core's stack from its call graph and refuses to
# build when the declared stack_size is too small. On upstream main's Peano the
# E4B swa_attn_kv kernel needs 1728 bytes, more than the 1024 this tile used to
# declare. E2B needs only 448, so it keeps 1024: growing its stack would shift
# that tile's allocator-placed buffers for no reason.
SWA_ATTN_KV_STACK_BYTES: dict[int, int] = {
    6144: 1024,
    10240: 1728,
}
